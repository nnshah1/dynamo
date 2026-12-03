// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenPI WebSocket endpoint for robot action policies.
//!
//! Each client connection gets one bidirectional action stream. The policy
//! sends metadata first and owns the observation and action formats. Clients
//! can select a model with `?model=<name>` or connect to the sole policy.

//! Sessions and deadlines: a connection is one session. Like other Dynamo
//! requests it may name itself with the `x-dynamo-session-id` header. How long
//! a reply may take is configured on the frontend (`--action-deadline-ms`),
//! because robot clients do not state one; a client that does, with
//! `x-dynamo-action-deadline-ms`, overrides it for its session. An OpenPI
//! client can only choose the URL it connects to, so both can also be given as
//! query parameters (`session_id`, `deadline_ms`); a header wins.
//!
//! Metrics: each observation is one frontend request on the `actions`
//! endpoint, from the moment it arrived to the moment its reply was written
//! to the socket, and is recorded in the request metrics every endpoint has.
//! A reply to a session that stated a deadline is also counted as having met
//! or missed it. The deadline is only measured: a late reply is still
//! delivered.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Router,
    extract::{
        Query, State,
        ws::{Message, Utf8Bytes, WebSocketUpgrade, close_code},
    },
    http::{HeaderMap, Method},
    response::Response,
    routing::get,
};
use dynamo_discovery::ModelManager;
use dynamo_frontend_protocols::agents::HEADER_DYNAMO_SESSION_ID;
use dynamo_frontend_protocols::types::{ActionBidirectionalEngine, ActionFrame, ActionFrameKind};
use dynamo_metrics::request::{Endpoint, ErrorType, InflightGuard, Metrics};
use dynamo_protocols::experimental::openpi;
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, RequestStream};
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::websocket::{self, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message};
use super::{RouteDoc, service_v2};

#[cfg(test)]
mod tests;

/// Match vLLM-Omni's WebSocket limit, which is enforced before its OpenPI decoder.
const MAX_CLIENT_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
struct RobotOpenPiQuery {
    model: Option<String>,
    /// Query form of [`HEADER_DYNAMO_SESSION_ID`].
    session_id: Option<String>,
    /// Query form of [`HEADER_ACTION_DEADLINE_MS`]. Kept as text so that a
    /// value that is not a number is ignored, as it is in the header, instead
    /// of refusing the connection.
    deadline_ms: Option<String>,
}

/// How long a reply may take, in milliseconds, for every request of the
/// session. Measured, not enforced. A value that is not a positive whole
/// number is ignored.
pub const HEADER_ACTION_DEADLINE_MS: &str = "x-dynamo-action-deadline-ms";

/// What a connection said about itself when it connected.
#[derive(Debug, Clone, PartialEq)]
struct Session {
    /// The caller's name for the session, or one made up for the connection.
    id: String,
    model: Option<String>,
    deadline: Option<Duration>,
}

impl Session {
    fn new(
        headers: &HeaderMap,
        query: RobotOpenPiQuery,
        default_deadline: Option<Duration>,
    ) -> Self {
        let header = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        let id = header(HEADER_DYNAMO_SESSION_ID)
            .map(str::to_string)
            .or(query.session_id.filter(|id| !id.is_empty()))
            .unwrap_or_else(|| format!("conn-{}", uuid::Uuid::new_v4()));
        let millis = |value: &str| value.trim().parse::<u64>().ok().filter(|ms| *ms > 0);
        let deadline = header(HEADER_ACTION_DEADLINE_MS)
            .and_then(millis)
            .or_else(|| query.deadline_ms.as_deref().and_then(millis))
            .map(Duration::from_millis)
            .or(default_deadline);
        Self {
            id,
            model: query.model,
            deadline,
        }
    }
}

pub(super) fn robot_openpi_router(state: Arc<service_v2::State>) -> (Vec<RouteDoc>, Router) {
    let docs = vec![RouteDoc::new(Method::GET, openpi::PATH)];
    let router = Router::new()
        .route(openpi::PATH, get(robot_openpi_ws_handler))
        .with_state(state);
    (docs, router)
}

async fn robot_openpi_ws_handler(
    State(state): State<Arc<service_v2::State>>,
    Query(query): Query<RobotOpenPiQuery>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    let session = Session::new(&headers, query, state.action_deadline());
    let upgrade = upgrade
        .max_message_size(MAX_CLIENT_MESSAGE_BYTES)
        .max_frame_size(MAX_CLIENT_MESSAGE_BYTES);
    websocket::upgrade(upgrade, state, "", move |writer, reader, state| {
        Box::pin(async move { handle_socket(writer, reader, state, &session).await })
    })
}

/// Pick the engine for a connection: the named model, or the only action model.
fn select_engine(
    manager: &ModelManager,
    model: Option<&str>,
) -> Option<(String, ActionBidirectionalEngine)> {
    let name = match model {
        Some(name) => name.to_string(),
        None => {
            let mut models = manager.list_action_models();
            if models.len() != 1 {
                tracing::debug!(
                    count = models.len(),
                    "robot OpenPI connection without ?model= needs exactly one action model"
                );
                return None;
            }
            models.remove(0)
        }
    };
    match manager.get_action_engine(&name) {
        Ok(engine) => Some((name, engine)),
        Err(err) => {
            tracing::debug!(%err, model = %name, "robot OpenPI engine lookup failed");
            None
        }
    }
}

/// Relay one connection. Returns the Close frame to send, or `None` for a
/// normal close.
async fn handle_socket(
    ws_tx: &mut websocket::Writer,
    ws_rx: &mut websocket::Reader,
    state: &service_v2::State,
    session: &Session,
) -> Option<Message> {
    let Some((model, engine)) = select_engine(state.manager(), session.model.as_deref()) else {
        let Ok(text) = serde_json::to_string(&openpi::TextError::policy_unavailable()) else {
            return Some(close_message(close_code::ERROR, "policy lookup failed"));
        };
        let _ = ws_tx.send(Message::Text(text.into())).await;
        return None;
    };
    let requests = ActionRequests {
        metrics: state.metrics_clone(),
        model,
        session: session.id.clone(),
        deadline: session.deadline,
    };
    tracing::debug!(
        session = %requests.session,
        model = %requests.model,
        deadline = ?requests.deadline,
        "action session opened"
    );
    let close = relay(ws_rx, ws_tx, engine, &requests).await;
    tracing::debug!(session = %requests.session, model = %requests.model, "action session closed");
    close
}

/// Records each observation of a session as one frontend request on the
/// `actions` endpoint, with the metrics every other request has: started and
/// completed counts, inflight, and duration.
struct ActionRequests {
    metrics: Arc<Metrics>,
    model: String,
    session: String,
    deadline: Option<Duration>,
}

impl ActionRequests {
    /// An observation arrived. Until [`Self::replied`] it counts as inflight;
    /// dropped without a reply, it is recorded as cancelled, which is what a
    /// client leaving amounts to. See [`Self::worker_ended`] for the other case.
    fn arrived(&self) -> InflightGuard {
        let mut request = self.metrics.clone().create_inflight_guard(
            &self.model,
            Endpoint::Actions,
            false,
            &self.session,
        );
        request.mark_error(ErrorType::Cancelled);
        request
    }

    /// The worker ended the session, or failed, with requests still open.
    /// They are the worker's failures, not cancellations by the client.
    fn worker_ended(&self, unanswered: &mut VecDeque<InflightGuard>) {
        for request in unanswered.iter_mut() {
            request.mark_error(ErrorType::Internal);
        }
    }

    /// The reply was written to the socket. The frontend does not decode
    /// payloads, so an error reply from the policy counts as a reply.
    fn replied(&self, mut request: InflightGuard) {
        request.mark_ok();
        let Some(deadline) = self.deadline else {
            return;
        };
        let elapsed_ms = request.elapsed_ms();
        let met = elapsed_ms <= deadline.as_millis();
        self.metrics
            .inc_request_deadline(&self.model, &Endpoint::Actions, met);
        if !met {
            // Which session was late is detail for the log, not a metric label.
            tracing::debug!(
                session = %self.session,
                model = %self.model,
                elapsed_ms = elapsed_ms as u64,
                deadline_ms = deadline.as_millis() as u64,
                "action request missed its deadline"
            );
        }
    }
}

/// Each binary message read off the socket is a request, open until its reply
/// is written. The protocol answers binary messages one for one and in order,
/// so replies are matched to requests by position. The worker's first binary
/// frame is the handshake (the policy's metadata), which answers nothing even
/// when a client has sent an observation without waiting for it.
async fn relay<S, T>(
    ws_rx: &mut S,
    ws_tx: &mut T,
    engine: ActionBidirectionalEngine,
    requests: &ActionRequests,
) -> Option<Message>
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    let mut awaiting_reply: VecDeque<InflightGuard> = VecDeque::new();
    // Apply backpressure after one queued observation. Each may contain several images.
    let (req_tx, req_rx) = mpsc::channel::<ActionFrame>(1);
    let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(req_rx))));
    // Dropping this on any exit tells the worker the client is gone.
    let _stop = StopGeneration(input.context());

    let mut responses = match engine.generate(input).await {
        Ok(responses) => responses,
        Err(error) => {
            tracing::warn!(%error, "robot OpenPI worker connection failed");
            return Some(close_message(close_code::ERROR, "worker unavailable"));
        }
    };

    let mut pending: Option<ActionFrame> = None;
    let mut worker_reading = true;
    let mut handshake_relayed = false;
    loop {
        tokio::select! {
            response = responses.next() => {
                let Some(annotated) = response else {
                    // The worker ended the connection (for example on idle timeout).
                    requests.worker_ended(&mut awaiting_reply);
                    return None;
                };
                if let Some(error) = annotated.error {
                    tracing::warn!(?error, "robot OpenPI worker stream failed");
                    requests.worker_ended(&mut awaiting_reply);
                    return Some(close_message(close_code::ERROR, "worker stream failed"));
                }
                let Some(frame) = annotated.data else { continue; };
                let is_binary = frame.kind == ActionFrameKind::Binary;
                let message = match frame.kind {
                    ActionFrameKind::Binary => Message::Binary(frame.data),
                    ActionFrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                        Ok(text) => Message::Text(text),
                        Err(_) => {
                            tracing::warn!("robot OpenPI worker sent a non-UTF-8 text frame");
                            requests.worker_ended(&mut awaiting_reply);
                            return Some(close_message(close_code::ERROR, "worker stream failed"));
                        }
                    },
                    ActionFrameKind::Close => {
                        requests.worker_ended(&mut awaiting_reply);
                        return Some(close_message(
                            frame.code.unwrap_or(close_code::NORMAL),
                            frame.reason.as_deref().unwrap_or(""),
                        ));
                    }
                };
                match tokio::time::timeout(SOCKET_WRITE_TIMEOUT, ws_tx.send(message)).await {
                    Ok(Ok(())) => {
                        if is_binary && !std::mem::replace(&mut handshake_relayed, true) {
                            // The handshake; see above.
                        } else if is_binary && let Some(request) = awaiting_reply.pop_front() {
                            requests.replied(request);
                        }
                    }
                    // The client is gone or not reading; nothing more to relay.
                    _ => return None,
                }
            }
            permit = req_tx.reserve(), if pending.is_some() && worker_reading => {
                match permit {
                    Ok(permit) => {
                        if let Some(frame) = pending.take() { permit.send(frame); }
                    }
                    // The worker stopped reading; keep draining its output until it ends.
                    Err(_) => {
                        worker_reading = false;
                        pending = None;
                    }
                }
            }
            msg = ws_rx.next(), if pending.is_none() && worker_reading => {
                match msg {
                    Some(Ok(Message::Binary(data))) => {
                        awaiting_reply.push_back(requests.arrived());
                        pending = Some(ActionFrame::binary(data));
                    }
                    Some(Ok(Message::Text(text))) => {
                        pending = Some(ActionFrame::text(text));
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | None => return None,
                    Some(Err(error)) => {
                        tracing::debug!(%error, "robot OpenPI client socket error");
                        let oversized = matches!(
                            error.into_inner().downcast_ref::<WebSocketError>(),
                            Some(WebSocketError::Capacity(CapacityError::MessageTooLong { .. }))
                        );
                        return oversized.then(|| {
                            close_message(
                                close_code::SIZE,
                                &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                            )
                        });
                    }
                }
            }
        }
    }
}
