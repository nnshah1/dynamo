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
//! One observation can state its own deadline as a top-level number field named
//! like the header ([`FIELD_ACTION_DEADLINE_MS`]); the frame is relayed
//! unchanged, so a scheduler behind the frontend sees the same value. A reply
//! that is an error map in place of an action chunk is recorded as a failed
//! request.
//!
//! A reply to a session that stated a deadline is also counted as having met
//! or missed it. The deadline is only measured: a late reply is still
//! delivered.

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
use dynamo_frontend_protocols::agents::HEADER_DYNAMO_SESSION_ID;
use dynamo_frontend_protocols::types::{
    ActionBidirectionalEngine, ActionFrame, ActionFrameKind, ActionResponse,
};
use dynamo_metrics::request::{Endpoint, ErrorType, InflightGuard, Metrics};
use dynamo_protocols::experimental::openpi;
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, ManyOut, RequestStream};
use futures::{FutureExt, SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::websocket::{
    self, CLOSE_DRAIN_TIMEOUT, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message,
};
use super::{RouteDoc, service_v2};

mod peek;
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

/// The same deadline stated for one request: a top-level number, in
/// milliseconds, in the observation map. It overrides the session's deadline
/// for that observation and is relayed with it, so a scheduler behind the
/// frontend can order and refuse work by it.
pub const FIELD_ACTION_DEADLINE_MS: &str = HEADER_ACTION_DEADLINE_MS;

/// A policy that refuses a request replies with a map `{"type": "error",
/// "error": <code>}` in place of an action chunk. These codes mean it had no
/// time or room for the request; any other code is the policy's own failure.
const REFUSAL_CODES: [&str; 2] = ["would_be_late", "queue_full"];

/// What kind of error a reply frame reports, if it is an error reply.
fn policy_error(reply: &[u8]) -> Option<ErrorType> {
    if peek::top_level_field(reply, "type")? != peek::Field::Str("error") {
        return None;
    }
    match peek::top_level_field(reply, "error") {
        Some(peek::Field::Str(code)) if REFUSAL_CODES.contains(&code) => Some(ErrorType::Overload),
        _ => Some(ErrorType::Internal),
    }
}

/// One observation awaiting its reply.
struct OpenRequest {
    guard: InflightGuard,
    deadline: Option<Duration>,
}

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
    websocket::upgrade(upgrade, state, move |writer, reader, state| {
        Box::pin(async move { handle_socket(writer, reader, state, &session).await })
    })
}

/// Relay one connection. Returns the Close frame to send, or `None` for a
/// normal close.
async fn handle_socket(
    ws_tx: &mut websocket::Writer,
    ws_rx: &mut websocket::Reader,
    state: &service_v2::State,
    session: &Session,
) -> Option<Message> {
    let Some((model, engine)) = state
        .manager()
        .select_action_model(session.model.as_deref())
    else {
        let Ok(text) = serde_json::to_string(&openpi::TextError::policy_unavailable()) else {
            return Some(close_message(close_code::ERROR, "policy lookup failed"));
        };
        let _ = timeout(SOCKET_WRITE_TIMEOUT, ws_tx.send(Message::Text(text.into()))).await;
        return Some(close_message(close_code::NORMAL, ""));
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
    fn arrived(&self, observation: &[u8]) -> OpenRequest {
        let mut guard = self.metrics.clone().create_inflight_guard(
            &self.model,
            Endpoint::Actions,
            false,
            &self.session,
        );
        guard.mark_error(ErrorType::Cancelled);
        // A deadline on the observation itself wins over the session's.
        let stated = match peek::top_level_field(observation, FIELD_ACTION_DEADLINE_MS) {
            Some(peek::Field::Number(ms)) if ms.is_finite() && ms >= 0.0 => {
                Duration::try_from_secs_f64(ms / 1000.0).ok()
            }
            _ => None,
        };
        OpenRequest {
            guard,
            deadline: stated.or(self.deadline),
        }
    }

    /// The worker ended the session, or failed, with requests still open.
    /// They are the worker's failures, not cancellations by the client.
    fn worker_ended(&self, unanswered: &mut mpsc::UnboundedReceiver<OpenRequest>) {
        while let Ok(mut request) = unanswered.try_recv() {
            request.guard.mark_error(ErrorType::Internal);
        }
    }

    /// The reply was written to the socket. `policy_error` is set when the
    /// reply was an error in place of an action chunk (see [`policy_error`]):
    /// the request is then recorded as failed, and as having missed its
    /// deadline, since the robot got no chunk in time.
    fn replied(&self, request: OpenRequest, policy_error: Option<ErrorType>) {
        let OpenRequest {
            guard: mut request,
            deadline,
        } = request;
        if let Some(error) = policy_error {
            request.mark_error(error);
            if deadline.is_some() {
                self.metrics
                    .inc_request_deadline(&self.model, &Endpoint::Actions, false);
            }
            return;
        }
        request.mark_ok();
        let Some(deadline) = deadline else {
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
    // Requests in arrival order, from the half that reads the client to the
    // half that writes replies.
    let (opened_tx, mut opened_rx) = mpsc::unbounded_channel::<OpenRequest>();
    // Apply backpressure after one queued observation. Each may contain several images.
    let (req_tx, req_rx) = mpsc::channel::<ActionFrame>(1);
    let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(req_rx))));
    // Dropping this on any exit tells the worker the client is gone.
    let stop = StopGeneration(input.context());

    let (end, mut responses) = {
        let client = forward_client(ws_rx, req_tx, requests, opened_tx);
        tokio::pin!(client);
        let mut responses = tokio::select! {
            biased;
            result = engine.generate(input) => match result {
                Ok(stream) => stream,
                Err(error) => {
                    tracing::warn!(%error, "robot OpenPI worker connection failed");
                    return Some(close_message(close_code::ERROR, "worker unavailable"));
                }
            },
            end = &mut client => return match end {
                RelayEnd::Done(close) => close,
                _ => None,
            },
        };
        let end = tokio::select! {
            end = &mut client => end,
            end = forward_responses(&mut responses, ws_tx, requests, &mut opened_rx) => end,
        };
        (end, responses)
    };
    // A session the worker ended, or could not serve, leaves its open requests
    // as the worker's failures. Any other ending is the client leaving.
    let worker_fault = match &end {
        RelayEnd::WorkerClose(_) => true,
        RelayEnd::Done(Some(Message::Close(Some(close)))) => close.code != close_code::SIZE,
        _ => false,
    };
    if worker_fault {
        requests.worker_ended(&mut opened_rx);
    }
    match end {
        RelayEnd::Done(close) => close,
        RelayEnd::WorkerClose(close) => {
            // Publish the close promptly and poll through EOF for the route outcome.
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.send(close), drain_responses(&mut responses))
            })
            .await;
            None
        }
        RelayEnd::ClientClose(requests, frame) => {
            // Record the initiator without stopping the transport that must deliver its Close.
            stop.0.mark_client_disconnected();
            if requests.is_closed() {
                // Record a terminal item that is already available, then release the session.
                let _ = drain_responses(&mut responses).now_or_never();
                return None;
            }
            // Tungstenite queues the peer's acknowledgement when it reads Close.
            let send_close = async move {
                let _ = requests.send(frame).await;
            };
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.flush(), send_close, drain_responses(&mut responses))
            })
            .await;
            None
        }
    }
}

enum RelayEnd {
    ClientClose(mpsc::Sender<ActionFrame>, ActionFrame),
    WorkerClose(Message),
    Done(Option<Message>),
}

async fn forward_client<S>(
    reader: &mut S,
    requests: mpsc::Sender<ActionFrame>,
    metrics: &ActionRequests,
    opened: mpsc::UnboundedSender<OpenRequest>,
) -> RelayEnd
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
{
    // Some workers drop their request stream before emitting their final response.
    let drain_deadline = async {
        requests.closed().await;
        tokio::time::sleep(CLOSE_DRAIN_TIMEOUT).await;
    };
    tokio::pin!(drain_deadline);
    loop {
        let msg = tokio::select! {
            biased;
            _ = &mut drain_deadline => return RelayEnd::Done(Some(close_message(
                close_code::ERROR, "worker stream did not finish",
            ))),
            msg = reader.next() => msg,
        };
        let frame = match msg {
            Some(Ok(Message::Binary(data))) => {
                // Opened before the worker can see it, so its reply finds it.
                let _ = opened.send(metrics.arrived(&data));
                ActionFrame::binary(data)
            }
            Some(Ok(Message::Text(text))) => ActionFrame::text(text),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            Some(Ok(Message::Close(close))) => {
                let (code, reason) = close.map(|c| (c.code, c.reason.to_string())).unzip();
                return RelayEnd::ClientClose(
                    requests.clone(),
                    ActionFrame {
                        kind: ActionFrameKind::Close,
                        data: Default::default(),
                        code,
                        reason,
                    },
                );
            }
            Some(Err(error)) => {
                tracing::debug!(%error, "robot OpenPI client socket error");
                let oversized = matches!(
                    error.into_inner().downcast_ref::<WebSocketError>(),
                    Some(WebSocketError::Capacity(
                        CapacityError::MessageTooLong { .. }
                    ))
                );
                return RelayEnd::Done(oversized.then(|| {
                    close_message(
                        close_code::SIZE,
                        &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                    )
                }));
            }
            None => return RelayEnd::Done(None),
        };
        // While the queue is full we cannot read the next socket frame, including Close.
        if let Err(mpsc::error::TrySendError::Full(frame)) = requests.try_send(frame)
            && timeout(SOCKET_WRITE_TIMEOUT, requests.send(frame))
                .await
                .is_err()
        {
            return RelayEnd::Done(Some(close_message(
                close_code::ERROR,
                "worker input stalled",
            )));
        }
    }
}

async fn forward_responses<T>(
    responses: &mut ManyOut<ActionResponse>,
    writer: &mut T,
    requests: &ActionRequests,
    opened: &mut mpsc::UnboundedReceiver<OpenRequest>,
) -> RelayEnd
where
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    let mut handshake_relayed = false;
    while let Some(ActionResponse(annotated)) = responses.next().await {
        // A failing policy can supply its original Close alongside a typed route error.
        if (annotated.error.is_some() || annotated.is_error())
            && !annotated
                .data
                .as_ref()
                .is_some_and(|frame| frame.kind == ActionFrameKind::Close)
        {
            tracing::warn!(error = ?annotated.error, "robot OpenPI worker stream failed");
            return RelayEnd::WorkerClose(close_message(close_code::ERROR, "worker stream failed"));
        }
        let Some(frame) = annotated.data else {
            continue;
        };
        let is_binary = frame.kind == ActionFrameKind::Binary;
        let reply_error = if is_binary && handshake_relayed {
            policy_error(&frame.data)
        } else {
            None
        };
        let message = match frame.kind {
            ActionFrameKind::Binary => Message::Binary(frame.data),
            ActionFrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                Ok(text) => Message::Text(text),
                Err(_) => {
                    tracing::warn!("robot OpenPI worker sent a non-UTF-8 text frame");
                    return RelayEnd::WorkerClose(close_message(
                        close_code::ERROR,
                        "worker stream failed",
                    ));
                }
            },
            ActionFrameKind::Close => {
                return RelayEnd::WorkerClose(match frame.code {
                    Some(code) => close_message(code, frame.reason.as_deref().unwrap_or("")),
                    None => Message::Close(None),
                });
            }
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, writer.send(message)).await,
            Ok(Ok(()))
        ) {
            return RelayEnd::Done(None);
        }
        if is_binary && !std::mem::replace(&mut handshake_relayed, true) {
            // The handshake; see `relay`.
        } else if is_binary && let Ok(request) = opened.try_recv() {
            requests.replied(request, reply_error);
        }
    }
    RelayEnd::Done(Some(close_message(close_code::NORMAL, "")))
}

async fn drain_responses(responses: &mut ManyOut<ActionResponse>) {
    while responses.next().await.is_some() {
        tokio::task::consume_budget().await;
    }
}
