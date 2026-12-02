// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Mutex;

use async_stream::stream;
use dynamo_runtime::engine::{AsyncEngine, ResponseStream, async_trait};
use dynamo_runtime::pipeline::{ManyIn, ManyOut};
use dynamo_runtime::protocols::annotated::Annotated;

use dynamo_metrics::request::{DEADLINE_MET, DEADLINE_MISSED, RequestType, Status};

use super::*;

fn action_requests(deadline: Option<Duration>) -> ActionRequests {
    ActionRequests {
        metrics: Arc::new(Metrics::new()),
        model: "policy-a".to_string(),
        session: "robot-1".to_string(),
        deadline,
    }
}

/// `requests_total` for the model on the `actions` endpoint.
fn completed(metrics: &Metrics, status: &str, error_type: &str) -> u64 {
    let (status, error_type) = match (status, error_type) {
        ("success", "none") => (Status::Success, ErrorType::None),
        ("error", "cancelled") => (Status::Error, ErrorType::Cancelled),
        ("error", "internal") => (Status::Error, ErrorType::Internal),
        other => panic!("unexpected labels {other:?}"),
    };
    metrics.get_request_counter(
        "policy-a",
        &Endpoint::Actions,
        &RequestType::Unary,
        &status,
        &error_type,
    )
}

fn deadline_count(metrics: &Metrics, deadline: &str) -> u64 {
    metrics.get_request_deadline_count("policy-a", &Endpoint::Actions, deadline)
}

/// A scripted policy worker: sends a handshake, echoes every binary frame
/// except `hold` (which it leaves unanswered), and
/// reacts to text commands (`close` closes with a code, `fail` errors, `bye`
/// ends the stream).
struct ScriptedWorker {
    contexts: Mutex<Vec<dynamo_runtime::engine::Context>>,
}

impl ScriptedWorker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            contexts: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<Annotated<ActionFrame>>, anyhow::Error>
    for ScriptedWorker
{
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<Annotated<ActionFrame>>> {
        let context = input.context();
        self.contexts.lock().unwrap().push(context.clone());
        let (requests, _) = input.into_parts();
        let mut requests = requests.take().expect("request stream taken once");
        let output = stream! {
            yield Annotated::from_data(ActionFrame::binary(b"handshake".to_vec()));
            while let Some(frame) = requests.next().await {
                match (frame.kind, frame.data.as_ref()) {
                    (ActionFrameKind::Binary, b"hold") => {}
                    (ActionFrameKind::Binary, data) => {
                        let mut reply = b"echo:".to_vec();
                        reply.extend_from_slice(data);
                        yield Annotated::from_data(ActionFrame::binary(reply));
                    }
                    (ActionFrameKind::Text, b"close") => {
                        yield Annotated::from_data(ActionFrame {
                            kind: ActionFrameKind::Close,
                            data: Default::default(),
                            code: Some(4000),
                            reason: Some("policy closed".to_string()),
                        });
                        return;
                    }
                    (ActionFrameKind::Text, b"fail") => {
                        yield Annotated::from_error("worker failure");
                        return;
                    }
                    (ActionFrameKind::Text, b"bye") => return,
                    (ActionFrameKind::Text, data) => {
                        yield Annotated::from_data(ActionFrame::text(data.to_vec()));
                    }
                    (ActionFrameKind::Close, _) => return,
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(output), context))
    }
}

/// Run `relay` over scripted client messages; the socket stays open after them
/// unless `then_close` ends it. Returns the close frame and what was written.
async fn run_relay(
    engine: ActionBidirectionalEngine,
    client: Vec<Message>,
    then_close: bool,
) -> (Option<Message>, Vec<Message>) {
    let written = Arc::new(Mutex::new(Vec::new()));
    let sink_written = written.clone();
    let outgoing = futures::sink::unfold((), move |(), message: Message| {
        let written = sink_written.clone();
        async move {
            written.lock().unwrap().push(message);
            Ok::<_, axum::Error>(())
        }
    });
    tokio::pin!(outgoing);
    let scripted = futures::stream::iter(client.into_iter().map(Ok));
    let close = if then_close {
        let mut incoming = scripted;
        relay(&mut incoming, &mut outgoing, engine, &action_requests(None)).await
    } else {
        let mut incoming = scripted.chain(futures::stream::pending());
        relay(&mut incoming, &mut outgoing, engine, &action_requests(None)).await
    };
    let written = written.lock().unwrap().clone();
    (close, written)
}

fn close_parts(message: Option<Message>) -> Option<(u16, String)> {
    match message {
        Some(Message::Close(Some(frame))) => Some((frame.code, frame.reason.to_string())),
        Some(other) => panic!("expected a close frame, got {other:?}"),
        None => None,
    }
}

#[tokio::test]
async fn relays_frames_unchanged_in_order_until_the_worker_ends() {
    let (close, written) = run_relay(
        ScriptedWorker::new(),
        vec![
            Message::Binary(vec![0x81, 0xa1, 0x61, 0x01].into()),
            Message::Ping(Vec::new().into()),
            Message::Text("status".into()),
            Message::Binary(Vec::new().into()),
            Message::Text("bye".into()),
        ],
        false,
    )
    .await;
    // The worker ending its stream is a normal close (idle timeout, for one).
    assert_eq!(close_parts(close), None);
    assert_eq!(
        written,
        vec![
            Message::Binary(b"handshake".to_vec().into()),
            Message::Binary(b"echo:\x81\xa1\x61\x01".to_vec().into()),
            Message::Text("status".into()),
            Message::Binary(b"echo:".to_vec().into()),
        ]
    );
}

#[tokio::test]
async fn worker_close_frame_sets_the_close_code_and_reason() {
    let (close, written) = run_relay(
        ScriptedWorker::new(),
        vec![Message::Text("close".into())],
        false,
    )
    .await;
    assert_eq!(
        close_parts(close),
        Some((4000, "policy closed".to_string()))
    );
    assert_eq!(written, vec![Message::Binary(b"handshake".to_vec().into())]);
}

#[tokio::test]
async fn worker_stream_error_closes_with_internal_error() {
    let (close, _) = run_relay(
        ScriptedWorker::new(),
        vec![Message::Text("fail".into())],
        false,
    )
    .await;
    assert_eq!(
        close_parts(close),
        Some((close_code::ERROR, "worker stream failed".to_string()))
    );
}

#[tokio::test]
async fn client_disconnect_stops_the_worker() {
    let worker = ScriptedWorker::new();
    let (close, _) = run_relay(
        worker.clone(),
        vec![Message::Binary(b"obs".to_vec().into())],
        true,
    )
    .await;
    assert_eq!(close_parts(close), None);
    let contexts = worker.contexts.lock().unwrap();
    assert_eq!(contexts.len(), 1);
    assert!(
        contexts[0].is_stopped(),
        "worker must learn the client left"
    );
}

#[tokio::test]
async fn oversize_message_closes_with_1009_like_the_reference_server() {
    let oversize = axum::Error::new(WebSocketError::Capacity(CapacityError::MessageTooLong {
        size: MAX_CLIENT_MESSAGE_BYTES + 1,
        max_size: MAX_CLIENT_MESSAGE_BYTES,
    }));

    let outgoing = futures::sink::unfold((), |(), _: Message| async { Ok::<_, axum::Error>(()) });
    tokio::pin!(outgoing);
    let mut incoming = Box::pin(
        futures::stream::once(async move { Err::<Message, _>(oversize) })
            .chain(futures::stream::pending()),
    );
    let close = relay(
        &mut incoming,
        &mut outgoing,
        ScriptedWorker::new(),
        &action_requests(None),
    )
    .await;
    assert_eq!(
        close_parts(close),
        Some((
            close_code::SIZE,
            "frame exceeds limit of 16777216 bytes".to_string()
        ))
    );
}

#[tokio::test]
async fn each_observation_is_a_request_but_the_handshake_and_text_are_not() {
    let outgoing = futures::sink::unfold((), |(), _: Message| async { Ok::<_, axum::Error>(()) });
    tokio::pin!(outgoing);
    let mut incoming = futures::stream::iter(
        [
            Message::Binary(b"obs-1".to_vec().into()),
            Message::Text("status".into()),
            Message::Binary(b"obs-2".to_vec().into()),
            Message::Text("bye".into()),
        ]
        .map(Ok),
    )
    .chain(futures::stream::pending());
    let requests = action_requests(Some(Duration::from_secs(60)));
    relay(
        &mut incoming,
        &mut outgoing,
        ScriptedWorker::new(),
        &requests,
    )
    .await;
    // Four frames were written (handshake, two echoes, one text); two are replies.
    let metrics = &requests.metrics;
    assert_eq!(completed(metrics, "success", "none"), 2);
    assert_eq!(metrics.get_inflight_count("policy-a"), 0);
    assert_eq!(deadline_count(metrics, DEADLINE_MET), 2);
    assert_eq!(deadline_count(metrics, DEADLINE_MISSED), 0);
}

/// A policy that sends its handshake only after the first observation has
/// reached it, then ends without answering.
struct LateHandshake;

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<Annotated<ActionFrame>>, anyhow::Error>
    for LateHandshake
{
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<Annotated<ActionFrame>>> {
        let context = input.context();
        let (requests, _) = input.into_parts();
        let mut requests = requests.take().expect("request stream taken once");
        let output = stream! {
            requests.next().await;
            yield Annotated::from_data(ActionFrame::binary(b"handshake".to_vec()));
        };
        Ok(ResponseStream::new(Box::pin(output), context))
    }
}

/// Relay `client` messages (the socket stays open after them unless
/// `then_close`) and return the metrics the session recorded.
async fn relay_metrics(
    engine: ActionBidirectionalEngine,
    client: Vec<Message>,
    then_close: bool,
) -> Arc<Metrics> {
    let outgoing = futures::sink::unfold((), |(), _: Message| async { Ok::<_, axum::Error>(()) });
    tokio::pin!(outgoing);
    let requests = action_requests(Some(Duration::from_secs(60)));
    let scripted = futures::stream::iter(client.into_iter().map(Ok));
    if then_close {
        let mut incoming = scripted;
        relay(&mut incoming, &mut outgoing, engine, &requests).await;
    } else {
        let mut incoming = scripted.chain(futures::stream::pending());
        relay(&mut incoming, &mut outgoing, engine, &requests).await;
    }
    requests.metrics.clone()
}

#[tokio::test]
async fn the_handshake_does_not_answer_an_observation_sent_before_it() {
    let metrics = relay_metrics(
        Arc::new(LateHandshake),
        vec![Message::Binary(b"obs".to_vec().into())],
        false,
    )
    .await;
    assert_eq!(completed(&metrics, "success", "none"), 0);
    assert_eq!(deadline_count(&metrics, DEADLINE_MET), 0);
    // The policy ended without answering it.
    assert_eq!(completed(&metrics, "error", "internal"), 1);
    assert_eq!(metrics.get_inflight_count("policy-a"), 0);
}

#[tokio::test]
async fn a_request_open_when_the_client_leaves_is_cancelled() {
    let metrics = relay_metrics(
        ScriptedWorker::new(),
        vec![Message::Binary(b"hold".to_vec().into())],
        true,
    )
    .await;
    assert_eq!(completed(&metrics, "error", "cancelled"), 1);
    assert_eq!(completed(&metrics, "error", "internal"), 0);
    assert_eq!(metrics.get_inflight_count("policy-a"), 0);
}

#[tokio::test]
async fn a_request_open_when_the_worker_fails_or_closes_is_an_internal_error() {
    for command in ["fail", "close", "bye"] {
        let metrics = relay_metrics(
            ScriptedWorker::new(),
            vec![
                Message::Binary(b"obs".to_vec().into()),
                Message::Binary(b"hold".to_vec().into()),
                Message::Text(command.into()),
            ],
            false,
        )
        .await;
        assert_eq!(completed(&metrics, "success", "none"), 1, "{command}");
        assert_eq!(completed(&metrics, "error", "internal"), 1, "{command}");
        assert_eq!(completed(&metrics, "error", "cancelled"), 0, "{command}");
        assert_eq!(metrics.get_inflight_count("policy-a"), 0, "{command}");
    }
}

#[test]
fn an_observation_left_unanswered_is_a_cancelled_request() {
    let requests = action_requests(Some(Duration::from_secs(60)));
    // What `relay` does when the connection ends with a request still open.
    drop(requests.arrived());
    let metrics = &requests.metrics;
    assert_eq!(completed(metrics, "error", "cancelled"), 1);
    assert_eq!(completed(metrics, "success", "none"), 0);
    assert_eq!(metrics.get_inflight_count("policy-a"), 0);
    assert_eq!(deadline_count(metrics, DEADLINE_MET), 0);
}

#[tokio::test]
async fn replies_are_counted_against_the_session_deadline() {
    let requests = action_requests(Some(Duration::from_millis(20)));
    requests.replied(requests.arrived());
    let late = requests.arrived();
    assert_eq!(requests.metrics.get_inflight_count("policy-a"), 1);
    tokio::time::sleep(Duration::from_millis(40)).await;
    requests.replied(late);
    assert_eq!(deadline_count(&requests.metrics, DEADLINE_MET), 1);
    assert_eq!(deadline_count(&requests.metrics, DEADLINE_MISSED), 1);
    assert_eq!(completed(&requests.metrics, "success", "none"), 2);

    // A session that states no deadline is counted as neither.
    let requests = action_requests(None);
    requests.replied(requests.arrived());
    assert_eq!(deadline_count(&requests.metrics, DEADLINE_MET), 0);
    assert_eq!(deadline_count(&requests.metrics, DEADLINE_MISSED), 0);
    assert_eq!(completed(&requests.metrics, "success", "none"), 1);
}

#[test]
fn session_id_and_deadline_come_from_headers_or_the_query() {
    let query = |raw: &str| -> RobotOpenPiQuery {
        let uri: axum::http::Uri = format!("http://frontend{ROBOT_OPENPI_PATH}?{raw}")
            .parse()
            .unwrap();
        Query::try_from_uri(&uri).unwrap().0
    };
    let mut headers = HeaderMap::new();

    let session = Session::new(&headers, query("model=policy-a"), None);
    assert!(session.id.starts_with("conn-"), "a session is always named");
    assert_eq!(session.model.as_deref(), Some("policy-a"));
    assert_eq!(session.deadline, None);

    // What an OpenPI client can set: the URL.
    let session = Session::new(&headers, query("session_id=robot-7&deadline_ms=500"), None);
    assert_eq!(session.id, "robot-7");
    assert_eq!(session.deadline, Some(Duration::from_millis(500)));

    // Headers, as on other Dynamo requests, win over the query.
    headers.insert(HEADER_DYNAMO_SESSION_ID, "robot-9".parse().unwrap());
    headers.insert(HEADER_ACTION_DEADLINE_MS, "250".parse().unwrap());
    let session = Session::new(&headers, query("session_id=robot-7&deadline_ms=500"), None);
    assert_eq!(session.id, "robot-9");
    assert_eq!(session.deadline, Some(Duration::from_millis(250)));

    // The frontend's configured deadline applies when the client states none,
    // and a client's own deadline wins over it.
    let configured = Some(Duration::from_millis(800));
    assert_eq!(
        Session::new(&HeaderMap::new(), query(""), configured).deadline,
        configured
    );
    assert_eq!(
        Session::new(&HeaderMap::new(), query("deadline_ms=500"), configured).deadline,
        Some(Duration::from_millis(500))
    );

    // A value that is not a positive whole number is ignored wherever it is,
    // and does not hide a usable one.
    let mut headers = HeaderMap::new();
    headers.insert(HEADER_ACTION_DEADLINE_MS, "0".parse().unwrap());
    assert_eq!(
        Session::new(&headers, query("deadline_ms=500"), configured).deadline,
        Some(Duration::from_millis(500))
    );
    for raw in ["deadline_ms=abc", "deadline_ms=-1", "deadline_ms="] {
        assert_eq!(
            Session::new(&HeaderMap::new(), query(raw), configured).deadline,
            configured,
            "{raw}"
        );
    }

    // A deadline that is not a positive number is no deadline.
    headers.insert(HEADER_ACTION_DEADLINE_MS, "soon".parse().unwrap());
    assert_eq!(Session::new(&headers, query(""), None).deadline, None);
    assert_eq!(
        Session::new(&HeaderMap::new(), query("deadline_ms=0"), None).deadline,
        None
    );
}

#[test]
fn shared_payload_keeps_worker_msgpack_wire_format() {
    let frame = ActionFrame::binary(vec![0, 255]);
    let wire = b"\x82\xa4kind\xa6binary\xa4data\xc4\x02\x00\xff";
    assert_eq!(rmp_serde::to_vec_named(&frame).unwrap(), wire);
    assert_eq!(rmp_serde::from_slice::<ActionFrame>(wire).unwrap(), frame);
}

#[test]
fn engine_selection_uses_the_named_model_or_the_only_one() {
    let manager = ModelManager::new();
    assert!(select_engine(&manager, None).is_none(), "no policy served");
    assert!(select_engine(&manager, Some("policy-a")).is_none());

    manager
        .add_action_model("policy-a", "0", ScriptedWorker::new())
        .unwrap();
    assert!(
        select_engine(&manager, None).is_some(),
        "sole policy is the default"
    );
    assert!(select_engine(&manager, Some("policy-a")).is_some());
    assert!(select_engine(&manager, Some("policy-b")).is_none());

    manager
        .add_action_model("policy-b", "0", ScriptedWorker::new())
        .unwrap();
    assert!(
        select_engine(&manager, None).is_none(),
        "two policies need ?model="
    );
    assert!(select_engine(&manager, Some("policy-b")).is_some());
    assert_eq!(manager.list_action_models(), vec!["policy-a", "policy-b"]);

    manager.remove_action_model("policy-a").unwrap();
    assert!(select_engine(&manager, None).is_some());
}
