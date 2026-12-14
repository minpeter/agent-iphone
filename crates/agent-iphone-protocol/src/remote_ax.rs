// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HyunSeob (adapted from HyunSeob/iphone-cli; remains under the MIT License)

//! Live subscription to the iPhone's accessibility tree over `remoteAXService` (DTX).
//!
//! Connects directly to `com.apple.accessibility.axAuditDaemon.remoteAXService`
//! on the active RSD tunnel and exchanges raw DTX `Message` frames (skipping the
//! capability handshake that hangs on `axauditd`), mirroring `src/agent_iphone/remote_ax.py`
//! and `HyunSeob/iphone-cli`'s `src/device/ax.rs` (MIT).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use idevice::dvt::message::{Aux, AuxValue, Message, MessageHeader, PayloadHeader};
use idevice::provider::RsdProvider;
use idevice::rsd::RsdHandshake;
use tokio::io::{AsyncWriteExt, WriteHalf};
use tokio::sync::{Mutex, Notify};
use tracing::{debug, warn};

use crate::ax_tree::{self, AxAction, AxAnswer, AxPayload, AxScreen, Dump, DumpKind, ObjKey};
use crate::error::{ProtocolError, ProtocolResult};

pub const REMOTE_AX_SERVICE: &str = "com.apple.accessibility.axAuditDaemon.remoteAXService";
const SELECTOR_SUBSCRIBE: &str = "clientNeedsAccessibility:";
const SELECTOR_PUSH: &str = "processDataFromRemoteDevice:";
const SELECTOR_ASK: &str = "processDataFromHost:";

/// Minimum delay before a dump counts as answering a fresh request (matches `remote_ax.py`).
pub const ANSWER_AT_LEAST: Duration = Duration::from_millis(700);
/// Wait before re-requesting a dump if silent.
pub const ASK_AGAIN: Duration = Duration::from_millis(6500);
/// Overall reading timeout.
pub const READ_TIMEOUT: Duration = Duration::from_secs(14);
/// Wait for the second pass (`additional` dump with identifiers/hints).
pub const SECOND_PASS_WAIT: Duration = Duration::from_millis(2500);
/// Default cached reading reuse age.
pub const REUSE_MAX_AGE: Duration = Duration::from_millis(1500);

/// Options controlling [`RemoteAxConnection::read_dump_with_options`] and
/// [`RemoteAxConnection::read_screen_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxReadOptions {
    pub max_age: Option<Duration>,
    pub full: bool,
    /// When `true`, return immediately after `InitialDump` without waiting for `Additional` pass.
    pub initial_dump_only: bool,
    pub include_offscreen: bool,
    pub raw: bool,
    pub timeout: Duration,
}

impl Default for AxReadOptions {
    fn default() -> Self {
        Self {
            max_age: Some(REUSE_MAX_AGE),
            full: true,
            initial_dump_only: false,
            include_offscreen: false,
            raw: false,
            timeout: READ_TIMEOUT,
        }
    }
}

impl AxReadOptions {
    /// Fast `InitialDump`-only preset (skips the 2.5s `Additional` attribute walk).
    pub const fn fast_initial_dump(timeout: Duration) -> Self {
        Self {
            max_age: None,
            full: false,
            initial_dump_only: true,
            include_offscreen: false,
            raw: false,
            timeout,
        }
    }
}

#[derive(Default)]
struct AxState {
    seq: u64,
    initial: Option<Dump>,
    initial_at: Option<Instant>,
    mutated_at: Option<Instant>,
    asked_at: Option<Instant>,
    answer_due: bool,
    unparsed: u64,
    empty: u64,
    full_seq: u64,
    full: Option<Dump>,
    answers: VecDeque<(Instant, AxAnswer)>,
}

/// One live DTX connection to `remoteAXService` and its background reader task.
pub struct RemoteAxConnection {
    writer: Arc<Mutex<WriteHalf<Box<dyn idevice::ReadWrite>>>>,
    state: Arc<Mutex<AxState>>,
    notify: Arc<Notify>,
    closed: Arc<AtomicBool>,
    next_id: AtomicU32,
    opened: Instant,
    reader_task: tokio::task::JoinHandle<()>,
}

impl RemoteAxConnection {
    /// Open `remoteAXService` on the given RSD handshake + provider and subscribe immediately.
    pub async fn open(
        handshake: &RsdHandshake,
        provider: &mut impl RsdProvider,
        timeout: Duration,
    ) -> ProtocolResult<Self> {
        let svc = handshake.services.get(REMOTE_AX_SERVICE).ok_or_else(|| {
            ProtocolError::AxUnavailable(format!(
                "The phone does not advertise {REMOTE_AX_SERVICE}. Enable Developer Mode and mount the Developer Disk Image."
            ))
        })?;
        let port = svc.port;

        let stream = tokio::time::timeout(timeout, provider.connect_to_service_port(port))
            .await
            .map_err(|_| {
                ProtocolError::AxTimeout(format!(
                    "Timed out connecting to {REMOTE_AX_SERVICE} on port {port}"
                ))
            })?
            .map_err(|e| ProtocolError::AxUnavailable(e.to_string()))?;

        let (mut reader, writer) = tokio::io::split(stream);
        let writer = Arc::new(Mutex::new(writer));
        let state = Arc::new(Mutex::new(AxState::default()));
        let notify = Arc::new(Notify::new());
        let closed = Arc::new(AtomicBool::new(false));

        let state_bg = Arc::clone(&state);
        let notify_bg = Arc::clone(&notify);
        let closed_bg = Arc::clone(&closed);

        let reader_task = tokio::spawn(async move {
            loop {
                match Message::from_reader(&mut reader).await {
                    Ok(msg) => {
                        let selector = msg
                            .data
                            .as_ref()
                            .and_then(plist::Value::as_string)
                            .unwrap_or("");
                        if selector == SELECTOR_PUSH {
                            let arrived = Instant::now();
                            if let Some(payload_bytes) = extract_push_buffer(&msg) {
                                match ax_tree::parse_payload(&payload_bytes) {
                                    Ok(AxPayload::Dump(dump)) => {
                                        let mut st = state_bg.lock().await;
                                        accept_dump(&mut st, dump, arrived);
                                    }
                                    Ok(AxPayload::Answer(ans)) => {
                                        let mut st = state_bg.lock().await;
                                        if st.answers.len() >= 32 {
                                            st.answers.pop_front();
                                        }
                                        st.answers.push_back((arrived, ans));
                                    }
                                    Ok(AxPayload::Notification(_)) => {}
                                    Err(err) => {
                                        debug!("remoteAXService payload parse failed: {err}");
                                        let mut st = state_bg.lock().await;
                                        st.unparsed += 1;
                                    }
                                }
                                notify_bg.notify_waiters();
                            }
                        }
                    }
                    Err(err) => {
                        debug!("remoteAXService reader ended: {err}");
                        break;
                    }
                }
            }
            closed_bg.store(true, Ordering::SeqCst);
            notify_bg.notify_waiters();
        });

        let conn = Self {
            writer,
            state,
            notify,
            closed,
            next_id: AtomicU32::new(1),
            opened: Instant::now(),
            reader_task,
        };
        conn.subscribe().await?;
        {
            let mut st = conn.state.lock().await;
            st.asked_at = Some(conn.opened);
            st.answer_due = true;
        }
        Ok(conn)
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Mark cached AX snapshots taken before now as stale after a mutating UI action
    /// so follow-up `phone_find` / `phone_read` calls never return pre-tap state.
    pub async fn invalidate_cache(&self) {
        let mut st = self.state.lock().await;
        st.mutated_at = Some(Instant::now());
    }

    async fn send_invoke(&self, selector: &str, aux_values: Vec<AuxValue>) -> ProtocolResult<()> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let header = MessageHeader::new(0, 1, id, 0, 0, false);
        let msg = Message::new(
            header,
            PayloadHeader::method_invocation(),
            Some(Aux::from_values(aux_values)),
            Some(plist::Value::String(selector.to_string())),
        );
        let bytes = msg.serialize();
        let mut w = self.writer.lock().await;
        w.write_all(&bytes).await?;
        w.flush().await?;
        Ok(())
    }

    async fn subscribe(&self) -> ProtocolResult<()> {
        self.send_invoke(
            SELECTOR_SUBSCRIBE,
            vec![AuxValue::archived_value(plist::Value::Boolean(true))],
        )
        .await
    }

    /// Best-effort unsubscribe (`clientNeedsAccessibility:(false)`) before dropping a stalled stream.
    pub async fn unsubscribe(&self) -> ProtocolResult<()> {
        self.send_invoke(
            SELECTOR_SUBSCRIBE,
            vec![AuxValue::archived_value(plist::Value::Boolean(false))],
        )
        .await
    }

    /// Ask the phone for a fresh accessibility dump.
    pub async fn request(&self) -> ProtocolResult<Instant> {
        self.subscribe().await?;
        let now = Instant::now();
        let mut st = self.state.lock().await;
        st.asked_at = Some(now);
        st.answer_due = true;
        Ok(now)
    }

    /// Ask one attribute of one element (`processDataFromHost:`).
    pub async fn ask(
        &self,
        key: ObjKey,
        attribute: i64,
        timeout: Duration,
    ) -> ProtocolResult<Option<crate::ax_archive::KaValue>> {
        let req_bytes = ax_tree::attribute_request(key, attribute)?;
        let asked = Instant::now();
        self.send_invoke(SELECTOR_ASK, vec![AuxValue::primitive_buffer(req_bytes)])
            .await?;
        let deadline = asked + timeout;
        let val = wait_on_state(&self.state, &self.notify, deadline, |st| {
            if let Some(pos) = st.answers.iter().position(|(at, ans)| {
                *at >= asked && ans.attribute == attribute && ans.key == Some(key)
            }) {
                let (_, ans) = st.answers.remove(pos).unwrap();
                return std::ops::ControlFlow::Break(Some(ans.value));
            }
            if self.is_closed() {
                return std::ops::ControlFlow::Break(None);
            }
            std::ops::ControlFlow::Continue(deadline)
        })
        .await;
        Ok(val.flatten())
    }

    /// Read a screen dump, optionally reusing a cached reading younger than `max_age`
    /// and optionally waiting for the `additional` second pass (`full = true`).
    pub async fn read_dump(
        &self,
        max_age: Option<Duration>,
        full: bool,
        timeout: Duration,
    ) -> ProtocolResult<(u64, Dump)> {
        let started = Instant::now();
        let deadline = started + timeout;

        // Check cached reading first
        let mut got: Option<(u64, Dump)> = None;
        if let Some(limit) = max_age {
            let st = self.state.lock().await;
            if let (Some(dump), Some(at)) = (&st.initial, st.initial_at) {
                if cache_is_fresh(at, st.mutated_at, Instant::now(), limit) {
                    got = Some((st.seq, dump.clone()));
                }
            }
        }

        if got.is_none() {
            let (mut asked_at, mut seq_before_ask) = {
                let st = self.state.lock().await;
                if st.initial.is_none() && self.opened.elapsed() < ASK_AGAIN {
                    (self.opened, st.seq)
                } else {
                    let seq_now = st.seq;
                    drop(st);
                    (self.request().await?, seq_now)
                }
            };

            while Instant::now() < deadline {
                let earliest = asked_at + ANSWER_AT_LEAST;
                let step_deadline = (asked_at + ASK_AGAIN).min(deadline);
                got = wait_on_state(&self.state, &self.notify, step_deadline, |st| {
                    let now = Instant::now();
                    let mut have_early_post_ask = false;
                    if let (Some(dump), Some(at)) = (&st.initial, st.initial_at) {
                        match classify_fresh_dump(
                            st.seq,
                            seq_before_ask,
                            at,
                            asked_at,
                            earliest,
                            now,
                        ) {
                            FreshDumpDecision::Accept => {
                                return std::ops::ControlFlow::Break(Some((st.seq, dump.clone())));
                            }
                            FreshDumpDecision::WaitSettle => {
                                have_early_post_ask = true;
                            }
                            FreshDumpDecision::WaitNext => {}
                        }
                    }
                    if self.is_closed() {
                        return std::ops::ControlFlow::Break(None);
                    }
                    let wait_until = if have_early_post_ask {
                        step_deadline.min(earliest)
                    } else {
                        step_deadline
                    };
                    std::ops::ControlFlow::Continue(wait_until)
                })
                .await
                .flatten();
                if got.is_some() || self.is_closed() || Instant::now() >= deadline {
                    break;
                }
                seq_before_ask = self.state.lock().await.seq;
                asked_at = self.request().await?;
            }
        }

        let (seq, dump) = match got {
            Some(pair) => pair,
            None => {
                let st = self.state.lock().await;
                return Err(ProtocolError::AxTimeout(format!(
                    "No accessibility tree within {} ms ({} empty, {} unparsed)",
                    started.elapsed().as_millis(),
                    st.empty,
                    st.unparsed
                )));
            }
        };

        if !full {
            return Ok((seq, dump));
        }

        let full_deadline = (Instant::now() + SECOND_PASS_WAIT).min(deadline);
        let merged = wait_on_state(&self.state, &self.notify, full_deadline, |st| {
            if st.full_seq == seq {
                if let Some(merged) = &st.full {
                    return std::ops::ControlFlow::Break(Some(merged.clone()));
                }
            }
            if st.seq > seq || self.is_closed() {
                return std::ops::ControlFlow::Break(None);
            }
            std::ops::ControlFlow::Continue(full_deadline)
        })
        .await
        .flatten();
        Ok((seq, merged.unwrap_or(dump)))
    }

    /// Perform a native AX action (`requestType = 7`) on `key` via `processDataFromHost:`.
    pub async fn perform_action(
        &self,
        key: ObjKey,
        action: AxAction,
        parameters: Option<plist::Value>,
        timeout: Duration,
    ) -> ProtocolResult<Option<crate::ax_archive::KaValue>> {
        let req_bytes = ax_tree::action_request(key, action, parameters)?;
        let asked = Instant::now();
        self.send_invoke(SELECTOR_ASK, vec![AuxValue::primitive_buffer(req_bytes)])
            .await?;
        self.invalidate_cache().await;
        self.wait_for_answer(key, asked, timeout).await
    }

    /// Mutate an accessibility attribute (`requestType = 8`, `SetAttribute`) on `key` via `processDataFromHost:`.
    pub async fn set_attribute(
        &self,
        key: ObjKey,
        attribute: i64,
        value: plist::Value,
        timeout: Duration,
    ) -> ProtocolResult<Option<crate::ax_archive::KaValue>> {
        let req_bytes = ax_tree::set_attribute_request(key, attribute, value)?;
        let asked = Instant::now();
        self.send_invoke(SELECTOR_ASK, vec![AuxValue::primitive_buffer(req_bytes)])
            .await?;
        self.invalidate_cache().await;
        self.wait_for_answer(key, asked, timeout).await
    }

    async fn wait_for_answer(
        &self,
        key: ObjKey,
        asked: Instant,
        timeout: Duration,
    ) -> ProtocolResult<Option<crate::ax_archive::KaValue>> {
        let deadline = asked + timeout;
        let val = wait_on_state(&self.state, &self.notify, deadline, |st| {
            if let Some(pos) = st
                .answers
                .iter()
                .position(|(at, ans)| *at >= asked && ans.key == Some(key))
            {
                let (_, ans) = st.answers.remove(pos).unwrap();
                return std::ops::ControlFlow::Break(Some(ans.value));
            }
            if self.is_closed() {
                return std::ops::ControlFlow::Break(None);
            }
            std::ops::ControlFlow::Continue(deadline)
        })
        .await;
        Ok(val.flatten())
    }

    /// Read a screen dump with explicit [`AxReadOptions`], including fast `initial_dump_only` mode.
    pub async fn read_dump_with_options(
        &self,
        options: AxReadOptions,
    ) -> ProtocolResult<(u64, Dump)> {
        let want_full = options.full && !options.initial_dump_only;
        self.read_dump(options.max_age, want_full, options.timeout)
            .await
    }

    /// Read and build a structured `AxScreen` with explicit [`AxReadOptions`].
    pub async fn read_screen_with_options(
        &self,
        options: AxReadOptions,
    ) -> ProtocolResult<(u64, AxScreen)> {
        let (seq, dump) = self.read_dump_with_options(options).await?;
        let screen = ax_tree::build_screen(&dump, options.include_offscreen, options.raw);
        Ok((seq, screen))
    }

    /// Fast one-shot `InitialDump` reader that consumes the connection and closes immediately
    /// after receiving the first `InitialDump` (skipping the `Additional` second pass).
    pub async fn read_initial_dump_fast(
        self,
        timeout: Duration,
        include_offscreen: bool,
        raw: bool,
    ) -> ProtocolResult<(u64, AxScreen)> {
        let res = self
            .read_screen_with_options(AxReadOptions {
                max_age: None,
                full: false,
                initial_dump_only: true,
                include_offscreen,
                raw,
                timeout,
            })
            .await;
        self.close();
        res
    }

    /// Read and build a structured `AxScreen`.
    pub async fn read_screen(
        &self,
        max_age: Option<Duration>,
        full: bool,
        include_offscreen: bool,
        raw: bool,
    ) -> ProtocolResult<(u64, AxScreen)> {
        let (seq, dump) = self.read_dump(max_age, full, READ_TIMEOUT).await?;
        let screen = ax_tree::build_screen(&dump, include_offscreen, raw);
        Ok((seq, screen))
    }

    pub fn close(self) {
        self.closed.store(true, Ordering::SeqCst);
        self.reader_task.abort();
    }
}

impl Drop for RemoteAxConnection {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        self.reader_task.abort();
    }
}

fn extract_push_buffer(msg: &Message) -> Option<Vec<u8>> {
    let aux = msg.aux.as_ref()?;
    for val in &aux.values {
        if let Some(buf) = find_buffer_in_aux(val) {
            return Some(buf);
        }
    }
    None
}

fn find_buffer_in_aux(val: &AuxValue) -> Option<Vec<u8>> {
    match val {
        AuxValue::Array(bytes) if !bytes.is_empty() => Some(bytes.clone()),
        AuxValue::PrimitiveDictionary(entries) => {
            for (_, vals) in entries {
                for v in vals {
                    if let Some(found) = find_buffer_in_aux(v) {
                        return Some(found);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn accept_dump(state: &mut AxState, dump: Dump, arrived: Instant) {
    if dump.elements.is_empty() || dump.applications.is_empty() {
        state.empty += 1;
        return;
    }
    match dump.kind {
        DumpKind::Initial => {
            state.seq += 1;
            let answers = state.answer_due
                && state
                    .asked_at
                    .map(|asked| arrived >= asked + ANSWER_AT_LEAST)
                    .unwrap_or(false);
            if answers {
                state.answer_due = false;
            }
            state.initial = Some(dump);
            state.initial_at = Some(arrived);
        }
        DumpKind::Additional | DumpKind::Other => {
            if let Some(initial) = &state.initial {
                if initial.same_elements(&dump) {
                    let mut merged = initial.clone();
                    merged.absorb(&dump);
                    state.full = Some(merged);
                    state.full_seq = state.seq;
                }
            } else {
                warn!("received additional AX dump before initial dump");
            }
        }
    }
}

fn cache_is_fresh(
    captured_at: Instant,
    mutated_at: Option<Instant>,
    now: Instant,
    max_age: Duration,
) -> bool {
    now.saturating_duration_since(captured_at) <= max_age
        && mutated_at.is_none_or(|m| captured_at > m)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FreshDumpDecision {
    /// Dump is fresh and settled; return immediately.
    Accept,
    /// A new dump arrived after `asked_at` but before `earliest`; wait until `earliest` so any
    /// follow-up post-animation dump can supersede it, then accept instead of stalling for `ASK_AGAIN`.
    WaitSettle,
    /// No fresh post-ask dump yet; keep waiting until `step_deadline`.
    WaitNext,
}

/// Waits until `check` returns `ControlFlow::Break(value)` or `deadline` expires.
///
/// Registers and enables the `Notify::notified()` future *before* locking `state`
/// on every iteration so a concurrent `notify_waiters()` called immediately after
/// unlocking `state` (before polling `notified`) is never lost.
async fn wait_on_state<S, T, F>(
    state: &Mutex<S>,
    notify: &Notify,
    deadline: Instant,
    mut check: F,
) -> Option<T>
where
    F: FnMut(&mut S) -> std::ops::ControlFlow<T, Instant>,
{
    loop {
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let wait_until = {
            let mut guard = state.lock().await;
            match check(&mut guard) {
                std::ops::ControlFlow::Break(val) => return Some(val),
                std::ops::ControlFlow::Continue(until) => until.min(deadline),
            }
        };

        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        if now >= wait_until {
            continue;
        }
        let _ = tokio::time::timeout(wait_until - now, notified).await;
    }
}

fn classify_fresh_dump(
    seq: u64,
    seq_before_ask: u64,
    arrived: Instant,
    asked_at: Instant,
    earliest: Instant,
    now: Instant,
) -> FreshDumpDecision {
    if arrived >= earliest {
        return FreshDumpDecision::Accept;
    }
    if seq > seq_before_ask && arrived >= asked_at {
        if now >= earliest {
            FreshDumpDecision::Accept
        } else {
            FreshDumpDecision::WaitSettle
        }
    } else {
        FreshDumpDecision::WaitNext
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_warm_ax_reply_settles_without_stalling() {
        let asked_at = Instant::now();
        let earliest = asked_at + ANSWER_AT_LEAST;
        // Fast reply arrives 150ms after ask (before ANSWER_AT_LEAST = 700ms).
        let fast_arrived = asked_at + Duration::from_millis(150);

        // Immediately at 150ms: wait out the settle window so any follow-up dump can arrive.
        assert_eq!(
            classify_fresh_dump(11, 10, fast_arrived, asked_at, earliest, fast_arrived),
            FreshDumpDecision::WaitSettle
        );

        // Once the settle window elapses (700ms) with no superseding dump: accept immediately!
        assert_eq!(
            classify_fresh_dump(11, 10, fast_arrived, asked_at, earliest, earliest),
            FreshDumpDecision::Accept
        );

        // Pre-ask stale dump (seq unchanged) must never be accepted early.
        assert_eq!(
            classify_fresh_dump(10, 10, asked_at, asked_at, earliest, earliest),
            FreshDumpDecision::WaitNext
        );

        // Dump arriving at or after `earliest` is accepted immediately.
        let late_arrived = earliest + Duration::from_millis(50);
        assert_eq!(
            classify_fresh_dump(12, 10, late_arrived, asked_at, earliest, late_arrived),
            FreshDumpDecision::Accept
        );
    }

    #[test]
    fn cache_freshness_rejects_snapshots_captured_before_mutation() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_millis(200);
        let t2 = t0 + Duration::from_millis(400);
        let limit = Duration::from_millis(1500);

        // Without mutation, a 200ms-old snapshot is fresh.
        assert!(cache_is_fresh(t0, None, t1, limit));
        // After a mutating action at t1, the pre-mutation snapshot at t0 is stale even within max_age.
        assert!(!cache_is_fresh(t0, Some(t1), t2, limit));
        // A post-mutation snapshot at t2 (> t1) is fresh again.
        assert!(cache_is_fresh(
            t2,
            Some(t1),
            t2 + Duration::from_millis(100),
            limit
        ));
    }

    #[tokio::test]
    async fn wait_on_state_does_not_lose_concurrent_notify_waiters() {
        let state = Arc::new(Mutex::new(false));
        let notify = Arc::new(Notify::new());
        let unlocked = Arc::new(Notify::new());

        let state_bg = Arc::clone(&state);
        let notify_bg = Arc::clone(&notify);
        let unlocked_bg = Arc::clone(&unlocked);

        // Producer updates state and calls `notify_waiters()` immediately once
        // the waiter drops the lock after its first check.
        let producer = tokio::spawn(async move {
            unlocked_bg.notified().await;
            {
                let mut guard = state_bg.lock().await;
                *guard = true;
            }
            notify_bg.notify_waiters();
        });

        let started = Instant::now();
        let mut first_check = true;
        let result = wait_on_state(&state, &notify, started + Duration::from_secs(5), |ready| {
            if *ready {
                std::ops::ControlFlow::Break(true)
            } else {
                if first_check {
                    first_check = false;
                    unlocked.notify_one();
                }
                std::ops::ControlFlow::Continue(started + Duration::from_secs(5))
            }
        })
        .await;

        producer.await.unwrap();
        assert_eq!(result, Some(true));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "wakeup should not stall on lost notify_waiters() (took {:?})",
            started.elapsed()
        );
    }
}
