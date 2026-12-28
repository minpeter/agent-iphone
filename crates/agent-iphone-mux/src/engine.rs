//! Background mux engine for one attached device.
//!
//! [`MuxSession`](crate::session::MuxSession) drives reads inline, which is right
//! for probing but wrong for a daemon: clients need to read and write
//! concurrently while the USB link keeps draining. This module moves the session
//! into a task and exposes channel-based connections over it.
//!
//! Architecture:
//!
//! * a **reader task** owns the bulk IN endpoint and forwards raw chunks, so the
//!   engine loop never holds a mutable borrow of the device while waiting on a
//!   command;
//! * the **engine task** owns the bulk OUT endpoint, the frame decoder and the
//!   fake-TCP connection table, and multiplexes everything onto one `select!`;
//! * each fake-TCP connection becomes a [`MuxChannel`] — a bounded inbound queue
//!   plus a handle for outbound bytes.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::error::MuxError;
use crate::frame::{
    FrameDecoder, MAX_TCP_PAYLOAD_V2, MUX_MAGIC, MUX_PROTO_CONTROL, MUX_PROTO_TCP,
    MUX_PROTO_VERSION, MuxHeader, MuxPacket, MuxVersion, TCP_WINDOW, TcpHeader, USB_MRU,
    VersionHeader, is_accepted_magic, tcp_flags,
};
use crate::usb::UsbMuxDevice;

/// Number of concurrent inbound USB bulk read transfers kept in flight.
const RX_LOOPS: usize = 3;
/// Raw chunks the reader task may buffer before it stops draining the device.
const CHUNK_QUEUE: usize = 16;
/// Inbound segments buffered per connection towards a client.
const CONN_QUEUE: usize = 128;
/// Maximum consecutive recoverable frame decode errors before aborting the engine.
const MAX_CONSECUTIVE_FRAME_ERRORS: usize = 64;
/// Maximum time to wait for a device's initial handshake response.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Coalesce up to this many in-order data segments before emitting an immediate ACK
/// (RFC 1122 delayed-ACK style).
const ACK_COALESCE_SEGMENTS: u32 = 2;
/// Always emit an immediate ACK once this many inbound payload bytes are unacked.
const ACK_COALESCE_BYTES: u32 = 32_768;
/// Maximum delay before flushing a pending coalesced ACK when no outbound data
/// piggybacks it and no second segment arrives.
const ACK_DELAY: Duration = Duration::from_millis(2);
/// Upper bound on per-connection overflow bytes buffered when an in-flight USB
/// segment races with our zero-window ACK. Exceeding this resets the connection
/// with `RST` instead of silently dropping bytes.
const MAX_OVERFLOW_BYTES: usize = (TCP_WINDOW as usize) * 2;
/// Minimum scaled window delta (25% of `TCP_WINDOW`) before emitting a proactive
/// window-update ACK on a non-zero window.
const WINDOW_UPDATE_MIN_DELTA: u16 = (TCP_WINDOW >> 10) as u16;

/// Commands accepted by the engine task.
pub(crate) enum Command {
    /// Open a fake-TCP connection to a device port.
    Connect {
        /// Device port to reach.
        port: u16,
        /// Fulfilled once the device acknowledges, or resets, the `SYN`.
        reply: oneshot::Sender<Result<MuxChannel, String>>,
    },
    /// Send bytes to the device on an established connection.
    Send {
        /// Host-side port.
        source_port: u16,
        /// Bytes to transmit.
        data: Vec<u8>,
        /// Fulfilled once the bytes are on the wire.
        reply: Option<oneshot::Sender<Result<(), String>>>,
    },
    /// Half-close the host-to-device write side (`FIN|ACK`), keeping inbound open.
    HalfClose {
        /// Host-side port.
        source_port: u16,
    },
    /// Tear a connection down.
    Close {
        /// Host-side port.
        source_port: u16,
    },
}

/// Live connection state owned by the engine.
#[derive(Debug)]
struct Connection {
    dest_port: u16,
    tx_seq: u32,
    rx_seq: u32,
    /// Peer's advertised receive window (bounds our outbound sends).
    rx_window: u32,
    inbound: Option<mpsc::Sender<Bytes>>,
    /// Bounded overflow buffer for in-flight inbound segments that arrive right
    /// as `inbound` fills (while our `window = 0` ACK is in flight).
    overflow: VecDeque<Bytes>,
    overflow_bytes: usize,
    /// Set when the peer sent `FIN` while `overflow` still had unread bytes;
    /// once `overflow` drains into `inbound`, the connection is removed so the
    /// client observes EOF strictly after all buffered data.
    peer_fin_received: bool,
    /// Flag shared with [`MuxChannel`] / [`MuxReceiver`] so client reads wake
    /// the engine whenever backpressure or overflow is active.
    window_watch: Option<Arc<AtomicBool>>,
    /// Last host receive window (`bytes >> 8`) advertised to the device.
    last_advertised_window: u16,
    /// Whether an in-order data segment is awaiting a coalesced ACK.
    ack_pending: bool,
    unacked_segments: u32,
    unacked_bytes: u32,
    /// Present while the `SYN` is still in flight.
    pending_connect: Option<oneshot::Sender<Result<MuxChannel, String>>>,
}

/// Copyable view of a connection, so the engine never holds a borrow across an
/// `await` (the pending `oneshot::Sender` is not `Clone`).
#[derive(Debug, Clone, Copy)]
struct ConnView {
    dest_port: u16,
    tx_seq: u32,
    connecting: bool,
}

/// Send parameters computed by [`TcpState::plan_send`].
#[derive(Debug, Clone, Copy)]
struct SendPlan {
    dest_port: u16,
    tx_seq: u32,
    rx_seq: u32,
    chunk_size: usize,
    advertised_window: u16,
}

/// Side effects produced by [`TcpState::handle_inbound`] for the transport loop
/// to perform without holding borrows across `.await`.
struct InboundEffect {
    outbound_header: Option<TcpHeader>,
    connect_ready: Option<(oneshot::Sender<Result<MuxChannel, String>>, MuxChannel)>,
}

/// Pure fake-TCP connection table separated from USB I/O so flow control,
/// `FIN` teardown, backpressure, ACK coalescing, and port-wrap allocation can
/// be unit-tested.
#[derive(Debug)]
struct TcpState {
    next_source_port: u16,
    connections: BTreeMap<u16, Connection>,
    conn_queue_cap: usize,
    max_overflow_bytes: usize,
    window_notify: Arc<Notify>,
}

impl TcpState {
    fn new(seed_port: u16, window_notify: Arc<Notify>) -> Self {
        Self::with_limits(seed_port, CONN_QUEUE, MAX_OVERFLOW_BYTES, window_notify)
    }

    #[cfg(test)]
    fn with_queue_cap(seed_port: u16, conn_queue_cap: usize) -> Self {
        Self::with_limits(
            seed_port,
            conn_queue_cap,
            MAX_OVERFLOW_BYTES,
            Arc::new(Notify::new()),
        )
    }

    fn with_limits(
        seed_port: u16,
        conn_queue_cap: usize,
        max_overflow_bytes: usize,
        window_notify: Arc<Notify>,
    ) -> Self {
        Self {
            next_source_port: seed_port.max(1),
            connections: BTreeMap::new(),
            conn_queue_cap: conn_queue_cap.max(1),
            max_overflow_bytes,
            window_notify,
        }
    }

    /// Computes the dynamic host receive window (`bytes >> 8`) to advertise to
    /// the device based on available client channel and overflow capacity.
    fn advertised_window_for(conn: &Connection, conn_queue_cap: usize) -> u16 {
        if !conn.overflow.is_empty() {
            return 0;
        }
        let Some(inbound) = conn.inbound.as_ref() else {
            return (TCP_WINDOW >> 8) as u16;
        };
        let free_slots = inbound.capacity();
        if free_slots == 0 {
            return 0;
        }
        let max_slots = conn_queue_cap.max(1);
        let scaled_bytes =
            (u64::from(TCP_WINDOW) * free_slots.min(max_slots) as u64) / max_slots as u64;
        ((scaled_bytes >> 8) as u16).max(1)
    }

    /// Current dynamic host receive window (`bytes >> 8`) for `source_port`.
    fn advertised_window(&self, source_port: u16) -> u16 {
        self.connections
            .get(&source_port)
            .map_or((TCP_WINDOW >> 8) as u16, |c| {
                Self::advertised_window_for(c, self.conn_queue_cap)
            })
    }

    /// Allocates the next unused host-side port in `1..=u16::MAX`, skipping
    /// any port still present in `self.connections` on wraparound.
    fn allocate_source_port(&mut self) -> Option<u16> {
        for _ in 0..u16::MAX {
            let candidate = self.next_source_port.max(1);
            self.next_source_port = candidate.wrapping_add(1).max(1);
            if !self.connections.contains_key(&candidate) {
                return Some(candidate);
            }
        }
        None
    }

    /// Registers a new outbound `SYN` attempt and returns the `SYN` header.
    fn start_connect(
        &mut self,
        dest_port: u16,
        reply: oneshot::Sender<Result<MuxChannel, String>>,
    ) -> Result<(u16, TcpHeader), oneshot::Sender<Result<MuxChannel, String>>> {
        let Some(source_port) = self.allocate_source_port() else {
            return Err(reply);
        };
        let mut connection = Connection::new(dest_port);
        connection.pending_connect = Some(reply);
        self.connections.insert(source_port, connection);

        let syn = TcpHeader {
            source_port,
            dest_port,
            seq: 0,
            ack: 0,
            flags: tcp_flags::SYN,
            window: (TCP_WINDOW >> 8) as u16,
            checksum: 0,
            urgent: 0,
        };
        Ok((source_port, syn))
    }

    /// Looks up send parameters for `source_port`, rejecting a zero peer window.
    fn plan_send(&self, source_port: u16, data_len: usize) -> Result<Option<SendPlan>, MuxError> {
        let conn = self
            .connections
            .get(&source_port)
            .ok_or(MuxError::UnknownConnection(source_port))?;
        if data_len == 0 {
            return Ok(None);
        }
        if conn.rx_window == 0 {
            return Err(MuxError::Other(format!(
                "peer receive window is zero on host port {source_port}"
            )));
        }
        let window_cap = usize::try_from(conn.rx_window).unwrap_or(MAX_TCP_PAYLOAD_V2);
        let chunk_size = MAX_TCP_PAYLOAD_V2.min(window_cap);
        let advertised_window = Self::advertised_window_for(conn, self.conn_queue_cap);
        Ok(Some(SendPlan {
            dest_port: conn.dest_port,
            tx_seq: conn.tx_seq,
            rx_seq: conn.rx_seq,
            chunk_size,
            advertised_window,
        }))
    }

    fn advance_tx_seq(&mut self, source_port: u16, delta: u32) {
        if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.tx_seq = entry.tx_seq.wrapping_add(delta);
        }
    }

    /// Clears any pending coalesced ACK after an outbound segment has already
    /// piggybacked `rx_seq` and `window`.
    fn record_ack_sent(&mut self, source_port: u16, window: u16) {
        if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.ack_pending = false;
            entry.unacked_segments = 0;
            entry.unacked_bytes = 0;
            entry.last_advertised_window = window;
        }
    }

    /// True if at least one connection has a deferred coalesced ACK waiting for
    /// the delayed-ACK flush timer.
    fn has_pending_acks(&self) -> bool {
        self.connections.values().any(|c| c.ack_pending)
    }

    /// Emits one coalesced ACK header per connection with pending unacked data.
    fn take_pending_acks(&mut self) -> Vec<TcpHeader> {
        let cap = self.conn_queue_cap;
        let mut out = Vec::new();
        for (&source_port, entry) in &mut self.connections {
            if !entry.ack_pending {
                continue;
            }
            let window = Self::advertised_window_for(entry, cap);
            entry.ack_pending = false;
            entry.unacked_segments = 0;
            entry.unacked_bytes = 0;
            entry.last_advertised_window = window;
            out.push(TcpHeader {
                source_port,
                dest_port: entry.dest_port,
                seq: entry.tx_seq,
                ack: entry.rx_seq,
                flags: tcp_flags::ACK,
                window,
                checksum: 0,
                urgent: 0,
            });
        }
        out
    }

    /// Flushes any buffered overflow segments into freed client channel slots
    /// and emits window-update ACKs (or `RST` if a client dropped its receiver)
    /// when a previously throttled/zero window opens up.
    fn flush_overflow_and_window_updates(&mut self) -> Vec<TcpHeader> {
        let cap = self.conn_queue_cap;
        let half_window = ((TCP_WINDOW >> 8) as u16) / 2;
        let mut outbound = Vec::new();
        let mut to_reset = Vec::new();
        let mut to_remove_after_fin = Vec::new();

        for (&source_port, entry) in &mut self.connections {
            if entry.pending_connect.is_some() {
                continue;
            }

            // Drain any queued overflow segments into newly freed channel slots.
            if let Some(inbound) = entry.inbound.as_ref() {
                while let Some(front) = entry.overflow.pop_front() {
                    let len = front.len();
                    match inbound.try_send(front) {
                        Ok(()) => {
                            entry.overflow_bytes = entry.overflow_bytes.saturating_sub(len);
                        }
                        Err(mpsc::error::TrySendError::Full(unsent)) => {
                            entry.overflow.push_front(unsent);
                            break;
                        }
                        Err(mpsc::error::TrySendError::Closed(_)) => {
                            entry.overflow.clear();
                            entry.overflow_bytes = 0;
                            to_reset.push(source_port);
                            break;
                        }
                    }
                }
            }

            if to_reset.last() == Some(&source_port) {
                continue;
            }

            // If peer already sent FIN and overflow is now empty, remove the
            // connection so dropping `inbound` delivers clean EOF after data.
            if entry.peer_fin_received && entry.overflow.is_empty() {
                to_remove_after_fin.push(source_port);
                continue;
            }

            let new_window = Self::advertised_window_for(entry, cap);
            let reopened_from_zero = entry.last_advertised_window == 0 && new_window > 0;
            let grew_significantly = new_window > entry.last_advertised_window
                && new_window.saturating_sub(entry.last_advertised_window)
                    >= WINDOW_UPDATE_MIN_DELTA;

            if reopened_from_zero || grew_significantly {
                entry.last_advertised_window = new_window;
                entry.ack_pending = false;
                entry.unacked_segments = 0;
                entry.unacked_bytes = 0;
                outbound.push(TcpHeader {
                    source_port,
                    dest_port: entry.dest_port,
                    seq: entry.tx_seq,
                    ack: entry.rx_seq,
                    flags: tcp_flags::ACK,
                    window: new_window,
                    checksum: 0,
                    urgent: 0,
                });
            }

            if entry.overflow.is_empty() && new_window >= half_window {
                if let Some(watch) = entry.window_watch.as_ref() {
                    watch.store(false, Ordering::Release);
                }
            }
        }

        for port in to_remove_after_fin {
            self.connections.remove(&port);
        }
        for port in to_reset {
            if let Some(rst) = self.close(port) {
                outbound.push(rst);
            }
        }

        outbound
    }

    /// Builds a `FIN|ACK` header to half-close the host->device direction while
    /// preserving the connection entry so remaining device->host bytes still drain.
    fn half_close(&mut self, source_port: u16) -> Option<TcpHeader> {
        let cap = self.conn_queue_cap;
        let entry = self.connections.get_mut(&source_port)?;
        let window = Self::advertised_window_for(entry, cap);
        let header = TcpHeader {
            source_port,
            dest_port: entry.dest_port,
            seq: entry.tx_seq,
            ack: entry.rx_seq,
            flags: tcp_flags::FIN | tcp_flags::ACK,
            window,
            checksum: 0,
            urgent: 0,
        };
        entry.tx_seq = entry.tx_seq.wrapping_add(1);
        entry.ack_pending = false;
        entry.unacked_segments = 0;
        entry.unacked_bytes = 0;
        entry.last_advertised_window = window;
        Some(header)
    }

    /// Removes `source_port` and builds a `RST` header for teardown.
    fn close(&mut self, source_port: u16) -> Option<TcpHeader> {
        let connection = self.connections.remove(&source_port)?;
        Some(TcpHeader {
            source_port,
            dest_port: connection.dest_port,
            seq: connection.tx_seq,
            ack: connection.rx_seq,
            flags: tcp_flags::RST,
            window: 0,
            checksum: 0,
            urgent: 0,
        })
    }

    /// Processes an inbound fake-TCP segment from the device.
    fn handle_inbound(
        &mut self,
        header: TcpHeader,
        mut data: Bytes,
        commands_tx: &mpsc::Sender<Command>,
    ) -> InboundEffect {
        let source_port = header.dest_port;
        let Some(view) = self.connections.get(&source_port).map(Connection::view) else {
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        };
        if view.dest_port != header.source_port {
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        }

        // Reset: fail a pending connect, or drop an established connection.
        if header.has(tcp_flags::RST) {
            if let Some(connection) = self.connections.remove(&source_port) {
                if let Some(reply) = connection.pending_connect {
                    let _ = reply.send(Err(format!(
                        "device refused connection to port {}",
                        connection.dest_port
                    )));
                }
            }
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        }

        // SYN|ACK completes the three-way handshake.
        if header.has(tcp_flags::SYN) && header.has(tcp_flags::ACK) {
            let tx_seq = view.tx_seq.wrapping_add(1);
            let rx_seq = header.seq.wrapping_add(1);
            let peer_window = u32::from(header.window) << 8;
            let (inbound_tx, inbound_rx) = mpsc::channel(self.conn_queue_cap);
            let window_watch = Arc::new(AtomicBool::new(false));
            let window = (TCP_WINDOW >> 8) as u16;
            let reply = match self.connections.get_mut(&source_port) {
                Some(entry) => {
                    entry.tx_seq = tx_seq;
                    entry.rx_seq = rx_seq;
                    entry.rx_window = peer_window;
                    entry.inbound = Some(inbound_tx);
                    entry.window_watch = Some(Arc::clone(&window_watch));
                    entry.last_advertised_window = window;
                    entry.pending_connect.take()
                }
                None => None,
            };

            let ack = TcpHeader {
                source_port,
                dest_port: view.dest_port,
                seq: tx_seq,
                ack: rx_seq,
                flags: tcp_flags::ACK,
                window,
                checksum: 0,
                urgent: 0,
            };

            let connect_ready = reply.map(|r| {
                (
                    r,
                    MuxChannel {
                        source_port,
                        dest_port: view.dest_port,
                        inbound: inbound_rx,
                        commands: commands_tx.clone(),
                        window_watch,
                        window_notify: Arc::clone(&self.window_notify),
                    },
                )
            });

            return InboundEffect {
                outbound_header: Some(ack),
                connect_ready,
            };
        }

        if view.connecting {
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        }

        // Always track the peer's advertised receive window on established segments.
        let peer_window = u32::from(header.window) << 8;
        let expected_seq = match self.connections.get_mut(&source_port) {
            Some(entry) => {
                entry.rx_window = peer_window;
                entry.rx_seq
            }
            None => {
                return InboundEffect {
                    outbound_header: None,
                    connect_ready: None,
                };
            }
        };

        let is_fin = header.has(tcp_flags::FIN);
        if data.is_empty() && !is_fin {
            // Pure acknowledgement (window already updated above).
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        }

        // Validate sequence continuity strictly before delivering bytes or
        // advancing `rx_seq`. Never unconditionally overwrite `rx_seq` across a
        // forward gap, which would silently corrupt the stream.
        let seq_diff = header.seq.wrapping_sub(expected_seq) as i32;
        if seq_diff > 0 {
            tracing::warn!(
                source_port,
                expected_seq,
                got_seq = header.seq,
                gap = seq_diff,
                "unexpected TCP sequence gap; resetting connection to prevent silent stream corruption"
            );
            let rst = self.close(source_port);
            return InboundEffect {
                outbound_header: rst,
                connect_ready: None,
            };
        }
        if seq_diff < 0 {
            let already_have = expected_seq.wrapping_sub(header.seq) as usize;
            if already_have > data.len() || (already_have == data.len() && !is_fin) {
                // Pure duplicate of already-acknowledged bytes: re-ACK current
                // `expected_seq` and dynamic window without duplicating data.
                let cap = self.conn_queue_cap;
                let window = if let Some(entry) = self.connections.get_mut(&source_port) {
                    let w = Self::advertised_window_for(entry, cap);
                    entry.last_advertised_window = w;
                    entry.ack_pending = false;
                    entry.unacked_segments = 0;
                    entry.unacked_bytes = 0;
                    w
                } else {
                    0
                };
                return InboundEffect {
                    outbound_header: Some(TcpHeader {
                        source_port,
                        dest_port: view.dest_port,
                        seq: view.tx_seq,
                        ack: expected_seq,
                        flags: tcp_flags::ACK,
                        window,
                        checksum: 0,
                        urgent: 0,
                    }),
                    connect_ready: None,
                };
            }
            // Partial overlap retransmission: trim the already-received prefix.
            data = data.slice(already_have..);
        }

        // Deliver accepted payload without silent drops. Opportunistically
        // flush any earlier overflow first; if the client channel is full,
        // buffer the in-flight segment into the bounded overflow queue and
        // advertise `window = 0`. If even the overflow safety cap is exceeded,
        // reset the connection cleanly with `RST`.
        let accepted_len = data.len();
        if !data.is_empty() {
            let cap_limit = self.max_overflow_bytes;
            let mut reset_needed = false;
            if let Some(entry) = self.connections.get_mut(&source_port) {
                if let Some(inbound) = entry.inbound.as_ref() {
                    // Drain any previously buffered overflow first to preserve strict FIFO order.
                    while let Some(front) = entry.overflow.pop_front() {
                        let flen = front.len();
                        match inbound.try_send(front) {
                            Ok(()) => {
                                entry.overflow_bytes = entry.overflow_bytes.saturating_sub(flen);
                            }
                            Err(mpsc::error::TrySendError::Full(unsent)) => {
                                entry.overflow.push_front(unsent);
                                break;
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => {
                                reset_needed = true;
                                break;
                            }
                        }
                    }

                    if !reset_needed {
                        if entry.overflow.is_empty() {
                            match inbound.try_send(data) {
                                Ok(()) => {}
                                Err(mpsc::error::TrySendError::Full(unsent)) => {
                                    if entry.overflow_bytes.saturating_add(unsent.len())
                                        <= cap_limit
                                    {
                                        entry.overflow_bytes += unsent.len();
                                        entry.overflow.push_back(unsent);
                                        if let Some(watch) = entry.window_watch.as_ref() {
                                            watch.store(true, Ordering::Release);
                                        }
                                    } else {
                                        tracing::warn!(
                                            source_port,
                                            overflow_bytes = entry.overflow_bytes,
                                            incoming = unsent.len(),
                                            cap_limit,
                                            "client backpressure overflow cap exceeded; resetting connection"
                                        );
                                        reset_needed = true;
                                    }
                                }
                                Err(mpsc::error::TrySendError::Closed(_)) => {
                                    reset_needed = true;
                                }
                            }
                        } else if inbound.is_closed() {
                            reset_needed = true;
                        } else if entry.overflow_bytes.saturating_add(data.len()) <= cap_limit {
                            entry.overflow_bytes += data.len();
                            entry.overflow.push_back(data);
                            if let Some(watch) = entry.window_watch.as_ref() {
                                watch.store(true, Ordering::Release);
                            }
                        } else {
                            tracing::warn!(
                                source_port,
                                overflow_bytes = entry.overflow_bytes,
                                incoming = data.len(),
                                cap_limit,
                                "client backpressure overflow cap exceeded; resetting connection"
                            );
                            reset_needed = true;
                        }
                    }
                }
            }

            if reset_needed {
                let rst = self.close(source_port);
                return InboundEffect {
                    outbound_header: rst,
                    connect_ready: None,
                };
            }
        }

        let mut next_rx_seq = expected_seq.wrapping_add(accepted_len as u32);
        if is_fin {
            // FIN consumes one sequence number. If no overflow remains, drop
            // the entry immediately so the client gets EOF right after queued
            // segments; otherwise defer removal until overflow finishes draining.
            next_rx_seq = next_rx_seq.wrapping_add(1);
            let has_overflow = self
                .connections
                .get(&source_port)
                .is_some_and(|e| !e.overflow.is_empty());
            if has_overflow {
                let (tx_seq, dest_port) = match self.connections.get_mut(&source_port) {
                    Some(entry) => {
                        entry.rx_seq = next_rx_seq;
                        entry.peer_fin_received = true;
                        entry.ack_pending = false;
                        entry.unacked_segments = 0;
                        entry.unacked_bytes = 0;
                        entry.last_advertised_window = 0;
                        if let Some(watch) = entry.window_watch.as_ref() {
                            watch.store(true, Ordering::Release);
                        }
                        (entry.tx_seq, entry.dest_port)
                    }
                    None => (view.tx_seq, view.dest_port),
                };
                return InboundEffect {
                    outbound_header: Some(TcpHeader {
                        source_port,
                        dest_port,
                        seq: tx_seq,
                        ack: next_rx_seq,
                        flags: tcp_flags::FIN | tcp_flags::ACK,
                        window: 0,
                        checksum: 0,
                        urgent: 0,
                    }),
                    connect_ready: None,
                };
            }

            let window = self.advertised_window(source_port);
            let (tx_seq, dest_port) = match self.connections.remove(&source_port) {
                Some(entry) => (entry.tx_seq, entry.dest_port),
                None => (view.tx_seq, view.dest_port),
            };
            let fin_ack = TcpHeader {
                source_port,
                dest_port,
                seq: tx_seq,
                ack: next_rx_seq,
                flags: tcp_flags::FIN | tcp_flags::ACK,
                window,
                checksum: 0,
                urgent: 0,
            };
            return InboundEffect {
                outbound_header: Some(fin_ack),
                connect_ready: None,
            };
        }

        let cap = self.conn_queue_cap;
        let half_window = ((TCP_WINDOW >> 8) as u16) / 2;
        let outbound_header = if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.rx_seq = next_rx_seq;
            let new_window = Self::advertised_window_for(entry, cap);
            if new_window == 0 || new_window < half_window {
                if let Some(watch) = entry.window_watch.as_ref() {
                    watch.store(true, Ordering::Release);
                }
            }

            entry.unacked_segments = entry.unacked_segments.saturating_add(1);
            entry.unacked_bytes = entry.unacked_bytes.saturating_add(accepted_len as u32);
            entry.ack_pending = true;

            let window_dropped_sharply =
                new_window == 0 || new_window.saturating_mul(2) <= entry.last_advertised_window;
            let emit_now = window_dropped_sharply
                || entry.unacked_segments >= ACK_COALESCE_SEGMENTS
                || entry.unacked_bytes >= ACK_COALESCE_BYTES;

            if emit_now {
                entry.ack_pending = false;
                entry.unacked_segments = 0;
                entry.unacked_bytes = 0;
                entry.last_advertised_window = new_window;
                Some(TcpHeader {
                    source_port,
                    dest_port: entry.dest_port,
                    seq: entry.tx_seq,
                    ack: next_rx_seq,
                    flags: tcp_flags::ACK,
                    window: new_window,
                    checksum: 0,
                    urgent: 0,
                })
            } else {
                None
            }
        } else {
            None
        };

        InboundEffect {
            outbound_header,
            connect_ready: None,
        }
    }
}

impl Connection {
    fn view(&self) -> ConnView {
        ConnView {
            dest_port: self.dest_port,
            tx_seq: self.tx_seq,
            connecting: self.pending_connect.is_some(),
        }
    }

    fn new(dest_port: u16) -> Self {
        Self {
            dest_port,
            // The `SYN` is sent with sequence 0 and consumes one sequence
            // number, so the first data segment carries sequence 1 after `SYN|ACK`.
            tx_seq: 0,
            rx_seq: 0,
            rx_window: TCP_WINDOW,
            inbound: None,
            overflow: VecDeque::new(),
            overflow_bytes: 0,
            peer_fin_received: false,
            window_watch: None,
            last_advertised_window: (TCP_WINDOW >> 8) as u16,
            ack_pending: false,
            unacked_segments: 0,
            unacked_bytes: 0,
            pending_connect: None,
        }
    }
}

/// Drop guard that aborts the background mux engine task once the last
/// [`MuxEngine`] handle is dropped so no detached USB task ever leaks.
struct EngineTaskGuard {
    task: JoinHandle<()>,
}

impl Drop for EngineTaskGuard {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Handle to a running engine.
#[derive(Clone)]
pub struct MuxEngine {
    udid: String,
    location_id: u32,
    product_id: u16,
    commands: mpsc::Sender<Command>,
    task: Option<Arc<EngineTaskGuard>>,
}

impl std::fmt::Debug for MuxEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxEngine")
            .field("udid", &self.udid)
            .field("location_id", &format_args!("0x{:08x}", self.location_id))
            .finish_non_exhaustive()
    }
}

impl MuxEngine {
    /// Opens the device, completes the handshake and starts the engine task.
    ///
    /// # Errors
    ///
    /// Propagates transport and handshake failures.
    pub async fn spawn(udid: Option<&str>) -> Result<Self, MuxError> {
        let mut dev = UsbMuxDevice::open(udid).await?;
        let udid = dev.info.udid.clone();
        let location_id = dev.info.location_id;
        let product_id = dev.info.product_id;

        let negotiated = handshake(&mut dev).await?;
        tracing::info!(
            udid = %udid,
            mux = %format_args!("{}.{}", negotiated.handshake.major, negotiated.handshake.minor),
            resynchronised = negotiated.already_initialised,
            "mux handshake complete"
        );

        let (commands, command_rx) = mpsc::channel(64);
        let engine = Engine::new(dev, negotiated.decoder, commands.downgrade(), command_rx);
        let task = tokio::spawn(async move {
            if let Err(e) = engine.run().await {
                tracing::warn!(%e, "mux engine stopped");
            }
        });

        Ok(Self {
            udid,
            location_id,
            product_id,
            commands,
            task: Some(Arc::new(EngineTaskGuard { task })),
        })
    }

    /// True while the background mux engine task is still running.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        !self.commands.is_closed()
            && self
                .task
                .as_ref()
                .is_none_or(|guard| !guard.task.is_finished())
    }

    #[cfg(test)]
    pub(crate) fn from_test_channel(
        udid: String,
        location_id: u32,
        product_id: u16,
        commands: mpsc::Sender<Command>,
    ) -> Self {
        Self {
            udid,
            location_id,
            product_id,
            commands,
            task: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_test_channel_with_task(
        udid: String,
        location_id: u32,
        product_id: u16,
        commands: mpsc::Sender<Command>,
        task: JoinHandle<()>,
    ) -> Self {
        Self {
            udid,
            location_id,
            product_id,
            commands,
            task: Some(Arc::new(EngineTaskGuard { task })),
        }
    }

    /// Device UDID.
    #[must_use]
    pub fn udid(&self) -> &str {
        &self.udid
    }

    /// `usbmuxd`-style `LocationID`.
    #[must_use]
    pub fn location_id(&self) -> u32 {
        self.location_id
    }

    /// USB product id.
    #[must_use]
    pub fn product_id(&self) -> u16 {
        self.product_id
    }

    /// Connects to `port` on the device.
    ///
    /// # Errors
    ///
    /// Returns a string error when the device resets the connection or the
    /// engine has stopped.
    pub async fn connect(&self, port: u16) -> Result<MuxChannel, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.commands
            .send(Command::Connect {
                port,
                reply: reply_tx,
            })
            .await
            .map_err(|_| "mux engine has stopped".to_string())?;
        reply_rx
            .await
            .map_err(|_| "mux engine dropped the connect request".to_string())?
    }
}

/// A connection handed to a client.
pub struct MuxChannel {
    /// Host-side port identifying this connection.
    pub source_port: u16,
    /// Device-side port.
    pub dest_port: u16,
    inbound: mpsc::Receiver<Bytes>,
    commands: mpsc::Sender<Command>,
    window_watch: Arc<AtomicBool>,
    window_notify: Arc<Notify>,
}

impl std::fmt::Debug for MuxChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxChannel")
            .field("source_port", &self.source_port)
            .field("dest_port", &self.dest_port)
            .finish_non_exhaustive()
    }
}

impl MuxChannel {
    /// Splits the connection into its outbound and inbound halves so the two
    /// directions can be pumped concurrently.
    #[must_use]
    pub fn into_parts(self) -> (MuxSender, MuxReceiver) {
        (
            MuxSender {
                source_port: self.source_port,
                commands: self.commands,
            },
            MuxReceiver {
                inbound: self.inbound,
                window_watch: self.window_watch,
                window_notify: self.window_notify,
            },
        )
    }

    /// Sends `data` to the device.
    ///
    /// # Errors
    ///
    /// Returns a string error when the engine has stopped.
    pub async fn send(&self, data: &[u8]) -> Result<(), String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.commands
            .send(Command::Send {
                source_port: self.source_port,
                data: data.to_vec(),
                reply: Some(reply_tx),
            })
            .await
            .map_err(|_| "mux engine has stopped".to_string())?;
        reply_rx
            .await
            .map_err(|_| "mux engine dropped the send request".to_string())?
    }

    /// Waits for the next inbound chunk as a zero-copy [`Bytes`] buffer, or
    /// `None` when the connection closed.
    pub(crate) async fn recv_bytes(&mut self) -> Option<Bytes> {
        let chunk = self.inbound.recv().await?;
        if self.window_watch.load(Ordering::Acquire) {
            self.window_notify.notify_one();
        }
        Some(chunk)
    }

    /// Waits for the next inbound chunk, or `None` when the connection closed.
    pub async fn recv(&mut self) -> Option<Vec<u8>> {
        self.recv_bytes().await.map(|b| b.to_vec())
    }
}

#[cfg(test)]
impl MuxChannel {
    pub(crate) fn from_test_parts(
        source_port: u16,
        dest_port: u16,
        inbound: mpsc::Receiver<Bytes>,
        commands: mpsc::Sender<Command>,
    ) -> Self {
        Self {
            source_port,
            dest_port,
            inbound,
            commands,
            window_watch: Arc::new(AtomicBool::new(false)),
            window_notify: Arc::new(Notify::new()),
        }
    }
}

/// Outbound half of a [`MuxChannel`].
pub struct MuxSender {
    source_port: u16,
    commands: mpsc::Sender<Command>,
}

impl std::fmt::Debug for MuxSender {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxSender")
            .field("source_port", &self.source_port)
            .finish_non_exhaustive()
    }
}

impl MuxSender {
    /// Sends bytes to the device.
    ///
    /// # Errors
    ///
    /// Returns a string error when the engine has stopped or the connection is
    /// gone.
    pub async fn send(&self, data: &[u8]) -> Result<(), String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.commands
            .send(Command::Send {
                source_port: self.source_port,
                data: data.to_vec(),
                reply: Some(reply_tx),
            })
            .await
            .map_err(|_| "mux engine has stopped".to_string())?;
        reply_rx
            .await
            .map_err(|_| "mux engine dropped the send request".to_string())?
    }

    /// Sends a half-close (`FIN|ACK`) to the device without tearing down the
    /// inbound receive queue, allowing in-flight device replies to drain.
    pub async fn half_close(&self) {
        let _ = self
            .commands
            .send(Command::HalfClose {
                source_port: self.source_port,
            })
            .await;
    }

    /// Resets the connection on the device and forgets it.
    pub async fn close(&self) {
        let _ = self
            .commands
            .send(Command::Close {
                source_port: self.source_port,
            })
            .await;
    }
}

/// Inbound half of a [`MuxChannel`].
pub struct MuxReceiver {
    inbound: mpsc::Receiver<Bytes>,
    window_watch: Arc<AtomicBool>,
    window_notify: Arc<Notify>,
}

impl std::fmt::Debug for MuxReceiver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxReceiver").finish_non_exhaustive()
    }
}

impl MuxReceiver {
    /// Waits for the next inbound chunk as a zero-copy [`Bytes`] buffer, or
    /// `None` when the connection closed.
    pub(crate) async fn recv_bytes(&mut self) -> Option<Bytes> {
        let chunk = self.inbound.recv().await?;
        if self.window_watch.load(Ordering::Acquire) {
            self.window_notify.notify_one();
        }
        Some(chunk)
    }

    /// Waits for the next inbound chunk, or `None` when the connection closed.
    pub async fn recv(&mut self) -> Option<Vec<u8>> {
        self.recv_bytes().await.map(|b| b.to_vec())
    }
}

/// Result of the version exchange.
#[derive(Debug, Clone, Copy)]
pub struct Handshake {
    /// Protocol major version reported by the device.
    pub major: u32,
    /// Protocol minor version reported by the device.
    pub minor: u32,
}

/// Outcome of bringing a freshly claimed device up to protocol 2.
pub(crate) struct Negotiated {
    pub handshake: Handshake,
    /// Decoder carrying whatever the device had already sent.
    pub decoder: FrameDecoder,
    /// True when the device was already initialised by a previous host.
    pub already_initialised: bool,
}

/// How the device answered our version offer.
enum Reply {
    /// A normal version reply, consumed from the decoder.
    Version(VersionHeader),
    /// The device was already talking protocol 2; nothing was consumed.
    AlreadyInitialised,
}

/// Performs the version exchange and setup packet.
///
/// The device's mux state outlives our claim on the interface. When a previous
/// `agent-iphone` process exits, the phone stays in "protocol 2, setup sent"
/// mode, so a fresh claim that offers protocol 2.0 again is answered with
/// ordinary TCP traffic instead of a version reply. Treating that as an error
/// makes roughly every other invocation fail, so both starts are handled:
///
/// * a virgin device answers with a version packet, and we negotiate normally;
/// * an initialised device is detected by its first packet not being a version
///   packet, and we simply resynchronise: switch to 16-byte headers, send the
///   setup packet (which resets both sequence counters) and discard the noise
///   the device still had queued.
pub(crate) fn handshake<'a>(
    dev: &'a mut UsbMuxDevice,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Negotiated, MuxError>> + Send + 'a>>
{
    Box::pin(async move {
        dev.write_all(&MuxPacket::version(VersionHeader::HOST_OFFER))
            .await?;

        let mut decoder = FrameDecoder::new();
        let ep_in = dev
            .ep_in
            .as_mut()
            .ok_or_else(|| MuxError::Other("inbound endpoint already taken".into()))?;
        let reply = read_handshake_reply(&mut decoder, HANDSHAKE_TIMEOUT, ep_in).await?;

        let (handshake, already_initialised) = match reply {
            Reply::Version(version) => {
                if version.major != 1 && version.major != 2 {
                    return Err(MuxError::BadHandshake(format!(
                        "device speaks unsupported mux protocol {}.{}",
                        version.major, version.minor
                    )));
                }
                (
                    Handshake {
                        major: version.major,
                        minor: version.minor,
                    },
                    false,
                )
            }
            Reply::AlreadyInitialised => (Handshake { major: 2, minor: 0 }, true),
        };

        decoder.set_version(MuxVersion::V2);
        dev.write_all(&MuxPacket::setup_with_magic(MUX_MAGIC))
            .await?;

        if already_initialised {
            // Absorb whatever the device still had queued for the previous host.
            // No client is connected yet, so nothing real can be lost here.
            let drained = drain_stale(dev, &mut decoder).await;
            tracing::debug!(
                packets = drained,
                "device was already initialised; resynchronised without a version reply"
            );
        }

        Ok(Negotiated {
            handshake,
            decoder,
            already_initialised,
        })
    })
}

trait HandshakeChunkSource {
    async fn next_chunk(&mut self) -> Result<Vec<u8>, MuxError>;
}

impl HandshakeChunkSource for nusb::Endpoint<nusb::transfer::Bulk, nusb::transfer::In> {
    async fn next_chunk(&mut self) -> Result<Vec<u8>, MuxError> {
        read_chunk(self).await
    }
}

/// Reads chunks into `decoder` until [`classify_reply`] resolves or `timeout` elapses.
async fn read_handshake_reply<S: HandshakeChunkSource>(
    decoder: &mut FrameDecoder,
    timeout: Duration,
    source: &mut S,
) -> Result<Reply, MuxError> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(reply) = classify_reply(decoder)? {
            return Ok(reply);
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(MuxError::Timeout);
        }
        let chunk = tokio::time::timeout(remaining, source.next_chunk())
            .await
            .map_err(|_| MuxError::Timeout)??;
        decoder.extend_from_slice(&chunk);
    }
}

/// Decides what the device's first packet is, if enough bytes are buffered.
fn classify_reply(decoder: &mut FrameDecoder) -> Result<Option<Reply>, MuxError> {
    let prefix = decoder.peek(16);
    if prefix.len() < 8 {
        return Ok(None);
    }

    let protocol = u32::from_be_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
    if protocol != MUX_PROTO_VERSION {
        // Not a version reply: the device is already past the handshake.
        return Ok(Some(Reply::AlreadyInitialised));
    }

    // A version reply can use either header layout: 8 bytes from a virgin
    // device, 16 from one that already agreed on protocol 2.
    let uses_v2_header = prefix.len() >= 16
        && is_accepted_magic(u32::from_be_bytes([
            prefix[8], prefix[9], prefix[10], prefix[11],
        ]));

    let declared = u32::from_be_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
    let header_len = if uses_v2_header { 16 } else { 8 };
    if declared < header_len || decoder.buffered() < declared {
        return Ok(None);
    }

    decoder.set_version(if uses_v2_header {
        MuxVersion::V2
    } else {
        MuxVersion::V1
    });
    let Some(packet) = decoder.next_packet()? else {
        return Ok(None);
    };
    let version = VersionHeader::decode(&packet.payload)?;
    Ok(Some(Reply::Version(version)))
}

/// Reads and throws away queued packets for a short window.
async fn drain_stale(dev: &mut UsbMuxDevice, decoder: &mut FrameDecoder) -> usize {
    const SETTLE: std::time::Duration = std::time::Duration::from_millis(200);

    let mut discarded = 0usize;
    // Anything already buffered is stale by definition.
    while decoder.next_packet().ok().flatten().is_some() {
        discarded += 1;
    }

    while let Some(ep_in) = dev.ep_in.as_mut() {
        let Ok(chunk) = tokio::time::timeout(SETTLE, read_chunk(ep_in)).await else {
            break;
        };
        let Ok(chunk) = chunk else { break };
        decoder.extend_from_slice(&chunk);
        while decoder.next_packet().ok().flatten().is_some() {
            discarded += 1;
        }
    }
    discarded
}

/// The engine task state.
struct Engine {
    dev: UsbMuxDevice,
    decoder: FrameDecoder,
    magic: u32,
    mux_tx_seq: u16,
    mux_rx_seq: u16,
    tcp: TcpState,
    window_notify: Arc<Notify>,
    commands_tx: mpsc::WeakSender<Command>,
    commands: mpsc::Receiver<Command>,
    chunks: mpsc::Receiver<Result<Vec<u8>, String>>,
    reader: JoinHandle<()>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.reader.abort();
    }
}

impl Engine {
    fn new(
        mut dev: UsbMuxDevice,
        decoder: FrameDecoder,
        commands_tx: mpsc::WeakSender<Command>,
        commands: mpsc::Receiver<Command>,
    ) -> Self {
        // Move the IN endpoint into its own task so the engine loop never holds
        // a mutable borrow of the device while waiting on a command.
        let mut ep_in = dev.take_in();
        let (chunk_tx, chunks) = mpsc::channel(CHUNK_QUEUE);
        let reader = tokio::spawn(async move {
            loop {
                match read_chunk(&mut ep_in).await {
                    Ok(chunk) => {
                        if chunk_tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = chunk_tx.send(Err(e.to_string())).await;
                        break;
                    }
                }
            }
        });

        let window_notify = Arc::new(Notify::new());
        Self {
            dev,
            decoder,
            magic: MUX_MAGIC,
            // The USB mux v2 SETUP packet uses tx_seq=0, then subsequent packets start at 1.
            mux_tx_seq: 1,
            mux_rx_seq: 0xffff,
            // Start somewhere unpredictable: a device resynchronised from a
            // previous host may still deliver packets addressed to the ports
            // that host used, and reusing port 1 would hand that noise to a
            // brand-new connection.
            tcp: TcpState::new(seed_source_port(), Arc::clone(&window_notify)),
            window_notify,
            commands_tx,
            commands,
            chunks,
            reader,
        }
    }

    async fn run(mut self) -> Result<(), MuxError> {
        let mut consecutive_frame_errors = 0usize;
        let mut ack_deadline: Option<tokio::time::Instant> = None;
        loop {
            loop {
                match self.decoder.next_frame_bytes() {
                    Ok(Some((header, payload))) => {
                        consecutive_frame_errors = 0;
                        self.handle_packet(header, payload).await?;
                    }
                    Ok(None) => break,
                    Err(e) if e.is_recoverable() => {
                        consecutive_frame_errors += 1;
                        tracing::warn!(
                            error = %e,
                            consecutive_frame_errors,
                            buffered = self.decoder.buffered(),
                            "dropped corrupt mux frame prefix; resynchronising engine"
                        );
                        if consecutive_frame_errors >= MAX_CONSECUTIVE_FRAME_ERRORS {
                            self.reader.abort();
                            return Err(MuxError::Frame(e));
                        }
                    }
                    Err(e) => {
                        self.reader.abort();
                        return Err(MuxError::Frame(e));
                    }
                }
            }

            // Opportunistically drain already-queued USB IN chunks so
            // back-to-back segments coalesce ACKs cleanly before sleeping.
            let mut drained_more = false;
            while let Ok(chunk_res) = self.chunks.try_recv() {
                match chunk_res {
                    Ok(bytes) => {
                        self.decoder.extend_from_slice(&bytes);
                        drained_more = true;
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "usb read failed; engine exiting");
                        self.reader.abort();
                        return Ok(());
                    }
                }
            }
            if drained_more {
                continue;
            }

            if self.tcp.has_pending_acks() {
                ack_deadline.get_or_insert_with(|| tokio::time::Instant::now() + ACK_DELAY);
            } else {
                ack_deadline = None;
            }

            tokio::select! {
                command = self.commands.recv() => {
                    let Some(command) = command else { break };
                    self.handle_command(command).await?;
                }
                chunk = self.chunks.recv() => {
                    match chunk {
                        Some(Ok(bytes)) => self.decoder.extend_from_slice(&bytes),
                        Some(Err(e)) => {
                            tracing::warn!(error = %e, "usb read failed; engine exiting");
                            break;
                        }
                        None => break,
                    }
                }
                () = self.window_notify.notified() => {
                    for header in self.tcp.flush_overflow_and_window_updates() {
                        self.write_tcp(&header, &[]).await?;
                    }
                }
                () = async {
                    match ack_deadline {
                        Some(deadline) => tokio::time::sleep_until(deadline).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    ack_deadline = None;
                    for header in self.tcp.take_pending_acks() {
                        self.write_tcp(&header, &[]).await?;
                    }
                }
            }
        }

        self.reader.abort();
        Ok(())
    }

    async fn handle_command(&mut self, command: Command) -> Result<(), MuxError> {
        match command {
            Command::Connect { port, reply } => match self.tcp.start_connect(port, reply) {
                Ok((_source_port, syn)) => {
                    self.write_tcp(&syn, &[]).await?;
                }
                Err(reply) => {
                    let _ = reply.send(Err("all host mux ports are in use".to_string()));
                }
            },
            Command::Send {
                source_port,
                data,
                reply,
            } => {
                let result = self.send_data(source_port, &data).await;
                if let Some(reply) = reply {
                    let _ = reply.send(result.map_err(|e| e.to_string()));
                }
            }
            Command::HalfClose { source_port } => {
                if let Some(fin_ack) = self.tcp.half_close(source_port) {
                    self.write_tcp(&fin_ack, &[]).await?;
                }
            }
            Command::Close { source_port } => {
                if let Some(rst) = self.tcp.close(source_port) {
                    self.write_tcp(&rst, &[]).await?;
                }
            }
        }
        Ok(())
    }

    async fn send_data(&mut self, source_port: u16, data: &[u8]) -> Result<(), MuxError> {
        let Some(plan) = self.tcp.plan_send(source_port, data.len())? else {
            return Ok(());
        };
        let mut tx_seq = plan.tx_seq;

        for chunk in data.chunks(plan.chunk_size) {
            let header = TcpHeader {
                source_port,
                dest_port: plan.dest_port,
                seq: tx_seq,
                ack: plan.rx_seq,
                flags: tcp_flags::ACK,
                window: plan.advertised_window,
                checksum: 0,
                urgent: 0,
            };
            self.write_tcp(&header, chunk).await?;
            let delta = chunk.len() as u32;
            tx_seq = tx_seq.wrapping_add(delta);
            self.tcp.advance_tx_seq(source_port, delta);
            self.tcp
                .record_ack_sent(source_port, plan.advertised_window);
        }
        Ok(())
    }

    async fn handle_packet(&mut self, header: MuxHeader, payload: Bytes) -> Result<(), MuxError> {
        self.mux_rx_seq = header.rx_seq;
        if header.version == MuxVersion::V2 && header.magic != 0 {
            self.magic = header.magic;
        }

        match header.protocol {
            MUX_PROTO_CONTROL => {
                if let Some(kind) = payload.first() {
                    let text = String::from_utf8_lossy(&payload[1..]);
                    tracing::debug!(kind, message = %text, "device control message");
                }
                Ok(())
            }
            MUX_PROTO_TCP => {
                let Ok((tcp_header, tcp_header_len)) = TcpHeader::decode(&payload) else {
                    return Ok(());
                };
                self.handle_tcp(tcp_header, payload.slice(tcp_header_len..))
                    .await
            }
            _ => Ok(()),
        }
    }

    async fn handle_tcp(&mut self, header: TcpHeader, data: Bytes) -> Result<(), MuxError> {
        if !data.is_empty() {
            tracing::trace!(
                source_port = header.dest_port,
                seq = header.seq,
                len = data.len(),
                head = %hex_prefix(&data, 32),
                "inbound tcp data"
            );
        }

        let Some(commands_tx) = self.commands_tx.upgrade() else {
            return Ok(());
        };
        let effect = self.tcp.handle_inbound(header, data, &commands_tx);
        if let Some(outbound) = effect.outbound_header {
            self.write_tcp(&outbound, &[]).await?;
        }
        if let Some((reply, channel)) = effect.connect_ready {
            let _ = reply.send(Ok(channel));
        }
        Ok(())
    }

    async fn write_tcp(&mut self, header: &TcpHeader, payload: &[u8]) -> Result<(), MuxError> {
        let packet = MuxPacket::tcp_with_magic(
            header,
            payload,
            self.mux_tx_seq,
            self.mux_rx_seq,
            self.magic,
        );
        self.dev.write_all(&packet).await?;
        self.mux_tx_seq = self.mux_tx_seq.wrapping_add(1);
        Ok(())
    }
}

/// Pseudo-random first host-side port, so a resynchronised device cannot
/// deliver a previous host's queued packets to a fresh connection.
fn seed_source_port() -> u16 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    u16::try_from(nanos % 30_000 + 1_000).unwrap_or(1)
}

/// Hex-encodes at most `limit` bytes, for trace logging.
fn hex_prefix(bytes: &[u8], limit: usize) -> String {
    bytes
        .iter()
        .take(limit)
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Reads one bulk chunk from the IN endpoint, keeping several in flight
/// and recovering automatically from USB `TransferError::Stall` via `clear_halt()`.
async fn read_chunk(
    ep: &mut nusb::Endpoint<nusb::transfer::Bulk, nusb::transfer::In>,
) -> Result<Vec<u8>, MuxError> {
    crate::usb::read_in_chunk_with_stall_recovery(ep, RX_LOOPS, USB_MRU)
        .await
        .map_err(MuxError::Usb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn establish_conn(
        tcp: &mut TcpState,
        dest_port: u16,
        peer_window_scaled: u16,
        cmd_tx: &mpsc::Sender<Command>,
    ) -> (u16, MuxChannel) {
        let (reply_tx, mut reply_rx) = oneshot::channel();
        let (source_port, syn) = tcp.start_connect(dest_port, reply_tx).unwrap();
        assert_eq!(syn.source_port, source_port);
        assert!(syn.has(tcp_flags::SYN));

        let syn_ack = TcpHeader {
            source_port: dest_port,
            dest_port: source_port,
            seq: 100,
            ack: 1,
            flags: tcp_flags::SYN | tcp_flags::ACK,
            window: peer_window_scaled,
            ..TcpHeader::default()
        };
        let effect = tcp.handle_inbound(syn_ack, Bytes::new(), cmd_tx);
        let ack = effect.outbound_header.expect("SYN|ACK must produce ACK");
        assert!(ack.has(tcp_flags::ACK));
        assert_eq!(ack.ack, 101);
        let (tx, chan) = effect.connect_ready.expect("connect reply must be ready");
        tx.send(Ok(chan)).unwrap();
        let channel = reply_rx.try_recv().unwrap().unwrap();
        (source_port, channel)
    }

    #[test]
    fn port_allocation_skips_occupied_ports_on_wraparound() {
        let mut tcp = TcpState::new(u16::MAX, Arc::new(Notify::new()));
        let (r1, _rx1) = oneshot::channel();
        let (p1, _) = tcp.start_connect(62078, r1).unwrap();
        assert_eq!(p1, u16::MAX);

        let (r2, _rx2) = oneshot::channel();
        let (p2, _) = tcp.start_connect(62078, r2).unwrap();
        assert_eq!(p2, 1);

        // Wrap back to u16::MAX while port 1 is still active: must skip 1 and pick 2.
        tcp.next_source_port = 1;
        let (r3, _rx3) = oneshot::channel();
        let (p3, _) = tcp.start_connect(62078, r3).unwrap();
        assert_eq!(p3, 2);
        assert!(tcp.connections.contains_key(&1));
        assert!(tcp.connections.contains_key(&2));
    }

    #[tokio::test]
    async fn fin_ack_delivers_payload_closes_inbound_and_removes_entry() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(10, 4);
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        // Send a FIN|ACK carrying trailing payload bytes.
        let fin = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::FIN | tcp_flags::ACK,
            window: 0x200,
            ..TcpHeader::default()
        };
        let effect = tcp.handle_inbound(fin, Bytes::from_static(b"goodbye"), &cmd_tx);
        let reply = effect.outbound_header.expect("FIN must be acknowledged");
        assert!(reply.has(tcp_flags::FIN | tcp_flags::ACK));
        // 101 + 7 payload bytes + 1 FIN sequence number = 109.
        assert_eq!(reply.ack, 109);
        assert!(!tcp.connections.contains_key(&source_port));

        // Client receives payload then clean EOF (None).
        assert_eq!(channel.recv().await.as_deref(), Some(&b"goodbye"[..]));
        assert_eq!(channel.recv().await, None);
    }

    #[tokio::test]
    async fn empty_fin_ack_closes_connection_without_hanging() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(20, 4);
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        let fin = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::FIN | tcp_flags::ACK,
            window: 0x200,
            ..TcpHeader::default()
        };
        let effect = tcp.handle_inbound(fin, Bytes::new(), &cmd_tx);
        let reply = effect.outbound_header.expect("empty FIN must emit FIN|ACK");
        assert!(reply.has(tcp_flags::FIN | tcp_flags::ACK));
        assert_eq!(reply.ack, 102);
        assert!(!tcp.connections.contains_key(&source_port));
        assert_eq!(channel.recv().await, None);
    }

    #[test]
    fn rx_window_updates_from_syn_ack_and_ack_and_blocks_zero_window() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(30, 4);
        let (source_port, _channel) = establish_conn(&mut tcp, 62078, 0x0040, &cmd_tx);
        assert_eq!(tcp.connections[&source_port].rx_window, 0x0040 << 8);

        // Peer shrinks window to 0 via bare ACK.
        let zero_win = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK,
            window: 0,
            ..TcpHeader::default()
        };
        let effect = tcp.handle_inbound(zero_win, Bytes::new(), &cmd_tx);
        assert!(effect.outbound_header.is_none());
        assert_eq!(tcp.connections[&source_port].rx_window, 0);
        assert!(tcp.plan_send(source_port, 16).is_err());

        // Peer re-opens window.
        let open_win = TcpHeader {
            window: 0x0010,
            ..zero_win
        };
        let _ = tcp.handle_inbound(open_win, Bytes::new(), &cmd_tx);
        assert_eq!(tcp.connections[&source_port].rx_window, 0x0010 << 8);
        let plan = tcp.plan_send(source_port, 8192).unwrap().unwrap();
        assert_eq!(plan.chunk_size, 0x0010 << 8);
    }

    #[tokio::test]
    async fn dynamic_rx_window_advertises_zero_buffers_inflight_and_reopens_on_drain() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(40, 2);
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);
        assert_eq!(tcp.advertised_window(source_port), (TCP_WINDOW >> 8) as u16);

        let base_hdr = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };

        // Segment 1 fills 1 of 2 slots -> window halves to 64 KiB (0x0100) and
        // emits immediate ACK because window dropped by >= 50%.
        let eff1 = tcp.handle_inbound(base_hdr, Bytes::from_static(b"first"), &cmd_tx);
        let ack1 = eff1.outbound_header.expect("50% window drop emits ACK");
        assert_eq!(ack1.ack, 106);
        assert_eq!(ack1.window, (TCP_WINDOW >> 9) as u16);

        // Segment 2 fills 2 of 2 slots -> advertises window = 0 immediately!
        let seg2 = TcpHeader {
            seq: 106,
            ..base_hdr
        };
        let eff2 = tcp.handle_inbound(seg2, Bytes::from_static(b"second"), &cmd_tx);
        let ack2 = eff2.outbound_header.expect("zero window must emit ACK");
        assert_eq!(ack2.ack, 112);
        assert_eq!(ack2.window, 0);

        // Segment 3 arrives in-flight while channel is full -> MUST NOT be
        // silently dropped; buffered in overflow and ACKed with window = 0.
        let seg3 = TcpHeader {
            seq: 112,
            ..base_hdr
        };
        let eff3 = tcp.handle_inbound(seg3, Bytes::from_static(b"inflight"), &cmd_tx);
        let ack3 = eff3
            .outbound_header
            .expect("buffered overflow segment emits zero-window ACK");
        assert_eq!(ack3.ack, 120);
        assert_eq!(ack3.window, 0);
        assert_eq!(tcp.connections[&source_port].rx_seq, 120);

        // Client drains first two segments; flushing moves `inflight` into the
        // channel and re-opens the advertised window (> 0)!
        assert_eq!(channel.recv().await.as_deref(), Some(&b"first"[..]));
        assert_eq!(channel.recv().await.as_deref(), Some(&b"second"[..]));
        let updates = tcp.flush_overflow_and_window_updates();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].ack, 120);
        assert!(updates[0].window > 0, "window must reopen after drain");

        // All 3 segments arrive strictly in order with zero silent loss.
        assert_eq!(channel.recv().await.as_deref(), Some(&b"inflight"[..]));
    }

    #[tokio::test]
    async fn backpressure_overflow_cap_exceeded_resets_instead_of_dropping() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_limits(45, 1, 8, Arc::new(Notify::new()));
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        let seg1 = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        let eff1 = tcp.handle_inbound(seg1, Bytes::from_static(b"12345"), &cmd_tx);
        assert_eq!(eff1.outbound_header.unwrap().window, 0);

        // Exceeds 8-byte overflow cap: MUST emit RST and tear down cleanly.
        let seg2 = TcpHeader { seq: 106, ..seg1 };
        let eff2 = tcp.handle_inbound(seg2, Bytes::from_static(b"0123456789"), &cmd_tx);
        let rst = eff2
            .outbound_header
            .expect("overflow cap exhaustion must emit RST");
        assert!(rst.has(tcp_flags::RST));
        assert!(!tcp.connections.contains_key(&source_port));

        // First accepted segment still arrives, followed by EOF (no silent gap).
        assert_eq!(channel.recv().await.as_deref(), Some(&b"12345"[..]));
        assert_eq!(channel.recv().await, None);
    }

    #[tokio::test]
    async fn sequence_gap_emits_rst_and_never_overwrites_rx_seq() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(50, 8);
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        // Deliver valid first segment (seq 101..106).
        let seg1 = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        let _ = tcp.handle_inbound(seg1, Bytes::from_static(b"hello"), &cmd_tx);
        assert_eq!(tcp.connections[&source_port].rx_seq, 106);

        // Retransmission of exact duplicate (seq 101..106) is re-ACKed without
        // duplicating data or modifying rx_seq.
        let dup = tcp.handle_inbound(seg1, Bytes::from_static(b"hello"), &cmd_tx);
        let dup_ack = dup.outbound_header.expect("duplicate should be re-ACKed");
        assert!(dup_ack.has(tcp_flags::ACK));
        assert_eq!(dup_ack.ack, 106);
        assert_eq!(tcp.connections[&source_port].rx_seq, 106);

        // Forward sequence gap (seq 120 instead of 106): MUST emit RST!
        let gap = TcpHeader { seq: 120, ..seg1 };
        let eff = tcp.handle_inbound(gap, Bytes::from_static(b"corrupt"), &cmd_tx);
        let rst = eff.outbound_header.expect("sequence gap must emit RST");
        assert!(rst.has(tcp_flags::RST));
        assert_eq!(rst.ack, 106);
        assert!(!tcp.connections.contains_key(&source_port));

        // Client receives only the valid segment, then EOF (no duplicate, no gap).
        assert_eq!(channel.recv().await.as_deref(), Some(&b"hello"[..]));
        assert_eq!(channel.recv().await, None);
    }

    #[tokio::test]
    async fn ack_coalescing_batches_two_segments_and_flushes_pending_acks() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(60, 16);
        let (source_port, _channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        let seg1 = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        // First small segment with ample window defers ACK for coalescing.
        let eff1 = tcp.handle_inbound(seg1, Bytes::from_static(b"aaaa"), &cmd_tx);
        assert!(eff1.outbound_header.is_none());
        assert!(tcp.has_pending_acks());

        // Second segment coalesces into a single ACK covering both segments.
        let seg2 = TcpHeader { seq: 105, ..seg1 };
        let eff2 = tcp.handle_inbound(seg2, Bytes::from_static(b"bbbb"), &cmd_tx);
        let ack = eff2
            .outbound_header
            .expect("second segment must emit coalesced ACK");
        assert_eq!(ack.ack, 109);
        assert!(!tcp.has_pending_acks());

        // Third single segment leaves pending ACK that timer flush drains cleanly.
        let seg3 = TcpHeader { seq: 109, ..seg1 };
        let eff3 = tcp.handle_inbound(seg3, Bytes::from_static(b"cc"), &cmd_tx);
        assert!(eff3.outbound_header.is_none());
        assert!(tcp.has_pending_acks());
        let flushed = tcp.take_pending_acks();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].ack, 111);
        assert!(!tcp.has_pending_acks());
    }

    #[test]
    fn mux_engine_is_alive_tracks_command_channel() {
        let (tx, rx) = mpsc::channel(1);
        let engine = MuxEngine::from_test_channel("udid-1".into(), 1, 0x12a8, tx);
        assert!(engine.is_alive());
        drop(rx);
        assert!(!engine.is_alive());
    }

    #[tokio::test]
    async fn handshake_times_out_when_device_stalls() {
        struct StalledSource;
        impl HandshakeChunkSource for StalledSource {
            async fn next_chunk(&mut self) -> Result<Vec<u8>, MuxError> {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(Vec::new())
            }
        }
        let mut decoder = FrameDecoder::new();
        let mut source = StalledSource;
        let res = read_handshake_reply(&mut decoder, Duration::from_millis(40), &mut source).await;
        assert!(matches!(res, Err(MuxError::Timeout)));
    }

    #[tokio::test]
    async fn dropping_last_mux_engine_handle_aborts_background_task() {
        struct DropSignal(Arc<AtomicBool>, Arc<Notify>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
                self.1.notify_waiters();
            }
        }

        let (tx, mut rx) = mpsc::channel(4);
        let aborted = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        let aborted_bg = Arc::clone(&aborted);
        let notify_bg = Arc::clone(&notify);

        let task = tokio::spawn(async move {
            let _guard = DropSignal(aborted_bg, notify_bg);
            while rx.recv().await.is_some() {}
            std::future::pending::<()>().await;
        });

        let engine =
            MuxEngine::from_test_channel_with_task("udid-drop".into(), 1, 0x12a8, tx, task);
        let clone = engine.clone();
        assert!(engine.is_alive());

        // Dropping one clone while another handle remains must NOT abort the task.
        drop(clone);
        tokio::task::yield_now().await;
        assert!(!aborted.load(Ordering::SeqCst));
        assert!(engine.is_alive());

        // Dropping the final handle must abort the background task cleanly.
        drop(engine);
        tokio::time::timeout(Duration::from_secs(1), async {
            while !aborted.load(Ordering::SeqCst) {
                notify.notified().await;
            }
        })
        .await
        .expect("background mux engine task must be aborted when last MuxEngine handle drops");
        assert!(aborted.load(Ordering::SeqCst));
    }
}
