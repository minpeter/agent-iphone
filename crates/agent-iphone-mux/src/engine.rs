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

use std::collections::BTreeMap;
use std::time::Duration;

use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::error::MuxError;
use crate::frame::{
    FrameDecoder, MAX_TCP_PAYLOAD_V2, MUX_MAGIC, MUX_PROTO_CONTROL, MUX_PROTO_TCP,
    MUX_PROTO_VERSION, MuxPacket, MuxVersion, TCP_WINDOW, TcpHeader, USB_MRU, VersionHeader,
    is_accepted_magic, tcp_flags,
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
    rx_window: u32,
    inbound: Option<mpsc::Sender<Vec<u8>>>,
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

/// Side effects produced by [`TcpState::handle_inbound`] for the transport loop
/// to perform without holding borrows across `.await`.
struct InboundEffect {
    outbound_header: Option<TcpHeader>,
    connect_ready: Option<(oneshot::Sender<Result<MuxChannel, String>>, MuxChannel)>,
}

/// Pure fake-TCP connection table separated from USB I/O so flow control,
/// `FIN` teardown, backpressure, and port-wrap allocation can be unit-tested.
#[derive(Debug)]
struct TcpState {
    next_source_port: u16,
    connections: BTreeMap<u16, Connection>,
    conn_queue_cap: usize,
}

impl TcpState {
    fn new(seed_port: u16) -> Self {
        Self::with_queue_cap(seed_port, CONN_QUEUE)
    }

    fn with_queue_cap(seed_port: u16, conn_queue_cap: usize) -> Self {
        Self {
            next_source_port: seed_port.max(1),
            connections: BTreeMap::new(),
            conn_queue_cap: conn_queue_cap.max(1),
        }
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
    fn plan_send(
        &self,
        source_port: u16,
        data_len: usize,
    ) -> Result<Option<(u16, u32, u32, usize)>, MuxError> {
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
        Ok(Some((conn.dest_port, conn.tx_seq, conn.rx_seq, chunk_size)))
    }

    fn advance_tx_seq(&mut self, source_port: u16, delta: u32) {
        if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.tx_seq = entry.tx_seq.wrapping_add(delta);
        }
    }

    /// Builds a `FIN|ACK` header to half-close the host->device direction while
    /// preserving the connection entry so remaining device->host bytes still drain.
    fn half_close(&mut self, source_port: u16) -> Option<TcpHeader> {
        let entry = self.connections.get_mut(&source_port)?;
        let header = TcpHeader {
            source_port,
            dest_port: entry.dest_port,
            seq: entry.tx_seq,
            ack: entry.rx_seq,
            flags: tcp_flags::FIN | tcp_flags::ACK,
            window: (TCP_WINDOW >> 8) as u16,
            checksum: 0,
            urgent: 0,
        };
        entry.tx_seq = entry.tx_seq.wrapping_add(1);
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
            window: (TCP_WINDOW >> 8) as u16,
            checksum: 0,
            urgent: 0,
        })
    }

    /// Processes an inbound fake-TCP segment from the device.
    fn handle_inbound(
        &mut self,
        header: TcpHeader,
        data: &[u8],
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
            let reply = match self.connections.get_mut(&source_port) {
                Some(entry) => {
                    entry.tx_seq = tx_seq;
                    entry.rx_seq = rx_seq;
                    entry.rx_window = peer_window;
                    entry.inbound = Some(inbound_tx);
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
                window: (TCP_WINDOW >> 8) as u16,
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
        if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.rx_window = peer_window;
        }

        let is_fin = header.has(tcp_flags::FIN);
        if data.is_empty() && !is_fin {
            // Pure acknowledgement (window already updated above).
            return InboundEffect {
                outbound_header: None,
                connect_ready: None,
            };
        }

        // Deliver payload BEFORE advancing `rx_seq` or sending an `ACK`. If the
        // client's inbound queue is full, we withhold the `ACK` rather than
        // acknowledging dropped bytes and silently corrupting the stream.
        if !data.is_empty() {
            let inbound = self
                .connections
                .get(&source_port)
                .and_then(|entry| entry.inbound.clone());
            if let Some(inbound) = inbound {
                match inbound.try_send(data.to_vec()) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        tracing::warn!(
                            source_port,
                            len = data.len(),
                            "client inbound queue full; withholding ACK to prevent silent stream corruption"
                        );
                        return InboundEffect {
                            outbound_header: None,
                            connect_ready: None,
                        };
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        let rst = self.close(source_port);
                        return InboundEffect {
                            outbound_header: rst,
                            connect_ready: None,
                        };
                    }
                }
            }
        }

        let mut next_rx_seq = header.seq.wrapping_add(data.len() as u32);
        if is_fin {
            // FIN consumes one sequence number; send FIN|ACK and remove the entry
            // so the dropped `inbound` sender delivers EOF to the client after any
            // payload enqueued above.
            next_rx_seq = next_rx_seq.wrapping_add(1);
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
                window: (TCP_WINDOW >> 8) as u16,
                checksum: 0,
                urgent: 0,
            };
            return InboundEffect {
                outbound_header: Some(fin_ack),
                connect_ready: None,
            };
        }

        if let Some(entry) = self.connections.get_mut(&source_port) {
            entry.rx_seq = next_rx_seq;
        }

        let ack = TcpHeader {
            source_port,
            dest_port: view.dest_port,
            seq: view.tx_seq,
            ack: next_rx_seq,
            flags: tcp_flags::ACK,
            window: (TCP_WINDOW >> 8) as u16,
            checksum: 0,
            urgent: 0,
        };

        InboundEffect {
            outbound_header: Some(ack),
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
            pending_connect: None,
        }
    }
}

/// Handle to a running engine.
#[derive(Clone)]
pub struct MuxEngine {
    udid: String,
    location_id: u32,
    product_id: u16,
    commands: mpsc::Sender<Command>,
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
        let engine = Engine::new(dev, negotiated.decoder, commands.clone(), command_rx);
        tokio::spawn(async move {
            if let Err(e) = engine.run().await {
                tracing::warn!(%e, "mux engine stopped");
            }
        });

        Ok(Self {
            udid,
            location_id,
            product_id,
            commands,
        })
    }

    /// True while the background mux engine task is still running.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        !self.commands.is_closed()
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
    inbound: mpsc::Receiver<Vec<u8>>,
    commands: mpsc::Sender<Command>,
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

    /// Waits for the next inbound chunk, or `None` when the connection closed.
    pub async fn recv(&mut self) -> Option<Vec<u8>> {
        self.inbound.recv().await
    }
}

#[cfg(test)]
impl MuxChannel {
    pub(crate) fn from_test_parts(
        source_port: u16,
        dest_port: u16,
        inbound: mpsc::Receiver<Vec<u8>>,
        commands: mpsc::Sender<Command>,
    ) -> Self {
        Self {
            source_port,
            dest_port,
            inbound,
            commands,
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
    inbound: mpsc::Receiver<Vec<u8>>,
}

impl std::fmt::Debug for MuxReceiver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxReceiver").finish_non_exhaustive()
    }
}

impl MuxReceiver {
    /// Waits for the next inbound chunk, or `None` when the connection closed.
    pub async fn recv(&mut self) -> Option<Vec<u8>> {
        self.inbound.recv().await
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
pub(crate) async fn handshake(dev: &mut UsbMuxDevice) -> Result<Negotiated, MuxError> {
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
    commands_tx: mpsc::Sender<Command>,
    commands: mpsc::Receiver<Command>,
    chunks: mpsc::Receiver<Result<Vec<u8>, String>>,
    reader: JoinHandle<()>,
}

impl Engine {
    fn new(
        mut dev: UsbMuxDevice,
        decoder: FrameDecoder,
        commands_tx: mpsc::Sender<Command>,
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
            tcp: TcpState::new(seed_source_port()),
            commands_tx,
            commands,
            chunks,
            reader,
        }
    }

    async fn run(mut self) -> Result<(), MuxError> {
        let mut consecutive_frame_errors = 0usize;
        loop {
            loop {
                match self.decoder.next_packet() {
                    Ok(Some(packet)) => {
                        consecutive_frame_errors = 0;
                        self.handle_packet(packet).await?;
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
        let Some((dest_port, mut tx_seq, rx_seq, chunk_size)) =
            self.tcp.plan_send(source_port, data.len())?
        else {
            return Ok(());
        };

        for chunk in data.chunks(chunk_size) {
            let header = TcpHeader {
                source_port,
                dest_port,
                seq: tx_seq,
                ack: rx_seq,
                flags: tcp_flags::ACK,
                window: (TCP_WINDOW >> 8) as u16,
                checksum: 0,
                urgent: 0,
            };
            self.write_tcp(&header, chunk).await?;
            let delta = chunk.len() as u32;
            tx_seq = tx_seq.wrapping_add(delta);
            self.tcp.advance_tx_seq(source_port, delta);
        }
        Ok(())
    }

    async fn handle_packet(&mut self, packet: MuxPacket) -> Result<(), MuxError> {
        self.mux_rx_seq = packet.rx_seq;
        if packet.version == MuxVersion::V2 && packet.magic != 0 {
            self.magic = packet.magic;
        }

        match packet.protocol {
            MUX_PROTO_CONTROL => {
                if let Some(kind) = packet.payload.first() {
                    let text = String::from_utf8_lossy(&packet.payload[1..]);
                    tracing::debug!(kind, message = %text, "device control message");
                }
                Ok(())
            }
            MUX_PROTO_TCP => {
                let Ok((header, data)) = MuxPacket::split_tcp(&packet.payload) else {
                    return Ok(());
                };
                self.handle_tcp(header, data).await
            }
            _ => Ok(()),
        }
    }

    async fn handle_tcp(&mut self, header: TcpHeader, data: &[u8]) -> Result<(), MuxError> {
        if !data.is_empty() {
            tracing::trace!(
                source_port = header.dest_port,
                seq = header.seq,
                len = data.len(),
                head = %hex_prefix(data, 32),
                "inbound tcp data"
            );
        }

        let effect = self.tcp.handle_inbound(header, data, &self.commands_tx);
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

/// Reads one bulk chunk from the IN endpoint, keeping several in flight.
async fn read_chunk(
    ep: &mut nusb::Endpoint<nusb::transfer::Bulk, nusb::transfer::In>,
) -> Result<Vec<u8>, MuxError> {
    while ep.pending() < RX_LOOPS {
        ep.submit(nusb::transfer::Buffer::new(USB_MRU));
    }
    let completion = ep.next_complete().await;
    completion.status?;
    let actual_len = completion.actual_len;
    let mut buffer = completion.buffer;
    buffer.set_requested_len(actual_len);
    Ok(buffer.to_vec())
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
        let effect = tcp.handle_inbound(syn_ack, &[], cmd_tx);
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
        let mut tcp = TcpState::new(u16::MAX);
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
        let effect = tcp.handle_inbound(fin, b"goodbye", &cmd_tx);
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
        let effect = tcp.handle_inbound(fin, b"", &cmd_tx);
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
        let effect = tcp.handle_inbound(zero_win, b"", &cmd_tx);
        assert!(effect.outbound_header.is_none());
        assert_eq!(tcp.connections[&source_port].rx_window, 0);
        assert!(tcp.plan_send(source_port, 16).is_err());

        // Peer re-opens window.
        let open_win = TcpHeader {
            window: 0x0010,
            ..zero_win
        };
        let _ = tcp.handle_inbound(open_win, b"", &cmd_tx);
        assert_eq!(tcp.connections[&source_port].rx_window, 0x0010 << 8);
        let (_, _, _, chunk_size) = tcp.plan_send(source_port, 8192).unwrap().unwrap();
        assert_eq!(chunk_size, 0x0010 << 8);
    }

    #[tokio::test]
    async fn full_inbound_queue_withholds_ack_for_unaccepted_segment() {
        let (cmd_tx, _cmd_rx) = mpsc::channel(8);
        let mut tcp = TcpState::with_queue_cap(40, 1);
        let (source_port, mut channel) = establish_conn(&mut tcp, 62078, 0x200, &cmd_tx);

        // First segment fills the 1-slot queue and IS acknowledged.
        let seg1 = TcpHeader {
            source_port: 62078,
            dest_port: source_port,
            seq: 101,
            ack: 1,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        let eff1 = tcp.handle_inbound(seg1, b"first", &cmd_tx);
        assert_eq!(eff1.outbound_header.unwrap().ack, 106);
        assert_eq!(tcp.connections[&source_port].rx_seq, 106);

        // Second segment overflows the queue: MUST NOT advance rx_seq or emit ACK.
        let seg2 = TcpHeader { seq: 106, ..seg1 };
        let eff2 = tcp.handle_inbound(seg2, b"dropped", &cmd_tx);
        assert!(eff2.outbound_header.is_none());
        assert_eq!(tcp.connections[&source_port].rx_seq, 106);

        // Client still reads the first accepted segment intact.
        assert_eq!(channel.recv().await.as_deref(), Some(&b"first"[..]));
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
}
