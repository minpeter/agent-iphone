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

/// Commands accepted by the engine task.
enum Command {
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
    let reply = loop {
        if let Some(reply) = classify_reply(&mut decoder)? {
            break reply;
        }
        let ep_in = dev
            .ep_in
            .as_mut()
            .ok_or_else(|| MuxError::Other("inbound endpoint already taken".into()))?;
        let chunk = read_chunk(ep_in).await?;
        decoder.extend_from_slice(&chunk);
    };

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
    next_source_port: u16,
    connections: BTreeMap<u16, Connection>,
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
            next_source_port: seed_source_port(),
            connections: BTreeMap::new(),
            commands_tx,
            commands,
            chunks,
            reader,
        }
    }

    async fn run(mut self) -> Result<(), MuxError> {
        loop {
            while let Some(packet) = self.decoder.next_packet()? {
                self.handle_packet(packet).await?;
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
            Command::Connect { port, reply } => {
                let source_port = self.next_source_port;
                self.next_source_port = self.next_source_port.wrapping_add(1).max(1);
                let mut connection = Connection::new(port);
                connection.pending_connect = Some(reply);
                self.connections.insert(source_port, connection);

                let syn = TcpHeader {
                    source_port,
                    dest_port: port,
                    seq: 0,
                    ack: 0,
                    flags: tcp_flags::SYN,
                    window: (TCP_WINDOW >> 8) as u16,
                    checksum: 0,
                    urgent: 0,
                };
                self.write_tcp(&syn, &[]).await?;
            }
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
            Command::Close { source_port } => {
                if let Some(connection) = self.connections.remove(&source_port) {
                    let rst = TcpHeader {
                        source_port,
                        dest_port: connection.dest_port,
                        seq: connection.tx_seq,
                        ack: connection.rx_seq,
                        flags: tcp_flags::RST,
                        window: (TCP_WINDOW >> 8) as u16,
                        checksum: 0,
                        urgent: 0,
                    };
                    self.write_tcp(&rst, &[]).await?;
                }
            }
        }
        Ok(())
    }

    async fn send_data(&mut self, source_port: u16, data: &[u8]) -> Result<(), MuxError> {
        let (dest_port, mut tx_seq, rx_seq, rx_window) = self
            .connections
            .get(&source_port)
            .map(|c| (c.dest_port, c.tx_seq, c.rx_seq, c.rx_window))
            .ok_or(MuxError::UnknownConnection(source_port))?;

        let window_cap = usize::try_from(rx_window).unwrap_or(MAX_TCP_PAYLOAD_V2);
        let chunk_size = MAX_TCP_PAYLOAD_V2.min(window_cap.max(1));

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
            tx_seq = tx_seq.wrapping_add(chunk.len() as u32);
            if let Some(entry) = self.connections.get_mut(&source_port) {
                entry.tx_seq = tx_seq;
            }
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
        let source_port = header.dest_port;
        let Some(view) = self.connections.get(&source_port).map(Connection::view) else {
            return Ok(());
        };
        if view.dest_port != header.source_port {
            return Ok(());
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
            return Ok(());
        }

        // SYN|ACK completes the three-way handshake.
        if header.has(tcp_flags::SYN) && header.has(tcp_flags::ACK) {
            let tx_seq = view.tx_seq.wrapping_add(1);
            let rx_seq = header.seq.wrapping_add(1);
            let (inbound_tx, inbound_rx) = mpsc::channel(CONN_QUEUE);
            let reply = match self.connections.get_mut(&source_port) {
                Some(entry) => {
                    entry.tx_seq = tx_seq;
                    entry.rx_seq = rx_seq;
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
            self.write_tcp(&ack, &[]).await?;

            if let Some(reply) = reply {
                let _ = reply.send(Ok(MuxChannel {
                    source_port,
                    dest_port: view.dest_port,
                    inbound: inbound_rx,
                    commands: self.commands_tx.clone(),
                }));
            }
            return Ok(());
        }

        // Still handshaking, or nothing but a bare ACK: nothing to deliver.
        if view.connecting || data.is_empty() {
            return Ok(());
        }

        let next_rx_seq = header.seq.wrapping_add(data.len() as u32);
        let inbound = self.connections.get_mut(&source_port).and_then(|entry| {
            entry.rx_seq = next_rx_seq;
            entry.inbound.clone()
        });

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
        self.write_tcp(&ack, &[]).await?;

        tracing::trace!(
            source_port,
            seq = header.seq,
            len = data.len(),
            head = %hex_prefix(data, 32),
            "inbound tcp data"
        );

        if let Some(inbound) = inbound {
            if inbound.try_send(data.to_vec()).is_err() {
                tracing::debug!(source_port, "dropping inbound chunk: client queue full");
            }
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
