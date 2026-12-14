//! A single, direct mux session against one attached device.
//!
//! This is the transport half of the embedded muxer: it performs the version
//! handshake, opens fake-TCP connections to device ports and moves bytes. The
//! usbmux *socket* protocol that `idevice` clients speak is layered on top in
//! [`crate::server`].
//!
//! The lightweight TCP-framed state machine follows the Apple USB multiplex
//! wire protocol rather than full RFC 793. The link underneath is USB bulk
//! transport, which is already reliable and ordered, so the only jobs here are
//! sequence bookkeeping and prompt acknowledgements:
//!
//! * `SYN` with sequence 0, then `SYN|ACK` from the device, then `ACK` with
//!   sequence 1 during connection establishment.
//! * Every outbound data segment advances our sequence by its payload length.
//! * Every inbound data segment is acknowledged immediately; the device is much
//!   happier when acknowledgements keep up with reads.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::error::MuxError;
use crate::frame::{
    FrameDecoder, MAX_TCP_PAYLOAD_V2, MUX_MAGIC, MUX_PROTO_CONTROL, MUX_PROTO_TCP, MuxPacket,
    MuxVersion, TCP_WINDOW, TcpHeader, USB_MRU, tcp_flags,
};
use crate::usb::UsbMuxDevice;

/// Number of concurrent inbound USB bulk read transfers kept in flight.
const RX_LOOPS: usize = 3;

/// How long a single inbound read may idle before the session gives up.
const READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum consecutive recoverable frame decode errors before aborting a read.
const MAX_CONSECUTIVE_FRAME_ERRORS: usize = 64;

/// Result of a successful version handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handshake {
    /// Protocol major version reported by the device.
    pub major: u32,
    /// Protocol minor version reported by the device.
    pub minor: u32,
}

/// State of one fake-TCP connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TcpConnection {
    /// Host-side port allocated for this connection.
    pub source_port: u16,
    /// Device-side port.
    pub dest_port: u16,
    /// Next sequence number we will send.
    pub tx_seq: u32,
    /// Next sequence number we expect from the device.
    pub rx_seq: u32,
    /// Receive window advertised by the device.
    pub rx_window: u32,
    /// Set once the device acknowledged our `SYN`.
    pub established: bool,
}

/// A live connection to a device over USB, speaking the mux protocol directly.
pub struct MuxSession {
    dev: UsbMuxDevice,
    decoder: FrameDecoder,
    /// Our mux-level packet counter (`mux_header.tx_seq`).
    mux_tx_seq: u16,
    /// Peer's expected packet counter (`mux_header.rx_seq`), echoed verbatim
    /// from the last inbound header per the USB multiplex v2 wire protocol.
    mux_rx_seq: u16,
    next_source_port: u16,
    connections: BTreeMap<u16, TcpConnection>,
    handshake: Option<Handshake>,
    /// Magic the peer uses on version >= 2 headers. The host offers
    /// [`MUX_MAGIC`]; whatever the device answers with is echoed back so we
    /// never disagree about the header we are building.
    magic: u32,
}

impl std::fmt::Debug for MuxSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuxSession")
            .field("dev", &self.dev.info)
            .field("version", &self.decoder.version())
            .field("handshake", &self.handshake)
            .field("connections", &self.connections.len())
            .finish_non_exhaustive()
    }
}

impl MuxSession {
    /// Opens the mux session, claims the device interface and completes the
    /// version handshake.
    ///
    /// # Errors
    ///
    /// Propagates [`UsbError`](crate::usb::UsbError) from the transport and
    /// [`MuxError`] from the protocol.
    pub async fn open(udid: Option<&str>) -> Result<Self, MuxError> {
        let mut session = Self::open_without_handshake(udid).await?;
        session.handshake().await?;
        Ok(session)
    }

    /// Opens the session but leaves the handshake to the caller.
    ///
    /// # Errors
    ///
    /// Propagates [`UsbError`](crate::usb::UsbError) from the transport.
    pub async fn open_without_handshake(udid: Option<&str>) -> Result<Self, MuxError> {
        let dev = UsbMuxDevice::open(udid).await?;
        Ok(Self {
            dev,
            decoder: FrameDecoder::new(),
            mux_tx_seq: 0,
            mux_rx_seq: 0,
            next_source_port: 1,
            connections: BTreeMap::new(),
            handshake: None,
            magic: MUX_MAGIC,
        })
    }

    /// Device identity for this session.
    #[must_use]
    pub fn device(&self) -> &crate::usb::AppleDeviceInfo {
        &self.dev.info
    }

    /// Handshake result, if the handshake has completed.
    #[must_use]
    pub fn negotiated(&self) -> Option<Handshake> {
        self.handshake
    }

    /// Performs the version exchange and setup packet.
    ///
    /// The host opens with protocol 2.0 using the 8-byte pre-handshake header.
    /// Once the device answers, headers grow to 16 bytes and a setup packet
    /// resets both sequence counters per the USB multiplex v2 handshake.
    ///
    /// # Errors
    ///
    /// Returns [`MuxError::BadHandshake`] when the device answers with an
    /// unsupported protocol version.
    pub async fn handshake(&mut self) -> Result<Handshake, MuxError> {
        // Shared with the engine so both paths cope with a device that a
        // previous host already initialised.
        let negotiated = crate::engine::handshake(&mut self.dev).await?;
        self.decoder = negotiated.decoder;
        self.mux_tx_seq = 1;
        self.mux_rx_seq = 0xffff;
        let handshake = Handshake {
            major: negotiated.handshake.major,
            minor: negotiated.handshake.minor,
        };
        self.handshake = Some(handshake);
        Ok(handshake)
    }

    /// Opens a fake-TCP connection to `dest_port` on the device.
    ///
    /// Returns the host-side port that identifies this connection for
    /// [`Self::write`] and [`Self::next_data`].
    ///
    /// # Errors
    ///
    /// Returns [`MuxError::ConnectionRefused`] when the device resets the SYN,
    /// or [`MuxError::Timeout`] when it never answers.
    pub async fn connect(&mut self, dest_port: u16) -> Result<u16, MuxError> {
        let source_port = (0..u16::MAX)
            .find_map(|_| {
                let candidate = self.next_source_port.max(1);
                self.next_source_port = candidate.wrapping_add(1).max(1);
                (!self.connections.contains_key(&candidate)).then_some(candidate)
            })
            .ok_or_else(|| MuxError::Other("all host mux ports are in use".into()))?;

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
        self.write_tcp(&syn, &[]).await?;

        loop {
            let packet = self.read_packet().await?;
            let Some((header, _)) = self.connection_packet(&packet, source_port, dest_port) else {
                continue;
            };
            if header.has(tcp_flags::RST) {
                return Err(MuxError::ConnectionRefused {
                    source_port,
                    dest_port,
                });
            }
            if header.has(tcp_flags::SYN) && header.has(tcp_flags::ACK) {
                let connection = TcpConnection {
                    source_port,
                    dest_port,
                    tx_seq: 1,
                    rx_seq: header.seq.wrapping_add(1),
                    rx_window: u32::from(header.window) << 8,
                    established: true,
                };
                self.connections.insert(source_port, connection);
                // Final ACK of the handshake.
                let ack = TcpHeader {
                    source_port,
                    dest_port,
                    seq: connection.tx_seq,
                    ack: connection.rx_seq,
                    flags: tcp_flags::ACK,
                    window: (TCP_WINDOW >> 8) as u16,
                    checksum: 0,
                    urgent: 0,
                };
                self.write_tcp(&ack, &[]).await?;
                return Ok(source_port);
            }
        }
    }

    /// Connection state for a previously opened port.
    #[must_use]
    pub fn connection(&self, source_port: u16) -> Option<TcpConnection> {
        self.connections.get(&source_port).copied()
    }

    /// Sends `data` to the device on an established connection, chunking to fit
    /// the mux MTU and the peer's advertised window.
    ///
    /// # Errors
    ///
    /// Returns [`MuxError::UnknownConnection`] when `source_port` was never
    /// established.
    pub async fn write(&mut self, source_port: u16, data: &[u8]) -> Result<(), MuxError> {
        let mut connection = *self
            .connections
            .get(&source_port)
            .ok_or(MuxError::UnknownConnection(source_port))?;

        let window_cap = usize::try_from(connection.rx_window).unwrap_or(MAX_TCP_PAYLOAD_V2);
        let chunk_size = MAX_TCP_PAYLOAD_V2.min(window_cap.max(1));

        for chunk in data.chunks(chunk_size) {
            let header = TcpHeader {
                source_port,
                dest_port: connection.dest_port,
                seq: connection.tx_seq,
                ack: connection.rx_seq,
                flags: tcp_flags::ACK,
                window: (TCP_WINDOW >> 8) as u16,
                checksum: 0,
                urgent: 0,
            };
            self.write_tcp(&header, chunk).await?;
            connection.tx_seq = connection.tx_seq.wrapping_add(chunk.len() as u32);
            self.connections.insert(source_port, connection);
        }
        Ok(())
    }

    /// Waits for the next inbound data segment on any connection.
    ///
    /// Control packets and acknowledgement-only segments are consumed
    /// silently. Returns `None` when `timeout` elapses.
    ///
    /// # Errors
    ///
    /// Returns [`MuxError`] for transport and framing failures.
    pub async fn next_data(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<(u16, Vec<u8>)>, MuxError> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            let packet = match tokio::time::timeout(remaining, self.read_packet_inner()).await {
                Ok(result) => result?,
                Err(_) => return Ok(None),
            };

            if packet.protocol == MUX_PROTO_CONTROL || packet.protocol != MUX_PROTO_TCP {
                continue;
            }
            let Ok((header, data)) = MuxPacket::split_tcp(&packet.payload) else {
                continue;
            };

            // On inbound segments the device's `th_sport` is its own port and
            // `th_dport` is the host-side port we allocated.
            let source_port = header.dest_port;
            let Some(connection) = self.connections.get(&source_port).copied() else {
                continue;
            };
            if connection.dest_port != header.source_port {
                continue;
            }

            if header.has(tcp_flags::RST) {
                self.connections.remove(&source_port);
                return Err(MuxError::ConnectionReset(source_port));
            }

            let next_rx_seq = header.seq.wrapping_add(data.len() as u32);
            if let Some(entry) = self.connections.get_mut(&source_port) {
                entry.rx_seq = next_rx_seq;
                if data.is_empty() {
                    entry.rx_window = u32::from(header.window) << 8;
                }
            }

            if data.is_empty() {
                // Pure acknowledgement: nothing to hand to the caller.
                continue;
            }

            // Acknowledge immediately; the device stalls when acknowledgements
            // fall behind its sends.
            let ack = TcpHeader {
                source_port,
                dest_port: connection.dest_port,
                seq: connection.tx_seq,
                ack: next_rx_seq,
                flags: tcp_flags::ACK,
                window: (TCP_WINDOW >> 8) as u16,
                checksum: 0,
                urgent: 0,
            };
            self.write_tcp(&ack, &[]).await?;
            return Ok(Some((source_port, data.to_vec())));
        }
    }

    /// Sends one TCP segment, applying the mux header envelope.
    async fn write_tcp(&mut self, header: &TcpHeader, payload: &[u8]) -> Result<(), MuxError> {
        let packet = MuxPacket::tcp_with_magic(
            header,
            payload,
            self.mux_tx_seq,
            self.mux_rx_seq,
            self.magic,
        );
        self.write_raw(&packet).await?;
        self.mux_tx_seq = self.mux_tx_seq.wrapping_add(1);
        Ok(())
    }

    /// Writes a prebuilt packet to the device.
    async fn write_raw(&mut self, packet: &[u8]) -> Result<(), MuxError> {
        self.dev.write_all(packet).await?;
        Ok(())
    }

    /// Reads the next fully decoded mux packet, honouring [`READ_TIMEOUT`].
    async fn read_packet(&mut self) -> Result<MuxPacket, MuxError> {
        match tokio::time::timeout(READ_TIMEOUT, self.read_packet_inner()).await {
            Ok(result) => result,
            Err(_) => Err(MuxError::Timeout),
        }
    }

    /// Reads the next fully decoded mux packet without an external deadline.
    async fn read_packet_inner(&mut self) -> Result<MuxPacket, MuxError> {
        let mut consecutive_frame_errors = 0usize;
        loop {
            match self.decoder.next_packet() {
                Ok(Some(packet)) => {
                    self.mux_rx_seq = packet.rx_seq;
                    if packet.version == MuxVersion::V2 && packet.magic != 0 {
                        self.magic = packet.magic;
                    }
                    return Ok(packet);
                }
                Ok(None) => {}
                Err(e) if e.is_recoverable() => {
                    consecutive_frame_errors += 1;
                    tracing::warn!(
                        error = %e,
                        consecutive_frame_errors,
                        buffered = self.decoder.buffered(),
                        "dropped corrupt mux frame prefix; resynchronising session"
                    );
                    if consecutive_frame_errors >= MAX_CONSECUTIVE_FRAME_ERRORS {
                        return Err(MuxError::Frame(e));
                    }
                    continue;
                }
                Err(e) => return Err(MuxError::Frame(e)),
            }

            let ep_in = self
                .dev
                .ep_in
                .as_mut()
                .ok_or_else(|| MuxError::Other("inbound endpoint was taken".into()))?;
            while ep_in.pending() < RX_LOOPS {
                // IN transfer sizes must be a multiple of the endpoint's max
                // packet size, and USB_MRU (16 KiB) satisfies that constraint.
                ep_in.submit(nusb::transfer::Buffer::new(USB_MRU));
            }

            let completion = ep_in.next_complete().await;
            completion.status?;
            let actual_len = completion.actual_len;
            if actual_len == 0 {
                continue;
            }
            let mut buffer = completion.buffer;
            buffer.set_requested_len(actual_len);
            self.decoder.extend_from_slice(&buffer);
        }
    }

    /// Matches a decoded packet against an expected connection.
    fn connection_packet<'a>(
        &self,
        packet: &'a MuxPacket,
        source_port: u16,
        dest_port: u16,
    ) -> Option<(TcpHeader, &'a [u8])> {
        if packet.protocol != MUX_PROTO_TCP {
            return None;
        }
        let (header, data) = MuxPacket::split_tcp(&packet.payload).ok()?;
        if header.source_port != dest_port || header.dest_port != source_port {
            return None;
        }
        Some((header, data))
    }
}
