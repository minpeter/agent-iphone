//! Wire format for the Apple USB multiplex protocol ("usbmux over USB").
//!
//! This is **not** the plist protocol spoken on the local unix socket. On the
//! USB link the host and the device run a lightweight TCP-framed multiplex
//! protocol: every USB bulk packet carries a [`MuxHeader`] whose `protocol`
//! field selects the payload that follows it.
//!
//! Layout, version >= 2 (all integers big-endian / network order):
//!
//! ```text
//! 0                   1                   2                   3
//! 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
//! +-------------------------------+---------------+---------------+
//! |          protocol             |           length              |
//! +-------------------------------+---------------+---------------+
//! |             magic (0xfeedface)                |    tx_seq     |
//! +-------------------------------+---------------+---------------+
//! |    rx_seq     |              payload ...                      |
//! +---------------+-----------------------------------------------+
//! ```
//!
//! Version < 2 uses only the first 8 bytes (`protocol`, `length`).

use std::fmt;

use bytes::{Buf, Bytes, BytesMut};

/// Protocol selector: version handshake payload.
pub const MUX_PROTO_VERSION: u32 = 0;
/// Protocol selector: control / log messages from the device.
pub const MUX_PROTO_CONTROL: u32 = 1;
/// Protocol selector: post-handshake setup packet (negotiates sequence numbers).
pub const MUX_PROTO_SETUP: u32 = 2;
/// Protocol selector: fake TCP (`IPPROTO_TCP`).
pub const MUX_PROTO_TCP: u32 = 6;

/// Magic present in every version >= 2 header.
pub const MUX_MAGIC: u32 = 0xfeed_face;

/// Alternate magic observed from Apple devices on version >= 2 headers.
///
/// The host sends [`MUX_MAGIC`] (`0xfeedface`) and the hardware accepts it,
/// while device responses may carry `0xfaceface` instead:
///
/// ```text
/// >> syn   protocol=6 length=36 magic=0xfeedface tx_seq=1 rx_seq=0xffff  ...
/// << ack   protocol=6 length=36 magic=0xfaceface tx_seq=0 rx_seq=1        ...
/// ```
///
/// Observed on iOS 27 USB captures: the device expects its chosen magic value
/// to be echoed on subsequent packets, so the session tracks whichever value
/// the device used rather than hard-coding either one.
pub const MUX_MAGIC_ALT: u32 = 0xface_face;

/// Magic values this implementation will accept on inbound headers.
pub const ACCEPTED_MAGICS: [u32; 2] = [MUX_MAGIC, MUX_MAGIC_ALT];

/// True when `protocol` is one of the known Apple USB multiplex protocol IDs.
#[must_use]
pub const fn is_known_protocol(protocol: u32) -> bool {
    matches!(
        protocol,
        MUX_PROTO_VERSION | MUX_PROTO_CONTROL | MUX_PROTO_SETUP | MUX_PROTO_TCP
    )
}

/// True when `magic` is a magic this implementation understands.
#[must_use]
pub fn is_accepted_magic(magic: u32) -> bool {
    ACCEPTED_MAGICS.contains(&magic)
}

/// Header size used before the peer has agreed on protocol version 2.
pub const MUX_HEADER_V1_LEN: usize = 8;
/// Header size for protocol version >= 2.
pub const MUX_HEADER_V2_LEN: usize = 16;
/// Size of [`VersionHeader`].
pub const VERSION_HEADER_LEN: usize = 12;
/// Size of [`TcpHeader`] (`sizeof(struct tcphdr)`, no options).
pub const TCP_HEADER_LEN: usize = 20;

/// Maximum size of a single inbound USB bulk transfer (16 KiB).
pub const USB_MRU: usize = 16_384;
/// Maximum size of one Apple USB multiplex packet on the wire (48 KiB).
pub const USB_MTU: usize = 3 * USB_MRU;

/// Advertised fake-TCP receive window in bytes (128 KiB).
pub const TCP_WINDOW: u32 = 131_072;

/// Largest TCP payload that fits in one packet: `USB_MTU - mux - tcp` headers.
pub const MAX_TCP_PAYLOAD_V2: usize = USB_MTU - MUX_HEADER_V2_LEN - TCP_HEADER_LEN;

/// Interface class carrying the mux endpoints.
pub const INTERFACE_CLASS: u8 = 255;
/// Interface subclass carrying the mux endpoints.
pub const INTERFACE_SUBCLASS: u8 = 254;
/// Interface protocol carrying the mux endpoints.
pub const INTERFACE_PROTOCOL: u8 = 2;

/// Apple USB vendor id.
pub const VID_APPLE: u16 = 0x05ac;
/// Lowest product id in the iPhone/iPad range.
pub const PID_RANGE_LOW: u16 = 0x1290;
/// Highest product id in the iPhone/iPad range.
pub const PID_RANGE_MAX: u16 = 0x12bf;
/// Alias of [`PID_RANGE_LOW`] for readability at call sites.
pub const PID_RANGE_HIGH: u16 = PID_RANGE_MAX;
/// Apple T2 coprocessor (owns the internal mux on Intel Macs).
pub const PID_APPLE_T2_COPROCESSOR: u16 = 0x8600;
/// Lowest product id of Apple silicon restore mode.
pub const PID_APPLE_SILICON_RESTORE_LOW: u16 = 0x1901;
/// Highest product id of Apple silicon restore mode.
pub const PID_APPLE_SILICON_RESTORE_MAX: u16 = 0x1905;
/// Alias of [`PID_APPLE_SILICON_RESTORE_MAX`] for readability at call sites.
pub const PID_APPLE_SILICON_RESTORE_HIGH: u16 = PID_APPLE_SILICON_RESTORE_MAX;

/// Vendor request: read the current device mode (`wLength` 4).
pub const APPLE_VEND_SPECIFIC_GET_MODE: u8 = 0x45;
/// Vendor request: switch the device mode (`wIndex` = mode, `wLength` 1).
pub const APPLE_VEND_SPECIFIC_SET_MODE: u8 = 0x52;

/// Fake-TCP control bits (`struct tcphdr.th_flags`).
pub mod tcp_flags {
    /// No more data from sender.
    pub const FIN: u8 = 0x01;
    /// Synchronise sequence numbers.
    pub const SYN: u8 = 0x02;
    /// Reset the connection.
    pub const RST: u8 = 0x04;
    /// Push function.
    pub const PSH: u8 = 0x08;
    /// Acknowledgement field is significant.
    pub const ACK: u8 = 0x10;
    /// Urgent pointer is significant.
    pub const URG: u8 = 0x20;
}

/// Errors produced while decoding mux frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    /// Fewer bytes than the fixed header requires.
    ShortHeader {
        /// Bytes actually available.
        have: usize,
        /// Bytes required.
        need: usize,
    },
    /// `length` field was smaller than the header itself, or absurdly large.
    BadLength(u32),
    /// Version >= 2 header without the `0xfeedface` magic.
    BadMagic(u32),
    /// Protocol selector this implementation does not model.
    UnknownProtocol(u32),
    /// TCP payload shorter than `sizeof(struct tcphdr)`.
    ShortTcpHeader {
        /// Bytes actually available.
        have: usize,
        /// Bytes required.
        need: usize,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShortHeader { have, need } => {
                write!(
                    f,
                    "mux frame header truncated: have {have} bytes, need {need}"
                )
            }
            Self::BadLength(len) => write!(f, "mux frame declared invalid length {len}"),
            Self::BadMagic(magic) => write!(f, "mux frame has bad magic 0x{magic:08x}"),
            Self::UnknownProtocol(proto) => write!(f, "unknown mux protocol {proto}"),
            Self::ShortTcpHeader { have, need } => {
                write!(f, "tcp header truncated: have {have} bytes, need {need}")
            }
        }
    }
}

impl std::error::Error for FrameError {}

impl FrameError {
    /// True when the frame decoder discarded a corrupt prefix and the caller
    /// can safely continue decoding to resynchronise onto the next valid frame.
    #[must_use]
    pub const fn is_recoverable(&self) -> bool {
        matches!(
            self,
            Self::BadLength(_) | Self::BadMagic(_) | Self::UnknownProtocol(_)
        )
    }
}

/// Which header layout a peer is speaking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuxVersion {
    /// 8-byte header: `protocol`, `length` only. Used for the initial version
    /// exchange, before sequence numbers exist.
    V1,
    /// 16-byte header with magic and tx/rx sequence numbers.
    V2,
}

impl MuxVersion {
    /// Number of header bytes this version prepends to every packet.
    #[must_use]
    pub const fn header_len(self) -> usize {
        match self {
            Self::V1 => MUX_HEADER_V1_LEN,
            Self::V2 => MUX_HEADER_V2_LEN,
        }
    }
}

/// Parsed mux header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuxHeader {
    /// Payload selector (see the `MUX_PROTO_*` constants).
    pub protocol: u32,
    /// Total packet size including this header.
    pub length: u32,
    /// `0xfeedface` on version >= 2, `0` on version 1.
    pub magic: u32,
    /// Sender sequence number (version >= 2 only).
    pub tx_seq: u16,
    /// Expected peer sequence number (version >= 2 only).
    pub rx_seq: u16,
    /// Header layout that was decoded.
    pub version: MuxVersion,
}

impl MuxHeader {
    /// Decodes a header from the start of `buf`.
    ///
    /// Returns the header and the number of bytes it occupied.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShortHeader`] when `buf` is shorter than the
    /// selected layout, [`FrameError::BadLength`] when `length` cannot cover the
    /// header, and [`FrameError::BadMagic`] when a version 2 magic is missing.
    pub fn decode(buf: &[u8], version: MuxVersion) -> Result<(Self, usize), FrameError> {
        let header_len = version.header_len();
        if buf.len() < header_len {
            return Err(FrameError::ShortHeader {
                have: buf.len(),
                need: header_len,
            });
        }

        let protocol = u32::from_be_bytes(read4(buf, 0));
        let length = u32::from_be_bytes(read4(buf, 4));

        // A packet can never be smaller than its own header, and never larger
        // than the mux MTU plus slack for the version payload.
        if (length as usize) < header_len || length as usize > 4 * USB_MTU {
            return Err(FrameError::BadLength(length));
        }

        let (magic, tx_seq, rx_seq) = match version {
            MuxVersion::V1 => (0, 0, 0),
            MuxVersion::V2 => {
                let magic = u32::from_be_bytes(read4(buf, 8));
                if !is_accepted_magic(magic) {
                    return Err(FrameError::BadMagic(magic));
                }
                if !is_known_protocol(protocol) {
                    return Err(FrameError::UnknownProtocol(protocol));
                }
                let tx_seq = u16::from_be_bytes([buf[12], buf[13]]);
                let rx_seq = u16::from_be_bytes([buf[14], buf[15]]);
                (magic, tx_seq, rx_seq)
            }
        };

        Ok((
            Self {
                protocol,
                length,
                magic,
                tx_seq,
                rx_seq,
                version,
            },
            header_len,
        ))
    }

    /// Encodes a version 1 header (protocol + length only).
    #[must_use]
    pub fn encode_v1(protocol: u32, total_len: u32) -> [u8; MUX_HEADER_V1_LEN] {
        let mut out = [0u8; MUX_HEADER_V1_LEN];
        out[0..4].copy_from_slice(&protocol.to_be_bytes());
        out[4..8].copy_from_slice(&total_len.to_be_bytes());
        out
    }

    /// Encodes a version 2 header using [`MUX_MAGIC`].
    #[must_use]
    pub fn encode_v2(
        protocol: u32,
        total_len: u32,
        tx_seq: u16,
        rx_seq: u16,
    ) -> [u8; MUX_HEADER_V2_LEN] {
        Self::encode_v2_with_magic(protocol, total_len, tx_seq, rx_seq, MUX_MAGIC)
    }

    /// Encodes a version 2 header with an explicit magic.
    #[must_use]
    pub fn encode_v2_with_magic(
        protocol: u32,
        total_len: u32,
        tx_seq: u16,
        rx_seq: u16,
        magic: u32,
    ) -> [u8; MUX_HEADER_V2_LEN] {
        let mut out = [0u8; MUX_HEADER_V2_LEN];
        out[0..4].copy_from_slice(&protocol.to_be_bytes());
        out[4..8].copy_from_slice(&total_len.to_be_bytes());
        out[8..12].copy_from_slice(&magic.to_be_bytes());
        out[12..14].copy_from_slice(&tx_seq.to_be_bytes());
        out[14..16].copy_from_slice(&rx_seq.to_be_bytes());
        out
    }
}

/// `struct version_header`: `{ major, minor, padding }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VersionHeader {
    /// Protocol major version (`1` or `2`).
    pub major: u32,
    /// Protocol minor version.
    pub minor: u32,
    /// Padding, always zero.
    pub padding: u32,
}

impl VersionHeader {
    /// The host always offers protocol 2.0.
    pub const HOST_OFFER: Self = Self {
        major: 2,
        minor: 0,
        padding: 0,
    };

    /// Serialises to 12 big-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; VERSION_HEADER_LEN] {
        let mut out = [0u8; VERSION_HEADER_LEN];
        out[0..4].copy_from_slice(&self.major.to_be_bytes());
        out[4..8].copy_from_slice(&self.minor.to_be_bytes());
        out[8..12].copy_from_slice(&self.padding.to_be_bytes());
        out
    }

    /// Parses 12 big-endian bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShortHeader`] if `buf` is shorter than 12 bytes.
    pub fn decode(buf: &[u8]) -> Result<Self, FrameError> {
        if buf.len() < VERSION_HEADER_LEN {
            return Err(FrameError::ShortHeader {
                have: buf.len(),
                need: VERSION_HEADER_LEN,
            });
        }
        Ok(Self {
            major: u32::from_be_bytes(read4(buf, 0)),
            minor: u32::from_be_bytes(read4(buf, 4)),
            padding: u32::from_be_bytes(read4(buf, 8)),
        })
    }
}

/// Standard 20-byte big-endian TCP header layout (no options) used inside USB mux frames.
///
/// Note the flags byte sits at offset 13 on its own; offset 12 is
/// `reserved:4 | data_offset:4` and is always `0x50` for a 20-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TcpHeader {
    /// Source port.
    pub source_port: u16,
    /// Destination port.
    pub dest_port: u16,
    /// Sequence number.
    pub seq: u32,
    /// Acknowledgement number.
    pub ack: u32,
    /// `TH_*` bit flags.
    pub flags: u8,
    /// Advertised window.
    pub window: u16,
    /// Checksum (unused by the mux; always zero).
    pub checksum: u16,
    /// Urgent pointer (unused).
    pub urgent: u16,
}

impl TcpHeader {
    /// Serialises to 20 big-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; TCP_HEADER_LEN] {
        let mut out = [0u8; TCP_HEADER_LEN];
        out[0..2].copy_from_slice(&self.source_port.to_be_bytes());
        out[2..4].copy_from_slice(&self.dest_port.to_be_bytes());
        out[4..8].copy_from_slice(&self.seq.to_be_bytes());
        out[8..12].copy_from_slice(&self.ack.to_be_bytes());
        // reserved (high nibble) | data offset 5 << 4 (low nibble) == 0x50.
        out[12] = 5 << 4;
        out[13] = self.flags;
        out[14..16].copy_from_slice(&self.window.to_be_bytes());
        out[16..18].copy_from_slice(&self.checksum.to_be_bytes());
        out[18..20].copy_from_slice(&self.urgent.to_be_bytes());
        out
    }

    /// Parses 20 big-endian bytes, honouring the data offset for option bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShortTcpHeader`] if `buf` is shorter than the
    /// declared header length.
    pub fn decode(buf: &[u8]) -> Result<(Self, usize), FrameError> {
        if buf.len() < TCP_HEADER_LEN {
            return Err(FrameError::ShortTcpHeader {
                have: buf.len(),
                need: TCP_HEADER_LEN,
            });
        }
        let data_offset = usize::from(buf[12] >> 4) * 4;
        let header_len = data_offset.max(TCP_HEADER_LEN);
        if buf.len() < header_len {
            return Err(FrameError::ShortTcpHeader {
                have: buf.len(),
                need: header_len,
            });
        }
        Ok((
            Self {
                source_port: u16::from_be_bytes([buf[0], buf[1]]),
                dest_port: u16::from_be_bytes([buf[2], buf[3]]),
                seq: u32::from_be_bytes(read4(buf, 4)),
                ack: u32::from_be_bytes(read4(buf, 8)),
                flags: buf[13],
                window: u16::from_be_bytes([buf[14], buf[15]]),
                checksum: u16::from_be_bytes([buf[16], buf[17]]),
                urgent: u16::from_be_bytes([buf[18], buf[19]]),
            },
            header_len,
        ))
    }

    /// True when every bit in `mask` is set.
    #[must_use]
    pub const fn has(self, mask: u8) -> bool {
        self.flags & mask == mask
    }
}

/// A fully decoded packet read off the USB link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuxPacket {
    /// Selector from the mux header.
    pub protocol: u32,
    /// Header layout this packet arrived with.
    pub version: MuxVersion,
    /// Magic carried by the header (`0` on version 1).
    pub magic: u32,
    /// Sequence number carried by the mux header (0 on version 1).
    pub tx_seq: u16,
    /// Peer sequence number carried by the mux header (0 on version 1).
    pub rx_seq: u16,
    /// Payload following the mux header.
    pub payload: Vec<u8>,
}

impl MuxPacket {
    /// Builds a version handshake packet: version 1 header + [`VersionHeader`].
    #[must_use]
    pub fn version(offer: VersionHeader) -> Vec<u8> {
        let body = offer.encode();
        let total = MUX_HEADER_V1_LEN + body.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&MuxHeader::encode_v1(MUX_PROTO_VERSION, total as u32));
        out.extend_from_slice(&body);
        out
    }

    /// Builds the post-handshake setup packet (`MUX_PROTO_SETUP`, payload `0x07`).
    ///
    /// Resets `tx_seq` to 0 and `rx_seq` to `0xffff` for this packet, then
    /// increments `tx_seq` for every following packet per the USB mux v2 wire protocol.
    #[must_use]
    pub fn setup() -> Vec<u8> {
        Self::setup_with_magic(MUX_MAGIC)
    }

    /// Builds the setup packet with an explicit magic.
    #[must_use]
    pub fn setup_with_magic(magic: u32) -> Vec<u8> {
        let payload = [0x07u8];
        let total = MUX_HEADER_V2_LEN + payload.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&MuxHeader::encode_v2_with_magic(
            MUX_PROTO_SETUP,
            total as u32,
            0,
            0xffff,
            magic,
        ));
        out.extend_from_slice(&payload);
        out
    }

    /// Builds a fake-TCP packet wrapping `header` and `payload`.
    #[must_use]
    pub fn tcp(header: &TcpHeader, payload: &[u8], tx_seq: u16, rx_seq: u16) -> Vec<u8> {
        Self::tcp_with_magic(header, payload, tx_seq, rx_seq, MUX_MAGIC)
    }

    /// Builds a fake-TCP packet with an explicit magic.
    #[must_use]
    pub fn tcp_with_magic(
        header: &TcpHeader,
        payload: &[u8],
        tx_seq: u16,
        rx_seq: u16,
        magic: u32,
    ) -> Vec<u8> {
        let tcp = header.encode();
        let total = MUX_HEADER_V2_LEN + TCP_HEADER_LEN + payload.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&MuxHeader::encode_v2_with_magic(
            MUX_PROTO_TCP,
            total as u32,
            tx_seq,
            rx_seq,
            magic,
        ));
        out.extend_from_slice(&tcp);
        out.extend_from_slice(payload);
        out
    }

    /// Splits a complete packet body into its TCP header and data.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::ShortTcpHeader`] when the payload is truncated.
    pub fn split_tcp(payload: &[u8]) -> Result<(TcpHeader, &[u8]), FrameError> {
        let (header, header_len) = TcpHeader::decode(payload)?;
        Ok((header, &payload[header_len..]))
    }
}

/// Reassembles mux packets from arbitrary-length bulk reads.
///
/// A single USB transfer may deliver a partial packet (the device splits
/// anything larger than an endpoint's per-transfer limit) or several packets
/// back to back, so the reader cannot assume one read equals one packet.
#[derive(Debug)]
pub struct FrameDecoder {
    buf: BytesMut,
    version: MuxVersion,
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDecoder {
    /// Creates a decoder expecting the pre-handshake 8-byte header layout.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: BytesMut::with_capacity(USB_MRU * 2),
            version: MuxVersion::V1,
        }
    }

    /// Switches the header layout used for subsequent packets.
    ///
    /// Call this after the device's version reply has been consumed.
    pub fn set_version(&mut self, version: MuxVersion) {
        self.version = version;
    }

    /// Current header layout.
    #[must_use]
    pub fn version(&self) -> MuxVersion {
        self.version
    }

    /// Buffers bytes read from the device.
    pub fn extend_from_slice(&mut self, chunk: &[u8]) {
        if self.buf.capacity().saturating_sub(self.buf.len()) < chunk.len() {
            self.buf.reserve(chunk.len().max(USB_MRU));
        }
        self.buf.extend_from_slice(chunk);
    }

    /// Number of buffered bytes not yet consumed as a packet.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.buf.len()
    }

    /// Zero-copy frame extraction returning the parsed [`MuxHeader`] and a
    /// [`Bytes`] payload sliced from the internal [`BytesMut`] buffer via
    /// `split_to()`.
    ///
    /// # Errors
    ///
    /// Propagates [`FrameError`] for malformed headers after dropping the
    /// offending prefix so the caller can resynchronise onto the next valid V2
    /// header.
    pub(crate) fn next_frame_bytes(&mut self) -> Result<Option<(MuxHeader, Bytes)>, FrameError> {
        let (header, header_len) = match MuxHeader::decode(&self.buf, self.version) {
            Ok(v) => v,
            Err(FrameError::ShortHeader { .. }) => return Ok(None),
            Err(e) => {
                self.drop_corrupt_prefix();
                return Err(e);
            }
        };

        let total = header.length as usize;
        if self.buf.len() < total {
            return Ok(None);
        }

        let mut frame = self.buf.split_to(total);
        frame.advance(header_len);
        Ok(Some((header, frame.freeze())))
    }

    /// Pulls the next complete packet out of the buffer, if one is available.
    ///
    /// # Errors
    ///
    /// Propagates [`FrameError`] for malformed headers. On error the offending
    /// prefix bytes are dropped so the caller can resynchronise onto the next
    /// valid version-2 header (if present in the same USB bulk transfer)
    /// without discarding trailing packets.
    pub fn next_packet(&mut self) -> Result<Option<MuxPacket>, FrameError> {
        let Some((header, payload)) = self.next_frame_bytes()? else {
            return Ok(None);
        };
        Ok(Some(MuxPacket {
            protocol: header.protocol,
            version: header.version,
            magic: header.magic,
            tx_seq: header.tx_seq,
            rx_seq: header.rx_seq,
            payload: payload.to_vec(),
        }))
    }

    /// Drops the corrupt prefix at offset 0 while preserving any valid V2
    /// header (including a split trailing header prefix of 1..15 bytes) that
    /// starts later in the same buffered USB transfer.
    fn drop_corrupt_prefix(&mut self) {
        if self.version == MuxVersion::V2 && self.buf.len() > 1 {
            // First scan for a complete valid V2 header starting at `1..`.
            if self.buf.len() > MUX_HEADER_V2_LEN {
                let max_start = self.buf.len() - MUX_HEADER_V2_LEN;
                for start in 1..=max_start {
                    if MuxHeader::decode(&self.buf[start..], MuxVersion::V2).is_ok() {
                        self.buf.advance(start);
                        return;
                    }
                }
            }
            // No complete header matched; check whether the tail (at most
            // `MUX_HEADER_V2_LEN - 1` bytes) could be the start of a split V2
            // header whose remaining bytes arrive in the next USB bulk read.
            let tail_scan_start = self.buf.len().saturating_sub(MUX_HEADER_V2_LEN - 1).max(1);
            for start in tail_scan_start..self.buf.len() {
                if could_be_v2_header_prefix(&self.buf[start..]) {
                    self.buf.advance(start);
                    return;
                }
            }
        }
        self.buf.clear();
    }

    /// Borrows up to `len` buffered bytes without consuming them.
    ///
    /// The handshake needs this: the device's first packet may be a version
    /// reply (8-byte header) or, when it is already initialised by a previous
    /// host, an ordinary 16-byte-header packet. Deciding requires reading the
    /// protocol selector before choosing a layout.
    #[must_use]
    pub fn peek(&self, len: usize) -> &[u8] {
        &self.buf[..self.buf.len().min(len)]
    }

    /// Drops all buffered bytes.
    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

fn could_be_v2_header_prefix(tail: &[u8]) -> bool {
    if tail.is_empty() || tail.len() >= MUX_HEADER_V2_LEN {
        return false;
    }
    // Bytes 0..4: big-endian protocol (known protocols are all < 256).
    for &b in tail.iter().take(3) {
        if b != 0 {
            return false;
        }
    }
    if tail.len() >= 4 {
        let protocol = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
        if !is_known_protocol(protocol) {
            return false;
        }
    }
    // Bytes 4..8: big-endian length in [MUX_HEADER_V2_LEN, 4 * USB_MTU].
    // Since 4 * USB_MTU = 196_608 = 0x0003_0000, byte 4 must be 0 and byte 5 <= 3.
    if tail.len() >= 5 && tail[4] != 0 {
        return false;
    }
    if tail.len() >= 6 && tail[5] > 3 {
        return false;
    }
    if tail.len() >= 8 {
        let length = u32::from_be_bytes([tail[4], tail[5], tail[6], tail[7]]) as usize;
        if !(MUX_HEADER_V2_LEN..=4 * USB_MTU).contains(&length) {
            return false;
        }
    }
    // Bytes 8..12: big-endian magic prefix matching MUX_MAGIC or MUX_MAGIC_ALT.
    if tail.len() >= 9 {
        let magic_prefix = &tail[8..tail.len().min(12)];
        let m1 = MUX_MAGIC.to_be_bytes();
        let m2 = MUX_MAGIC_ALT.to_be_bytes();
        if !m1.starts_with(magic_prefix) && !m2.starts_with(magic_prefix) {
            return false;
        }
    }
    true
}

fn read4(buf: &[u8], offset: usize) -> [u8; 4] {
    [
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_packet_matches_wire_layout() {
        let packet = MuxPacket::version(VersionHeader::HOST_OFFER);
        assert_eq!(packet.len(), 20);
        // protocol = 0, length = 20, both big-endian, 8-byte header.
        assert_eq!(&packet[0..4], &[0, 0, 0, 0]);
        assert_eq!(&packet[4..8], &[0, 0, 0, 20]);
        // version header: major 2, minor 0, padding 0.
        assert_eq!(&packet[8..12], &[0, 0, 0, 2]);
        assert_eq!(&packet[12..16], &[0, 0, 0, 0]);
        assert_eq!(&packet[16..20], &[0, 0, 0, 0]);
    }

    #[test]
    fn setup_packet_resets_sequence_numbers() {
        let packet = MuxPacket::setup();
        assert_eq!(packet.len(), 17);
        assert_eq!(&packet[0..4], &[0, 0, 0, MUX_PROTO_SETUP as u8]);
        assert_eq!(&packet[4..8], &[0, 0, 0, 17]);
        assert_eq!(&packet[8..12], &MUX_MAGIC.to_be_bytes());
        // tx_seq 0, rx_seq 0xffff.
        assert_eq!(&packet[12..16], &[0, 0, 0xff, 0xff]);
        assert_eq!(packet[16], 0x07);
    }

    #[test]
    fn tcp_packet_round_trips() {
        let header = TcpHeader {
            source_port: 0x1234,
            dest_port: 62078,
            seq: 0,
            ack: 0,
            flags: tcp_flags::SYN,
            window: (TCP_WINDOW >> 8) as u16,
            checksum: 0,
            urgent: 0,
        };
        let packet = MuxPacket::tcp(&header, b"", 1, 0xffff);

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        decoder.extend_from_slice(&packet);
        let decoded = decoder.next_packet().unwrap().unwrap();

        assert_eq!(decoded.protocol, MUX_PROTO_TCP);
        assert_eq!(decoded.tx_seq, 1);
        assert_eq!(decoded.rx_seq, 0xffff);

        let (parsed, data) = MuxPacket::split_tcp(&decoded.payload).unwrap();
        assert_eq!(parsed.source_port, 0x1234);
        assert_eq!(parsed.dest_port, 62078);
        assert!(parsed.has(tcp_flags::SYN));
        assert!(data.is_empty());
    }

    #[test]
    fn decoder_reassembles_split_packets() {
        let header = TcpHeader {
            source_port: 1,
            dest_port: 2,
            flags: tcp_flags::ACK,
            window: 0x200,
            ..TcpHeader::default()
        };
        let packet = MuxPacket::tcp(&header, b"hello world", 2, 3);

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        // Feed in 5-byte chunks, mimicking USB fragmentation.
        for chunk in packet.chunks(5) {
            decoder.extend_from_slice(chunk);
            // Only the final chunk completes the packet.
            if chunk.len() < 5 {
                let decoded = decoder.next_packet().unwrap().unwrap();
                let (_, data) = MuxPacket::split_tcp(&decoded.payload).unwrap();
                assert_eq!(data, b"hello world");
            }
        }
        assert_eq!(decoder.buffered(), 0);
    }

    #[test]
    fn decoder_yields_multiple_packets_from_one_read() {
        let syn = MuxPacket::tcp(
            &TcpHeader {
                flags: tcp_flags::SYN,
                window: 0x200,
                ..TcpHeader::default()
            },
            b"",
            0,
            0,
        );
        let ack = MuxPacket::tcp(
            &TcpHeader {
                flags: tcp_flags::ACK,
                window: 0x200,
                ..TcpHeader::default()
            },
            b"x",
            1,
            0,
        );

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        decoder.extend_from_slice(&syn);
        decoder.extend_from_slice(&ack);

        assert!(decoder.next_packet().unwrap().is_some());
        assert!(decoder.next_packet().unwrap().is_some());
        assert!(decoder.next_packet().unwrap().is_none());
    }

    #[test]
    fn accepts_the_alternate_device_magic() {
        let header = TcpHeader {
            source_port: 1,
            dest_port: 2,
            flags: tcp_flags::ACK,
            window: 0x200,
            ..TcpHeader::default()
        };
        let packet = MuxPacket::tcp_with_magic(&header, b"", 0, 0, MUX_MAGIC_ALT);
        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        decoder.extend_from_slice(&packet);
        assert!(decoder.next_packet().unwrap().is_some());
    }

    #[test]
    fn decoder_rejects_bad_magic() {
        let mut packet = MuxPacket::setup();
        packet[8] = 0xde;
        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        decoder.extend_from_slice(&packet);
        assert_eq!(
            decoder.next_packet(),
            Err(FrameError::BadMagic(0xdeed_face))
        );
        assert_eq!(decoder.buffered(), 0);
    }

    #[test]
    fn decoder_resynchronizes_over_corrupt_prefix_to_trailing_v2_packet() {
        let header = TcpHeader {
            source_port: 0x1001,
            dest_port: 62078,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        let valid = MuxPacket::tcp(&header, b"recovered", 42, 7);

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        let mut combined = vec![0xff, 0x00, 0xff, 0x00, 0x11, 0x22, 0x33, 0x44];
        combined.extend_from_slice(&valid);
        decoder.extend_from_slice(&combined);

        assert!(decoder.next_packet().is_err());
        let pkt = decoder
            .next_packet()
            .expect("resynced decode should succeed")
            .expect("trailing valid V2 packet must be preserved");
        assert_eq!(pkt.tx_seq, 42);
        let (_, data) = MuxPacket::split_tcp(&pkt.payload).unwrap();
        assert_eq!(data, b"recovered");
        assert_eq!(decoder.buffered(), 0);
    }

    #[test]
    fn decoder_preserves_split_tail_v2_header_across_corrupt_prefix() {
        let header = TcpHeader {
            source_port: 0x2002,
            dest_port: 62078,
            flags: tcp_flags::ACK | tcp_flags::PSH,
            window: 0x200,
            ..TcpHeader::default()
        };
        let valid = MuxPacket::tcp(&header, b"split-tail", 99, 12);

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        // Feed corrupt prefix + only the first 10 bytes of the valid V2 header.
        let mut first_chunk = vec![0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x12, 0x34];
        first_chunk.extend_from_slice(&valid[..10]);
        decoder.extend_from_slice(&first_chunk);

        // First call reports the corrupt prefix error and preserves the 10-byte tail.
        assert!(decoder.next_packet().is_err());
        assert_eq!(decoder.buffered(), 10);
        // Not enough bytes for the full header yet.
        assert_eq!(decoder.next_packet().unwrap(), None);

        // Second USB bulk read delivers the remaining bytes of the valid packet.
        decoder.extend_from_slice(&valid[10..]);
        let pkt = decoder
            .next_packet()
            .expect("split tail packet should decode")
            .expect("packet should be complete");
        assert_eq!(pkt.tx_seq, 99);
        assert_eq!(pkt.rx_seq, 12);
        let (_, data) = MuxPacket::split_tcp(&pkt.payload).unwrap();
        assert_eq!(data, b"split-tail");
        assert_eq!(decoder.buffered(), 0);
    }

    #[test]
    fn decoder_rejects_unknown_protocol_and_resynchronizes() {
        let bogus_hdr = MuxHeader::encode_v2(0xdead_beef, 20, 1, 0);
        let mut bogus = bogus_hdr.to_vec();
        bogus.extend_from_slice(&[1, 2, 3, 4]);

        let valid = MuxPacket::tcp(
            &TcpHeader {
                source_port: 10,
                dest_port: 20,
                flags: tcp_flags::ACK,
                window: 0x200,
                ..TcpHeader::default()
            },
            b"after-unknown",
            7,
            3,
        );

        // Direct decode rejects UnknownProtocol.
        assert_eq!(
            MuxHeader::decode(&bogus, MuxVersion::V2),
            Err(FrameError::UnknownProtocol(0xdead_beef))
        );

        // Stream resync skips the unknown-protocol frame and decodes the trailing valid packet.
        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);
        decoder.extend_from_slice(&bogus);
        decoder.extend_from_slice(&valid);

        let err = decoder.next_packet().unwrap_err();
        assert_eq!(err, FrameError::UnknownProtocol(0xdead_beef));
        assert!(err.is_recoverable());

        let pkt = decoder
            .next_packet()
            .expect("resync after unknown protocol should succeed")
            .expect("trailing valid packet should be decoded");
        assert_eq!(pkt.tx_seq, 7);
        let (_, data) = MuxPacket::split_tcp(&pkt.payload).unwrap();
        assert_eq!(data, b"after-unknown");
        assert_eq!(decoder.buffered(), 0);
    }

    #[test]
    fn tcp_flags_are_detected() {
        let header = TcpHeader {
            flags: tcp_flags::SYN | tcp_flags::ACK,
            ..TcpHeader::default()
        };
        assert!(header.has(tcp_flags::SYN));
        assert!(header.has(tcp_flags::ACK));
        assert!(!header.has(tcp_flags::RST));
        assert!(header.has(tcp_flags::SYN | tcp_flags::ACK));
    }

    #[test]
    fn bytes_mut_zero_copy_resyncs_across_multiple_corrupt_prefixes_and_alt_magic() {
        let pkt1 = MuxPacket::tcp_with_magic(
            &TcpHeader {
                source_port: 100,
                dest_port: 62078,
                flags: tcp_flags::ACK | tcp_flags::PSH,
                window: 0x200,
                ..TcpHeader::default()
            },
            b"frame-one",
            11,
            1,
            MUX_MAGIC,
        );
        let pkt2 = MuxPacket::tcp_with_magic(
            &TcpHeader {
                source_port: 100,
                dest_port: 62078,
                flags: tcp_flags::ACK | tcp_flags::PSH,
                window: 0x200,
                ..TcpHeader::default()
            },
            b"frame-two",
            12,
            2,
            MUX_MAGIC_ALT,
        );

        let mut decoder = FrameDecoder::new();
        decoder.set_version(MuxVersion::V2);

        // Corrupt prefix -> pkt1 -> corrupt bytes -> split prefix of pkt2 (first 11 bytes).
        let mut wire = vec![0x99, 0x88, 0x77, 0x66, 0x55];
        wire.extend_from_slice(&pkt1);
        wire.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe]);
        wire.extend_from_slice(&pkt2[..11]);
        decoder.extend_from_slice(&wire);

        // 1. Corrupt prefix error -> resyncs onto pkt1.
        assert!(decoder.next_frame_bytes().unwrap_err().is_recoverable());
        let (hdr1, payload1) = decoder
            .next_frame_bytes()
            .expect("pkt1 should decode cleanly")
            .expect("pkt1 must be present");
        assert_eq!(hdr1.tx_seq, 11);
        assert_eq!(hdr1.magic, MUX_MAGIC);
        let (_, data1) = MuxPacket::split_tcp(&payload1).unwrap();
        assert_eq!(data1, b"frame-one");

        // 2. Second corrupt prefix error -> preserves the 11-byte split header of pkt2.
        assert!(decoder.next_frame_bytes().unwrap_err().is_recoverable());
        assert_eq!(decoder.buffered(), 11);
        assert!(decoder.next_frame_bytes().unwrap().is_none());

        // 3. Deliver remainder of pkt2 -> decodes cleanly with zero bytes left over.
        decoder.extend_from_slice(&pkt2[11..]);
        let (hdr2, payload2) = decoder
            .next_frame_bytes()
            .expect("pkt2 should decode cleanly")
            .expect("pkt2 must be present");
        assert_eq!(hdr2.tx_seq, 12);
        assert_eq!(hdr2.magic, MUX_MAGIC_ALT);
        let (_, data2) = MuxPacket::split_tcp(&payload2).unwrap();
        assert_eq!(data2, b"frame-two");
        assert_eq!(decoder.buffered(), 0);
    }
}
