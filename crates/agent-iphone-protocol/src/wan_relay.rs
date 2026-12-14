//! End-to-end encrypted outbound NAT-traversing WAN relay hub & stream multiplexer (`C1.5`).
//!
//! Security model (100% clean-room MIT Rust, zero `unsafe`):
//! - Neither `WanRelayMuxBridge` (behind NAT near the iPhone) nor `WanRelayMuxController`
//!   (remote cloud/Linux/Windows agent host) requires any open inbound ports.
//! - The untrusted [`WanRelayServer`] pairs `Bridge` and `Controller` by opaque `room_id`
//!   and NEVER possesses [`PairingSecret`] or sees plaintext after room pairing.
//! - End-to-end handshake performs ephemeral X25519 ECDH (`x25519-dalek`) authenticated with
//!   HMAC-SHA256 transcript MACs over the shared `PairingSecret`, deriving directional
//!   `ChaCha20-Poly1305` AEAD keys with strictly monotonic 64-bit sequence counters (replay-proof).

use std::collections::{BTreeSet, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as BASE64URL;
use chacha20poly1305::aead::{Aead, Payload};
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce as ChaChaNonce};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, mpsc, oneshot};
use uuid::Uuid;
use x25519_dalek::{PublicKey, StaticSecret};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{ProtocolError, ProtocolResult};
use crate::tailnet::TailnetTimeoutProfile;

type HmacSha256 = Hmac<Sha256>;

/// Wire magic sent to [`WanRelayServer`] during room registration.
pub const RELAY_ROOM_MAGIC: &[u8; 4] = b"AIRL";
/// Wire protocol version for room registration and E2E handshake.
pub const RELAY_PROTOCOL_VERSION: u8 = 1;
/// Maximum allowed encrypted relay frame size (4 MiB).
pub const MAX_RELAY_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Default max concurrent paired + pending rooms on [`WanRelayServer`].
pub const DEFAULT_MAX_RELAY_ROOMS: usize = 64;
/// Default idle timeout for unpaired relay rooms waiting on peer arrival.
pub const DEFAULT_RELAY_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

const HANDSHAKE_DOMAIN_SEP: &[u8] = b"agent-iphone-wan-relay-v1";
const HELLO_WIRE_LEN: usize = 1 + 32 + 16 + 32; // role(1) + pub(32) + nonce(16) + mac(32)

fn random_bytes<const N: usize>() -> ProtocolResult<[u8; N]> {
    let mut buf = [0u8; N];
    aws_lc_rs::rand::fill(&mut buf).map_err(|_| ProtocolError::Service {
        service: "wan_relay".to_owned(),
        message: "CSPRNG fill failed".to_owned(),
    })?;
    Ok(buf)
}

/// Endpoint role participating in a WAN relay room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum RelayRole {
    /// Host/companion attached to the iPhone behind NAT.
    Bridge = 1,
    /// Remote cloud/agent host driving the iPhone over the relay.
    Controller = 2,
}

impl RelayRole {
    fn from_wire(byte: u8) -> ProtocolResult<Self> {
        match byte {
            1 => Ok(Self::Bridge),
            2 => Ok(Self::Controller),
            other => Err(ProtocolError::InvalidArgument(format!(
                "invalid WAN relay role byte: {other}"
            ))),
        }
    }

    const fn opposite(self) -> Self {
        match self {
            Self::Bridge => Self::Controller,
            Self::Controller => Self::Bridge,
        }
    }
}

/// 32-byte shared pairing secret known ONLY to `Bridge` and `Controller` (never the relay server).
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct PairingSecret([u8; 32]);

impl std::fmt::Debug for PairingSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PairingSecret([REDACTED])")
    }
}

impl PairingSecret {
    /// Generate a fresh 32-byte random pairing secret.
    pub fn generate() -> ProtocolResult<Self> {
        Ok(Self(random_bytes::<32>()?))
    }

    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode as an unpadded base64url token suitable for pairing URI / env sharing.
    pub fn to_base64url(&self) -> String {
        BASE64URL.encode(self.0)
    }

    /// Decode a base64url pairing secret token (must be exactly 32 decoded bytes).
    pub fn from_base64url(encoded: &str) -> ProtocolResult<Self> {
        let bytes = BASE64URL.decode(encoded.trim()).map_err(|e| {
            ProtocolError::InvalidArgument(format!("invalid base64url pairing secret: {e}"))
        })?;
        if bytes.len() != 32 {
            return Err(ProtocolError::InvalidArgument(format!(
                "pairing secret must be 32 bytes, got {}",
                bytes.len()
            )));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&bytes);
        Ok(Self(arr))
    }
}

// ============================================================================
// 1. Cryptographic Handshake & Replay-Proof ChaCha20-Poly1305 Framing
// ============================================================================

/// Directional X25519 + ChaCha20-Poly1305 session cipher with monotonic 64-bit sequence counters.
pub struct RelaySessionCrypto {
    tx_cipher: ChaCha20Poly1305,
    rx_cipher: ChaCha20Poly1305,
    tx_iv_prefix: [u8; 4],
    rx_iv_prefix: [u8; 4],
    tx_seq: u64,
    rx_seq: u64,
}

impl std::fmt::Debug for RelaySessionCrypto {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelaySessionCrypto")
            .field("tx_seq", &self.tx_seq)
            .field("rx_seq", &self.rx_seq)
            .finish_non_exhaustive()
    }
}

/// Split send half of an established [`RelaySessionCrypto`].
pub struct RelaySessionTx {
    cipher: ChaCha20Poly1305,
    iv_prefix: [u8; 4],
    seq: u64,
}

/// Split receive half of an established [`RelaySessionCrypto`].
pub struct RelaySessionRx {
    cipher: ChaCha20Poly1305,
    iv_prefix: [u8; 4],
    seq: u64,
}

fn compute_hello_mac(
    secret: &PairingSecret,
    session_id: &str,
    role: RelayRole,
    eph_pub: &[u8; 32],
    nonce: &[u8; 16],
) -> ProtocolResult<[u8; 32]> {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(secret.as_bytes()).map_err(|e| {
        ProtocolError::Pairing(format!("HMAC init failed for relay handshake: {e}"))
    })?;
    mac.update(HANDSHAKE_DOMAIN_SEP);
    mac.update(session_id.as_bytes());
    mac.update(&[role as u8]);
    mac.update(eph_pub);
    mac.update(nonce);
    let bytes = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn hmac_derive(key: &[u8], info: &[u8]) -> ProtocolResult<Zeroizing<[u8; 32]>> {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(key)
        .map_err(|e| ProtocolError::Pairing(format!("HMAC key derivation failed: {e}")))?;
    mac.update(info);
    let raw = mac.finalize().into_bytes();
    let mut out = Zeroizing::new([0u8; 32]);
    out.copy_from_slice(&raw);
    Ok(out)
}

fn make_chacha_nonce(prefix: &[u8; 4], seq: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[..4].copy_from_slice(prefix);
    n[4..12].copy_from_slice(&seq.to_be_bytes());
    n
}

impl RelaySessionCrypto {
    /// Perform the authenticated ephemeral X25519 + HMAC-SHA256 handshake over `stream`.
    pub async fn handshake<S>(
        stream: &mut S,
        role: RelayRole,
        session_id: &str,
        pairing_secret: &PairingSecret,
    ) -> ProtocolResult<Self>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        if session_id.trim().is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "WAN relay session_id must not be empty".to_owned(),
            ));
        }
        let my_secret_raw = Zeroizing::new(random_bytes::<32>()?);
        let my_secret = StaticSecret::from(*my_secret_raw);
        let my_pub = PublicKey::from(&my_secret);
        let my_pub_bytes = my_pub.to_bytes();
        let my_nonce = random_bytes::<16>()?;
        let my_mac = compute_hello_mac(pairing_secret, session_id, role, &my_pub_bytes, &my_nonce)?;

        let mut hello_out = [0u8; HELLO_WIRE_LEN];
        hello_out[0] = role as u8;
        hello_out[1..33].copy_from_slice(&my_pub_bytes);
        hello_out[33..49].copy_from_slice(&my_nonce);
        hello_out[49..81].copy_from_slice(&my_mac);

        // Send our Hello, then read peer's Hello (both sides write 81 bytes first so no deadlock).
        stream.write_all(&hello_out).await?;
        stream.flush().await?;

        let mut hello_in = [0u8; HELLO_WIRE_LEN];
        stream.read_exact(&mut hello_in).await?;

        let peer_role = RelayRole::from_wire(hello_in[0])?;
        if peer_role != role.opposite() {
            return Err(ProtocolError::Pairing(format!(
                "WAN relay role mismatch: expected {:?}, peer sent {:?}",
                role.opposite(),
                peer_role
            )));
        }
        let mut peer_pub_bytes = [0u8; 32];
        peer_pub_bytes.copy_from_slice(&hello_in[1..33]);
        let mut peer_nonce = [0u8; 16];
        peer_nonce.copy_from_slice(&hello_in[33..49]);
        let peer_mac_slice = &hello_in[49..81];

        // Constant-time HMAC verification against pairing_secret.
        let mut verifier = <HmacSha256 as Mac>::new_from_slice(pairing_secret.as_bytes())
            .map_err(|e| ProtocolError::Pairing(format!("HMAC verifier init failed: {e}")))?;
        verifier.update(HANDSHAKE_DOMAIN_SEP);
        verifier.update(session_id.as_bytes());
        verifier.update(&[peer_role as u8]);
        verifier.update(&peer_pub_bytes);
        verifier.update(&peer_nonce);
        verifier.verify_slice(peer_mac_slice).map_err(|_| {
            ProtocolError::Pairing(
                "WAN relay handshake HMAC verification failed (wrong pairing_secret or tampered peer)"
                    .to_owned(),
            )
        })?;

        let peer_pub = PublicKey::from(peer_pub_bytes);
        let shared = my_secret.diffie_hellman(&peer_pub);
        if shared.as_bytes().iter().all(|&b| b == 0) {
            return Err(ProtocolError::Pairing(
                "X25519 shared secret is all-zero (low-order peer public key)".to_owned(),
            ));
        }

        let (bridge_pub, ctrl_pub, bridge_nonce, ctrl_nonce) = match role {
            RelayRole::Bridge => (&my_pub_bytes, &peer_pub_bytes, &my_nonce, &peer_nonce),
            RelayRole::Controller => (&peer_pub_bytes, &my_pub_bytes, &peer_nonce, &my_nonce),
        };

        // Extract PRK binding DH shared secret + PSK + both ephemeral keys + nonces + session_id.
        let mut prk_mac = <HmacSha256 as Mac>::new_from_slice(pairing_secret.as_bytes())
            .map_err(|e| ProtocolError::Pairing(format!("PRK HMAC init failed: {e}")))?;
        prk_mac.update(shared.as_bytes());
        prk_mac.update(bridge_pub);
        prk_mac.update(ctrl_pub);
        prk_mac.update(bridge_nonce);
        prk_mac.update(ctrl_nonce);
        prk_mac.update(session_id.as_bytes());
        let prk = Zeroizing::new(prk_mac.finalize().into_bytes().to_vec());

        let b2c_key = hmac_derive(&prk[..], b"b2c-key-v1")?;
        let c2b_key = hmac_derive(&prk[..], b"c2b-key-v1")?;
        let b2c_iv_full = hmac_derive(&prk[..], b"b2c-iv-v1")?;
        let c2b_iv_full = hmac_derive(&prk[..], b"c2b-iv-v1")?;

        let mut b2c_iv = [0u8; 4];
        b2c_iv.copy_from_slice(&b2c_iv_full[..4]);
        let mut c2b_iv = [0u8; 4];
        c2b_iv.copy_from_slice(&c2b_iv_full[..4]);

        let (tx_key, rx_key, tx_iv_prefix, rx_iv_prefix) = match role {
            RelayRole::Bridge => (&b2c_key, &c2b_key, b2c_iv, c2b_iv),
            RelayRole::Controller => (&c2b_key, &b2c_key, c2b_iv, b2c_iv),
        };

        let tx_cipher = ChaCha20Poly1305::new(tx_key.as_slice().into());
        let rx_cipher = ChaCha20Poly1305::new(rx_key.as_slice().into());

        Ok(Self {
            tx_cipher,
            rx_cipher,
            tx_iv_prefix,
            rx_iv_prefix,
            tx_seq: 0,
            rx_seq: 0,
        })
    }

    /// Split into independent TX and RX halves for full-duplex async streaming.
    pub fn split(self) -> (RelaySessionTx, RelaySessionRx) {
        (
            RelaySessionTx {
                cipher: self.tx_cipher,
                iv_prefix: self.tx_iv_prefix,
                seq: self.tx_seq,
            },
            RelaySessionRx {
                cipher: self.rx_cipher,
                iv_prefix: self.rx_iv_prefix,
                seq: self.rx_seq,
            },
        )
    }

    /// Seal a plaintext payload into an authenticated wire frame (`len(4) || seq(8) || ct+tag`).
    pub fn seal_frame(&mut self, plaintext: &[u8]) -> ProtocolResult<Vec<u8>> {
        seal_with_state(
            &self.tx_cipher,
            &self.tx_iv_prefix,
            &mut self.tx_seq,
            plaintext,
        )
    }

    /// Open and authenticate a wire frame body (`seq(8) || ct+tag`).
    pub fn open_frame_body(&mut self, body: &[u8]) -> ProtocolResult<Vec<u8>> {
        open_with_state(&self.rx_cipher, &self.rx_iv_prefix, &mut self.rx_seq, body)
    }
}

fn seal_with_state(
    cipher: &ChaCha20Poly1305,
    iv_prefix: &[u8; 4],
    seq_counter: &mut u64,
    plaintext: &[u8],
) -> ProtocolResult<Vec<u8>> {
    if plaintext.len() > MAX_RELAY_FRAME_BYTES {
        return Err(ProtocolError::InvalidArgument(format!(
            "relay frame plaintext ({} bytes) exceeds limit ({MAX_RELAY_FRAME_BYTES})",
            plaintext.len()
        )));
    }
    let seq = *seq_counter;
    *seq_counter = seq.checked_add(1).ok_or_else(|| {
        ProtocolError::Connection("WAN relay TX sequence counter exhausted".to_owned())
    })?;
    let nonce_bytes = make_chacha_nonce(iv_prefix, seq);
    let aad = seq.to_be_bytes();
    let ciphertext = cipher
        .encrypt(
            ChaChaNonce::from_slice(&nonce_bytes),
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| ProtocolError::Connection("ChaCha20-Poly1305 encryption failed".to_owned()))?;

    let body_len = 8 + ciphertext.len();
    let mut out = Vec::with_capacity(4 + body_len);
    out.extend_from_slice(&(body_len as u32).to_be_bytes());
    out.extend_from_slice(&aad);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

fn open_with_state(
    cipher: &ChaCha20Poly1305,
    iv_prefix: &[u8; 4],
    seq_counter: &mut u64,
    body: &[u8],
) -> ProtocolResult<Vec<u8>> {
    if body.len() < 8 + 16 {
        return Err(ProtocolError::Connection(
            "encrypted WAN relay frame too short".to_owned(),
        ));
    }
    let seq = u64::from_be_bytes([
        body[0], body[1], body[2], body[3], body[4], body[5], body[6], body[7],
    ]);
    if seq != *seq_counter {
        return Err(ProtocolError::Pairing(format!(
            "WAN relay replay/reorder detected: expected seq {}, got {seq}",
            *seq_counter
        )));
    }
    let nonce_bytes = make_chacha_nonce(iv_prefix, seq);
    let plaintext = cipher
        .decrypt(
            ChaChaNonce::from_slice(&nonce_bytes),
            Payload {
                msg: &body[8..],
                aad: &body[..8],
            },
        )
        .map_err(|_| {
            ProtocolError::Pairing(
                "WAN relay AEAD authentication failed (tampered ciphertext or tag)".to_owned(),
            )
        })?;
    *seq_counter = seq.checked_add(1).ok_or_else(|| {
        ProtocolError::Connection("WAN relay RX sequence counter exhausted".to_owned())
    })?;
    Ok(plaintext)
}

impl RelaySessionTx {
    pub async fn write_encrypted<W: AsyncWrite + Unpin>(
        &mut self,
        writer: &mut W,
        plaintext: &[u8],
    ) -> ProtocolResult<()> {
        let wire = seal_with_state(&self.cipher, &self.iv_prefix, &mut self.seq, plaintext)?;
        writer.write_all(&wire).await?;
        writer.flush().await?;
        Ok(())
    }

    pub async fn write_frame<W: AsyncWrite + Unpin>(
        &mut self,
        writer: &mut W,
        frame: &RelayFrame,
    ) -> ProtocolResult<()> {
        let encoded = frame.encode_bytes()?;
        self.write_encrypted(writer, &encoded).await
    }
}

impl RelaySessionRx {
    pub async fn read_encrypted<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> ProtocolResult<Vec<u8>> {
        let mut len_buf = [0u8; 4];
        reader.read_exact(&mut len_buf).await?;
        let body_len = u32::from_be_bytes(len_buf) as usize;
        if !(24..=MAX_RELAY_FRAME_BYTES + 24).contains(&body_len) {
            return Err(ProtocolError::Connection(format!(
                "invalid encrypted WAN relay frame length: {body_len}"
            )));
        }
        let mut body = vec![0u8; body_len];
        reader.read_exact(&mut body).await?;
        open_with_state(&self.cipher, &self.iv_prefix, &mut self.seq, &body)
    }

    pub async fn read_frame<R: AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
    ) -> ProtocolResult<RelayFrame> {
        let plain = self.read_encrypted(reader).await?;
        RelayFrame::decode_bytes(&plain)
    }
}

// ============================================================================
// 2. Multiplexed Frame Wire Format
// ============================================================================

/// Logical multiplexed frame carried inside the E2E ChaCha20-Poly1305 tunnel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RelayFrame {
    OpenTcp {
        channel_id: u32,
        target_port: u16,
    },
    OpenAck {
        channel_id: u32,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    Data {
        channel_id: u32,
        payload: Vec<u8>,
    },
    Close {
        channel_id: u32,
    },
    McpJsonRpc {
        request_id: String,
        payload: String,
    },
    Ping {
        ts_ms: u64,
    },
    Pong {
        ts_ms: u64,
    },
}

impl RelayFrame {
    /// Encode to compact binary representation (no base64 expansion on TCP data frames).
    pub fn encode_bytes(&self) -> ProtocolResult<Vec<u8>> {
        let mut out = Vec::new();
        match self {
            Self::OpenTcp {
                channel_id,
                target_port,
            } => {
                out.push(1);
                out.extend_from_slice(&channel_id.to_be_bytes());
                out.extend_from_slice(&target_port.to_be_bytes());
            }
            Self::OpenAck {
                channel_id,
                ok,
                error,
            } => {
                out.push(2);
                out.extend_from_slice(&channel_id.to_be_bytes());
                out.push(u8::from(*ok));
                let err_bytes = error.as_deref().unwrap_or_default().as_bytes();
                let err_len = u16::try_from(err_bytes.len()).map_err(|_| {
                    ProtocolError::InvalidArgument("OpenAck error string exceeds u16".to_owned())
                })?;
                out.extend_from_slice(&err_len.to_be_bytes());
                out.extend_from_slice(err_bytes);
            }
            Self::Data {
                channel_id,
                payload,
            } => {
                out.push(3);
                out.extend_from_slice(&channel_id.to_be_bytes());
                out.extend_from_slice(payload);
            }
            Self::Close { channel_id } => {
                out.push(4);
                out.extend_from_slice(&channel_id.to_be_bytes());
            }
            Self::McpJsonRpc {
                request_id,
                payload,
            } => {
                out.push(5);
                let id_bytes = request_id.as_bytes();
                let id_len = u16::try_from(id_bytes.len()).map_err(|_| {
                    ProtocolError::InvalidArgument("McpJsonRpc request_id exceeds u16".to_owned())
                })?;
                out.extend_from_slice(&id_len.to_be_bytes());
                out.extend_from_slice(id_bytes);
                out.extend_from_slice(payload.as_bytes());
            }
            Self::Ping { ts_ms } => {
                out.push(6);
                out.extend_from_slice(&ts_ms.to_be_bytes());
            }
            Self::Pong { ts_ms } => {
                out.push(7);
                out.extend_from_slice(&ts_ms.to_be_bytes());
            }
        }
        Ok(out)
    }

    /// Decode from compact binary representation produced by [`Self::encode_bytes`].
    pub fn decode_bytes(raw: &[u8]) -> ProtocolResult<Self> {
        let &tag = raw.first().ok_or_else(|| {
            ProtocolError::InvalidArgument("empty WAN relay frame payload".to_owned())
        })?;
        match tag {
            1 => {
                if raw.len() != 7 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid OpenTcp frame".to_owned(),
                    ));
                }
                let channel_id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
                let target_port = u16::from_be_bytes([raw[5], raw[6]]);
                Ok(Self::OpenTcp {
                    channel_id,
                    target_port,
                })
            }
            2 => {
                if raw.len() < 8 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid OpenAck frame".to_owned(),
                    ));
                }
                let channel_id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
                let ok = raw[5] != 0;
                let err_len = u16::from_be_bytes([raw[6], raw[7]]) as usize;
                let err_slice = raw.get(8..8 + err_len).ok_or_else(|| {
                    ProtocolError::InvalidArgument("truncated OpenAck error string".to_owned())
                })?;
                let error = if err_len == 0 {
                    None
                } else {
                    Some(String::from_utf8_lossy(err_slice).into_owned())
                };
                Ok(Self::OpenAck {
                    channel_id,
                    ok,
                    error,
                })
            }
            3 => {
                if raw.len() < 5 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid Data frame".to_owned(),
                    ));
                }
                let channel_id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
                Ok(Self::Data {
                    channel_id,
                    payload: raw[5..].to_vec(),
                })
            }
            4 => {
                if raw.len() != 5 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid Close frame".to_owned(),
                    ));
                }
                let channel_id = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]);
                Ok(Self::Close { channel_id })
            }
            5 => {
                if raw.len() < 3 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid McpJsonRpc frame".to_owned(),
                    ));
                }
                let id_len = u16::from_be_bytes([raw[1], raw[2]]) as usize;
                let id_slice = raw.get(3..3 + id_len).ok_or_else(|| {
                    ProtocolError::InvalidArgument("truncated McpJsonRpc request_id".to_owned())
                })?;
                let request_id = String::from_utf8(id_slice.to_vec()).map_err(|e| {
                    ProtocolError::InvalidArgument(format!("invalid UTF-8 request_id: {e}"))
                })?;
                let payload = String::from_utf8(raw[3 + id_len..].to_vec()).map_err(|e| {
                    ProtocolError::InvalidArgument(format!("invalid UTF-8 MCP payload: {e}"))
                })?;
                Ok(Self::McpJsonRpc {
                    request_id,
                    payload,
                })
            }
            6 => {
                if raw.len() != 9 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid Ping frame".to_owned(),
                    ));
                }
                let ts_ms = u64::from_be_bytes([
                    raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7], raw[8],
                ]);
                Ok(Self::Ping { ts_ms })
            }
            7 => {
                if raw.len() != 9 {
                    return Err(ProtocolError::InvalidArgument(
                        "invalid Pong frame".to_owned(),
                    ));
                }
                let ts_ms = u64::from_be_bytes([
                    raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7], raw[8],
                ]);
                Ok(Self::Pong { ts_ms })
            }
            other => Err(ProtocolError::InvalidArgument(format!(
                "unknown WAN relay frame tag: {other}"
            ))),
        }
    }
}

// ============================================================================
// 3. Untrusted WAN Relay Hub (`WanRelayServer`)
// ============================================================================

/// Configuration for [`WanRelayServer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WanRelayServerConfig {
    pub max_concurrent_rooms: usize,
    pub idle_timeout: Duration,
}

impl Default for WanRelayServerConfig {
    fn default() -> Self {
        Self {
            max_concurrent_rooms: DEFAULT_MAX_RELAY_ROOMS,
            idle_timeout: DEFAULT_RELAY_IDLE_TIMEOUT,
        }
    }
}

struct PendingRoomEntry {
    role: RelayRole,
    stream: TcpStream,
    created_at: Instant,
}

/// Untrusted TCP relay server that pairs `Bridge` and `Controller` by `room_id` and forwards
/// opaque ciphertext bytes without any access to [`PairingSecret`].
pub struct WanRelayServer {
    listener: TcpListener,
    config: WanRelayServerConfig,
}

/// Handle to a running background [`WanRelayServer`].
pub struct WanRelayServerHandle {
    local_addr: SocketAddr,
    active_rooms: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
    closed: bool,
}

impl WanRelayServerHandle {
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn active_rooms(&self) -> usize {
        self.active_rooms.load(Ordering::SeqCst)
    }

    /// Wait until the server loop exits (cancellation-safe and idempotent).
    pub async fn wait_closed(&mut self) {
        if self.closed {
            return;
        }
        let _ = (&mut self.task).await;
        self.closed = true;
    }

    pub fn shutdown(self) {
        self.task.abort();
    }
}

impl WanRelayServer {
    pub async fn bind(addr: SocketAddr, config: WanRelayServerConfig) -> ProtocolResult<Self> {
        let listener = TcpListener::bind(addr).await?;
        Ok(Self { listener, config })
    }

    pub fn local_addr(&self) -> ProtocolResult<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }

    /// Spawn the relay accept & room-pairing loop on Tokio.
    pub fn spawn(self) -> ProtocolResult<WanRelayServerHandle> {
        let local_addr = self.listener.local_addr()?;
        let active_rooms = Arc::new(AtomicUsize::new(0));
        let active_clone = Arc::clone(&active_rooms);
        let config = self.config;
        let listener = self.listener;

        let pending: Arc<Mutex<HashMap<String, PendingRoomEntry>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _peer)) = listener.accept().await else {
                    break;
                };
                let pending_c = Arc::clone(&pending);
                let active_c = Arc::clone(&active_clone);
                tokio::spawn(async move {
                    let _ = handle_relay_client(stream, pending_c, active_c, config).await;
                });
            }
        });

        Ok(WanRelayServerHandle {
            local_addr,
            active_rooms,
            task,
            closed: false,
        })
    }
}

async fn send_relay_reg_error(stream: &mut TcpStream, msg: &str) {
    let bytes = msg.as_bytes();
    let len = (bytes.len().min(u16::MAX as usize)) as u16;
    let mut buf = Vec::with_capacity(3 + len as usize);
    buf.push(0x01);
    buf.extend_from_slice(&len.to_be_bytes());
    buf.extend_from_slice(&bytes[..len as usize]);
    let _ = stream.write_all(&buf).await;
    let _ = stream.flush().await;
}

async fn handle_relay_client(
    mut stream: TcpStream,
    pending: Arc<Mutex<HashMap<String, PendingRoomEntry>>>,
    active_rooms: Arc<AtomicUsize>,
    config: WanRelayServerConfig,
) -> ProtocolResult<()> {
    let _ = stream.set_nodelay(true);
    let mut header = [0u8; 8];
    tokio::time::timeout(Duration::from_secs(10), stream.read_exact(&mut header))
        .await
        .map_err(|_| ProtocolError::Timeout("relay registration timed out".to_owned()))??;

    if &header[0..4] != RELAY_ROOM_MAGIC || header[4] != RELAY_PROTOCOL_VERSION {
        send_relay_reg_error(&mut stream, "invalid relay magic or version").await;
        return Ok(());
    }
    let role = match RelayRole::from_wire(header[5]) {
        Ok(r) => r,
        Err(_) => {
            send_relay_reg_error(&mut stream, "invalid relay role").await;
            return Ok(());
        }
    };
    let room_len = u16::from_be_bytes([header[6], header[7]]) as usize;
    if room_len == 0 || room_len > 128 {
        send_relay_reg_error(&mut stream, "room_id length out of bounds (1..=128)").await;
        return Ok(());
    }
    let mut room_bytes = vec![0u8; room_len];
    tokio::time::timeout(Duration::from_secs(10), stream.read_exact(&mut room_bytes))
        .await
        .map_err(|_| ProtocolError::Timeout("relay room_id read timed out".to_owned()))??;
    let room_id = match String::from_utf8(room_bytes) {
        Ok(s) => s,
        Err(_) => {
            send_relay_reg_error(&mut stream, "room_id must be valid UTF-8").await;
            return Ok(());
        }
    };

    let matched_pair: Option<(TcpStream, TcpStream)> = {
        let mut guard = pending.lock().await;
        // Evict expired pending rooms.
        let now = Instant::now();
        guard.retain(|_, entry| now.duration_since(entry.created_at) < config.idle_timeout);

        if let Some(existing) = guard.remove(&room_id) {
            // Probe whether the waiting peer's TCP socket is still alive without consuming any
            // buffered bytes (`peek` + 1ms timeout, zero `unsafe`). If it already closed (EOF or
            // reset), evict the dead slot so a fresh peer can register or pair cleanly.
            let mut probe = [0u8; 1];
            let existing_alive = match tokio::time::timeout(
                Duration::from_millis(1),
                existing.stream.peek(&mut probe),
            )
            .await
            {
                Err(_) => true,
                Ok(Ok(n)) if n > 0 => true,
                Ok(Ok(0)) | Ok(Err(_)) => false,
                Ok(Ok(_)) => true,
            };
            if existing_alive {
                if existing.role == role {
                    // Reject duplicate same-role join instead of displacing an active waiting peer.
                    guard.insert(room_id, existing);
                    drop(guard);
                    send_relay_reg_error(&mut stream, "room role already occupied").await;
                    return Ok(());
                }
                Some((stream, existing.stream))
            } else {
                // Dead waiting slot evicted — register this newly connected live peer instead.
                let current_total = active_rooms.load(Ordering::SeqCst) + guard.len();
                if current_total >= config.max_concurrent_rooms {
                    send_relay_reg_error(&mut stream, "relay server room limit reached").await;
                    return Ok(());
                }
                guard.insert(
                    room_id.clone(),
                    PendingRoomEntry {
                        role,
                        stream,
                        created_at: now,
                    },
                );
                None
            }
        } else {
            let current_total = active_rooms.load(Ordering::SeqCst) + guard.len();
            if current_total >= config.max_concurrent_rooms {
                send_relay_reg_error(&mut stream, "relay server room limit reached").await;
                return Ok(());
            }
            guard.insert(
                room_id.clone(),
                PendingRoomEntry {
                    role,
                    stream,
                    created_at: now,
                },
            );
            None
        }
    };

    if let Some((mut my_stream, mut peer_stream)) = matched_pair {
        // Notify both peers that the room is paired (`0x00`), then blindly forward opaque bytes.
        if my_stream.write_all(&[0x00]).await.is_ok()
            && my_stream.flush().await.is_ok()
            && peer_stream.write_all(&[0x00]).await.is_ok()
            && peer_stream.flush().await.is_ok()
        {
            struct ActiveRoomGuard(Arc<AtomicUsize>);
            impl Drop for ActiveRoomGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            active_rooms.fetch_add(1, Ordering::SeqCst);
            let _room_guard = ActiveRoomGuard(Arc::clone(&active_rooms));
            copy_bidirectional_with_idle_timeout(my_stream, peer_stream, config.idle_timeout).await;
        }
    }
    Ok(())
}

/// Forward opaque TCP bytes in true full-duplex (half-close safe, non-head-of-line-blocking),
/// tearing down the tunnel only when BOTH directions finish or neither direction observes traffic
/// for `idle_timeout` (`B3`).
async fn copy_bidirectional_with_idle_timeout(a: TcpStream, b: TcpStream, idle_timeout: Duration) {
    let (mut ra, mut wa) = a.into_split();
    let (mut rb, mut wb) = b.into_split();
    let last_activity_ms = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    let la1 = Arc::clone(&last_activity_ms);
    let mut a_to_b = tokio::spawn(async move {
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            match ra.read(&mut buf).await {
                Ok(0) => {
                    let _ = wb.shutdown().await;
                    break;
                }
                Err(_) => break,
                Ok(n) => {
                    let ms = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    la1.store(ms, Ordering::Relaxed);
                    if wb.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                    let ms_after = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    la1.store(ms_after, Ordering::Relaxed);
                }
            }
        }
    });

    let la2 = Arc::clone(&last_activity_ms);
    let mut b_to_a = tokio::spawn(async move {
        let mut buf = vec![0u8; 16 * 1024];
        loop {
            match rb.read(&mut buf).await {
                Ok(0) => {
                    let _ = wa.shutdown().await;
                    break;
                }
                Err(_) => break,
                Ok(n) => {
                    let ms = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    la2.store(ms, Ordering::Relaxed);
                    if wa.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                    let ms_after = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    la2.store(ms_after, Ordering::Relaxed);
                }
            }
        }
    });

    let mut a_done = false;
    let mut b_done = false;
    let poll_interval = idle_timeout
        .min(Duration::from_millis(250))
        .max(Duration::from_millis(10));
    while !(a_done && b_done) {
        tokio::select! {
            _ = &mut a_to_b, if !a_done => { a_done = true; }
            _ = &mut b_to_a, if !b_done => { b_done = true; }
            _ = tokio::time::sleep(poll_interval) => {
                let now_ms = start.elapsed().as_millis().min(u64::MAX as u128) as u64;
                let last_ms = last_activity_ms.load(Ordering::Relaxed);
                if Duration::from_millis(now_ms.saturating_sub(last_ms)) >= idle_timeout {
                    a_to_b.abort();
                    b_to_a.abort();
                    break;
                }
            }
        }
    }
}

async fn connect_and_register_room(
    relay_addr: SocketAddr,
    role: RelayRole,
    room_id: &str,
    pair_timeout: Duration,
) -> ProtocolResult<TcpStream> {
    let trimmed = room_id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(ProtocolError::InvalidArgument(
            "room_id must be 1..=128 UTF-8 bytes".to_owned(),
        ));
    }
    let mut stream = tokio::time::timeout(pair_timeout, TcpStream::connect(relay_addr))
        .await
        .map_err(|_| {
            ProtocolError::Timeout(format!("timed out connecting to WAN relay {relay_addr}"))
        })??;
    let _ = stream.set_nodelay(true);

    let mut reg = Vec::with_capacity(8 + trimmed.len());
    reg.extend_from_slice(RELAY_ROOM_MAGIC);
    reg.push(RELAY_PROTOCOL_VERSION);
    reg.push(role as u8);
    reg.extend_from_slice(&(trimmed.len() as u16).to_be_bytes());
    reg.extend_from_slice(trimmed.as_bytes());
    stream.write_all(&reg).await?;
    stream.flush().await?;

    let mut ack = [0u8; 1];
    tokio::time::timeout(pair_timeout, stream.read_exact(&mut ack))
        .await
        .map_err(|_| {
            ProtocolError::Timeout(format!("timed out waiting for peer in room '{trimmed}'"))
        })??;
    if ack[0] != 0x00 {
        let mut len_buf = [0u8; 2];
        let _ = stream.read_exact(&mut len_buf).await;
        let len = u16::from_be_bytes(len_buf) as usize;
        let mut err_buf = vec![0u8; len];
        let _ = stream.read_exact(&mut err_buf).await;
        let msg = String::from_utf8_lossy(&err_buf);
        return Err(ProtocolError::Connection(format!(
            "WAN relay server rejected room '{trimmed}': {msg}"
        )));
    }
    Ok(stream)
}

// ============================================================================
// 4. Multiplexed Outbound Bridge & Controller (`WanRelayMuxBridge` / `WanRelayMuxController`)
// ============================================================================

/// Async handler invoked on [`WanRelayMuxBridge`] when encrypted `McpJsonRpc` requests arrive.
#[async_trait]
pub trait RelayMcpHandler: Send + Sync {
    async fn handle_mcp_json(&self, request_json: &str) -> String;
}

/// Configuration for [`WanRelayMuxBridge`].
#[derive(Clone)]
pub struct WanRelayBridgeConfig {
    pub relay_addr: SocketAddr,
    pub room_id: String,
    pub session_id: String,
    pub pairing_secret: PairingSecret,
    /// Target host to connect to when `OpenTcp` arrives (defaults to `127.0.0.1`).
    pub target_host: IpAddr,
    /// Explicit allowlist of target ports; defaults to `Some(empty)` (deny ALL `OpenTcp`
    /// port forwarding unless explicitly allowed via `--relay-forward-target`). `None` also
    /// fails closed (denies all `OpenTcp`).
    pub allowed_ports: Option<BTreeSet<u16>>,
    pub pair_timeout: Duration,
    pub mcp_handler: Option<Arc<dyn RelayMcpHandler>>,
}

impl WanRelayBridgeConfig {
    pub fn new(
        relay_addr: SocketAddr,
        room_id: impl Into<String>,
        session_id: impl Into<String>,
        pairing_secret: PairingSecret,
    ) -> Self {
        Self {
            relay_addr,
            room_id: room_id.into(),
            session_id: session_id.into(),
            pairing_secret,
            target_host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            allowed_ports: Some(BTreeSet::new()),
            pair_timeout: Duration::from_secs(30),
            mcp_handler: None,
        }
    }
}

/// Running outbound NAT-traversing bridge connected to [`WanRelayServer`].
pub struct WanRelayMuxBridge {
    task: tokio::task::JoinHandle<()>,
    closed: bool,
}

impl WanRelayMuxBridge {
    /// Connect outbound to the relay server, complete E2E authenticated X25519 handshake,
    /// and spawn the multiplexed TCP + MCP forwarding loop.
    pub async fn connect_and_spawn(config: WanRelayBridgeConfig) -> ProtocolResult<Self> {
        let mut stream = connect_and_register_room(
            config.relay_addr,
            RelayRole::Bridge,
            &config.room_id,
            config.pair_timeout,
        )
        .await?;

        let crypto = RelaySessionCrypto::handshake(
            &mut stream,
            RelayRole::Bridge,
            &config.session_id,
            &config.pairing_secret,
        )
        .await?;

        let (mut tx_crypto, mut rx_crypto) = crypto.split();
        let (mut rd, mut wr) = stream.into_split();
        let (out_tx, mut out_rx) = mpsc::channel::<RelayFrame>(256);

        let writer_task = tokio::spawn(async move {
            while let Some(frame) = out_rx.recv().await {
                if tx_crypto.write_frame(&mut wr, &frame).await.is_err() {
                    break;
                }
            }
        });

        let target_host = config.target_host;
        let allowed_ports = config.allowed_ports;
        let mcp_handler = config.mcp_handler;

        let task = tokio::spawn(async move {
            let channels: Arc<Mutex<HashMap<u32, mpsc::Sender<Vec<u8>>>>> =
                Arc::new(Mutex::new(HashMap::new()));

            while let Ok(frame) = rx_crypto.read_frame(&mut rd).await {
                match frame {
                    RelayFrame::Ping { ts_ms } => {
                        let _ = out_tx.send(RelayFrame::Pong { ts_ms }).await;
                    }
                    RelayFrame::McpJsonRpc {
                        request_id,
                        payload,
                    } => {
                        let out_c = out_tx.clone();
                        let handler_opt = mcp_handler.clone();
                        tokio::spawn(async move {
                            let reply = if let Some(h) = handler_opt {
                                h.handle_mcp_json(&payload).await
                            } else {
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "error": { "code": -32601, "message": "MCP handler not configured on bridge" }
                                })
                                .to_string()
                            };
                            let _ = out_c
                                .send(RelayFrame::McpJsonRpc {
                                    request_id,
                                    payload: reply,
                                })
                                .await;
                        });
                    }
                    RelayFrame::OpenTcp {
                        channel_id,
                        target_port,
                    } => {
                        let allowed = target_port != 0
                            && allowed_ports
                                .as_ref()
                                .is_some_and(|set| set.contains(&target_port));
                        if !allowed {
                            let _ = out_tx
                                .send(RelayFrame::OpenAck {
                                    channel_id,
                                    ok: false,
                                    error: Some(format!(
                                        "target port {target_port} is not allowed"
                                    )),
                                })
                                .await;
                            continue;
                        }
                        let addr = SocketAddr::new(target_host, target_port);
                        let out_c = out_tx.clone();
                        let channels_c = Arc::clone(&channels);
                        tokio::spawn(async move {
                            match TcpStream::connect(addr).await {
                                Ok(local_sock) => {
                                    let _ = local_sock.set_nodelay(true);
                                    let (mut local_rd, mut local_wr) = local_sock.into_split();
                                    let (ch_tx, mut ch_rx) = mpsc::channel::<Vec<u8>>(128);
                                    channels_c.lock().await.insert(channel_id, ch_tx);
                                    let _ = out_c
                                        .send(RelayFrame::OpenAck {
                                            channel_id,
                                            ok: true,
                                            error: None,
                                        })
                                        .await;

                                    // Forward remote -> local TCP
                                    tokio::spawn(async move {
                                        while let Some(chunk) = ch_rx.recv().await {
                                            if local_wr.write_all(&chunk).await.is_err() {
                                                break;
                                            }
                                        }
                                        let _ = local_wr.shutdown().await;
                                    });

                                    // Forward local TCP -> remote
                                    let mut buf = vec![0u8; 32 * 1024];
                                    loop {
                                        match local_rd.read(&mut buf).await {
                                            Ok(0) | Err(_) => break,
                                            Ok(n) => {
                                                if out_c
                                                    .send(RelayFrame::Data {
                                                        channel_id,
                                                        payload: buf[..n].to_vec(),
                                                    })
                                                    .await
                                                    .is_err()
                                                {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    channels_c.lock().await.remove(&channel_id);
                                    let _ = out_c.send(RelayFrame::Close { channel_id }).await;
                                }
                                Err(err) => {
                                    let _ = out_c
                                        .send(RelayFrame::OpenAck {
                                            channel_id,
                                            ok: false,
                                            error: Some(format!("connect {addr} failed: {err}")),
                                        })
                                        .await;
                                }
                            }
                        });
                    }
                    RelayFrame::Data {
                        channel_id,
                        payload,
                    } => {
                        let sender = channels.lock().await.get(&channel_id).cloned();
                        if let Some(tx) = sender {
                            let _ = tx.send(payload).await;
                        }
                    }
                    RelayFrame::Close { channel_id } => {
                        channels.lock().await.remove(&channel_id);
                    }
                    RelayFrame::OpenAck { .. } | RelayFrame::Pong { .. } => {}
                }
            }
            writer_task.abort();
        });

        Ok(Self {
            task,
            closed: false,
        })
    }

    /// Wait until the bridge forwarding loop exits (cancellation-safe and idempotent).
    pub async fn wait_closed(&mut self) {
        if self.closed {
            return;
        }
        let _ = (&mut self.task).await;
        self.closed = true;
    }

    pub fn shutdown(self) {
        self.task.abort();
    }
}

/// Bidirectional logical TCP stream multiplexed inside [`WanRelayMuxController`].
pub struct RelayTcpChannel {
    channel_id: u32,
    out_tx: mpsc::Sender<RelayFrame>,
    in_rx: mpsc::Receiver<Vec<u8>>,
}

impl RelayTcpChannel {
    pub const fn channel_id(&self) -> u32 {
        self.channel_id
    }

    pub async fn send(&self, data: Vec<u8>) -> ProtocolResult<()> {
        self.out_tx
            .send(RelayFrame::Data {
                channel_id: self.channel_id,
                payload: data,
            })
            .await
            .map_err(|_| ProtocolError::Connection("WAN relay tunnel closed".to_owned()))
    }

    pub async fn recv(&mut self) -> Option<Vec<u8>> {
        self.in_rx.recv().await
    }

    pub async fn close(self) {
        let _ = self
            .out_tx
            .send(RelayFrame::Close {
                channel_id: self.channel_id,
            })
            .await;
    }
}

/// Handle to a local loopback TCP port forwarder exposed by [`WanRelayMuxController`].
pub struct LocalPortForwardHandle {
    local_addr: SocketAddr,
    task: tokio::task::JoinHandle<()>,
    closed: bool,
}

impl LocalPortForwardHandle {
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Wait until the forwarder loop exits (cancellation-safe and idempotent).
    pub async fn wait_closed(&mut self) {
        if self.closed {
            return;
        }
        let _ = (&mut self.task).await;
        self.closed = true;
    }

    pub fn shutdown(self) {
        self.task.abort();
    }
}

struct ControllerState {
    pending_opens: HashMap<u32, oneshot::Sender<Result<(), String>>>,
    channels: HashMap<u32, mpsc::Sender<Vec<u8>>>,
    pending_mcp: HashMap<String, oneshot::Sender<String>>,
    pending_pings: HashMap<u64, oneshot::Sender<Instant>>,
}

/// Remote agent-side multiplexed controller connected over the E2E-encrypted WAN relay.
#[derive(Clone)]
pub struct WanRelayMuxController {
    out_tx: mpsc::Sender<RelayFrame>,
    state: Arc<Mutex<ControllerState>>,
    next_channel_id: Arc<AtomicU32>,
    _reader_guard: Arc<AbortOnDrop>,
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl WanRelayMuxController {
    /// Connect outbound to `relay_addr` as `Controller`, complete E2E X25519+HMAC handshake,
    /// and spawn the full-duplex encrypted demux loop.
    pub async fn connect(
        relay_addr: SocketAddr,
        room_id: &str,
        session_id: &str,
        pairing_secret: &PairingSecret,
        pair_timeout: Duration,
    ) -> ProtocolResult<Self> {
        let mut stream =
            connect_and_register_room(relay_addr, RelayRole::Controller, room_id, pair_timeout)
                .await?;
        let crypto = RelaySessionCrypto::handshake(
            &mut stream,
            RelayRole::Controller,
            session_id,
            pairing_secret,
        )
        .await?;

        let (mut tx_crypto, mut rx_crypto) = crypto.split();
        let (mut rd, mut wr) = stream.into_split();
        let (out_tx, mut out_rx) = mpsc::channel::<RelayFrame>(256);

        let writer_task = tokio::spawn(async move {
            while let Some(frame) = out_rx.recv().await {
                if tx_crypto.write_frame(&mut wr, &frame).await.is_err() {
                    break;
                }
            }
        });

        let state = Arc::new(Mutex::new(ControllerState {
            pending_opens: HashMap::new(),
            channels: HashMap::new(),
            pending_mcp: HashMap::new(),
            pending_pings: HashMap::new(),
        }));
        let state_c = Arc::clone(&state);

        let reader_task = tokio::spawn(async move {
            while let Ok(frame) = rx_crypto.read_frame(&mut rd).await {
                match frame {
                    RelayFrame::OpenAck {
                        channel_id,
                        ok,
                        error,
                    } => {
                        let waiter = state_c.lock().await.pending_opens.remove(&channel_id);
                        if let Some(tx) = waiter {
                            let res = if ok {
                                Ok(())
                            } else {
                                Err(error.unwrap_or_else(|| "remote open failed".to_owned()))
                            };
                            let _ = tx.send(res);
                        }
                    }
                    RelayFrame::Data {
                        channel_id,
                        payload,
                    } => {
                        let ch_tx = state_c.lock().await.channels.get(&channel_id).cloned();
                        if let Some(tx) = ch_tx {
                            let _ = tx.send(payload).await;
                        }
                    }
                    RelayFrame::Close { channel_id } => {
                        state_c.lock().await.channels.remove(&channel_id);
                    }
                    RelayFrame::McpJsonRpc {
                        request_id,
                        payload,
                    } => {
                        let waiter = state_c.lock().await.pending_mcp.remove(&request_id);
                        if let Some(tx) = waiter {
                            let _ = tx.send(payload);
                        }
                    }
                    RelayFrame::Pong { ts_ms } => {
                        let waiter = state_c.lock().await.pending_pings.remove(&ts_ms);
                        if let Some(tx) = waiter {
                            let _ = tx.send(Instant::now());
                        }
                    }
                    RelayFrame::OpenTcp { .. } | RelayFrame::Ping { .. } => {}
                }
            }
            writer_task.abort();
        });

        Ok(Self {
            out_tx,
            state,
            next_channel_id: Arc::new(AtomicU32::new(1)),
            _reader_guard: Arc::new(AbortOnDrop(reader_task)),
        })
    }

    /// Measure live WAN RTT via encrypted `Ping` / `Pong` and compute an RTT-scaled
    /// [`TailnetTimeoutProfile`].
    pub async fn ping_rtt(
        &self,
        timeout: Duration,
    ) -> ProtocolResult<(u32, TailnetTimeoutProfile)> {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        let sent_at = Instant::now();
        let (tx, rx) = oneshot::channel();
        self.state.lock().await.pending_pings.insert(ts_ms, tx);
        self.out_tx
            .send(RelayFrame::Ping { ts_ms })
            .await
            .map_err(|_| ProtocolError::Connection("WAN relay tunnel closed".to_owned()))?;

        let arrived = tokio::time::timeout(timeout, rx)
            .await
            .map_err(|_| ProtocolError::Timeout("WAN relay Ping timed out".to_owned()))?
            .map_err(|_| ProtocolError::Connection("WAN relay Ping channel dropped".to_owned()))?;
        let rtt_ms = arrived.saturating_duration_since(sent_at).as_millis() as u32;
        Ok((rtt_ms, TailnetTimeoutProfile::from_rtt_ms(rtt_ms)))
    }

    /// Send an E2E-encrypted MCP JSON-RPC request over the tunnel and await the bridge's reply.
    pub async fn call_mcp_json(&self, payload: &str, timeout: Duration) -> ProtocolResult<String> {
        let request_id = Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel();
        self.state
            .lock()
            .await
            .pending_mcp
            .insert(request_id.clone(), tx);

        self.out_tx
            .send(RelayFrame::McpJsonRpc {
                request_id: request_id.clone(),
                payload: payload.to_owned(),
            })
            .await
            .map_err(|_| ProtocolError::Connection("WAN relay tunnel closed".to_owned()))?;

        let res = tokio::time::timeout(timeout, rx).await;
        match res {
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(_)) => Err(ProtocolError::Connection(
                "WAN relay MCP response channel closed".to_owned(),
            )),
            Err(_) => {
                self.state.lock().await.pending_mcp.remove(&request_id);
                Err(ProtocolError::Timeout(
                    "WAN relay MCP JSON-RPC call timed out".to_owned(),
                ))
            }
        }
    }

    /// Open a logical multiplexed TCP channel through the bridge to `target_port`.
    pub async fn open_tcp_channel(
        &self,
        target_port: u16,
        timeout: Duration,
    ) -> ProtocolResult<RelayTcpChannel> {
        let channel_id = self.next_channel_id.fetch_add(1, Ordering::SeqCst);
        let (open_tx, open_rx) = oneshot::channel();
        let (in_tx, in_rx) = mpsc::channel::<Vec<u8>>(128);
        {
            let mut guard = self.state.lock().await;
            guard.pending_opens.insert(channel_id, open_tx);
            guard.channels.insert(channel_id, in_tx);
        }

        self.out_tx
            .send(RelayFrame::OpenTcp {
                channel_id,
                target_port,
            })
            .await
            .map_err(|_| ProtocolError::Connection("WAN relay tunnel closed".to_owned()))?;

        let ack = tokio::time::timeout(timeout, open_rx).await;
        match ack {
            Ok(Ok(Ok(()))) => Ok(RelayTcpChannel {
                channel_id,
                out_tx: self.out_tx.clone(),
                in_rx,
            }),
            Ok(Ok(Err(msg))) => {
                self.state.lock().await.channels.remove(&channel_id);
                Err(ProtocolError::Connection(format!(
                    "bridge refused OpenTcp({target_port}): {msg}"
                )))
            }
            Ok(Err(_)) => {
                self.state.lock().await.channels.remove(&channel_id);
                Err(ProtocolError::Connection(
                    "WAN relay OpenAck channel dropped".to_owned(),
                ))
            }
            Err(_) => {
                let mut guard = self.state.lock().await;
                guard.pending_opens.remove(&channel_id);
                guard.channels.remove(&channel_id);
                Err(ProtocolError::Timeout(format!(
                    "OpenTcp({target_port}) over WAN relay timed out"
                )))
            }
        }
    }

    /// Bind a local loopback TCP listener forwarding arbitrary CoreDevice / RemotePairing /
    /// WDA / Lockdown TCP connections transparently across the E2E-encrypted WAN tunnel.
    pub async fn expose_local_port_forward(
        &self,
        bind_addr: SocketAddr,
        remote_target_port: u16,
    ) -> ProtocolResult<LocalPortForwardHandle> {
        let listener = TcpListener::bind(bind_addr).await?;
        let local_addr = listener.local_addr()?;
        let ctrl = self.clone();

        let task = tokio::spawn(async move {
            while let Ok((local_sock, _)) = listener.accept().await {
                let ctrl_c = ctrl.clone();
                tokio::spawn(async move {
                    let _ = local_sock.set_nodelay(true);
                    let Ok(mut ch) = ctrl_c
                        .open_tcp_channel(remote_target_port, Duration::from_secs(10))
                        .await
                    else {
                        return;
                    };
                    let (mut rd, mut wr) = local_sock.into_split();
                    let out_tx = ch.out_tx.clone();
                    let channel_id = ch.channel_id();

                    let to_remote = tokio::spawn(async move {
                        let mut buf = vec![0u8; 32 * 1024];
                        loop {
                            match rd.read(&mut buf).await {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    if out_tx
                                        .send(RelayFrame::Data {
                                            channel_id,
                                            payload: buf[..n].to_vec(),
                                        })
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                        let _ = out_tx.send(RelayFrame::Close { channel_id }).await;
                    });

                    while let Some(chunk) = ch.recv().await {
                        if wr.write_all(&chunk).await.is_err() {
                            break;
                        }
                    }
                    let _ = wr.shutdown().await;
                    to_remote.abort();
                });
            }
        });

        Ok(LocalPortForwardHandle {
            local_addr,
            task,
            closed: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoMcpHandler;

    #[async_trait]
    impl RelayMcpHandler for EchoMcpHandler {
        async fn handle_mcp_json(&self, request_json: &str) -> String {
            let v: serde_json::Value =
                serde_json::from_str(request_json).unwrap_or(serde_json::Value::Null);
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": v["id"],
                "result": { "echoMethod": v["method"] }
            })
            .to_string()
        }
    }

    #[tokio::test]
    async fn end_to_end_encrypted_tcp_mux_mcp_jsonrpc_and_rtt_over_wan_relay() {
        // 1. Start untrusted WAN relay hub
        let relay = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();

        // 2. Start local mock target TCP service (simulating WDA / CoreDevice / Lockdown)
        let target_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_port = target_listener.local_addr().unwrap().port();
        let target_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = target_listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    loop {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let mut reply = b"ECHO:".to_vec();
                                reply.extend_from_slice(&buf[..n]);
                                if sock.write_all(&reply).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });

        // 3. Connect Bridge & Controller concurrently through the untrusted relay
        let secret = PairingSecret::generate().unwrap();
        let token = secret.to_base64url();
        let decoded_secret = PairingSecret::from_base64url(&token).unwrap();
        assert_eq!(secret.as_bytes(), decoded_secret.as_bytes());

        let mut bridge_cfg = WanRelayBridgeConfig::new(
            relay.local_addr(),
            "room-ios-lab-1",
            "room-ios-lab-1",
            secret.clone(),
        );
        bridge_cfg.mcp_handler = Some(Arc::new(EchoMcpHandler));
        bridge_cfg.allowed_ports = Some(BTreeSet::from([target_port]));

        let relay_addr = relay.local_addr();
        let (bridge_res, ctrl_res) = tokio::join!(
            WanRelayMuxBridge::connect_and_spawn(bridge_cfg),
            WanRelayMuxController::connect(
                relay_addr,
                "room-ios-lab-1",
                "room-ios-lab-1",
                &decoded_secret,
                Duration::from_secs(5),
            )
        );
        let bridge = bridge_res.unwrap();
        let controller = ctrl_res.unwrap();

        // 4. Verify live WAN RTT -> TailnetTimeoutProfile
        let (rtt_ms, profile) = controller.ping_rtt(Duration::from_secs(5)).await.unwrap();
        assert!(rtt_ms < 2_000);
        assert_eq!(profile.rtt_ms, rtt_ms);

        // 5. Verify encrypted MCP JSON-RPC round-trip
        let mcp_reply = controller
            .call_mcp_json(
                r#"{"jsonrpc":"2.0","id":7,"method":"phone_status"}"#,
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&mcp_reply).unwrap();
        assert_eq!(parsed["id"], 7);
        assert_eq!(parsed["result"]["echoMethod"], "phone_status");

        // 6. Verify transparent local loopback TCP port forward across encrypted WAN tunnel
        let fwd = controller
            .expose_local_port_forward("127.0.0.1:0".parse().unwrap(), target_port)
            .await
            .unwrap();

        let mut client1 = TcpStream::connect(fwd.local_addr()).await.unwrap();
        let mut client2 = TcpStream::connect(fwd.local_addr()).await.unwrap();
        client1.write_all(b"hello-coredevice").await.unwrap();
        client2.write_all(b"hello-wda").await.unwrap();

        let mut buf1 = [0u8; 64];
        let mut buf2 = [0u8; 64];
        let n1 = client1.read(&mut buf1).await.unwrap();
        let n2 = client2.read(&mut buf2).await.unwrap();
        assert_eq!(&buf1[..n1], b"ECHO:hello-coredevice");
        assert_eq!(&buf2[..n2], b"ECHO:hello-wda");

        fwd.shutdown();
        bridge.shutdown();
        target_task.abort();
        relay.shutdown();
    }

    #[tokio::test]
    async fn wrong_pairing_secret_fails_closed_during_handshake() {
        let relay = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();

        let secret_a = PairingSecret::generate().unwrap();
        let secret_b = PairingSecret::generate().unwrap();
        let bridge_cfg =
            WanRelayBridgeConfig::new(relay.local_addr(), "room-bad-secret", "sess-1", secret_a);
        let relay_addr = relay.local_addr();

        let (bridge_res, ctrl_res) = tokio::join!(
            WanRelayMuxBridge::connect_and_spawn(bridge_cfg),
            WanRelayMuxController::connect(
                relay_addr,
                "room-bad-secret",
                "sess-1",
                &secret_b,
                Duration::from_secs(5),
            )
        );

        let err_b = bridge_res.err().expect("bridge must reject wrong secret");
        let err_c = ctrl_res.err().expect("controller must reject wrong secret");
        assert!(err_b.to_string().contains("HMAC"));
        assert!(err_c.to_string().contains("HMAC"));

        relay.shutdown();
    }

    #[tokio::test]
    async fn tampered_ciphertext_and_replayed_frame_fail_aead_authentication() {
        let (mut s_bridge, mut s_ctrl) = tokio::io::duplex(4096);
        let secret = PairingSecret::generate().unwrap();

        let (mut crypto_bridge, mut crypto_ctrl) = tokio::try_join!(
            RelaySessionCrypto::handshake(&mut s_bridge, RelayRole::Bridge, "sess-t", &secret),
            RelaySessionCrypto::handshake(&mut s_ctrl, RelayRole::Controller, "sess-t", &secret),
        )
        .unwrap();

        let wire = crypto_bridge.seal_frame(b"secret-payload").unwrap();
        let body = &wire[4..];

        // Tamper 1 bit of ciphertext -> AEAD MUST reject!
        let mut tampered = body.to_vec();
        tampered[10] ^= 0x01;
        let err = crypto_ctrl.open_frame_body(&tampered).unwrap_err();
        assert!(
            err.to_string().contains("AEAD"),
            "expected AEAD error, got: {err}"
        );

        // Legitimate frame succeeds at seq=0
        let plain = crypto_ctrl.open_frame_body(body).unwrap();
        assert_eq!(plain, b"secret-payload");

        // Replaying the exact same valid frame at seq=0 MUST be rejected!
        let replay_err = crypto_ctrl.open_frame_body(body).unwrap_err();
        assert!(
            replay_err.to_string().contains("replay"),
            "expected replay rejection, got: {replay_err}"
        );
    }

    #[tokio::test]
    async fn b3_b4_default_bridge_denies_open_tcp_and_rejects_duplicate_same_role() {
        let relay = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();

        let target = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_port = target.local_addr().unwrap().port();

        let secret = PairingSecret::generate().unwrap();
        let room = "shared-room-b3-b4";
        // Default bridge config leaves `allowed_ports = Some(empty)` (deny all OpenTcp)
        // and uses `room` as shared `session_id`.
        let bridge_cfg = WanRelayBridgeConfig::new(relay.local_addr(), room, room, secret.clone());
        let (bridge_res, ctrl_res) = tokio::join!(
            WanRelayMuxBridge::connect_and_spawn(bridge_cfg),
            WanRelayMuxController::connect(
                relay.local_addr(),
                room,
                room,
                &secret,
                Duration::from_secs(5),
            )
        );
        let bridge = bridge_res.unwrap();
        let controller = ctrl_res.unwrap();

        // Ping succeeds with shared session_id == room.
        let (rtt_ms, _) = controller.ping_rtt(Duration::from_secs(5)).await.unwrap();
        assert!(rtt_ms < 2_000);

        // OpenTcp to an un-allowlisted loopback port MUST fail closed by default (B4).
        let fwd = controller
            .expose_local_port_forward("127.0.0.1:0".parse().unwrap(), target_port)
            .await
            .unwrap();
        let mut sock = TcpStream::connect(fwd.local_addr()).await.unwrap();
        let mut buf = [0u8; 16];
        let n = sock.read(&mut buf).await.unwrap_or(0);
        assert_eq!(
            n, 0,
            "un-allowlisted OpenTcp port must be denied by default"
        );
        fwd.shutdown();
        bridge.shutdown();

        // Duplicate same-role registration on a waiting room MUST be rejected (not hijack).
        let dup_room = "dup-role-room";
        let relay_addr = relay.local_addr();
        let first_bridge = tokio::spawn(async move {
            connect_and_register_room(
                relay_addr,
                RelayRole::Bridge,
                dup_room,
                Duration::from_secs(2),
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(40)).await;
        let second_err = connect_and_register_room(
            relay_addr,
            RelayRole::Bridge,
            dup_room,
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(
            second_err.to_string().contains("already occupied"),
            "expected duplicate role rejection, got: {second_err}"
        );
        first_bridge.abort();
        relay.shutdown();
    }

    #[tokio::test]
    async fn r6_wan_relay_full_duplex_half_close_and_dead_peer_slot_eviction() {
        // 1. Half-close full-duplex test: peer A sends bytes + immediately shuts down write half
        //    (EOF); peer B must still receive A's bytes AND flush its reply back to A!
        let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_a = listener_a.local_addr().unwrap();
        let addr_b = listener_b.local_addr().unwrap();

        let client_a = tokio::spawn(async move {
            let mut s = TcpStream::connect(addr_a).await.unwrap();
            s.write_all(b"half-close-request").await.unwrap();
            s.shutdown().await.unwrap(); // send FIN/EOF immediately
            let mut reply = Vec::new();
            s.read_to_end(&mut reply).await.unwrap();
            reply
        });
        let client_b = tokio::spawn(async move {
            let mut s = TcpStream::connect(addr_b).await.unwrap();
            let mut req = Vec::new();
            s.read_to_end(&mut req).await.unwrap();
            assert_eq!(req, b"half-close-request");
            tokio::time::sleep(Duration::from_millis(30)).await;
            s.write_all(b"reply-after-peer-eof").await.unwrap();
            s.shutdown().await.unwrap();
        });

        let (srv_a, _) = listener_a.accept().await.unwrap();
        let (srv_b, _) = listener_b.accept().await.unwrap();
        copy_bidirectional_with_idle_timeout(srv_a, srv_b, Duration::from_secs(5)).await;
        let reply = client_a.await.unwrap();
        client_b.await.unwrap();
        assert_eq!(reply, b"reply-after-peer-eof");

        // 2. Dead waiting peer slot eviction: if a Bridge registers and dies (drops socket),
        //    a fresh Bridge joining the same room must evict the dead slot instead of failing.
        let relay = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();
        let relay_addr = relay.local_addr();
        let stale_room = "stale-bridge-evict";

        // Register first bridge raw TCP and immediately drop it.
        {
            let mut dead = TcpStream::connect(relay_addr).await.unwrap();
            let mut reg = Vec::new();
            reg.extend_from_slice(RELAY_ROOM_MAGIC);
            reg.push(RELAY_PROTOCOL_VERSION);
            reg.push(RelayRole::Bridge as u8);
            reg.extend_from_slice(&(stale_room.len() as u16).to_be_bytes());
            reg.extend_from_slice(stale_room.as_bytes());
            dead.write_all(&reg).await.unwrap();
            dead.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(30)).await;
            // `dead` drops here, sending FIN to the relay server.
        }
        tokio::time::sleep(Duration::from_millis(40)).await;

        // Fresh bridge + controller must pair cleanly in the same room!
        let secret = PairingSecret::generate().unwrap();
        let cfg = WanRelayBridgeConfig::new(relay_addr, stale_room, stale_room, secret.clone());
        let (b_res, c_res) = tokio::join!(WanRelayMuxBridge::connect_and_spawn(cfg), async {
            tokio::time::sleep(Duration::from_millis(30)).await;
            WanRelayMuxController::connect(
                relay_addr,
                stale_room,
                stale_room,
                &secret,
                Duration::from_secs(3),
            )
            .await
        });
        let mut bridge = b_res.expect("fresh bridge must evict dead slot and pair");
        let controller = c_res.expect("controller must pair with fresh bridge");
        let (rtt_ms, _) = controller.ping_rtt(Duration::from_secs(3)).await.unwrap();
        assert!(rtt_ms < 2_000);
        drop(controller);
        // `wait_closed` must resolve promptly when controller disconnects (enabling reconnect loop).
        tokio::time::timeout(Duration::from_secs(2), bridge.wait_closed())
            .await
            .expect("bridge wait_closed must return after peer disconnect");
        relay.shutdown();
    }

    #[tokio::test]
    async fn r8_wan_relay_wait_closed_is_cancellation_safe_and_idempotent() {
        let mut relay = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();
        let relay_addr = relay.local_addr();
        let secret = PairingSecret::generate().unwrap();
        let room = "r8-cancel-safe-room";
        let cfg = WanRelayBridgeConfig::new(relay_addr, room, room, secret.clone());
        let (b_res, c_res) = tokio::join!(WanRelayMuxBridge::connect_and_spawn(cfg), async {
            tokio::time::sleep(Duration::from_millis(25)).await;
            WanRelayMuxController::connect(relay_addr, room, room, &secret, Duration::from_secs(3))
                .await
        });
        let mut bridge = b_res.unwrap();
        let controller = c_res.unwrap();

        // Cancel `wait_closed()` mid-select (mimicking Ctrl-C in MCP relay bridge).
        tokio::select! {
            _ = bridge.wait_closed() => panic!("bridge should still be open"),
            _ = tokio::time::sleep(Duration::from_millis(30)) => {}
        }
        // `shutdown()` MUST still abort the live background task (not be a no-op).
        assert!(
            !bridge.task.is_finished(),
            "bridge task should still be running before shutdown"
        );
        let abort_handle = bridge.task.abort_handle();
        bridge.shutdown();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(
            abort_handle.is_finished(),
            "shutdown after cancelled wait_closed must abort task"
        );
        drop(controller);

        // Also verify `wait_closed()` is idempotent when called twice on a completed handle.
        let mut relay2 = WanRelayServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            WanRelayServerConfig::default(),
        )
        .await
        .unwrap()
        .spawn()
        .unwrap();
        relay2.task.abort();
        relay2.wait_closed().await;
        relay2.wait_closed().await; // Second call must not panic!

        // Cancel `wait_closed()` on `relay` and confirm `shutdown()` still aborts it.
        tokio::select! {
            _ = relay.wait_closed() => panic!("relay should still be running"),
            _ = tokio::time::sleep(Duration::from_millis(20)) => {}
        }
        let relay_abort = relay.task.abort_handle();
        relay.shutdown();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(relay_abort.is_finished());
    }
}
