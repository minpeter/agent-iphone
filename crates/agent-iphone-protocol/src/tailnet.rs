//! Native `--tailnet-ip` direct WAN reachability (`#7`).
//!
//! Validates Tailscale CGNAT IPv4 (`100.64.0.0/10`) and Tailscale IPv6 ULA
//! (`fd7a:115c:a1e0::/48`) endpoints, builds RTT-aware [`TailnetTarget`] descriptors
//! for direct RemotePairing / CoreDevice over WAN, and defines [`LoopbackVpnDescriptor`]
//! for zero-privilege on-device companion bridges (no `sudo`, `socat`, or `/etc/hosts`).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::connection_supervisor::DEFAULT_LOCKDOWN_PORT;
use crate::error::{ProtocolError, ProtocolResult};
use crate::pairing::{DEFAULT_WIFI_PAIRING_PORT, SavedWifiEndpoint};
use crate::wifi_discovery::{DiscoveredWifiService, WifiServiceKind};

/// Environment variable overriding the dynamic RemotePairing port for direct Tailscale targets.
pub const TAILNET_PORT_ENV: &str = "AGENT_IPHONE_TAILNET_PORT";

/// Default estimated WAN RTT in milliseconds when not measured explicitly.
pub const DEFAULT_TAILNET_RTT_MS: u32 = 80;

/// Default IPv6-safe WireGuard / Tailscale tunnel MTU for loopback companion bridges.
pub const DEFAULT_LOOPBACK_VPN_MTU: u16 = 1280;

/// Minimum allowed MTU for a loopback VPN companion bridge.
pub const MIN_LOOPBACK_VPN_MTU: u16 = 576;

/// Maximum allowed MTU for a loopback VPN companion bridge.
pub const MAX_LOOPBACK_VPN_MTU: u16 = 9000;

/// Returns `true` when `ip` falls inside Tailscale's CGNAT range (`100.64.0.0/10`:
/// `100.64.0.0` through `100.127.255.255`).
pub const fn is_tailscale_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    octets[0] == 100 && (octets[1] & 0xC0) == 64
}

/// Returns `true` when `ip` falls inside Tailscale's IPv6 ULA prefix (`fd7a:115c:a1e0::/48`).
pub const fn is_tailscale_ipv6(ip: Ipv6Addr) -> bool {
    let segs = ip.segments();
    segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0
}

/// Returns `true` when `ip` is a valid Tailscale CGNAT IPv4 or `fd7a:115c:a1e0::/48` IPv6 address.
pub const fn is_tailnet_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_tailscale_ipv4(v4),
        IpAddr::V6(v6) => is_tailscale_ipv6(v6),
    }
}

/// Parse and validate a `--tailnet-ip` string against Tailscale's IPv4/IPv6 ranges.
pub fn validate_tailnet_ip(raw: &str) -> ProtocolResult<IpAddr> {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let ip: IpAddr = trimmed.parse().map_err(|_| {
        ProtocolError::InvalidArgument(format!("invalid IP address for --tailnet-ip: '{raw}'"))
    })?;
    if !is_tailnet_ip(ip) {
        return Err(ProtocolError::InvalidArgument(format!(
            "IP '{ip}' is outside Tailscale CGNAT (100.64.0.0/10) and IPv6 (fd7a:115c:a1e0::/48)"
        )));
    }
    Ok(ip)
}

/// Parse a Tailscale WAN endpoint that may carry either a bare Tailscale IP (`"100.88.12.34"`,
/// `"fd7a:115c:a1e0::1"`, `"[fd7a:115c:a1e0::1]"`) or an explicit dynamic RemotePairing
/// `ip:port` / `[ipv6]:port` socket address (`"100.88.12.34:54321"`).
pub fn parse_tailnet_endpoint(raw: &str) -> ProtocolResult<(IpAddr, Option<u16>)> {
    let trimmed = raw.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        let ip = sock.ip();
        if !is_tailnet_ip(ip) {
            return Err(ProtocolError::InvalidArgument(format!(
                "IP '{ip}' is outside Tailscale CGNAT (100.64.0.0/10) and IPv6 (fd7a:115c:a1e0::/48)"
            )));
        }
        if sock.port() == 0 {
            return Err(ProtocolError::InvalidArgument(
                "remote_pairing_port must be non-zero".to_string(),
            ));
        }
        return Ok((ip, Some(sock.port())));
    }
    let ip = validate_tailnet_ip(trimmed)?;
    Ok((ip, None))
}

/// Provenance of [`TailnetTarget::remote_pairing_port`].
///
/// iOS 17+ `remotepairingdeviced` binds an ephemeral TCP port rather than a static port, so
/// [`TailnetTarget`] tracks whether the port was explicitly configured, dynamically discovered,
/// or defaulted as a fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemotePairingPortSource {
    /// No explicit or discovered port was supplied; fell back to [`DEFAULT_WIFI_PAIRING_PORT`].
    #[default]
    DefaultFallback,
    /// Explicitly configured via `ip:port`, `--wifi-port`, env override, or builder method.
    Explicit,
    /// Dynamically resolved from live mDNS (`_remotepairing._tcp`) or saved endpoint metadata.
    Discovered,
}

/// RTT-scaled timeout profile for WAN RemotePairing / CoreDevice connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TailnetTimeoutProfile {
    pub rtt_ms: u32,
    pub connect_timeout: Duration,
    pub handshake_timeout: Duration,
    pub io_timeout: Duration,
    pub keepalive_interval: Duration,
}

impl TailnetTimeoutProfile {
    /// Compute RTT-aware timeouts with bounded floors and ceilings.
    ///
    /// - `connect_timeout`: `clamp(3s + 20 * rtt, 3s, 30s)`
    /// - `handshake_timeout`: `clamp(5s + 30 * rtt, 5s, 45s)`
    /// - `io_timeout`: `clamp(10s + 40 * rtt, 10s, 60s)`
    /// - `keepalive_interval`: `clamp(15s + 10 * rtt, 15s, 30s)`
    pub fn from_rtt_ms(rtt_ms: u32) -> Self {
        let rtt = u64::from(rtt_ms);
        let connect_ms = (3_000 + rtt.saturating_mul(20)).clamp(3_000, 30_000);
        let handshake_ms = (5_000 + rtt.saturating_mul(30)).clamp(5_000, 45_000);
        let io_ms = (10_000 + rtt.saturating_mul(40)).clamp(10_000, 60_000);
        let keepalive_ms = (15_000 + rtt.saturating_mul(10)).clamp(15_000, 30_000);
        Self {
            rtt_ms,
            connect_timeout: Duration::from_millis(connect_ms),
            handshake_timeout: Duration::from_millis(handshake_ms),
            io_timeout: Duration::from_millis(io_ms),
            keepalive_interval: Duration::from_millis(keepalive_ms),
        }
    }
}

impl Default for TailnetTimeoutProfile {
    fn default() -> Self {
        Self::from_rtt_ms(DEFAULT_TAILNET_RTT_MS)
    }
}

/// Direct WAN target for RemotePairing / CoreDevice over a Tailscale tailnet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TailnetTarget {
    pub ip: IpAddr,
    pub remote_pairing_port: u16,
    #[serde(default)]
    pub remote_pairing_port_source: RemotePairingPortSource,
    pub lockdown_port: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rsd_port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
    pub timeouts: TailnetTimeoutProfile,
}

impl TailnetTarget {
    /// Validate `raw_endpoint` (bare Tailscale IP or explicit `ip:port` / `[ipv6]:port`) and
    /// build a direct WAN [`TailnetTarget`] with RTT-aware timeouts.
    ///
    /// When no port is embedded in `raw_endpoint`, defaults cleanly to [`DEFAULT_WIFI_PAIRING_PORT`]
    /// with [`RemotePairingPortSource::DefaultFallback`].
    pub fn build(raw_endpoint: &str, rtt_ms: Option<u32>) -> ProtocolResult<Self> {
        Self::build_with_port(raw_endpoint, None, rtt_ms)
    }

    /// Validate `raw_endpoint` and construct a [`TailnetTarget`] with an optional explicit
    /// dynamic RemotePairing port (`remote_pairing_port` overrides any embedded port in
    /// `raw_endpoint`; when both are omitted, falls back cleanly to [`DEFAULT_WIFI_PAIRING_PORT`]).
    pub fn build_with_port(
        raw_endpoint: &str,
        remote_pairing_port: Option<u16>,
        rtt_ms: Option<u32>,
    ) -> ProtocolResult<Self> {
        let (ip, embedded_port) = parse_tailnet_endpoint(raw_endpoint)?;
        let (port, source) = match remote_pairing_port.or(embedded_port) {
            Some(0) => {
                return Err(ProtocolError::InvalidArgument(
                    "remote_pairing_port must be non-zero".to_string(),
                ));
            }
            Some(p) => (p, RemotePairingPortSource::Explicit),
            None => (
                DEFAULT_WIFI_PAIRING_PORT,
                RemotePairingPortSource::DefaultFallback,
            ),
        };
        let timeouts = TailnetTimeoutProfile::from_rtt_ms(rtt_ms.unwrap_or(DEFAULT_TAILNET_RTT_MS));
        Ok(Self {
            ip,
            remote_pairing_port: port,
            remote_pairing_port_source: source,
            lockdown_port: DEFAULT_LOCKDOWN_PORT,
            rsd_port: None,
            udid: None,
            timeouts,
        })
    }

    pub fn with_remote_pairing_port(mut self, port: u16) -> ProtocolResult<Self> {
        if port == 0 {
            return Err(ProtocolError::InvalidArgument(
                "remote_pairing_port must be non-zero".to_string(),
            ));
        }
        self.remote_pairing_port = port;
        self.remote_pairing_port_source = RemotePairingPortSource::Explicit;
        Ok(self)
    }

    /// Apply a dynamically discovered RemotePairing port (e.g. from mDNS `_remotepairing._tcp`
    /// or a saved endpoint record) unless an explicit port was already configured.
    pub fn with_discovered_remote_pairing_port(
        mut self,
        port: Option<u16>,
    ) -> ProtocolResult<Self> {
        let Some(p) = port else {
            return Ok(self);
        };
        if p == 0 {
            return Err(ProtocolError::InvalidArgument(
                "discovered remote_pairing_port must be non-zero".to_string(),
            ));
        }
        if self.remote_pairing_port_source != RemotePairingPortSource::Explicit {
            self.remote_pairing_port = p;
            self.remote_pairing_port_source = RemotePairingPortSource::Discovered;
        }
        Ok(self)
    }

    /// Resolve a dynamic RemotePairing port from live discovered Wi-Fi/mDNS services or saved
    /// endpoint records when no explicit port was specified.
    ///
    /// Matches by exact target IP first, then by `self.udid` (case-insensitive). Never overrides
    /// a port that was already set explicitly.
    pub fn resolve_discovered_port(
        mut self,
        discovered: &[DiscoveredWifiService],
        saved: &[SavedWifiEndpoint],
    ) -> Self {
        if self.remote_pairing_port_source == RemotePairingPortSource::Explicit {
            return self;
        }

        let ip_str = self.ip.to_string();
        let mdns_port = discovered
            .iter()
            .find(|svc| {
                svc.service_kind == WifiServiceKind::RemotePairing
                    && svc.port.is_some_and(|p| p > 0)
                    && (svc.ipv4_addrs.iter().any(|a| IpAddr::V4(*a) == self.ip)
                        || svc.ipv6_addrs.iter().any(|a| IpAddr::V6(*a) == self.ip))
            })
            .or_else(|| {
                let want_udid = self.udid.as_deref()?;
                discovered.iter().find(|svc| {
                    svc.service_kind == WifiServiceKind::RemotePairing
                        && svc.port.is_some_and(|p| p > 0)
                        && svc
                            .device_id
                            .as_deref()
                            .is_some_and(|id| id.eq_ignore_ascii_case(want_udid))
                })
            })
            .and_then(|svc| svc.port);

        if let Some(p) = mdns_port {
            self.remote_pairing_port = p;
            self.remote_pairing_port_source = RemotePairingPortSource::Discovered;
            return self;
        }

        let saved_port = saved
            .iter()
            .find(|ep| ep.port > 0 && ep.ip.eq_ignore_ascii_case(&ip_str))
            .or_else(|| {
                let want_udid = self.udid.as_deref()?;
                saved
                    .iter()
                    .find(|ep| ep.port > 0 && ep.udid.eq_ignore_ascii_case(want_udid))
            })
            .map(|ep| ep.port);

        if let Some(p) = saved_port {
            self.remote_pairing_port = p;
            self.remote_pairing_port_source = RemotePairingPortSource::Discovered;
        }
        self
    }

    pub fn with_lockdown_port(mut self, port: u16) -> ProtocolResult<Self> {
        if port == 0 {
            return Err(ProtocolError::InvalidArgument(
                "lockdown_port must be non-zero".to_string(),
            ));
        }
        self.lockdown_port = port;
        Ok(self)
    }

    pub fn with_rsd_port(mut self, port: u16) -> ProtocolResult<Self> {
        if port == 0 {
            return Err(ProtocolError::InvalidArgument(
                "rsd_port must be non-zero".to_string(),
            ));
        }
        self.rsd_port = Some(port);
        Ok(self)
    }

    pub fn with_udid(mut self, udid: impl Into<String>) -> Self {
        self.udid = Some(udid.into());
        self
    }

    pub fn with_rtt_ms(mut self, rtt_ms: u32) -> Self {
        self.timeouts = TailnetTimeoutProfile::from_rtt_ms(rtt_ms);
        self
    }

    pub const fn remote_pairing_addr(&self) -> SocketAddr {
        SocketAddr::new(self.ip, self.remote_pairing_port)
    }

    pub const fn lockdown_addr(&self) -> SocketAddr {
        SocketAddr::new(self.ip, self.lockdown_port)
    }

    pub const fn rsd_addr(&self) -> Option<SocketAddr> {
        match self.rsd_port {
            Some(port) => Some(SocketAddr::new(self.ip, port)),
            None => None,
        }
    }
}

/// Probe TCP reachability of a candidate RemotePairing port (normally `49152`) as a fast
/// handshake preflight bounded by `probe_timeout`.
pub async fn probe_remote_pairing_tcp_preflight(
    ip: IpAddr,
    port: u16,
    probe_timeout: Duration,
) -> bool {
    let addr = SocketAddr::new(ip, port);
    matches!(
        tokio::time::timeout(probe_timeout, tokio::net::TcpStream::connect(addr)).await,
        Ok(Ok(_stream))
    )
}

/// Probe the default RemotePairing port (`49152`) concurrently with mDNS `_remotepairing._tcp`
/// discovery so LAN/Tailscale connects do not block sequentially on mDNS before testing `49152`.
pub async fn probe_remote_pairing_port_concurrent(
    ip: IpAddr,
    udid: Option<&str>,
    mdns_timeout: Duration,
    probe_timeout: Duration,
) -> (u16, RemotePairingPortSource) {
    probe_remote_pairing_port_concurrent_with_default(
        ip,
        udid,
        DEFAULT_WIFI_PAIRING_PORT,
        mdns_timeout,
        probe_timeout,
    )
    .await
}

async fn probe_remote_pairing_port_concurrent_with_default(
    ip: IpAddr,
    udid: Option<&str>,
    default_port: u16,
    mdns_timeout: Duration,
    probe_timeout: Duration,
) -> (u16, RemotePairingPortSource) {
    let mdns_fut = crate::wifi_discovery::probe_ios_wifi_mdns(mdns_timeout);
    let tcp_fut = probe_remote_pairing_tcp_preflight(ip, default_port, probe_timeout);
    let (discovered, default_port_open) = tokio::join!(mdns_fut, tcp_fut);

    let mdns_port = discovered
        .iter()
        .find(|svc| {
            svc.service_kind == WifiServiceKind::RemotePairing
                && svc.port.is_some_and(|p| p > 0)
                && (svc.ipv4_addrs.iter().any(|a| IpAddr::V4(*a) == ip)
                    || svc.ipv6_addrs.iter().any(|a| IpAddr::V6(*a) == ip))
        })
        .or_else(|| {
            let want_udid = udid?;
            discovered.iter().find(|svc| {
                svc.service_kind == WifiServiceKind::RemotePairing
                    && svc.port.is_some_and(|p| p > 0)
                    && svc
                        .device_id
                        .as_deref()
                        .is_some_and(|id| id.eq_ignore_ascii_case(want_udid))
            })
        })
        .and_then(|svc| svc.port);

    if let Some(port) = mdns_port {
        return (port, RemotePairingPortSource::Discovered);
    }
    if default_port_open {
        return (default_port, RemotePairingPortSource::Discovered);
    }
    (default_port, RemotePairingPortSource::DefaultFallback)
}

/// Zero-privilege descriptor for an on-device iOS companion loopback VPN bridge.
///
/// Requires no `sudo`, no `socat`, and no `/etc/hosts` edits: traffic routes directly
/// between the host userspace tunnel and the companion endpoint over the tailnet IP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoopbackVpnDescriptor {
    pub bridge_id: String,
    pub tailnet_ip: IpAddr,
    pub local_tunnel_port: u16,
    pub companion_endpoint: SocketAddr,
    pub mtu: u16,
    pub requires_root: bool,
}

impl LoopbackVpnDescriptor {
    /// Construct and validate a zero-privilege loopback VPN companion bridge descriptor.
    pub fn new(
        bridge_id: impl Into<String>,
        tailnet_ip: IpAddr,
        local_tunnel_port: u16,
        companion_port: u16,
    ) -> ProtocolResult<Self> {
        let desc = Self {
            bridge_id: bridge_id.into(),
            tailnet_ip,
            local_tunnel_port,
            companion_endpoint: SocketAddr::new(tailnet_ip, companion_port),
            mtu: DEFAULT_LOOPBACK_VPN_MTU,
            requires_root: false,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Validate all invariants (Tailscale IP, non-zero ports, valid MTU, zero root requirement).
    pub fn validate(&self) -> ProtocolResult<()> {
        if self.bridge_id.trim().is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "LoopbackVpnDescriptor.bridge_id must not be empty".to_string(),
            ));
        }
        if !is_tailnet_ip(self.tailnet_ip) {
            return Err(ProtocolError::InvalidArgument(format!(
                "LoopbackVpnDescriptor.tailnet_ip '{}' is not a valid Tailscale address",
                self.tailnet_ip
            )));
        }
        if self.local_tunnel_port == 0 || self.companion_endpoint.port() == 0 {
            return Err(ProtocolError::InvalidArgument(
                "LoopbackVpnDescriptor ports must be non-zero".to_string(),
            ));
        }
        if self.companion_endpoint.ip() != self.tailnet_ip {
            return Err(ProtocolError::InvalidArgument(
                "LoopbackVpnDescriptor.companion_endpoint IP must match tailnet_ip".to_string(),
            ));
        }
        if self.mtu < MIN_LOOPBACK_VPN_MTU || self.mtu > MAX_LOOPBACK_VPN_MTU {
            return Err(ProtocolError::InvalidArgument(format!(
                "LoopbackVpnDescriptor.mtu {} out of range ({MIN_LOOPBACK_VPN_MTU}..={MAX_LOOPBACK_VPN_MTU})",
                self.mtu
            )));
        }
        if self.requires_root {
            return Err(ProtocolError::InvalidArgument(
                "LoopbackVpnDescriptor must remain rootless (requires_root = false)".to_string(),
            ));
        }
        Ok(())
    }

    /// Create a pure-Rust [`LoopbackPacketReflector`] paired with this loopback VPN descriptor.
    pub const fn packet_reflector(&self) -> LoopbackPacketReflector {
        LoopbackPacketReflector::default_loopback()
    }
}

/// Default client virtual IPv4 address for on-device loopback VPN packet reflection (`10.7.0.2`).
pub const DEFAULT_LOOPBACK_VIRTUAL_IPV4_CLIENT: Ipv4Addr = Ipv4Addr::new(10, 7, 0, 2);
/// Default reflected peer virtual IPv4 address (`10.7.0.1`).
pub const DEFAULT_LOOPBACK_VIRTUAL_IPV4_PEER: Ipv4Addr = Ipv4Addr::new(10, 7, 0, 1);
/// Default client virtual IPv6 address for loopback VPN reflection (`fd7a:115c:a1e0::2`).
pub const DEFAULT_LOOPBACK_VIRTUAL_IPV6_CLIENT: Ipv6Addr =
    Ipv6Addr::new(0xfd7a, 0x115c, 0xa1e0, 0, 0, 0, 0, 2);
/// Default reflected peer virtual IPv6 address (`fd7a:115c:a1e0::1`).
pub const DEFAULT_LOOPBACK_VIRTUAL_IPV6_PEER: Ipv6Addr =
    Ipv6Addr::new(0xfd7a, 0x115c, 0xa1e0, 0, 0, 0, 0, 1);

const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

/// Fold a 32-bit one's-complement accumulator into a 16-bit RFC 1071 checksum.
pub const fn fold_rfc1071_sum(mut sum: u32) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn sum_16bit_words(mut acc: u32, data: &[u8]) -> u32 {
    let (chunks, remainder) = data.as_chunks::<2>();
    for pair in chunks {
        acc += u32::from(u16::from_be_bytes(*pair));
    }
    if let Some(&rem) = remainder.first() {
        acc += u32::from(u16::from_be_bytes([rem, 0]));
    }
    acc
}

/// Compute the standard RFC 1071 one's-complement 16-bit Internet checksum over `data`.
pub fn rfc1071_checksum(data: &[u8]) -> u16 {
    fold_rfc1071_sum(sum_16bit_words(0, data))
}

/// Compute the RFC 1071 IPv4 header checksum (ignoring the existing checksum field at bytes `10..12`).
pub fn ipv4_header_checksum(header: &[u8]) -> ProtocolResult<u16> {
    if header.len() < 20 || !header.len().is_multiple_of(4) {
        return Err(ProtocolError::InvalidArgument(format!(
            "invalid IPv4 header length: {}",
            header.len()
        )));
    }
    let mut acc = 0u32;
    for (idx, pair) in header.as_chunks::<2>().0.iter().enumerate() {
        if idx == 5 {
            // Skip checksum bytes [10..12]
            continue;
        }
        acc += u32::from(u16::from_be_bytes(*pair));
    }
    Ok(fold_rfc1071_sum(acc))
}

/// Compute the RFC 1071 IPv4 TCP/UDP pseudo-header + transport segment checksum.
///
/// The transport checksum field inside `payload` MUST be zeroed (or passed cleanly via
/// `checksum_field_offset`) before computing.
pub fn ipv4_transport_checksum(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, payload: &[u8]) -> u16 {
    let mut acc = 0u32;
    acc = sum_16bit_words(acc, &src.octets());
    acc = sum_16bit_words(acc, &dst.octets());
    acc += u32::from(proto);
    acc += payload.len() as u32;
    acc = sum_16bit_words(acc, payload);
    let csum = fold_rfc1071_sum(acc);
    if proto == IP_PROTO_UDP && csum == 0 {
        0xffff
    } else {
        csum
    }
}

/// Compute the RFC 1071 IPv6 TCP/UDP pseudo-header + transport segment checksum.
pub fn ipv6_transport_checksum(
    src: Ipv6Addr,
    dst: Ipv6Addr,
    next_header: u8,
    payload: &[u8],
) -> u16 {
    let mut acc = 0u32;
    acc = sum_16bit_words(acc, &src.octets());
    acc = sum_16bit_words(acc, &dst.octets());
    let len_be = (payload.len() as u32).to_be_bytes();
    acc = sum_16bit_words(acc, &len_be);
    acc += u32::from(next_header);
    acc = sum_16bit_words(acc, payload);
    let csum = fold_rfc1071_sum(acc);
    if next_header == IP_PROTO_UDP && csum == 0 {
        0xffff
    } else {
        csum
    }
}

/// Pure-Rust checksum-preserving IPv4 / IPv6 TUN packet reflector for on-device loopback VPN
/// companion bridges (`10.7.0.2 <-> 10.7.0.1` or configured virtual address pairs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoopbackPacketReflector {
    pub ipv4_pair: Option<(Ipv4Addr, Ipv4Addr)>,
    pub ipv6_pair: Option<(Ipv6Addr, Ipv6Addr)>,
}

impl Default for LoopbackPacketReflector {
    fn default() -> Self {
        Self::default_loopback()
    }
}

impl LoopbackPacketReflector {
    /// Default dual-stack loopback VPN reflector (`10.7.0.2 <-> 10.7.0.1` and
    /// `fd7a:115c:a1e0::2 <-> fd7a:115c:a1e0::1`).
    pub const fn default_loopback() -> Self {
        Self {
            ipv4_pair: Some((
                DEFAULT_LOOPBACK_VIRTUAL_IPV4_CLIENT,
                DEFAULT_LOOPBACK_VIRTUAL_IPV4_PEER,
            )),
            ipv6_pair: Some((
                DEFAULT_LOOPBACK_VIRTUAL_IPV6_CLIENT,
                DEFAULT_LOOPBACK_VIRTUAL_IPV6_PEER,
            )),
        }
    }

    pub const fn new_ipv4(local_ip: Ipv4Addr, peer_ip: Ipv4Addr) -> Self {
        Self {
            ipv4_pair: Some((local_ip, peer_ip)),
            ipv6_pair: None,
        }
    }

    pub const fn new_ipv6(local_ip: Ipv6Addr, peer_ip: Ipv6Addr) -> Self {
        Self {
            ipv4_pair: None,
            ipv6_pair: Some((local_ip, peer_ip)),
        }
    }

    pub const fn new_dual_stack(
        ipv4_pair: (Ipv4Addr, Ipv4Addr),
        ipv6_pair: (Ipv6Addr, Ipv6Addr),
    ) -> Self {
        Self {
            ipv4_pair: Some(ipv4_pair),
            ipv6_pair: Some(ipv6_pair),
        }
    }

    /// Reflect an IPv4 or IPv6 L3 packet and return a new buffer with rewritten source/destination
    /// addresses and recalculated RFC 1071 IPv4 header + TCP/UDP pseudo-header checksums.
    pub fn reflect_packet(&self, packet: &[u8]) -> ProtocolResult<Vec<u8>> {
        let mut out = packet.to_vec();
        self.reflect_packet_in_place(&mut out)?;
        Ok(out)
    }

    /// Reflect an IPv4 or IPv6 L3 packet in place with full RFC 1071 checksum recalculation.
    pub fn reflect_packet_in_place(&self, packet: &mut [u8]) -> ProtocolResult<()> {
        let &first = packet.first().ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "empty IP packet passed to LoopbackPacketReflector".to_owned(),
            )
        })?;
        match first >> 4 {
            4 => self.reflect_ipv4_in_place(packet),
            6 => self.reflect_ipv6_in_place(packet),
            other => Err(ProtocolError::InvalidArgument(format!(
                "unsupported IP version {other} in LoopbackPacketReflector"
            ))),
        }
    }

    fn reflect_ipv4_in_place(&self, packet: &mut [u8]) -> ProtocolResult<()> {
        let (addr_a, addr_b) = self.ipv4_pair.ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "LoopbackPacketReflector has no IPv4 pair configured".to_owned(),
            )
        })?;
        if packet.len() < 20 {
            return Err(ProtocolError::InvalidArgument(format!(
                "truncated IPv4 packet ({} bytes)",
                packet.len()
            )));
        }
        let ihl = usize::from(packet[0] & 0x0f);
        let header_len = ihl * 4;
        if ihl < 5 || header_len > packet.len() {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid IPv4 IHL={ihl} for packet length {}",
                packet.len()
            )));
        }
        let total_len = usize::from(u16::from_be_bytes([packet[2], packet[3]]));
        if total_len < header_len || total_len > packet.len() {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid IPv4 total_length={total_len} (header={header_len}, buf={})",
                packet.len()
            )));
        }

        let orig_src = Ipv4Addr::new(packet[12], packet[13], packet[14], packet[15]);
        let orig_dst = Ipv4Addr::new(packet[16], packet[17], packet[18], packet[19]);
        let map_addr = |ip: Ipv4Addr| -> ProtocolResult<Ipv4Addr> {
            if ip == addr_a {
                Ok(addr_b)
            } else if ip == addr_b {
                Ok(addr_a)
            } else {
                Err(ProtocolError::InvalidArgument(format!(
                    "IPv4 address {ip} does not match configured loopback pair ({addr_a} <-> {addr_b})"
                )))
            }
        };

        let new_src = map_addr(orig_src)?;
        let new_dst = map_addr(orig_dst)?;
        packet[12..16].copy_from_slice(&new_src.octets());
        packet[16..20].copy_from_slice(&new_dst.octets());

        // Recalculate IPv4 header checksum (RFC 1071).
        let hdr_csum = ipv4_header_checksum(&packet[..header_len])?;
        packet[10..12].copy_from_slice(&hdr_csum.to_be_bytes());

        // Recalculate TCP/UDP pseudo-header checksum if applicable.
        let proto = packet[9];
        let payload = &mut packet[header_len..total_len];
        match proto {
            IP_PROTO_TCP => {
                if payload.len() < 20 {
                    return Err(ProtocolError::InvalidArgument(
                        "truncated TCP header inside IPv4 packet".to_owned(),
                    ));
                }
                payload[16] = 0;
                payload[17] = 0;
                let tcp_csum = ipv4_transport_checksum(new_src, new_dst, IP_PROTO_TCP, payload);
                payload[16..18].copy_from_slice(&tcp_csum.to_be_bytes());
            }
            IP_PROTO_UDP => {
                if payload.len() < 8 {
                    return Err(ProtocolError::InvalidArgument(
                        "truncated UDP header inside IPv4 packet".to_owned(),
                    ));
                }
                payload[6] = 0;
                payload[7] = 0;
                let udp_csum = ipv4_transport_checksum(new_src, new_dst, IP_PROTO_UDP, payload);
                payload[6..8].copy_from_slice(&udp_csum.to_be_bytes());
            }
            _ => {}
        }

        Ok(())
    }

    fn reflect_ipv6_in_place(&self, packet: &mut [u8]) -> ProtocolResult<()> {
        let (addr_a, addr_b) = self.ipv6_pair.ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "LoopbackPacketReflector has no IPv6 pair configured".to_owned(),
            )
        })?;
        if packet.len() < 40 {
            return Err(ProtocolError::InvalidArgument(format!(
                "truncated IPv6 packet ({} bytes)",
                packet.len()
            )));
        }
        let payload_len = usize::from(u16::from_be_bytes([packet[4], packet[5]]));
        if 40 + payload_len > packet.len() {
            return Err(ProtocolError::InvalidArgument(format!(
                "IPv6 payload_len={payload_len} exceeds packet buffer {}",
                packet.len()
            )));
        }
        let mut src_bytes = [0u8; 16];
        let mut dst_bytes = [0u8; 16];
        src_bytes.copy_from_slice(&packet[8..24]);
        dst_bytes.copy_from_slice(&packet[24..40]);
        let orig_src = Ipv6Addr::from(src_bytes);
        let orig_dst = Ipv6Addr::from(dst_bytes);

        let map_addr = |ip: Ipv6Addr| -> ProtocolResult<Ipv6Addr> {
            if ip == addr_a {
                Ok(addr_b)
            } else if ip == addr_b {
                Ok(addr_a)
            } else {
                Err(ProtocolError::InvalidArgument(format!(
                    "IPv6 address {ip} does not match configured loopback pair ({addr_a} <-> {addr_b})"
                )))
            }
        };

        let new_src = map_addr(orig_src)?;
        let new_dst = map_addr(orig_dst)?;
        packet[8..24].copy_from_slice(&new_src.octets());
        packet[24..40].copy_from_slice(&new_dst.octets());

        let next_hdr = packet[6];
        let payload = &mut packet[40..40 + payload_len];
        match next_hdr {
            IP_PROTO_TCP => {
                if payload.len() < 20 {
                    return Err(ProtocolError::InvalidArgument(
                        "truncated TCP header inside IPv6 packet".to_owned(),
                    ));
                }
                payload[16] = 0;
                payload[17] = 0;
                let tcp_csum = ipv6_transport_checksum(new_src, new_dst, IP_PROTO_TCP, payload);
                payload[16..18].copy_from_slice(&tcp_csum.to_be_bytes());
            }
            IP_PROTO_UDP => {
                if payload.len() < 8 {
                    return Err(ProtocolError::InvalidArgument(
                        "truncated UDP header inside IPv6 packet".to_owned(),
                    ));
                }
                payload[6] = 0;
                payload[7] = 0;
                let udp_csum = ipv6_transport_checksum(new_src, new_dst, IP_PROTO_UDP, payload);
                payload[6..8].copy_from_slice(&udp_csum.to_be_bytes());
            }
            _ => {}
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_tailscale_cgnat_and_ipv6_ranges() {
        assert!(validate_tailnet_ip("100.64.0.1").is_ok());
        assert!(validate_tailnet_ip("100.100.100.100").is_ok());
        assert!(validate_tailnet_ip("100.127.255.254").is_ok());
        assert!(validate_tailnet_ip("fd7a:115c:a1e0::1234:5678").is_ok());
        assert!(validate_tailnet_ip("[fd7a:115c:a1e0::1]").is_ok());

        // Outside 100.64.0.0/10
        assert!(validate_tailnet_ip("100.63.255.255").is_err());
        assert!(validate_tailnet_ip("100.128.0.1").is_err());
        assert!(validate_tailnet_ip("192.168.1.10").is_err());
        assert!(validate_tailnet_ip("10.0.0.5").is_err());
        // Outside fd7a:115c:a1e0::/48
        assert!(validate_tailnet_ip("fd7a:115c:a1e1::1").is_err());
        assert!(validate_tailnet_ip("fe80::1").is_err());
    }

    #[test]
    fn scales_timeouts_with_wan_rtt_and_builds_target() {
        let lan = TailnetTimeoutProfile::from_rtt_ms(5);
        let wan = TailnetTimeoutProfile::from_rtt_ms(200);
        let extreme = TailnetTimeoutProfile::from_rtt_ms(5_000);

        assert!(wan.connect_timeout > lan.connect_timeout);
        assert!(wan.handshake_timeout > lan.handshake_timeout);
        assert!(wan.io_timeout > lan.io_timeout);
        assert_eq!(extreme.connect_timeout, Duration::from_secs(30));
        assert_eq!(extreme.handshake_timeout, Duration::from_secs(45));
        assert_eq!(extreme.io_timeout, Duration::from_secs(60));

        let target = TailnetTarget::build("100.88.12.34", Some(150))
            .unwrap()
            .with_rsd_port(58783)
            .unwrap()
            .with_udid("00008140-TAILNET");
        assert_eq!(
            target.remote_pairing_port_source,
            RemotePairingPortSource::DefaultFallback
        );
        assert_eq!(
            target.remote_pairing_addr(),
            SocketAddr::new(target.ip, DEFAULT_WIFI_PAIRING_PORT)
        );
        assert_eq!(
            target.lockdown_addr(),
            "100.88.12.34:62078".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            target.rsd_addr(),
            Some("100.88.12.34:58783".parse::<SocketAddr>().unwrap())
        );
    }

    #[test]
    fn supports_explicit_and_discovered_dynamic_remote_pairing_ports() {
        // 1. Embedded IPv4:port and [IPv6]:port dynamic RemotePairing endpoints.
        let v4_explicit = TailnetTarget::build("100.88.12.34:54321", Some(40)).unwrap();
        assert_eq!(v4_explicit.remote_pairing_port, 54321);
        assert_eq!(
            v4_explicit.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );
        assert_eq!(
            v4_explicit.remote_pairing_addr(),
            "100.88.12.34:54321".parse::<SocketAddr>().unwrap()
        );

        let v6_explicit = TailnetTarget::build("[fd7a:115c:a1e0::42]:61234", None).unwrap();
        assert_eq!(v6_explicit.remote_pairing_port, 61234);
        assert_eq!(
            v6_explicit.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );

        // Zero port is rejected cleanly.
        assert!(TailnetTarget::build("100.88.12.34:0", None).is_err());
        assert!(TailnetTarget::build_with_port("100.88.12.34", Some(0), None).is_err());

        // 2. Explicit port argument in `build_with_port` overrides embedded/default port.
        let override_target =
            TailnetTarget::build_with_port("100.88.12.34:50001", Some(59999), None).unwrap();
        assert_eq!(override_target.remote_pairing_port, 59999);
        assert_eq!(
            override_target.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );

        // 3. Discovered mDNS & saved dynamic RemotePairing ports resolve when omitted.
        let discovered = vec![
            DiscoveredWifiService {
                service_kind: WifiServiceKind::AppleMobdev2,
                instance_name: "iphone-lockdown".to_owned(),
                host_target: Some("iphone.local".to_owned()),
                port: Some(62078),
                ipv4_addrs: vec![Ipv4Addr::new(100, 88, 12, 34)],
                ipv6_addrs: Vec::new(),
                txt: std::collections::BTreeMap::new(),
                auth_tag: None,
                mac_address: None,
                device_id: Some("00008140-TAILNET".to_owned()),
            },
            DiscoveredWifiService {
                service_kind: WifiServiceKind::RemotePairing,
                instance_name: "iphone".to_owned(),
                host_target: Some("iphone.local".to_owned()),
                port: Some(53123),
                ipv4_addrs: vec![Ipv4Addr::new(100, 88, 12, 34)],
                ipv6_addrs: Vec::new(),
                txt: std::collections::BTreeMap::new(),
                auth_tag: None,
                mac_address: None,
                device_id: Some("00008140-TAILNET".to_owned()),
            },
        ];
        let saved = vec![SavedWifiEndpoint {
            udid: "00008140-SAVED".to_owned(),
            ip: "100.88.12.99".to_owned(),
            port: 57777,
            name: Some("My iPhone".to_owned()),
            updated_at: None,
        }];

        let resolved_mdns = TailnetTarget::build("100.88.12.34", None)
            .unwrap()
            .resolve_discovered_port(&discovered, &saved);
        assert_eq!(resolved_mdns.remote_pairing_port, 53123);
        assert_eq!(
            resolved_mdns.remote_pairing_port_source,
            RemotePairingPortSource::Discovered
        );

        let resolved_saved = TailnetTarget::build("100.88.12.99", None)
            .unwrap()
            .resolve_discovered_port(&discovered, &saved);
        assert_eq!(resolved_saved.remote_pairing_port, 57777);
        assert_eq!(
            resolved_saved.remote_pairing_port_source,
            RemotePairingPortSource::Discovered
        );

        // 4. Explicit port is NEVER clobbered by discovered or saved ports.
        let preserved_explicit = TailnetTarget::build("100.88.12.34:60111", None)
            .unwrap()
            .resolve_discovered_port(&discovered, &saved);
        assert_eq!(preserved_explicit.remote_pairing_port, 60111);
        assert_eq!(
            preserved_explicit.remote_pairing_port_source,
            RemotePairingPortSource::Explicit
        );

        // 5. Direct `with_discovered_remote_pairing_port` helper.
        let via_helper = TailnetTarget::build("100.88.12.50", None)
            .unwrap()
            .with_discovered_remote_pairing_port(Some(51234))
            .unwrap();
        assert_eq!(via_helper.remote_pairing_port, 51234);
        assert_eq!(
            via_helper.remote_pairing_port_source,
            RemotePairingPortSource::Discovered
        );
    }

    #[test]
    fn validates_rootless_loopback_vpn_descriptor() {
        let ip = validate_tailnet_ip("fd7a:115c:a1e0::42").unwrap();
        let desc = LoopbackVpnDescriptor::new("ios-companion-1", ip, 54321, 62078).unwrap();
        assert!(!desc.requires_root);
        assert_eq!(desc.local_tunnel_port, 54321);
        assert_eq!(desc.mtu, DEFAULT_LOOPBACK_VPN_MTU);

        let mut bad = desc.clone();
        bad.requires_root = true;
        assert!(bad.validate().is_err());

        let mut bad_mtu = desc;
        bad_mtu.mtu = 100;
        assert!(bad_mtu.validate().is_err());
    }

    fn build_ipv4_packet(src: Ipv4Addr, dst: Ipv4Addr, proto: u8, mut l4: Vec<u8>) -> Vec<u8> {
        let total_len = (20 + l4.len()) as u16;
        let mut pkt = vec![0u8; 20];
        pkt[0] = 0x45; // v4, IHL=5
        pkt[2..4].copy_from_slice(&total_len.to_be_bytes());
        pkt[8] = 64; // TTL
        pkt[9] = proto;
        pkt[12..16].copy_from_slice(&src.octets());
        pkt[16..20].copy_from_slice(&dst.octets());
        let hdr_csum = ipv4_header_checksum(&pkt).unwrap();
        pkt[10..12].copy_from_slice(&hdr_csum.to_be_bytes());

        let l4_csum = ipv4_transport_checksum(src, dst, proto, &l4);
        if proto == IP_PROTO_TCP {
            l4[16..18].copy_from_slice(&l4_csum.to_be_bytes());
        } else if proto == IP_PROTO_UDP {
            l4[6..8].copy_from_slice(&l4_csum.to_be_bytes());
        }
        pkt.extend_from_slice(&l4);
        pkt
    }

    #[test]
    fn loopback_packet_reflector_swaps_ipv4_tcp_and_udp_with_valid_rfc1071_checksums() {
        let reflector = LoopbackPacketReflector::default_loopback();
        let src = DEFAULT_LOOPBACK_VIRTUAL_IPV4_CLIENT; // 10.7.0.2
        let dst = DEFAULT_LOOPBACK_VIRTUAL_IPV4_PEER; // 10.7.0.1

        // 1. IPv4 + TCP packet (20-byte TCP header + odd-length 7-byte payload to test padding!)
        let mut tcp = vec![0u8; 20 + 7];
        tcp[0..2].copy_from_slice(&51234u16.to_be_bytes()); // src port
        tcp[2..4].copy_from_slice(&49152u16.to_be_bytes()); // dst port
        tcp[12] = 0x50; // data offset = 5 (20 bytes)
        tcp[13] = 0x18; // PSH|ACK
        tcp[20..27].copy_from_slice(b"hello7!");
        let pkt_tcp = build_ipv4_packet(src, dst, IP_PROTO_TCP, tcp);
        assert_eq!(rfc1071_checksum(&pkt_tcp[..20]), 0);

        let reflected_tcp = reflector.reflect_packet(&pkt_tcp).unwrap();
        assert_eq!(&reflected_tcp[12..16], &dst.octets());
        assert_eq!(&reflected_tcp[16..20], &src.octets());
        // RFC 1071 verification: checksum over header including checksum field MUST equal 0!
        assert_eq!(rfc1071_checksum(&reflected_tcp[..20]), 0);
        // Verify TCP checksum over pseudo-header + full TCP segment equals 0!
        let mut verify_tcp = reflected_tcp[20..].to_vec();
        let got_csum = u16::from_be_bytes([verify_tcp[16], verify_tcp[17]]);
        verify_tcp[16] = 0;
        verify_tcp[17] = 0;
        assert_eq!(
            got_csum,
            ipv4_transport_checksum(dst, src, IP_PROTO_TCP, &verify_tcp)
        );

        // 2. IPv4 + UDP packet
        let mut udp = vec![0u8; 8 + 5];
        udp[0..2].copy_from_slice(&5353u16.to_be_bytes());
        udp[2..4].copy_from_slice(&62078u16.to_be_bytes());
        udp[4..6].copy_from_slice(&((8 + 5) as u16).to_be_bytes());
        udp[8..13].copy_from_slice(b"ping!");
        let pkt_udp = build_ipv4_packet(src, dst, IP_PROTO_UDP, udp);
        let reflected_udp = reflector.reflect_packet(&pkt_udp).unwrap();
        assert_eq!(&reflected_udp[12..16], &dst.octets());
        assert_eq!(&reflected_udp[16..20], &src.octets());
        assert_eq!(rfc1071_checksum(&reflected_udp[..20]), 0);
        let mut verify_udp = reflected_udp[20..].to_vec();
        let got_udp_csum = u16::from_be_bytes([verify_udp[6], verify_udp[7]]);
        verify_udp[6] = 0;
        verify_udp[7] = 0;
        assert_eq!(
            got_udp_csum,
            ipv4_transport_checksum(dst, src, IP_PROTO_UDP, &verify_udp)
        );

        // 3. Unrelated IPv4 endpoints are rejected cleanly
        let unrelated = build_ipv4_packet(
            Ipv4Addr::new(192, 168, 1, 10),
            Ipv4Addr::new(192, 168, 1, 1),
            IP_PROTO_UDP,
            vec![0u8; 8],
        );
        assert!(reflector.reflect_packet(&unrelated).is_err());

        // 4. IPv6 + UDP packet reflection
        let v6_src = DEFAULT_LOOPBACK_VIRTUAL_IPV6_CLIENT;
        let v6_dst = DEFAULT_LOOPBACK_VIRTUAL_IPV6_PEER;
        let mut v6_pkt = vec![0u8; 40 + 8 + 4];
        v6_pkt[0] = 0x60; // version 6
        v6_pkt[4..6].copy_from_slice(&12u16.to_be_bytes());
        v6_pkt[6] = IP_PROTO_UDP;
        v6_pkt[7] = 64;
        v6_pkt[8..24].copy_from_slice(&v6_src.octets());
        v6_pkt[24..40].copy_from_slice(&v6_dst.octets());
        v6_pkt[40..42].copy_from_slice(&5000u16.to_be_bytes());
        v6_pkt[42..44].copy_from_slice(&6000u16.to_be_bytes());
        v6_pkt[44..46].copy_from_slice(&12u16.to_be_bytes());
        v6_pkt[48..52].copy_from_slice(b"ipv6");
        let reflected_v6 = reflector.reflect_packet(&v6_pkt).unwrap();
        assert_eq!(&reflected_v6[8..24], &v6_dst.octets());
        assert_eq!(&reflected_v6[24..40], &v6_src.octets());
        let mut verify_v6_udp = reflected_v6[40..].to_vec();
        let got_v6_csum = u16::from_be_bytes([verify_v6_udp[6], verify_v6_udp[7]]);
        verify_v6_udp[6] = 0;
        verify_v6_udp[7] = 0;
        assert_eq!(
            got_v6_csum,
            ipv6_transport_checksum(v6_dst, v6_src, IP_PROTO_UDP, &verify_v6_udp)
        );
    }

    #[tokio::test]
    async fn concurrent_remote_pairing_port_probe_detects_listening_port() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept_task = tokio::spawn(async move {
            let _ = listener.accept().await;
        });

        let (resolved_port, source) = probe_remote_pairing_port_concurrent_with_default(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            None,
            port,
            Duration::from_millis(60),
            Duration::from_millis(200),
        )
        .await;
        let _ = accept_task.await;
        assert_eq!(resolved_port, port);
        assert_eq!(source, RemotePairingPortSource::Discovered);
    }
}
