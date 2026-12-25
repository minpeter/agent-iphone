//! Pure-Rust Linux Wi-Fi mDNS discovery & persistent lockdown heartbeat tracker (`#5b`).
//!
//! Zero `usbmuxd`, Avahi, or C library dependencies: builds and parses RFC 1035 / RFC 6762 /
//! RFC 6763 UDP multicast DNS-SD packets for `_apple-mobdev2._tcp.local.` and
//! `_remotepairing._tcp.local.`, extracts `authTag` TXT records, and tracks persistent
//! lockdown Marco/Polo heartbeat state per device.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use idevice::remote_pairing::{PeerDevice, RpPairingFile};
use serde::{Deserialize, Serialize};

use crate::connection_supervisor::HeartbeatState;
use crate::error::{ProtocolError, ProtocolResult};

/// Standard IPv4 mDNS multicast address (`224.0.0.251`).
pub const MDNS_MULTICAST_V4: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);

/// Standard IPv6 mDNS multicast address (`ff02::fb`).
pub const MDNS_MULTICAST_V6: Ipv6Addr = Ipv6Addr::new(0xff02, 0, 0, 0, 0, 0, 0, 0xfb);

/// Standard mDNS UDP port (`5353`).
pub const MDNS_PORT: u16 = 5353;

/// Apple Mobile Device v2 Wi-Fi lockdown DNS-SD service name.
pub const SERVICE_APPLE_MOBDEV2: &str = "_apple-mobdev2._tcp.local.";

/// Apple CoreDevice RemotePairing DNS-SD service name (iOS 17+).
pub const SERVICE_REMOTE_PAIRING: &str = "_remotepairing._tcp.local.";

/// Default Apple lockdown Marco/Polo heartbeat interval (`15s`).
pub const DEFAULT_LOCKDOWN_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Default consecutive missed heartbeat intervals before marking a device timed out.
pub const DEFAULT_MAX_MISSED_HEARTBEATS: u32 = 3;

const DNS_TYPE_A: u16 = 1;
const DNS_TYPE_PTR: u16 = 12;
const DNS_TYPE_TXT: u16 = 16;
const DNS_TYPE_AAAA: u16 = 28;
const DNS_TYPE_SRV: u16 = 33;
const DNS_CLASS_IN: u16 = 1;
const DNS_CLASS_UNICAST_RESPONSE: u16 = 0x8000;
const MAX_COMPRESSION_JUMPS: usize = 32;

/// Recognized Apple Wi-Fi DNS-SD service kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WifiServiceKind {
    AppleMobdev2,
    RemotePairing,
}

impl WifiServiceKind {
    pub const fn service_name(self) -> &'static str {
        match self {
            Self::AppleMobdev2 => SERVICE_APPLE_MOBDEV2,
            Self::RemotePairing => SERVICE_REMOTE_PAIRING,
        }
    }

    pub fn from_service_name(name: &str) -> Option<Self> {
        let normalized = normalize_dns_name(name);
        if normalized == normalize_dns_name(SERVICE_APPLE_MOBDEV2) {
            Some(Self::AppleMobdev2)
        } else if normalized == normalize_dns_name(SERVICE_REMOTE_PAIRING) {
            Some(Self::RemotePairing)
        } else {
            None
        }
    }
}

/// Decoded DNS-SD resource record payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MdnsRdata {
    Ptr {
        target: String,
    },
    Srv {
        priority: u16,
        weight: u16,
        port: u16,
        target: String,
    },
    Txt {
        entries: BTreeMap<String, Option<String>>,
    },
    A {
        addr: Ipv4Addr,
    },
    Aaaa {
        addr: Ipv6Addr,
    },
    Unknown {
        rtype: u16,
        data: Vec<u8>,
    },
}

/// One parsed DNS resource record from an mDNS response packet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdnsRecord {
    pub name: String,
    pub rtype: u16,
    pub rclass: u16,
    pub ttl: u32,
    pub rdata: MdnsRdata,
}

/// Parsed mDNS response packet (header + answer/authority/additional records).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdnsPacket {
    pub transaction_id: u16,
    pub flags: u16,
    pub is_response: bool,
    pub questions: Vec<(String, u16, u16)>,
    pub answers: Vec<MdnsRecord>,
    pub authorities: Vec<MdnsRecord>,
    pub additionals: Vec<MdnsRecord>,
}

impl MdnsPacket {
    /// Iterator over all answer and additional resource records.
    pub fn all_records(&self) -> impl Iterator<Item = &MdnsRecord> {
        self.answers
            .iter()
            .chain(self.authorities.iter())
            .chain(self.additionals.iter())
    }
}

/// Resolved Apple Wi-Fi service discovered via pure-Rust mDNS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredWifiService {
    pub service_kind: WifiServiceKind,
    pub instance_name: String,
    pub host_target: Option<String>,
    pub port: Option<u16>,
    pub ipv4_addrs: Vec<Ipv4Addr>,
    pub ipv6_addrs: Vec<Ipv6Addr>,
    pub txt: BTreeMap<String, Option<String>>,
    pub auth_tag: Option<String>,
    pub mac_address: Option<String>,
    pub device_id: Option<String>,
}

/// Build an RFC 6762 mDNS PTR query packet for one or more DNS-SD service names.
pub fn build_mdns_ptr_query(
    service_names: &[&str],
    request_unicast: bool,
) -> ProtocolResult<Vec<u8>> {
    if service_names.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "at least one mDNS service name is required".to_string(),
        ));
    }
    if service_names.len() > usize::from(u16::MAX) {
        return Err(ProtocolError::InvalidArgument(
            "too many mDNS questions for 16-bit QDCOUNT".to_string(),
        ));
    }

    let mut buf = Vec::with_capacity(12 + service_names.len() * 40);
    // Transaction ID = 0 (mDNS), Flags = 0 (standard query)
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    // QDCOUNT
    buf.extend_from_slice(&(service_names.len() as u16).to_be_bytes());
    // ANCOUNT, NSCOUNT, ARCOUNT = 0
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());

    let qclass = if request_unicast {
        DNS_CLASS_IN | DNS_CLASS_UNICAST_RESPONSE
    } else {
        DNS_CLASS_IN
    };

    for name in service_names {
        encode_dns_name(name, &mut buf)?;
        buf.extend_from_slice(&DNS_TYPE_PTR.to_be_bytes());
        buf.extend_from_slice(&qclass.to_be_bytes());
    }
    Ok(buf)
}

/// Build the standard Apple iOS Wi-Fi discovery query for both `_apple-mobdev2._tcp.local.`
/// and `_remotepairing._tcp.local.`.
pub fn build_ios_wifi_discovery_query(request_unicast: bool) -> Vec<u8> {
    build_mdns_ptr_query(
        &[SERVICE_APPLE_MOBDEV2, SERVICE_REMOTE_PAIRING],
        request_unicast,
    )
    .expect("static Apple mDNS service names are always valid")
}

/// Parse a raw UDP mDNS packet into structured records with full RFC 1035 decompression.
pub fn parse_mdns_packet(packet: &[u8]) -> ProtocolResult<MdnsPacket> {
    if packet.len() < 12 {
        return Err(ProtocolError::InvalidArgument(format!(
            "mDNS packet too short: {} bytes (need >= 12)",
            packet.len()
        )));
    }

    let transaction_id = u16::from_be_bytes([packet[0], packet[1]]);
    let flags = u16::from_be_bytes([packet[2], packet[3]]);
    let is_response = (flags & 0x8000) != 0;
    let qdcount = u16::from_be_bytes([packet[4], packet[5]]) as usize;
    let ancount = u16::from_be_bytes([packet[6], packet[7]]) as usize;
    let nscount = u16::from_be_bytes([packet[8], packet[9]]) as usize;
    let arcount = u16::from_be_bytes([packet[10], packet[11]]) as usize;

    let mut offset = 12usize;
    let mut questions = Vec::with_capacity(qdcount.min(packet.len() / 5));
    for _ in 0..qdcount {
        let name = decode_dns_name(packet, &mut offset)?;
        if offset + 4 > packet.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated mDNS question section".to_string(),
            ));
        }
        let qtype = u16::from_be_bytes([packet[offset], packet[offset + 1]]);
        let qclass = u16::from_be_bytes([packet[offset + 2], packet[offset + 3]]);
        offset += 4;
        questions.push((name, qtype, qclass));
    }

    let answers = parse_record_section(packet, &mut offset, ancount)?;
    let authorities = parse_record_section(packet, &mut offset, nscount)?;
    let additionals = parse_record_section(packet, &mut offset, arcount)?;

    Ok(MdnsPacket {
        transaction_id,
        flags,
        is_response,
        questions,
        answers,
        authorities,
        additionals,
    })
}

/// Parse RFC 6763 length-prefixed TXT RDATA into a key/value map.
pub fn parse_txt_records(raw: &[u8]) -> ProtocolResult<BTreeMap<String, Option<String>>> {
    let mut map = BTreeMap::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = raw[pos] as usize;
        pos += 1;
        if pos + len > raw.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated DNS TXT character-string".to_string(),
            ));
        }
        if len == 0 {
            continue;
        }
        let entry = &raw[pos..pos + len];
        pos += len;
        if let Some(eq_idx) = entry.iter().position(|&b| b == b'=') {
            let key = String::from_utf8_lossy(&entry[..eq_idx]).to_string();
            let val = String::from_utf8_lossy(&entry[eq_idx + 1..]).to_string();
            if !key.is_empty() {
                map.insert(key, Some(val));
            }
        } else {
            let key = String::from_utf8_lossy(entry).to_string();
            if !key.is_empty() {
                map.insert(key, None);
            }
        }
    }
    Ok(map)
}

/// Extract the `authTag` field from a parsed DNS-SD TXT map (case-insensitive key match).
pub fn parse_auth_tag(txt: &BTreeMap<String, Option<String>>) -> Option<String> {
    txt.iter().find_map(|(k, v)| {
        if k.eq_ignore_ascii_case("authTag") {
            v.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        } else {
            None
        }
    })
}

/// Correlate PTR, SRV, TXT, A, and AAAA records from an mDNS response into discovered
/// Apple Wi-Fi services (`_apple-mobdev2._tcp.local.` and `_remotepairing._tcp.local.`).
pub fn extract_ios_wifi_services(packet: &MdnsPacket) -> Vec<DiscoveredWifiService> {
    let mut instances: BTreeMap<String, WifiServiceKind> = BTreeMap::new();
    let mut srvs: BTreeMap<String, (u16, String)> = BTreeMap::new();
    let mut txts: BTreeMap<String, BTreeMap<String, Option<String>>> = BTreeMap::new();
    let mut v4_by_host: BTreeMap<String, Vec<Ipv4Addr>> = BTreeMap::new();
    let mut v6_by_host: BTreeMap<String, Vec<Ipv6Addr>> = BTreeMap::new();

    for rec in packet.all_records() {
        // RFC 6762 §10.1: TTL=0 records are goodbye packets indicating the
        // service or host address is departing, not alive.
        if rec.ttl == 0 {
            continue;
        }
        let rec_name_norm = normalize_dns_name(&rec.name);
        match &rec.rdata {
            MdnsRdata::Ptr { target } => {
                if let Some(kind) = WifiServiceKind::from_service_name(&rec_name_norm) {
                    instances.insert(normalize_dns_name(target), kind);
                }
            }
            MdnsRdata::Srv { port, target, .. } => {
                srvs.insert(rec_name_norm.clone(), (*port, normalize_dns_name(target)));
                if let Some(kind) = infer_service_kind_from_instance(&rec_name_norm) {
                    instances.entry(rec_name_norm).or_insert(kind);
                }
            }
            MdnsRdata::Txt { entries } => {
                txts.insert(rec_name_norm.clone(), entries.clone());
                if let Some(kind) = infer_service_kind_from_instance(&rec_name_norm) {
                    instances.entry(rec_name_norm).or_insert(kind);
                }
            }
            MdnsRdata::A { addr } => {
                let list = v4_by_host.entry(rec_name_norm).or_default();
                if !list.contains(addr) {
                    list.push(*addr);
                }
            }
            MdnsRdata::Aaaa { addr } => {
                let list = v6_by_host.entry(rec_name_norm).or_default();
                if !list.contains(addr) {
                    list.push(*addr);
                }
            }
            MdnsRdata::Unknown { .. } => {}
        }
    }

    let mut out = Vec::with_capacity(instances.len());
    for (instance_name, service_kind) in instances {
        let (port, host_target) = match srvs.get(&instance_name) {
            Some((p, host)) => (Some(*p), Some(host.clone())),
            None => (None, None),
        };
        let ipv4_addrs = host_target
            .as_deref()
            .and_then(|h| v4_by_host.get(h))
            .cloned()
            .unwrap_or_default();
        let ipv6_addrs = host_target
            .as_deref()
            .and_then(|h| v6_by_host.get(h))
            .cloned()
            .unwrap_or_default();
        let txt = txts.remove(&instance_name).unwrap_or_default();
        let auth_tag = parse_auth_tag(&txt);
        let mac_address = extract_mac_from_instance(&instance_name);
        let device_id = txt
            .iter()
            .find_map(|(k, v)| {
                if k.eq_ignore_ascii_case("id") || k.eq_ignore_ascii_case("udid") {
                    v.clone().filter(|s| !s.trim().is_empty())
                } else {
                    None
                }
            })
            .or_else(|| {
                instance_name
                    .split('.')
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            });

        out.push(DiscoveredWifiService {
            service_kind,
            instance_name,
            host_target,
            port,
            ipv4_addrs,
            ipv6_addrs,
            txt,
            auth_tag,
            mac_address,
            device_id,
        });
    }
    out
}

/// Merge a newly observed [`DiscoveredWifiService`] into an accumulator map keyed by
/// `(WifiServiceKind, instance_name)`, combining addresses, SRV port/target, and TXT fields
/// split across separate mDNS UDP datagrams.
pub fn merge_discovered_wifi_service(
    acc: &mut BTreeMap<(WifiServiceKind, String), DiscoveredWifiService>,
    incoming: DiscoveredWifiService,
) {
    let key = (incoming.service_kind, incoming.instance_name.clone());
    match acc.get_mut(&key) {
        None => {
            acc.insert(key, incoming);
        }
        Some(existing) => {
            if existing.host_target.is_none() {
                existing.host_target = incoming.host_target;
            }
            if existing.port.is_none() {
                existing.port = incoming.port;
            }
            for v4 in incoming.ipv4_addrs {
                if !existing.ipv4_addrs.contains(&v4) {
                    existing.ipv4_addrs.push(v4);
                }
            }
            for v6 in incoming.ipv6_addrs {
                if !existing.ipv6_addrs.contains(&v6) {
                    existing.ipv6_addrs.push(v6);
                }
            }
            for (k, v) in incoming.txt {
                existing.txt.entry(k).or_insert(v);
            }
            if existing.auth_tag.is_none() {
                existing.auth_tag = incoming.auth_tag.or_else(|| parse_auth_tag(&existing.txt));
            }
            if existing.mac_address.is_none() {
                existing.mac_address = incoming.mac_address;
            }
            if existing.device_id.is_none() {
                existing.device_id = incoming.device_id;
            }
        }
    }
}

/// Parse local non-loopback IPv4 interface addresses from Linux `/proc/net/fib_trie` text.
#[cfg(any(target_os = "linux", test))]
fn parse_linux_fib_trie_local_ipv4s(fib_trie: &str) -> Vec<Ipv4Addr> {
    let mut addrs = Vec::new();
    let mut prev_ip: Option<Ipv4Addr> = None;
    for line in fib_trie.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("|-- ")
            && let Ok(ip) = rest.trim().parse::<Ipv4Addr>()
        {
            prev_ip = Some(ip);
            continue;
        }
        if trimmed.contains("/32 host LOCAL")
            && let Some(ip) = prev_ip.take()
            && !ip.is_loopback()
            && !ip.is_unspecified()
            && !ip.is_multicast()
            && !addrs.contains(&ip)
        {
            addrs.push(ip);
        }
    }
    addrs.sort();
    addrs
}

/// Discover active local non-loopback IPv4 interface addresses in pure safe Rust
/// so IPv4 mDNS multicast (`224.0.0.251`) can be joined per interface on multi-NIC hosts.
pub fn discover_local_ipv4_interfaces() -> Vec<Ipv4Addr> {
    let mut addrs: Vec<Ipv4Addr> = Vec::new();

    #[cfg(target_os = "linux")]
    if let Ok(fib_trie) = std::fs::read_to_string("/proc/net/fib_trie") {
        for ip in parse_linux_fib_trie_local_ipv4s(&fib_trie) {
            if !addrs.contains(&ip) {
                addrs.push(ip);
            }
        }
    }

    // Cross-platform UDP route probe fallback (discovers primary LAN/VPN outbound NICs
    // without sending any packets on the wire).
    const ROUTE_PROBES: [&str; 5] = [
        "192.168.1.1:5353",
        "10.0.0.1:5353",
        "172.16.0.1:5353",
        "224.0.0.251:5353",
        "1.1.1.1:80",
    ];
    for probe in ROUTE_PROBES {
        if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0")
            && sock.connect(probe).is_ok()
            && let Ok(SocketAddr::V4(v4)) = sock.local_addr()
        {
            let ip = *v4.ip();
            if !ip.is_loopback()
                && !ip.is_unspecified()
                && !ip.is_multicast()
                && !addrs.contains(&ip)
            {
                addrs.push(ip);
            }
        }
    }

    addrs.sort();
    addrs
}

/// Returns `true` when an mDNS `_remotepairing._tcp` service's `authTag` TXT value matches
/// the cached [`RpPairingFile`]'s 16-byte `alt_irk` via `SipHash-2-4`.
///
/// iOS 17+ omits UDID from `_remotepairing._tcp` TXT records and rotates ephemeral ports;
/// matching `authTag` against cached `alt_irk` allows unambiguous discovery even when the
/// target connects over a Tailscale CGNAT IP (`100.x.y.z`) that differs from the LAN `A` record.
pub fn mdns_service_matches_pairing(svc: &DiscoveredWifiService, rp: &RpPairingFile) -> bool {
    if svc.service_kind != WifiServiceKind::RemotePairing {
        return false;
    }
    let Some(alt_irk) = rp.alt_irk() else {
        return false;
    };
    let Some(auth_tag) = svc
        .auth_tag
        .as_deref()
        .or_else(|| {
            svc.txt.iter().find_map(|(k, v)| {
                if k.eq_ignore_ascii_case("authTag") {
                    v.as_deref()
                } else {
                    None
                }
            })
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };

    let mut id_candidates: Vec<String> = Vec::new();
    for (k, v) in &svc.txt {
        if (k.eq_ignore_ascii_case("identifier")
            || k.eq_ignore_ascii_case("serviceIdentifier")
            || k.eq_ignore_ascii_case("id"))
            && let Some(val) = v.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            id_candidates.push(val.to_owned());
        }
    }
    let rp_id = rp.identifier().trim();
    if !rp_id.is_empty() {
        id_candidates.push(rp_id.to_owned());
    }
    if let Some(label) = svc
        .instance_name
        .split('.')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        id_candidates.push(label.to_owned());
        let upper = label.to_ascii_uppercase();
        if upper != label {
            id_candidates.push(upper);
        }
    }
    if let Some(dev_id) = svc
        .device_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        id_candidates.push(dev_id.to_owned());
        let upper = dev_id.to_ascii_uppercase();
        if upper != dev_id {
            id_candidates.push(upper);
        }
    }

    id_candidates
        .iter()
        .any(|candidate| PeerDevice::validate_auth_tag(alt_irk, candidate, auth_tag))
}

/// Find the best matching `_remotepairing._tcp` service port from discovered mDNS services.
///
/// Priority:
/// 1. Exact IPv4/IPv6 address match against `target_ip`
/// 2. Cryptographic `authTag` + `alt_irk` match against cached `RpPairingFile`s (works for
///    iOS 17+ where UDID is omitted from TXT and across Tailscale/multi-homed interfaces)
/// 3. Exact `device_id` / UDID match against `udid_filter`
///
/// Returns `(port, matched_udid)`.
pub fn match_remote_pairing_service(
    services: &[DiscoveredWifiService],
    target_ip: Option<IpAddr>,
    udid_filter: Option<&str>,
    pairings: &[(String, RpPairingFile)],
) -> Option<(u16, Option<String>)> {
    if let Some(ip) = target_ip
        && let Some(svc) = services.iter().find(|svc| {
            svc.service_kind == WifiServiceKind::RemotePairing
                && svc.port.is_some_and(|p| p > 0)
                && (svc.ipv4_addrs.iter().any(|a| IpAddr::V4(*a) == ip)
                    || svc.ipv6_addrs.iter().any(|a| IpAddr::V6(*a) == ip))
        })
        && let Some(port) = svc.port
    {
        let matched_udid = pairings
            .iter()
            .find(|(_, rp)| mdns_service_matches_pairing(svc, rp))
            .map(|(u, _)| u.clone())
            .or_else(|| svc.device_id.clone());
        return Some((port, matched_udid));
    }

    // Cryptographic authTag match against cached RpPairingFile alt_irk
    for svc in services {
        if svc.service_kind != WifiServiceKind::RemotePairing {
            continue;
        }
        let Some(port) = svc.port.filter(|&p| p > 0) else {
            continue;
        };
        for (pair_udid, rp) in pairings {
            if let Some(want) = udid_filter
                && !pair_udid.eq_ignore_ascii_case(want)
            {
                continue;
            }
            if mdns_service_matches_pairing(svc, rp) {
                return Some((port, Some(pair_udid.clone())));
            }
        }
    }

    // Fallback: explicit UDID / device_id match in TXT or instance label
    if let Some(want_udid) = udid_filter
        && let Some(svc) = services.iter().find(|svc| {
            svc.service_kind == WifiServiceKind::RemotePairing
                && svc.port.is_some_and(|p| p > 0)
                && svc
                    .device_id
                    .as_deref()
                    .is_some_and(|id| id.eq_ignore_ascii_case(want_udid))
        })
        && let Some(port) = svc.port
    {
        return Some((port, Some(want_udid.to_owned())));
    }

    None
}

/// Actively probe for Apple Wi-Fi iOS devices (`_apple-mobdev2._tcp.local.` and
/// `_remotepairing._tcp.local.`) via pure-Rust UDP mDNS to `target_addr` (normally
/// `224.0.0.251:5353`), collecting and correlating responses until `timeout` elapses.
///
/// Always sets the RFC 6762 `QU` (unicast-response) bit when bound to an ephemeral port,
/// and for IPv4 multicast probes binds one ephemeral socket per active local IPv4 interface
/// so multi-NIC / Tailscale hosts egress mDNS queries onto every LAN interface.
pub async fn probe_ios_wifi_mdns_at(
    target_addr: SocketAddr,
    timeout: Duration,
) -> Vec<DiscoveredWifiService> {
    let budget = timeout.clamp(Duration::from_millis(50), Duration::from_secs(10));
    let mut sockets: Vec<tokio::net::UdpSocket> = Vec::new();

    if target_addr.ip() == IpAddr::V4(MDNS_MULTICAST_V4) {
        let ifaces = discover_local_ipv4_interfaces();
        // Bind one ephemeral UDP socket per active non-loopback IPv4 interface in pure safe Rust
        // so outbound mDNS queries egress from each LAN interface (preventing Tailscale/Docker
        // default routes from swallowing queries) and unicast QU replies return directly.
        for iface in &ifaces {
            if let Ok(sock) = tokio::net::UdpSocket::bind(SocketAddrV4::new(*iface, 0)).await {
                let _ = sock.join_multicast_v4(MDNS_MULTICAST_V4, *iface);
                sockets.push(sock);
            }
        }
        // Keep a wildcard socket joined on all interfaces + UNSPECIFIED as fallback.
        if let Ok(sock) = tokio::net::UdpSocket::bind("0.0.0.0:0").await {
            for iface in &ifaces {
                let _ = sock.join_multicast_v4(MDNS_MULTICAST_V4, *iface);
            }
            let _ = sock.join_multicast_v4(MDNS_MULTICAST_V4, Ipv4Addr::UNSPECIFIED);
            sockets.push(sock);
        }
    } else {
        let bind_addr = if target_addr.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        if let Ok(sock) = tokio::net::UdpSocket::bind(bind_addr).await {
            sockets.push(sock);
        }
    }

    if sockets.is_empty() {
        return Vec::new();
    }

    // RFC 6762 §5.4: ephemeral-port queriers MUST set the QU (unicast-response) bit so
    // responders reply directly to our ephemeral UDP port instead of multicast port 5353.
    let qu_query = build_ios_wifi_discovery_query(true);
    for sock in &sockets {
        let _ = sock.send_to(&qu_query, target_addr).await;
    }

    let deadline = tokio::time::Instant::now() + budget;
    let mut merged: BTreeMap<(WifiServiceKind, String), DiscoveredWifiService> = BTreeMap::new();
    let mut v4_by_host: BTreeMap<String, Vec<Ipv4Addr>> = BTreeMap::new();
    let mut v6_by_host: BTreeMap<String, Vec<Ipv6Addr>> = BTreeMap::new();

    if sockets.len() == 1 {
        let sock = &sockets[0];
        let mut buf = vec![0u8; 9000];
        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
                Ok(Ok((n, _peer))) => {
                    if let Ok(pkt) = parse_mdns_packet(&buf[..n]) {
                        ingest_mdns_packet(&pkt, &mut merged, &mut v4_by_host, &mut v6_by_host);
                    }
                }
                Ok(Err(_)) | Err(_) => break,
            }
        }
    } else {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(64);
        let mut handles = Vec::with_capacity(sockets.len());
        for sock in sockets {
            let tx_sock = tx.clone();
            handles.push(tokio::spawn(async move {
                let mut buf = vec![0u8; 9000];
                loop {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
                        Ok(Ok((n, _peer))) => {
                            if tx_sock.send(buf[..n].to_vec()).await.is_err() {
                                break;
                            }
                        }
                        Ok(Err(_)) | Err(_) => break,
                    }
                }
            }));
        }
        drop(tx);

        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            match tokio::time::timeout(rem, rx.recv()).await {
                Ok(Some(raw)) => {
                    if let Ok(pkt) = parse_mdns_packet(&raw) {
                        ingest_mdns_packet(&pkt, &mut merged, &mut v4_by_host, &mut v6_by_host);
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }
        for handle in handles {
            handle.abort();
        }
    }

    merged.into_values().collect()
}

/// Ingest one decoded mDNS packet into cross-packet service & address tables,
/// backfilling `A`/`AAAA` records that arrive in separate UDP datagrams (before
/// or after `PTR`/`SRV`/`TXT`) and evicting `TTL=0` goodbye records.
fn ingest_mdns_packet(
    pkt: &MdnsPacket,
    merged: &mut BTreeMap<(WifiServiceKind, String), DiscoveredWifiService>,
    v4_by_host: &mut BTreeMap<String, Vec<Ipv4Addr>>,
    v6_by_host: &mut BTreeMap<String, Vec<Ipv6Addr>>,
) {
    for rec in pkt.all_records() {
        let rec_name_norm = normalize_dns_name(&rec.name);
        if rec.ttl == 0 {
            match &rec.rdata {
                MdnsRdata::Ptr { target } => {
                    if let Some(kind) = WifiServiceKind::from_service_name(&rec_name_norm) {
                        merged.remove(&(kind, normalize_dns_name(target)));
                    }
                }
                MdnsRdata::Srv { .. } => {
                    if let Some(kind) = infer_service_kind_from_instance(&rec_name_norm) {
                        merged.remove(&(kind, rec_name_norm));
                    }
                }
                MdnsRdata::A { addr } => {
                    if let Some(list) = v4_by_host.get_mut(&rec_name_norm) {
                        list.retain(|a| a != addr);
                    }
                    for svc in merged.values_mut() {
                        if svc.host_target.as_deref() == Some(rec_name_norm.as_str()) {
                            svc.ipv4_addrs.retain(|a| a != addr);
                        }
                    }
                }
                MdnsRdata::Aaaa { addr } => {
                    if let Some(list) = v6_by_host.get_mut(&rec_name_norm) {
                        list.retain(|a| a != addr);
                    }
                    for svc in merged.values_mut() {
                        if svc.host_target.as_deref() == Some(rec_name_norm.as_str()) {
                            svc.ipv6_addrs.retain(|a| a != addr);
                        }
                    }
                }
                MdnsRdata::Txt { .. } | MdnsRdata::Unknown { .. } => {}
            }
            continue;
        }

        match &rec.rdata {
            MdnsRdata::A { addr } => {
                let list = v4_by_host.entry(rec_name_norm).or_default();
                if !list.contains(addr) {
                    list.push(*addr);
                }
            }
            MdnsRdata::Aaaa { addr } => {
                let list = v6_by_host.entry(rec_name_norm).or_default();
                if !list.contains(addr) {
                    list.push(*addr);
                }
            }
            _ => {}
        }
    }

    for svc in extract_ios_wifi_services(pkt) {
        merge_discovered_wifi_service(merged, svc);
    }

    // Backfill cross-packet A/AAAA addresses for every known service target.
    for svc in merged.values_mut() {
        let Some(host) = svc.host_target.as_deref() else {
            continue;
        };
        if let Some(v4s) = v4_by_host.get(host) {
            for addr in v4s {
                if !svc.ipv4_addrs.contains(addr) {
                    svc.ipv4_addrs.push(*addr);
                }
            }
        }
        if let Some(v6s) = v6_by_host.get(host) {
            for addr in v6s {
                if !svc.ipv6_addrs.contains(addr) {
                    svc.ipv6_addrs.push(*addr);
                }
            }
        }
    }
}

/// Actively probe for Apple Wi-Fi iOS devices on the LAN via IPv4 multicast mDNS
/// (`224.0.0.251:5353`).
pub async fn probe_ios_wifi_mdns(timeout: Duration) -> Vec<DiscoveredWifiService> {
    probe_ios_wifi_mdns_at(SocketAddr::from((MDNS_MULTICAST_V4, MDNS_PORT)), timeout).await
}

/// Per-device persistent lockdown heartbeat entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LockdownHeartbeatEntry {
    pub device_key: String,
    pub state: HeartbeatState,
    pub endpoint: Option<SocketAddr>,
    pub auth_tag: Option<String>,
    pub interval_ms: u64,
    pub missed_beats: u32,
    pub max_missed_beats: u32,
    pub last_marco_ms: Option<u64>,
    pub last_polo_ms: Option<u64>,
    pub total_beats: u64,
}

/// Persistent lockdown Marco/Polo heartbeat state tracker for Wi-Fi iOS devices.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LockdownHeartbeatTracker {
    pub entries: BTreeMap<String, LockdownHeartbeatEntry>,
}

impl LockdownHeartbeatTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or update a Wi-Fi device with its endpoint and optional `authTag`.
    pub fn register_device(
        &mut self,
        device_key: impl Into<String>,
        endpoint: Option<SocketAddr>,
        auth_tag: Option<String>,
        interval: Duration,
    ) -> &LockdownHeartbeatEntry {
        let key = device_key.into();
        let interval_ms = interval.as_millis().max(1000).min(u128::from(u64::MAX)) as u64;
        let entry = self
            .entries
            .entry(key.clone())
            .or_insert_with(|| LockdownHeartbeatEntry {
                device_key: key,
                state: HeartbeatState::Inactive,
                endpoint,
                auth_tag: auth_tag.clone(),
                interval_ms,
                missed_beats: 0,
                max_missed_beats: DEFAULT_MAX_MISSED_HEARTBEATS,
                last_marco_ms: None,
                last_polo_ms: None,
                total_beats: 0,
            });
        if endpoint.is_some() {
            entry.endpoint = endpoint;
        }
        if auth_tag.is_some() {
            entry.auth_tag = auth_tag;
        }
        entry.interval_ms = interval_ms;
        entry
    }

    /// Record an inbound `Marco` ping from the device and mark heartbeat `Running`.
    pub fn record_marco(
        &mut self,
        device_key: &str,
        now_ms: u64,
    ) -> Option<&LockdownHeartbeatEntry> {
        let entry = self.entries.get_mut(device_key)?;
        entry.state = HeartbeatState::Running;
        entry.last_marco_ms = Some(now_ms);
        entry.missed_beats = 0;
        Some(entry)
    }

    /// Record our outbound `Polo` reply acknowledged at `now_ms`.
    pub fn record_polo(
        &mut self,
        device_key: &str,
        now_ms: u64,
    ) -> Option<&LockdownHeartbeatEntry> {
        let entry = self.entries.get_mut(device_key)?;
        entry.state = HeartbeatState::Running;
        entry.last_polo_ms = Some(now_ms);
        entry.missed_beats = 0;
        entry.total_beats = entry.total_beats.saturating_add(1);
        Some(entry)
    }

    /// Record a `SleepyTime` lockdown notification from the device.
    pub fn record_sleepy_time(&mut self, device_key: &str) -> Option<&LockdownHeartbeatEntry> {
        let entry = self.entries.get_mut(device_key)?;
        entry.state = HeartbeatState::StoppedSleepyTime;
        Some(entry)
    }

    /// Record an unexpected EOF on the lockdown heartbeat socket.
    pub fn record_eof(&mut self, device_key: &str) -> Option<&LockdownHeartbeatEntry> {
        let entry = self.entries.get_mut(device_key)?;
        entry.state = HeartbeatState::StoppedEof;
        Some(entry)
    }

    /// Evaluate all running heartbeats at `now_ms`, advancing `missed_beats` and transitioning
    /// stale sessions to [`HeartbeatState::StoppedTimeout`]. Returns newly timed-out device keys.
    pub fn check_timeouts(&mut self, now_ms: u64) -> Vec<String> {
        let mut timed_out = Vec::new();
        for (key, entry) in &mut self.entries {
            if entry.state != HeartbeatState::Running {
                continue;
            }
            let last_seen = match (entry.last_marco_ms, entry.last_polo_ms) {
                (Some(a), Some(b)) => a.max(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => continue,
            };
            let elapsed = now_ms.saturating_sub(last_seen);
            let missed = (elapsed / entry.interval_ms.max(1)) as u32;
            entry.missed_beats = missed;
            if missed >= entry.max_missed_beats {
                entry.state = HeartbeatState::StoppedTimeout;
                timed_out.push(key.clone());
            }
        }
        timed_out
    }

    /// True if the device currently has an active, non-timed-out heartbeat.
    pub fn is_alive(&self, device_key: &str) -> bool {
        self.entries
            .get(device_key)
            .map(|e| e.state == HeartbeatState::Running)
            .unwrap_or(false)
    }

    /// Persist the heartbeat tracker state atomically as JSON.
    pub fn save_to_path(&self, path: &Path) -> ProtocolResult<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load persisted heartbeat state from JSON, returning an empty tracker if missing.
    pub fn load_from_path(path: &Path) -> ProtocolResult<Self> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let bytes = std::fs::read(path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Current wall-clock timestamp in milliseconds since UNIX epoch.
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0)
    }
}

fn encode_dns_name(name: &str, out: &mut Vec<u8>) -> ProtocolResult<()> {
    let trimmed = name.trim().trim_end_matches('.');
    if trimmed.is_empty() {
        return Err(ProtocolError::InvalidArgument("empty DNS name".to_string()));
    }
    for label in trimmed.split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid DNS label '{label}' in '{name}'"
            )));
        }
        out.push(label.len() as u8);
        out.extend_from_slice(label.as_bytes());
    }
    out.push(0);
    Ok(())
}

fn decode_dns_name(packet: &[u8], offset: &mut usize) -> ProtocolResult<String> {
    let mut labels = Vec::new();
    let mut cursor = *offset;
    let mut jumped = false;
    let mut jumps = 0usize;

    loop {
        if cursor >= packet.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated DNS name in mDNS packet".to_string(),
            ));
        }
        let len = packet[cursor];
        if len == 0 {
            if !jumped {
                *offset = cursor + 1;
            }
            break;
        }
        if (len & 0xC0) == 0xC0 {
            if cursor + 1 >= packet.len() {
                return Err(ProtocolError::InvalidArgument(
                    "truncated DNS compression pointer".to_string(),
                ));
            }
            let ptr = (((len & 0x3F) as usize) << 8) | (packet[cursor + 1] as usize);
            if ptr >= packet.len() {
                return Err(ProtocolError::InvalidArgument(
                    "DNS compression pointer out of bounds".to_string(),
                ));
            }
            jumps += 1;
            if jumps > MAX_COMPRESSION_JUMPS {
                return Err(ProtocolError::InvalidArgument(
                    "DNS compression pointer loop detected".to_string(),
                ));
            }
            if !jumped {
                *offset = cursor + 2;
                jumped = true;
            }
            cursor = ptr;
            continue;
        }
        if (len & 0xC0) != 0 {
            return Err(ProtocolError::InvalidArgument(format!(
                "unsupported DNS label length prefix 0x{len:02x}"
            )));
        }
        let label_len = len as usize;
        cursor += 1;
        if cursor + label_len > packet.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated DNS label bytes".to_string(),
            ));
        }
        let label = String::from_utf8_lossy(&packet[cursor..cursor + label_len]).to_string();
        labels.push(label);
        cursor += label_len;
        if !jumped {
            *offset = cursor;
        }
    }

    if labels.is_empty() {
        Ok(".".to_string())
    } else {
        Ok(format!("{}.", labels.join(".")))
    }
}

fn parse_record_section(
    packet: &[u8],
    offset: &mut usize,
    count: usize,
) -> ProtocolResult<Vec<MdnsRecord>> {
    let mut records = Vec::with_capacity(count.min(packet.len() / 12));
    for _ in 0..count {
        let name = decode_dns_name(packet, offset)?;
        if *offset + 10 > packet.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated mDNS resource record header".to_string(),
            ));
        }
        let rtype = u16::from_be_bytes([packet[*offset], packet[*offset + 1]]);
        let rclass = u16::from_be_bytes([packet[*offset + 2], packet[*offset + 3]]);
        let ttl = u32::from_be_bytes([
            packet[*offset + 4],
            packet[*offset + 5],
            packet[*offset + 6],
            packet[*offset + 7],
        ]);
        let rdlength = u16::from_be_bytes([packet[*offset + 8], packet[*offset + 9]]) as usize;
        *offset += 10;

        if *offset + rdlength > packet.len() {
            return Err(ProtocolError::InvalidArgument(
                "truncated mDNS resource record RDATA".to_string(),
            ));
        }
        let rdata_start = *offset;
        let rdata_end = rdata_start + rdlength;
        let rdata = match rtype {
            DNS_TYPE_PTR => {
                let mut r_off = rdata_start;
                let target = decode_dns_name(packet, &mut r_off)?;
                if r_off > rdata_end {
                    return Err(ProtocolError::InvalidArgument(
                        "PTR target name overruns RDATA length".to_string(),
                    ));
                }
                MdnsRdata::Ptr { target }
            }
            DNS_TYPE_SRV => {
                if rdlength < 6 {
                    return Err(ProtocolError::InvalidArgument(
                        "SRV record RDATA shorter than 6 bytes".to_string(),
                    ));
                }
                let priority = u16::from_be_bytes([packet[rdata_start], packet[rdata_start + 1]]);
                let weight = u16::from_be_bytes([packet[rdata_start + 2], packet[rdata_start + 3]]);
                let port = u16::from_be_bytes([packet[rdata_start + 4], packet[rdata_start + 5]]);
                let mut r_off = rdata_start + 6;
                let target = decode_dns_name(packet, &mut r_off)?;
                if r_off > rdata_end {
                    return Err(ProtocolError::InvalidArgument(
                        "SRV target name overruns RDATA length".to_string(),
                    ));
                }
                MdnsRdata::Srv {
                    priority,
                    weight,
                    port,
                    target,
                }
            }
            DNS_TYPE_TXT => {
                let entries = parse_txt_records(&packet[rdata_start..rdata_end])?;
                MdnsRdata::Txt { entries }
            }
            DNS_TYPE_A => {
                if rdlength != 4 {
                    return Err(ProtocolError::InvalidArgument(
                        "A record RDATA must be 4 bytes".to_string(),
                    ));
                }
                MdnsRdata::A {
                    addr: Ipv4Addr::new(
                        packet[rdata_start],
                        packet[rdata_start + 1],
                        packet[rdata_start + 2],
                        packet[rdata_start + 3],
                    ),
                }
            }
            DNS_TYPE_AAAA => {
                if rdlength != 16 {
                    return Err(ProtocolError::InvalidArgument(
                        "AAAA record RDATA must be 16 bytes".to_string(),
                    ));
                }
                let mut octets = [0u8; 16];
                octets.copy_from_slice(&packet[rdata_start..rdata_end]);
                MdnsRdata::Aaaa {
                    addr: Ipv6Addr::from(octets),
                }
            }
            _ => MdnsRdata::Unknown {
                rtype,
                data: packet[rdata_start..rdata_end].to_vec(),
            },
        };
        *offset = rdata_end;
        records.push(MdnsRecord {
            name,
            rtype,
            rclass,
            ttl,
            rdata,
        });
    }
    Ok(records)
}

fn normalize_dns_name(name: &str) -> String {
    let trimmed = name.trim().trim_end_matches('.').to_ascii_lowercase();
    format!("{trimmed}.")
}

fn infer_service_kind_from_instance(instance_norm: &str) -> Option<WifiServiceKind> {
    if instance_norm.ends_with(&normalize_dns_name(SERVICE_APPLE_MOBDEV2)) {
        Some(WifiServiceKind::AppleMobdev2)
    } else if instance_norm.ends_with(&normalize_dns_name(SERVICE_REMOTE_PAIRING)) {
        Some(WifiServiceKind::RemotePairing)
    } else {
        None
    }
}

fn extract_mac_from_instance(instance_norm: &str) -> Option<String> {
    let first_label = instance_norm.split('.').next()?;
    let candidate = first_label.split('@').next()?;
    let parts: Vec<&str> = candidate.split(':').collect();
    if parts.len() == 6
        && parts
            .iter()
            .all(|p| p.len() == 2 && p.chars().all(|c| c.is_ascii_hexdigit()))
    {
        Some(candidate.to_ascii_lowercase())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_rr(buf: &mut Vec<u8>, name: &str, rtype: u16, rclass: u16, ttl: u32, rdata: &[u8]) {
        encode_dns_name(name, buf).unwrap();
        buf.extend_from_slice(&rtype.to_be_bytes());
        buf.extend_from_slice(&rclass.to_be_bytes());
        buf.extend_from_slice(&ttl.to_be_bytes());
        buf.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
        buf.extend_from_slice(rdata);
    }

    #[test]
    fn builds_and_parses_ios_mdns_ptr_query() {
        let query = build_ios_wifi_discovery_query(true);
        let parsed = parse_mdns_packet(&query).unwrap();
        assert!(!parsed.is_response);
        assert_eq!(parsed.questions.len(), 2);
        assert_eq!(parsed.questions[0].0, SERVICE_APPLE_MOBDEV2);
        assert_eq!(parsed.questions[0].1, DNS_TYPE_PTR);
        assert_eq!(parsed.questions[1].0, SERVICE_REMOTE_PAIRING);
        assert_eq!(
            parsed.questions[1].2,
            DNS_CLASS_IN | DNS_CLASS_UNICAST_RESPONSE
        );
    }

    #[test]
    fn parses_mobdev2_and_remotepairing_response_with_authtag() {
        let mut pkt = Vec::new();
        // Header: response, 2 answers, 5 additionals
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&0x8400u16.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes()); // qd
        pkt.extend_from_slice(&2u16.to_be_bytes()); // an
        pkt.extend_from_slice(&0u16.to_be_bytes()); // ns
        pkt.extend_from_slice(&5u16.to_be_bytes()); // ar

        let mob_inst = "aa:bb:cc:dd:ee:ff@fe80::1._apple-mobdev2._tcp.local.";
        let rp_inst = "iphone16._remotepairing._tcp.local.";

        let mut ptr1 = Vec::new();
        encode_dns_name(mob_inst, &mut ptr1).unwrap();
        push_rr(
            &mut pkt,
            SERVICE_APPLE_MOBDEV2,
            DNS_TYPE_PTR,
            DNS_CLASS_IN,
            120,
            &ptr1,
        );

        let mut ptr2 = Vec::new();
        encode_dns_name(rp_inst, &mut ptr2).unwrap();
        push_rr(
            &mut pkt,
            SERVICE_REMOTE_PAIRING,
            DNS_TYPE_PTR,
            DNS_CLASS_IN,
            120,
            &ptr2,
        );

        // SRV for remotepairing
        let mut srv = Vec::new();
        srv.extend_from_slice(&0u16.to_be_bytes());
        srv.extend_from_slice(&0u16.to_be_bytes());
        srv.extend_from_slice(&49152u16.to_be_bytes());
        encode_dns_name("iphone16.local.", &mut srv).unwrap();
        push_rr(&mut pkt, rp_inst, DNS_TYPE_SRV, DNS_CLASS_IN, 120, &srv);

        // TXT with authTag
        let mut txt = Vec::new();
        for kv in [
            b"authTag=deadbeef01".as_slice(),
            b"id=00008140-00112233".as_slice(),
        ] {
            txt.push(kv.len() as u8);
            txt.extend_from_slice(kv);
        }
        push_rr(&mut pkt, rp_inst, DNS_TYPE_TXT, DNS_CLASS_IN, 120, &txt);

        // SRV for mobdev2
        let mut srv_mob = Vec::new();
        srv_mob.extend_from_slice(&0u16.to_be_bytes());
        srv_mob.extend_from_slice(&0u16.to_be_bytes());
        srv_mob.extend_from_slice(&62078u16.to_be_bytes());
        encode_dns_name("iphone16.local.", &mut srv_mob).unwrap();
        push_rr(
            &mut pkt,
            mob_inst,
            DNS_TYPE_SRV,
            DNS_CLASS_IN,
            120,
            &srv_mob,
        );

        // A + AAAA for host
        push_rr(
            &mut pkt,
            "iphone16.local.",
            DNS_TYPE_A,
            DNS_CLASS_IN,
            120,
            &[192, 168, 1, 42],
        );
        let v6: Ipv6Addr = "fe80::1".parse().unwrap();
        push_rr(
            &mut pkt,
            "iphone16.local.",
            DNS_TYPE_AAAA,
            DNS_CLASS_IN,
            120,
            &v6.octets(),
        );

        let parsed = parse_mdns_packet(&pkt).unwrap();
        assert!(parsed.is_response);
        let services = extract_ios_wifi_services(&parsed);
        assert_eq!(services.len(), 2);

        let rp = services
            .iter()
            .find(|s| s.service_kind == WifiServiceKind::RemotePairing)
            .unwrap();
        assert_eq!(rp.port, Some(49152));
        assert_eq!(rp.auth_tag.as_deref(), Some("deadbeef01"));
        assert_eq!(rp.device_id.as_deref(), Some("00008140-00112233"));
        assert_eq!(rp.ipv4_addrs, vec![Ipv4Addr::new(192, 168, 1, 42)]);
        assert_eq!(rp.ipv6_addrs, vec![v6]);

        let mob = services
            .iter()
            .find(|s| s.service_kind == WifiServiceKind::AppleMobdev2)
            .unwrap();
        assert_eq!(mob.port, Some(62078));
        assert_eq!(mob.mac_address.as_deref(), Some("aa:bb:cc:dd:ee:ff"));
    }

    #[test]
    fn rejects_compression_pointer_loop() {
        let mut pkt = vec![0u8; 16];
        pkt[5] = 1; // 1 question
        // Pointer at offset 12 pointing back to offset 12 (self-loop).
        pkt[12] = 0xC0;
        pkt[13] = 12;
        let err = parse_mdns_packet(&pkt).unwrap_err();
        assert!(matches!(err, ProtocolError::InvalidArgument(_)));
    }

    #[test]
    fn lockdown_heartbeat_tracker_transitions_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("heartbeats.json");

        let mut tracker = LockdownHeartbeatTracker::new();
        let addr: SocketAddr = "192.168.1.42:62078".parse().unwrap();
        tracker.register_device(
            "UDID-1",
            Some(addr),
            Some("tag123".to_string()),
            Duration::from_secs(15),
        );
        assert!(!tracker.is_alive("UDID-1"));

        tracker.record_marco("UDID-1", 10_000);
        tracker.record_polo("UDID-1", 10_050);
        assert!(tracker.is_alive("UDID-1"));

        // Still alive after 1 missed beat
        assert!(tracker.check_timeouts(26_000).is_empty());
        assert!(tracker.is_alive("UDID-1"));

        // Timed out after 3 missed beats (45s)
        let timed_out = tracker.check_timeouts(60_000);
        assert_eq!(timed_out, vec!["UDID-1".to_string()]);
        assert!(!tracker.is_alive("UDID-1"));
        assert_eq!(
            tracker.entries["UDID-1"].state,
            HeartbeatState::StoppedTimeout
        );

        tracker.save_to_path(&path).unwrap();
        let reloaded = LockdownHeartbeatTracker::load_from_path(&path).unwrap();
        assert_eq!(reloaded, tracker);
    }

    #[tokio::test]
    async fn probe_ios_wifi_mdns_at_discovers_local_udp_responder() {
        let responder = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let responder_addr = responder.local_addr().unwrap();

        let bg = tokio::spawn(async move {
            let mut buf = [0u8; 1500];
            if let Ok((len, peer)) = responder.recv_from(&mut buf).await {
                let query = parse_mdns_packet(&buf[..len]).unwrap();
                assert!(!query.is_response);
                assert!(!query.questions.is_empty());

                // Build a valid RemotePairing DNS-SD response packet
                let mut pkt = Vec::new();
                pkt.extend_from_slice(&0u16.to_be_bytes());
                pkt.extend_from_slice(&0x8400u16.to_be_bytes());
                pkt.extend_from_slice(&0u16.to_be_bytes());
                pkt.extend_from_slice(&1u16.to_be_bytes()); // 1 PTR answer
                pkt.extend_from_slice(&0u16.to_be_bytes());
                pkt.extend_from_slice(&3u16.to_be_bytes()); // SRV + TXT + A additionals

                let inst = "00008140-MDNSTEST._remotepairing._tcp.local";
                let host = "Test-iPhone.local";
                let mut ptr_rdata = Vec::new();
                encode_dns_name(inst, &mut ptr_rdata).unwrap();
                push_rr(
                    &mut pkt,
                    "_remotepairing._tcp.local",
                    DNS_TYPE_PTR,
                    DNS_CLASS_IN,
                    120,
                    &ptr_rdata,
                );
                let mut srv_rdata = Vec::new();
                srv_rdata.extend_from_slice(&0u16.to_be_bytes());
                srv_rdata.extend_from_slice(&0u16.to_be_bytes());
                srv_rdata.extend_from_slice(&49152u16.to_be_bytes());
                encode_dns_name(host, &mut srv_rdata).unwrap();
                push_rr(&mut pkt, inst, DNS_TYPE_SRV, DNS_CLASS_IN, 120, &srv_rdata);

                let mut txt_rdata = Vec::new();
                let kv = b"identifier=00008140-MDNSTEST";
                txt_rdata.push(kv.len() as u8);
                txt_rdata.extend_from_slice(kv);
                push_rr(&mut pkt, inst, DNS_TYPE_TXT, DNS_CLASS_IN, 120, &txt_rdata);

                push_rr(
                    &mut pkt,
                    host,
                    DNS_TYPE_A,
                    DNS_CLASS_IN,
                    120,
                    &Ipv4Addr::new(192, 168, 0, 77).octets(),
                );
                let _ = responder.send_to(&pkt, peer).await;
            }
        });

        let found = probe_ios_wifi_mdns_at(responder_addr, Duration::from_millis(300)).await;
        let _ = bg.await;
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].service_kind, WifiServiceKind::RemotePairing);
        assert_eq!(found[0].port, Some(49152));
        assert_eq!(
            found[0].device_id.as_deref().map(str::to_ascii_uppercase),
            Some("00008140-MDNSTEST".to_string())
        );
        assert_eq!(found[0].ipv4_addrs, vec![Ipv4Addr::new(192, 168, 0, 77)]);
    }

    #[tokio::test]
    async fn probe_ios_wifi_mdns_correlates_cross_packet_a_aaaa_in_both_orders() {
        let inst = "00008140-SPLIT._remotepairing._tcp.local";
        let host = "Split-iPhone.local";
        let v4 = Ipv4Addr::new(192, 168, 1, 55);
        let v6 = Ipv6Addr::new(0xfe80, 0, 0, 0, 0x1111, 0x2222, 0x3333, 0x4444);

        let build_service_pkt = || {
            let mut pkt = Vec::new();
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&0x8400u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&1u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&2u16.to_be_bytes());

            let mut ptr_rdata = Vec::new();
            encode_dns_name(inst, &mut ptr_rdata).unwrap();
            push_rr(
                &mut pkt,
                "_remotepairing._tcp.local",
                DNS_TYPE_PTR,
                DNS_CLASS_IN,
                120,
                &ptr_rdata,
            );

            let mut srv_rdata = Vec::new();
            srv_rdata.extend_from_slice(&0u16.to_be_bytes());
            srv_rdata.extend_from_slice(&0u16.to_be_bytes());
            srv_rdata.extend_from_slice(&49155u16.to_be_bytes());
            encode_dns_name(host, &mut srv_rdata).unwrap();
            push_rr(&mut pkt, inst, DNS_TYPE_SRV, DNS_CLASS_IN, 120, &srv_rdata);

            let mut txt_rdata = Vec::new();
            let kv = b"id=00008140-SPLIT";
            txt_rdata.push(kv.len() as u8);
            txt_rdata.extend_from_slice(kv);
            push_rr(&mut pkt, inst, DNS_TYPE_TXT, DNS_CLASS_IN, 120, &txt_rdata);
            pkt
        };

        let build_addr_pkt = || {
            let mut pkt = Vec::new();
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&0x8400u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&2u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());

            push_rr(&mut pkt, host, DNS_TYPE_A, DNS_CLASS_IN, 120, &v4.octets());
            push_rr(
                &mut pkt,
                host,
                DNS_TYPE_AAAA,
                DNS_CLASS_IN,
                120,
                &v6.octets(),
            );
            pkt
        };

        for reverse_order in [false, true] {
            let responder = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
            let responder_addr = responder.local_addr().unwrap();
            let svc_pkt = build_service_pkt();
            let addr_pkt = build_addr_pkt();

            let bg = tokio::spawn(async move {
                let mut buf = [0u8; 1500];
                if let Ok((_, peer)) = responder.recv_from(&mut buf).await {
                    if reverse_order {
                        let _ = responder.send_to(&addr_pkt, peer).await;
                        let _ = responder.send_to(&svc_pkt, peer).await;
                    } else {
                        let _ = responder.send_to(&svc_pkt, peer).await;
                        let _ = responder.send_to(&addr_pkt, peer).await;
                    }
                }
            });

            let found = probe_ios_wifi_mdns_at(responder_addr, Duration::from_millis(200)).await;
            let _ = bg.await;
            assert_eq!(found.len(), 1, "reverse_order={reverse_order}");
            assert_eq!(
                found[0].ipv4_addrs,
                vec![v4],
                "reverse_order={reverse_order}"
            );
            assert_eq!(
                found[0].ipv6_addrs,
                vec![v6],
                "reverse_order={reverse_order}"
            );
        }
    }

    #[test]
    fn mdns_caps_untrusted_section_counts_and_ignores_ttl_zero_goodbye() {
        // 12-byte packet claiming 65535 questions/answers/authorities/additionals must fail
        // quickly with InvalidArgument without attempting huge pre-allocations.
        let mut oom_probe = [0u8; 12];
        oom_probe[4..12].copy_from_slice(&[0xff; 8]);
        assert!(parse_mdns_packet(&oom_probe).is_err());

        // TTL=0 goodbye packet must be ignored by extract_ios_wifi_services and evict
        // an existing entry in ingest_mdns_packet.
        let inst = "00008140-BYE._remotepairing._tcp.local";
        let host = "Bye-iPhone.local";
        let make_pkt = |ttl: u32| {
            let mut pkt = Vec::new();
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&0x8400u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&2u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&0u16.to_be_bytes());

            let mut ptr_rdata = Vec::new();
            encode_dns_name(inst, &mut ptr_rdata).unwrap();
            push_rr(
                &mut pkt,
                "_remotepairing._tcp.local",
                DNS_TYPE_PTR,
                DNS_CLASS_IN,
                ttl,
                &ptr_rdata,
            );
            let mut srv_rdata = Vec::new();
            srv_rdata.extend_from_slice(&0u16.to_be_bytes());
            srv_rdata.extend_from_slice(&0u16.to_be_bytes());
            srv_rdata.extend_from_slice(&49152u16.to_be_bytes());
            encode_dns_name(host, &mut srv_rdata).unwrap();
            push_rr(&mut pkt, inst, DNS_TYPE_SRV, DNS_CLASS_IN, ttl, &srv_rdata);
            parse_mdns_packet(&pkt).unwrap()
        };

        let alive = make_pkt(120);
        let goodbye = make_pkt(0);
        assert_eq!(extract_ios_wifi_services(&alive).len(), 1);
        assert!(extract_ios_wifi_services(&goodbye).is_empty());

        let mut merged = BTreeMap::new();
        let mut v4 = BTreeMap::new();
        let mut v6 = BTreeMap::new();
        ingest_mdns_packet(&alive, &mut merged, &mut v4, &mut v6);
        assert_eq!(merged.len(), 1);
        ingest_mdns_packet(&goodbye, &mut merged, &mut v4, &mut v6);
        assert!(
            merged.is_empty(),
            "TTL=0 goodbye must evict the departed service"
        );
    }

    #[test]
    fn parses_multi_nic_local_ipv4s_from_linux_fib_trie_excluding_loopback() {
        let sample = "\
Local:
  +-- 127.0.0.0/8 2 0 2
     |-- 127.0.0.1
        /32 host LOCAL
  +-- 192.168.1.0/24 2 0 2
     |-- 192.168.1.42
        /32 host LOCAL
     |-- 192.168.1.255
        /32 link BROADCAST
  +-- 100.64.0.0/10 2 0 2
     |-- 100.101.2.9
        /32 host LOCAL
";
        let ips = parse_linux_fib_trie_local_ipv4s(sample);
        assert_eq!(
            ips,
            vec![
                Ipv4Addr::new(100, 101, 2, 9),
                Ipv4Addr::new(192, 168, 1, 42)
            ]
        );
    }

    #[test]
    fn matches_remotepairing_mdns_service_via_auth_tag_and_alt_irk() {
        use base64::Engine as _;

        // Vector from idevice::remote_pairing::peer_device tests
        let alt_irk = base64::engine::general_purpose::STANDARD
            .decode("Mgp6ZGPzXM2ku9br46vsiw==")
            .unwrap();
        let mut dict = plist::Dictionary::new();
        dict.insert("public_key".into(), plist::Value::Data(vec![1u8; 32]));
        dict.insert("private_key".into(), plist::Value::Data(vec![2u8; 32]));
        dict.insert("alt_irk".into(), plist::Value::Data(alt_irk));
        dict.insert(
            "identifier".into(),
            plist::Value::String("7A1A9344-4619-3121-9C30-9C38ECD5A746".into()),
        );
        let mut bytes = Vec::new();
        plist::to_writer_binary(&mut bytes, &plist::Value::Dictionary(dict)).unwrap();
        let rp = RpPairingFile::from_bytes(&bytes).unwrap();

        let mut txt = BTreeMap::new();
        txt.insert(
            "identifier".to_string(),
            Some("2BE6E510-0325-4365-923E-B14C6F57DB3A".to_string()),
        );
        txt.insert("authTag".to_string(), Some("kXjlTr2l".to_string()));

        // LAN IP differs from Tailscale IP (100.80.140.22) and UDID is absent from TXT
        let svc = DiscoveredWifiService {
            service_kind: WifiServiceKind::RemotePairing,
            instance_name: "opaque-instance._remotepairing._tcp.local".to_string(),
            host_target: Some("iphone.local".to_string()),
            port: Some(59761),
            ipv4_addrs: vec![Ipv4Addr::new(192, 168, 1, 88)],
            ipv6_addrs: Vec::new(),
            txt,
            auth_tag: Some("kXjlTr2l".to_string()),
            mac_address: None,
            device_id: Some("opaque-instance".to_string()),
        };

        assert!(mdns_service_matches_pairing(&svc, &rp));
        let matched = match_remote_pairing_service(
            &[svc],
            Some(IpAddr::V4(Ipv4Addr::new(100, 80, 140, 22))),
            Some("00008140-TARGET"),
            &[("00008140-TARGET".to_string(), rp)],
        );
        assert_eq!(matched, Some((59761, Some("00008140-TARGET".to_string()))));
    }
}
