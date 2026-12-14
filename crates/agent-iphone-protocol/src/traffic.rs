//! Live iOS `pcapd` packet capture (`com.apple.pcapd` / `com.apple.pcapd.shim.remote`),
//! `0600` `.pcap` writer, and pure-Rust L3/L4/L7 dissector (IPv4/IPv6, TCP/UDP, DNS QNAME,
//! TLS ClientHello SNI, and secret-redacted HTTP/1.x request/response summaries).

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::Path;
use std::time::{Duration, Instant};

use idevice::services::pcapd::{DevicePacket, PcapFileWriter, PcapdClient};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::error::ProtocolResult;

/// Lockdown service name for Apple `pcapd`.
pub const PCAPD_SERVICE: &str = "com.apple.pcapd";
/// RSD shim service name for Apple `pcapd` over CoreDevice tunnels.
pub const PCAPD_RSD_SERVICE: &str = "com.apple.pcapd.shim.remote";

/// Hard upper cap on packets collected in a single capture call.
pub const MAX_TRAFFIC_CAPTURE_PACKETS: usize = 50_000;

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "token",
    "key",
    "secret",
    "password",
    "passwd",
    "pwd",
    "auth",
    "code",
    "otp",
    "session",
    "sig",
    "signature",
    "jwt",
    "bearer",
    "cookie",
    "credential",
    "apikey",
    "api_key",
    "access_token",
    "refresh_token",
    "id_token",
];

/// Redacted HTTP/1.x request or response summary (never captures `Authorization`, `Cookie`,
/// or response/request bodies).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HttpPacketSummary {
    /// `"request"` or `"response"`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_redacted: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_line: Option<String>,
}

/// Dissected L3/L4/L7 summary for one captured `pcapd` packet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DissectedPacket {
    pub timestamp_secs: u32,
    pub timestamp_micros: u32,
    pub interface: String,
    pub pid: u32,
    pub process: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_process: Option<String>,
    pub ip_version: u8,
    pub src_ip: String,
    pub dst_ip: String,
    pub protocol: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dst_port: Option<u16>,
    pub payload_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dns_query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls_sni: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_summary: Option<HttpPacketSummary>,
}

/// Summary report returned by [`capture_pcapd_traffic`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrafficCaptureReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_source: Option<String>,
    pub packets_captured: usize,
    pub packets_filtered_out: usize,
    pub bytes_captured: u64,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcap_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dns_queries: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tls_snis: Vec<String>,
    #[serde(default)]
    pub packets: Vec<DissectedPacket>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub http_exchanges: Vec<crate::mitm_proxy::MitmHttpExchange>,
}

fn is_sensitive_query_param(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    SENSITIVE_QUERY_KEYS
        .iter()
        .any(|needle| lower == *needle || lower.contains(needle))
}

/// Redact sensitive query parameter values (`token`, `key`, `secret`, `password`, `auth`, `code`,
/// `otp`, `session`, etc.) in a URL or HTTP request path.
pub fn redact_sensitive_url_query(raw: &str) -> String {
    let (before_frag, frag) = match raw.split_once('#') {
        Some((b, f)) => (b, Some(f)),
        None => (raw, None),
    };
    let Some((path, query)) = before_frag.split_once('?') else {
        return raw.to_owned();
    };
    let mut redacted_pairs = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            redacted_pairs.push(String::new());
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            if is_sensitive_query_param(k) {
                redacted_pairs.push(format!("{k}=[REDACTED]"));
            } else {
                redacted_pairs.push(format!("{k}={v}"));
            }
        } else {
            redacted_pairs.push(pair.to_owned());
        }
    }
    let mut out = format!("{path}?{}", redacted_pairs.join("&"));
    if let Some(f) = frag {
        out.push('#');
        out.push_str(f);
    }
    out
}

/// Extract the first DNS question QNAME from a raw DNS message payload (UDP or TCP-framed).
pub fn parse_dns_qname(payload: &[u8], is_tcp: bool) -> Option<String> {
    let dns = if is_tcp {
        if payload.len() < 14 {
            return None;
        }
        let msg_len = u16::from_be_bytes([payload[0], payload[1]]) as usize;
        let body = &payload[2..];
        if msg_len == 0 || body.len() < 12 {
            return None;
        }
        &body[..msg_len.min(body.len())]
    } else {
        if payload.len() < 12 {
            return None;
        }
        payload
    };

    let qdcount = u16::from_be_bytes([dns[4], dns[5]]);
    if qdcount == 0 {
        return None;
    }

    let mut pos = 12usize;
    let mut labels = Vec::new();
    for _ in 0..64 {
        if pos >= dns.len() {
            return None;
        }
        let len = dns[pos] as usize;
        if len == 0 {
            break;
        }
        // Reject DNS compression pointers or invalid label lengths in QNAME.
        if (len & 0xC0) != 0 || len > 63 || pos + 1 + len > dns.len() {
            return None;
        }
        let label = std::str::from_utf8(&dns[pos + 1..pos + 1 + len]).ok()?;
        labels.push(label);
        pos += 1 + len;
    }
    if labels.is_empty() {
        return None;
    }
    Some(labels.join("."))
}

/// Extract the Server Name Indication (SNI) hostname from a TLS ClientHello TCP payload.
pub fn parse_tls_client_hello_sni(payload: &[u8]) -> Option<String> {
    // TLS record header: ContentType (1) + Version (2) + Length (2)
    if payload.len() < 5 || payload[0] != 0x16 || payload[1] != 0x03 {
        return None;
    }
    let record_len = u16::from_be_bytes([payload[3], payload[4]]) as usize;
    let record_end = (5 + record_len).min(payload.len());
    let hs = &payload[5..record_end];
    // Handshake header: HandshakeType (1) + Length (3)
    if hs.len() < 4 || hs[0] != 0x01 {
        return None;
    }
    let hs_len = ((hs[1] as usize) << 16) | ((hs[2] as usize) << 8) | (hs[3] as usize);
    let body = &hs[4..(4 + hs_len).min(hs.len())];

    // ClientHello: version (2) + random (32) + session_id_len (1)
    let mut pos = 2 + 32;
    if pos >= body.len() {
        return None;
    }
    let session_id_len = body[pos] as usize;
    pos += 1 + session_id_len;
    if pos + 2 > body.len() {
        return None;
    }
    let cipher_suites_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
    pos += 2 + cipher_suites_len;
    if pos >= body.len() {
        return None;
    }
    let comp_methods_len = body[pos] as usize;
    pos += 1 + comp_methods_len;
    if pos + 2 > body.len() {
        return None;
    }
    let exts_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
    pos += 2;
    let exts_end = (pos + exts_len).min(body.len());

    while pos + 4 <= exts_end {
        let ext_type = u16::from_be_bytes([body[pos], body[pos + 1]]);
        let ext_len = u16::from_be_bytes([body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        if pos + ext_len > exts_end {
            break;
        }
        if ext_type == 0x0000 {
            let ext = &body[pos..pos + ext_len];
            if ext.len() < 2 {
                return None;
            }
            let list_len = u16::from_be_bytes([ext[0], ext[1]]) as usize;
            let list_end = (2 + list_len).min(ext.len());
            let mut epos = 2usize;
            while epos + 3 <= list_end {
                let name_type = ext[epos];
                let name_len = u16::from_be_bytes([ext[epos + 1], ext[epos + 2]]) as usize;
                epos += 3;
                if epos + name_len > list_end {
                    break;
                }
                if name_type == 0x00 {
                    let sni = std::str::from_utf8(&ext[epos..epos + name_len]).ok()?;
                    let trimmed = sni.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_owned());
                    }
                }
                epos += name_len;
            }
        }
        pos += ext_len;
    }
    None
}

/// Parse a cleartext HTTP/1.x request or response header summary from a TCP payload,
/// redacting sensitive query params and never reading `Authorization` or `Cookie` values.
pub fn parse_http1_summary(payload: &[u8]) -> Option<HttpPacketSummary> {
    if payload.len() < 12 {
        return None;
    }
    // Limit header inspection to first 4 KiB to avoid scanning binary bodies.
    let head_bytes = &payload[..payload.len().min(4096)];
    let head_end = head_bytes
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .or_else(|| head_bytes.windows(2).position(|w| w == b"\n\n"))
        .unwrap_or(head_bytes.len());
    let text = std::str::from_utf8(&head_bytes[..head_end]).ok()?;
    let mut lines = text.lines();
    let first_line = lines.next()?.trim_end_matches('\r');

    const METHODS: &[&str] = &["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"];
    if let Some((method, rest)) = first_line.split_once(' ') {
        if METHODS.contains(&method) {
            let (raw_path, version) = rest.split_once(' ')?;
            if !version.starts_with("HTTP/1.") {
                return None;
            }
            let mut host = None;
            for line in lines {
                let clean = line.trim_end_matches('\r');
                if let Some((k, v)) = clean.split_once(':') {
                    // Explicitly extract ONLY `Host`; never expose Authorization/Cookie headers.
                    if k.trim().eq_ignore_ascii_case("host") {
                        let h = v.trim();
                        if !h.is_empty() {
                            host = Some(h.to_owned());
                        }
                        break;
                    }
                }
            }
            return Some(HttpPacketSummary {
                kind: "request".to_owned(),
                method: Some(method.to_owned()),
                path_redacted: Some(redact_sensitive_url_query(raw_path)),
                host,
                status_code: None,
                status_line: None,
            });
        }
    }

    if first_line.starts_with("HTTP/1.0 ") || first_line.starts_with("HTTP/1.1 ") {
        let mut parts = first_line.split_whitespace();
        let _ver = parts.next()?;
        let code_str = parts.next()?;
        let status_code = code_str.parse::<u16>().ok()?;
        return Some(HttpPacketSummary {
            kind: "response".to_owned(),
            method: None,
            path_redacted: None,
            host: None,
            status_code: Some(status_code),
            status_line: Some(first_line.to_owned()),
        });
    }

    None
}

fn strip_ethernet_to_ip(data: &[u8]) -> Option<&[u8]> {
    if data.len() >= 14 {
        let ethertype = u16::from_be_bytes([data[12], data[13]]);
        match ethertype {
            0x0800 | 0x86DD => return Some(&data[14..]),
            0x8100 if data.len() >= 18 => {
                let inner = u16::from_be_bytes([data[16], data[17]]);
                if inner == 0x0800 || inner == 0x86DD {
                    return Some(&data[18..]);
                }
            }
            _ => {}
        }
    }
    // Fallback for raw IP frames that were not wrapped with an Ethernet header.
    if data.len() >= 20 {
        let ver = data[0] >> 4;
        if ver == 4 || ver == 6 {
            return Some(data);
        }
    }
    None
}

/// Dissect a `pcapd` [`DevicePacket`] into L3/L4/L7 metadata (IPv4/IPv6, TCP/UDP, DNS QNAME,
/// TLS ClientHello SNI, and redacted cleartext HTTP/1.x summary).
pub fn dissect_device_packet(packet: &DevicePacket) -> Option<DissectedPacket> {
    let ip_bytes = strip_ethernet_to_ip(&packet.data)?;
    if ip_bytes.is_empty() {
        return None;
    }

    let version = ip_bytes[0] >> 4;
    let (src_ip, dst_ip, l4_proto, l4_bytes) = match version {
        4 => {
            if ip_bytes.len() < 20 {
                return None;
            }
            let ihl = ((ip_bytes[0] & 0x0F) as usize) * 4;
            if ihl < 20 || ihl > ip_bytes.len() {
                return None;
            }
            let total_len = u16::from_be_bytes([ip_bytes[2], ip_bytes[3]]) as usize;
            let end = if total_len >= ihl {
                total_len.min(ip_bytes.len())
            } else {
                ip_bytes.len()
            };
            let proto = ip_bytes[9];
            let src = Ipv4Addr::new(ip_bytes[12], ip_bytes[13], ip_bytes[14], ip_bytes[15]);
            let dst = Ipv4Addr::new(ip_bytes[16], ip_bytes[17], ip_bytes[18], ip_bytes[19]);
            (src.to_string(), dst.to_string(), proto, &ip_bytes[ihl..end])
        }
        6 => {
            if ip_bytes.len() < 40 {
                return None;
            }
            let payload_len = u16::from_be_bytes([ip_bytes[4], ip_bytes[5]]) as usize;
            let next_hdr = ip_bytes[6];
            let mut src_arr = [0u8; 16];
            let mut dst_arr = [0u8; 16];
            src_arr.copy_from_slice(&ip_bytes[8..24]);
            dst_arr.copy_from_slice(&ip_bytes[24..40]);
            let end = (40 + payload_len).min(ip_bytes.len());
            (
                Ipv6Addr::from(src_arr).to_string(),
                Ipv6Addr::from(dst_arr).to_string(),
                next_hdr,
                &ip_bytes[40..end],
            )
        }
        _ => return None,
    };

    let (protocol, src_port, dst_port, l7_payload, is_tcp) = match l4_proto {
        6 => {
            if l4_bytes.len() < 20 {
                ("tcp".to_owned(), None, None, &[][..], true)
            } else {
                let sp = u16::from_be_bytes([l4_bytes[0], l4_bytes[1]]);
                let dp = u16::from_be_bytes([l4_bytes[2], l4_bytes[3]]);
                let data_off = ((l4_bytes[12] >> 4) as usize) * 4;
                let payload = if data_off >= 20 && data_off <= l4_bytes.len() {
                    &l4_bytes[data_off..]
                } else {
                    &[]
                };
                ("tcp".to_owned(), Some(sp), Some(dp), payload, true)
            }
        }
        17 => {
            if l4_bytes.len() < 8 {
                ("udp".to_owned(), None, None, &[][..], false)
            } else {
                let sp = u16::from_be_bytes([l4_bytes[0], l4_bytes[1]]);
                let dp = u16::from_be_bytes([l4_bytes[2], l4_bytes[3]]);
                let udp_len = u16::from_be_bytes([l4_bytes[4], l4_bytes[5]]) as usize;
                let end = if udp_len >= 8 {
                    udp_len.min(l4_bytes.len())
                } else {
                    l4_bytes.len()
                };
                (
                    "udp".to_owned(),
                    Some(sp),
                    Some(dp),
                    &l4_bytes[8..end],
                    false,
                )
            }
        }
        1 => ("icmp".to_owned(), None, None, l4_bytes, false),
        58 => ("icmpv6".to_owned(), None, None, l4_bytes, false),
        other => (format!("ipproto_{other}"), None, None, l4_bytes, false),
    };

    let dns_query = if src_port == Some(53) || dst_port == Some(53) {
        parse_dns_qname(l7_payload, is_tcp)
    } else {
        None
    };
    let tls_sni = if is_tcp && !l7_payload.is_empty() {
        parse_tls_client_hello_sni(l7_payload)
    } else {
        None
    };
    let http_summary = if is_tcp && tls_sni.is_none() && !l7_payload.is_empty() {
        parse_http1_summary(l7_payload)
    } else {
        None
    };

    let effective_process = if !packet.ecomm.is_empty() && packet.ecomm != packet.comm {
        Some(packet.ecomm.clone())
    } else {
        None
    };

    Some(DissectedPacket {
        timestamp_secs: packet.seconds,
        timestamp_micros: packet.microseconds,
        interface: packet.interface_name.clone(),
        pid: packet.pid,
        process: packet.comm.clone(),
        effective_process,
        ip_version: version,
        src_ip,
        dst_ip,
        protocol,
        src_port,
        dst_port,
        payload_len: l7_payload.len(),
        dns_query,
        tls_sni,
        http_summary,
    })
}

/// Write a slice of `DevicePacket`s to an owner-only `0600` `.pcap` file using
/// [`idevice::services::pcapd::PcapFileWriter`].
pub async fn write_packets_to_pcap_0600(
    path: &Path,
    packets: &[DevicePacket],
) -> ProtocolResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = open_owner_only_file(path).await?;
    {
        let mut writer = PcapFileWriter::new(&mut file).await?;
        for pkt in packets {
            writer.write_packet(pkt).await?;
        }
    }
    file.flush().await?;
    Ok(())
}

async fn open_owner_only_file(path: &Path) -> std::io::Result<tokio::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .await?;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .await
    }
}

fn matches_process_filter(packet: &DevicePacket, filter_lower: Option<&str>) -> bool {
    let Some(needle) = filter_lower else {
        return true;
    };
    packet.comm.to_ascii_lowercase().contains(needle)
        || packet.ecomm.to_ascii_lowercase().contains(needle)
}

/// Capture live packets from an active [`PcapdClient`] for up to `duration` or `max_packets`,
/// optionally filtering by process name and writing matched packets to an owner-only `0600` `.pcap`.
pub async fn capture_pcapd_traffic(
    client: &mut PcapdClient,
    duration: Duration,
    max_packets: usize,
    pcap_path: Option<&Path>,
    process_filter: Option<&str>,
) -> ProtocolResult<TrafficCaptureReport> {
    let bounded_max = max_packets.clamp(1, MAX_TRAFFIC_CAPTURE_PACKETS);
    let bounded_duration = duration.clamp(Duration::from_millis(100), Duration::from_secs(300));
    let filter_lower = process_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let mut pcap_file = if let Some(path) = pcap_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Some(open_owner_only_file(path).await?)
    } else {
        None
    };

    let started = Instant::now();
    let deadline = tokio::time::Instant::now() + bounded_duration;

    let mut packets = Vec::new();
    let mut dns_set = BTreeSet::new();
    let mut sni_set = BTreeSet::new();
    let mut packets_captured = 0usize;
    let mut packets_filtered_out = 0usize;
    let mut bytes_captured = 0u64;

    {
        let mut pcap_writer = match pcap_file.as_mut() {
            Some(file) => Some(PcapFileWriter::new(file).await?),
            None => None,
        };

        while packets_captured < bounded_max {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let rem = deadline.saturating_duration_since(now);
            match tokio::time::timeout(rem, client.next_packet()).await {
                Ok(Ok(pkt)) => {
                    if !matches_process_filter(&pkt, filter_lower.as_deref()) {
                        packets_filtered_out += 1;
                        continue;
                    }
                    packets_captured += 1;
                    bytes_captured = bytes_captured.saturating_add(pkt.data.len() as u64);
                    if let Some(ref mut writer) = pcap_writer {
                        writer.write_packet(&pkt).await?;
                    }
                    if let Some(dissected) = dissect_device_packet(&pkt) {
                        if let Some(ref q) = dissected.dns_query {
                            dns_set.insert(q.clone());
                        }
                        if let Some(ref sni) = dissected.tls_sni {
                            sni_set.insert(sni.clone());
                        }
                        packets.push(dissected);
                    }
                }
                Ok(Err(_)) | Err(_) => break,
            }
        }
    }

    if let Some(ref mut file) = pcap_file {
        file.flush().await?;
    }

    Ok(TrafficCaptureReport {
        capture_source: Some("pcapd".to_owned()),
        packets_captured,
        packets_filtered_out,
        bytes_captured,
        duration_ms: started.elapsed().as_millis() as u64,
        pcap_path: pcap_path.map(|p| p.display().to_string()),
        dns_queries: dns_set.into_iter().collect(),
        tls_snis: sni_set.into_iter().collect(),
        packets,
        http_exchanges: Vec::new(),
    })
}

/// Returns `true` when an `idevice` / protocol error indicates a terminal stream EOF or closed
/// connection rather than a transient single-event decode failure.
fn is_dvt_stream_terminal_err(err_msg: &str) -> bool {
    let lower = err_msg.to_ascii_lowercase();
    lower.contains("eof")
        || lower.contains("unexpectedeof")
        || lower.contains("broken pipe")
        || lower.contains("connection reset")
        || lower.contains("connection aborted")
        || lower.contains("closed")
}

/// Resolve a process name for a DVT `ConnectionDetection` PID from the `pid_names` map
/// (falling back to `"pid:<N>"` when absent) and check against an optional case-insensitive filter.
pub fn resolve_dvt_process_name(
    pid: u32,
    pid_names: &std::collections::HashMap<u32, String>,
) -> String {
    pid_names
        .get(&pid)
        .filter(|s| !s.trim().is_empty())
        .cloned()
        .unwrap_or_else(|| format!("pid:{pid}"))
}

/// Returns `true` if `proc_name` or `pid:<pid>` matches the optional lowercased `filter_lower`.
pub fn dvt_process_matches_filter(pid: u32, proc_name: &str, filter_lower: Option<&str>) -> bool {
    let Some(needle) = filter_lower else {
        return true;
    };
    proc_name.to_ascii_lowercase().contains(needle) || format!("pid:{pid}").contains(needle)
}

/// Fallback live socket/connection traffic capture via DVT Instruments
/// `com.apple.instruments.server.services.networking` (`NetworkMonitorClient`)
/// when untethered Wi-Fi CoreDevice blocks `com.apple.pcapd.shim.remote` with `ServiceProhibited`.
pub async fn capture_dvt_network_traffic<R: idevice::ReadWrite>(
    remote: &mut idevice::dvt::remote_server::RemoteServerClient<R>,
    duration: Duration,
    max_packets: usize,
    process_filter: Option<&str>,
    pid_names: &std::collections::HashMap<u32, String>,
) -> ProtocolResult<TrafficCaptureReport> {
    use idevice::dvt::network_monitor::{NetworkEvent, NetworkMonitorClient};
    use std::collections::HashMap;

    let started = Instant::now();
    let cap_limit = max_packets.clamp(1, MAX_TRAFFIC_CAPTURE_PACKETS);
    let filter_lower = process_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let mut mon = NetworkMonitorClient::new(remote).await?;
    mon.start_monitoring().await?;

    let mut iface_names: HashMap<u32, String> = HashMap::new();
    let mut packets = Vec::new();
    let mut packets_captured = 0usize;
    let mut packets_filtered_out = 0usize;
    let mut bytes_captured = 0u64;
    let mut consecutive_decode_errors = 0usize;
    const MAX_CONSECUTIVE_DECODE_ERRORS: usize = 16;
    let deadline = Instant::now() + duration;

    while packets_captured < cap_limit {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let rem = deadline.saturating_duration_since(now);
        match tokio::time::timeout(rem, mon.next_event()).await {
            Ok(Ok(NetworkEvent::InterfaceDetection(ev))) => {
                consecutive_decode_errors = 0;
                iface_names.insert(ev.interface_index, ev.name);
            }
            Ok(Ok(NetworkEvent::ConnectionDetection(conn))) => {
                consecutive_decode_errors = 0;
                let proc_name = resolve_dvt_process_name(conn.pid, pid_names);
                if !dvt_process_matches_filter(conn.pid, &proc_name, filter_lower.as_deref()) {
                    packets_filtered_out += 1;
                    continue;
                }
                let iface = iface_names
                    .get(&conn.interface_index)
                    .cloned()
                    .unwrap_or_else(|| format!("if{}", conn.interface_index));
                let (ip_ver, src_ip, src_port) = match conn.local_address {
                    Some(sa) => (
                        if sa.addr.contains(':') { 6 } else { 4 },
                        sa.addr,
                        Some(sa.port),
                    ),
                    None => (4, "0.0.0.0".to_owned(), None),
                };
                let (dst_ip, dst_port) = match conn.remote_address {
                    Some(sa) => (sa.addr, Some(sa.port)),
                    None => ("0.0.0.0".to_owned(), None),
                };
                let now_epoch = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                packets_captured += 1;
                packets.push(DissectedPacket {
                    timestamp_secs: now_epoch.as_secs() as u32,
                    timestamp_micros: now_epoch.subsec_micros(),
                    interface: iface,
                    pid: conn.pid,
                    process: proc_name,
                    effective_process: None,
                    ip_version: ip_ver,
                    src_ip,
                    dst_ip,
                    protocol: if conn.kind == 2 {
                        "udp".into()
                    } else {
                        "tcp".into()
                    },
                    src_port,
                    dst_port,
                    payload_len: 0,
                    dns_query: None,
                    tls_sni: None,
                    http_summary: None,
                });
            }
            Ok(Ok(NetworkEvent::ConnectionUpdate(upd))) => {
                consecutive_decode_errors = 0;
                bytes_captured = bytes_captured
                    .saturating_add(upd.rx_bytes)
                    .saturating_add(upd.tx_bytes);
            }
            Ok(Ok(NetworkEvent::Unknown(_))) => {
                consecutive_decode_errors = 0;
            }
            Ok(Err(ev_err)) => {
                let msg = ev_err.to_string();
                if is_dvt_stream_terminal_err(&msg) {
                    break;
                }
                consecutive_decode_errors += 1;
                if consecutive_decode_errors >= MAX_CONSECUTIVE_DECODE_ERRORS {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let _ = tokio::time::timeout(Duration::from_millis(400), mon.stop_monitoring()).await;

    Ok(TrafficCaptureReport {
        capture_source: Some("dvt_network_monitor".to_owned()),
        packets_captured,
        packets_filtered_out,
        bytes_captured,
        duration_ms: started.elapsed().as_millis() as u64,
        pcap_path: None,
        dns_queries: Vec::new(),
        tls_snis: Vec::new(),
        packets,
        http_exchanges: Vec::new(),
    })
}

/// Build a unified [`TrafficCaptureReport`] from L7 [`crate::mitm_proxy::MitmHttpExchange`] records
/// captured by [`crate::mitm_proxy::MitmTrafficProxy`].
pub fn report_from_mitm_exchanges(
    exchanges: Vec<crate::mitm_proxy::MitmHttpExchange>,
    duration_ms: u64,
) -> TrafficCaptureReport {
    let mut sni_set = BTreeSet::new();
    let mut bytes_captured = 0u64;
    let mut packets = Vec::with_capacity(exchanges.len());

    for ex in &exchanges {
        if ex.scheme.eq_ignore_ascii_case("https") && !ex.host.is_empty() {
            sni_set.insert(ex.host.clone());
        }
        let total = ex.request_bytes.saturating_add(ex.response_bytes);
        bytes_captured = bytes_captured.saturating_add(total);

        let ts_secs = (ex.timestamp_epoch_ms / 1_000) as u32;
        let ts_micros = ((ex.timestamp_epoch_ms % 1_000) * 1_000) as u32;
        packets.push(DissectedPacket {
            timestamp_secs: ts_secs,
            timestamp_micros: ts_micros,
            interface: "mitm".to_owned(),
            pid: 0,
            process: "mitm_proxy".to_owned(),
            effective_process: None,
            ip_version: if ex.host.contains(':') { 6 } else { 4 },
            src_ip: "device".to_owned(),
            dst_ip: ex.host.clone(),
            protocol: "tcp".to_owned(),
            src_port: None,
            dst_port: Some(ex.port),
            payload_len: usize::try_from(total).unwrap_or(usize::MAX),
            dns_query: None,
            tls_sni: if ex.scheme.eq_ignore_ascii_case("https") {
                Some(ex.host.clone())
            } else {
                None
            },
            http_summary: if ex.decrypted {
                Some(HttpPacketSummary {
                    kind: "request".to_owned(),
                    method: Some(ex.method.clone()),
                    path_redacted: Some(ex.path_redacted.clone()),
                    host: Some(ex.host.clone()),
                    status_code: ex.status_code,
                    status_line: ex.status_code.map(|c| format!("HTTP/1.1 {c}")),
                })
            } else {
                None
            },
        });
    }

    TrafficCaptureReport {
        capture_source: Some("mitm_proxy".to_owned()),
        packets_captured: exchanges.len(),
        packets_filtered_out: 0,
        bytes_captured,
        duration_ms,
        pcap_path: None,
        dns_queries: Vec::new(),
        tls_snis: sni_set.into_iter().collect(),
        packets,
        http_exchanges: exchanges,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_eth_ipv4_tcp(
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) -> DevicePacket {
        let mut data = Vec::new();
        // Fake Ethernet header (14 bytes, EtherType 0x0800 IPv4)
        data.extend_from_slice(&[
            0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0x08, 0x00,
        ]);
        let total_len = (20 + 20 + payload.len()) as u16;
        // IPv4 header (20 bytes)
        data.push(0x45);
        data.push(0x00);
        data.extend_from_slice(&total_len.to_be_bytes());
        data.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // ID, flags/frag
        data.push(64); // TTL
        data.push(6); // TCP
        data.extend_from_slice(&[0x00, 0x00]); // checksum
        data.extend_from_slice(&src_ip);
        data.extend_from_slice(&dst_ip);
        // TCP header (20 bytes)
        data.extend_from_slice(&src_port.to_be_bytes());
        data.extend_from_slice(&dst_port.to_be_bytes());
        data.extend_from_slice(&[0u8; 8]); // seq + ack
        data.push(0x50); // data offset = 5 (20 bytes)
        data.push(0x18); // PSH+ACK
        data.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00]);
        data.extend_from_slice(payload);

        DevicePacket {
            header_length: 108,
            header_version: 2,
            packet_length: data.len() as u32,
            interface_type: 1,
            unit: 0,
            io: 1,
            protocol_family: 2,
            frame_pre_length: 14,
            frame_post_length: 0,
            interface_name: "en0".into(),
            pid: 4242,
            comm: "Safari".into(),
            svc: 0,
            epid: 4242,
            ecomm: "Safari".into(),
            seconds: 1_700_000_000,
            microseconds: 123_456,
            data,
        }
    }

    fn build_eth_ipv4_udp(
        src_ip: [u8; 4],
        dst_ip: [u8; 4],
        src_port: u16,
        dst_port: u16,
        payload: &[u8],
    ) -> DevicePacket {
        let mut data = Vec::new();
        data.extend_from_slice(&[
            0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0xBE, 0xEF, 0x08, 0x00,
        ]);
        let udp_len = (8 + payload.len()) as u16;
        let total_len = 20 + udp_len;
        data.push(0x45);
        data.push(0x00);
        data.extend_from_slice(&total_len.to_be_bytes());
        data.extend_from_slice(&[0x00, 0x02, 0x00, 0x00]);
        data.push(64);
        data.push(17); // UDP
        data.extend_from_slice(&[0x00, 0x00]);
        data.extend_from_slice(&src_ip);
        data.extend_from_slice(&dst_ip);
        data.extend_from_slice(&src_port.to_be_bytes());
        data.extend_from_slice(&dst_port.to_be_bytes());
        data.extend_from_slice(&udp_len.to_be_bytes());
        data.extend_from_slice(&[0x00, 0x00]);
        data.extend_from_slice(payload);

        DevicePacket {
            header_length: 108,
            header_version: 2,
            packet_length: data.len() as u32,
            interface_type: 1,
            unit: 0,
            io: 1,
            protocol_family: 2,
            frame_pre_length: 14,
            frame_post_length: 0,
            interface_name: "en0".into(),
            pid: 100,
            comm: "mDNSResponder".into(),
            svc: 0,
            epid: 100,
            ecomm: "mDNSResponder".into(),
            seconds: 1_700_000_001,
            microseconds: 500,
            data,
        }
    }

    #[test]
    fn dissects_http_request_and_redacts_sensitive_query_and_headers() {
        let http = concat!(
            "GET /api/v1/login?user=alice&token=supersecret123&otp=999888&api_key=abc&page=2 HTTP/1.1\r\n",
            "Host: api.example.com\r\n",
            "Authorization: Bearer top-secret-jwt\r\n",
            "Cookie: sid=my-private-cookie\r\n",
            "\r\n"
        );
        let pkt = build_eth_ipv4_tcp(
            [10, 0, 0, 2],
            [93, 184, 216, 34],
            51234,
            80,
            http.as_bytes(),
        );
        let d = dissect_device_packet(&pkt).unwrap();
        assert_eq!(d.ip_version, 4);
        assert_eq!(d.src_ip, "10.0.0.2");
        assert_eq!(d.dst_ip, "93.184.216.34");
        assert_eq!(d.protocol, "tcp");
        assert_eq!(d.src_port, Some(51234));
        assert_eq!(d.dst_port, Some(80));

        let sum = d.http_summary.as_ref().expect("expected HTTP summary");
        assert_eq!(sum.kind, "request");
        assert_eq!(sum.method.as_deref(), Some("GET"));
        assert_eq!(sum.host.as_deref(), Some("api.example.com"));
        assert_eq!(
            sum.path_redacted.as_deref(),
            Some(
                "/api/v1/login?user=alice&token=[REDACTED]&otp=[REDACTED]&api_key=[REDACTED]&page=2"
            )
        );
        let serialized = serde_json::to_string(&d).unwrap();
        assert!(!serialized.contains("supersecret123"));
        assert!(!serialized.contains("top-secret-jwt"));
        assert!(!serialized.contains("my-private-cookie"));
    }

    #[test]
    fn dissects_tls_client_hello_sni() {
        let host = b"secure.apple.com";
        // Build minimal valid TLS 1.2 ClientHello with SNI extension (0x0000).
        let mut sni_ext_body = Vec::new();
        let list_len = (1 + 2 + host.len()) as u16;
        sni_ext_body.extend_from_slice(&list_len.to_be_bytes());
        sni_ext_body.push(0x00); // host_name
        sni_ext_body.extend_from_slice(&(host.len() as u16).to_be_bytes());
        sni_ext_body.extend_from_slice(host);

        let mut exts = Vec::new();
        exts.extend_from_slice(&0x0000u16.to_be_bytes());
        exts.extend_from_slice(&(sni_ext_body.len() as u16).to_be_bytes());
        exts.extend_from_slice(&sni_ext_body);

        let mut ch_body = Vec::new();
        ch_body.extend_from_slice(&[0x03, 0x03]); // TLS 1.2
        ch_body.extend_from_slice(&[0x11; 32]); // random
        ch_body.push(0); // session_id_len
        ch_body.extend_from_slice(&2u16.to_be_bytes()); // cipher_suites_len
        ch_body.extend_from_slice(&[0x13, 0x01]); // TLS_AES_128_GCM_SHA256
        ch_body.push(1); // compression_methods_len
        ch_body.push(0); // null compression
        ch_body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        ch_body.extend_from_slice(&exts);

        let mut hs = Vec::new();
        hs.push(0x01); // ClientHello
        let hs_len = ch_body.len();
        hs.push(((hs_len >> 16) & 0xFF) as u8);
        hs.push(((hs_len >> 8) & 0xFF) as u8);
        hs.push((hs_len & 0xFF) as u8);
        hs.extend_from_slice(&ch_body);

        let mut tls = Vec::new();
        tls.push(0x16); // Handshake
        tls.extend_from_slice(&[0x03, 0x01]);
        tls.extend_from_slice(&(hs.len() as u16).to_be_bytes());
        tls.extend_from_slice(&hs);

        let pkt = build_eth_ipv4_tcp([10, 0, 0, 2], [17, 253, 144, 10], 55555, 443, &tls);
        let d = dissect_device_packet(&pkt).unwrap();
        assert_eq!(d.tls_sni.as_deref(), Some("secure.apple.com"));
        assert!(d.http_summary.is_none());
    }

    #[test]
    fn dissects_dns_qname_over_udp() {
        let mut dns = vec![
            0x12, 0x34, // ID
            0x01, 0x00, // Standard query
            0x00, 0x01, // QDCOUNT = 1
            0x00, 0x00, // ANCOUNT = 0
            0x00, 0x00, // NSCOUNT = 0
            0x00, 0x00, // ARCOUNT = 0
        ];
        for label in ["api", "example", "org"] {
            dns.push(label.len() as u8);
            dns.extend_from_slice(label.as_bytes());
        }
        dns.push(0x00); // root label
        dns.extend_from_slice(&[0x00, 0x01, 0x00, 0x01]); // QTYPE=A, QCLASS=IN

        let pkt = build_eth_ipv4_udp([10, 0, 0, 2], [8, 8, 8, 8], 54321, 53, &dns);
        let d = dissect_device_packet(&pkt).unwrap();
        assert_eq!(d.protocol, "udp");
        assert_eq!(d.dns_query.as_deref(), Some("api.example.org"));
    }

    #[tokio::test]
    async fn writes_owner_only_0600_pcap_file() {
        let tmp = tempfile::tempdir().unwrap();
        let pcap_path = tmp.path().join("capture.pcap");
        let pkt = build_eth_ipv4_tcp(
            [10, 0, 0, 2],
            [1, 1, 1, 1],
            40000,
            80,
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        );
        write_packets_to_pcap_0600(&pcap_path, std::slice::from_ref(&pkt))
            .await
            .unwrap();

        let bytes = std::fs::read(&pcap_path).unwrap();
        // 24-byte global PCAP header + 16-byte record header + packet data
        assert_eq!(bytes.len(), 24 + 16 + pkt.data.len());
        assert_eq!(&bytes[0..4], &[0xa1, 0xb2, 0xc3, 0xd4]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&pcap_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn r2_fix5_dvt_process_resolution_filter_and_pcapd_prohibited_classifier() {
        let mut pid_names = std::collections::HashMap::new();
        pid_names.insert(4242, "MobileSafari".to_string());
        assert_eq!(resolve_dvt_process_name(4242, &pid_names), "MobileSafari");
        assert_eq!(resolve_dvt_process_name(9999, &pid_names), "pid:9999");

        assert!(dvt_process_matches_filter(
            4242,
            "MobileSafari",
            Some("safari")
        ));
        assert!(dvt_process_matches_filter(
            4242,
            "MobileSafari",
            Some("pid:4242")
        ));
        assert!(!dvt_process_matches_filter(
            4242,
            "MobileSafari",
            Some("mail")
        ));
        assert!(dvt_process_matches_filter(4242, "MobileSafari", None));

        // Only ServiceProhibited / pcapd RSD unavailability triggers DVT fallback.
        assert!(crate::session::is_pcapd_service_prohibited(
            &crate::ProtocolError::Service {
                service: "com.apple.pcapd.shim.remote".into(),
                message: "ServiceProhibited".into(),
            }
        ));
        assert!(!crate::session::is_pcapd_service_prohibited(
            &crate::ProtocolError::Timeout("timed out".into())
        ));
        assert!(!crate::session::is_pcapd_service_prohibited(
            &crate::ProtocolError::DeviceLocked {
                operation: "capture_traffic".into(),
            }
        ));
    }
}
