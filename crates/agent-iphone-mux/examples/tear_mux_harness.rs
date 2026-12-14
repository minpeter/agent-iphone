//! Deterministic line-protocol harness exercising `agent_iphone_mux::FrameDecoder`
//! for `anomalyco/tear` MBT/PBT fragmentation & resynchronization tests.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::io::{self, BufRead, Write};

use agent_iphone_mux::frame::{
    FrameDecoder, MUX_MAGIC, MUX_MAGIC_ALT, MuxPacket, MuxVersion, TCP_WINDOW, TcpHeader,
    VersionHeader, tcp_flags,
};

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if (clean.len() & 1) != 0 {
        return Err("odd hex length".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for i in (0..clean.len()).step_by(2) {
        let byte = u8::from_str_radix(&clean[i..i + 2], 16).map_err(|e| e.to_string())?;
        out.push(byte);
    }
    Ok(out)
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn main() {
    let mut decoder = FrameDecoder::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let parts: Vec<&str> = raw.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        let resp = match parts[0] {
            "RESET" => {
                decoder = FrameDecoder::new();
                if parts.get(1).copied() == Some("V2") {
                    decoder.set_version(MuxVersion::V2);
                }
                format!(
                    r#"{{"ok":true,"version":"{:?}","buffered":{}}}"#,
                    decoder.version(),
                    decoder.buffered()
                )
            }
            "SET_VERSION" => {
                match parts.get(1).copied() {
                    Some("V1") => decoder.set_version(MuxVersion::V1),
                    Some("V2") => decoder.set_version(MuxVersion::V2),
                    _ => {}
                }
                format!(
                    r#"{{"ok":true,"version":"{:?}","buffered":{}}}"#,
                    decoder.version(),
                    decoder.buffered()
                )
            }
            "ENCODE_VERSION" => {
                let bytes = MuxPacket::version(VersionHeader::HOST_OFFER);
                format!(r#"{{"ok":true,"hex":"{}"}}"#, encode_hex(&bytes))
            }
            "ENCODE_SETUP" => {
                let alt = parts.get(1).copied() == Some("alt");
                let magic = if alt { MUX_MAGIC_ALT } else { MUX_MAGIC };
                let bytes = MuxPacket::setup_with_magic(magic);
                format!(r#"{{"ok":true,"hex":"{}"}}"#, encode_hex(&bytes))
            }
            "ENCODE_TCP" => {
                let tx_seq: u16 = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
                let rx_seq: u16 = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                let alt = parts.get(3).copied() == Some("alt");
                let payload = parts
                    .get(4)
                    .map(|h| decode_hex(h).unwrap_or_default())
                    .unwrap_or_default();
                let magic = if alt { MUX_MAGIC_ALT } else { MUX_MAGIC };
                let hdr = TcpHeader {
                    source_port: 0x1234,
                    dest_port: 62078,
                    seq: u32::from(tx_seq),
                    ack: u32::from(rx_seq),
                    flags: tcp_flags::PSH | tcp_flags::ACK,
                    window: (TCP_WINDOW >> 8) as u16,
                    checksum: 0,
                    urgent: 0,
                };
                let bytes = MuxPacket::tcp_with_magic(&hdr, &payload, tx_seq, rx_seq, magic);
                format!(r#"{{"ok":true,"hex":"{}"}}"#, encode_hex(&bytes))
            }
            "FEED" => {
                let hex = parts.get(1).copied().unwrap_or("");
                match decode_hex(hex) {
                    Ok(chunk) => {
                        decoder.extend_from_slice(&chunk);
                        let mut packets_json = Vec::new();
                        let mut errors_json = Vec::new();
                        loop {
                            match decoder.next_packet() {
                                Ok(Some(pkt)) => {
                                    let tcp_data_hex = if pkt.protocol == 6 {
                                        MuxPacket::split_tcp(&pkt.payload)
                                            .map(|(_, data)| encode_hex(data))
                                            .unwrap_or_default()
                                    } else {
                                        encode_hex(&pkt.payload)
                                    };
                                    packets_json.push(format!(
                                        r#"{{"protocol":{},"magic":{},"tx_seq":{},"rx_seq":{},"data_hex":"{}"}}"#,
                                        pkt.protocol, pkt.magic, pkt.tx_seq, pkt.rx_seq, tcp_data_hex
                                    ));
                                }
                                Ok(None) => break,
                                Err(err) => {
                                    let msg = err.to_string().replace('"', "'");
                                    errors_json.push(format!(r#""{msg}""#));
                                    // Stop if buffer is empty to prevent infinite loop.
                                    if decoder.buffered() == 0 {
                                        break;
                                    }
                                }
                            }
                        }
                        format!(
                            r#"{{"ok":true,"packets":[{}],"errors":[{}],"buffered":{}}}"#,
                            packets_json.join(","),
                            errors_json.join(","),
                            decoder.buffered()
                        )
                    }
                    Err(e) => format!(r#"{{"ok":false,"error":"{e}"}}"#),
                }
            }
            "STATE" => {
                format!(
                    r#"{{"ok":true,"version":"{:?}","buffered":{}}}"#,
                    decoder.version(),
                    decoder.buffered()
                )
            }
            other => format!(r#"{{"ok":false,"error":"unknown op {other}"}}"#),
        };
        if writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
}
