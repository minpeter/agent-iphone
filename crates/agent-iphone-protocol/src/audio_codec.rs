//! Pure-Rust multi-codec RTP audio decoder, ADTS-AAC / OggOpus container synthesizer,
//! and dynamic RTP codec classifier (`C3.6`).
//!
//! Decodes CoreDevice `DisplayService` RTP audio packets directly in pure Rust for standard
//! static payload types (G.711 `PCMU` PT 0, `PCMA` PT 8, `L16` PT 10/11, `DVI4` IMA-ADPCM
//! PT 5/6/16/17), classifies dynamic RTP payloads (`PT 96..=127`) cleanly across ADTS-AAC,
//! RFC 3640 AAC-LC, AAC-ELD (detected & reported honestly without mis-framing as AAC-LC ADTS),
//! and RFC 7587 Opus (wrapped in valid RFC 7845 `OpusHead`/`OpusTags` + RFC 3533 Ogg pages
//! with CRC-32), and provides a host transcoder pipeline (`pure_rust` -> macOS `/usr/bin/afconvert`
//! -> `ffmpeg`) producing owner-only `0600` 16-bit PCM WAV files.

use std::path::Path;

use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::display_stream::LiveAudioPacket;
use crate::error::{ProtocolError, ProtocolResult};

/// Standard RTP static payload types supported natively in pure Rust.
pub const RTP_PT_PCMU: u8 = 0;
pub const RTP_PT_DVI4_8K: u8 = 5;
pub const RTP_PT_DVI4_16K: u8 = 6;
pub const RTP_PT_PCMA: u8 = 8;
pub const RTP_PT_L16_STEREO: u8 = 10;
pub const RTP_PT_L16_MONO: u8 = 11;
pub const RTP_PT_DVI4_11K: u8 = 16;
pub const RTP_PT_DVI4_22K: u8 = 17;

/// Decoded 16-bit signed linear PCM audio buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecodedPcmAudio {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

/// Summary report returned by [`transcode_dynamic_rtp_to_wav_0600`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioDecodeReport {
    pub decoder: String,
    pub codec: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_count: usize,
    pub wav_bytes: usize,
    pub wav_path: String,
}

/// IMA-ADPCM index adjustment table (RFC 3551 / IMA recommended).
const IMA_INDEX_TABLE: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// IMA-ADPCM quantizer step-size table (89 entries, indices 0..=88).
const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// Decode a single ITU-T G.711 μ-law (`PCMU`, RTP PT 0) octet to 16-bit signed linear PCM.
#[inline]
pub fn decode_ulaw_sample(byte: u8) -> i16 {
    let inv = !byte;
    let sign = inv & 0x80;
    let exponent = ((inv >> 4) & 0x07) as i32;
    let mantissa = (inv & 0x0F) as i32;
    let magnitude = ((mantissa << 3) + 0x84) << exponent;
    let sample = magnitude - 0x84;
    if sign != 0 {
        -(sample as i16)
    } else {
        sample as i16
    }
}

/// Decode a single ITU-T G.711 A-law (`PCMA`, RTP PT 8) octet to 16-bit signed linear PCM.
#[inline]
pub fn decode_alaw_sample(byte: u8) -> i16 {
    let x = byte ^ 0x55;
    let sign = x & 0x80;
    let exponent = ((x >> 4) & 0x07) as i32;
    let mantissa = (x & 0x0F) as i32;
    let sample = if exponent == 0 {
        (mantissa << 4) + 8
    } else {
        ((mantissa << 4) + 0x108) << (exponent - 1)
    };
    if sign != 0 {
        sample as i16
    } else {
        -(sample as i16)
    }
}

/// Decode an RFC 3551 `DVI4` (IMA-ADPCM) RTP packet payload into 16-bit signed PCM samples.
///
/// Format: 4-byte state header (`predictor: i16 BE`, `step_index: u8`, `reserved: u8`) followed
/// by 4-bit ADPCM nibbles (most-significant nibble first per RFC 3551 Section 4.5.1).
pub fn decode_dvi4_packet(payload: &[u8], out: &mut Vec<i16>) {
    if payload.len() < 4 {
        return;
    }
    let mut predictor = i16::from_be_bytes([payload[0], payload[1]]) as i32;
    let mut step_index = (payload[2] as i32).clamp(0, 88);
    // Per RFC 3551 §4.5.1, the 4-byte header holds the initial predictor state (`valprev`)
    // prior to the first encoded nibble — NOT an extra output sample.

    for &byte in &payload[4..] {
        for nibble in [(byte >> 4) & 0x0F, byte & 0x0F] {
            let step = IMA_STEP_TABLE[step_index as usize];
            let mut diff = step >> 3;
            if (nibble & 1) != 0 {
                diff += step >> 2;
            }
            if (nibble & 2) != 0 {
                diff += step >> 1;
            }
            if (nibble & 4) != 0 {
                diff += step;
            }
            if (nibble & 8) != 0 {
                predictor -= diff;
            } else {
                predictor += diff;
            }
            predictor = predictor.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
            step_index = (step_index + IMA_INDEX_TABLE[nibble as usize]).clamp(0, 88);
            out.push(predictor as i16);
        }
    }
}

/// Downmix interleaved 2-channel stereo PCM16 into mono PCM16 without overflow.
pub fn downmix_stereo_to_mono(stereo: &[i16]) -> Vec<i16> {
    let mut mono = Vec::with_capacity(stereo.len() / 2);
    for pair in stereo.as_chunks::<2>().0 {
        let avg = (i32::from(pair[0]) + i32::from(pair[1])) / 2;
        mono.push(avg as i16);
    }
    mono
}

/// Resample mono 16-bit PCM from `src_rate` to `dst_rate` using band-safe box-averaged
/// decimation (when downsampling) or linear interpolation (when upsampling).
pub fn resample_pcm16_mono(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64).saturating_mul(u64::from(dst_rate)) / u64::from(src_rate))
        .max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let mut out = Vec::with_capacity(out_len);

    if src_rate > dst_rate {
        // Anti-aliased box average over the source window corresponding to each output sample.
        for i in 0..out_len {
            let start = (i as f64 * ratio).floor() as usize;
            let end = (((i + 1) as f64) * ratio).ceil() as usize;
            let start = start.min(samples.len() - 1);
            let end = end.clamp(start + 1, samples.len());
            let mut acc = 0i64;
            for &s in &samples[start..end] {
                acc += i64::from(s);
            }
            let avg = (acc / (end - start) as i64).clamp(i64::from(i16::MIN), i64::from(i16::MAX));
            out.push(avg as i16);
        }
    } else {
        // Linear interpolation for upsampling.
        let max_idx = samples.len() - 1;
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let idx0 = (pos.floor() as usize).min(max_idx);
            let idx1 = (idx0 + 1).min(max_idx);
            let frac = pos - idx0 as f64;
            let val = f64::from(samples[idx0]) * (1.0 - frac) + f64::from(samples[idx1]) * frac;
            out.push(val.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
        }
    }
    out
}

/// Encode signed 16-bit little-endian PCM samples into a standard 44-byte RIFF/WAVE file.
pub fn encode_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let ch = channels.max(1);
    let sr = sample_rate.max(1);
    let bits_per_sample: u16 = 16;
    let block_align: u16 = ch.saturating_mul(bits_per_sample / 8);
    let byte_rate: u32 = sr.saturating_mul(u32::from(block_align));
    let data_bytes: u32 = u32::try_from(samples.len().saturating_mul(2)).unwrap_or(u32::MAX);
    let riff_size: u32 = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + samples.len().saturating_mul(2));
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode static-PT RTP audio packets directly in pure Rust (`PT 0` PCMU, `PT 8` PCMA,
/// `PT 10` L16 stereo, `PT 11` L16 mono, `PT 5/6/16/17` DVI4 IMA-ADPCM), downmixing to mono
/// and resampling to `target_sample_rate` (pass `0` to preserve native sample rate).
///
/// Returns `None` for empty streams or dynamic payload types (`PT 96..=127`) that require
/// AAC/Opus transcoding.
pub fn decode_rtp_audio_packets(
    packets: &[LiveAudioPacket],
    target_sample_rate: u32,
) -> Option<DecodedPcmAudio> {
    let first = packets.iter().find(|p| !p.payload.is_empty())?;
    let pt = first.payload_type;

    let (codec_name, native_rate, native_channels): (&str, u32, u16) = match pt {
        RTP_PT_PCMU => ("pcmu", 8_000, 1),
        RTP_PT_PCMA => ("pcma", 8_000, 1),
        RTP_PT_L16_STEREO => ("l16_stereo", 44_100, 2),
        RTP_PT_L16_MONO => ("l16_mono", 44_100, 1),
        RTP_PT_DVI4_8K => ("dvi4_8k", 8_000, 1),
        RTP_PT_DVI4_16K => ("dvi4_16k", 16_000, 1),
        RTP_PT_DVI4_11K => ("dvi4_11k", 11_025, 1),
        RTP_PT_DVI4_22K => ("dvi4_22k", 22_050, 1),
        _ => return None,
    };

    let ordered = order_rtp_packets(packets);
    let mut raw_samples = Vec::new();
    for pkt in ordered {
        if pkt.payload_type != pt || pkt.payload.is_empty() {
            continue;
        }
        match pt {
            RTP_PT_PCMU => {
                raw_samples.extend(pkt.payload.iter().map(|&b| decode_ulaw_sample(b)));
            }
            RTP_PT_PCMA => {
                raw_samples.extend(pkt.payload.iter().map(|&b| decode_alaw_sample(b)));
            }
            RTP_PT_L16_STEREO | RTP_PT_L16_MONO => {
                for be in pkt.payload.as_chunks::<2>().0 {
                    raw_samples.push(i16::from_be_bytes([be[0], be[1]]));
                }
            }
            RTP_PT_DVI4_8K | RTP_PT_DVI4_16K | RTP_PT_DVI4_11K | RTP_PT_DVI4_22K => {
                decode_dvi4_packet(&pkt.payload, &mut raw_samples);
            }
            _ => {}
        }
    }

    if raw_samples.is_empty() {
        return None;
    }

    let mono_samples = if native_channels == 2 {
        downmix_stereo_to_mono(&raw_samples)
    } else {
        raw_samples
    };

    let (final_rate, final_samples) = if target_sample_rate > 0 && target_sample_rate != native_rate
    {
        (
            target_sample_rate,
            resample_pcm16_mono(&mono_samples, native_rate, target_sample_rate),
        )
    } else {
        (native_rate, mono_samples)
    };

    Some(DecodedPcmAudio {
        codec: codec_name.to_owned(),
        sample_rate: final_rate,
        channels: 1,
        samples: final_samples,
    })
}

fn order_rtp_packets(packets: &[LiveAudioPacket]) -> Vec<&LiveAudioPacket> {
    let mut refs: Vec<&LiveAudioPacket> = packets.iter().collect();
    // Only reorder when sequence numbers are populated (non-zero variance).
    let has_seq = refs.iter().any(|p| p.sequence_number != 0);
    if has_seq && refs.len() > 1 {
        refs.sort_by(|a, b| {
            let delta = a.sequence_number.wrapping_sub(b.sequence_number) as i16;
            delta.cmp(&0)
        });
    }
    refs
}

/// Map a standard MPEG-4 audio sample rate (Hz) to its 4-bit ADTS `sampling_frequency_index`.
pub fn adts_sampling_frequency_index(sample_rate: u32) -> u8 {
    match sample_rate {
        96_000 => 0,
        88_200 => 1,
        64_000 => 2,
        48_000 => 3,
        44_100 => 4,
        32_000 => 5,
        24_000 => 6,
        22_050 => 7,
        16_000 => 8,
        12_000 => 9,
        11_025 => 10,
        8_000 => 11,
        7_350 => 12,
        _ => 3, // default 48 kHz
    }
}

/// Build a valid 7-byte ISO/IEC 13818-7 ADTS header (`0xFFF1`, MPEG-4, AAC-LC, no CRC)
/// framing a single Access Unit of `au_len` bytes.
pub fn build_adts_header(au_len: usize, sample_rate: u32, channels: u8) -> [u8; 7] {
    let frame_len = (7usize.saturating_add(au_len)).min(0x1FFF);
    let profile_minus_1: u8 = 1; // AAC-LC (object type 2 -> profile field 1)
    let sf_index = adts_sampling_frequency_index(sample_rate) & 0x0F;
    let chan = channels.clamp(1, 7) & 0x07;

    let b0 = 0xFF;
    let b1 = 0xF1; // 1111 (sync) | 0 (MPEG-4) | 00 (layer) | 1 (no CRC)
    let b2 = (profile_minus_1 << 6) | (sf_index << 2) | ((chan >> 2) & 0x01);
    let b3 = ((chan & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8);
    let b4 = ((frame_len >> 3) & 0xFF) as u8;
    let b5 = (((frame_len & 0x07) as u8) << 5) | 0x1F; // buffer fullness high 5 bits of 0x7FF
    let b6 = 0xFC; // buffer fullness low 6 bits of 0x7FF + 00 (1 raw data block)

    [b0, b1, b2, b3, b4, b5, b6]
}

/// Extract individual AAC Access Units from an RTP packet payload.
///
/// Detects RFC 3640 `AAC-hbr` AU-headers (`au_headers_length_bits` multiple of 16, each 16-bit
/// entry encoding a 13-bit AU size in bits 15..3) and falls back to treating the payload as a
/// single raw AAC Access Unit when no valid AU-header section is present.
pub fn extract_rtp_aac_access_units(payload: &[u8]) -> Vec<&[u8]> {
    if payload.is_empty() {
        return Vec::new();
    }
    if let Some(aus) = parse_rfc3640_au_headers(payload) {
        return aus;
    }
    vec![payload]
}

fn parse_rfc3640_au_headers(payload: &[u8]) -> Option<Vec<&[u8]>> {
    if payload.len() < 4 {
        return None;
    }
    let au_headers_len_bits = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    if au_headers_len_bits < 16 || !au_headers_len_bits.is_multiple_of(16) {
        return None;
    }
    let au_count = au_headers_len_bits / 16;
    let header_bytes = 2 + au_count * 2;
    if header_bytes >= payload.len() {
        return None;
    }
    let mut sizes = Vec::with_capacity(au_count);
    let mut total_au_bytes = 0usize;
    for i in 0..au_count {
        let off = 2 + i * 2;
        let hdr = u16::from_be_bytes([payload[off], payload[off + 1]]);
        let au_size = (hdr >> 3) as usize;
        if au_size == 0 {
            return None;
        }
        total_au_bytes = total_au_bytes.saturating_add(au_size);
        sizes.push(au_size);
    }
    if header_bytes + total_au_bytes != payload.len() {
        return None;
    }
    let mut aus = Vec::with_capacity(au_count);
    let mut cursor = header_bytes;
    for sz in sizes {
        aus.push(&payload[cursor..cursor + sz]);
        cursor += sz;
    }
    Some(aus)
}

/// Synthesize a complete packet-framed ADTS-AAC byte stream from dynamic RTP audio packets
/// (`PT 96..=127`), prepending a valid 7-byte `0xFFF1` ADTS header to every Access Unit.
pub fn pack_rtp_aac_to_adts(
    packets: &[LiveAudioPacket],
    sample_rate: u32,
    channels: u8,
) -> Vec<u8> {
    let ordered = order_rtp_packets(packets);
    let mut out = Vec::new();

    for pkt in ordered {
        if pkt.payload.is_empty() {
            continue;
        }
        // If payload is already framed with an exact ADTS header, pass it through unchanged.
        if is_already_adts_frame(&pkt.payload) {
            out.extend_from_slice(&pkt.payload);
            continue;
        }
        for au in extract_rtp_aac_access_units(&pkt.payload) {
            if au.is_empty() || au.len() + 7 > 0x1FFF {
                continue;
            }
            let hdr = build_adts_header(au.len(), sample_rate, channels);
            out.extend_from_slice(&hdr);
            out.extend_from_slice(au);
        }
    }

    out
}

fn adts_sample_rate_from_index(sf_index: u8) -> Option<u32> {
    match sf_index {
        0 => Some(96_000),
        1 => Some(88_200),
        2 => Some(64_000),
        3 => Some(48_000),
        4 => Some(44_100),
        5 => Some(32_000),
        6 => Some(24_000),
        7 => Some(22_050),
        8 => Some(16_000),
        9 => Some(12_000),
        10 => Some(11_025),
        11 => Some(8_000),
        12 => Some(7_350),
        _ => None,
    }
}

/// Parse a 7-byte (or 9-byte CRC-protected) ISO/IEC 13818-7 ADTS frame header, returning
/// `(profile_minus_1, sample_rate_hz, channels, frame_length_bytes)`.
pub fn parse_adts_header(buf: &[u8]) -> Option<(u8, u32, u8, usize)> {
    if buf.len() < 7 || buf[0] != 0xFF || (buf[1] & 0xF6) != 0xF0 {
        return None;
    }
    let header_len = if (buf[1] & 0x01) == 0 { 9 } else { 7 };
    let profile_minus_1 = (buf[2] >> 6) & 0x03;
    let sf_index = (buf[2] >> 2) & 0x0F;
    let sample_rate = adts_sample_rate_from_index(sf_index)?;
    let chan_cfg = ((buf[2] & 0x01) << 2) | ((buf[3] >> 6) & 0x03);
    let channels = match chan_cfg {
        1..=6 => chan_cfg,
        7 => 8,
        _ => return None,
    };
    let frame_len = (((buf[3] & 0x03) as usize) << 11)
        | ((buf[4] as usize) << 3)
        | (((buf[5] >> 5) & 0x07) as usize);
    if frame_len < header_len || frame_len > buf.len() {
        return None;
    }
    Some((profile_minus_1, sample_rate, channels, frame_len))
}

fn is_already_adts_frame(buf: &[u8]) -> bool {
    parse_adts_stream_params(buf).is_some()
}

fn parse_adts_stream_params(buf: &[u8]) -> Option<(u8, u32, u8)> {
    if buf.len() < 7 {
        return None;
    }
    let (profile, sample_rate, channels, first_len) = parse_adts_header(buf)?;
    let mut offset = first_len;
    while offset < buf.len() {
        let (_, _, _, next_len) = parse_adts_header(&buf[offset..])?;
        offset = offset.saturating_add(next_len);
    }
    if offset == buf.len() {
        Some((profile, sample_rate, channels))
    } else {
        None
    }
}

/// Detected codec classification for dynamic RTP audio payloads (`PT 96..=127`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DynamicRtpAudioKind {
    /// Already framed with valid ISO/IEC 13818-7 ADTS headers (exact parameters parsed from header).
    AacAdts {
        profile: u8,
        sample_rate: u32,
        channels: u8,
    },
    /// RFC 3640 AAC-hbr carrying AAC-LC Access Units (standard 1024-sample frames).
    AacLcRfc3640,
    /// AAC-ELD (Enhanced Low Delay, AOT 39 — 480 or 512 samples/frame).
    /// Cannot be wrapped in MPEG-4 ADTS headers (which only support AOT 1..=4).
    AacEld { frame_samples: u16 },
    /// RFC 7587 Opus RTP payloads (48 kHz RTP clock; must be framed in OggOpus before ffmpeg).
    Opus { channels: u8 },
    /// Unidentified dynamic RTP payload without out-of-band SDP/AudioSpecificConfig metadata.
    Unknown { payload_type: u8 },
}

/// Parse an RFC 6716 Opus packet TOC header and return `(samples_at_48khz, channel_count)`.
///
/// Validates frame count (`1..=48`) and the RFC 6716 §3.2.5 maximum 120 ms packet duration
/// (`<= 5760` samples at 48 kHz).
pub fn opus_packet_toc_info(payload: &[u8]) -> Option<(u64, u8)> {
    let &toc = payload.first()?;
    let config = toc >> 3;
    let frame_samples: u64 = match config {
        0..=11 => match config % 4 {
            0 => 480,
            1 => 960,
            2 => 1_920,
            _ => 2_880,
        },
        12..=15 => {
            if config.is_multiple_of(2) {
                480
            } else {
                960
            }
        }
        _ => match config % 4 {
            0 => 120,
            1 => 240,
            2 => 480,
            _ => 960,
        },
    };
    let channels = if ((toc >> 2) & 0x01) != 0 { 2 } else { 1 };
    let frame_count: u64 = match toc & 0x03 {
        0 => 1,
        1 => {
            // Code 1: two equal-size frames after the 1-byte TOC.
            if payload.len() < 3 || !(payload.len() - 1).is_multiple_of(2) {
                return None;
            }
            2
        }
        2 => {
            // Code 2: two different-size frames; needs at least 1 byte for first frame length.
            if payload.len() < 2 {
                return None;
            }
            2
        }
        _ => {
            // Code 3: arbitrary frame count in payload[1] bits 5..0 (1..=48).
            if payload.len() < 2 {
                return None;
            }
            let count = payload[1] & 0x3F;
            if count == 0 || count > 48 {
                return None;
            }
            u64::from(count)
        }
    };
    let total = frame_samples.saturating_mul(frame_count);
    if total == 0 || total > 5_760 {
        return None;
    }
    Some((total, channels))
}

/// Compute the RFC 3533 Ogg CRC-32 checksum (generator polynomial `0x04C11DB7`, MSB-first,
/// initial value `0`, no final XOR).
pub fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Verify that `ogg` consists exclusively of structurally valid RFC 3533 Ogg pages whose
/// embedded CRC-32 checksums match [`ogg_crc32`].
pub fn verify_ogg_crc(ogg: &[u8]) -> bool {
    if ogg.len() < 27 {
        return false;
    }
    let mut offset = 0usize;
    let mut page_count = 0usize;
    while offset < ogg.len() {
        if ogg.len().saturating_sub(offset) < 27 {
            return false;
        }
        let hdr = &ogg[offset..offset + 27];
        if &hdr[0..4] != b"OggS" || hdr[4] != 0 {
            return false;
        }
        let seg_count = usize::from(hdr[26]);
        let seg_table_end = offset + 27 + seg_count;
        if seg_table_end > ogg.len() {
            return false;
        }
        let body_len: usize = ogg[offset + 27..seg_table_end]
            .iter()
            .map(|&b| usize::from(b))
            .sum();
        let page_end = seg_table_end.saturating_add(body_len);
        if page_end > ogg.len() {
            return false;
        }
        let stored_crc = u32::from_le_bytes([
            ogg[offset + 22],
            ogg[offset + 23],
            ogg[offset + 24],
            ogg[offset + 25],
        ]);
        let mut page_copy = ogg[offset..page_end].to_vec();
        page_copy[22..26].copy_from_slice(&[0, 0, 0, 0]);
        if ogg_crc32(&page_copy) != stored_crc {
            return false;
        }
        offset = page_end;
        page_count += 1;
    }
    page_count > 0 && offset == ogg.len()
}

fn append_ogg_page(
    out: &mut Vec<u8>,
    header_type: u8,
    granule_position: u64,
    serial: u32,
    page_seq: u32,
    segments: &[u8],
    body: &[u8],
) {
    let page_start = out.len();
    out.extend_from_slice(b"OggS");
    out.push(0x00); // capture version
    out.push(header_type);
    out.extend_from_slice(&granule_position.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&page_seq.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]); // CRC placeholder
    out.push(segments.len() as u8);
    out.extend_from_slice(segments);
    out.extend_from_slice(body);

    let crc = ogg_crc32(&out[page_start..]);
    out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());
}

fn append_ogg_packet(
    out: &mut Vec<u8>,
    packet: &[u8],
    bos: bool,
    eos: bool,
    granule_position: u64,
    serial: u32,
    page_seq: &mut u32,
) {
    let mut lacing = Vec::with_capacity(packet.len() / 255 + 1);
    let full_chunks = packet.len() / 255;
    lacing.resize(full_chunks, 255u8);
    lacing.push((packet.len() % 255) as u8);

    let mut seg_idx = 0usize;
    let mut body_idx = 0usize;
    let mut first_page = true;

    while seg_idx < lacing.len() {
        let seg_end = (seg_idx + 255).min(lacing.len());
        let is_last_page = seg_end == lacing.len();
        let page_segs = &lacing[seg_idx..seg_end];
        let page_body_len: usize = page_segs.iter().map(|&b| usize::from(b)).sum();
        let page_body = &packet[body_idx..body_idx + page_body_len];

        let mut flags = 0u8;
        if !first_page {
            flags |= 0x01; // continued packet
        }
        if first_page && bos {
            flags |= 0x02; // beginning of stream
        }
        if is_last_page && eos {
            flags |= 0x04; // end of stream
        }
        let page_granule = if is_last_page {
            granule_position
        } else {
            u64::MAX // RFC 3533: -1 when no packet finishes on this page
        };

        append_ogg_page(
            out,
            flags,
            page_granule,
            serial,
            *page_seq,
            page_segs,
            page_body,
        );
        *page_seq = page_seq.wrapping_add(1);
        seg_idx = seg_end;
        body_idx += page_body_len;
        first_page = false;
    }
}

/// Wrap raw Opus RTP packet payloads into a valid RFC 7845 / RFC 3533 OggOpus container
/// (`OpusHead` BOS page + `OpusTags` comment page + Ogg-framed Opus data pages with CRC-32).
pub fn pack_rtp_opus_to_ogg(
    packets: &[LiveAudioPacket],
    channels: Option<u8>,
    serial: u32,
) -> Vec<u8> {
    let ordered: Vec<&LiveAudioPacket> = order_rtp_packets(packets)
        .into_iter()
        .filter(|p| !p.payload.is_empty())
        .collect();
    if ordered.is_empty() {
        return Vec::new();
    }

    let detected_channels = ordered
        .iter()
        .filter_map(|p| opus_packet_toc_info(&p.payload).map(|(_, ch)| ch))
        .max()
        .unwrap_or(2);
    let ch = channels.unwrap_or(detected_channels).clamp(1, 2);

    let mut out = Vec::new();
    let mut page_seq = 0u32;

    // Page 0: RFC 7845 §5.1 `OpusHead` ID header (19 bytes, BOS).
    let mut opus_head = Vec::with_capacity(19);
    opus_head.extend_from_slice(b"OpusHead");
    opus_head.push(1); // version = 1
    opus_head.push(ch); // output channel count
    opus_head.extend_from_slice(&0u16.to_le_bytes()); // pre-skip = 0 (RTP stream)
    opus_head.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate = 48 kHz
    opus_head.extend_from_slice(&0i16.to_le_bytes()); // output gain = 0 dB
    opus_head.push(0); // channel mapping family = 0 (RTP mono/stereo)
    append_ogg_packet(&mut out, &opus_head, true, false, 0, serial, &mut page_seq);

    // Page 1: RFC 7845 §5.2 `OpusTags` comment header.
    let vendor = b"agent-iphone";
    let mut opus_tags = Vec::with_capacity(16 + vendor.len());
    opus_tags.extend_from_slice(b"OpusTags");
    opus_tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    opus_tags.extend_from_slice(vendor);
    opus_tags.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
    append_ogg_packet(&mut out, &opus_tags, false, false, 0, serial, &mut page_seq);

    // Pages 2..N: Opus RTP packet payloads with exact 48 kHz granule positions and EOS on final page.
    let mut granule_pos = 0u64;
    for (idx, pkt) in ordered.iter().enumerate() {
        let samples = opus_packet_toc_info(&pkt.payload)
            .map(|(s, _)| s)
            .unwrap_or(960);
        granule_pos = granule_pos.saturating_add(samples);
        let is_last = idx + 1 == ordered.len();
        append_ogg_packet(
            &mut out,
            &pkt.payload,
            false,
            is_last,
            granule_pos,
            serial,
            &mut page_seq,
        );
    }

    out
}

/// Inspect dynamic RTP audio packets (`PT 96..=127`) and classify their wire framing honestly:
///
/// - Valid ISO/IEC 13818-7 ADTS payloads -> [`DynamicRtpAudioKind::AacAdts`] with exact parsed rate/channels.
/// - RFC 3640 AAC-hbr payloads -> distinguishes AAC-ELD (`480`/`512` samples/AU) from AAC-LC (`1024`).
/// - RFC 7587 Opus payloads -> validates RFC 6716 TOC + 48 kHz RTP timestamp cadence (or PT 111).
/// - Raw AAC-ELD payloads (480/512 timestamp delta that does not match Opus TOC) -> [`DynamicRtpAudioKind::AacEld`].
/// - Otherwise -> [`DynamicRtpAudioKind::Unknown`] so callers never blindly prepend AAC-LC ADTS headers.
pub fn detect_dynamic_rtp_audio_codec(packets: &[LiveAudioPacket]) -> DynamicRtpAudioKind {
    let ordered: Vec<&LiveAudioPacket> = order_rtp_packets(packets)
        .into_iter()
        .filter(|p| !p.payload.is_empty())
        .collect();
    let Some(first) = ordered.first() else {
        return DynamicRtpAudioKind::Unknown { payload_type: 0 };
    };
    let pt = first.payload_type;

    // 1. Already framed as ISO/IEC 13818-7 ADTS: extract exact profile/rate/channels from header.
    if let Some((profile, sample_rate, channels)) = parse_adts_stream_params(&first.payload) {
        if ordered
            .iter()
            .all(|p| parse_adts_stream_params(&p.payload).is_some())
        {
            return DynamicRtpAudioKind::AacAdts {
                profile,
                sample_rate,
                channels,
            };
        }
    }

    // 2. RFC 3640 AAC-hbr AU-headers present: distinguish AAC-ELD (480/512 samples/AU) vs AAC-LC.
    if ordered
        .iter()
        .all(|p| parse_rfc3640_au_headers(&p.payload).is_some())
    {
        for pair in ordered.windows(2) {
            if pair[1].sequence_number == pair[0].sequence_number.wrapping_add(1) {
                let ts_delta = pair[1].timestamp.wrapping_sub(pair[0].timestamp);
                let au_count = parse_rfc3640_au_headers(&pair[0].payload)
                    .map(|v| v.len() as u32)
                    .unwrap_or(1)
                    .max(1);
                if ts_delta > 0 && ts_delta.is_multiple_of(au_count) {
                    let per_au = ts_delta / au_count;
                    if per_au == 480 || per_au == 512 {
                        return DynamicRtpAudioKind::AacEld {
                            frame_samples: per_au as u16,
                        };
                    }
                    if per_au == 1024 || per_au == 960 {
                        return DynamicRtpAudioKind::AacLcRfc3640;
                    }
                }
            }
        }
        return DynamicRtpAudioKind::AacLcRfc3640;
    }

    // 3. Check RFC 6716 / RFC 7587 Opus TOC framing + 48 kHz timestamp cadence vs raw AAC-ELD.
    let all_valid_opus_toc = ordered
        .iter()
        .all(|p| opus_packet_toc_info(&p.payload).is_some());
    let opus_channels = ordered
        .iter()
        .filter_map(|p| opus_packet_toc_info(&p.payload).map(|(_, ch)| ch))
        .max()
        .unwrap_or(2);

    let mut matched_opus_cadence = false;
    let mut mismatched_opus_cadence = false;
    let mut saw_eld_cadence: Option<u16> = None;

    for pair in ordered.windows(2) {
        if pair[1].sequence_number == pair[0].sequence_number.wrapping_add(1) {
            let ts_delta = pair[1].timestamp.wrapping_sub(pair[0].timestamp);
            if ts_delta == 0 {
                continue;
            }
            if let Some((expected_samples, _)) = opus_packet_toc_info(&pair[0].payload) {
                if u64::from(ts_delta) == expected_samples {
                    matched_opus_cadence = true;
                } else {
                    mismatched_opus_cadence = true;
                }
            }
            if ts_delta == 480 || ts_delta == 512 {
                saw_eld_cadence = Some(ts_delta as u16);
            }
        }
    }

    if all_valid_opus_toc && matched_opus_cadence && !mismatched_opus_cadence {
        return DynamicRtpAudioKind::Opus {
            channels: opus_channels,
        };
    }

    // Raw AAC-ELD (480 or 512 samples/frame without RFC 3640 headers and not matching Opus TOC).
    if let Some(frame_samples) = saw_eld_cadence {
        return DynamicRtpAudioKind::AacEld { frame_samples };
    }

    // Conventional WebRTC/RFC 7587 Opus dynamic PT 111 when single packet or timestamps absent.
    if pt == 111 && all_valid_opus_toc && !mismatched_opus_cadence {
        return DynamicRtpAudioKind::Opus {
            channels: opus_channels,
        };
    }

    DynamicRtpAudioKind::Unknown { payload_type: pt }
}

/// Returns `true` only when `packets` have corroborating Opus evidence beyond a single-byte
/// TOC match: either conventional RFC 7587 dynamic `PT 111` OR multi-packet consecutive
/// 48 kHz RTP timestamp cadence (`960`, `1920`, or `2880` ticks matching each packet's Opus TOC).
pub fn has_corroborated_opus_evidence(packets: &[LiveAudioPacket]) -> bool {
    let ordered: Vec<&LiveAudioPacket> = order_rtp_packets(packets)
        .into_iter()
        .filter(|p| !p.payload.is_empty())
        .collect();
    let Some(first) = ordered.first() else {
        return false;
    };
    if !ordered
        .iter()
        .all(|p| opus_packet_toc_info(&p.payload).is_some())
    {
        return false;
    }

    let mut matched_standard_cadence = false;
    let mut mismatched = false;
    for pair in ordered.windows(2) {
        if pair[1].sequence_number == pair[0].sequence_number.wrapping_add(1) {
            let ts_delta = pair[1].timestamp.wrapping_sub(pair[0].timestamp);
            if ts_delta == 0 {
                continue;
            }
            if let Some((expected_samples, _)) = opus_packet_toc_info(&pair[0].payload) {
                if u64::from(ts_delta) == expected_samples
                    && matches!(ts_delta, 960 | 1_920 | 2_880)
                {
                    matched_standard_cadence = true;
                } else if u64::from(ts_delta) != expected_samples {
                    mismatched = true;
                }
            }
        }
    }

    if mismatched {
        return false;
    }
    first.payload_type == 111 || matched_standard_cadence
}

/// Decode ADTS-framed AAC-LC bytes entirely in-process using pure-Rust `symphonia`
/// (zero temporary files, zero `ffmpeg`/`afconvert` subprocesses), downmixing to mono and
/// resampling to `target_sample_rate` (pass `0` to keep the native sample rate).
pub fn decode_adts_aac_in_memory(
    adts_bytes: &[u8],
    target_sample_rate: u32,
) -> Option<DecodedPcmAudio> {
    use std::io::Cursor;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    if adts_bytes.len() < 7 {
        return None;
    }

    let cursor = Cursor::new(adts_bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("aac");

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .ok()?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .ok()?;

    let mut native_rate = track.codec_params.sample_rate.unwrap_or(48_000);
    let mut mono_samples: Vec<i16> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<i16>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                native_rate = spec.rate;
                let channels = spec.channels.count().max(1);
                let frames = decoded.frames();
                if frames == 0 {
                    continue;
                }
                let needed_cap = decoded.capacity() as u64;
                let buf = match sample_buf.as_mut() {
                    Some(existing) if existing.capacity() >= needed_cap as usize => existing,
                    _ => {
                        sample_buf = Some(SampleBuffer::<i16>::new(needed_cap, spec));
                        sample_buf.as_mut().unwrap()
                    }
                };
                buf.copy_interleaved_ref(decoded);
                let interleaved = buf.samples();
                if channels == 1 {
                    mono_samples.extend_from_slice(interleaved);
                } else if channels == 2 {
                    mono_samples.extend(downmix_stereo_to_mono(interleaved));
                } else {
                    for frame in interleaved.chunks_exact(channels) {
                        let sum: i64 = frame.iter().map(|&s| i64::from(s)).sum();
                        let avg =
                            (sum / channels as i64).clamp(i64::from(i16::MIN), i64::from(i16::MAX));
                        mono_samples.push(avg as i16);
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }

    if mono_samples.is_empty() {
        return None;
    }

    let (final_rate, final_samples) = if target_sample_rate > 0 && target_sample_rate != native_rate
    {
        (
            target_sample_rate,
            resample_pcm16_mono(&mono_samples, native_rate, target_sample_rate),
        )
    } else {
        (native_rate, mono_samples)
    };

    Some(DecodedPcmAudio {
        codec: "aac_adts".to_owned(),
        sample_rate: final_rate,
        channels: 1,
        samples: final_samples,
    })
}

/// Decode RFC 7587 / RFC 6716 Opus RTP packets directly in-process using pure-Rust `opus-pure`
/// (zero Ogg wrapping, zero temporary files, zero `ffmpeg` subprocesses), producing mono PCM16
/// at `target_sample_rate` (default 16 kHz; pass `0` to preserve 48 kHz).
pub fn decode_opus_rtp_in_memory(
    packets: &[LiveAudioPacket],
    channels_hint: Option<u8>,
    target_sample_rate: u32,
) -> Option<DecodedPcmAudio> {
    use opus_pure::OpusDecoder;

    let ordered = order_rtp_packets(packets);
    if ordered.iter().all(|p| p.payload.is_empty()) {
        return None;
    }

    // Decode at Opus's native rate when supported (16 kHz directly avoids resampling; otherwise 48 kHz),
    // and match channel layout so mono/stereo CELT/SILK/Hybrid streams decode identically.
    let decode_rate: u32 = match target_sample_rate {
        8_000 | 12_000 | 16_000 | 24_000 | 48_000 => target_sample_rate,
        _ => 48_000,
    };
    let detected_stereo = ordered
        .iter()
        .filter_map(|p| opus_packet_toc_info(&p.payload))
        .any(|(_, ch)| ch == 2);
    let decode_channels: usize = match channels_hint {
        Some(1) if !detected_stereo => 1,
        Some(2) => 2,
        _ if detected_stereo => 2,
        _ => 1,
    };

    let mut decoder = OpusDecoder::new(decode_rate as i32, decode_channels).ok()?;
    // RFC 6716 max frame duration is 120 ms (`decode_rate * 120 / 1000` samples/channel).
    let max_frame_per_ch = ((decode_rate as usize) * 120 / 1000).max(960);
    let mut scratch = vec![0i16; max_frame_per_ch * decode_channels];
    let mut raw_samples: Vec<i16> = Vec::new();
    let mut decoded_packets = 0usize;

    for pkt in ordered {
        if pkt.payload.is_empty() {
            continue;
        }
        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decoder.decode_s16(&pkt.payload, max_frame_per_ch, &mut scratch)
        }));
        match decoded {
            Ok(Ok(n)) if n > 0 => {
                raw_samples.extend_from_slice(&scratch[..n * decode_channels]);
                decoded_packets += 1;
            }
            _ => continue,
        }
    }

    if decoded_packets == 0 || raw_samples.is_empty() {
        return None;
    }

    let mono_samples = if decode_channels == 2 {
        downmix_stereo_to_mono(&raw_samples)
    } else {
        raw_samples
    };

    let (final_rate, final_samples) = if target_sample_rate > 0 && target_sample_rate != decode_rate
    {
        (
            target_sample_rate,
            resample_pcm16_mono(&mono_samples, decode_rate, target_sample_rate),
        )
    } else {
        (decode_rate, mono_samples)
    };

    Some(DecodedPcmAudio {
        codec: "opus".to_owned(),
        sample_rate: final_rate,
        channels: 1,
        samples: final_samples,
    })
}

/// Decode or transcode RTP audio packets into an owner-only `0600` 16-bit 16 kHz mono WAV file:
///
/// 1. Pure-Rust [`decode_rtp_audio_packets`] (zero external binaries) for static RTP codecs,
/// 2. Honest dynamic RTP codec detection ([`detect_dynamic_rtp_audio_codec`]):
///    - Rejects AAC-ELD (`480`/`512` samples/frame) cleanly without falsely prepending AAC-LC ADTS headers,
///    - Decodes ADTS-framed AAC and RFC 3640 AAC-LC in-process via pure-Rust `symphonia` (zero temp files,
///      zero subprocesses), falling back to macOS `/usr/bin/afconvert` or `ffmpeg -f aac` only on failure,
///    - Decodes RFC 7587 Opus RTP packets in-process via pure-Rust `opus-decoder` (zero temp files,
///      zero subprocesses), falling back to OggOpus + `ffmpeg -f ogg` only on failure.
pub async fn transcode_dynamic_rtp_to_wav_0600(
    packets: &[LiveAudioPacket],
    work_dir: &Path,
    wav_out: &Path,
) -> ProtocolResult<AudioDecodeReport> {
    if packets.is_empty() || packets.iter().all(|p| p.payload.is_empty()) {
        return Err(ProtocolError::InvalidArgument(
            "no RTP audio payloads captured".to_owned(),
        ));
    }

    if let Some(parent) = wav_out.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    // 1. Pure-Rust zero-dependency static RTP codec path (offloaded off Tokio worker).
    let packets_owned = packets.to_vec();
    let wav_out_owned = wav_out.to_path_buf();
    let static_report =
        tokio::task::spawn_blocking(move || -> ProtocolResult<Option<AudioDecodeReport>> {
            if let Some(decoded) = decode_rtp_audio_packets(&packets_owned, 16_000) {
                let wav_bytes =
                    encode_pcm16_wav(decoded.sample_rate, decoded.channels, &decoded.samples);
                write_owner_only_file(&wav_out_owned, &wav_bytes)?;
                return Ok(Some(AudioDecodeReport {
                    decoder: "pure_rust".to_owned(),
                    codec: decoded.codec,
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels,
                    sample_count: decoded.samples.len(),
                    wav_bytes: wav_bytes.len(),
                    wav_path: wav_out_owned.display().to_string(),
                }));
            }
            Ok(None)
        })
        .await
        .map_err(|e| ProtocolError::InvalidArgument(format!("audio decode task failed: {e}")))??;
    if let Some(report) = static_report {
        return Ok(report);
    }

    // 2. Inspect dynamic RTP payload framing honestly before selecting decoder/transcoder.
    let detected = detect_dynamic_rtp_audio_codec(packets);
    let pt = packets
        .iter()
        .find(|p| !p.payload.is_empty())
        .map_or(0, |p| p.payload_type);

    match detected {
        DynamicRtpAudioKind::AacEld { frame_samples } => Err(ProtocolError::Unsupported(format!(
            "detected AAC-ELD dynamic RTP audio (PT={pt}, {frame_samples} samples/frame): MPEG-4 ADTS headers only support AAC-LC (AOT 2) and cannot frame AAC-ELD (AOT 39) without out-of-band AudioSpecificConfig/SDP parameters"
        ))),
        DynamicRtpAudioKind::AacAdts {
            profile: _,
            sample_rate,
            channels,
        } => {
            let mut adts_bytes = Vec::new();
            for pkt in order_rtp_packets(packets) {
                if !pkt.payload.is_empty() {
                    adts_bytes.extend_from_slice(&pkt.payload);
                }
            }
            let codec_label = format!("aac_adts_{sample_rate}hz_{channels}ch");

            // Fast path: in-process pure-Rust Symphonia ADTS/AAC-LC decoder (0 temp files, 0 subprocesses).
            let adts_for_decode = adts_bytes.clone();
            let wav_out_owned = wav_out.to_path_buf();
            let codec_label_bg = codec_label.clone();
            let in_mem = tokio::task::spawn_blocking(
                move || -> ProtocolResult<Option<AudioDecodeReport>> {
                    if let Some(decoded) = decode_adts_aac_in_memory(&adts_for_decode, 16_000) {
                        let wav_bytes = encode_pcm16_wav(
                            decoded.sample_rate,
                            decoded.channels,
                            &decoded.samples,
                        );
                        write_owner_only_file(&wav_out_owned, &wav_bytes)?;
                        return Ok(Some(AudioDecodeReport {
                            decoder: "pure_rust_symphonia_aac".to_owned(),
                            codec: codec_label_bg,
                            sample_rate: decoded.sample_rate,
                            channels: decoded.channels,
                            sample_count: decoded.samples.len(),
                            wav_bytes: wav_bytes.len(),
                            wav_path: wav_out_owned.display().to_string(),
                        }));
                    }
                    Ok(None)
                },
            )
            .await
            .map_err(|e| {
                ProtocolError::InvalidArgument(format!("AAC decode task failed: {e}"))
            })??;
            if let Some(report) = in_mem {
                return Ok(report);
            }

            // Subprocess fallback only if in-process decoder cannot handle the bitstream.
            tokio::fs::create_dir_all(work_dir).await?;
            let unique_id = uuid::Uuid::new_v4();
            let adts_path = work_dir.join(format!("rtp_audio_{unique_id}.adts.aac"));
            let adts_path_w = adts_path.clone();
            tokio::task::spawn_blocking(move || write_owner_only_file(&adts_path_w, &adts_bytes))
                .await
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!("ADTS write task failed: {e}"))
                })??;
            let result = transcode_adts_file_to_wav(&adts_path, wav_out, &codec_label).await;
            let _ = tokio::fs::remove_file(&adts_path).await;
            if let Some(report) = result {
                return Ok(report);
            }
            Err(ProtocolError::Unsupported(format!(
                "unable to decode ADTS-framed AAC RTP audio (PT={pt}, {sample_rate}Hz, {channels}ch): neither in-process decoder, afconvert, nor ffmpeg succeeded"
            )))
        }
        DynamicRtpAudioKind::AacLcRfc3640 => {
            let adts_bytes = pack_rtp_aac_to_adts(packets, 48_000, 2);

            // Fast path: in-process pure-Rust Symphonia ADTS/AAC-LC decoder (0 temp files, 0 subprocesses).
            let adts_for_decode = adts_bytes.clone();
            let wav_out_owned = wav_out.to_path_buf();
            let in_mem = tokio::task::spawn_blocking(
                move || -> ProtocolResult<Option<AudioDecodeReport>> {
                    if let Some(decoded) = decode_adts_aac_in_memory(&adts_for_decode, 16_000) {
                        let wav_bytes = encode_pcm16_wav(
                            decoded.sample_rate,
                            decoded.channels,
                            &decoded.samples,
                        );
                        write_owner_only_file(&wav_out_owned, &wav_bytes)?;
                        return Ok(Some(AudioDecodeReport {
                            decoder: "pure_rust_symphonia_aac".to_owned(),
                            codec: "aac_adts".to_owned(),
                            sample_rate: decoded.sample_rate,
                            channels: decoded.channels,
                            sample_count: decoded.samples.len(),
                            wav_bytes: wav_bytes.len(),
                            wav_path: wav_out_owned.display().to_string(),
                        }));
                    }
                    Ok(None)
                },
            )
            .await
            .map_err(|e| {
                ProtocolError::InvalidArgument(format!("AAC decode task failed: {e}"))
            })??;
            if let Some(report) = in_mem {
                return Ok(report);
            }

            // Subprocess fallback only if in-process decoder fails.
            tokio::fs::create_dir_all(work_dir).await?;
            let unique_id = uuid::Uuid::new_v4();
            let adts_path = work_dir.join(format!("rtp_audio_{unique_id}.adts.aac"));
            let adts_path_w = adts_path.clone();
            tokio::task::spawn_blocking(move || write_owner_only_file(&adts_path_w, &adts_bytes))
                .await
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!("ADTS write task failed: {e}"))
                })??;
            let result = transcode_adts_file_to_wav(&adts_path, wav_out, "aac_adts").await;
            let _ = tokio::fs::remove_file(&adts_path).await;
            if let Some(report) = result {
                return Ok(report);
            }
            Err(ProtocolError::Unsupported(format!(
                "unable to decode RFC 3640 AAC-LC RTP audio (PT={pt}): neither in-process decoder, afconvert, nor ffmpeg succeeded"
            )))
        }
        DynamicRtpAudioKind::Opus { channels } => {
            // Fast path: in-process pure-Rust Opus decoder (0 temp files, 0 subprocesses).
            let packets_bg = packets.to_vec();
            let wav_out_owned = wav_out.to_path_buf();
            let in_mem = tokio::task::spawn_blocking(
                move || -> ProtocolResult<Option<AudioDecodeReport>> {
                    if let Some(decoded) =
                        decode_opus_rtp_in_memory(&packets_bg, Some(channels), 16_000)
                    {
                        let wav_bytes = encode_pcm16_wav(
                            decoded.sample_rate,
                            decoded.channels,
                            &decoded.samples,
                        );
                        write_owner_only_file(&wav_out_owned, &wav_bytes)?;
                        return Ok(Some(AudioDecodeReport {
                            decoder: "pure_rust_opus".to_owned(),
                            codec: decoded.codec,
                            sample_rate: decoded.sample_rate,
                            channels: decoded.channels,
                            sample_count: decoded.samples.len(),
                            wav_bytes: wav_bytes.len(),
                            wav_path: wav_out_owned.display().to_string(),
                        }));
                    }
                    Ok(None)
                },
            )
            .await
            .map_err(|e| {
                ProtocolError::InvalidArgument(format!("Opus decode task failed: {e}"))
            })??;
            if let Some(report) = in_mem {
                return Ok(report);
            }

            // Subprocess fallback via OggOpus container + ffmpeg.
            tokio::fs::create_dir_all(work_dir).await?;
            let unique_id = uuid::Uuid::new_v4();
            let serial = u32::from_le_bytes([
                unique_id.as_bytes()[0],
                unique_id.as_bytes()[1],
                unique_id.as_bytes()[2],
                unique_id.as_bytes()[3],
            ]);
            let ogg_bytes = pack_rtp_opus_to_ogg(packets, Some(channels), serial);
            let ogg_path = work_dir.join(format!("rtp_audio_{unique_id}.ogg"));
            let ogg_path_w = ogg_path.clone();
            tokio::task::spawn_blocking(move || write_owner_only_file(&ogg_path_w, &ogg_bytes))
                .await
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!("Ogg write task failed: {e}"))
                })??;
            let mut ffmpeg = Command::new("ffmpeg");
            #[cfg(windows)]
            ffmpeg.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            let status = ffmpeg
                .args([
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "ogg",
                    "-i",
                ])
                .arg(&ogg_path)
                .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
                .arg(wav_out)
                .status()
                .await;
            let _ = std::fs::remove_file(&ogg_path);
            if let Ok(st) = status {
                if st.success() && wav_out.exists() {
                    enforce_owner_only_perms(wav_out);
                    return build_wav_report("ffmpeg_ogg_opus", "opus", wav_out);
                }
            }
            Err(ProtocolError::Unsupported(format!(
                "unable to decode OggOpus-framed RTP audio (PT={pt}, {channels}ch): in-process Opus decoder and ffmpeg both failed"
            )))
        }
        DynamicRtpAudioKind::Unknown { payload_type } => {
            // Never blindly prepend AAC-LC 48kHz stereo ADTS headers OR wrap arbitrary unknown
            // bytes as OggOpus merely because byte 0 looks like an Opus TOC. Require explicit
            // corroborating evidence (PT 111 or multi-packet 960/1920/2880 48 kHz Opus RTP
            // timestamp cadence) before attempting Opus decoding.
            if has_corroborated_opus_evidence(packets) {
                let packets_bg = packets.to_vec();
                let wav_out_owned = wav_out.to_path_buf();
                let in_mem = tokio::task::spawn_blocking(
                    move || -> ProtocolResult<Option<AudioDecodeReport>> {
                        if let Some(decoded) = decode_opus_rtp_in_memory(&packets_bg, None, 16_000)
                        {
                            let wav_bytes = encode_pcm16_wav(
                                decoded.sample_rate,
                                decoded.channels,
                                &decoded.samples,
                            );
                            write_owner_only_file(&wav_out_owned, &wav_bytes)?;
                            return Ok(Some(AudioDecodeReport {
                                decoder: "pure_rust_opus".to_owned(),
                                codec: decoded.codec,
                                sample_rate: decoded.sample_rate,
                                channels: decoded.channels,
                                sample_count: decoded.samples.len(),
                                wav_bytes: wav_bytes.len(),
                                wav_path: wav_out_owned.display().to_string(),
                            }));
                        }
                        Ok(None)
                    },
                )
                .await
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!("Opus decode task failed: {e}"))
                })??;
                if let Some(report) = in_mem {
                    return Ok(report);
                }

                tokio::fs::create_dir_all(work_dir).await?;
                let unique_id = uuid::Uuid::new_v4();
                let serial = u32::from_le_bytes([
                    unique_id.as_bytes()[0],
                    unique_id.as_bytes()[1],
                    unique_id.as_bytes()[2],
                    unique_id.as_bytes()[3],
                ]);
                let ogg_bytes = pack_rtp_opus_to_ogg(packets, None, serial);
                let ogg_path = work_dir.join(format!("rtp_audio_{unique_id}.ogg"));
                let ogg_path_w = ogg_path.clone();
                tokio::task::spawn_blocking(move || write_owner_only_file(&ogg_path_w, &ogg_bytes))
                    .await
                    .map_err(|e| {
                        ProtocolError::InvalidArgument(format!("Ogg write task failed: {e}"))
                    })??;
                let mut ffmpeg = Command::new("ffmpeg");
                #[cfg(windows)]
                ffmpeg.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
                let status = ffmpeg
                    .args([
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "ogg",
                        "-i",
                    ])
                    .arg(&ogg_path)
                    .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
                    .arg(wav_out)
                    .status()
                    .await;
                let _ = std::fs::remove_file(&ogg_path);
                if let Ok(st) = status {
                    if st.success() && wav_out.exists() {
                        enforce_owner_only_perms(wav_out);
                        return build_wav_report("ffmpeg_ogg_opus", "opus", wav_out);
                    }
                }
            }
            Err(ProtocolError::Unsupported(format!(
                "unable to decode dynamic RTP audio (PT={payload_type}): missing out-of-band SDP codec parameters (not ADTS-framed, RFC 3640 AAC-LC, or corroborated OggOpus; refusing to blindly assume AAC-LC 48kHz stereo or wrap uncorroborated bytes as OggOpus)"
            )))
        }
    }
}

async fn transcode_adts_file_to_wav(
    adts_path: &Path,
    wav_out: &Path,
    codec_label: &str,
) -> Option<AudioDecodeReport> {
    // 1. macOS built-in `/usr/bin/afconvert` (zero ffmpeg needed on macOS).
    #[cfg(target_os = "macos")]
    {
        if Path::new("/usr/bin/afconvert").exists() {
            let status = Command::new("/usr/bin/afconvert")
                .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
                .arg(adts_path)
                .arg(wav_out)
                .status()
                .await;
            if let Ok(st) = status {
                if st.success() && wav_out.exists() {
                    enforce_owner_only_perms(wav_out);
                    return build_wav_report("macos_afconvert", codec_label, wav_out).ok();
                }
            }
        }
    }

    // 2. `ffmpeg` fed the packetized `.adts.aac` container.
    let mut ffmpeg = Command::new("ffmpeg");
    #[cfg(windows)]
    ffmpeg.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let status = ffmpeg
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "aac",
            "-i",
        ])
        .arg(adts_path)
        .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(wav_out)
        .status()
        .await;
    if let Ok(st) = status {
        if st.success() && wav_out.exists() {
            enforce_owner_only_perms(wav_out);
            return build_wav_report("ffmpeg_adts", codec_label, wav_out).ok();
        }
    }
    None
}

fn build_wav_report(
    decoder: &str,
    codec: &str,
    wav_out: &Path,
) -> ProtocolResult<AudioDecodeReport> {
    let bytes = std::fs::read(wav_out)?;
    let (sample_rate, channels) = if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" {
        let ch = u16::from_le_bytes([bytes[22], bytes[23]]);
        let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        (sr, ch)
    } else {
        (16_000, 1)
    };
    let sample_count = bytes.len().saturating_sub(44) / 2;
    Ok(AudioDecodeReport {
        decoder: decoder.to_owned(),
        codec: codec.to_owned(),
        sample_rate,
        channels,
        sample_count,
        wav_bytes: bytes.len(),
        wav_path: wav_out.display().to_string(),
    })
}

fn write_owner_only_file(path: &Path, data: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        f.write_all(data)?;
        f.flush()
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, data)
    }
}

fn enforce_owner_only_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtp_pkt(seq: u16, pt: u8, payload: Vec<u8>) -> LiveAudioPacket {
        LiveAudioPacket {
            sequence_number: seq,
            timestamp: u32::from(seq) * 160,
            payload_type: pt,
            raw_rtp: payload.clone(),
            payload,
        }
    }

    #[test]
    fn decodes_g711_ulaw_and_alaw_accurately() {
        // ITU-T G.711 μ-law reference points:
        // 0xFF = +0, 0x7F = -0, 0x80 = +32124, 0x00 = -32124
        assert_eq!(decode_ulaw_sample(0xFF), 0);
        assert_eq!(decode_ulaw_sample(0x7F), 0);
        assert_eq!(decode_ulaw_sample(0x80), 32124);
        assert_eq!(decode_ulaw_sample(0x00), -32124);
        assert_eq!(decode_ulaw_sample(0xFE), 8);
        assert_eq!(decode_ulaw_sample(0x7E), -8);

        // ITU-T G.711 A-law reference points:
        // 0xD5 -> +8, 0x55 -> -8; 0xAA -> +32256, 0x2A -> -32256
        assert_eq!(decode_alaw_sample(0xD5), 8);
        assert_eq!(decode_alaw_sample(0x55), -8);
        assert_eq!(decode_alaw_sample(0xAA), 32256);
        assert_eq!(decode_alaw_sample(0x2A), -32256);

        // Decode PT 0 (PCMU) with 8 kHz -> 16 kHz upsampling
        let pkts = vec![
            rtp_pkt(2, RTP_PT_PCMU, vec![0x80, 0x00]),
            rtp_pkt(1, RTP_PT_PCMU, vec![0xFF, 0xFE]),
        ];
        let decoded = decode_rtp_audio_packets(&pkts, 16_000).unwrap();
        assert_eq!(decoded.codec, "pcmu");
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.samples.len(), 8);
        // Packet 1 came first after sequence reordering (0, ~4, 8, ...).
        assert_eq!(decoded.samples[0], 0);

        // Decode PT 8 (PCMA) at native 8 kHz
        let alaw_pkts = vec![rtp_pkt(1, RTP_PT_PCMA, vec![0xD5, 0x55, 0xAA, 0x2A])];
        let alaw = decode_rtp_audio_packets(&alaw_pkts, 0).unwrap();
        assert_eq!(alaw.codec, "pcma");
        assert_eq!(alaw.sample_rate, 8_000);
        assert_eq!(alaw.samples, vec![8, -8, 32256, -32256]);
    }

    #[test]
    fn decodes_ima_adpcm_dvi4_packets() {
        // Initial predictor = 1000 (0x03E8), step_index = 10 (step = 19), reserved = 0.
        // Nibbles: 0x3 (+(19>>3 + 19>>2 + 19>>1) = +(2+4+9)=+15 -> 1015, idx=10-1=9),
        //          0x8 (-(step[9]>>3) = -(17>>3) = -2 -> 1013, idx=9-1=8).
        let payload = vec![0x03, 0xE8, 10, 0x00, 0x38];
        let pkts = vec![rtp_pkt(1, RTP_PT_DVI4_8K, payload)];
        let decoded = decode_rtp_audio_packets(&pkts, 0).unwrap();
        assert_eq!(decoded.codec, "dvi4_8k");
        assert_eq!(decoded.sample_rate, 8_000);
        // Per RFC 3551 §4.5.1, the 4-byte DVI4 header carries only initial predictor state
        // (not an emitted sample); 1 nibble-pair byte yields exactly 2 PCM samples.
        assert_eq!(decoded.samples, vec![1015, 1013]);
    }

    #[test]
    fn decodes_l16_stereo_and_encodes_valid_wav() {
        // Stereo L16 big-endian: frame 0 = (1000, -1000) -> 0; frame 1 = (4000, 2000) -> 3000.
        let mut payload = Vec::new();
        for s in [1000i16, -1000, 4000, 2000] {
            payload.extend_from_slice(&s.to_be_bytes());
        }
        let pkts = vec![rtp_pkt(1, RTP_PT_L16_STEREO, payload)];
        let decoded = decode_rtp_audio_packets(&pkts, 0).unwrap();
        assert_eq!(decoded.codec, "l16_stereo");
        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.samples, vec![0, 3000]);

        let wav = encode_pcm16_wav(16_000, 1, &decoded.samples);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1); // mono
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 4);
        assert_eq!(wav.len(), 48);
    }

    #[test]
    fn synthesizes_rfc3640_and_raw_aac_into_7byte_0xfff1_adts_frames() {
        // RFC 3640 packet carrying 2 AUs: len=5 and len=3.
        // au_headers_length_bits = 32 (0x0020)
        // AU0 header = 5 << 3 = 0x0028, AU1 header = 3 << 3 = 0x0018
        let mut rfc3640_payload = vec![0x00, 0x20, 0x00, 0x28, 0x00, 0x18];
        let au0 = [0x21, 0x00, 0x49, 0x90, 0x02];
        let au1 = [0xAA, 0xBB, 0xCC];
        rfc3640_payload.extend_from_slice(&au0);
        rfc3640_payload.extend_from_slice(&au1);

        // Raw single-AU AAC packet (no RFC 3640 header)
        let raw_au = vec![0xDE, 0xAD, 0xBE, 0xEF];

        let pkts = vec![
            rtp_pkt(10, 96, rfc3640_payload),
            rtp_pkt(11, 96, raw_au.clone()),
        ];

        let adts = pack_rtp_aac_to_adts(&pkts, 48_000, 2);
        // Expected 3 ADTS frames: (7+5) + (7+3) + (7+4) = 12 + 10 + 11 = 33 bytes
        assert_eq!(adts.len(), 33);

        // Frame 0: sync 0xFFF1, length 12, payload au0
        assert_eq!(&adts[0..2], &[0xFF, 0xF1]);
        let len0 = (((adts[3] & 0x03) as usize) << 11)
            | ((adts[4] as usize) << 3)
            | (((adts[5] >> 5) & 0x07) as usize);
        assert_eq!(len0, 12);
        assert_eq!(&adts[7..12], &au0);

        // Frame 1: sync 0xFFF1, length 10, payload au1
        assert_eq!(&adts[12..14], &[0xFF, 0xF1]);
        let len1 = (((adts[15] & 0x03) as usize) << 11)
            | ((adts[16] as usize) << 3)
            | (((adts[17] >> 5) & 0x07) as usize);
        assert_eq!(len1, 10);
        assert_eq!(&adts[19..22], &au1);

        // Frame 2 (raw fallback): sync 0xFFF1, length 11, payload raw_au
        assert_eq!(&adts[22..24], &[0xFF, 0xF1]);
        let len2 = (((adts[25] & 0x03) as usize) << 11)
            | ((adts[26] as usize) << 3)
            | (((adts[27] >> 5) & 0x07) as usize);
        assert_eq!(len2, 11);
        assert_eq!(&adts[29..33], raw_au.as_slice());
    }

    #[tokio::test]
    async fn transcode_pure_rust_static_pt_writes_0600_wav() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("captured.wav");
        let pkts = vec![rtp_pkt(1, RTP_PT_PCMU, vec![0xFF, 0x80, 0x00, 0xFE])];

        let report = transcode_dynamic_rtp_to_wav_0600(&pkts, tmp.path(), &wav_path)
            .await
            .unwrap();
        assert_eq!(report.decoder, "pure_rust");
        assert_eq!(report.codec, "pcmu");
        assert_eq!(report.sample_rate, 16_000);
        assert_eq!(report.channels, 1);
        assert!(wav_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&wav_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    fn rtp_pkt_ts(seq: u16, ts: u32, pt: u8, payload: Vec<u8>) -> LiveAudioPacket {
        LiveAudioPacket {
            sequence_number: seq,
            timestamp: ts,
            payload_type: pt,
            raw_rtp: payload.clone(),
            payload,
        }
    }

    #[test]
    fn packs_opus_rtp_into_valid_ogg_opus_with_opus_head_tags_and_crc32() {
        // RFC 6716 Opus SILK-only 20ms mono (config=9 => 0x48) and CELT 20ms stereo (config=31, stereo=1, code=0 => 0xFC)
        let pkt1_payload = vec![0x48, 0x01, 0x02, 0x03, 0x04];
        let pkt2_payload = vec![0xFC, 0xFF, 0xFE];
        // Also test a 255-byte payload to verify RFC 3533 terminating 0-byte lacing!
        let mut pkt3_payload = vec![0xFC; 255];
        pkt3_payload[1] = 0xAA;

        let pkts = vec![
            rtp_pkt_ts(2, 960, 111, pkt2_payload.clone()),
            rtp_pkt_ts(1, 0, 111, pkt1_payload.clone()),
            rtp_pkt_ts(3, 1920, 111, pkt3_payload.clone()),
        ];

        assert_eq!(
            detect_dynamic_rtp_audio_codec(&pkts),
            DynamicRtpAudioKind::Opus { channels: 2 }
        );

        let ogg = pack_rtp_opus_to_ogg(&pkts, None, 0x1234_5678);
        assert!(ogg.starts_with(b"OggS"), "OggOpus must start with OggS");
        assert!(
            verify_ogg_crc(&ogg),
            "every Ogg page must pass RFC 3533 CRC-32 check"
        );

        // Page 0: BOS flag (0x02), OpusHead header (19 bytes), 2 channels, 48000 Hz.
        assert_eq!(ogg[5], 0x02);
        assert_eq!(&ogg[28..36], b"OpusHead");
        assert_eq!(ogg[36], 1); // version
        assert_eq!(ogg[37], 2); // stereo detected from pkt2/pkt3
        assert_eq!(
            u32::from_le_bytes([ogg[40], ogg[41], ogg[42], ogg[43]]),
            48_000
        );

        // Page 1: OpusTags comment header.
        let p0_end = 27 + usize::from(ogg[26]) + 19;
        assert_eq!(&ogg[p0_end..p0_end + 4], b"OggS");
        assert_eq!(ogg[p0_end + 5], 0x00);
        let tags_off = p0_end + 27 + usize::from(ogg[p0_end + 26]);
        assert_eq!(&ogg[tags_off..tags_off + 8], b"OpusTags");

        // Verify final page has EOS flag (0x04) and cumulative granule = 960 * 3 = 2880.
        let mut cursor = 0usize;
        let mut last_flags = 0u8;
        let mut last_granule = 0u64;
        let mut page_count = 0usize;
        while cursor < ogg.len() {
            assert_eq!(&ogg[cursor..cursor + 4], b"OggS");
            last_flags = ogg[cursor + 5];
            last_granule = u64::from_le_bytes(ogg[cursor + 6..cursor + 14].try_into().unwrap());
            let segs = usize::from(ogg[cursor + 26]);
            let body_len: usize = ogg[cursor + 27..cursor + 27 + segs]
                .iter()
                .map(|&b| usize::from(b))
                .sum();
            cursor += 27 + segs + body_len;
            page_count += 1;
        }
        assert_eq!(page_count, 5); // OpusHead + OpusTags + 3 Opus packets
        assert_eq!(
            last_flags & 0x04,
            0x04,
            "final Ogg page must carry EOS flag"
        );
        assert_eq!(last_granule, 2_880);

        // Flipping 1 byte MUST fail CRC verification!
        let mut corrupted = ogg.clone();
        let last_idx = corrupted.len() - 1;
        corrupted[last_idx] ^= 0x01;
        assert!(
            !verify_ogg_crc(&corrupted),
            "1-byte mutation must fail RFC 3533 Ogg CRC-32 verification"
        );
    }

    #[tokio::test]
    async fn detects_aac_eld_and_adts_params_honestly_without_blind_adts_wrapping() {
        // 1. RFC 3640 AAC-ELD (480 samples/AU timestamp cadence) -> AacEld, rejected cleanly.
        let mut eld_payload = vec![0x00, 0x10, 0x00, 0x20]; // 1 AU of 4 bytes
        eld_payload.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let eld_pkts = vec![
            rtp_pkt_ts(1, 0, 96, eld_payload.clone()),
            rtp_pkt_ts(2, 480, 96, eld_payload),
        ];
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&eld_pkts),
            DynamicRtpAudioKind::AacEld { frame_samples: 480 }
        );
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("eld.wav");
        let err = transcode_dynamic_rtp_to_wav_0600(&eld_pkts, tmp.path(), &wav_path)
            .await
            .unwrap_err();
        assert!(matches!(err, ProtocolError::Unsupported(_)));
        assert!(
            err.to_string().contains("AAC-ELD"),
            "expected honest AAC-ELD error, got: {err}"
        );

        // 2. Raw AAC-ELD (512 samples/frame, non-Opus cadence) -> AacEld(512).
        let raw_eld = vec![
            rtp_pkt_ts(10, 1000, 97, vec![0x03, 0x00, 0xAA, 0xBB]), // invalid Opus code-3 count=0
            rtp_pkt_ts(11, 1512, 97, vec![0x03, 0x00, 0xCC, 0xDD]),
        ];
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&raw_eld),
            DynamicRtpAudioKind::AacEld { frame_samples: 512 }
        );

        // 3. Already-ADTS AAC with 44.1 kHz mono parses exact parameters (not hardcoded 48 kHz stereo!).
        let au = [0x21, 0x00, 0x49, 0x90];
        let mut adts_frame = build_adts_header(au.len(), 44_100, 1).to_vec();
        adts_frame.extend_from_slice(&au);
        let adts_pkts = vec![rtp_pkt_ts(1, 0, 96, adts_frame)];
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&adts_pkts),
            DynamicRtpAudioKind::AacAdts {
                profile: 1,
                sample_rate: 44_100,
                channels: 1,
            }
        );

        // 4. Unidentified non-Opus dynamic RTP payload is NOT blindly wrapped as AAC-LC 48kHz stereo.
        let unknown_pkts = vec![rtp_pkt_ts(1, 0, 99, vec![0x03, 0x00, 0x12, 0x34])];
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&unknown_pkts),
            DynamicRtpAudioKind::Unknown { payload_type: 99 }
        );
        let unknown_err = transcode_dynamic_rtp_to_wav_0600(
            &unknown_pkts,
            tmp.path(),
            &tmp.path().join("unknown.wav"),
        )
        .await
        .unwrap_err();
        assert!(matches!(unknown_err, ProtocolError::Unsupported(_)));
        assert!(
            unknown_err
                .to_string()
                .contains("refusing to blindly assume AAC-LC")
        );

        // 5. Random non-Opus bytes whose leading byte happens to pass `opus_packet_toc_info`
        //    (e.g. 0x48 on PT 98 without PT 111 or 960/1920/2880 cadence) MUST NOT be wrapped
        //    as OggOpus or piped to ffmpeg!
        let single_random = vec![rtp_pkt_ts(1, 0, 98, vec![0x48, 0xDE, 0xAD, 0xBE, 0xEF])];
        assert!(opus_packet_toc_info(&single_random[0].payload).is_some());
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&single_random),
            DynamicRtpAudioKind::Unknown { payload_type: 98 }
        );
        assert!(
            !has_corroborated_opus_evidence(&single_random),
            "single random non-PT-111 packet must NOT qualify as corroborated Opus"
        );
        let untouched_work_dir = tmp.path().join("must_not_be_created");
        let random_err = transcode_dynamic_rtp_to_wav_0600(
            &single_random,
            &untouched_work_dir,
            &tmp.path().join("random.wav"),
        )
        .await
        .unwrap_err();
        assert!(matches!(random_err, ProtocolError::Unsupported(_)));
        assert!(
            !untouched_work_dir.exists(),
            "Unknown uncorroborated payload must not create Ogg scratch dir or invoke ffmpeg"
        );

        // Multi-packet non-Opus cadence (1024 ticks != 960/1920/2880) also rejected without OggOpus.
        let wrong_cadence = vec![
            rtp_pkt_ts(1, 0, 98, vec![0x48, 0x11, 0x22, 0x33]),
            rtp_pkt_ts(2, 1024, 98, vec![0x48, 0x44, 0x55, 0x66]),
        ];
        assert!(!has_corroborated_opus_evidence(&wrong_cadence));
        assert_eq!(
            detect_dynamic_rtp_audio_codec(&wrong_cadence),
            DynamicRtpAudioKind::Unknown { payload_type: 98 }
        );
    }

    fn decode_hex_bytes(hex: &str) -> Vec<u8> {
        let b = hex.as_bytes();
        (0..b.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn decodes_real_adts_aac_in_process_without_temp_files_or_subprocesses() {
        // 3 real 48kHz stereo ADTS AAC-LC frames encoding a 440Hz sine tone.
        let adts = decode_hex_bytes(
            "fff14c80117ffcde02004c61766336322e31312e3130300042501fffffe00a4b4a3b4c41d13eb278d4f5f56d54b91722392249f1700c2bb9d2d5059eb28c5bf01bb6157e7a28c7845a1b4b037c18181819103031b060606448911b366c181912206366cd9b448914b29b8a28a28a28a2a41be9bc3a27d64f1a9ebeadaa9722e44724491700000000000070\
             fff14c801cfffc214a6cfe1f87e1f84c592bb2c97564bab29d37fbf9d5b6f5739ffe3f7f3ad71abd7edffc7efe75ae357af7ffe9f8f3ad6b5ab1b53b36eb9e798091b4a4f4b5ace54cfcee7fd092d6d4060dd03e942be940fa7d35980fa7d3e9401f4fa7d3581f4fa7d35d06007d3e9f4d666c00451a021b7a64120a279dd75a6239aac4421899f2899f2899f2f9444c1f2f9718983e5f2e24c1f2f97ca288801f2f97cb8c51000950e584fc079c59c0909090909090909090909090939303b60ef83be0ef8dfefe756dad5ce7ff8fdfceb415ffc7efe75a0e3ffa7e3ceb400000000000000038\
             fff14c800fbffc2178cffffff0009667127502427dbfbff3c5ebae27522e5cd48e2b92d57ed4036a719a0b7163cf1f0c719a666427ae491dc0d99a666477dfde13fc7c363dfde11f1f1987bfbc27c9f0da5d44d9fc3b268c04c913c1d4abaf3b2586faaf113edfdff9e2f5d713a9172e6a4715c96ab400000000000070",
        );
        let pkts = vec![rtp_pkt_ts(1, 0, 96, adts)];
        let tmp = tempfile::tempdir().unwrap();
        let untouched_work_dir = tmp.path().join("scratch_must_not_exist");
        let wav_out = tmp.path().join("aac_inproc.wav");

        let report = transcode_dynamic_rtp_to_wav_0600(&pkts, &untouched_work_dir, &wav_out)
            .await
            .unwrap();
        assert_eq!(report.decoder, "pure_rust_symphonia_aac");
        assert_eq!(report.sample_rate, 16_000);
        assert_eq!(report.channels, 1);
        assert!(
            report.sample_count > 500,
            "got {} samples",
            report.sample_count
        );
        assert!(
            !untouched_work_dir.exists(),
            "in-process AAC decode must not create temp scratch directory"
        );
        assert!(wav_out.exists());
    }

    #[tokio::test]
    async fn decodes_real_opus_rtp_in_process_without_temp_files_or_subprocesses() {
        // 3 real 20ms stereo Opus RTP frames encoding a 440Hz sine tone.
        let p0 = decode_hex_bytes(
            "7c87fcb4b5637b83f5b00029aa3022dd42762d8fe6c9f63506f0ba3127f8178c1ffc904fbf8070a747096349e93e91313b97a82991ced610dd94edc2a2f08e26c19988ab119e4ce78ed37893d0f34672b4660ed0",
        );
        let p1 = decode_hex_bytes(
            "7c87ff32bf1542d650efb73b6c26830cd3e58080dfcfc30135f7a37e577e153c41d0df7437b2fe419bd8247939caf27f2cca7ab56abbe744d9aa491dbd8a66a2db244da2312d3de2e33b299d247e45",
        );
        let p2 = decode_hex_bytes(
            "7c880261fb077865ec87053528ffe7a212dc035e6b6cb66748b0a76414c0ba1d4a4cdf4475f078dc327b60a299bd488999b14d66e36ffa65bf4203c55a0bdd063a184f0c9a",
        );
        let pkts = vec![
            rtp_pkt_ts(2, 960, 111, p1),
            rtp_pkt_ts(1, 0, 111, p0),
            rtp_pkt_ts(3, 1920, 111, p2),
        ];
        let tmp = tempfile::tempdir().unwrap();
        let untouched_work_dir = tmp.path().join("scratch_must_not_exist");
        let wav_out = tmp.path().join("opus_inproc.wav");

        let report = transcode_dynamic_rtp_to_wav_0600(&pkts, &untouched_work_dir, &wav_out)
            .await
            .unwrap();
        assert_eq!(report.decoder, "pure_rust_opus");
        assert_eq!(report.codec, "opus");
        assert_eq!(report.sample_rate, 16_000);
        assert_eq!(report.channels, 1);
        // 3 * 20ms @ 16 kHz = 960 samples
        assert_eq!(report.sample_count, 960);
        assert!(
            !untouched_work_dir.exists(),
            "in-process Opus decode must not create temp scratch directory"
        );
        assert!(wav_out.exists());
    }
}
