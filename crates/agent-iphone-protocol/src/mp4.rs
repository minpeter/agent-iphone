// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HyunSeob (adapted from HyunSeob/iphone-cli; remains under the MIT License)

//! Pure-Rust zero-ffmpeg HEVC Annex-B / NAL → ISO-BMFF MP4 muxer.
//!
//! 1:1 port of `src/agent_iphone/mp4.py` (originally from `HyunSeob/iphone-cli`, MIT),
//! writing standard `ftyp`, `mdat` (32-bit or 64-bit `largesize` past 4 GiB), and `moov`
//! (`hvc1` + `hvcC` + `stco`/`co64`) atomically via `<path>.part` -> rename.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{ProtocolError, ProtocolResult};

pub const NAL_VPS: u8 = 32;
pub const NAL_SPS: u8 = 33;
pub const NAL_PPS: u8 = 34;
pub const NAL_AUD: u8 = 35;

/// Apple CoreDevice `DisplayService` HEVC RTP media clock (24 kHz, measured against iOS 27+
/// RTCP Sender Reports — NOT 90 kHz, which caused 3.75x sped-up recordings).
pub const DEFAULT_TIMESCALE: u32 = 24_000;
pub const DEFAULT_CHUNK_SAMPLES: usize = 30;
const EPOCH_1904: u64 = 2_082_844_800;
const MDAT_HEADER_SIZE: u64 = 16;
const MP4_WRITER_BUF_BYTES: usize = 64 * 1024;

/// Compute the forward 32-bit RTP timestamp delta between consecutive frames,
/// guarding against backwards/reordered timestamps (`delta > u32::MAX / 2 => 1`)
/// and zero deltas (`delta == 0 => 1`) while cleanly handling 32-bit wraparound.
pub const fn guarded_rtp_timestamp_delta(prev_ts: u32, cur_ts: u32) -> u32 {
    let delta = cur_ts.wrapping_sub(prev_ts);
    if delta == 0 || delta > u32::MAX / 2 {
        1
    } else {
        delta
    }
}

/// Convert a wall-clock duration into MP4 media ticks at `timescale` Hz (clamped to `>= 1`).
pub fn ticks_from_duration(elapsed: std::time::Duration, timescale: u32) -> u32 {
    let ticks = elapsed.as_nanos().saturating_mul(u128::from(timescale)) / 1_000_000_000;
    (ticks.min(u128::from(u32::MAX)) as u32).max(1)
}

/// HEVC NAL unit type from the first header byte.
pub fn nal_type(nal: &[u8]) -> u8 {
    (nal[0] >> 1) & 0x3F
}

/// True for IRAP pictures (BLA/IDR/CRA, types 16..=23).
pub fn is_keyframe_nal(kind: u8) -> bool {
    (16..=23).contains(&kind)
}

/// Split an Annex-B byte stream (`00 00 01` or `00 00 00 01` start codes) into raw NAL slices.
pub fn split_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, 3));
                i += 3;
                continue;
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nals = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let (sc_pos, sc_len) = starts[idx];
        let payload_start = sc_pos + sc_len;
        let payload_end = if idx + 1 < starts.len() {
            starts[idx + 1].0
        } else {
            data.len()
        };
        if payload_end > payload_start {
            nals.push(&data[payload_start..payload_end]);
        }
    }
    nals
}

/// Strip HEVC emulation prevention bytes (`00 00 03` -> `00 00`).
pub fn remove_emulation_prevention(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        if i + 2 < data.len() && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    out
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    limit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            limit: data.len() * 8,
        }
    }

    fn bits(&mut self, count: usize) -> ProtocolResult<u64> {
        if count > 64 || self.pos + count > self.limit {
            return Err(ProtocolError::Mp4("the parameter set is cut short".into()));
        }
        let mut value = 0u64;
        for _ in 0..count {
            let bit = u64::from((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1);
            value = (value << 1) | bit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn flag(&mut self) -> ProtocolResult<bool> {
        Ok(self.bits(1)? == 1)
    }

    fn skip(&mut self, count: usize) -> ProtocolResult<()> {
        if self.pos + count > self.limit {
            return Err(ProtocolError::Mp4("the parameter set is cut short".into()));
        }
        self.pos += count;
        Ok(())
    }

    fn ue(&mut self) -> ProtocolResult<u32> {
        let mut zeros = 0usize;
        while self.bits(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(ProtocolError::Mp4("an Exp-Golomb code is too long".into()));
            }
        }
        let rest = if zeros > 0 { self.bits(zeros)? } else { 0 };
        Ok(((1u64 << zeros) - 1 + rest) as u32)
    }
}

/// Parsed HEVC Sequence Parameter Set fields required for `hvcC` and `hvc1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpsInfo {
    pub width: u16,
    pub height: u16,
    pub coded_width: u32,
    pub coded_height: u32,
    pub chroma_format_idc: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub profile_space: u8,
    pub tier_flag: u8,
    pub profile_idc: u8,
    pub profile_compatibility_flags: u32,
    pub constraint_indicator_flags: u64,
    pub level_idc: u8,
    pub max_sub_layers: u8,
    pub temporal_id_nesting: bool,
}

fn skip_sub_layer_ptl(r: &mut BitReader<'_>, max_sub_layers_minus1: usize) -> ProtocolResult<()> {
    let mut profile_present = Vec::with_capacity(max_sub_layers_minus1);
    let mut level_present = Vec::with_capacity(max_sub_layers_minus1);
    for _ in 0..max_sub_layers_minus1 {
        profile_present.push(r.flag()?);
        level_present.push(r.flag()?);
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            r.bits(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 {
        if profile_present[i] {
            r.skip(88)?;
        }
        if level_present[i] {
            r.bits(8)?;
        }
    }
    Ok(())
}

/// Parse an HEVC SPS NAL unit (including its 2-byte NAL header).
pub fn parse_sps(sps: &[u8]) -> ProtocolResult<SpsInfo> {
    if sps.len() < 3 || nal_type(sps) != NAL_SPS {
        return Err(ProtocolError::Mp4("not an SPS NAL unit".into()));
    }
    let rbsp = remove_emulation_prevention(&sps[2..]);
    let mut r = BitReader::new(&rbsp);
    r.bits(4)?; // sps_video_parameter_set_id
    let max_sub_layers_minus1 = r.bits(3)? as usize;
    let temporal_id_nesting = r.flag()?;
    let profile_space = r.bits(2)? as u8;
    let tier_flag = r.bits(1)? as u8;
    let profile_idc = r.bits(5)? as u8;
    let compat = r.bits(32)? as u32;
    let constraint = r.bits(48)?;
    let level_idc = r.bits(8)? as u8;
    skip_sub_layer_ptl(&mut r, max_sub_layers_minus1)?;
    let _sps_id = r.ue()?;
    let chroma_format_idc = r.ue()? as u8;
    if chroma_format_idc > 3 {
        return Err(ProtocolError::Mp4("chroma_format_idc out of range".into()));
    }
    let separate_colour_plane = if chroma_format_idc == 3 {
        r.flag()?
    } else {
        false
    };
    let coded_width = r.ue()?;
    let coded_height = r.ue()?;
    let (left, right, top, bottom) = if r.flag()? {
        (r.ue()?, r.ue()?, r.ue()?, r.ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let bit_depth_luma = (r.ue()? + 8) as u8;
    let bit_depth_chroma = (r.ue()? + 8) as u8;

    let (sub_w, sub_h) = if separate_colour_plane {
        (1, 1)
    } else {
        match chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        }
    };
    let crop_w = sub_w * (left + right);
    let crop_h = sub_h * (top + bottom);
    if coded_width == 0 || coded_height == 0 || crop_w >= coded_width || crop_h >= coded_height {
        return Err(ProtocolError::Mp4("the SPS gives no picture size".into()));
    }
    let width = coded_width - crop_w;
    let height = coded_height - crop_h;
    if width > u32::from(u16::MAX) || height > u32::from(u16::MAX) {
        return Err(ProtocolError::Mp4(
            "the picture is too large for an MP4 sample entry".into(),
        ));
    }

    Ok(SpsInfo {
        width: width as u16,
        height: height as u16,
        coded_width,
        coded_height,
        chroma_format_idc,
        bit_depth_luma,
        bit_depth_chroma,
        profile_space,
        tier_flag,
        profile_idc,
        profile_compatibility_flags: compat,
        constraint_indicator_flags: constraint,
        level_idc,
        max_sub_layers: (max_sub_layers_minus1 + 1) as u8,
        temporal_id_nesting,
    })
}

/// Build an `HEVCDecoderConfigurationRecord` (`hvcC` payload, ISO/IEC 14496-15 §8.3.3.1).
pub fn build_hvcc(
    vps: &[u8],
    sps: &[u8],
    pps: &[u8],
    info: Option<&SpsInfo>,
) -> ProtocolResult<Vec<u8>> {
    let owned_info;
    let info = match info {
        Some(i) => i,
        None => {
            owned_info = parse_sps(sps)?;
            &owned_info
        }
    };
    let mut rec = Vec::with_capacity(48 + vps.len() + sps.len() + pps.len());
    rec.push(1); // configurationVersion
    rec.push(
        ((info.profile_space & 3) << 6) | ((info.tier_flag & 1) << 5) | (info.profile_idc & 0x1F),
    );
    rec.extend_from_slice(&info.profile_compatibility_flags.to_be_bytes());
    let c_bytes = info.constraint_indicator_flags.to_be_bytes();
    rec.extend_from_slice(&c_bytes[2..8]); // 48-bit big endian
    rec.push(info.level_idc);
    rec.extend_from_slice(&0xF000u16.to_be_bytes());
    rec.push(0xFC);
    rec.push(0xFC | (info.chroma_format_idc & 3));
    rec.push(0xF8 | ((info.bit_depth_luma.saturating_sub(8)) & 7));
    rec.push(0xF8 | ((info.bit_depth_chroma.saturating_sub(8)) & 7));
    rec.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate
    rec.push(((info.max_sub_layers & 7) << 3) | (u8::from(info.temporal_id_nesting) << 2) | 3);
    rec.push(3); // numOfArrays

    for (kind, nal) in [(NAL_VPS, vps), (NAL_SPS, sps), (NAL_PPS, pps)] {
        if nal.len() > usize::from(u16::MAX) {
            return Err(ProtocolError::Mp4(
                "a parameter set is too long for hvcC".into(),
            ));
        }
        rec.push(0x80 | kind);
        rec.extend_from_slice(&1u16.to_be_bytes());
        rec.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        rec.extend_from_slice(nal);
    }
    Ok(rec)
}

/// Complete VPS/SPS/PPS set extracted from the stream's first keyframe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterSets {
    pub vps: Vec<u8>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
    pub info: SpsInfo,
}

impl ParameterSets {
    pub fn width(&self) -> u16 {
        self.info.width
    }

    pub fn height(&self) -> u16 {
        self.info.height
    }

    pub fn from_nals<'a>(nals: impl IntoIterator<Item = &'a [u8]>) -> Option<Self> {
        let mut vps = None;
        let mut sps = None;
        let mut pps = None;
        for nal in nals {
            if nal.len() < 2 {
                continue;
            }
            match nal_type(nal) {
                NAL_VPS if vps.is_none() => vps = Some(nal.to_vec()),
                NAL_SPS if sps.is_none() => sps = Some(nal.to_vec()),
                NAL_PPS if pps.is_none() => pps = Some(nal.to_vec()),
                _ => {}
            }
        }
        let (vps, sps, pps) = (vps?, sps?, pps?);
        let info = parse_sps(&sps).ok()?;
        Some(Self {
            vps,
            sps,
            pps,
            info,
        })
    }

    pub fn hvcc(&self) -> ProtocolResult<Vec<u8>> {
        build_hvcc(&self.vps, &self.sps, &self.pps, Some(&self.info))
    }
}

/// Convert an access unit's NALs into a length-prefixed MP4 sample (excluding VPS/SPS/PPS/AUD).
pub fn sample_from_nals<'a>(nals: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        if nal.len() < 2 {
            continue;
        }
        let kind = nal_type(nal);
        if (NAL_VPS..=NAL_AUD).contains(&kind) {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

pub fn make_box(kind: &[u8; 4], payloads: &[&[u8]]) -> Vec<u8> {
    let body_len: usize = payloads.iter().map(|p| p.len()).sum();
    let total = 8u64 + body_len as u64;
    let mut out = Vec::with_capacity(if total > u64::from(u32::MAX) { 16 } else { 8 } + body_len);
    if total > u64::from(u32::MAX) {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(total + 8).to_be_bytes());
    } else {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(kind);
    }
    for p in payloads {
        out.extend_from_slice(p);
    }
    out
}

pub fn make_full_box(kind: &[u8; 4], version: u8, flags: u32, payloads: &[&[u8]]) -> Vec<u8> {
    let vf = ((u32::from(version)) << 24) | (flags & 0x00FF_FFFF);
    let vf_bytes = vf.to_be_bytes();
    let mut all = Vec::with_capacity(payloads.len() + 1);
    all.push(&vf_bytes[..]);
    all.extend_from_slice(payloads);
    make_box(kind, &all)
}

const IDENTITY_MATRIX: [i32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

/// Compute the 3x3 fixed-point track transformation matrix for clockwise rotation.
pub fn rotation_matrix(rotation: u16, width: u16, height: u16) -> ProtocolResult<[i32; 9]> {
    let one = 0x0001_0000i32;
    let w = i32::from(width) * one;
    let h = i32::from(height) * one;
    let (a, b, c, d, tx, ty) = match rotation {
        0 => (one, 0, 0, one, 0, 0),
        90 => (0, one, -one, 0, h, 0),
        180 => (-one, 0, 0, -one, w, h),
        270 => (0, -one, one, 0, 0, w),
        _ => {
            return Err(ProtocolError::Mp4(
                "rotation must be 0, 90, 180 or 270".into(),
            ));
        }
    };
    Ok([a, b, 0, c, d, 0, tx, ty, 0x4000_0000])
}

fn matrix_bytes(m: &[i32; 9]) -> [u8; 36] {
    let mut out = [0u8; 36];
    for (i, v) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn ftyp_box() -> Vec<u8> {
    make_box(
        b"ftyp",
        &[b"isom", &0x200u32.to_be_bytes(), b"isom", b"iso2", b"mp41"],
    )
}

fn run_lengths(values: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &v in values {
        if let Some(last) = runs.last_mut() {
            if last.1 == v {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, v));
    }
    runs
}

/// Build `stco` (32-bit offsets) or `co64` (64-bit offsets when any offset exceeds 4 GiB).
pub fn chunk_offset_box(offsets: &[u64]) -> Vec<u8> {
    let use_64 = offsets.iter().any(|&o| o > u64::from(u32::MAX));
    let count = (offsets.len() as u32).to_be_bytes();
    if use_64 {
        let mut body = Vec::with_capacity(offsets.len() * 8);
        for &o in offsets {
            body.extend_from_slice(&o.to_be_bytes());
        }
        make_full_box(b"co64", 0, 0, &[&count, &body])
    } else {
        let mut body = Vec::with_capacity(offsets.len() * 4);
        for &o in offsets {
            body.extend_from_slice(&(o as u32).to_be_bytes());
        }
        make_full_box(b"stco", 0, 0, &[&count, &body])
    }
}

fn hvc1_entry(params: &ParameterSets) -> ProtocolResult<Vec<u8>> {
    let mut visual = Vec::with_capacity(78);
    visual.extend_from_slice(&[0u8; 6]);
    visual.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    visual.extend_from_slice(&[0u8; 16]);
    visual.extend_from_slice(&params.width().to_be_bytes());
    visual.extend_from_slice(&params.height().to_be_bytes());
    visual.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
    visual.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    visual.extend_from_slice(&0u32.to_be_bytes());
    visual.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    let mut compressor = [0u8; 32];
    let label = b"\x0bHEVC Coding";
    compressor[..label.len()].copy_from_slice(label);
    visual.extend_from_slice(&compressor);
    visual.extend_from_slice(&0x0018u16.to_be_bytes());
    visual.extend_from_slice(&(-1i16).to_be_bytes());

    let hvcc = make_box(b"hvcC", &[&params.hvcc()?]);
    Ok(make_box(b"hvc1", &[&visual, &hvcc]))
}

fn pack_times(version: u8, t: u64) -> Vec<u8> {
    let mut out = Vec::new();
    if version == 1 {
        out.extend_from_slice(&t.to_be_bytes());
        out.extend_from_slice(&t.to_be_bytes());
    } else {
        out.extend_from_slice(&(t as u32).to_be_bytes());
        out.extend_from_slice(&(t as u32).to_be_bytes());
    }
    out
}

/// Build the complete `moov` box for a single HEVC video track.
#[allow(clippy::too_many_arguments)]
pub fn build_moov(
    params: &ParameterSets,
    sample_sizes: &[u32],
    durations: &[u32],
    sync_samples: &[u32],
    chunk_offsets: &[u64],
    chunk_sample_counts: &[u32],
    timescale: u32,
    rotation: u16,
    creation_unix_secs: Option<u64>,
) -> ProtocolResult<Vec<u8>> {
    if sample_sizes.len() != durations.len() {
        return Err(ProtocolError::Mp4(
            "one duration per sample required".into(),
        ));
    }
    let total_chunk_samples: usize = chunk_sample_counts.iter().map(|&c| c as usize).sum();
    if chunk_offsets.len() != chunk_sample_counts.len() || total_chunk_samples != sample_sizes.len()
    {
        return Err(ProtocolError::Mp4(
            "the chunks must hold every sample".into(),
        ));
    }
    if timescale == 0 {
        return Err(ProtocolError::Mp4("timescale must be > 0".into()));
    }
    let matrix = rotation_matrix(rotation, params.width(), params.height())?;
    let unix_secs = creation_unix_secs.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    });
    let now = unix_secs + EPOCH_1904;
    let media_duration: u64 = durations.iter().map(|&d| u64::from(d)).sum();
    let movie_timescale = 1000u32;
    let movie_duration = (media_duration * u64::from(movie_timescale) + u64::from(timescale) / 2)
        / u64::from(timescale);
    let times_v = u8::from(now > u64::from(u32::MAX));
    let mvhd_v = u8::from(times_v == 1 || movie_duration > u64::from(u32::MAX));
    let mdhd_v = u8::from(times_v == 1 || media_duration > u64::from(u32::MAX));

    let mvhd_dur = if mvhd_v == 1 {
        movie_duration.to_be_bytes().to_vec()
    } else {
        (movie_duration as u32).to_be_bytes().to_vec()
    };
    let mvhd = make_full_box(
        b"mvhd",
        mvhd_v,
        0,
        &[
            &pack_times(mvhd_v, now),
            &movie_timescale.to_be_bytes(),
            &mvhd_dur,
            &0x0001_0000u32.to_be_bytes(),
            &0x0100u16.to_be_bytes(),
            &[0u8; 10],
            &matrix_bytes(&IDENTITY_MATRIX),
            &[0u8; 24],
            &2u32.to_be_bytes(),
        ],
    );

    let tkhd = make_full_box(
        b"tkhd",
        mvhd_v,
        0x000003,
        &[
            &pack_times(mvhd_v, now),
            &1u32.to_be_bytes(),
            &0u32.to_be_bytes(),
            &mvhd_dur,
            &[0u8; 8],
            &[0u8; 8],
            &matrix_bytes(&matrix),
            &(u32::from(params.width()) << 16).to_be_bytes(),
            &(u32::from(params.height()) << 16).to_be_bytes(),
        ],
    );

    let mdhd_dur = if mdhd_v == 1 {
        media_duration.to_be_bytes().to_vec()
    } else {
        (media_duration as u32).to_be_bytes().to_vec()
    };
    let mdhd = make_full_box(
        b"mdhd",
        mdhd_v,
        0,
        &[
            &pack_times(mdhd_v, now),
            &timescale.to_be_bytes(),
            &mdhd_dur,
            &0x55C4u16.to_be_bytes(),
            &0u16.to_be_bytes(),
        ],
    );

    let hdlr = make_full_box(
        b"hdlr",
        0,
        0,
        &[&0u32.to_be_bytes(), b"vide", &[0u8; 12], b"VideoHandler\0"],
    );
    let vmhd = make_full_box(b"vmhd", 0, 1, &[&[0u8; 8]]);
    let url = make_full_box(b"url ", 0, 1, &[]);
    let dref = make_full_box(b"dref", 0, 0, &[&1u32.to_be_bytes(), &url]);
    let dinf = make_box(b"dinf", &[&dref]);

    let hvc1 = hvc1_entry(params)?;
    let stsd = make_full_box(b"stsd", 0, 0, &[&1u32.to_be_bytes(), &hvc1]);

    let runs = run_lengths(durations);
    let mut stts_body = Vec::with_capacity(runs.len() * 8);
    for (n, d) in &runs {
        stts_body.extend_from_slice(&n.to_be_bytes());
        stts_body.extend_from_slice(&d.to_be_bytes());
    }
    let stts = make_full_box(
        b"stts",
        0,
        0,
        &[&(runs.len() as u32).to_be_bytes(), &stts_body],
    );

    let mut stss_body = Vec::with_capacity(sync_samples.len() * 4);
    for &s in sync_samples {
        stss_body.extend_from_slice(&s.to_be_bytes());
    }
    let stss = make_full_box(
        b"stss",
        0,
        0,
        &[&(sync_samples.len() as u32).to_be_bytes(), &stss_body],
    );

    let mut stsc_entries: Vec<(u32, u32)> = Vec::new();
    for (idx, &count) in chunk_sample_counts.iter().enumerate() {
        if stsc_entries.last().map(|e| e.1) != Some(count) {
            stsc_entries.push(((idx + 1) as u32, count));
        }
    }
    let mut stsc_body = Vec::with_capacity(stsc_entries.len() * 12);
    for (first, count) in &stsc_entries {
        stsc_body.extend_from_slice(&first.to_be_bytes());
        stsc_body.extend_from_slice(&count.to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
    }
    let stsc = make_full_box(
        b"stsc",
        0,
        0,
        &[&(stsc_entries.len() as u32).to_be_bytes(), &stsc_body],
    );

    let mut stsz_body = Vec::with_capacity(sample_sizes.len() * 4);
    for &sz in sample_sizes {
        stsz_body.extend_from_slice(&sz.to_be_bytes());
    }
    let stsz = make_full_box(
        b"stsz",
        0,
        0,
        &[
            &0u32.to_be_bytes(),
            &(sample_sizes.len() as u32).to_be_bytes(),
            &stsz_body,
        ],
    );

    let stco = chunk_offset_box(chunk_offsets);
    let stbl = make_box(b"stbl", &[&stsd, &stts, &stss, &stsc, &stsz, &stco]);
    let minf = make_box(b"minf", &[&vmhd, &dinf, &stbl]);
    let mdia = make_box(b"mdia", &[&mdhd, &hdlr, &minf]);
    let trak = make_box(b"trak", &[&tkhd, &mdia]);
    Ok(make_box(b"moov", &[&mvhd, &trak]))
}

pub fn part_path_for(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

/// Streaming single-track HEVC MP4 writer using atomic `.part` -> final rename.
pub struct Mp4Writer {
    path: PathBuf,
    part_path: PathBuf,
    timescale: u32,
    chunk_samples: usize,
    creation_unix_secs: u64,
    file: Option<BufWriter<File>>,
    mdat_offset: u64,
    data_start: u64,
    data_bytes: u64,
    sizes: Vec<u32>,
    durations: Vec<u32>,
    sync: Vec<u32>,
    total_ticks: u64,
}

impl Mp4Writer {
    pub fn create(path: impl AsRef<Path>) -> ProtocolResult<Self> {
        Self::create_with_options(path, DEFAULT_TIMESCALE, DEFAULT_CHUNK_SAMPLES, None)
    }

    pub fn create_with_options(
        path: impl AsRef<Path>,
        timescale: u32,
        chunk_samples: usize,
        creation_unix_secs: Option<u64>,
    ) -> ProtocolResult<Self> {
        if chunk_samples == 0 {
            return Err(ProtocolError::Mp4(
                "chunk_samples must be at least 1".into(),
            ));
        }
        let path = path.as_ref().to_path_buf();
        let part_path = part_path_for(&path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = BufWriter::with_capacity(MP4_WRITER_BUF_BYTES, opts.open(&part_path)?);
        let ftyp = ftyp_box();
        let mdat_offset = ftyp.len() as u64;
        file.write_all(&ftyp)?;
        let mut placeholder = [0u8; 16];
        placeholder[0..4].copy_from_slice(&8u32.to_be_bytes());
        placeholder[4..8].copy_from_slice(b"free");
        placeholder[8..12].copy_from_slice(&8u32.to_be_bytes());
        placeholder[12..16].copy_from_slice(b"mdat");
        file.write_all(&placeholder)?;

        let creation = creation_unix_secs.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        });

        Ok(Self {
            path,
            part_path,
            timescale,
            chunk_samples,
            creation_unix_secs: creation,
            file: Some(file),
            mdat_offset,
            data_start: mdat_offset + MDAT_HEADER_SIZE,
            data_bytes: 0,
            sizes: Vec::new(),
            durations: Vec::new(),
            sync: Vec::new(),
            total_ticks: 0,
        })
    }

    pub fn frames(&self) -> usize {
        self.sizes.len()
    }

    pub const fn timescale(&self) -> u32 {
        self.timescale
    }

    pub fn keyframes(&self) -> usize {
        self.sync.len()
    }

    pub fn total_ticks(&self) -> u64 {
        self.total_ticks
    }

    pub fn append(&mut self, data: &[u8], key: bool) -> ProtocolResult<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| ProtocolError::Mp4("the writer is closed".into()))?;
        let len = u32::try_from(data.len())
            .map_err(|_| ProtocolError::Mp4("a sample is too large".into()))?;
        file.write_all(data)?;
        self.data_bytes += u64::from(len);
        self.sizes.push(len);
        self.durations.push(0);
        if key {
            self.sync.push(self.sizes.len() as u32);
        }
        Ok(())
    }

    pub fn set_last_duration(&mut self, ticks: u32) {
        if let Some(last) = self.durations.last_mut() {
            let clamped = ticks.max(1);
            self.total_ticks =
                self.total_ticks.saturating_sub(u64::from(*last)) + u64::from(clamped);
            *last = clamped;
        }
    }

    fn chunks(&self) -> (Vec<u64>, Vec<u32>) {
        let mut offsets = Vec::new();
        let mut counts = Vec::new();
        let mut offset = self.data_start;
        for chunk in self.sizes.chunks(self.chunk_samples) {
            offsets.push(offset);
            counts.push(chunk.len() as u32);
            let sum: u64 = chunk.iter().map(|&s| u64::from(s)).sum();
            offset += sum;
        }
        (offsets, counts)
    }

    pub fn finish(
        mut self,
        params: &ParameterSets,
        rotation: u16,
        timescale_override: Option<u32>,
    ) -> ProtocolResult<u64> {
        if self.sizes.is_empty() {
            self.discard();
            return Err(ProtocolError::Mp4("no frames to write".into()));
        }
        for d in &mut self.durations {
            if *d == 0 {
                *d = 1;
                self.total_ticks += 1;
            }
        }
        let (offsets, counts) = self.chunks();
        let ts = timescale_override.unwrap_or(self.timescale);
        let moov = build_moov(
            params,
            &self.sizes,
            &self.durations,
            &self.sync,
            &offsets,
            &counts,
            ts,
            rotation,
            Some(self.creation_unix_secs),
        )?;

        let end_of_data = self.data_start + self.data_bytes;
        let mut buffered = self
            .file
            .take()
            .ok_or_else(|| ProtocolError::Mp4("the writer is closed".into()))?;
        buffered.flush()?;
        let mut file = buffered.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(end_of_data))?;
        file.write_all(&moov)?;
        file.set_len(end_of_data + moov.len() as u64)?;

        let mdat_size = 8 + self.data_bytes;
        file.seek(SeekFrom::Start(self.mdat_offset))?;
        let mut hdr = [0u8; 16];
        if mdat_size <= u64::from(u32::MAX) {
            hdr[0..4].copy_from_slice(&8u32.to_be_bytes());
            hdr[4..8].copy_from_slice(b"free");
            hdr[8..12].copy_from_slice(&(mdat_size as u32).to_be_bytes());
            hdr[12..16].copy_from_slice(b"mdat");
        } else {
            hdr[0..4].copy_from_slice(&1u32.to_be_bytes());
            hdr[4..8].copy_from_slice(b"mdat");
            hdr[8..16].copy_from_slice(&(MDAT_HEADER_SIZE + self.data_bytes).to_be_bytes());
        }
        file.write_all(&hdr)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);

        std::fs::rename(&self.part_path, &self.path)?;
        Ok(end_of_data + moov.len() as u64)
    }

    pub fn discard(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.part_path);
    }
}

impl Drop for Mp4Writer {
    fn drop(&mut self) {
        if self.file.is_some() {
            self.discard();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid HEVC SPS NAL unit with given coded width/height.
    fn synthetic_sps(width: u32, height: u32) -> Vec<u8> {
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u8,
            bits_in_cur: u8,
        }
        impl BitWriter {
            fn new() -> Self {
                Self {
                    bytes: Vec::new(),
                    cur: 0,
                    bits_in_cur: 0,
                }
            }
            fn push_bit(&mut self, b: u8) {
                self.cur = (self.cur << 1) | (b & 1);
                self.bits_in_cur += 1;
                if self.bits_in_cur == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits_in_cur = 0;
                }
            }
            fn push_bits(&mut self, val: u64, n: usize) {
                for i in (0..n).rev() {
                    self.push_bit(((val >> i) & 1) as u8);
                }
            }
            fn push_ue(&mut self, val: u32) {
                let code_num = u64::from(val) + 1;
                let len = 64 - code_num.leading_zeros() as usize;
                for _ in 0..(len - 1) {
                    self.push_bit(0);
                }
                self.push_bits(code_num, len);
            }
            fn finish(mut self) -> Vec<u8> {
                if self.bits_in_cur > 0 {
                    self.cur <<= 8 - self.bits_in_cur;
                    self.bytes.push(self.cur);
                }
                self.bytes
            }
        }
        let mut bw = BitWriter::new();
        bw.push_bits(0, 4); // vps_id
        bw.push_bits(0, 3); // max_sub_layers_minus1
        bw.push_bit(1); // temporal_id_nesting
        bw.push_bits(0, 2); // profile_space
        bw.push_bit(0); // tier_flag
        bw.push_bits(1, 5); // profile_idc = Main
        bw.push_bits(0x6000_0000, 32); // compat
        bw.push_bits(0xB000_0000_0000, 48); // constraint
        bw.push_bits(120, 8); // level_idc = 4.0
        bw.push_ue(0); // sps_id
        bw.push_ue(1); // chroma_format_idc = 4:2:0
        bw.push_ue(width);
        bw.push_ue(height);
        bw.push_bit(0); // conformance_window_flag
        bw.push_ue(0); // bit_depth_luma_minus8
        bw.push_ue(0); // bit_depth_chroma_minus8
        let mut nal = vec![NAL_SPS << 1, 0x01];
        nal.extend_from_slice(&bw.finish());
        nal
    }

    #[test]
    fn parses_sps_builds_hvcc_and_writes_valid_mp4() {
        let vps = vec![NAL_VPS << 1, 0x01, 0x0C, 0x01, 0xFF];
        let sps = synthetic_sps(1179, 2556);
        let pps = vec![NAL_PPS << 1, 0x01, 0xC0, 0xF3];
        let idr = vec![19u8 << 1, 0x01, 0xAA, 0xBB, 0xCC, 0xDD];

        let params =
            ParameterSets::from_nals([vps.as_slice(), sps.as_slice(), pps.as_slice()]).unwrap();
        assert_eq!((params.width(), params.height()), (1179, 2556));
        assert_eq!(params.info.profile_idc, 1);
        assert_eq!(params.info.level_idc, 120);

        let sample = sample_from_nals([
            vps.as_slice(),
            sps.as_slice(),
            pps.as_slice(),
            idr.as_slice(),
        ]);
        assert_eq!(sample.len(), 4 + idr.len());

        let tmp = tempfile::tempdir().unwrap();
        let out_path = tmp.path().join("screen.mp4");
        let mut writer = Mp4Writer::create(&out_path).unwrap();
        assert_eq!(writer.timescale(), 24_000);
        writer.append(&sample, true).unwrap();
        writer.set_last_duration(800);
        let size = writer.finish(&params, 0, None).unwrap();

        let bytes = std::fs::read(&out_path).unwrap();
        assert_eq!(bytes.len() as u64, size);
        assert_eq!(&bytes[4..8], b"ftyp");
        assert!(bytes.windows(4).any(|w| w == b"mdat"));
        assert!(bytes.windows(4).any(|w| w == b"moov"));
        assert!(bytes.windows(4).any(|w| w == b"hvc1"));
        assert!(bytes.windows(4).any(|w| w == b"hvcC"));
        assert!(!part_path_for(&out_path).exists());

        // Verify `mdhd` box carries 24,000 Hz timescale (NOT 90,000 Hz).
        let mdhd_pos = bytes
            .windows(4)
            .position(|w| w == b"mdhd")
            .expect("mdhd box present");
        // mdhd v0 layout after 4-byte type: version+flags(4) + ctime(4) + mtime(4) + timescale(4)
        let mdhd_timescale = u32::from_be_bytes(
            bytes[mdhd_pos + 16..mdhd_pos + 20]
                .try_into()
                .expect("4-byte timescale"),
        );
        assert_eq!(mdhd_timescale, 24_000);
    }

    #[test]
    fn guards_rtp_timestamp_backwards_and_wraparound_deltas() {
        // Normal 30 fps step at 24 kHz = 800 ticks.
        assert_eq!(guarded_rtp_timestamp_delta(1_000, 1_800), 800);
        // Zero / duplicate timestamp clamps to 1.
        assert_eq!(guarded_rtp_timestamp_delta(1_000, 1_000), 1);
        // Backwards / reordered timestamp wraps > u32::MAX / 2 -> clamped to 1.
        assert_eq!(guarded_rtp_timestamp_delta(1_000, 999), 1);
        assert_eq!(guarded_rtp_timestamp_delta(10_000, 5_000), 1);
        // Exact boundary (> u32::MAX / 2 clamps to 1, <= u32::MAX / 2 passes through).
        assert_eq!(guarded_rtp_timestamp_delta(0, u32::MAX / 2), u32::MAX / 2);
        assert_eq!(guarded_rtp_timestamp_delta(0, u32::MAX / 2 + 1), 1);
        // 32-bit wraparound forward step works cleanly.
        assert_eq!(guarded_rtp_timestamp_delta(u32::MAX - 99, 700), 800);
    }

    #[test]
    fn converts_wall_clock_duration_to_24khz_ticks() {
        use std::time::Duration;
        assert_eq!(
            ticks_from_duration(Duration::from_secs(1), DEFAULT_TIMESCALE),
            24_000
        );
        assert_eq!(
            ticks_from_duration(Duration::from_millis(500), DEFAULT_TIMESCALE),
            12_000
        );
        assert_eq!(ticks_from_duration(Duration::ZERO, DEFAULT_TIMESCALE), 1);
        assert_eq!(
            ticks_from_duration(Duration::from_secs(1_000_000), DEFAULT_TIMESCALE),
            u32::MAX
        );
    }

    #[test]
    fn switches_to_co64_past_4gib() {
        let box32 = chunk_offset_box(&[100, 200]);
        assert_eq!(&box32[4..8], b"stco");
        let box64 = chunk_offset_box(&[100, (u64::from(u32::MAX)) + 16]);
        assert_eq!(&box64[4..8], b"co64");
    }
}
