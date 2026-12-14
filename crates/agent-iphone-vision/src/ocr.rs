//! OCR engine trait, UI element representation, observation records, diffing,
//! and local Tesseract backend (Linux/Windows/macOS fallback).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use image::{DynamicImage, GenericImageView, ImageFormat, imageops::FilterType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{VisionError, VisionResult};

pub const DARK_MODE_LUMA_THRESHOLD: f64 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ElementsMode {
    #[default]
    Auto,
    Ax,
    Hybrid,
    Vision,
    Ocr,
    None,
}

impl ElementsMode {
    pub fn parse(raw: &str) -> VisionResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ax" | "tree" => Ok(Self::Ax),
            "hybrid" | "ax+ocr" | "fused" => Ok(Self::Hybrid),
            "vision" => Ok(Self::Vision),
            "ocr" => Ok(Self::Ocr),
            "none" | "off" => Ok(Self::None),
            other => Err(VisionError::InvalidParams(format!(
                "unsupported elements_mode {other:?}; expected auto, ax, hybrid, vision, ocr, or none"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Bounds {
    pub fn center(&self) -> (i32, i32) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }

    pub fn offset(&self, dx: i32, dy: i32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: self.width,
            height: self.height,
        }
    }

    pub fn iou(&self, other: &Self) -> f64 {
        let ax2 = self.x + self.width;
        let ay2 = self.y + self.height;
        let bx2 = other.x + other.width;
        let by2 = other.y + other.height;
        let ix1 = self.x.max(other.x);
        let iy1 = self.y.max(other.y);
        let ix2 = ax2.min(bx2);
        let iy2 = ay2.min(by2);
        let iw = (ix2 - ix1).max(0) as f64;
        let ih = (iy2 - iy1).max(0) as f64;
        let inter = iw * ih;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = (self.width.max(0) as f64) * (self.height.max(0) as f64)
            + (other.width.max(0) as f64) * (other.height.max(0) as f64)
            - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Point2i {
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiElement {
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub role: String,
    pub identifier: Option<String>,
    pub label: String,
    pub value: Option<String>,
    pub bounds: Bounds,
    pub center: Point2i,
    pub confidence: Option<f64>,
    pub source: String,
    /// Origin of `(bounds, center)`: `"tree"` (OS accessibility tree) or `"pixels"` (Vision/OCR).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_source: Option<String>,
}

impl UiElement {
    pub fn new(
        ref_id: impl Into<String>,
        label: impl Into<String>,
        bounds: Bounds,
        role: impl Into<String>,
        confidence: Option<f64>,
        source: impl Into<String>,
    ) -> Self {
        let (cx, cy) = bounds.center();
        let src = source.into();
        let coord_source = Some(if src == "ax" { "tree" } else { "pixels" }.to_string());
        Self {
            ref_id: ref_id.into(),
            role: role.into(),
            identifier: None,
            label: label.into(),
            value: None,
            bounds,
            center: Point2i { x: cx, y: cy },
            confidence,
            source: src,
            coord_source,
        }
    }

    pub fn with_offset(mut self, dx: i32, dy: i32) -> Self {
        self.bounds = self.bounds.offset(dx, dy);
        let (cx, cy) = self.bounds.center();
        self.center = Point2i { x: cx, y: cy };
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationGeometry {
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub orientation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationRecord {
    pub observation_id: String,
    pub image_sha256: String,
    pub screenshot_path: String,
    pub geometry: ObservationGeometry,
    pub capture_method: String,
    pub captured_at: String,
    pub elements: Vec<UiElement>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementDiffItem {
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub role: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementChangeItem {
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub role: String,
    pub label: String,
    pub changes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationDiff {
    pub changed: bool,
    pub previous_observation_id: Option<String>,
    pub added_labels: Vec<String>,
    pub removed_labels: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub added: Vec<ElementDiffItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<ElementDiffItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified: Vec<ElementChangeItem>,
    /// Compact `+/-/~` diff summary lines inspired by pinky-style screen diffs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<String>,
}

static OBS_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub fn make_observation_id(image_bytes: &[u8]) -> (String, String) {
    let sha = sha256_hex(image_bytes);
    let seq = OBS_SEQ.fetch_add(1, Ordering::Relaxed);
    (format!("obs_{seq}_{}", &sha[..8]), sha)
}

fn bounds_iou_f64(a: &Bounds, b: &Bounds) -> f64 {
    let ax1 = f64::from(a.x);
    let ay1 = f64::from(a.y);
    let ax2 = f64::from(a.x + a.width);
    let ay2 = f64::from(a.y + a.height);
    let bx1 = f64::from(b.x);
    let by1 = f64::from(b.y);
    let bx2 = f64::from(b.x + b.width);
    let by2 = f64::from(b.y + b.height);
    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = ((ax2 - ax1) * (ay2 - ay1)).max(1.0);
    let ba = ((bx2 - bx1) * (by2 - by1)).max(1.0);
    inter / (aa + ba - inter).max(1.0)
}

fn center_dist_f64(a: &Point2i, b: &Point2i) -> f64 {
    let dx = f64::from(a.x - b.x);
    let dy = f64::from(a.y - b.y);
    (dx * dx + dy * dy).sqrt()
}

/// Preserve stable `@eN` refs across consecutive observations on the same screen.
///
/// Matches each element in `curr` against `prev` by:
/// 1. Same `(identifier, role)` + nearest center (<= 140px)
/// 2. Same `(role, label)` + spatial proximity (IoU >= 0.25 or center distance <= 90px)
/// 3. Same `role` + strong geometric overlap (IoU >= 0.60, catching in-place value/label edits)
///
/// When a wholesale screen transition occurs (`< 20%` of elements match), resets
/// `*next_ref_seq = 1` so ref numbers stay compact (`@e1..@eN`) on the new screen.
pub fn stabilize_element_refs(
    prev: Option<&[UiElement]>,
    curr: &mut [UiElement],
    next_ref_seq: &mut u64,
) {
    if curr.is_empty() {
        return;
    }
    let Some(prev) = prev.filter(|p| !p.is_empty()) else {
        *next_ref_seq = 1;
        for el in curr.iter_mut() {
            el.ref_id = format!("@e{}", *next_ref_seq);
            *next_ref_seq += 1;
        }
        return;
    };

    let mut used_prev = vec![false; prev.len()];
    let mut matched: Vec<Option<usize>> = vec![None; curr.len()];

    // Pass 1: exact (identifier, role)
    for (ci, cel) in curr.iter().enumerate() {
        let Some(cid) = cel.identifier.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        let mut best: Option<(usize, f64)> = None;
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role || pel.identifier.as_deref() != Some(cid) {
                continue;
            }
            let dist = center_dist_f64(&cel.center, &pel.center);
            if dist <= 140.0 && best.is_none_or(|(_, bd)| dist < bd) {
                best = Some((pi, dist));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched[ci] = Some(pi);
        }
    }

    // Pass 2: exact (role, label) + spatial proximity
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() || cel.label.trim().is_empty() {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi]
                || pel.role != cel.role
                || !pel.label.trim().eq_ignore_ascii_case(cel.label.trim())
            {
                continue;
            }
            let iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            let dist = center_dist_f64(&cel.center, &pel.center);
            if (iou >= 0.25 || dist <= 90.0) && best.is_none_or(|(_, bd)| dist < bd) {
                best = Some((pi, dist));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched[ci] = Some(pi);
        }
    }

    // Pass 3: same role + IoU >= 0.60 (in-place value/label mutation)
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role {
                continue;
            }
            let iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            if iou >= 0.60 && best.is_none_or(|(_, bi)| iou > bi) {
                best = Some((pi, iou));
            }
        }
        if let Some((pi, _)) = best {
            used_prev[pi] = true;
            matched[ci] = Some(pi);
        }
    }

    let match_count = matched.iter().filter(|m| m.is_some()).count();
    let denom = curr.len().max(prev.len()).max(1);
    if (match_count as f64 / denom as f64) < 0.20 {
        // Wholesale screen change: reset sequence cleanly from @e1.
        *next_ref_seq = 1;
        for el in curr.iter_mut() {
            el.ref_id = format!("@e{}", *next_ref_seq);
            *next_ref_seq += 1;
        }
        return;
    }

    let mut max_seen = (*next_ref_seq).saturating_sub(1);
    for pi in matched.iter().flatten() {
        if let Ok(num) = prev[*pi]
            .ref_id
            .trim_start_matches('@')
            .trim_start_matches('e')
            .parse::<u64>()
        {
            max_seen = max_seen.max(num);
        }
    }
    if *next_ref_seq <= max_seen {
        *next_ref_seq = max_seen + 1;
    }

    for (ci, el) in curr.iter_mut().enumerate() {
        if let Some(pi) = matched[ci] {
            el.ref_id = prev[pi].ref_id.clone();
        } else {
            el.ref_id = format!("@e{}", *next_ref_seq);
            *next_ref_seq += 1;
        }
    }
}

/// Recover 1–2 missing bottom tab-bar icon slots when 3–4 peers snap cleanly to an evenly
/// spaced 4- or 5-column portrait tab bar (`mirroir-mcp` / `advnt-screen-parser` trick).
///
/// Strictly gated to portrait full-screen captures (`image_h > image_w`) in the bottom 12%
/// band (`0.86*H..0.975*H`) so it never fabricates boxes on content feeds or landscape grids.
pub fn recover_bottom_tab_bar_slots(
    elements: &mut Vec<UiElement>,
    image_w: i32,
    image_h: i32,
) -> usize {
    if image_w <= 0 || image_h <= 0 || image_h <= image_w {
        return 0;
    }
    let w = f64::from(image_w);
    let h = f64::from(image_h);
    let band_top = h * 0.86;
    let band_bottom = h * 0.975;

    // Collect compact bottom-chrome interactive/icon-like items
    let peers: Vec<&UiElement> = elements
        .iter()
        .filter(|el| {
            let cy = f64::from(el.center.y);
            let bw = f64::from(el.bounds.width);
            let bh = f64::from(el.bounds.height);
            cy >= band_top
                && cy <= band_bottom
                && bw >= w * 0.04
                && bw <= w * 0.28
                && bh >= h * 0.015
                && bh <= h * 0.10
        })
        .collect();

    if peers.len() < 3 || peers.len() > 8 {
        return 0;
    }

    // Find the tightest horizontal row cluster (Δy <= 0.025*H)
    let mut best_cluster: Vec<&UiElement> = Vec::new();
    for anchor in &peers {
        let ay = f64::from(anchor.center.y);
        let cluster: Vec<&UiElement> = peers
            .iter()
            .copied()
            .filter(|p| (f64::from(p.center.y) - ay).abs() <= h * 0.025)
            .collect();
        if cluster.len() > best_cluster.len() {
            best_cluster = cluster;
        }
    }
    if best_cluster.len() < 3 {
        return 0;
    }

    // Try 5-slot first, then 4-slot evenly spaced tab bar grids
    let mut best_grid: Option<(usize, Vec<bool>)> = None;
    for slots in [5usize, 4usize] {
        let mut occupied = vec![false; slots];
        let mut aligned = 0usize;
        let tol = w * 0.055;
        for p in &best_cluster {
            let cx = f64::from(p.center.x);
            let mut matched_slot = None;
            for (k, occ) in occupied.iter_mut().enumerate() {
                let slot_cx = (k as f64 + 0.5) * w / (slots as f64);
                if (cx - slot_cx).abs() <= tol {
                    *occ = true;
                    matched_slot = Some(k);
                    break;
                }
            }
            if matched_slot.is_some() {
                aligned += 1;
            }
        }
        let occ_count = occupied.iter().filter(|&&b| b).count();
        let missing = slots - occ_count;
        let max_missing = if slots == 5 { 2 } else { 1 };
        if aligned >= 3 && occ_count >= 3 && missing >= 1 && missing <= max_missing {
            best_grid = Some((slots, occupied));
            break;
        }
    }

    let Some((slots, occupied)) = best_grid else {
        return 0;
    };

    // Median (y, width, height) of aligned peers
    let mut ys: Vec<i32> = best_cluster.iter().map(|p| p.bounds.y).collect();
    let mut ws: Vec<i32> = best_cluster.iter().map(|p| p.bounds.width).collect();
    let mut hs: Vec<i32> = best_cluster.iter().map(|p| p.bounds.height).collect();
    ys.sort_unstable();
    ws.sort_unstable();
    hs.sort_unstable();
    let med_y = ys[ys.len() / 2];
    let med_w = ws[ws.len() / 2];
    let med_h = hs[hs.len() / 2];

    let mut added = 0usize;
    for (k, &is_occ) in occupied.iter().enumerate() {
        if is_occ {
            continue;
        }
        let slot_cx = ((k as f64 + 0.5) * w / (slots as f64)).round() as i32;
        let x = (slot_cx - med_w / 2).clamp(0, (image_w - med_w).max(0));
        let bounds = Bounds {
            x,
            y: med_y.clamp(0, (image_h - med_h).max(0)),
            width: med_w,
            height: med_h,
        };
        // Safety: skip if any existing element already overlaps this slot
        let already_covered = elements
            .iter()
            .any(|el| bounds_iou_f64(&el.bounds, &bounds) >= 0.15);
        if already_covered {
            continue;
        }
        let mut el = UiElement::new(
            format!("@e{}", elements.len() + 1),
            "ICON",
            bounds,
            "tab",
            Some(50.0),
            "tab_slot_recovery",
        );
        el.coord_source = Some("pixels".to_string());
        elements.push(el);
        added += 1;
    }

    if added > 0 {
        elements.sort_by_key(|el| (el.bounds.y / 28, el.bounds.x));
        for (i, el) in elements.iter_mut().enumerate() {
            el.ref_id = format!("@e{}", i + 1);
        }
    }
    added
}

pub fn diff_observations(
    prev: Option<&ObservationRecord>,
    curr: &ObservationRecord,
) -> ObservationDiff {
    let Some(prev) = prev else {
        let added: Vec<ElementDiffItem> = curr
            .elements
            .iter()
            .map(|e| ElementDiffItem {
                ref_id: e.ref_id.clone(),
                role: e.role.clone(),
                label: e.label.clone(),
            })
            .collect();
        let lines = added
            .iter()
            .take(40)
            .map(|e| format!("+ {} [{}] {:?}", e.ref_id, e.role, e.label))
            .collect();
        return ObservationDiff {
            changed: true,
            previous_observation_id: None,
            added_labels: curr.elements.iter().map(|e| e.label.clone()).collect(),
            removed_labels: Vec::new(),
            added,
            removed: Vec::new(),
            modified: Vec::new(),
            lines,
        };
    };
    let prev_labels: HashSet<&str> = prev.elements.iter().map(|e| e.label.as_str()).collect();
    let curr_labels: HashSet<&str> = curr.elements.iter().map(|e| e.label.as_str()).collect();
    let added_labels = curr
        .elements
        .iter()
        .filter(|e| !prev_labels.contains(e.label.as_str()))
        .map(|e| e.label.clone())
        .collect();
    let removed_labels = prev
        .elements
        .iter()
        .filter(|e| !curr_labels.contains(e.label.as_str()))
        .map(|e| e.label.clone())
        .collect();

    // Element-level +/-/~ diff keyed by stabilized ref_id
    let prev_by_ref: std::collections::HashMap<&str, &UiElement> = prev
        .elements
        .iter()
        .map(|e| (e.ref_id.as_str(), e))
        .collect();
    let curr_by_ref: std::collections::HashMap<&str, &UiElement> = curr
        .elements
        .iter()
        .map(|e| (e.ref_id.as_str(), e))
        .collect();

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut modified = Vec::new();
    let mut lines = Vec::new();

    for el in &curr.elements {
        match prev_by_ref.get(el.ref_id.as_str()) {
            None => {
                added.push(ElementDiffItem {
                    ref_id: el.ref_id.clone(),
                    role: el.role.clone(),
                    label: el.label.clone(),
                });
                if lines.len() < 40 {
                    lines.push(format!("+ {} [{}] {:?}", el.ref_id, el.role, el.label));
                }
            }
            Some(old) => {
                let mut changes = Vec::new();
                if old.label != el.label {
                    changes.push(format!("label {:?} -> {:?}", old.label, el.label));
                }
                if old.value != el.value {
                    changes.push(format!("value {:?} -> {:?}", old.value, el.value));
                }
                if old.role != el.role {
                    changes.push(format!("role {} -> {}", old.role, el.role));
                }
                if center_dist_f64(&old.center, &el.center) > 24.0 {
                    changes.push(format!(
                        "moved ({},{}) -> ({},{})",
                        old.center.x, old.center.y, el.center.x, el.center.y
                    ));
                }
                if !changes.is_empty() {
                    if lines.len() < 40 {
                        lines.push(format!(
                            "~ {} [{}] {:?}: {}",
                            el.ref_id,
                            el.role,
                            el.label,
                            changes.join(", ")
                        ));
                    }
                    modified.push(ElementChangeItem {
                        ref_id: el.ref_id.clone(),
                        role: el.role.clone(),
                        label: el.label.clone(),
                        changes,
                    });
                }
            }
        }
    }

    for old in &prev.elements {
        if !curr_by_ref.contains_key(old.ref_id.as_str()) {
            removed.push(ElementDiffItem {
                ref_id: old.ref_id.clone(),
                role: old.role.clone(),
                label: old.label.clone(),
            });
            if lines.len() < 40 {
                lines.push(format!("- {} [{}] {:?}", old.ref_id, old.role, old.label));
            }
        }
    }

    let struct_changed = !added.is_empty() || !removed.is_empty() || !modified.is_empty();
    ObservationDiff {
        changed: prev.image_sha256 != curr.image_sha256 || struct_changed,
        previous_observation_id: Some(prev.observation_id.clone()),
        added_labels,
        removed_labels,
        added,
        removed,
        modified,
        lines,
    }
}

/// Resolve an element from an observation by `@eN` ref, identifier, or label (+ optional role).
pub fn resolve_element_target<'a>(
    elements: &'a [UiElement],
    ref_id: Option<&str>,
    label: Option<&str>,
    identifier: Option<&str>,
    role: Option<&str>,
) -> Option<&'a UiElement> {
    if let Some(r) = ref_id.map(str::trim).filter(|s| !s.is_empty()) {
        let normalized = if r.starts_with('@') {
            r.to_string()
        } else if r.chars().all(|c| c.is_ascii_digit()) {
            let n: u64 = r.parse().ok()?;
            format!("@e{n}")
        } else {
            format!("@{r}")
        };
        if let Some(el) = elements
            .iter()
            .find(|e| e.ref_id.eq_ignore_ascii_case(&normalized))
        {
            return Some(el);
        }
    }

    let role_filter = role
        .map(|r| r.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    if let Some(id_q) = identifier.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(el) = elements.iter().find(|e| {
            e.identifier.as_deref() == Some(id_q)
                && role_filter
                    .as_deref()
                    .is_none_or(|rf| e.role.eq_ignore_ascii_case(rf))
        }) {
            return Some(el);
        }
    }

    if let Some(lbl_q) = label.map(str::trim).filter(|s| !s.is_empty()) {
        let lowered = lbl_q.to_lowercase();
        // Exact match first
        if let Some(el) = elements.iter().find(|e| {
            e.label.trim().to_lowercase() == lowered
                && role_filter
                    .as_deref()
                    .is_none_or(|rf| e.role.eq_ignore_ascii_case(rf))
        }) {
            return Some(el);
        }
        // Substring fallback
        if let Some(el) = elements.iter().find(|e| {
            e.label.to_lowercase().contains(&lowered)
                && role_filter
                    .as_deref()
                    .is_none_or(|rf| e.role.eq_ignore_ascii_case(rf))
        }) {
            return Some(el);
        }
    }
    None
}

pub const DEFAULT_TESSERACT_MIN_CONFIDENCE: f64 = 35.0;
pub const DEFAULT_APPLE_VISION_MIN_CONFIDENCE: f64 = 0.0;

#[derive(Debug, Clone)]
pub struct OcrOptions {
    pub lang: Option<String>,
    /// Minimum confidence percentage (`0.0..=100.0`). When `None`, each engine uses its own
    /// calibrated default (`35.0` for Tesseract; `0.0` for Apple Vision whose `.accurate` tier
    /// reports coarse `0.3` / `0.5` / `1.0` scores).
    pub min_confidence: Option<f64>,
    pub offset_x: i32,
    pub offset_y: i32,
    pub auto_invert_dark: bool,
    pub multi_scale: bool,
    /// When `true` (e.g., AX tree is absent or sparse `< 3` elements in games/WebViews/custom UIs),
    /// prefer the 10-role semantic `aether_ui_omega_detect.onnx` detector when cached, falling back
    /// cleanly to primary `aether_ui_detect.onnx` if absent.
    pub prefer_semantic_roles: bool,
}

impl Default for OcrOptions {
    fn default() -> Self {
        Self {
            lang: None,
            min_confidence: None,
            offset_x: 0,
            offset_y: 0,
            auto_invert_dark: true,
            multi_scale: true,
            prefer_semantic_roles: false,
        }
    }
}

/// Pluggable OCR engine contract (`@e1..@eN` normalized boxes).
pub trait OcrEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn available_languages(&self) -> Vec<String>;
    fn extract(&self, image_bytes: &[u8], options: &OcrOptions) -> VisionResult<Vec<UiElement>>;
}

/// Ordered OCR/vision backend identifier used in deterministic fallback diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrBackendKind {
    AppleVision,
    Onnx,
    Tesseract,
    None,
}

impl OcrBackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AppleVision => "apple-vision",
            Self::Onnx => "onnx",
            Self::Tesseract => "tesseract",
            Self::None => "none",
        }
    }
}

/// Probe result for a single backend in the `AppleVision -> Onnx -> Tesseract` fallback chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendProbeStatus {
    pub backend: OcrBackendKind,
    pub available: bool,
    pub selected: bool,
    pub detail: String,
}

/// Deterministic diagnostics describing which OCR backend is selected and why others were skipped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrFallbackDiagnostics {
    pub selected: OcrBackendKind,
    pub fallback_order: Vec<OcrBackendKind>,
    pub probes: Vec<BackendProbeStatus>,
    pub hint: Option<String>,
}

/// Build deterministic backend fallback diagnostics in strict order:
/// `AppleVision` -> `Onnx` -> `Tesseract`.
pub fn diagnose_ocr_backends(
    tess: &TesseractInfo,
    vision: &crate::onnx_vision::VisionRuntimeInfo,
    apple_available: bool,
) -> OcrFallbackDiagnostics {
    let onnx_available = vision.onnx_feature_enabled && vision.models_cached;
    let tess_available = tess.available;

    let selected = if apple_available {
        OcrBackendKind::AppleVision
    } else if onnx_available {
        OcrBackendKind::Onnx
    } else if tess_available {
        OcrBackendKind::Tesseract
    } else {
        OcrBackendKind::None
    };

    let apple_detail = if apple_available {
        "macOS Vision VNRecognizeTextRequest available".to_string()
    } else if cfg!(target_os = "macos") {
        "Apple Vision unavailable on this host".to_string()
    } else {
        "Apple Vision is macOS-only".to_string()
    };

    let onnx_detail = if onnx_available {
        format!(
            "ONNX runtime enabled and models cached at {}",
            vision.cache_dir
        )
    } else if !vision.onnx_feature_enabled {
        "built without `onnx` feature".to_string()
    } else {
        format!("ONNX models not found in {}", vision.cache_dir)
    };

    let tess_detail = if tess_available {
        format!(
            "binary={} langs=[{}]",
            tess.binary.as_deref().unwrap_or("tesseract"),
            tess.languages.join(",")
        )
    } else {
        "tesseract binary not found in PATH".to_string()
    };

    let probes = vec![
        BackendProbeStatus {
            backend: OcrBackendKind::AppleVision,
            available: apple_available,
            selected: selected == OcrBackendKind::AppleVision,
            detail: apple_detail,
        },
        BackendProbeStatus {
            backend: OcrBackendKind::Onnx,
            available: onnx_available,
            selected: selected == OcrBackendKind::Onnx,
            detail: onnx_detail,
        },
        BackendProbeStatus {
            backend: OcrBackendKind::Tesseract,
            available: tess_available,
            selected: selected == OcrBackendKind::Tesseract,
            detail: tess_detail,
        },
    ];

    let hint = if selected == OcrBackendKind::None {
        Some(format!(
            "No local OCR backend is available (checked AppleVision -> Onnx -> Tesseract). \
Install Tesseract or cache ONNX models in {} (or use RemoteAX `read`/`find`).",
            vision.cache_dir
        ))
    } else {
        None
    };

    OcrFallbackDiagnostics {
        selected,
        fallback_order: vec![
            OcrBackendKind::AppleVision,
            OcrBackendKind::Onnx,
            OcrBackendKind::Tesseract,
        ],
        probes,
        hint,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TesseractInfo {
    pub available: bool,
    pub binary: Option<String>,
    pub languages: Vec<String>,
}

pub fn find_tesseract_binary(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        let bin_name = if cfg!(windows) {
            "tesseract.exe"
        } else {
            "tesseract"
        };
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    #[cfg(windows)]
    {
        for env_key in ["ProgramFiles", "ProgramFiles(x86)"] {
            if let Ok(base) = std::env::var(env_key) {
                let candidate = PathBuf::from(base)
                    .join("Tesseract-OCR")
                    .join("tesseract.exe");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

pub fn detect_tesseract_info(explicit: Option<&str>) -> TesseractInfo {
    let Some(bin) = find_tesseract_binary(explicit) else {
        return TesseractInfo {
            available: false,
            binary: None,
            languages: Vec::new(),
        };
    };
    let mut langs = Vec::new();
    if let Ok(out) = Command::new(&bin).arg("--list-langs").output() {
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        for line in combined.lines() {
            let s = line.trim();
            if s.is_empty() || s.to_ascii_lowercase().starts_with("list of available") {
                continue;
            }
            langs.push(s.to_string());
        }
    }
    langs.sort();
    langs.dedup();
    TesseractInfo {
        available: true,
        binary: Some(bin.display().to_string()),
        languages: langs,
    }
}

pub fn choose_ocr_lang(info: &TesseractInfo, requested: Option<&str>) -> Option<String> {
    if !info.available {
        return None;
    }
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(req.to_string());
    }
    let has_kor = info.languages.iter().any(|l| l == "kor");
    let has_eng = info.languages.iter().any(|l| l == "eng");
    if has_kor && has_eng {
        Some("kor+eng".to_string())
    } else if has_eng {
        Some("eng".to_string())
    } else if let Some(first) = info.languages.first() {
        Some(first.clone())
    } else {
        Some("eng".to_string())
    }
}

/// Group Tesseract TSV words by `(block_num, par_num, line_num)` into clickable `@e1..@eN` elements.
pub fn parse_tesseract_tsv(tsv_text: &str, min_confidence: f64) -> Vec<UiElement> {
    let mut lines = tsv_text.lines();
    let Some(header_line) = lines.next() else {
        return Vec::new();
    };
    let cols: BTreeMap<&str, usize> = header_line
        .split('\t')
        .enumerate()
        .map(|(i, h)| (h.trim(), i))
        .collect();
    let get_col = |name: &str| cols.get(name).copied();
    let (
        Some(c_blk),
        Some(c_par),
        Some(c_line),
        Some(c_l),
        Some(c_t),
        Some(c_w),
        Some(c_h),
        Some(c_conf),
        Some(c_txt),
    ) = (
        get_col("block_num"),
        get_col("par_num"),
        get_col("line_num"),
        get_col("left"),
        get_col("top"),
        get_col("width"),
        get_col("height"),
        get_col("conf"),
        get_col("text"),
    )
    else {
        return Vec::new();
    };

    type Word = (i32, i32, i32, i32, f64, String);
    let mut grouped: BTreeMap<(i32, i32, i32), Vec<Word>> = BTreeMap::new();

    for row in lines {
        let parts: Vec<&str> = row.split('\t').collect();
        if parts.len() <= c_txt {
            continue;
        }
        let text = parts[c_txt].trim();
        if text.is_empty() {
            continue;
        }
        let Ok(conf) = parts[c_conf].trim().parse::<f64>() else {
            continue;
        };
        if conf < min_confidence {
            continue;
        }
        let (Ok(blk), Ok(par), Ok(ln), Ok(left), Ok(top), Ok(width), Ok(height)) = (
            parts[c_blk].trim().parse::<i32>(),
            parts[c_par].trim().parse::<i32>(),
            parts[c_line].trim().parse::<i32>(),
            parts[c_l].trim().parse::<i32>(),
            parts[c_t].trim().parse::<i32>(),
            parts[c_w].trim().parse::<i32>(),
            parts[c_h].trim().parse::<i32>(),
        ) else {
            continue;
        };
        if width <= 0 || height <= 0 {
            continue;
        }
        grouped.entry((blk, par, ln)).or_default().push((
            left,
            top,
            width,
            height,
            conf,
            text.to_string(),
        ));
    }

    let mut raw_items: Vec<(i32, i32, Bounds, String, f64)> = Vec::new();
    for mut words in grouped.into_values() {
        words.sort_by_key(|w| w.0);
        let x1 = words.iter().map(|w| w.0).min().unwrap_or(0);
        let y1 = words.iter().map(|w| w.1).min().unwrap_or(0);
        let x2 = words.iter().map(|w| w.0 + w.2).max().unwrap_or(x1 + 1);
        let y2 = words.iter().map(|w| w.1 + w.3).max().unwrap_or(y1 + 1);
        let avg_conf =
            ((words.iter().map(|w| w.4).sum::<f64>() / words.len() as f64) * 10.0).round() / 10.0;
        let label = words
            .iter()
            .map(|w| w.5.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        raw_items.push((
            y1,
            x1,
            Bounds {
                x: x1,
                y: y1,
                width: (x2 - x1).max(1),
                height: (y2 - y1).max(1),
            },
            label,
            avg_conf,
        ));
    }

    raw_items.sort_by_key(|item| (item.0, item.1));
    raw_items
        .into_iter()
        .enumerate()
        .map(|(idx, (_, _, bounds, label, conf))| {
            UiElement::new(
                format!("@e{}", idx + 1),
                label,
                bounds,
                "text",
                Some(conf),
                "ocr",
            )
        })
        .collect()
}

/// Merge two OCR passes, dropping duplicates (`IoU >= iou_threshold`) and renumbering `@e1..@eN`.
pub fn merge_ocr_elements(
    primary: Vec<UiElement>,
    secondary: Vec<UiElement>,
    iou_threshold: f64,
) -> Vec<UiElement> {
    let mut merged = primary;
    for candidate in secondary {
        let mut replaced = false;
        for current in &mut merged {
            if current.bounds.iou(&candidate.bounds) >= iou_threshold {
                if candidate.confidence.unwrap_or(0.0) > current.confidence.unwrap_or(0.0) {
                    *current = candidate.clone();
                }
                replaced = true;
                break;
            }
        }
        if !replaced {
            merged.push(candidate);
        }
    }
    merged.sort_by_key(|el| (el.bounds.y, el.bounds.x));
    merged
        .into_iter()
        .enumerate()
        .map(|(idx, mut el)| {
            el.ref_id = format!("@e{}", idx + 1);
            el
        })
        .collect()
}

pub struct TesseractEngine {
    explicit_binary: Option<String>,
}

impl TesseractEngine {
    pub fn new(explicit_binary: Option<String>) -> Self {
        Self { explicit_binary }
    }

    fn run_tsv(
        binary: &Path,
        image_path: &Path,
        lang: &str,
        min_confidence: f64,
    ) -> Vec<UiElement> {
        let out = Command::new(binary)
            .arg(image_path)
            .arg("stdout")
            .arg("-l")
            .arg(lang)
            .arg("--psm")
            .arg("11")
            .arg("tsv")
            .env("OMP_THREAD_LIMIT", "1")
            .output();
        let Ok(out) = out else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_tesseract_tsv(&stdout, min_confidence)
    }
}

impl Default for TesseractEngine {
    fn default() -> Self {
        Self::new(None)
    }
}

impl OcrEngine for TesseractEngine {
    fn name(&self) -> &'static str {
        "tesseract"
    }

    fn is_available(&self) -> bool {
        detect_tesseract_info(self.explicit_binary.as_deref()).available
    }

    fn available_languages(&self) -> Vec<String> {
        detect_tesseract_info(self.explicit_binary.as_deref()).languages
    }

    fn extract(&self, image_bytes: &[u8], options: &OcrOptions) -> VisionResult<Vec<UiElement>> {
        let info = detect_tesseract_info(self.explicit_binary.as_deref());
        let Some(binary_str) = info.binary.as_deref() else {
            return Ok(Vec::new());
        };
        let binary = Path::new(binary_str);
        let lang =
            choose_ocr_lang(&info, options.lang.as_deref()).unwrap_or_else(|| "eng".to_string());

        let img = image::load_from_memory(image_bytes)?;
        let prepared = if options.auto_invert_dark {
            let mut gray = img.to_luma8();
            let mean: f64 = gray.pixels().map(|p| f64::from(p[0])).sum::<f64>()
                / ((gray.width() as usize * gray.height() as usize).max(1) as f64);
            if mean < DARK_MODE_LUMA_THRESHOLD {
                image::imageops::invert(&mut gray);
                DynamicImage::ImageLuma8(gray)
            } else {
                img
            }
        } else {
            img
        };

        let tmp1 = tempfile::Builder::new()
            .prefix("agent-iphone-ocr-")
            .suffix(".png")
            .tempfile()?;
        prepared.save_with_format(tmp1.path(), ImageFormat::Png)?;

        let min_conf = options
            .min_confidence
            .unwrap_or(DEFAULT_TESSERACT_MIN_CONFIDENCE);
        let mut elements = Self::run_tsv(binary, tmp1.path(), &lang, min_conf);

        if options.multi_scale && elements.len() < 12 {
            let (w, h) = prepared.dimensions();
            let gray = prepared.to_luma8();
            let upscaled = image::imageops::resize(
                &gray,
                (w * 2).max(1),
                (h * 2).max(1),
                FilterType::Lanczos3,
            );
            let tmp2 = tempfile::Builder::new()
                .prefix("agent-iphone-ocr-2x-")
                .suffix(".png")
                .tempfile()?;
            DynamicImage::ImageLuma8(upscaled).save_with_format(tmp2.path(), ImageFormat::Png)?;
            let scaled: Vec<UiElement> = Self::run_tsv(binary, tmp2.path(), &lang, min_conf)
                .into_iter()
                .filter(|el| el.confidence.unwrap_or(0.0) >= 45.0)
                .map(|el| {
                    let b = Bounds {
                        x: el.bounds.x / 2,
                        y: el.bounds.y / 2,
                        width: (el.bounds.width / 2).max(1),
                        height: (el.bounds.height / 2).max(1),
                    };
                    UiElement::new(el.ref_id, el.label, b, el.role, el.confidence, el.source)
                })
                .collect();
            elements = merge_ocr_elements(elements, scaled, 0.5);
        }

        if options.offset_x != 0 || options.offset_y != 0 {
            elements = elements
                .into_iter()
                .map(|el| el.with_offset(options.offset_x, options.offset_y))
                .collect();
        }
        Ok(elements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tsv_lines_and_merges_multiscale() {
        let tsv = "\
level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext
5\t1\t1\t1\t1\t1\t20\t100\t40\t20\t95.0\tWi-Fi
5\t1\t1\t1\t1\t2\t65\t100\t60\t20\t91.0\tSettings
5\t1\t2\t1\t1\t1\t20\t200\t80\t22\t88.0\tGeneral
5\t1\t3\t1\t1\t1\t20\t300\t30\t15\t12.0\tNoise
";
        let els = parse_tesseract_tsv(tsv, 35.0);
        assert_eq!(els.len(), 2);
        assert_eq!(els[0].ref_id, "@e1");
        assert_eq!(els[0].label, "Wi-Fi Settings");
        assert_eq!(
            els[0].bounds,
            Bounds {
                x: 20,
                y: 100,
                width: 105,
                height: 20
            }
        );
        assert_eq!(els[1].ref_id, "@e2");
        assert_eq!(els[1].label, "General");

        // Second pass adds a new label and improves confidence on overlapping General
        let second = vec![
            UiElement::new(
                "@e1",
                "General",
                Bounds {
                    x: 20,
                    y: 200,
                    width: 80,
                    height: 22,
                },
                "text",
                Some(96.0),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "About",
                Bounds {
                    x: 20,
                    y: 260,
                    width: 60,
                    height: 20,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
        ];
        let merged = merge_ocr_elements(els, second, 0.5);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[1].confidence, Some(96.0));
        assert_eq!(merged[2].ref_id, "@e3");
        assert_eq!(merged[2].label, "About");
    }

    #[test]
    fn resolves_targets_by_ref_badge_number_and_label() {
        let els = vec![
            UiElement::new(
                "@e1",
                "설정",
                Bounds {
                    x: 10,
                    y: 10,
                    width: 50,
                    height: 20,
                },
                "text",
                Some(95.0),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "일반",
                Bounds {
                    x: 10,
                    y: 60,
                    width: 50,
                    height: 20,
                },
                "button",
                Some(92.0),
                "vision",
            ),
        ];
        assert_eq!(
            resolve_element_target(&els, Some("@e2"), None, None, None)
                .unwrap()
                .label,
            "일반"
        );
        assert_eq!(
            resolve_element_target(&els, Some("0002"), None, None, None)
                .unwrap()
                .label,
            "일반"
        );
        assert_eq!(
            resolve_element_target(&els, None, Some("설정"), None, None)
                .unwrap()
                .ref_id,
            "@e1"
        );
    }

    #[test]
    fn diagnose_ocr_backends_follows_deterministic_apple_onnx_tesseract_order() {
        use crate::onnx_vision::VisionRuntimeInfo;

        let tess_ok = TesseractInfo {
            available: true,
            binary: Some("/usr/bin/tesseract".into()),
            languages: vec!["eng".into(), "kor".into()],
        };
        let tess_missing = TesseractInfo {
            available: false,
            binary: None,
            languages: vec![],
        };
        let vision_ok = VisionRuntimeInfo {
            available: true,
            ocr_available: true,
            icon_detector_available: false,
            onnx_feature_enabled: true,
            models_cached: true,
            omniparser_cached: false,
            korean_rec_cached: true,
            cache_dir: "/home/user/.cache/agent-iphone/models".into(),
            ocr_engine: Some("ort-rapidocr".into()),
            icon_detector: None,
        };
        let vision_missing = VisionRuntimeInfo {
            available: false,
            ocr_available: false,
            icon_detector_available: false,
            onnx_feature_enabled: false,
            models_cached: false,
            omniparser_cached: false,
            korean_rec_cached: false,
            cache_dir: "/home/user/.cache/agent-iphone/models".into(),
            ocr_engine: None,
            icon_detector: None,
        };

        // 1. AppleVision wins when available
        let d_apple = diagnose_ocr_backends(&tess_ok, &vision_ok, true);
        assert_eq!(d_apple.selected, OcrBackendKind::AppleVision);
        assert_eq!(
            d_apple.fallback_order,
            vec![
                OcrBackendKind::AppleVision,
                OcrBackendKind::Onnx,
                OcrBackendKind::Tesseract
            ]
        );
        assert!(d_apple.hint.is_none());

        // 2. Falls back to Onnx when AppleVision unavailable and ONNX cached
        let d_onnx = diagnose_ocr_backends(&tess_ok, &vision_ok, false);
        assert_eq!(d_onnx.selected, OcrBackendKind::Onnx);
        assert!(d_onnx.probes[1].selected);
        assert!(d_onnx.hint.is_none());

        // 3. Falls back to Tesseract when AppleVision & Onnx unavailable
        let d_tess = diagnose_ocr_backends(&tess_ok, &vision_missing, false);
        assert_eq!(d_tess.selected, OcrBackendKind::Tesseract);
        assert!(d_tess.probes[2].selected);
        assert!(d_tess.hint.is_none());

        // 4. Reports None with actionable hint when all backends unavailable
        let d_none = diagnose_ocr_backends(&tess_missing, &vision_missing, false);
        assert_eq!(d_none.selected, OcrBackendKind::None);
        assert!(
            d_none
                .hint
                .as_deref()
                .unwrap()
                .contains("AppleVision -> Onnx -> Tesseract")
        );

        // 5. Icon-detector-only cache must NOT be reported as ONNX OCR
        let vision_icon_only = VisionRuntimeInfo {
            available: true,
            ocr_available: false,
            icon_detector_available: true,
            onnx_feature_enabled: true,
            models_cached: false,
            omniparser_cached: true,
            korean_rec_cached: false,
            cache_dir: "/home/user/.cache/agent-iphone/models".into(),
            ocr_engine: None,
            icon_detector: Some("omniparser-yolov8-onnx".into()),
        };
        let d_icon_only_tess = diagnose_ocr_backends(&tess_ok, &vision_icon_only, false);
        assert_eq!(d_icon_only_tess.selected, OcrBackendKind::Tesseract);
        assert!(!d_icon_only_tess.probes[1].available);
        assert!(!d_icon_only_tess.probes[1].selected);

        let d_icon_only_none = diagnose_ocr_backends(&tess_missing, &vision_icon_only, false);
        assert_eq!(d_icon_only_none.selected, OcrBackendKind::None);
        assert!(!d_icon_only_none.probes[1].available);
        assert!(d_icon_only_none.hint.is_some());
    }

    #[test]
    fn stabilize_refs_and_element_level_diff_work_across_updates() {
        let mut seq = 1u64;
        let mut frame1 = vec![
            UiElement::new(
                "@e1",
                "Wi-Fi",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 200,
                    height: 40,
                },
                "switch",
                Some(100.0),
                "ax",
            ),
            UiElement::new(
                "@e2",
                "Bluetooth",
                Bounds {
                    x: 20,
                    y: 160,
                    width: 200,
                    height: 40,
                },
                "switch",
                Some(100.0),
                "ax",
            ),
        ];
        frame1[0].value = Some("0".into());
        frame1[1].value = Some("1".into());
        stabilize_element_refs(None, &mut frame1, &mut seq);
        assert_eq!(frame1[0].ref_id, "@e1");
        assert_eq!(frame1[1].ref_id, "@e2");

        // Frame 2: top banner inserted, Wi-Fi toggled 0 -> 1, Bluetooth unchanged
        let mut frame2 = vec![
            UiElement::new(
                "@e1",
                "Connected",
                Bounds {
                    x: 20,
                    y: 20,
                    width: 300,
                    height: 40,
                },
                "text",
                Some(95.0),
                "rapidocr",
            ),
            UiElement::new(
                "@e2",
                "Wi-Fi",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 200,
                    height: 40,
                },
                "switch",
                Some(100.0),
                "ax",
            ),
            UiElement::new(
                "@e3",
                "Bluetooth",
                Bounds {
                    x: 20,
                    y: 160,
                    width: 200,
                    height: 40,
                },
                "switch",
                Some(100.0),
                "ax",
            ),
        ];
        frame2[1].value = Some("1".into());
        frame2[2].value = Some("1".into());
        stabilize_element_refs(Some(&frame1), &mut frame2, &mut seq);

        // Wi-Fi keeps @e1, Bluetooth keeps @e2, new banner gets @e3
        assert_eq!(frame2[0].ref_id, "@e3");
        assert_eq!(frame2[1].ref_id, "@e1");
        assert_eq!(frame2[2].ref_id, "@e2");

        let mk_rec = |id: &str, sha: &str, els: Vec<UiElement>| ObservationRecord {
            observation_id: id.into(),
            image_sha256: sha.into(),
            screenshot_path: "/tmp/a.png".into(),
            geometry: ObservationGeometry {
                width: 393,
                height: 852,
                source_width: 393,
                source_height: 852,
                orientation: "portrait".into(),
            },
            capture_method: "test".into(),
            captured_at: "now".into(),
            elements: els,
        };
        let r1 = mk_rec("o1", "aaa", frame1);
        let r2 = mk_rec("o2", "bbb", frame2);
        let diff = diff_observations(Some(&r1), &r2);
        assert!(diff.changed);
        assert_eq!(diff.added.len(), 1);
        assert_eq!(diff.added[0].ref_id, "@e3");
        assert_eq!(diff.modified.len(), 1);
        assert_eq!(diff.modified[0].ref_id, "@e1");
        assert!(diff.lines.iter().any(|l| l.starts_with("+ @e3")));
        assert!(diff.lines.iter().any(|l| l.starts_with("~ @e1")));
    }

    #[test]
    fn recover_bottom_tab_bar_slots_fills_missing_middle_slot() {
        // 1179x2556 portrait screen, 5-tab bar at y=2350 (slots centers ~118, 354, 590, 825, 1061)
        // Missing slot 2 (center ~590)
        let mut els = vec![
            UiElement::new(
                "@e1",
                "Home",
                Bounds {
                    x: 68,
                    y: 2320,
                    width: 100,
                    height: 80,
                },
                "tab",
                Some(90.0),
                "omniparser+ax",
            ),
            UiElement::new(
                "@e2",
                "Search",
                Bounds {
                    x: 304,
                    y: 2320,
                    width: 100,
                    height: 80,
                },
                "tab",
                Some(90.0),
                "omniparser+ax",
            ),
            UiElement::new(
                "@e3",
                "Bell",
                Bounds {
                    x: 775,
                    y: 2320,
                    width: 100,
                    height: 80,
                },
                "tab",
                Some(90.0),
                "omniparser+ax",
            ),
            UiElement::new(
                "@e4",
                "Chat",
                Bounds {
                    x: 1011,
                    y: 2320,
                    width: 100,
                    height: 80,
                },
                "tab",
                Some(90.0),
                "omniparser+ax",
            ),
        ];
        let added = recover_bottom_tab_bar_slots(&mut els, 1179, 2556);
        assert_eq!(added, 1);
        assert_eq!(els.len(), 5);
        let recovered = els
            .iter()
            .find(|e| e.source == "tab_slot_recovery")
            .unwrap();
        assert_eq!(recovered.role, "tab");
        assert!((recovered.center.x - 590).abs() <= 15);
    }

    #[test]
    fn elements_mode_parses_ax_and_hybrid_aliases() {
        assert_eq!(ElementsMode::parse("auto").unwrap(), ElementsMode::Auto);
        assert_eq!(ElementsMode::parse("ax").unwrap(), ElementsMode::Ax);
        assert_eq!(ElementsMode::parse("tree").unwrap(), ElementsMode::Ax);
        assert_eq!(ElementsMode::parse("hybrid").unwrap(), ElementsMode::Hybrid);
        assert_eq!(ElementsMode::parse("ax+ocr").unwrap(), ElementsMode::Hybrid);
        assert_eq!(ElementsMode::parse("fused").unwrap(), ElementsMode::Hybrid);
        assert_eq!(ElementsMode::parse("vision").unwrap(), ElementsMode::Vision);
        assert_eq!(ElementsMode::parse("ocr").unwrap(), ElementsMode::Ocr);
        assert_eq!(ElementsMode::parse("none").unwrap(), ElementsMode::None);
        assert_eq!(ElementsMode::parse("off").unwrap(), ElementsMode::None);
        assert!(ElementsMode::parse("unknown_mode").is_err());
    }
}
