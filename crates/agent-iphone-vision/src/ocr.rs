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
    VisionOcr,
    Ocr,
    None,
}

impl ElementsMode {
    pub fn parse(raw: &str) -> VisionResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ax" | "tree" => Ok(Self::Ax),
            "hybrid" | "ax+ocr" | "fused" => Ok(Self::Hybrid),
            "vision" | "aether" | "detect" => Ok(Self::Vision),
            "vision+ocr" | "vision_ocr" | "vision-ocr" => Ok(Self::VisionOcr),
            "ocr" => Ok(Self::Ocr),
            "none" | "off" => Ok(Self::None),
            other => Err(VisionError::InvalidParams(format!(
                "unsupported elements_mode {other:?}; expected auto, ax, hybrid, vision, vision+ocr, ocr, or none"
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

fn serde_default_true() -> bool {
    true
}

fn serde_is_true(v: &bool) -> bool {
    *v
}

fn serde_is_false(v: &bool) -> bool {
    !*v
}

/// Returns `true` when an element role represents an interactive iOS/UI control.
pub fn is_interactive_ui_role(role: &str) -> bool {
    let r = role.trim().to_ascii_lowercase();
    let stripped = r.strip_prefix("xcuielementtype").unwrap_or(&r);
    matches!(
        stripped,
        "button"
            | "link"
            | "switch"
            | "toggle"
            | "checkbox"
            | "check_box"
            | "radio"
            | "radio_button"
            | "slider"
            | "stepper"
            | "tab"
            | "tab_item"
            | "cell"
            | "row"
            | "search"
            | "search_field"
            | "searchfield"
            | "text_field"
            | "textfield"
            | "secure_text_field"
            | "securetextfield"
            | "text_view"
            | "textview"
            | "input"
            | "edit_text"
            | "menu_item"
            | "menuitem"
            | "segmented_control"
            | "segmentedcontrol"
            | "picker"
            | "picker_wheel"
            | "date_picker"
            | "page_indicator"
            | "keyboard_key"
            | "key"
            | "disclosure_triangle"
            | "pop_up_button"
            | "combobox"
            | "icon"
            | "clickable"
    )
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiElement {
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub bounds: Bounds,
    pub center: Point2i,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    pub source: String,
    /// Origin of `(bounds, center)`: `"tree"` (OS accessibility tree) or `"pixels"` (Vision/OCR).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_source: Option<String>,
    /// Whether the element is enabled (defaults to `true`; omitted when `true` to keep JSON compact).
    #[serde(default = "serde_default_true", skip_serializing_if = "serde_is_true")]
    pub enabled: bool,
    /// Whether the element is clickable/interactive (omitted when `false`).
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub clickable: bool,
    /// Whether the element is selected (omitted when `false`).
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub selected: bool,
    /// Whether the element is checked/on (omitted when `false`).
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub checked: bool,
    /// Whether the element is expanded (omitted when `false`).
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub expanded: bool,
    /// Whether the element currently has keyboard/accessibility focus (omitted when `false`).
    #[serde(default, skip_serializing_if = "serde_is_false")]
    pub focused: bool,
    /// Optional accessibility hint (omitted when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Optional AX tree depth (omitted when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<usize>,
}

impl Default for UiElement {
    fn default() -> Self {
        Self {
            ref_id: String::new(),
            role: String::new(),
            identifier: None,
            label: String::new(),
            value: None,
            bounds: Bounds {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            center: Point2i { x: 0, y: 0 },
            confidence: None,
            source: String::new(),
            coord_source: None,
            enabled: true,
            clickable: false,
            selected: false,
            checked: false,
            expanded: false,
            focused: false,
            hint: None,
            depth: None,
        }
    }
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
        let role_str = role.into();
        let clickable = is_interactive_ui_role(&role_str);
        let coord_source = Some(if src == "ax" { "tree" } else { "pixels" }.to_string());
        Self {
            ref_id: ref_id.into(),
            role: role_str,
            identifier: None,
            label: label.into(),
            value: None,
            bounds,
            center: Point2i { x: cx, y: cy },
            confidence,
            source: src,
            coord_source,
            enabled: true,
            clickable,
            selected: false,
            checked: false,
            expanded: false,
            focused: false,
            hint: None,
            depth: None,
        }
    }

    pub fn is_interactive(&self) -> bool {
        self.clickable || is_interactive_ui_role(&self.role)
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

fn median_f64(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn compute_row_sibling_contexts(elements: &[UiElement], row_tol: f64) -> Vec<Option<String>> {
    let mut key_counts: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::with_capacity(elements.len());
    for el in elements {
        let lbl = el.label.trim().to_ascii_lowercase();
        if !lbl.is_empty() {
            *key_counts.entry((el.role.clone(), lbl)).or_insert(0) += 1;
        }
    }

    elements
        .iter()
        .enumerate()
        .map(|(i, el)| {
            let own_lbl = el.label.trim();
            let mut best: Option<(bool, i32, String)> = None;
            for (j, other) in elements.iter().enumerate() {
                if i == j {
                    continue;
                }
                if f64::from((other.center.y - el.center.y).abs()) > row_tol {
                    continue;
                }
                let olbl = other.label.trim();
                if olbl.is_empty() || olbl.eq_ignore_ascii_case(own_lbl) {
                    continue;
                }
                let olbl_lc = olbl.to_ascii_lowercase();
                let is_unique = key_counts
                    .get(&(other.role.clone(), olbl_lc.clone()))
                    .copied()
                    .unwrap_or(0)
                    == 1;
                let dx = (other.center.x - el.center.x).abs();
                let better = best.as_ref().is_none_or(|(b_uniq, b_dx, _)| {
                    (is_unique && !*b_uniq) || (is_unique == *b_uniq && dx < *b_dx)
                });
                if better {
                    best = Some((is_unique, dx, olbl_lc));
                }
            }
            best.map(|(_, _, lbl)| lbl)
        })
        .collect()
}

/// Preserve stable `@eN` refs across consecutive observations on the same screen.
///
/// Matches each element in `curr` against `prev` using order-independent best-score
/// bipartite matching with DPI-adaptive spatial tolerances and scroll-`dy` compensation:
/// 0. Estimates coherent vertical scroll displacement (`scroll_dy`) from globally unique
///    `(identifier, role)` and `(role, label)` anchor pairs when `>= 2` moving anchors agree
///    within a tight MAD tolerance.
/// 1. Same `(identifier, role)` + nearest (stationary or scroll-compensated) center (`<= tol_id`)
/// 2. Same `(role, label)` + scroll-compensated proximity with stationary chrome fallback
///    and same-row sibling context tiebreaking
/// 3. Same `role` + strong geometric overlap (`IoU >= 0.60`, catching in-place value/label edits)
///
/// Computes `max_seen` over ALL `prev` elements so newly added elements never collide
/// with refs that just disappeared.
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

    // Scale spatial tolerances to the coordinate space (logical points vs @3x Retina pixels).
    let max_extent = prev
        .iter()
        .chain(curr.iter())
        .map(|el| (el.bounds.x + el.bounds.width).max(el.bounds.y + el.bounds.height))
        .max()
        .unwrap_or(1000) as f64;
    let tol_id = (max_extent * 0.09).clamp(60.0, 220.0);
    let tol_lbl = (max_extent * 0.065).clamp(45.0, 160.0);
    let tol_x = (max_extent * 0.03).clamp(24.0, 64.0);
    let row_tol = (max_extent * 0.025).clamp(16.0, 48.0);
    let min_scroll_dy = 12.0;

    // Pre-pass: estimate coherent vertical scroll displacement `scroll_dy` from globally unique
    // `(identifier, role)` and `(role, label)` anchor pairs that moved vertically.
    let mut prev_id_map: std::collections::HashMap<(&str, &str), Vec<usize>> =
        std::collections::HashMap::new();
    let mut curr_id_map: std::collections::HashMap<(&str, &str), Vec<usize>> =
        std::collections::HashMap::new();
    let mut prev_lbl_map: std::collections::HashMap<(String, String), Vec<usize>> =
        std::collections::HashMap::new();
    let mut curr_lbl_map: std::collections::HashMap<(String, String), Vec<usize>> =
        std::collections::HashMap::new();

    for (pi, pel) in prev.iter().enumerate() {
        if let Some(id) = pel.identifier.as_deref().filter(|s| !s.is_empty()) {
            prev_id_map
                .entry((id, pel.role.as_str()))
                .or_default()
                .push(pi);
        }
        let lbl = pel.label.trim().to_ascii_lowercase();
        if !lbl.is_empty() {
            prev_lbl_map
                .entry((pel.role.clone(), lbl))
                .or_default()
                .push(pi);
        }
    }
    for (ci, cel) in curr.iter().enumerate() {
        if let Some(id) = cel.identifier.as_deref().filter(|s| !s.is_empty()) {
            curr_id_map
                .entry((id, cel.role.as_str()))
                .or_default()
                .push(ci);
        }
        let lbl = cel.label.trim().to_ascii_lowercase();
        if !lbl.is_empty() {
            curr_lbl_map
                .entry((cel.role.clone(), lbl))
                .or_default()
                .push(ci);
        }
    }

    let mut anchor_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut anchor_samples: Vec<(f64, i32)> = Vec::new(); // (dy, prev_center_y)
    for (key, c_idxs) in &curr_id_map {
        if c_idxs.len() == 1
            && let Some(p_idxs) = prev_id_map.get(key)
            && p_idxs.len() == 1
        {
            let ci = c_idxs[0];
            let pi = p_idxs[0];
            let dx = f64::from((curr[ci].center.x - prev[pi].center.x).abs());
            let dy = f64::from(curr[ci].center.y - prev[pi].center.y);
            if dx <= tol_x && dy.abs() >= min_scroll_dy && dy.abs() <= max_extent * 0.90 {
                if anchor_pairs.insert((ci, pi)) {
                    anchor_samples.push((dy, prev[pi].center.y));
                }
            }
        }
    }
    for (key, c_idxs) in &curr_lbl_map {
        if c_idxs.len() == 1
            && let Some(p_idxs) = prev_lbl_map.get(key)
            && p_idxs.len() == 1
        {
            let ci = c_idxs[0];
            let pi = p_idxs[0];
            let dx = f64::from((curr[ci].center.x - prev[pi].center.x).abs());
            let dy = f64::from(curr[ci].center.y - prev[pi].center.y);
            if dx <= tol_x && dy.abs() >= min_scroll_dy && dy.abs() <= max_extent * 0.90 {
                if anchor_pairs.insert((ci, pi)) {
                    anchor_samples.push((dy, prev[pi].center.y));
                }
            }
        }
    }

    let mut scroll_dy: Option<f64> = None;
    let mut scroll_prev_y_span: Option<(i32, i32)> = None;
    if anchor_samples.len() >= 2 {
        let mut dys: Vec<f64> = anchor_samples.iter().map(|&(dy, _)| dy).collect();
        dys.sort_by(f64::total_cmp);
        let med = median_f64(&dys);
        let mut abs_devs: Vec<f64> = dys.iter().map(|&d| (d - med).abs()).collect();
        abs_devs.sort_by(f64::total_cmp);
        let mad = median_f64(&abs_devs);
        let mad_tol = (max_extent * 0.02).max(18.0);
        if mad <= mad_tol && med.abs() >= min_scroll_dy {
            scroll_dy = Some(med);
            let coherent_ys: Vec<i32> = anchor_samples
                .iter()
                .filter(|&&(dy, _)| (dy - med).abs() <= mad_tol * 1.5)
                .map(|&(_, py)| py)
                .collect();
            if let (Some(&ymin), Some(&ymax)) = (coherent_ys.iter().min(), coherent_ys.iter().max())
            {
                let pad = (row_tol * 2.0).round() as i32;
                scroll_prev_y_span = Some((ymin - pad, ymax + pad));
            }
        }
    }

    let prev_row_sib = compute_row_sibling_contexts(prev, row_tol);
    let curr_row_sib = compute_row_sibling_contexts(curr, row_tol);

    let mut used_prev = vec![false; prev.len()];
    let mut matched: Vec<Option<usize>> = vec![None; curr.len()];

    // Pass 1: exact (identifier, role) — sorted globally by smallest distance (order-independent).
    let mut pass1: Vec<(u8, f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        let Some(cid) = cel.identifier.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        for (pi, pel) in prev.iter().enumerate() {
            if pel.role != cel.role || pel.identifier.as_deref() != Some(cid) {
                continue;
            }
            let raw_dist = center_dist_f64(&cel.center, &pel.center);
            let raw_iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            if let Some(sdy) = scroll_dy {
                let shifted_dx = f64::from(cel.center.x - pel.center.x);
                let shifted_dy = f64::from(cel.center.y) - (f64::from(pel.center.y) + sdy);
                let shifted_dist = (shifted_dx * shifted_dx + shifted_dy * shifted_dy).sqrt();
                if shifted_dist <= tol_id {
                    pass1.push((0, shifted_dist, ci, pi));
                } else if raw_iou >= 0.50 || raw_dist <= 16.0 || raw_dist <= tol_id {
                    pass1.push((1, raw_dist, ci, pi));
                }
            } else if raw_dist <= tol_id {
                pass1.push((0, raw_dist, ci, pi));
            }
        }
    }
    pass1.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| (a.2, a.3).cmp(&(b.2, b.3)))
    });
    for (_, _, ci, pi) in pass1 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    // Pass 2: exact (role, label) + scroll-compensated spatial proximity + row-context tiebreaker.
    // Tuple: (match_tier, sibling_status, eff_dist, ci, pi)
    let mut pass2: Vec<(u8, u8, f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() || cel.label.trim().is_empty() {
            continue;
        }
        let lbl_key = (cel.role.clone(), cel.label.trim().to_ascii_lowercase());
        let is_duplicate_label = curr_lbl_map.get(&lbl_key).is_some_and(|v| v.len() > 1)
            || prev_lbl_map.get(&lbl_key).is_some_and(|v| v.len() > 1);

        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi]
                || pel.role != cel.role
                || !pel.label.trim().eq_ignore_ascii_case(cel.label.trim())
            {
                continue;
            }
            let sibling_status: u8 =
                match (curr_row_sib[ci].as_deref(), prev_row_sib[pi].as_deref()) {
                    (Some(sc), Some(sp)) if sc == sp => 0,
                    (Some(_), Some(_)) => 2,
                    _ => 1,
                };
            let raw_iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
            let raw_dist = center_dist_f64(&cel.center, &pel.center);

            if let Some(sdy) = scroll_dy {
                let shifted_dx = f64::from(cel.center.x - pel.center.x);
                let shifted_dy = f64::from(cel.center.y) - (f64::from(pel.center.y) + sdy);
                let shifted_dist = (shifted_dx * shifted_dx + shifted_dy * shifted_dy).sqrt();
                let shifted_bounds = pel.bounds.offset(0, sdy.round() as i32);
                let shifted_iou = bounds_iou_f64(&cel.bounds, &shifted_bounds);

                let scrolled_ok = shifted_iou >= 0.25 || shifted_dist <= tol_lbl;
                let stationary_ok = (raw_iou >= 0.50 || raw_dist <= 16.0) && sibling_status != 2;

                if scrolled_ok {
                    // Reject duplicate-label cross-row matches whose row sibling conflicts.
                    if !(is_duplicate_label && sibling_status == 2 && shifted_dist > 12.0) {
                        pass2.push((0, sibling_status, shifted_dist, ci, pi));
                    }
                } else if stationary_ok {
                    // Preserve stationary chrome (NavBar/TabBar) that did not move with the scroll.
                    let in_scroll_band = scroll_prev_y_span
                        .is_some_and(|(ymin, ymax)| pel.center.y >= ymin && pel.center.y <= ymax);
                    if !(is_duplicate_label && in_scroll_band) {
                        pass2.push((1, sibling_status, raw_dist, ci, pi));
                    }
                }
            } else if raw_iou >= 0.25 || raw_dist <= tol_lbl {
                let tier = if is_duplicate_label && sibling_status == 2 {
                    1
                } else {
                    0
                };
                pass2.push((tier, sibling_status, raw_dist, ci, pi));
            }
        }
    }
    pass2.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| (a.3, a.4).cmp(&(b.3, b.4)))
    });
    for (_, _, _, ci, pi) in pass2 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
        }
    }

    // Pass 3: same role + IoU >= 0.60 (in-place value/label mutation) — sorted by highest IoU.
    let mut pass3: Vec<(f64, usize, usize)> = Vec::new();
    for (ci, cel) in curr.iter().enumerate() {
        if matched[ci].is_some() {
            continue;
        }
        for (pi, pel) in prev.iter().enumerate() {
            if used_prev[pi] || pel.role != cel.role {
                continue;
            }
            if let Some(sdy) = scroll_dy {
                let shifted_bounds = pel.bounds.offset(0, sdy.round() as i32);
                let shifted_iou = bounds_iou_f64(&cel.bounds, &shifted_bounds);
                if shifted_iou >= 0.60 {
                    pass3.push((shifted_iou, ci, pi));
                    continue;
                }
                // Only allow unshifted in-place mutation outside the scrolled list band
                // (e.g. a stationary NavBar title changing while a list scrolls below).
                let in_scroll_band = scroll_prev_y_span
                    .is_some_and(|(ymin, ymax)| pel.center.y >= ymin && pel.center.y <= ymax);
                if !in_scroll_band {
                    let raw_iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
                    if raw_iou >= 0.60 {
                        pass3.push((raw_iou, ci, pi));
                    }
                }
            } else {
                let iou = bounds_iou_f64(&cel.bounds, &pel.bounds);
                if iou >= 0.60 {
                    pass3.push((iou, ci, pi));
                }
            }
        }
    }
    pass3.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
    });
    for (_, ci, pi) in pass3 {
        if matched[ci].is_none() && !used_prev[pi] {
            matched[ci] = Some(pi);
            used_prev[pi] = true;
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

    // Scan ALL `prev` elements (not only matched ones) so newly appearing elements never
    // reuse a ref ID that just disappeared from `prev`.
    let mut max_seen = (*next_ref_seq).saturating_sub(1);
    for pel in prev {
        if let Ok(num) = pel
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
/// spaced 4- or 5-column portrait tab bar.
///
/// Strictly gated to portrait full-screen captures (`image_h > image_w`) in the bottom 12%
/// band (`0.86*H..0.975*H`), excluding Safari URL pills, keyboards, and unaligned peers.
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

    // Abort if a wide horizontal bar/pill (e.g. Safari bottom URL bar) occupies the same band.
    let has_wide_bottom_bar = elements.iter().any(|el| {
        let cy = f64::from(el.center.y);
        cy >= band_top && cy <= band_bottom && f64::from(el.bounds.width) >= w * 0.35
    });
    if has_wide_bottom_bar {
        return 0;
    }

    // Collect compact bottom-chrome interactive/icon-like items (excluding keyboard/switch/search).
    let peers: Vec<&UiElement> = elements
        .iter()
        .filter(|el| {
            let role_l = el.role.to_ascii_lowercase();
            if role_l.contains("keyboard") || role_l.contains("switch") || role_l.contains("search")
            {
                return false;
            }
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

    // Try 5-slot first, then 4-slot evenly spaced tab bar grids; keep strictly slot-aligned peers.
    let mut best_grid: Option<(usize, Vec<bool>, Vec<&UiElement>)> = None;
    for slots in [5usize, 4usize] {
        let mut occupied = vec![false; slots];
        let mut aligned_peers: Vec<&UiElement> = Vec::new();
        let tol = w * 0.055;
        for &p in &best_cluster {
            let cx = f64::from(p.center.x);
            for (k, occ) in occupied.iter_mut().enumerate() {
                let slot_cx = (k as f64 + 0.5) * w / (slots as f64);
                if (cx - slot_cx).abs() <= tol {
                    *occ = true;
                    aligned_peers.push(p);
                    break;
                }
            }
        }
        let occ_count = occupied.iter().filter(|&&b| b).count();
        let missing = slots - occ_count;
        let max_missing = if slots == 5 { 2 } else { 1 };
        let min_slot = occupied.iter().position(|&b| b).unwrap_or(slots);
        let max_slot = occupied.iter().rposition(|&b| b).unwrap_or(0);
        let spans_both_halves = min_slot < slots / 2 && max_slot >= slots / 2;
        let heights_consistent = if aligned_peers.is_empty() {
            false
        } else {
            let min_h = aligned_peers
                .iter()
                .map(|p| p.bounds.height)
                .min()
                .unwrap_or(1)
                .max(1);
            let max_h = aligned_peers
                .iter()
                .map(|p| p.bounds.height)
                .max()
                .unwrap_or(1);
            max_h <= min_h * 2
        };
        if aligned_peers.len() >= 3
            && occ_count >= 3
            && missing >= 1
            && missing <= max_missing
            && spans_both_halves
            && heights_consistent
        {
            best_grid = Some((slots, occupied, aligned_peers));
            break;
        }
    }

    let Some((slots, occupied, aligned_peers)) = best_grid else {
        return 0;
    };

    // Median (y, width, height) strictly over slot-aligned peers.
    let mut ys: Vec<i32> = aligned_peers.iter().map(|p| p.bounds.y).collect();
    let mut ws: Vec<i32> = aligned_peers.iter().map(|p| p.bounds.width).collect();
    let mut hs: Vec<i32> = aligned_peers.iter().map(|p| p.bounds.height).collect();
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
        let row_band = (image_h / 80).max(16);
        elements.sort_by_key(|el| (el.bounds.y.div_euclid(row_band), el.bounds.x, el.bounds.y));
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
        let mut lines: Vec<String> = added
            .iter()
            .take(40)
            .map(|e| format!("+ {} [{}] {:?}", e.ref_id, e.role, e.label))
            .collect();
        if added.len() > 40 {
            lines.push(format!("... (+{} more changes)", added.len() - 40));
        }
        let mut seen = HashSet::new();
        let added_labels = curr
            .elements
            .iter()
            .filter(|e| seen.insert(e.label.as_str()))
            .map(|e| e.label.clone())
            .collect();
        return ObservationDiff {
            changed: true,
            previous_observation_id: None,
            added_labels,
            removed_labels: Vec::new(),
            added,
            removed: Vec::new(),
            modified: Vec::new(),
            lines,
        };
    };
    let prev_labels: HashSet<&str> = prev.elements.iter().map(|e| e.label.as_str()).collect();
    let curr_labels: HashSet<&str> = curr.elements.iter().map(|e| e.label.as_str()).collect();
    let mut seen_added = HashSet::new();
    let added_labels = curr
        .elements
        .iter()
        .filter(|e| !prev_labels.contains(e.label.as_str()) && seen_added.insert(e.label.as_str()))
        .map(|e| e.label.clone())
        .collect();
    let mut seen_removed = HashSet::new();
    let removed_labels = prev
        .elements
        .iter()
        .filter(|e| {
            !curr_labels.contains(e.label.as_str()) && seen_removed.insert(e.label.as_str())
        })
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
                if old.enabled != el.enabled {
                    changes.push(format!("enabled {} -> {}", old.enabled, el.enabled));
                }
                if old.selected != el.selected {
                    changes.push(format!("selected {} -> {}", old.selected, el.selected));
                }
                if old.checked != el.checked {
                    changes.push(format!("checked {} -> {}", old.checked, el.checked));
                }
                if old.expanded != el.expanded {
                    changes.push(format!("expanded {} -> {}", old.expanded, el.expanded));
                }
                if old.focused != el.focused {
                    changes.push(format!("focused {} -> {}", old.focused, el.focused));
                }
                let move_thresh = (f64::from(old.bounds.height.max(1)) * 0.4).clamp(16.0, 48.0);
                if center_dist_f64(&old.center, &el.center) > move_thresh {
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

    let total_changes = added.len() + removed.len() + modified.len();
    if total_changes > 40 {
        lines.push(format!("... (+{} more changes)", total_changes - 40));
    }

    let struct_changed = total_changes > 0;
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

fn normalize_target_label(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn strip_switch_state_suffix(s: &str) -> &str {
    s.strip_suffix(" (on)")
        .or_else(|| s.strip_suffix(" (off)"))
        .map(str::trim)
        .unwrap_or(s)
}

/// Resolve an element from an observation by `@eN` (or `@eN#gM`) ref, identifier, or label (+ optional role).
pub fn resolve_element_target<'a>(
    elements: &'a [UiElement],
    ref_id: Option<&str>,
    label: Option<&str>,
    identifier: Option<&str>,
    role: Option<&str>,
) -> Option<&'a UiElement> {
    if let Some(r_raw) = ref_id.map(str::trim).filter(|s| !s.is_empty()) {
        // Strip optional `#gN` generation suffix (e.g. `@e5#g3` -> `@e5`).
        let r = r_raw.split('#').next().unwrap_or(r_raw).trim();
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
    let role_matches = |e: &UiElement| -> bool {
        role_filter
            .as_deref()
            .is_none_or(|rf| e.role.eq_ignore_ascii_case(rf))
    };

    if let Some(id_q) = identifier.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(el) = elements
            .iter()
            .find(|e| e.identifier.as_deref() == Some(id_q) && role_matches(e))
        {
            return Some(el);
        }
    }

    if let Some(lbl_q) = label.map(str::trim).filter(|s| !s.is_empty()) {
        let q_norm = normalize_target_label(lbl_q);
        // 1. Exact normalized match (handles double spaces)
        if let Some(el) = elements
            .iter()
            .find(|e| role_matches(e) && normalize_target_label(&e.label) == q_norm)
        {
            return Some(el);
        }
        // 2. Exact match after stripping trailing ` (ON)` / ` (OFF)` switch state tags
        if let Some(el) = elements.iter().find(|e| {
            if !role_matches(e) {
                return false;
            }
            let norm = normalize_target_label(&e.label);
            strip_switch_state_suffix(&norm) == q_norm
        }) {
            return Some(el);
        }
        // 3. Ranked fallback: prefix/word-boundary match first, then shortest substring match
        let mut best_sub: Option<(u8, usize, &UiElement)> = None;
        for el in elements {
            if !role_matches(el) {
                continue;
            }
            let norm = normalize_target_label(&el.label);
            if !norm.contains(&q_norm) {
                continue;
            }
            let tier = if norm.starts_with(&q_norm) {
                0u8
            } else if norm.split_whitespace().any(|tok| tok == q_norm) {
                1u8
            } else {
                2u8
            };
            let len = norm.len();
            if best_sub.is_none_or(|(bt, bl, _)| (tier, len) < (bt, bl)) {
                best_sub = Some((tier, len, el));
            }
        }
        if let Some((_, _, el)) = best_sub {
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
    /// When `true` (e.g., `ElementsMode::Ocr`, `wait --text`, text-only `find`/`scroll --until`),
    /// run text OCR only and skip the heavy AetherUI / D-FINE icon detector model.
    pub skip_icon_detector: bool,
    /// When `true` (e.g., `ElementsMode::Vision` default fast path or `ElementsMode::Hybrid`
    /// when the native AX tree already provides text labels), run the AetherUI UI detector only
    /// and skip PaddleOCR (`ocr_det` + `korean_rec`). Automatically falls back to OCR when no
    /// detector weights are cached locally.
    pub skip_ocr: bool,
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
            skip_icon_detector: false,
            skip_ocr: false,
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
    let onnx_available =
        vision.onnx_feature_enabled && vision.ort_runtime_available && vision.models_cached;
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
            "ONNX runtime enabled ({}) and models cached at {}",
            crate::onnx_vision::active_execution_provider(),
            vision.cache_dir
        )
    } else if !vision.onnx_feature_enabled {
        "built without `onnx` feature".to_string()
    } else if !vision.ort_runtime_available {
        "ONNX Runtime shared library (libonnxruntime) not available at runtime".to_string()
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
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type CacheKey = (Option<String>, Option<String>);
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, TesseractInfo>>> = OnceLock::new();
    let key = (explicit.map(str::to_string), std::env::var("PATH").ok());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.clone();
    }

    let info = match find_tesseract_binary(explicit) {
        None => TesseractInfo {
            available: false,
            binary: None,
            languages: Vec::new(),
        },
        Some(bin) => {
            let mut langs = Vec::new();
            let mut list_cmd = Command::new(&bin);
            list_cmd.arg("--list-langs");
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt as _;
                list_cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
            if let Ok(out) = list_cmd.output() {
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
    };
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 16 {
            guard.clear();
        }
        guard.insert(key, info.clone());
    }
    info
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

    raw_items.sort_by_key(|item| (item.0.div_euclid(16), item.1, item.0));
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

fn candidate_contained_in_primary(primary: &Bounds, candidate: &Bounds) -> f64 {
    let ix1 = primary.x.max(candidate.x);
    let iy1 = primary.y.max(candidate.y);
    let ix2 = (primary.x + primary.width).min(candidate.x + candidate.width);
    let iy2 = (primary.y + primary.height).min(candidate.y + candidate.height);
    let iw = (ix2 - ix1).max(0) as f64;
    let ih = (iy2 - iy1).max(0) as f64;
    let inter = iw * ih;
    let cand_area = (candidate.width.max(0) as f64) * (candidate.height.max(0) as f64);
    if cand_area > 0.0 {
        inter / cand_area
    } else {
        0.0
    }
}

/// Merge two OCR passes, dropping duplicates (`IoU >= iou_threshold` picking best-IoU match,
/// plus containment dedup when a secondary single word is already contained in a primary line)
/// and renumbering `@e1..@eN` in row-band reading order.
pub fn merge_ocr_elements(
    primary: Vec<UiElement>,
    secondary: Vec<UiElement>,
    iou_threshold: f64,
) -> Vec<UiElement> {
    let mut merged = primary;
    for candidate in secondary {
        let mut best_match: Option<(usize, f64)> = None;
        let cand_norm = normalize_target_label(&candidate.label);
        let mut contained_dup = false;

        for (idx, current) in merged.iter().enumerate() {
            let iou = current.bounds.iou(&candidate.bounds);
            if iou >= iou_threshold && best_match.is_none_or(|(_, bi)| iou > bi) {
                best_match = Some((idx, iou));
            }
            if !cand_norm.is_empty()
                && candidate_contained_in_primary(&current.bounds, &candidate.bounds) >= 0.85
                && normalize_target_label(&current.label).contains(&cand_norm)
            {
                contained_dup = true;
            }
        }

        if let Some((idx, _)) = best_match {
            if candidate.confidence.unwrap_or(0.0) > merged[idx].confidence.unwrap_or(0.0) {
                merged[idx] = candidate;
            }
        } else if !contained_dup {
            merged.push(candidate);
        }
    }
    merged.sort_by_key(|el| (el.bounds.y.div_euclid(16), el.bounds.x, el.bounds.y));
    merged
        .into_iter()
        .enumerate()
        .map(|(idx, mut el)| {
            el.ref_id = format!("@e{}", idx + 1);
            el
        })
        .collect()
}

pub(crate) fn scale_down_2x_bounds(b: Bounds) -> Bounds {
    Bounds {
        x: (b.x + 1) / 2,
        y: (b.y + 1) / 2,
        width: ((b.width + 1) / 2).max(1),
        height: ((b.height + 1) / 2).max(1),
    }
}

pub(crate) fn effective_2x_min_conf(options: &OcrOptions) -> f64 {
    options.min_confidence.unwrap_or(45.0).max(0.0)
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
        let mut cmd = Command::new(binary);
        cmd.arg(image_path)
            .arg("stdout")
            .arg("-l")
            .arg(lang)
            .arg("--psm")
            .arg("11")
            .arg("tsv")
            .env("OMP_THREAD_LIMIT", "1");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let out = cmd.output();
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
            // Skip costly 2x upscale when the image is already high-DPI Retina (>= 1800px).
            if w.max(h) < 1800 {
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
                DynamicImage::ImageLuma8(upscaled)
                    .save_with_format(tmp2.path(), ImageFormat::Png)?;
                let pass2_min_conf = effective_2x_min_conf(options);
                let scaled: Vec<UiElement> =
                    Self::run_tsv(binary, tmp2.path(), &lang, pass2_min_conf)
                        .into_iter()
                        .filter(|el| el.confidence.unwrap_or(0.0) >= pass2_min_conf)
                        .map(|el| {
                            let b = scale_down_2x_bounds(el.bounds);
                            UiElement::new(
                                el.ref_id,
                                el.label,
                                b,
                                el.role,
                                el.confidence,
                                el.source,
                            )
                        })
                        .collect();
                elements = merge_ocr_elements(elements, scaled, 0.5);
            }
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
            ort_runtime_available: true,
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
            ort_runtime_available: false,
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
            ort_runtime_available: true,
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

        // 6. Models cached with onnx feature enabled, but libonnxruntime missing -> NOT available
        let vision_no_dylib = VisionRuntimeInfo {
            available: false,
            ocr_available: false,
            icon_detector_available: false,
            onnx_feature_enabled: true,
            ort_runtime_available: false,
            models_cached: true,
            omniparser_cached: true,
            korean_rec_cached: true,
            cache_dir: "/home/user/.cache/agent-iphone/models".into(),
            ocr_engine: None,
            icon_detector: None,
        };
        let d_no_dylib = diagnose_ocr_backends(&tess_ok, &vision_no_dylib, false);
        assert_eq!(d_no_dylib.selected, OcrBackendKind::Tesseract);
        assert!(!d_no_dylib.probes[1].available);
        assert!(d_no_dylib.probes[1].detail.contains("libonnxruntime"));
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
        assert_eq!(ElementsMode::parse("aether").unwrap(), ElementsMode::Vision);
        assert_eq!(ElementsMode::parse("detect").unwrap(), ElementsMode::Vision);
        assert_eq!(
            ElementsMode::parse("vision+ocr").unwrap(),
            ElementsMode::VisionOcr
        );
        assert_eq!(
            ElementsMode::parse("vision_ocr").unwrap(),
            ElementsMode::VisionOcr
        );
        assert_eq!(
            ElementsMode::parse("vision-ocr").unwrap(),
            ElementsMode::VisionOcr
        );
        assert_eq!(ElementsMode::parse("ocr").unwrap(), ElementsMode::Ocr);
        assert_eq!(ElementsMode::parse("none").unwrap(), ElementsMode::None);
        assert_eq!(ElementsMode::parse("off").unwrap(), ElementsMode::None);
        assert!(ElementsMode::parse("unknown_mode").is_err());
    }

    #[test]
    fn ocr_ref_resolution_stabilization_merge_diff_and_safari_tab_guard() {
        // 1. resolve_element_target supports #gN refs, switch tags, and ranked substring fallback
        let els = vec![
            UiElement::new(
                "@e1",
                "Add to Home Screen",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 240,
                    height: 30,
                },
                "text",
                Some(95.0),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "Auto-Correction (OFF)",
                Bounds {
                    x: 20,
                    y: 160,
                    width: 220,
                    height: 30,
                },
                "switch",
                Some(95.0),
                "aether",
            ),
            UiElement::new(
                "@e3",
                "Home",
                Bounds {
                    x: 20,
                    y: 220,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(95.0),
                "ocr",
            ),
            UiElement::new(
                "@e4",
                "Notification  Badges",
                Bounds {
                    x: 20,
                    y: 280,
                    width: 200,
                    height: 30,
                },
                "text",
                Some(95.0),
                "ocr",
            ),
        ];
        assert_eq!(
            resolve_element_target(&els, Some("@e2#g7"), None, None, None)
                .unwrap()
                .ref_id,
            "@e2"
        );
        assert_eq!(
            resolve_element_target(&els, None, Some("Auto-Correction"), None, None)
                .unwrap()
                .ref_id,
            "@e2"
        );
        assert_eq!(
            resolve_element_target(&els, None, Some("Home"), None, None)
                .unwrap()
                .ref_id,
            "@e3"
        );
        assert_eq!(
            resolve_element_target(&els, None, Some("Notification Badges"), None, None)
                .unwrap()
                .ref_id,
            "@e4"
        );

        // 2. stabilize_element_refs order-independent & no collision with removed ref
        let prev = vec![
            UiElement::new(
                "@e1",
                "Item",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "Gone",
                Bounds {
                    x: 20,
                    y: 160,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
        ];
        let mut curr = vec![
            UiElement::new(
                "@tmp1",
                "Item",
                Bounds {
                    x: 20,
                    y: 175,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
            UiElement::new(
                "@tmp2",
                "Item",
                Bounds {
                    x: 20,
                    y: 101,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
            UiElement::new(
                "@tmp3",
                "BrandNew",
                Bounds {
                    x: 20,
                    y: 240,
                    width: 80,
                    height: 30,
                },
                "text",
                Some(90.0),
                "ocr",
            ),
        ];
        let mut seq = 1u64;
        stabilize_element_refs(Some(&prev), &mut curr, &mut seq);
        assert_eq!(
            curr[1].ref_id, "@e1",
            "closer element must win @e1 over earlier farther element"
        );
        assert_ne!(
            curr[2].ref_id, "@e2",
            "new element must never reuse disappeared @e2"
        );

        // 3. merge_ocr_elements suppresses contained duplicate words & rounds 2x bounds
        let p1 = vec![UiElement::new(
            "@e1",
            "Wi-Fi Settings",
            Bounds {
                x: 20,
                y: 100,
                width: 200,
                height: 24,
            },
            "text",
            Some(92.0),
            "ocr",
        )];
        let p2 = vec![UiElement::new(
            "@e1",
            "Settings",
            Bounds {
                x: 100,
                y: 102,
                width: 90,
                height: 20,
            },
            "text",
            Some(95.0),
            "ocr",
        )];
        assert_eq!(merge_ocr_elements(p1, p2, 0.5).len(), 1);
        assert_eq!(
            scale_down_2x_bounds(Bounds {
                x: 21,
                y: 41,
                width: 101,
                height: 31
            }),
            Bounds {
                x: 11,
                y: 21,
                width: 51,
                height: 16
            }
        );
        assert_eq!(
            effective_2x_min_conf(&OcrOptions {
                min_confidence: Some(80.0),
                ..Default::default()
            }),
            80.0
        );

        // 4. Safari bottom bar with wide URL pill does NOT fabricate phantom tab slots
        let mut safari = vec![
            UiElement::new(
                "@e1",
                "<",
                Bounds {
                    x: 60,
                    y: 2340,
                    width: 80,
                    height: 70,
                },
                "button",
                Some(90.0),
                "aether",
            ),
            UiElement::new(
                "@e2",
                "excalidraw.com",
                Bounds {
                    x: 220,
                    y: 2340,
                    width: 650,
                    height: 70,
                },
                "search_field",
                Some(90.0),
                "aether",
            ),
            UiElement::new(
                "@e3",
                "Tabs",
                Bounds {
                    x: 960,
                    y: 2340,
                    width: 80,
                    height: 70,
                },
                "button",
                Some(90.0),
                "aether",
            ),
        ];
        assert_eq!(recover_bottom_tab_bar_slots(&mut safari, 1179, 2556), 0);

        // 5. diff_observations appends truncation summary when > 40 changes
        let many: Vec<UiElement> = (0..50)
            .map(|i| {
                UiElement::new(
                    format!("@e{}", i + 1),
                    format!("L{i}"),
                    Bounds {
                        x: 10,
                        y: i * 40,
                        width: 80,
                        height: 30,
                    },
                    "text",
                    Some(90.0),
                    "ocr",
                )
            })
            .collect();
        let rec = ObservationRecord {
            observation_id: "o".into(),
            image_sha256: "h".into(),
            screenshot_path: "/tmp/x.png".into(),
            geometry: ObservationGeometry {
                width: 393,
                height: 852,
                source_width: 393,
                source_height: 852,
                orientation: "portrait".into(),
            },
            capture_method: "t".into(),
            captured_at: "n".into(),
            elements: many,
        };
        let d = diff_observations(None, &rec);
        assert_eq!(
            d.lines.last().map(String::as_str),
            Some("... (+10 more changes)")
        );
    }

    #[test]
    fn ui_element_compact_serde_omits_defaults_and_preserves_rich_states() {
        let plain = UiElement::new(
            "@e1",
            "OK",
            Bounds {
                x: 10,
                y: 20,
                width: 80,
                height: 44,
            },
            "static_text",
            None,
            "ax",
        );
        let v = serde_json::to_value(&plain).unwrap();
        let obj = v.as_object().unwrap();
        for omitted in [
            "identifier",
            "value",
            "confidence",
            "enabled",
            "clickable",
            "selected",
            "checked",
            "expanded",
            "focused",
            "hint",
            "depth",
        ] {
            assert!(
                !obj.contains_key(omitted),
                "default UiElement should omit {omitted}, got {v}"
            );
        }
        let rt: UiElement = serde_json::from_value(v).unwrap();
        assert_eq!(rt, plain);

        let mut disabled = plain.clone();
        disabled.role = "button".into();
        disabled.enabled = false;
        disabled.selected = true;
        disabled.checked = true;
        disabled.expanded = true;
        disabled.focused = true;
        disabled.clickable = true;
        disabled.hint = Some("Disabled until form valid".into());
        disabled.depth = Some(3);
        let v2 = serde_json::to_value(&disabled).unwrap();
        assert_eq!(v2["enabled"], false);
        assert_eq!(v2["selected"], true);
        assert_eq!(v2["checked"], true);
        assert_eq!(v2["expanded"], true);
        assert_eq!(v2["focused"], true);
        assert_eq!(v2["clickable"], true);
        assert_eq!(v2["hint"], "Disabled until form valid");
        assert_eq!(v2["depth"], 3);
        let rt2: UiElement = serde_json::from_value(v2).unwrap();
        assert_eq!(rt2, disabled);
    }

    #[test]
    fn stabilize_refs_scroll_dy_preserves_repeated_row_buttons_without_swaps() {
        let mk_row = |label: &str, y: i32| -> [UiElement; 2] {
            [
                UiElement::new(
                    "@tmp",
                    label,
                    Bounds {
                        x: 20,
                        y,
                        width: 180,
                        height: 40,
                    },
                    "text",
                    Some(98.0),
                    "ax",
                ),
                UiElement::new(
                    "@tmp",
                    "삭제",
                    Bounds {
                        x: 280,
                        y,
                        width: 72,
                        height: 40,
                    },
                    "button",
                    Some(98.0),
                    "ax",
                ),
            ]
        };

        // Frame 1: stationary NavBar + 5 rows ("항목 1".."항목 5", spaced 80px apart) + stationary TabBar.
        let mut frame1 = vec![UiElement::new(
            "@tmp",
            "목록",
            Bounds {
                x: 140,
                y: 24,
                width: 110,
                height: 36,
            },
            "text",
            Some(99.0),
            "ax",
        )];
        for i in 1..=5 {
            frame1.extend(mk_row(&format!("항목 {i}"), 120 + (i - 1) * 80));
        }
        frame1.push(UiElement::new(
            "@tmp",
            "홈",
            Bounds {
                x: 40,
                y: 780,
                width: 80,
                height: 44,
            },
            "tab",
            Some(99.0),
            "ax",
        ));

        let mut seq = 1u64;
        stabilize_element_refs(None, &mut frame1, &mut seq);

        let nav_ref = frame1[0].ref_id.clone();
        let tab_ref = frame1.last().unwrap().ref_id.clone();
        let row2_del_ref = frame1[4].ref_id.clone();
        let row3_lbl_ref = frame1[5].ref_id.clone();
        let row3_del_ref = frame1[6].ref_id.clone();
        let row4_del_ref = frame1[8].ref_id.clone();
        let row5_del_ref = frame1[10].ref_id.clone();
        let orig_refs: HashSet<String> = frame1.iter().map(|e| e.ref_id.clone()).collect();

        // Frame 2: scrolled upward by 160px (`dy = -160`).
        // "항목 1" exits viewport; "항목 2".."항목 5" shift by -160px (so "항목 3" now occupies
        // "항목 1"'s former y=120 slot!); "항목 6" enters at y=360.
        let mut frame2 = vec![UiElement::new(
            "@tmp",
            "목록",
            Bounds {
                x: 140,
                y: 24,
                width: 110,
                height: 36,
            },
            "text",
            Some(99.0),
            "ax",
        )];
        for i in 2..=6 {
            let y = 120 + (i - 1) * 80 - 160;
            frame2.extend(mk_row(&format!("항목 {i}"), y));
        }
        frame2.push(UiElement::new(
            "@tmp",
            "홈",
            Bounds {
                x: 40,
                y: 780,
                width: 80,
                height: 44,
            },
            "tab",
            Some(99.0),
            "ax",
        ));

        stabilize_element_refs(Some(&frame1), &mut frame2, &mut seq);

        // Stationary chrome keeps its original refs.
        assert_eq!(frame2[0].ref_id, nav_ref);
        assert_eq!(frame2.last().unwrap().ref_id, tab_ref);

        // Surviving rows keep their EXACT original @eN refs (zero cross-row swaps!).
        assert_eq!(frame2[2].ref_id, row2_del_ref, "항목 2 삭제 must keep ref");
        assert_eq!(frame2[3].ref_id, row3_lbl_ref, "항목 3 label must keep ref");
        assert_eq!(
            frame2[4].ref_id, row3_del_ref,
            "항목 3 삭제 at y=120 must keep its original ref and NOT steal 항목 1's ref"
        );
        assert_eq!(frame2[6].ref_id, row4_del_ref, "항목 4 삭제 must keep ref");
        assert_eq!(frame2[8].ref_id, row5_del_ref, "항목 5 삭제 must keep ref");

        // Newly entered "항목 6" and its "삭제" button must get brand-new refs.
        let row6_lbl_ref = &frame2[9].ref_id;
        let row6_del_ref = &frame2[10].ref_id;
        assert!(
            !orig_refs.contains(row6_lbl_ref),
            "항목 6 label must get brand-new ref, got {row6_lbl_ref}"
        );
        assert!(
            !orig_refs.contains(row6_del_ref),
            "항목 6 삭제 must get brand-new ref, got {row6_del_ref}"
        );
        assert_ne!(row6_lbl_ref, row6_del_ref);
    }
}
