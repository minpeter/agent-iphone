//! Sub-millisecond (`<1ms`) pure-Rust UI vision detectors:
//! - [`snap_point_to_element`] & [`spatial_kernel_consensus`] (DVB-Fovea nearest-target snap)
//! - [`detect_soft_keyboard`] (bottom-band visual keyboard geometry + AX keyboard role fusion)
//! - [`detect_spinner_motion`] (2-frame localized high-churn spinner / shimmer detector)
//! - [`detect_widget_states`] (checkbox / radio / switch / slider / disabled / unread-badge enrichment)

use std::collections::VecDeque;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, Point2i, UiElement, is_interactive_ui_role};
use crate::onnx_vision::classify_switch_state_rgb;

/// Default maximum point-to-element snap distance in pixels (roughly ~8pt @ 3x).
pub const DEFAULT_POINT_SNAP_RADIUS_PX: f64 = 24.0;
/// Default DVB-Fovea spatial kernel consensus radius in pixels.
pub const DEFAULT_KERNEL_CONSENSUS_RADIUS_PX: f64 = 20.0;

/// Result of refining a target coordinate via [`snap_point_to_element`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointSnapResult {
    pub original: Point2i,
    pub snapped: Point2i,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapped_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapped_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapped_role: Option<String>,
    pub distance_px: f64,
    pub inside_bounds: bool,
    pub did_snap: bool,
}

fn distance_point_to_bounds(pt: Point2i, b: Bounds) -> (f64, bool) {
    let x1 = b.x;
    let y1 = b.y;
    let x2 = b.x.saturating_add(b.width);
    let y2 = b.y.saturating_add(b.height);
    let dx = if pt.x < x1 {
        x1 - pt.x
    } else if pt.x > x2 {
        pt.x - x2
    } else {
        0
    };
    let dy = if pt.y < y1 {
        y1 - pt.y
    } else if pt.y > y2 {
        pt.y - y2
    } else {
        0
    };
    let inside = dx == 0 && dy == 0;
    let dist = ((f64::from(dx)).powi(2) + (f64::from(dy)).powi(2)).sqrt();
    (dist, inside)
}

/// `<1ms` nearest interactive element refinement (point snap).
///
/// If `point` lies inside one or more interactive elements, snaps to the center of the smallest
/// containing element (most specific hit target). Otherwise snaps to the nearest interactive
/// element whose border distance is within `max_snap_radius_px`.
pub fn snap_point_to_element(
    point: Point2i,
    elements: &[UiElement],
    max_snap_radius_px: f64,
) -> PointSnapResult {
    let radius = max_snap_radius_px.max(0.0);
    let mut best_inside: Option<(&UiElement, i64, f64)> = None;
    let mut best_near: Option<(&UiElement, f64, f64)> = None;

    for el in elements {
        if el.bounds.width <= 0 || el.bounds.height <= 0 || !el.enabled {
            continue;
        }
        let interactive = el.clickable || is_interactive_ui_role(&el.role);
        if !interactive {
            continue;
        }
        let (border_dist, inside) = distance_point_to_bounds(point, el.bounds);
        let (cx, cy) = el.bounds.center();
        let center_dist =
            ((f64::from(point.x - cx)).powi(2) + (f64::from(point.y - cy)).powi(2)).sqrt();
        let area = i64::from(el.bounds.width) * i64::from(el.bounds.height);

        if inside {
            match best_inside {
                Some((_, best_area, best_cdist))
                    if area < best_area || (area == best_area && center_dist < best_cdist) =>
                {
                    best_inside = Some((el, area, center_dist));
                }
                None => best_inside = Some((el, area, center_dist)),
                _ => {}
            }
        } else if border_dist <= radius {
            match best_near {
                Some((_, best_bdist, best_cdist))
                    if border_dist < best_bdist
                        || ((border_dist - best_bdist).abs() < 1e-6
                            && center_dist < best_cdist) =>
                {
                    best_near = Some((el, border_dist, center_dist));
                }
                None => best_near = Some((el, border_dist, center_dist)),
                _ => {}
            }
        }
    }

    if let Some((el, _, center_dist)) = best_inside {
        let (cx, cy) = el.bounds.center();
        return PointSnapResult {
            original: point,
            snapped: Point2i { x: cx, y: cy },
            snapped_ref: Some(el.ref_id.clone()),
            snapped_label: Some(el.label.clone()),
            snapped_role: Some(el.role.clone()),
            distance_px: (center_dist * 100.0).round() / 100.0,
            inside_bounds: true,
            did_snap: cx != point.x || cy != point.y,
        };
    }

    if let Some((el, border_dist, _)) = best_near {
        let (cx, cy) = el.bounds.center();
        return PointSnapResult {
            original: point,
            snapped: Point2i { x: cx, y: cy },
            snapped_ref: Some(el.ref_id.clone()),
            snapped_label: Some(el.label.clone()),
            snapped_role: Some(el.role.clone()),
            distance_px: (border_dist * 100.0).round() / 100.0,
            inside_bounds: false,
            did_snap: true,
        };
    }

    PointSnapResult {
        original: point,
        snapped: point,
        snapped_ref: None,
        snapped_label: None,
        snapped_role: None,
        distance_px: 0.0,
        inside_bounds: false,
        did_snap: false,
    }
}

/// DVB-Fovea `<1ms` Spatial Kernel Consensus over `(x, y, weight)` point proposals.
/// Returns the highest-density weighted centroid `(x, y, total_kernel_weight)`.
pub fn spatial_kernel_consensus(
    proposals: &[(f64, f64, f64)],
    radius_px: f64,
) -> Option<(f64, f64, f64)> {
    if proposals.is_empty() {
        return None;
    }
    let r = radius_px.max(1.0);
    let r2 = r * r;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_center = (0.0, 0.0, 0.0);

    for &(px, py, _) in proposals {
        let mut score = 0.0f64;
        let mut wx = 0.0f64;
        let mut wy = 0.0f64;
        for &(qx, qy, qw) in proposals {
            let w = qw.max(0.0);
            if w <= 0.0 {
                continue;
            }
            let d2 = (px - qx).powi(2) + (py - qy).powi(2);
            if d2 <= r2 {
                let k = w * (1.0 - d2 / r2);
                score += k;
                wx += qx * k;
                wy += qy * k;
            }
        }
        if score > best_score && score > 0.0 {
            best_score = score;
            best_center = (wx / score, wy / score, score);
        }
    }
    if best_score > 0.0 {
        Some(best_center)
    } else {
        None
    }
}

/// Fused visual + AX soft-keyboard detection result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftKeyboardState {
    pub visible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Bounds>,
    /// Safe vertical viewport coordinate (`y`) above the soft keyboard (or `img.height()` when hidden).
    pub safe_bottom_y: i32,
    pub key_count: usize,
    pub confidence: f64,
    /// Detection source: `"ax+visual"`, `"ax"`, `"visual"`, or `"none"`.
    pub source: String,
}

fn is_keyboard_key_element(el: &UiElement) -> bool {
    let role_lc = el.role.trim().to_ascii_lowercase();
    if role_lc == "keyboard_key"
        || role_lc == "key"
        || role_lc.contains("xcuielementtypekey")
        || role_lc == "keyboard"
        || role_lc.contains("xcuielementtypekeyboard")
    {
        return true;
    }
    // Single-letter/digit compact keycap button in bottom half
    let lbl = el.label.trim();
    if (role_lc == "button" || role_lc == "text") && lbl.chars().count() == 1 {
        let ch = lbl.chars().next().unwrap_or(' ');
        if ch.is_ascii_alphanumeric() {
            return true;
        }
    }
    false
}

/// Detect whether the iOS soft keyboard is visible by fusing AX/Vision key elements with
/// a fast bottom-band horizontal key-grid periodicity & tray-backdrop detector.
pub fn detect_soft_keyboard(img: &RgbImage, elements: &[UiElement]) -> SoftKeyboardState {
    let (w, h) = img.dimensions();
    let iw = w as i32;
    let ih = h as i32;
    if iw <= 0 || ih <= 0 {
        return SoftKeyboardState {
            visible: false,
            bounds: None,
            safe_bottom_y: ih,
            key_count: 0,
            confidence: 0.0,
            source: "none".to_string(),
        };
    }

    let min_kb_y = (f64::from(ih) * 0.52).round() as i32;
    let mut explicit_kb_bounds: Option<Bounds> = None;
    let mut key_boxes: Vec<Bounds> = Vec::new();

    for el in elements {
        let role_lc = el.role.trim().to_ascii_lowercase();
        if (role_lc == "keyboard" || role_lc.contains("xcuielementtypekeyboard"))
            && el.bounds.height >= ih / 6
            && el.bounds.width >= iw / 2
            && el.bounds.y >= ih / 3
        {
            explicit_kb_bounds = Some(el.bounds);
            continue;
        }
        if el.bounds.y >= min_kb_y
            && el.bounds.width > 0
            && el.bounds.height > 0
            && el.bounds.width <= iw / 2
            && el.bounds.height <= ih / 8
            && is_keyboard_key_element(el)
        {
            key_boxes.push(el.bounds);
        }
    }

    let ax_kb_bounds = if let Some(b) = explicit_kb_bounds {
        Some(b)
    } else if key_boxes.len() >= 6 {
        let min_x = key_boxes.iter().map(|b| b.x).min().unwrap_or(0).max(0);
        let min_y = key_boxes
            .iter()
            .map(|b| b.y)
            .min()
            .unwrap_or(min_kb_y)
            .max(0);
        let max_x = key_boxes
            .iter()
            .map(|b| b.x + b.width)
            .max()
            .unwrap_or(iw)
            .min(iw);
        let max_y = key_boxes
            .iter()
            .map(|b| b.y + b.height)
            .max()
            .unwrap_or(ih)
            .min(ih);
        let span_w = max_x - min_x;
        let span_h = max_y - min_y;
        if span_w >= (iw * 55) / 100 && span_h >= ih / 8 {
            Some(Bounds {
                x: 0,
                y: (min_y - (ih / 40)).max(0),
                width: iw,
                height: ih - (min_y - (ih / 40)).max(0),
            })
        } else {
            None
        }
    } else {
        None
    };

    // Fast visual bottom-band check: scan horizontal rows in the bottom 36% of the frame for
    // repeated periodic keycap-to-gutter luminance transitions (>= 6 keys across >= 3 rows).
    let band_top = ((f64::from(ih) * 0.64).round() as u32).min(h.saturating_sub(1));
    let sample_step_y = ((h - band_top) / 18).max(1);
    let sample_step_x = (w / 120).max(1);
    let mut periodic_rows = 0usize;
    let mut first_periodic_y: Option<u32> = None;

    let mut y = band_top;
    while y < h.saturating_sub(2) {
        let mut transitions = 0usize;
        let mut prev_luma: Option<f64> = None;
        let mut x = (w / 20).max(1);
        let x_end = w.saturating_sub((w / 20).max(1));
        while x < x_end {
            let p = img.get_pixel(x, y);
            let l = 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
            if let Some(pl) = prev_luma
                && (l - pl).abs() >= 18.0
            {
                transitions += 1;
            }
            prev_luma = Some(l);
            x += sample_step_x;
        }
        // A QWERTY row has ~9-10 keys => ~16-24 key-gutter transitions across the width.
        if (12..=34).contains(&transitions) {
            periodic_rows += 1;
            if first_periodic_y.is_none() {
                first_periodic_y = Some(y);
            }
        }
        y += sample_step_y;
    }

    let visual_detected = periodic_rows >= 4;
    let visual_bounds = if visual_detected {
        let top_y = first_periodic_y.unwrap_or(band_top).saturating_sub(h / 40) as i32;
        Some(Bounds {
            x: 0,
            y: top_y.max(0),
            width: iw,
            height: (ih - top_y.max(0)).max(1),
        })
    } else {
        None
    };

    match (ax_kb_bounds, visual_bounds) {
        (Some(ab), Some(_)) => SoftKeyboardState {
            visible: true,
            bounds: Some(ab),
            safe_bottom_y: ab.y.clamp(0, ih),
            key_count: key_boxes.len(),
            confidence: 0.96,
            source: "ax+visual".to_string(),
        },
        (Some(ab), None) => SoftKeyboardState {
            visible: true,
            bounds: Some(ab),
            safe_bottom_y: ab.y.clamp(0, ih),
            key_count: key_boxes.len(),
            confidence: if explicit_kb_bounds.is_some() {
                0.95
            } else {
                0.88
            },
            source: "ax".to_string(),
        },
        (None, Some(vb)) => SoftKeyboardState {
            visible: true,
            bounds: Some(vb),
            safe_bottom_y: vb.y.clamp(0, ih),
            key_count: 0,
            confidence: 0.72,
            source: "visual".to_string(),
        },
        (None, None) => SoftKeyboardState {
            visible: false,
            bounds: None,
            safe_bottom_y: ih,
            key_count: key_boxes.len(),
            confidence: 0.0,
            source: "none".to_string(),
        },
    }
}

/// A localized animated spinner or shimmer loading region detected across 2 frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinnerRegion {
    pub bounds: Bounds,
    pub changed_ratio: f64,
    pub area_ratio: f64,
    /// `"spinner"` (compact square-ish activity indicator) or `"shimmer"` (wide loading bar).
    pub kind: String,
}

/// Output of [`detect_spinner_motion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinnerMotionReport {
    pub has_spinner: bool,
    pub loading_regions: Vec<SpinnerRegion>,
    pub global_changed_ratio: f64,
}

/// 2-frame `<1ms` localized high-churn small-region spinner / activity-indicator detector.
///
/// Divides the active viewport (below `ignore_top_ratio`) into 16×16 blocks, identifies compact
/// connected clusters of blocks undergoing localized pixel churn while the surrounding screen
/// stays static (`global_changed_ratio <= 0.20`), and classifies them as `"spinner"` or `"shimmer"`.
pub fn detect_spinner_motion(
    prev: &RgbImage,
    curr: &RgbImage,
    ignore_top_ratio: f64,
) -> VisionResult<SpinnerMotionReport> {
    if !(0.0..1.0).contains(&ignore_top_ratio) {
        return Err(VisionError::InvalidParams(format!(
            "ignore_top_ratio must be in [0.0, 1.0), got {ignore_top_ratio}"
        )));
    }
    let (w, h) = prev.dimensions();
    if w == 0 || h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions: {w}x{h}"
        )));
    }
    if curr.dimensions() != (w, h) {
        return Ok(SpinnerMotionReport {
            has_spinner: false,
            loading_regions: Vec::new(),
            global_changed_ratio: 1.0,
        });
    }

    let top_px = ((f64::from(h) * ignore_top_ratio).round() as u32).min(h.saturating_sub(1));
    let roi_h = h - top_px;
    let block = 16u32;
    let cols = w.div_ceil(block) as usize;
    let rows = roi_h.div_ceil(block) as usize;
    if cols == 0 || rows == 0 {
        return Ok(SpinnerMotionReport {
            has_spinner: false,
            loading_regions: Vec::new(),
            global_changed_ratio: 0.0,
        });
    }

    let mut active = vec![false; cols * rows];
    let mut block_ratios = vec![0.0f64; cols * rows];
    let mut total_samples = 0u64;
    let mut total_changed = 0u64;

    // Sample every 2nd pixel inside each 16x16 block for sub-millisecond speed.
    for br in 0..rows {
        let y_start = top_px + (br as u32) * block;
        let y_end = (y_start + block).min(h);
        for bc in 0..cols {
            let x_start = (bc as u32) * block;
            let x_end = (x_start + block).min(w);
            let mut b_tot = 0u32;
            let mut b_chg = 0u32;
            let mut y = y_start;
            while y < y_end {
                let mut x = x_start;
                while x < x_end {
                    let pa = prev.get_pixel(x, y);
                    let pb = curr.get_pixel(x, y);
                    let d = pa[0]
                        .abs_diff(pb[0])
                        .max(pa[1].abs_diff(pb[1]))
                        .max(pa[2].abs_diff(pb[2]));
                    if d >= 18 {
                        b_chg += 1;
                    }
                    b_tot += 1;
                    x += 2;
                }
                y += 2;
            }
            total_samples += u64::from(b_tot);
            total_changed += u64::from(b_chg);
            let ratio = if b_tot > 0 {
                f64::from(b_chg) / f64::from(b_tot)
            } else {
                0.0
            };
            let idx = br * cols + bc;
            block_ratios[idx] = ratio;
            if ratio >= 0.12 {
                active[idx] = true;
            }
        }
    }

    let global_changed_ratio = if total_samples > 0 {
        total_changed as f64 / total_samples as f64
    } else {
        0.0
    };
    // Full-screen transitions/scrolls are not localized spinners.
    if global_changed_ratio > 0.20 || global_changed_ratio == 0.0 {
        return Ok(SpinnerMotionReport {
            has_spinner: false,
            loading_regions: Vec::new(),
            global_changed_ratio: (global_changed_ratio * 10000.0).round() / 10000.0,
        });
    }

    let screen_area = f64::from(w) * f64::from(roi_h).max(1.0);
    let mut visited = vec![false; cols * rows];
    let mut regions = Vec::new();

    for r in 0..rows {
        for c in 0..cols {
            let start = r * cols + c;
            if !active[start] || visited[start] {
                continue;
            }
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back((r, c));
            let (mut min_r, mut max_r) = (r, r);
            let (mut min_c, mut max_c) = (c, c);
            let mut sum_ratio = 0.0f64;
            let mut blk_cnt = 0usize;

            while let Some((cr, cc)) = q.pop_front() {
                min_r = min_r.min(cr);
                max_r = max_r.max(cr);
                min_c = min_c.min(cc);
                max_c = max_c.max(cc);
                sum_ratio += block_ratios[cr * cols + cc];
                blk_cnt += 1;

                for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nr = cr as i32 + dr;
                    let nc = cc as i32 + dc;
                    if nr >= 0 && nr < rows as i32 && nc >= 0 && nc < cols as i32 {
                        let nidx = (nr as usize) * cols + (nc as usize);
                        if active[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            q.push_back((nr as usize, nc as usize));
                        }
                    }
                }
            }

            let bx = (min_c as u32) * block;
            let by = top_px + (min_r as u32) * block;
            let bw = (((max_c - min_c + 1) as u32) * block).min(w.saturating_sub(bx));
            let bh = (((max_r - min_r + 1) as u32) * block).min(h.saturating_sub(by));
            let area_ratio = (f64::from(bw) * f64::from(bh)) / screen_area;
            let aspect = f64::from(bw) / f64::from(bh.max(1));

            // Compact spinners (0.03%..5% area, ~square) or horizontal shimmer skeletons.
            if (0.0003..=0.06).contains(&area_ratio) {
                let kind = if (0.4..=2.5).contains(&aspect) && area_ratio <= 0.045 {
                    "spinner"
                } else if aspect > 2.5 {
                    "shimmer"
                } else {
                    continue;
                };
                regions.push(SpinnerRegion {
                    bounds: Bounds {
                        x: bx as i32,
                        y: by as i32,
                        width: bw as i32,
                        height: bh as i32,
                    },
                    changed_ratio: ((sum_ratio / blk_cnt.max(1) as f64) * 1000.0).round() / 1000.0,
                    area_ratio: (area_ratio * 10000.0).round() / 10000.0,
                    kind: kind.to_string(),
                });
            }
        }
    }

    Ok(SpinnerMotionReport {
        has_spinner: !regions.is_empty(),
        loading_regions: regions,
        global_changed_ratio: (global_changed_ratio * 10000.0).round() / 10000.0,
    })
}

/// Visual widget category classified by [`detect_widget_states`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidgetStateKind {
    Switch,
    Checkbox,
    Radio,
    Slider,
    Button,
    Badge,
}

/// Visual state enrichment produced for a UI element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WidgetStateObservation {
    pub ref_id: String,
    pub kind: WidgetStateKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slider_percent: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub has_unread_badge: bool,
    pub detail: String,
}

fn srgb_relative_luminance(r: u8, g: u8, b: u8) -> f64 {
    let lin = |c: u8| -> f64 {
        let s = f64::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

fn detect_checkbox_or_radio_checked(img: &RgbImage, b: Bounds, is_radio: bool) -> Option<bool> {
    let (iw, ih) = img.dimensions();
    if b.width < 10 || b.height < 10 {
        return None;
    }
    let x0 = b.x.max(0) as u32;
    let y0 = b.y.max(0) as u32;
    let x1 = (b.x + b.width).min(iw as i32) as u32;
    let y1 = (b.y + b.height).min(ih as i32) as u32;
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w < 10 || h < 10 {
        return None;
    }

    // Estimate surrounding row background from outer corners.
    let corner_pts = [(x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)];
    let mut bg = [0.0f64; 3];
    for &(px, py) in &corner_pts {
        let p = img.get_pixel(px, py);
        for c in 0..3 {
            bg[c] += f64::from(p[c]) * 0.25;
        }
    }

    // Sample inner core (35% for radio dot, 55% for checkbox fill/tick).
    let frac = if is_radio { 0.32 } else { 0.22 };
    let ix0 = x0 + ((f64::from(w) * frac).round() as u32).min(w / 2 - 1);
    let ix1 = x1.saturating_sub(((f64::from(w) * frac).round() as u32).min(w / 2 - 1));
    let iy0 = y0 + ((f64::from(h) * frac).round() as u32).min(h / 2 - 1);
    let iy1 = y1.saturating_sub(((f64::from(h) * frac).round() as u32).min(h / 2 - 1));

    let mut total = 0u32;
    let mut diff_cnt = 0u32;
    let mut high_chroma = 0u32;
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let p = img.get_pixel(x, y);
            let dist = (f64::from(p[0]) - bg[0])
                .abs()
                .max((f64::from(p[1]) - bg[1]).abs())
                .max((f64::from(p[2]) - bg[2]).abs());
            let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if dist >= 36.0 {
                diff_cnt += 1;
            }
            if chroma >= 45 {
                high_chroma += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        return None;
    }
    let fill_ratio = f64::from(diff_cnt) / f64::from(total);
    let chroma_ratio = f64::from(high_chroma) / f64::from(total);
    Some(fill_ratio >= 0.35 || chroma_ratio >= 0.30)
}

fn detect_slider_percent(img: &RgbImage, b: Bounds) -> Option<u8> {
    let (iw, ih) = img.dimensions();
    if b.width < 32 || b.height < 8 || b.width <= b.height {
        return None;
    }
    let x0 = b.x.max(0) as u32;
    let y0 = b.y.max(0) as u32;
    let x1 = (b.x + b.width).min(iw as i32) as u32;
    let y1 = (b.y + b.height).min(ih as i32) as u32;
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w < 32 || h < 8 {
        return None;
    }

    // Background reference from top-left and bottom-left corners.
    let bg_p = img.get_pixel(x0, y0);
    // Find column along the horizontal slider with peak vertical thickness / contrast (the thumb).
    let mut best_x = x0;
    let mut best_score = 0u32;
    let mut active_chroma_cols = 0u32;
    let mid_y = y0 + h / 2;

    for x in x0..x1 {
        let mut vert_non_bg = 0u32;
        for y in y0..y1 {
            let p = img.get_pixel(x, y);
            let d = p[0]
                .abs_diff(bg_p[0])
                .max(p[1].abs_diff(bg_p[1]))
                .max(p[2].abs_diff(bg_p[2]));
            if d >= 28 {
                vert_non_bg += 1;
            }
        }
        if vert_non_bg > best_score {
            best_score = vert_non_bg;
            best_x = x;
        }
        let mp = img.get_pixel(x, mid_y);
        let chroma = mp[0].max(mp[1]).max(mp[2]) - mp[0].min(mp[1]).min(mp[2]);
        if chroma >= 45 {
            active_chroma_cols += 1;
        }
    }

    if best_score >= (h * 45) / 100 {
        let pct = ((f64::from(best_x - x0) / f64::from((w - 1).max(1))) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8;
        return Some(pct);
    }
    if active_chroma_cols > 0 {
        let pct = ((f64::from(active_chroma_cols) / f64::from(w)) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8;
        return Some(pct);
    }
    None
}

fn detect_disabled_button(img: &RgbImage, b: Bounds) -> bool {
    let (iw, ih) = img.dimensions();
    if b.width < 24 || b.height < 16 {
        return false;
    }
    let x0 = b.x.max(0) as u32;
    let y0 = b.y.max(0) as u32;
    let x1 = (b.x + b.width).min(iw as i32) as u32;
    let y1 = (b.y + b.height).min(ih as i32) as u32;
    if x1 <= x0 + 4 || y1 <= y0 + 4 {
        return false;
    }

    let mut min_lum = 1.0f64;
    let mut max_lum = 0.0f64;
    let mut max_chroma = 0u8;
    let step_x = ((x1 - x0) / 16).max(1);
    let step_y = ((y1 - y0) / 8).max(1);
    let mut y = y0 + 1;
    while y < y1 - 1 {
        let mut x = x0 + 1;
        while x < x1 - 1 {
            let p = img.get_pixel(x, y);
            let lum = srgb_relative_luminance(p[0], p[1], p[2]);
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
            let chroma = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            max_chroma = max_chroma.max(chroma);
            x += step_x;
        }
        y += step_y;
    }
    let wcag_contrast = (max_lum + 0.05) / (min_lum + 0.05);
    wcag_contrast < 2.2 && max_chroma < 18
}

fn detect_unread_badge_top_right(img: &RgbImage, b: Bounds) -> bool {
    let (iw, ih) = img.dimensions();
    if b.width < 16 || b.height < 16 || b.width > 240 || b.height > 200 {
        return false;
    }
    let rx0 = (b.x + (b.width * 55) / 100).max(0) as u32;
    let rx1 = (b.x + b.width + 6).min(iw as i32) as u32;
    let ry0 = (b.y - 6).max(0) as u32;
    let ry1 = (b.y + (b.height * 45) / 100).min(ih as i32) as u32;
    if rx1 <= rx0 || ry1 <= ry0 {
        return false;
    }
    let mut red_accent_px = 0u32;
    let mut total = 0u32;
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let p = img.get_pixel(x, y);
            if p[0] >= 185 && p[0].saturating_sub(p[1]) >= 75 && p[0].saturating_sub(p[2]) >= 75 {
                red_accent_px += 1;
            }
            total += 1;
        }
    }
    red_accent_px >= 12 && f64::from(red_accent_px) / f64::from(total.max(1)) <= 0.65
}

/// Inspect widget visual states (switches, checkboxes, radio buttons, sliders, disabled buttons,
/// and unread notification badges) on an `RgbImage` and enrich `elements` in-place.
pub fn detect_widget_states(
    img: &RgbImage,
    elements: &mut [UiElement],
) -> Vec<WidgetStateObservation> {
    let mut observations = Vec::new();
    for el in elements.iter_mut() {
        let role_lc = el.role.trim().to_ascii_lowercase();
        let stripped = role_lc.strip_prefix("xcuielementtype").unwrap_or(&role_lc);
        let is_ax = el.source.eq_ignore_ascii_case("ax");

        if matches!(stripped, "switch" | "toggle") || el.role.contains("토글") {
            if el.value.is_none()
                && let Some(is_on) = classify_switch_state_rgb(img, el.bounds, true)
            {
                el.checked = is_on;
                el.value = Some(if is_on { "on" } else { "off" }.to_string());
                observations.push(WidgetStateObservation {
                    ref_id: el.ref_id.clone(),
                    kind: WidgetStateKind::Switch,
                    checked: Some(is_on),
                    slider_percent: None,
                    enabled: None,
                    has_unread_badge: false,
                    detail: if is_on { "switch:on" } else { "switch:off" }.to_string(),
                });
            }
            continue;
        }

        if matches!(stripped, "checkbox" | "check_box") {
            if let Some(checked) = detect_checkbox_or_radio_checked(img, el.bounds, false) {
                if !is_ax {
                    el.checked = checked;
                    if el.value.is_none() {
                        el.value = Some(if checked { "checked" } else { "unchecked" }.to_string());
                    }
                }
                observations.push(WidgetStateObservation {
                    ref_id: el.ref_id.clone(),
                    kind: WidgetStateKind::Checkbox,
                    checked: Some(checked),
                    slider_percent: None,
                    enabled: None,
                    has_unread_badge: false,
                    detail: format!("checkbox:{}", if checked { "checked" } else { "unchecked" }),
                });
            }
            continue;
        }

        if matches!(stripped, "radio" | "radio_button") {
            if let Some(selected) = detect_checkbox_or_radio_checked(img, el.bounds, true) {
                if !is_ax {
                    el.selected = selected;
                    el.checked = selected;
                }
                observations.push(WidgetStateObservation {
                    ref_id: el.ref_id.clone(),
                    kind: WidgetStateKind::Radio,
                    checked: Some(selected),
                    slider_percent: None,
                    enabled: None,
                    has_unread_badge: false,
                    detail: format!("radio:{}", if selected { "selected" } else { "unselected" }),
                });
            }
            continue;
        }

        if stripped == "slider" {
            if el.value.is_none()
                && let Some(pct) = detect_slider_percent(img, el.bounds)
            {
                el.value = Some(format!("{pct}%"));
                observations.push(WidgetStateObservation {
                    ref_id: el.ref_id.clone(),
                    kind: WidgetStateKind::Slider,
                    checked: None,
                    slider_percent: Some(pct),
                    enabled: None,
                    has_unread_badge: false,
                    detail: format!("slider:{pct}%"),
                });
            }
            continue;
        }

        if matches!(stripped, "button" | "tab" | "tab_item" | "icon") {
            let has_badge = detect_unread_badge_top_right(img, el.bounds);
            let is_disabled_visual = !is_ax
                && stripped == "button"
                && !el.label.trim().is_empty()
                && detect_disabled_button(img, el.bounds);

            if is_disabled_visual {
                el.enabled = false;
            }
            if has_badge && el.hint.is_none() {
                el.hint = Some("unread_badge".to_string());
            }
            if has_badge || is_disabled_visual {
                observations.push(WidgetStateObservation {
                    ref_id: el.ref_id.clone(),
                    kind: if has_badge && !is_disabled_visual {
                        WidgetStateKind::Badge
                    } else {
                        WidgetStateKind::Button
                    },
                    checked: None,
                    slider_percent: None,
                    enabled: if is_disabled_visual {
                        Some(false)
                    } else {
                        None
                    },
                    has_unread_badge: has_badge,
                    detail: match (is_disabled_visual, has_badge) {
                        (true, true) => "button:disabled+unread_badge".to_string(),
                        (true, false) => "button:disabled".to_string(),
                        (false, true) => "unread_badge".to_string(),
                        (false, false) => String::new(),
                    },
                });
            }
        }
    }
    observations
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn snap_point_and_spatial_kernel_consensus_refine_targets() {
        let elements = vec![
            UiElement::new(
                "@e1",
                "Outer Card",
                Bounds {
                    x: 20,
                    y: 100,
                    width: 350,
                    height: 120,
                },
                "cell",
                Some(95.0),
                "ax",
            ),
            UiElement::new(
                "@e2",
                "Buy",
                Bounds {
                    x: 260,
                    y: 130,
                    width: 80,
                    height: 44,
                },
                "button",
                Some(99.0),
                "ax",
            ),
        ];

        // Inside nested targets -> picks smaller specific button @e2
        let inside = snap_point_to_element(Point2i { x: 270, y: 140 }, &elements, 24.0);
        assert!(inside.inside_bounds);
        assert_eq!(inside.snapped_ref.as_deref(), Some("@e2"));
        assert_eq!(inside.snapped, Point2i { x: 300, y: 152 });

        // Slightly outside @e2 within 24px -> snaps to @e2 (Wait: 345 is inside @e1; test outside @e1)
        let near = snap_point_to_element(Point2i { x: 380, y: 152 }, &elements, 24.0);
        assert!(near.did_snap);
        assert_eq!(near.snapped_ref.as_deref(), Some("@e1"));

        // Far away -> does not snap
        let far = snap_point_to_element(Point2i { x: 200, y: 700 }, &elements, 24.0);
        assert!(!far.did_snap);
        assert!(far.snapped_ref.is_none());

        // DVB-Fovea spatial kernel consensus picks tight cluster over outlier
        let consensus = spatial_kernel_consensus(
            &[
                (100.0, 200.0, 1.0),
                (104.0, 198.0, 1.0),
                (320.0, 600.0, 0.8),
            ],
            20.0,
        )
        .unwrap();
        assert!((consensus.0 - 102.0).abs() < 3.0);
        assert!((consensus.1 - 199.0).abs() < 3.0);
    }

    #[test]
    fn detects_soft_keyboard_via_ax_and_visual_grid() {
        let mut img = RgbImage::from_pixel(390, 844, Rgb([210, 214, 222]));
        // Draw 4 QWERTY rows of white keycaps on gray tray in bottom 35%
        for row in 0..4u32 {
            let y0 = 560 + row * 60;
            for col in 0..9u32 {
                let x0 = 12 + col * 41;
                for y in y0..(y0 + 42) {
                    for x in x0..(x0 + 34) {
                        img.put_pixel(x, y, Rgb([255, 255, 255]));
                    }
                }
            }
        }
        let vis_only = detect_soft_keyboard(&img, &[]);
        assert!(vis_only.visible);
        assert_eq!(vis_only.source, "visual");
        assert!(vis_only.safe_bottom_y < 600);

        let keys: Vec<UiElement> = (0..10)
            .map(|i| {
                UiElement::new(
                    format!("@e{}", i + 1),
                    ((b'a' + i as u8) as char).to_string(),
                    Bounds {
                        x: 10 + i * 36,
                        y: 580 + (i / 5) * 65,
                        width: 32,
                        height: 44,
                    },
                    "keyboard_key",
                    Some(99.0),
                    "ax",
                )
            })
            .collect();
        let fused = detect_soft_keyboard(&img, &keys);
        assert!(fused.visible);
        assert_eq!(fused.source, "ax+visual");
        assert!(fused.confidence > 0.9);
    }

    #[test]
    fn detects_2frame_spinner_without_triggering_on_full_scroll() {
        let base = RgbImage::from_pixel(320, 640, Rgb([245, 246, 250]));
        let mut next = base.clone();
        // Animate a small 32x32 centered spinner region
        for y in 300..332 {
            for x in 144..176 {
                next.put_pixel(x, y, Rgb([80, 90, 110]));
            }
        }
        let report = detect_spinner_motion(&base, &next, 0.075).unwrap();
        assert!(report.has_spinner);
        assert_eq!(report.loading_regions.len(), 1);
        assert_eq!(report.loading_regions[0].kind, "spinner");

        // Full-screen change (>20%) should not report a localized spinner
        let scrolled = RgbImage::from_pixel(320, 640, Rgb([30, 32, 40]));
        let scroll_report = detect_spinner_motion(&base, &scrolled, 0.075).unwrap();
        assert!(!scroll_report.has_spinner);
    }

    #[test]
    fn detects_checkbox_radio_slider_disabled_button_and_unread_badge() {
        let mut img = RgbImage::from_pixel(400, 500, Rgb([250, 250, 250]));

        // 1. Checked blue checkbox at (20, 20, 28, 28)
        for y in 23..45 {
            for x in 23..45 {
                img.put_pixel(x, y, Rgb([30, 115, 255]));
            }
        }
        // 2. Unchecked hollow radio at (20, 80, 28, 28)
        for x in 24..44 {
            img.put_pixel(x, 84, Rgb([140, 140, 140]));
            img.put_pixel(x, 104, Rgb([140, 140, 140]));
        }
        // 3. Slider at (20, 150, 200, 32) with thumb at ~75% (x = 170)
        for x in 20..220 {
            for y in 164..168 {
                let col = if x <= 170 {
                    Rgb([0, 122, 255])
                } else {
                    Rgb([210, 210, 215])
                };
                img.put_pixel(x, y, col);
            }
        }
        for y in 152..180 {
            for x in 164..176 {
                img.put_pixel(x, y, Rgb([40, 40, 45]));
            }
        }
        // 4. Disabled low-contrast grey button at (20, 220, 140, 44)
        for y in 220..264 {
            for x in 20..160 {
                img.put_pixel(x, y, Rgb([210, 212, 214]));
            }
        }
        // 5. Tab icon with red unread badge in top-right corner at (200, 300, 48, 48)
        for y in 298..314 {
            for x in 234..250 {
                img.put_pixel(x, y, Rgb([235, 50, 50]));
            }
        }

        let mut elements = vec![
            UiElement::new(
                "@e1",
                "Agree",
                Bounds {
                    x: 20,
                    y: 20,
                    width: 28,
                    height: 28,
                },
                "checkbox",
                Some(90.0),
                "aether-ui",
            ),
            UiElement::new(
                "@e2",
                "Option B",
                Bounds {
                    x: 20,
                    y: 80,
                    width: 28,
                    height: 28,
                },
                "radio",
                Some(90.0),
                "aether-ui",
            ),
            UiElement::new(
                "@e3",
                "Volume",
                Bounds {
                    x: 20,
                    y: 150,
                    width: 200,
                    height: 32,
                },
                "slider",
                Some(90.0),
                "aether-ui",
            ),
            UiElement::new(
                "@e4",
                "Continue",
                Bounds {
                    x: 20,
                    y: 220,
                    width: 140,
                    height: 44,
                },
                "button",
                Some(90.0),
                "aether-ui",
            ),
            UiElement::new(
                "@e5",
                "Inbox",
                Bounds {
                    x: 200,
                    y: 300,
                    width: 48,
                    height: 48,
                },
                "tab",
                Some(90.0),
                "aether-ui",
            ),
        ];

        let obs = detect_widget_states(&img, &mut elements);
        assert!(elements[0].checked);
        assert!(!elements[1].selected);
        let slider_val = elements[2].value.as_deref().unwrap_or("");
        assert!(slider_val.ends_with('%'), "got slider_val={slider_val}");
        let pct: u8 = slider_val.trim_end_matches('%').parse().unwrap();
        assert!((65..=85).contains(&pct), "expected ~75%, got {pct}%");
        assert!(!elements[3].enabled);
        assert_eq!(elements[4].hint.as_deref(), Some("unread_badge"));
        assert!(obs.iter().any(|o| o.ref_id == "@e5" && o.has_unread_badge));
    }
}
