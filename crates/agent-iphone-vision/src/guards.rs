//! Fast pure-Rust image guards for top push notification banners and incoming calls.

use std::collections::VecDeque;

use image::{DynamicImage, RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::diff::compute_visual_diff;

pub const BANNER_GUARD_MAX_Y_RATIO: f64 = 0.25;
pub const BANNER_DISMISS_FROM_NORM: (f64, f64) = (0.5, 0.16);
pub const BANNER_DISMISS_TO_NORM: (f64, f64) = (0.5, 0.03);
pub const DEFAULT_BANNER_WAIT_TIMEOUT: f64 = 2.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BannerDetectionResult {
    pub detected: bool,
    pub confidence: f64,
    pub y_top_ratio: Option<f64>,
    pub y_bot_ratio: Option<f64>,
    pub margin_contrast: f64,
    pub border_strength: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallButtonNorm {
    pub cx: f64,
    pub cy: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallDetectionResult {
    pub detected: bool,
    pub mode: Option<String>,
    pub confidence: f64,
    pub red_button: Option<CallButtonNorm>,
    pub green_button: Option<CallButtonNorm>,
    pub reason: String,
}

fn rgb_l1(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    ((a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs()) / 3.0
}

fn px_f64(raw: &[u8], stride: usize, r: usize, c: usize) -> (f64, f64, f64) {
    let idx = r * stride + c * 3;
    (
        f64::from(raw[idx]),
        f64::from(raw[idx + 1]),
        f64::from(raw[idx + 2]),
    )
}

/// Detect whether an iOS floating push notification banner occupies `y = 5%..22%`.
pub fn detect_top_push_banner(
    img: &RgbImage,
    baseline: Option<&RgbImage>,
) -> BannerDetectionResult {
    let (width, height) = img.dimensions();
    if width < 40 || height < 80 {
        return BannerDetectionResult {
            detected: false,
            confidence: 0.0,
            y_top_ratio: None,
            y_bot_ratio: None,
            margin_contrast: 0.0,
            border_strength: 0.0,
            reason: "image_too_small".to_string(),
        };
    }

    let top_ratio = 0.28f64;
    let crop_h = ((f64::from(height) * top_ratio).round() as u32).max(28).min(height);
    let (grid_w, grid_h) = (200usize, 140usize);
    let dyn_img = DynamicImage::ImageRgb8(img.clone());
    let cropped = dyn_img.crop_imm(0, 0, width, crop_h).to_rgb8();
    let strip = image::imageops::resize(&cropped, grid_w as u32, grid_h as u32, FilterType::Triangle);
    let raw = strip.as_raw();
    let stride = grid_w * 3;

    let mut margin_diff = vec![0.0f64; grid_h];
    let mut margin_rgb = vec![(0.0f64, 0.0f64, 0.0f64); grid_h];
    let mut side_edge = vec![0.0f64; grid_h];
    let mut card_row = vec![false; grid_h];

    for r in 16..134 {
        let mut l_sum = (0.0, 0.0, 0.0);
        for c in 0..4 {
            let p = px_f64(raw, stride, r, c);
            l_sum.0 += p.0;
            l_sum.1 += p.1;
            l_sum.2 += p.2;
        }
        let mut r_sum = (0.0, 0.0, 0.0);
        for c in 196..200 {
            let p = px_f64(raw, stride, r, c);
            r_sum.0 += p.0;
            r_sum.1 += p.1;
            r_sum.2 += p.2;
        }
        let l_avg = (l_sum.0 / 4.0, l_sum.1 / 4.0, l_sum.2 / 4.0);
        let r_avg = (r_sum.0 / 4.0, r_sum.1 / 4.0, r_sum.2 / 4.0);
        let lr_diff = rgb_l1(l_avg, r_avg);
        let m_avg = (
            (l_avg.0 + r_avg.0) * 0.5,
            (l_avg.1 + r_avg.1) * 0.5,
            (l_avg.2 + r_avg.2) * 0.5,
        );
        margin_rgb[r] = m_avg;

        let mut rs = Vec::with_capacity(43);
        let mut gs = Vec::with_capacity(43);
        let mut bs = Vec::with_capacity(43);
        for c in (16..185).step_by(4) {
            let idx = r * stride + c * 3;
            rs.push(raw[idx]);
            gs.push(raw[idx + 1]);
            bs.push(raw[idx + 2]);
        }
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let mid = rs.len() / 2;
        let med = (f64::from(rs[mid]), f64::from(gs[mid]), f64::from(bs[mid]));
        let md = rgb_l1(med, m_avg);
        margin_diff[r] = md;

        let mut max_l_edge = 0.0f64;
        for c in 4..17 {
            let d = rgb_l1(px_f64(raw, stride, r, c + 2), px_f64(raw, stride, r, c - 1));
            if d > max_l_edge {
                max_l_edge = d;
            }
        }
        let mut max_r_edge = 0.0f64;
        for c in 183..196 {
            let d = rgb_l1(px_f64(raw, stride, r, c - 2), px_f64(raw, stride, r, c + 1));
            if d > max_r_edge {
                max_r_edge = d;
            }
        }
        let se = max_l_edge.min(max_r_edge);
        side_edge[r] = se;
        if lr_diff <= 50.0 && ((md >= 22.0 && se >= 12.0) || (md >= 12.0 && se >= 24.0)) {
            card_row[r] = true;
        }
    }

    let mut best_run: Option<(usize, usize)> = None;
    let mut r = 20usize;
    while r <= 132 {
        if !card_row[r] {
            r += 1;
            continue;
        }
        let start = r;
        let mut end = r;
        while end < 132 {
            if card_row[end + 1] {
                end += 1;
            } else if end + 2 <= 132 && card_row[end + 2] {
                end += 2;
            } else {
                break;
            }
        }
        if best_run.is_none_or(|(bs, be)| end - start > be - bs) {
            best_run = Some((start, end));
        }
        r = end + 1;
    }

    if let Some((r_top, r_bot)) = best_run {
        let y_top_ratio = (r_top as f64 / grid_h as f64) * top_ratio;
        let y_bot_ratio = ((r_bot + 1) as f64 / grid_h as f64) * top_ratio;
        let span_ratio = y_bot_ratio - y_top_ratio;
        if (0.04..=0.115).contains(&y_top_ratio)
            && y_bot_ratio <= 0.244
            && (0.05..=0.175).contains(&span_ratio)
        {
            let inner_top = (r_top + 2).min(r_bot);
            let inner_bot = r_bot.saturating_sub(2).max(inner_top);
            let count = (inner_bot - inner_top + 1).max(1) as f64;
            let avg_md: f64 = (inner_top..=inner_bot).map(|i| margin_diff[i]).sum::<f64>() / count;
            let avg_se: f64 = (inner_top..=inner_bot).map(|i| side_edge[i]).sum::<f64>() / count;

            let horiz_edge_at = |row_idx: usize| -> f64 {
                let mut best_e = 0.0f64;
                for off in -2isize..=2 {
                    let rr = row_idx as isize + off;
                    if rr < 2 || rr >= (grid_h as isize - 2) {
                        continue;
                    }
                    let rr = rr as usize;
                    let mut acc = 0.0;
                    let mut cnt = 0usize;
                    for c in (24..177).step_by(4) {
                        acc += rgb_l1(px_f64(raw, stride, rr - 2, c), px_f64(raw, stride, rr + 2, c));
                        cnt += 1;
                    }
                    let val = acc / cnt.max(1) as f64;
                    if val > best_e {
                        best_e = val;
                    }
                }
                best_e
            };

            let min_h_edge = horiz_edge_at(r_top).min(horiz_edge_at(r_bot));
            let below_end = (r_bot + 7).min(134);
            let below_clear = if r_bot + 3 < below_end {
                let below_cnt = (below_end - (r_bot + 3)) as f64;
                let below_md: f64 = ((r_bot + 3)..below_end).map(|i| margin_diff[i]).sum::<f64>() / below_cnt;
                below_md < (avg_md * 0.65).max(20.0)
            } else {
                true
            };

            let mut all_r = Vec::new();
            let mut all_g = Vec::new();
            let mut all_b = Vec::new();
            let mut samples = Vec::new();
            for rr in (inner_top..=inner_bot).step_by(2) {
                for c in (16..185).step_by(4) {
                    let idx = rr * stride + c * 3;
                    let p = (raw[idx], raw[idx + 1], raw[idx + 2]);
                    samples.push(p);
                    all_r.push(p.0);
                    all_g.push(p.1);
                    all_b.push(p.2);
                }
            }
            all_r.sort_unstable();
            all_g.sort_unstable();
            all_b.sort_unstable();
            let m_idx = all_r.len() / 2;
            let card_bg = (
                f64::from(all_r[m_idx]),
                f64::from(all_g[m_idx]),
                f64::from(all_b[m_idx]),
            );
            let matching = samples
                .iter()
                .filter(|p| rgb_l1((f64::from(p.0), f64::from(p.1), f64::from(p.2)), card_bg) <= 26.0)
                .count();
            let uniform_ratio = matching as f64 / samples.len().max(1) as f64;

            // Midline-gutter false-positive filter: a real iOS floating push notification
            // banner is a single continuous horizontal card spanning the center. Split
            // two-column cards/widgets leave a vertical background-colored gutter near x=38%..62%.
            let mut m_sum = (0.0f64, 0.0f64, 0.0f64);
            for m in &margin_rgb[inner_top..=inner_bot] {
                m_sum.0 += m.0;
                m_sum.1 += m.1;
                m_sum.2 += m.2;
            }
            let avg_margin_rgb = (m_sum.0 / count, m_sum.1 / count, m_sum.2 / count);
            let card_vs_margin = rgb_l1(card_bg, avg_margin_rgb);
            let mut has_midline_gutter = false;
            if card_vs_margin >= 18.0 {
                let row_count = (inner_bot - inner_top + 1).max(1) as f64;
                let mut consecutive_gutter_cols = 0usize;
                for c in 76..124 {
                    let mut bg_rows = 0usize;
                    for rr in inner_top..=inner_bot {
                        let px = px_f64(raw, stride, rr, c);
                        let d_margin = rgb_l1(px, avg_margin_rgb);
                        let d_card = rgb_l1(px, card_bg);
                        if d_margin <= 22.0 && d_margin + 12.0 < d_card {
                            bg_rows += 1;
                        }
                    }
                    if (bg_rows as f64 / row_count) >= 0.70 {
                        consecutive_gutter_cols += 1;
                        if consecutive_gutter_cols >= 3 {
                            has_midline_gutter = true;
                            break;
                        }
                    } else {
                        consecutive_gutter_cols = 0;
                    }
                }
            }

            if has_midline_gutter {
                return BannerDetectionResult {
                    detected: false,
                    confidence: 0.0,
                    y_top_ratio: Some(y_top_ratio),
                    y_bot_ratio: Some(y_bot_ratio),
                    margin_contrast: avg_md,
                    border_strength: avg_se.min(min_h_edge),
                    reason: "rejected_midline_gutter".to_string(),
                };
            }

            if below_clear && min_h_edge >= 10.0 && uniform_ratio >= 0.45 {
                let conf = (0.45
                    + ((avg_md / 120.0) * 0.30).min(0.30)
                    + ((avg_se / 80.0) * 0.15).min(0.15)
                    + ((min_h_edge / 60.0) * 0.10).min(0.10))
                .min(1.0);
                return BannerDetectionResult {
                    detected: true,
                    confidence: conf,
                    y_top_ratio: Some(y_top_ratio),
                    y_bot_ratio: Some(y_bot_ratio),
                    margin_contrast: avg_md,
                    border_strength: avg_se.min(min_h_edge),
                    reason: "floating_top_banner_card".to_string(),
                };
            }
        }
    }

    if let Some(base) = baseline {
        let base_resized = if base.dimensions() != img.dimensions() {
            image::imageops::resize(base, width, height, FilterType::Triangle)
        } else {
            base.clone()
        };
        let d_base = DynamicImage::ImageRgb8(base_resized);
        let d_cur = DynamicImage::ImageRgb8(img.clone());

        let bx0 = (f64::from(width) * 0.04).round() as u32;
        let by0 = (f64::from(height) * 0.05).round() as u32;
        let bw = ((f64::from(width) * 0.92).round() as u32).max(1);
        let bh = ((f64::from(height) * 0.17).round() as u32).max(1);

        let body_y0 = (f64::from(height) * 0.26).round() as u32;
        let body_h = ((f64::from(height) * 0.69).round() as u32).max(1);

        if let (Ok(band_diff), Ok(body_diff)) = (
            compute_visual_diff(
                &d_base.crop_imm(bx0, by0, bw, bh).to_rgb8(),
                &d_cur.crop_imm(bx0, by0, bw, bh).to_rgb8(),
                0.0,
                16,
            ),
            compute_visual_diff(
                &d_base.crop_imm(0, body_y0, width, body_h).to_rgb8(),
                &d_cur.crop_imm(0, body_y0, width, body_h).to_rgb8(),
                0.0,
                16,
            ),
        ) && band_diff.changed_pixel_ratio >= 0.30
            && body_diff.changed_pixel_ratio < 0.03
        {
            return BannerDetectionResult {
                detected: true,
                confidence: (0.55 + band_diff.changed_pixel_ratio * 0.4).min(0.95),
                y_top_ratio: Some(0.05),
                y_bot_ratio: Some(0.22),
                margin_contrast: band_diff.mean_abs_diff * 255.0,
                border_strength: 0.0,
                reason: "baseline_localized_top_banner_diff".to_string(),
            };
        }
    }

    BannerDetectionResult {
        detected: false,
        confidence: 0.0,
        y_top_ratio: None,
        y_bot_ratio: None,
        margin_contrast: 0.0,
        border_strength: 0.0,
        reason: "no_banner".to_string(),
    }
}

struct ColorBlob {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    fill_ratio: f64,
    circularity: f64,
}

#[allow(clippy::too_many_arguments)]
fn find_blobs(
    mask: &[Vec<u8>],
    grid_w: usize,
    grid_h: usize,
    x0_ratio: f64,
    x1_ratio: f64,
    y0_ratio: f64,
    y1_ratio: f64,
    screen_aspect: f64,
    min_pixels: usize,
    min_btn_w: f64,
    max_btn_w: f64,
) -> Vec<ColorBlob> {
    let mut visited = vec![vec![0u8; grid_w]; grid_h];
    let mut blobs = Vec::new();
    let roi_w = x1_ratio - x0_ratio;
    let roi_h = y1_ratio - y0_ratio;

    for r in 0..grid_h {
        for c in 0..grid_w {
            if mask[r][c] == 0 || visited[r][c] != 0 {
                continue;
            }
            let mut q = VecDeque::new();
            q.push_back((r, c));
            visited[r][c] = 1;
            let (mut min_r, mut max_r, mut min_c, mut max_c) = (r, r, c, c);
            let (mut sum_r, mut sum_c, mut count) = (0usize, 0usize, 0usize);

            while let Some((cr, cc)) = q.pop_front() {
                count += 1;
                sum_r += cr;
                sum_c += cc;
                min_r = min_r.min(cr);
                max_r = max_r.max(cr);
                min_c = min_c.min(cc);
                max_c = max_c.max(cc);
                let neighbors = [
                    (cr.wrapping_sub(1), cc),
                    (cr + 1, cc),
                    (cr, cc.wrapping_sub(1)),
                    (cr, cc + 1),
                ];
                for (nr, nc) in neighbors {
                    if nr < grid_h && nc < grid_w && mask[nr][nc] != 0 && visited[nr][nc] == 0 {
                        visited[nr][nc] = 1;
                        q.push_back((nr, nc));
                    }
                }
            }

            if count < min_pixels {
                continue;
            }
            let bw = max_c - min_c + 1;
            let bh = max_r - min_r + 1;
            let fill = count as f64 / (bw * bh) as f64;
            let w_norm = (bw as f64 / grid_w as f64) * roi_w;
            let h_norm = (bh as f64 / grid_h as f64) * roi_h;
            if !(min_btn_w..=max_btn_w).contains(&w_norm) {
                continue;
            }
            let aspect = (w_norm * screen_aspect) / h_norm.max(1e-6);
            if !(0.65..=1.55).contains(&aspect) || fill < 0.40 {
                continue;
            }
            // Reject solid filled rectangular bars/pills: circular iOS call buttons have fill
            // ratios around pi/4 (~0.785) or lower with the white handset glyph, and empty
            // bounding-box corners. Triangle-resized solid rectangles have fill >= 0.90 and
            // filled 1px-inset corners.
            let corners_filled = if bw >= 6 && bh >= 6 {
                let inset_r = (bh / 10).max(1);
                let inset_c = (bw / 10).max(1);
                let r_lo = (min_r + inset_r).min(max_r);
                let r_hi = max_r.saturating_sub(inset_r).max(min_r);
                let c_lo = (min_c + inset_c).min(max_c);
                let c_hi = max_c.saturating_sub(inset_c).max(min_c);
                [
                    mask[r_lo][c_lo],
                    mask[r_lo][c_hi],
                    mask[r_hi][c_lo],
                    mask[r_hi][c_hi],
                ]
                .into_iter()
                .filter(|&v| v != 0)
                .count()
            } else {
                0
            };
            if fill >= 0.89 && corners_filled >= 3 {
                continue;
            }
            let aspect_score = (1.0 - (aspect - 1.0).abs() / 0.55).clamp(0.0, 1.0);
            let fill_score = (1.0 - (fill - 0.72).abs() / 0.35).clamp(0.0, 1.0);
            let circularity = 0.5 * aspect_score + 0.5 * fill_score;
            let cx = x0_ratio + ((sum_c as f64 / count as f64) / grid_w as f64) * roi_w;
            let cy = y0_ratio + ((sum_r as f64 / count as f64) / grid_h as f64) * roi_h;
            blobs.push(ColorBlob {
                cx,
                cy,
                w: w_norm,
                h: h_norm,
                fill_ratio: fill,
                circularity,
            });
        }
    }
    blobs
}

#[allow(clippy::too_many_arguments)]
fn scan_call_region(
    img: &RgbImage,
    mode: &str,
    x0_ratio: f64,
    x1_ratio: f64,
    y0_ratio: f64,
    y1_ratio: f64,
    grid_w: usize,
    grid_h: usize,
    min_pixels: usize,
    min_btn_w: f64,
    max_btn_w: f64,
    min_dx: f64,
    max_dx: f64,
    max_dy: f64,
) -> Option<CallDetectionResult> {
    let (width, height) = img.dimensions();
    let x0 = (f64::from(width) * x0_ratio).round() as u32;
    let y0 = (f64::from(height) * y0_ratio).round() as u32;
    let x1 = ((f64::from(width) * x1_ratio).round() as u32).max(x0 + 1).min(width);
    let y1 = ((f64::from(height) * y1_ratio).round() as u32).max(y0 + 1).min(height);
    let dyn_img = DynamicImage::ImageRgb8(img.clone());
    let roi = dyn_img.crop_imm(x0, y0, x1 - x0, y1 - y0).to_rgb8();
    let resized = image::imageops::resize(&roi, grid_w as u32, grid_h as u32, FilterType::Triangle);
    let raw = resized.as_raw();
    let stride = grid_w * 3;

    let mut red_mask = vec![vec![0u8; grid_w]; grid_h];
    let mut green_mask = vec![vec![0u8; grid_w]; grid_h];
    let mut red_count = 0usize;
    let mut green_count = 0usize;

    for r in 0..grid_h {
        for c in 0..grid_w {
            let idx = r * stride + c * 3;
            let (pr, pg, pb) = (raw[idx], raw[idx + 1], raw[idx + 2]);
            if pr >= 185 && pg <= 105 && pb <= 105 && pr.saturating_sub(pg.max(pb)) >= 85 {
                red_mask[r][c] = 1;
                red_count += 1;
            } else if pg >= 155 && pr <= 125 && pb <= 135 && pg.saturating_sub(pr.max(pb)) >= 50 {
                green_mask[r][c] = 1;
                green_count += 1;
            }
        }
    }

    if red_count < min_pixels || green_count < min_pixels {
        return None;
    }

    let screen_aspect = f64::from(width) / f64::from(height);
    let red_blobs = find_blobs(
        &red_mask,
        grid_w,
        grid_h,
        x0_ratio,
        x1_ratio,
        y0_ratio,
        y1_ratio,
        screen_aspect,
        min_pixels,
        min_btn_w,
        max_btn_w,
    );
    let green_blobs = find_blobs(
        &green_mask,
        grid_w,
        grid_h,
        x0_ratio,
        x1_ratio,
        y0_ratio,
        y1_ratio,
        screen_aspect,
        min_pixels,
        min_btn_w,
        max_btn_w,
    );
    if red_blobs.is_empty() || green_blobs.is_empty() {
        return None;
    }

    let mut best: Option<(f64, &ColorBlob, &ColorBlob)> = None;
    for rb in &red_blobs {
        for gb in &green_blobs {
            let dx = gb.cx - rb.cx;
            let dy = (gb.cy - rb.cy).abs();
            if !(min_dx..=max_dx).contains(&dx) || dy > max_dy {
                continue;
            }
            let size_ratio = rb.w.min(gb.w) / rb.w.max(gb.w).max(1e-6);
            if size_ratio < 0.55 {
                continue;
            }
            if mode == "fullscreen" {
                let midpoint = (rb.cx + gb.cx) * 0.5;
                if rb.cx >= 0.45 || gb.cx <= 0.55 || (midpoint - 0.5).abs() > 0.16 {
                    continue;
                }
            }
            let align_score = (1.0 - dy / max_dy.max(1e-6)).clamp(0.0, 1.0);
            let circ_avg = (rb.circularity + gb.circularity) * 0.5;
            let score = (0.48
                + size_ratio * 0.20
                + circ_avg * 0.18
                + align_score * 0.08
                + (rb.fill_ratio + gb.fill_ratio) * 0.04)
                .min(0.99);
            if best.is_none_or(|(s, _, _)| score > s) {
                best = Some((score, rb, gb));
            }
        }
    }

    let (conf, rb, gb) = best?;
    Some(CallDetectionResult {
        detected: true,
        mode: Some(mode.to_string()),
        confidence: conf,
        red_button: Some(CallButtonNorm {
            cx: rb.cx,
            cy: rb.cy,
            w: rb.w,
            h: rb.h,
        }),
        green_button: Some(CallButtonNorm {
            cx: gb.cx,
            cy: gb.cy,
            w: gb.w,
            h: gb.h,
        }),
        reason: format!("incoming_call_{mode}"),
    })
}

/// Detect iOS incoming call UI (compact top banner or full-screen accept/decline buttons).
pub fn detect_incoming_call(img: &RgbImage) -> CallDetectionResult {
    let (w, h) = img.dimensions();
    if w < 40 || h < 80 {
        return CallDetectionResult {
            detected: false,
            mode: None,
            confidence: 0.0,
            red_button: None,
            green_button: None,
            reason: "image_too_small".to_string(),
        };
    }

    if let Some(hit) = scan_call_region(
        img,
        "top_banner",
        0.55,
        0.96,
        0.03,
        0.16,
        120,
        60,
        18,
        0.07,
        0.20,
        0.08,
        0.28,
        0.03,
    ) {
        return hit;
    }

    if let Some(hit) = scan_call_region(
        img,
        "fullscreen",
        0.06,
        0.94,
        0.72,
        0.92,
        160,
        80,
        35,
        0.11,
        0.28,
        0.35,
        0.75,
        0.04,
    ) {
        return hit;
    }

    CallDetectionResult {
        detected: false,
        mode: None,
        confidence: 0.0,
        red_button: None,
        green_button: None,
        reason: "no_incoming_call".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn detects_synthetic_top_push_banner_and_fullscreen_call() {
        let mut screen = RgbImage::from_pixel(390, 844, Rgb([245, 245, 247]));
        // Draw floating dark notification banner card across y=6%..16% (y=50..135), x=5%..95%
        for y in 50..135 {
            for x in 20..370 {
                screen.put_pixel(x, y, Rgb([42, 42, 46]));
            }
        }
        let banner = detect_top_push_banner(&screen, None);
        assert!(banner.detected, "expected banner detected: {banner:?}");

        // Draw synthetic fullscreen incoming call with red left & green right circles at y=82%
        let mut call = RgbImage::from_pixel(390, 844, Rgb([20, 24, 34]));
        let cy = (844.0 * 0.82) as i32;
        let rx = (390.0 * 0.24) as i32;
        let gx = (390.0 * 0.76) as i32;
        let rad = 34i32;
        for y in (cy - rad)..=(cy + rad) {
            for x in (rx - rad)..=(rx + rad) {
                if (x - rx).pow(2) + (y - cy).pow(2) <= rad * rad {
                    call.put_pixel(x as u32, y as u32, Rgb([235, 50, 45]));
                }
            }
            for x in (gx - rad)..=(gx + rad) {
                if (x - gx).pow(2) + (y - cy).pow(2) <= rad * rad {
                    call.put_pixel(x as u32, y as u32, Rgb([48, 210, 88]));
                }
            }
        }
        let res = detect_incoming_call(&call);
        assert!(res.detected, "expected incoming call detected: {res:?}");
        assert_eq!(res.mode.as_deref(), Some("fullscreen"));
    }

    #[test]
    fn rejects_split_two_column_cards_with_midline_gutter() {
        let mut screen = RgbImage::from_pixel(390, 844, Rgb([245, 245, 247]));
        // Two side-by-side dark widgets at y=6%..16% separated by a vertical midline gutter (x=185..205)
        for y in 50..135 {
            for x in 20..185 {
                screen.put_pixel(x, y, Rgb([42, 42, 46]));
            }
            for x in 205..370 {
                screen.put_pixel(x, y, Rgb([42, 42, 46]));
            }
        }
        let banner = detect_top_push_banner(&screen, None);
        assert!(
            !banner.detected,
            "expected split cards with midline gutter to be rejected: {banner:?}"
        );
        assert_eq!(banner.reason, "rejected_midline_gutter");
    }

    #[test]
    fn detects_top_banner_incoming_call_and_rejects_rectangular_and_asymmetric_false_positives() {
        // 1. Compact top-banner incoming call with circular red & green buttons at top-right
        let mut banner_call = RgbImage::from_pixel(390, 844, Rgb([240, 240, 244]));
        for y in 42..126 {
            for x in 18..372 {
                banner_call.put_pixel(x, y, Rgb([36, 36, 40]));
            }
        }
        let cy = (844.0 * 0.098) as i32;
        let rx = (390.0 * 0.72) as i32;
        let gx = (390.0 * 0.87) as i32;
        let rad = 20i32;
        for y in (cy - rad)..=(cy + rad) {
            for x in (rx - rad)..=(rx + rad) {
                if (x - rx).pow(2) + (y - cy).pow(2) <= rad * rad {
                    banner_call.put_pixel(x as u32, y as u32, Rgb([255, 59, 48]));
                }
            }
            for x in (gx - rad)..=(gx + rad) {
                if (x - gx).pow(2) + (y - cy).pow(2) <= rad * rad {
                    banner_call.put_pixel(x as u32, y as u32, Rgb([52, 199, 89]));
                }
            }
        }
        let hit = detect_incoming_call(&banner_call);
        assert!(hit.detected, "expected top_banner incoming call: {hit:?}");
        assert_eq!(hit.mode.as_deref(), Some("top_banner"));

        // 2. False positive: solid rectangular red/green square boxes in bottom region
        let mut rect_screen = RgbImage::from_pixel(390, 844, Rgb([20, 24, 34]));
        let rcy = (844.0 * 0.82) as u32;
        for y in (rcy - 32)..=(rcy + 32) {
            for x in 60..=124 {
                rect_screen.put_pixel(x, y, Rgb([235, 50, 45]));
            }
            for x in 266..=330 {
                rect_screen.put_pixel(x, y, Rgb([48, 210, 88]));
            }
        }
        let rect_res = detect_incoming_call(&rect_screen);
        assert!(
            !rect_res.detected,
            "expected solid rectangular buttons to be rejected: {rect_res:?}"
        );

        // 3. False positive: asymmetric circles both on left side of screen
        let mut asym = RgbImage::from_pixel(390, 844, Rgb([20, 24, 34]));
        let acy = (844.0 * 0.82) as i32;
        let arx = (390.0 * 0.14) as i32;
        let agx = (390.0 * 0.52) as i32;
        let arad = 28i32;
        for y in (acy - arad)..=(acy + arad) {
            for x in (arx - arad)..=(arx + arad) {
                if (x - arx).pow(2) + (y - acy).pow(2) <= arad * arad {
                    asym.put_pixel(x as u32, y as u32, Rgb([235, 50, 45]));
                }
            }
            for x in (agx - arad)..=(agx + arad) {
                if (x - agx).pow(2) + (y - acy).pow(2) <= arad * arad {
                    asym.put_pixel(x as u32, y as u32, Rgb([48, 210, 88]));
                }
            }
        }
        let asym_res = detect_incoming_call(&asym);
        assert!(
            !asym_res.detected,
            "expected asymmetric circles to be rejected: {asym_res:?}"
        );
    }
}
