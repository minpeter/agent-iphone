//! Visual screen-change & blank/black frame detectors (`wait_stable` and `wait_auth`).

use image::{DynamicImage, GenericImageView, RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};

pub const DEFAULT_WAIT_AUTH_THRESHOLD: f64 = 0.12;
pub const DEFAULT_WAIT_AUTH_SETTLE: f64 = 1.2;
pub const DEFAULT_WAIT_AUTH_IGNORE_TOP_RATIO: f64 = 0.25;

pub const DEFAULT_WAIT_STABLE_TIMEOUT: f64 = 4.0;
pub const DEFAULT_WAIT_STABLE_SETTLE: f64 = 0.6;
pub const DEFAULT_WAIT_STABLE_POLL_INTERVAL: f64 = 0.25;
pub const DEFAULT_WAIT_STABLE_THRESHOLD: f64 = 0.015;
/// Covers the 59pt Dynamic Island / status-bar safe area (`6.92%` of 852pt) cleanly.
pub const DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO: f64 = 0.075;

pub const BLACK_FRAME_MEAN_LUMA_THRESHOLD: f64 = 6.0;
pub const BLACK_FRAME_STD_LUMA_THRESHOLD: f64 = 4.0;
pub const BLANK_FRAME_STD_THRESHOLD: f64 = 4.0;

/// Return an aspect-aware status-bar ignore ratio (`0.075` for tall Dynamic Island phones,
/// `0.04` for iPads and landscape views).
pub fn recommended_ignore_top_ratio(width: u32, height: u32) -> f64 {
    if width > 0 && height > 0 && f64::from(height) / f64::from(width) > 1.8 {
        DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO
    } else {
        0.04
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualDiff {
    pub changed_pixel_ratio: f64,
    pub mean_abs_diff: f64,
    pub pixel_delta_threshold: u8,
    pub ignored_top_ratio: f64,
    pub ignored_top_px: u32,
    pub compared_width: u32,
    pub compared_height: u32,
    pub dimensions_changed: bool,
}

pub fn decode_rgb(bytes: &[u8]) -> VisionResult<RgbImage> {
    let img = image::load_from_memory(bytes)?;
    Ok(img.to_rgb8())
}

fn roi_raw_slice(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<(&[u8], u32, u32, u32)> {
    if !(0.0..1.0).contains(&ignore_top_ratio) {
        return Err(VisionError::InvalidParams(format!(
            "ignore_top_ratio must be in [0.0, 1.0), got {ignore_top_ratio}"
        )));
    }
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions: {w}x{h}"
        )));
    }
    let crop_top = ((f64::from(h) * ignore_top_ratio).round() as u32).min(h.saturating_sub(1));
    let byte_offset = (crop_top as usize) * (w as usize) * 3;
    Ok((&img.as_raw()[byte_offset..], w, h - crop_top, crop_top))
}

pub fn crop_below_status_bar(
    img: &RgbImage,
    ignore_top_ratio: f64,
) -> VisionResult<(RgbImage, u32)> {
    let (raw_slice, w, roi_h, crop_top) = roi_raw_slice(img, ignore_top_ratio)?;
    if crop_top == 0 {
        return Ok((img.clone(), 0));
    }
    let cropped = RgbImage::from_raw(w, roi_h, raw_slice.to_vec()).ok_or_else(|| {
        VisionError::Execution(format!("failed to construct cropped RGB image {w}x{roi_h}"))
    })?;
    Ok((cropped, crop_top))
}

/// Analyze RGB pixel statistics in a single zero-copy pass: `(mean_luma, std_luma, max_channel_std,
/// max_channel_span, outlier_pixel_count)`.
fn analyze_roi_pixels(raw: &[u8]) -> (f64, f64, f64, u8, usize) {
    let pixels = raw.as_chunks::<3>().0;
    if pixels.is_empty() {
        return (0.0, 0.0, 0.0, 0, 0);
    }
    let mut l_sum = 0.0f64;
    let mut l_sq = 0.0f64;
    let mut sum = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];
    let mut min_c = [255u8; 3];
    let mut max_c = [0u8; 3];

    for p in pixels {
        let l = 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
        l_sum += l;
        l_sq += l * l;
        for c in 0..3 {
            let v = f64::from(p[c]);
            sum[c] += v;
            sum_sq[c] += v * v;
            min_c[c] = min_c[c].min(p[c]);
            max_c[c] = max_c[c].max(p[c]);
        }
    }
    let n = pixels.len() as f64;
    let mean_luma = l_sum / n;
    let std_luma = (l_sq / n - mean_luma * mean_luma).max(0.0).sqrt();
    let mean_rgb = [sum[0] / n, sum[1] / n, sum[2] / n];
    let max_ch_std = (0..3)
        .map(|c| (sum_sq[c] / n - mean_rgb[c] * mean_rgb[c]).max(0.0).sqrt())
        .fold(0.0f64, f64::max);
    let max_span = (0..3)
        .map(|c| max_c[c].saturating_sub(min_c[c]))
        .max()
        .unwrap_or(0);

    // Only count sparse high-contrast outliers (e.g. thin vector strokes/toolbar icons on an OLED
    // dark canvas) when the global span suggests visible UI content despite low global std.
    let mut outliers = 0usize;
    if max_span >= 48 {
        let m0 = mean_rgb[0].round() as i16;
        let m1 = mean_rgb[1].round() as i16;
        let m2 = mean_rgb[2].round() as i16;
        for p in pixels {
            let d = (i16::from(p[0]) - m0)
                .abs()
                .max((i16::from(p[1]) - m1).abs())
                .max((i16::from(p[2]) - m2).abs());
            if d >= 32 {
                outliers += 1;
                if outliers >= 32 {
                    break;
                }
            }
        }
    }
    (mean_luma, std_luma, max_ch_std, max_span, outliers)
}

pub fn is_black_frame(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<bool> {
    let (raw, _, _, _) = roi_raw_slice(img, ignore_top_ratio)?;
    let (mean, std, _, max_span, outliers) = analyze_roi_pixels(raw);
    if max_span >= 48 && outliers >= 32 {
        return Ok(false);
    }
    Ok(mean < BLACK_FRAME_MEAN_LUMA_THRESHOLD && std < BLACK_FRAME_STD_LUMA_THRESHOLD)
}

pub fn is_blank_frame(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<bool> {
    let (raw, _, _, _) = roi_raw_slice(img, ignore_top_ratio)?;
    if raw.is_empty() {
        return Ok(true);
    }
    let (_, _, max_std, max_span, outliers) = analyze_roi_pixels(raw);
    if max_span >= 48 && outliers >= 32 {
        return Ok(false);
    }
    Ok(max_std < BLANK_FRAME_STD_THRESHOLD)
}

/// Compute visual change metrics between two frames, ignoring the top status bar.
/// A pixel counts as changed when `max(|dR|, |dG|, |dB|) >= pixel_delta`.
pub fn compute_visual_diff(
    baseline: &RgbImage,
    current: &RgbImage,
    ignore_top_ratio: f64,
    pixel_delta: u8,
) -> VisionResult<VisualDiff> {
    if pixel_delta == 0 {
        return Err(VisionError::InvalidParams(
            "pixel_delta must be in [1, 255], got 0".to_string(),
        ));
    }
    let dimensions_changed = baseline.dimensions() != current.dimensions();
    let (raw_a, cmp_w, cmp_h, ignored_top_px) = roi_raw_slice(baseline, ignore_top_ratio)?;
    let (raw_b_slice, bw, bh, _) = roi_raw_slice(current, ignore_top_ratio)?;

    let resized_storage: Option<RgbImage> = if (cmp_w, cmp_h) != (bw, bh) {
        let roi_b = RgbImage::from_raw(bw, bh, raw_b_slice.to_vec()).ok_or_else(|| {
            VisionError::Execution(format!("failed to construct cropped RGB image {bw}x{bh}"))
        })?;
        Some(image::imageops::resize(
            &roi_b,
            cmp_w,
            cmp_h,
            FilterType::Triangle,
        ))
    } else {
        None
    };
    let raw_b = resized_storage
        .as_ref()
        .map(RgbImage::as_raw)
        .map(Vec::as_slice)
        .unwrap_or(raw_b_slice);

    let total_pixels = (cmp_w as u64) * (cmp_h as u64);
    if total_pixels == 0 {
        return Ok(VisualDiff {
            changed_pixel_ratio: 0.0,
            mean_abs_diff: 0.0,
            pixel_delta_threshold: pixel_delta,
            ignored_top_ratio: ignore_top_ratio,
            ignored_top_px,
            compared_width: cmp_w,
            compared_height: cmp_h,
            dimensions_changed,
        });
    }

    let mut changed: u64 = 0;
    let mut sum_max_diff: u64 = 0;
    for (pa, pb) in raw_a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(raw_b.as_chunks::<3>().0)
    {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        let m = dr.max(dg).max(db);
        if m >= pixel_delta {
            changed += 1;
        }
        sum_max_diff += u64::from(m);
    }

    let changed_pixel_ratio = changed as f64 / total_pixels as f64;
    let mean_abs_diff = sum_max_diff as f64 / (255.0 * total_pixels as f64);

    Ok(VisualDiff {
        changed_pixel_ratio,
        mean_abs_diff,
        pixel_delta_threshold: pixel_delta,
        ignored_top_ratio: ignore_top_ratio,
        ignored_top_px,
        compared_width: cmp_w,
        compared_height: cmp_h,
        dimensions_changed,
    })
}

/// Crop a rectangular pixel region from an image, clamping safely to bounds.
pub fn crop_region(
    img: &DynamicImage,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> VisionResult<(DynamicImage, [u32; 4])> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidParams(
            "region width and height must be > 0".to_string(),
        ));
    }
    let (img_w, img_h) = img.dimensions();
    if img_w == 0 || img_h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions: {img_w}x{img_h}"
        )));
    }
    let x1 = x.min(img_w.saturating_sub(1));
    let y1 = y.min(img_h.saturating_sub(1));
    let x2 = (x1.saturating_add(width)).min(img_w).max(x1 + 1);
    let y2 = (y1.saturating_add(height)).min(img_h).max(y1 + 1);
    let cw = x2 - x1;
    let ch = y2 - y1;
    Ok((img.crop_imm(x1, y1, cw, ch), [x1, y1, cw, ch]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn ignores_top_status_bar_and_detects_body_change() {
        let mut a = RgbImage::from_pixel(100, 200, Rgb([20, 20, 20]));
        let mut b = a.clone();
        // Mutate top 10% (status bar) only
        for y in 0..20 {
            for x in 0..100 {
                b.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        let d = compute_visual_diff(&a, &b, 0.25, 12).unwrap();
        assert_eq!(d.changed_pixel_ratio, 0.0);

        // Mutate bottom half
        for y in 100..200 {
            for x in 0..100 {
                a.put_pixel(x, y, Rgb([200, 200, 200]));
            }
        }
        let d2 = compute_visual_diff(&a, &b, 0.25, 12).unwrap();
        assert!(d2.changed_pixel_ratio > 0.6);
    }

    #[test]
    fn black_and_blank_frame_detection() {
        let black = RgbImage::from_pixel(64, 128, Rgb([2, 2, 2]));
        assert!(is_black_frame(&black, 0.25).unwrap());
        assert!(is_blank_frame(&black, 0.06).unwrap());

        let white = RgbImage::from_pixel(64, 128, Rgb([255, 255, 255]));
        assert!(!is_black_frame(&white, 0.25).unwrap());
        assert!(is_blank_frame(&white, 0.06).unwrap());
    }

    #[test]
    fn dark_canvas_with_sparse_strokes_is_not_blank_or_black() {
        let mut dark = RgbImage::from_pixel(400, 800, Rgb([18, 18, 18]));
        // Draw a thin 2px white stroke (~160 pixels out of 320,000 = 0.05%)
        for x in 100..180 {
            dark.put_pixel(x, 400, Rgb([240, 240, 240]));
            dark.put_pixel(x, 401, Rgb([240, 240, 240]));
        }
        assert!(!is_blank_frame(&dark, DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO).unwrap());
        assert!(!is_black_frame(&dark, DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO).unwrap());
    }

    #[test]
    fn dynamic_island_band_ignored_and_crop_region_rejects_zero_dim() {
        let a = RgbImage::from_pixel(1179, 2556, Rgb([20, 20, 20]));
        let mut b = a.clone();
        for y in 33..175 {
            for x in 400..780 {
                b.put_pixel(x, y, Rgb([250, 80, 40]));
            }
        }
        let d = compute_visual_diff(&a, &b, DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO, 12).unwrap();
        assert_eq!(d.changed_pixel_ratio, 0.0);
        assert_eq!(recommended_ignore_top_ratio(1179, 2556), 0.075);
        assert_eq!(recommended_ignore_top_ratio(2556, 1179), 0.04);
        assert!(crop_region(&DynamicImage::new_rgb8(0, 0), 0, 0, 10, 10).is_err());
    }
}
