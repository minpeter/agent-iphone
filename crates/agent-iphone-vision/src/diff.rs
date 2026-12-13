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
pub const DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO: f64 = 0.06;

pub const BLACK_FRAME_MEAN_LUMA_THRESHOLD: f64 = 6.0;
pub const BLACK_FRAME_STD_LUMA_THRESHOLD: f64 = 4.0;
pub const BLANK_FRAME_STD_THRESHOLD: f64 = 4.0;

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

pub fn crop_below_status_bar(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<(RgbImage, u32)> {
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
    if crop_top == 0 {
        return Ok((img.clone(), 0));
    }
    let dyn_img = DynamicImage::ImageRgb8(img.clone());
    let cropped = dyn_img.crop_imm(0, crop_top, w, h - crop_top).to_rgb8();
    Ok((cropped, crop_top))
}

fn luma_stats(img: &RgbImage) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let count = (img.width() as usize) * (img.height() as usize);
    if count == 0 {
        return (0.0, 0.0);
    }
    for p in img.pixels() {
        // ITU-R 601-2 luma transform matching Pillow's convert("L")
        let l = 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
        sum += l;
        sum_sq += l * l;
    }
    let n = count as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    (mean, var.sqrt())
}

pub fn is_black_frame(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<bool> {
    let (roi, _) = crop_below_status_bar(img, ignore_top_ratio)?;
    let (mean, std) = luma_stats(&roi);
    Ok(mean < BLACK_FRAME_MEAN_LUMA_THRESHOLD && std < BLACK_FRAME_STD_LUMA_THRESHOLD)
}

pub fn is_blank_frame(img: &RgbImage, ignore_top_ratio: f64) -> VisionResult<bool> {
    let (roi, _) = crop_below_status_bar(img, ignore_top_ratio)?;
    let count = (roi.width() as usize) * (roi.height() as usize);
    if count == 0 {
        return Ok(true);
    }
    let mut sum = [0.0f64; 3];
    let mut sum_sq = [0.0f64; 3];
    for p in roi.pixels() {
        for c in 0..3 {
            let v = f64::from(p[c]);
            sum[c] += v;
            sum_sq[c] += v * v;
        }
    }
    let n = count as f64;
    let max_std = (0..3)
        .map(|c| {
            let m = sum[c] / n;
            (sum_sq[c] / n - m * m).max(0.0).sqrt()
        })
        .fold(0.0f64, f64::max);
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
    let (roi_a, ignored_top_px) = crop_below_status_bar(baseline, ignore_top_ratio)?;
    let (mut roi_b, _) = crop_below_status_bar(current, ignore_top_ratio)?;
    if roi_a.dimensions() != roi_b.dimensions() {
        let (tw, th) = roi_a.dimensions();
        roi_b = image::imageops::resize(&roi_b, tw, th, FilterType::Triangle);
    }

    let raw_a = roi_a.as_raw();
    let raw_b = roi_b.as_raw();
    let total_pixels = (roi_a.width() as u64) * (roi_a.height() as u64);
    if total_pixels == 0 {
        return Ok(VisualDiff {
            changed_pixel_ratio: 0.0,
            mean_abs_diff: 0.0,
            pixel_delta_threshold: pixel_delta,
            ignored_top_ratio: ignore_top_ratio,
            ignored_top_px,
            compared_width: roi_a.width(),
            compared_height: roi_a.height(),
            dimensions_changed,
        });
    }

    let mut changed: u64 = 0;
    let mut sum_max_diff: u64 = 0;
    for (pa, pb) in raw_a.as_chunks::<3>().0.iter().zip(raw_b.as_chunks::<3>().0) {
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
        compared_width: roi_a.width(),
        compared_height: roi_a.height(),
        dimensions_changed,
    })
}

/// Crop a rectangular pixel region from an image, clamping safely to bounds.
pub fn crop_region(img: &DynamicImage, x: u32, y: u32, width: u32, height: u32) -> VisionResult<(DynamicImage, [u32; 4])> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidParams(
            "region width and height must be > 0".to_string(),
        ));
    }
    let (img_w, img_h) = img.dimensions();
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
}
