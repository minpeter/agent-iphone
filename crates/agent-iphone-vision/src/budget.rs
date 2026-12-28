//! Screenshot size budget enforcement (`<= 1.4 MiB` raw, `< 2 MiB` base64),
//! aspect-preserving `1024px` vision-tile Pareto pre-downscaling, and fast lightweight encoding.

use std::io::Cursor;

use base64::Engine;
use image::{
    DynamicImage, GenericImageView, ImageFormat, codecs::jpeg::JpegEncoder, imageops::FilterType,
};
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::som::InlineImageBlock;

/// Maximum raw encoded screenshot size (`1.4 MiB = 1,468,006` bytes).
///
/// Base64 encoding expands 3 bytes into 4 characters, so `1,468,006` raw bytes
/// encodes to `1,957,344` bytes (`~1.867 MiB`), safely under the `2 MiB`
/// (`2,097,152` bytes) MCP/LLM inline payload limit.
pub const MAX_RAW_SCREENSHOT_BYTES: usize = 1_468_006;

/// Hard upper bound on base64-encoded screenshot payload (`2 MiB`).
pub const MAX_BASE64_SCREENSHOT_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum bounding box dimension (`1024px` longest edge) for pre-downscaling.
///
/// On iPhone 9:19.5 screenshots (e.g. `1179x2556`), `1024px` fits cleanly into `472x1024`
/// (`1x2 = 2` OpenAI 512px vision tiles = 425 tokens) instead of crossing the 512px tile
/// boundary at `1280px` (`3x2 = 6` tiles = 1,105 tokens, a `-61.5%` token reduction),
/// matching [`crate::som::DEFAULT_INLINE_IMAGE_MAX_DIM`].
pub const DEFAULT_BUDGET_MAX_DIM: u32 = 1024;

/// Default JPEG quality for fast lightweight screenshot encoding.
pub const DEFAULT_FAST_JPEG_QUALITY: u8 = 82;

/// Minimum dimension allowed when iteratively shrinking an oversized frame to fit budget.
const MIN_ADAPTIVE_DIM: u32 = 160;

/// Descending JPEG quality ladder used during adaptive budget enforcement.
const JPEG_QUALITY_LADDER: &[u8] = &[85, 78, 70, 62, 54, 45, 35, 25, 18];

/// Compute the exact base64-encoded byte length (standard padded) for a raw byte count.
pub const fn base64_encoded_len(raw_len: usize) -> usize {
    raw_len.div_ceil(3) * 4
}

/// Preferred output format for budget-enforced screenshot encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ScreenshotFormat {
    /// Try PNG first; automatically fall back to adaptive JPEG if PNG exceeds budget.
    Png,
    /// Encode directly as JPEG (fast path, ideal for screenshots and photos).
    #[default]
    Jpeg,
}

/// Configuration for [`enforce_screenshot_budget`] and [`enforce_image_budget`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenshotBudgetConfig {
    /// Maximum raw encoded bytes allowed (defaults to [`MAX_RAW_SCREENSHOT_BYTES`]).
    pub max_bytes: usize,
    /// Maximum longest-edge pixel dimension before encoding (defaults to [`DEFAULT_BUDGET_MAX_DIM`]).
    /// Set to `0` to disable pre-downscaling unless needed to fit `max_bytes`.
    pub max_dim: u32,
    /// Preferred image format (`Jpeg` fast path or `Png` with adaptive JPEG fallback).
    pub preferred_format: ScreenshotFormat,
    /// Initial JPEG quality (`1..=100`, defaults to [`DEFAULT_FAST_JPEG_QUALITY`]).
    pub initial_jpeg_quality: u8,
    /// Use fast triangle/box filtering (default `true`) vs Lanczos3.
    pub fast_filter: bool,
}

impl Default for ScreenshotBudgetConfig {
    fn default() -> Self {
        Self {
            max_bytes: MAX_RAW_SCREENSHOT_BYTES,
            max_dim: DEFAULT_BUDGET_MAX_DIM,
            preferred_format: ScreenshotFormat::Jpeg,
            initial_jpeg_quality: DEFAULT_FAST_JPEG_QUALITY,
            fast_filter: true,
        }
    }
}

/// Result of budget-enforced screenshot encoding, including metadata for diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedScreenshot {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
    pub original_width: u32,
    pub original_height: u32,
    pub quality: Option<u8>,
    pub downscaled: bool,
    pub fell_back_to_jpeg: bool,
    pub raw_bytes_len: usize,
    pub base64_len: usize,
}

impl EncodedScreenshot {
    /// Convert the encoded screenshot into an MCP [`InlineImageBlock`].
    pub fn to_inline_image_block(&self) -> InlineImageBlock {
        InlineImageBlock {
            block_type: "image".to_string(),
            data: base64::engine::general_purpose::STANDARD.encode(&self.bytes),
            mime_type: self.mime_type.clone(),
        }
    }
}

/// Compute aspect-preserving target dimensions that fit within `max_dim x max_dim`.
///
/// Never upscales: if `max(width, height) <= max_dim` or `max_dim == 0`, returns `(width, height)`.
pub fn fit_dimensions_in_box(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    if max_dim == 0 || width == 0 || height == 0 {
        return (width, height);
    }
    let longest = width.max(height);
    if longest <= max_dim {
        return (width, height);
    }
    let scale = f64::from(max_dim) / f64::from(longest);
    let nw = (f64::from(width) * scale).round().max(1.0) as u32;
    let nh = (f64::from(height) * scale).round().max(1.0) as u32;
    (nw.min(max_dim), nh.min(max_dim))
}

/// Aspect-preserving pre-downscale into a `max_dim x max_dim` bounding box.
///
/// Returns `(image, was_downscaled)`. Uses `FilterType::Triangle` when `fast` is `true`
/// for low-latency screenshot encoding, or `FilterType::Lanczos3` when `fast` is `false`.
pub fn downscale_to_box(img: &DynamicImage, max_dim: u32, fast: bool) -> (DynamicImage, bool) {
    let (w, h) = img.dimensions();
    let (nw, nh) = fit_dimensions_in_box(w, h, max_dim);
    if (nw, nh) == (w, h) {
        return (img.clone(), false);
    }
    let filter = if fast {
        FilterType::Triangle
    } else {
        FilterType::Lanczos3
    };
    (img.resize_exact(nw, nh, filter), true)
}

/// Returns `true` if `img` uses >8-bit channels (such as 16-bit Display P3 OLED PNGs
/// emitted by iOS 27 `ScreenCaptureService`).
pub fn is_high_bit_depth_image(img: &DynamicImage) -> bool {
    matches!(
        img,
        DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageRgb32F(_)
            | DynamicImage::ImageRgba32F(_)
    )
}

/// Normalize 16-bit/float screenshots (e.g. iOS 27 Display P3 16-bit RGBA PNGs) to 8-bit RGB
/// so downstream PNG/JPEG encoding never bloats payloads or fails 8-bit encoders.
pub fn normalize_to_8bit_rgb(img: DynamicImage) -> DynamicImage {
    match img {
        DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(rgb),
        other => DynamicImage::ImageRgb8(other.into_rgb8()),
    }
}

fn encode_png_bytes(img: &DynamicImage) -> VisionResult<Vec<u8>> {
    let mut buf = Vec::new();
    let mut cursor = Cursor::new(&mut buf);
    if is_high_bit_depth_image(img) {
        img.to_rgb8().write_to(&mut cursor, ImageFormat::Png)?;
    } else {
        img.write_to(&mut cursor, ImageFormat::Png)?;
    }
    Ok(buf)
}

fn encode_jpeg_rgb_bytes(rgb: &image::RgbImage, quality: u8) -> VisionResult<Vec<u8>> {
    let q = quality.clamp(1, 100);
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, q);
    enc.encode_image(rgb)?;
    Ok(buf)
}

/// Enforce the screenshot size budget on an already-decoded [`DynamicImage`].
///
/// 1. Pre-downscales to `config.max_dim` (preserving aspect ratio, default `1024px`).
/// 2. If `preferred_format == Png`, encodes as PNG and returns immediately if `<= max_bytes`.
///    Otherwise falls back to adaptive JPEG.
/// 3. Encodes as JPEG using a single RGB conversion per scale step and binary search over the
///    quality ladder (`initial_jpeg_quality` -> `18`) to find the highest quality fitting `max_bytes`.
/// 4. If even low-quality JPEG exceeds `max_bytes` (e.g. tight custom budget or pure noise),
///    iteratively shrinks dimensions directly from the source image by `0.8x` (down to `160px`,
///    zero generational blur/aspect drift) until it fits `max_bytes`.
pub fn enforce_image_budget(
    img: &DynamicImage,
    config: &ScreenshotBudgetConfig,
) -> VisionResult<EncodedScreenshot> {
    if config.max_bytes == 0 {
        return Err(VisionError::InvalidParams(
            "screenshot budget max_bytes must be > 0".to_string(),
        ));
    }

    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions: {orig_w}x{orig_h}"
        )));
    }
    let (mut working, mut downscaled) = downscale_to_box(img, config.max_dim, config.fast_filter);
    if is_high_bit_depth_image(&working) {
        working = normalize_to_8bit_rgb(working);
    }
    let mut fell_back_to_jpeg = false;

    if config.preferred_format == ScreenshotFormat::Png {
        let png_bytes = encode_png_bytes(&working)?;
        if png_bytes.len() <= config.max_bytes {
            let (w, h) = working.dimensions();
            let raw_len = png_bytes.len();
            return Ok(EncodedScreenshot {
                bytes: png_bytes,
                mime_type: "image/png".to_string(),
                width: w,
                height: h,
                original_width: orig_w,
                original_height: orig_h,
                quality: None,
                downscaled,
                fell_back_to_jpeg: false,
                raw_bytes_len: raw_len,
                base64_len: base64_encoded_len(raw_len),
            });
        }
        fell_back_to_jpeg = true;
    }

    let init_q = config.initial_jpeg_quality.clamp(1, 100);
    let mut qualities = Vec::with_capacity(JPEG_QUALITY_LADDER.len() + 1);
    qualities.push(init_q);
    for &q in JPEG_QUALITY_LADDER {
        if q < init_q {
            qualities.push(q);
        }
    }

    let filter = if config.fast_filter {
        FilterType::Triangle
    } else {
        FilterType::Lanczos3
    };

    let mut best_attempt: Option<(Vec<u8>, u32, u32, u8)> = None;

    for _scale_step in 0..24 {
        let (w, h) = working.dimensions();
        let rgb = working.to_rgb8();

        // Fast path: check initial (highest) quality first.
        let top_bytes = encode_jpeg_rgb_bytes(&rgb, qualities[0])?;
        if top_bytes.len() <= config.max_bytes {
            let raw_len = top_bytes.len();
            return Ok(EncodedScreenshot {
                bytes: top_bytes,
                mime_type: "image/jpeg".to_string(),
                width: w,
                height: h,
                original_width: orig_w,
                original_height: orig_h,
                quality: Some(qualities[0]),
                downscaled,
                fell_back_to_jpeg,
                raw_bytes_len: raw_len,
                base64_len: base64_encoded_len(raw_len),
            });
        }
        if best_attempt
            .as_ref()
            .is_none_or(|(prev, _, _, _)| top_bytes.len() < prev.len())
        {
            best_attempt = Some((top_bytes, w, h, qualities[0]));
        }

        if qualities.len() > 1 {
            // Probe lowest quality before binary-searching; if even lowest overflows, jump straight to downscale.
            let last_idx = qualities.len() - 1;
            let low_bytes = encode_jpeg_rgb_bytes(&rgb, qualities[last_idx])?;
            if low_bytes.len() <= config.max_bytes {
                let mut best_fit = (low_bytes, qualities[last_idx]);
                let mut lo = 1usize;
                let mut hi = last_idx.saturating_sub(1);
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let q = qualities[mid];
                    let cand = encode_jpeg_rgb_bytes(&rgb, q)?;
                    if cand.len() <= config.max_bytes {
                        best_fit = (cand, q);
                        if mid == 0 {
                            break;
                        }
                        hi = mid - 1;
                    } else {
                        lo = mid + 1;
                    }
                }
                let raw_len = best_fit.0.len();
                return Ok(EncodedScreenshot {
                    bytes: best_fit.0,
                    mime_type: "image/jpeg".to_string(),
                    width: w,
                    height: h,
                    original_width: orig_w,
                    original_height: orig_h,
                    quality: Some(best_fit.1),
                    downscaled,
                    fell_back_to_jpeg,
                    raw_bytes_len: raw_len,
                    base64_len: base64_encoded_len(raw_len),
                });
            }
            if best_attempt
                .as_ref()
                .is_none_or(|(prev, _, _, _)| low_bytes.len() < prev.len())
            {
                best_attempt = Some((low_bytes, w, h, qualities[last_idx]));
            }
        }

        let longest = w.max(h);
        if longest <= MIN_ADAPTIVE_DIM {
            break;
        }
        let next_max_dim = ((f64::from(longest) * 0.80).round() as u32)
            .max(MIN_ADAPTIVE_DIM)
            .min(longest.saturating_sub(1));
        let (nw, nh) = fit_dimensions_in_box(orig_w, orig_h, next_max_dim);
        if (nw, nh) == (w, h) {
            break;
        }
        // Always resize from original image to avoid generational blur and aspect-ratio drift.
        working = img.resize_exact(nw, nh, filter);
        downscaled = true;
    }

    let (bytes, w, h, q) = best_attempt.ok_or_else(|| {
        VisionError::BudgetExceeded("failed to encode screenshot within budget".to_string())
    })?;
    Err(VisionError::BudgetExceeded(format!(
        "unable to fit screenshot into {} byte budget (smallest attempt was {} bytes at {}x{} q={})",
        config.max_bytes,
        bytes.len(),
        w,
        h,
        q
    )))
}

/// Decode raw image bytes (PNG/JPEG/etc.) and enforce the screenshot size budget.
pub fn enforce_screenshot_budget(
    raw_bytes: &[u8],
    config: &ScreenshotBudgetConfig,
) -> VisionResult<EncodedScreenshot> {
    let img = image::load_from_memory(raw_bytes)?;
    enforce_image_budget(&img, config)
}

/// Fast lightweight screenshot-only encoder: aspect-preserving `1024px` box downscale
/// with fast triangle filtering and direct JPEG encoding guaranteed `<= 1.4 MiB` raw
/// (`< 2 MiB` base64).
pub fn encode_fast_screenshot(
    raw_bytes: &[u8],
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<EncodedScreenshot> {
    let cfg = ScreenshotBudgetConfig {
        max_bytes: MAX_RAW_SCREENSHOT_BYTES,
        max_dim: max_dim.unwrap_or(DEFAULT_BUDGET_MAX_DIM),
        preferred_format: ScreenshotFormat::Jpeg,
        initial_jpeg_quality: quality.unwrap_or(DEFAULT_FAST_JPEG_QUALITY),
        fast_filter: true,
    };
    enforce_screenshot_budget(raw_bytes, &cfg)
}

/// Fast lightweight screenshot-only encoder returning an MCP [`InlineImageBlock`]
/// guaranteed to have base64 length `< 2 MiB`.
pub fn encode_fast_screenshot_inline(
    raw_bytes: &[u8],
    max_dim: Option<u32>,
    quality: Option<u8>,
) -> VisionResult<InlineImageBlock> {
    let encoded = encode_fast_screenshot(raw_bytes, max_dim, quality)?;
    Ok(encoded.to_inline_image_block())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn make_noisy_png(w: u32, h: u32) -> Vec<u8> {
        // Deterministic pseudo-random high-entropy image to stress PNG/JPEG compression.
        let mut img = RgbImage::new(w, h);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for y in 0..h {
            for x in 0..w {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = ((state >> 24) & 0xff) as u8;
                let g = ((state >> 32) & 0xff) as u8;
                let b = ((state >> 40) & 0xff) as u8;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    fn make_flat_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb([242, 244, 248]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    #[test]
    fn budget_constants_guarantee_base64_under_2mib() {
        assert_eq!(MAX_RAW_SCREENSHOT_BYTES, 1_468_006);
        assert!(base64_encoded_len(MAX_RAW_SCREENSHOT_BYTES) < MAX_BASE64_SCREENSHOT_BYTES);
    }

    #[test]
    fn fit_dimensions_preserves_aspect_and_never_upscales() {
        // iPhone 15 Pro portrait (1179 x 2556) -> 1280px max dim
        let (nw, nh) = fit_dimensions_in_box(1179, 2556, 1280);
        assert_eq!(nh, 1280);
        assert_eq!(nw, 590);

        // Landscape
        let (lw, lh) = fit_dimensions_in_box(2556, 1179, 1280);
        assert_eq!(lw, 1280);
        assert_eq!(lh, 590);

        // Already smaller than 1280 -> unchanged
        assert_eq!(fit_dimensions_in_box(390, 844, 1280), (390, 844));
    }

    #[test]
    fn png_preferred_keeps_png_when_under_budget_and_falls_back_to_jpeg_when_over() {
        let flat = make_flat_png(1179, 2556);
        let cfg = ScreenshotBudgetConfig {
            max_bytes: MAX_RAW_SCREENSHOT_BYTES,
            max_dim: DEFAULT_BUDGET_MAX_DIM,
            preferred_format: ScreenshotFormat::Png,
            ..Default::default()
        };
        let encoded = enforce_screenshot_budget(&flat, &cfg).unwrap();
        assert_eq!(encoded.mime_type, "image/png");
        assert!(!encoded.fell_back_to_jpeg);
        assert!(encoded.downscaled);
        assert_eq!(encoded.height, DEFAULT_BUDGET_MAX_DIM);
        assert_eq!(encoded.height, 1024);
        assert!(encoded.raw_bytes_len <= MAX_RAW_SCREENSHOT_BYTES);
        assert!(encoded.base64_len < MAX_BASE64_SCREENSHOT_BYTES);

        // High-entropy image with a tight budget forces PNG -> JPEG fallback and quality/dim adaptation.
        let noisy = make_noisy_png(640, 800);
        let tight_cfg = ScreenshotBudgetConfig {
            max_bytes: 60_000,
            max_dim: DEFAULT_BUDGET_MAX_DIM,
            preferred_format: ScreenshotFormat::Png,
            initial_jpeg_quality: 85,
            fast_filter: true,
        };
        let adapted = enforce_screenshot_budget(&noisy, &tight_cfg).unwrap();
        assert_eq!(adapted.mime_type, "image/jpeg");
        assert!(adapted.fell_back_to_jpeg);
        assert!(adapted.raw_bytes_len <= 60_000);
        assert!(adapted.quality.is_some());
    }

    #[test]
    fn fast_screenshot_encoder_produces_valid_inline_block_under_budget() {
        let noisy = make_noisy_png(640, 1400);
        let encoded = encode_fast_screenshot(&noisy, None, None).unwrap();
        assert_eq!(encoded.mime_type, "image/jpeg");
        assert!(encoded.width.max(encoded.height) <= DEFAULT_BUDGET_MAX_DIM);
        assert!(encoded.raw_bytes_len <= MAX_RAW_SCREENSHOT_BYTES);
        assert!(encoded.base64_len < MAX_BASE64_SCREENSHOT_BYTES);

        let block = encode_fast_screenshot_inline(&noisy, None, None).unwrap();
        assert_eq!(block.block_type, "image");
        assert_eq!(block.mime_type, "image/jpeg");
        assert_eq!(block.data.len(), encoded.base64_len);
        assert!(block.data.len() < MAX_BASE64_SCREENSHOT_BYTES);
    }

    #[test]
    fn rejects_zero_max_bytes() {
        let flat = make_flat_png(100, 100);
        let cfg = ScreenshotBudgetConfig {
            max_bytes: 0,
            ..Default::default()
        };
        assert!(enforce_screenshot_budget(&flat, &cfg).is_err());
    }

    #[test]
    fn rejects_zero_dim_and_reports_budget_exceeded_variant() {
        let zero = DynamicImage::new_rgb8(0, 0);
        assert!(matches!(
            enforce_image_budget(&zero, &ScreenshotBudgetConfig::default()),
            Err(VisionError::InvalidParams(_))
        ));

        let noisy = make_noisy_png(300, 300);
        let impossible = ScreenshotBudgetConfig {
            max_bytes: 120,
            max_dim: 300,
            preferred_format: ScreenshotFormat::Jpeg,
            initial_jpeg_quality: 75,
            fast_filter: true,
        };
        let err = enforce_screenshot_budget(&noisy, &impossible).unwrap_err();
        assert!(matches!(err, VisionError::BudgetExceeded(_)));
        assert!(!err.to_string().contains("ocr execution failed"));
    }

    #[test]
    fn high_bit_depth_16bit_display_p3_png_downscales_to_8bit_under_budget() {
        // Simulate an iOS 27 OLED 16-bit RGBA Display P3 PNG (1290x2796 -> 16-bit channels).
        let mut rgba16 = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(1290, 2796);
        for (x, y, px) in rgba16.enumerate_pixels_mut() {
            let r = ((x * 50) & 0xFFFF) as u16;
            let g = ((y * 23) & 0xFFFF) as u16;
            let b = (((x ^ y) * 37) & 0xFFFF) as u16;
            *px = image::Rgba([r, g, b, 65535]);
        }
        let img16 = DynamicImage::ImageRgba16(rgba16);
        assert!(is_high_bit_depth_image(&img16));

        let mut raw_16bit_png = Vec::new();
        img16
            .write_to(&mut Cursor::new(&mut raw_16bit_png), ImageFormat::Png)
            .unwrap();

        // PNG preferred: must downscale to <=1024px, convert to 8-bit, and fit budget.
        let png_cfg = ScreenshotBudgetConfig {
            max_bytes: MAX_RAW_SCREENSHOT_BYTES,
            max_dim: DEFAULT_BUDGET_MAX_DIM,
            preferred_format: ScreenshotFormat::Png,
            ..Default::default()
        };
        let encoded = enforce_screenshot_budget(&raw_16bit_png, &png_cfg).unwrap();
        assert!(encoded.downscaled);
        assert_eq!(encoded.height, DEFAULT_BUDGET_MAX_DIM);
        assert!(encoded.raw_bytes_len <= MAX_RAW_SCREENSHOT_BYTES);
        assert!(encoded.base64_len < MAX_BASE64_SCREENSHOT_BYTES);
        let decoded = image::load_from_memory(&encoded.bytes).unwrap();
        assert!(!is_high_bit_depth_image(&decoded));
    }

    #[test]
    fn default_budget_1024px_fits_iphone_pro_in_two_512px_tiles() {
        // iPhone 15/16 Pro native portrait resolution (1179 x 2556).
        let png = make_flat_png(1179, 2556);
        let encoded = encode_fast_screenshot(&png, None, None).unwrap();
        assert_eq!(DEFAULT_BUDGET_MAX_DIM, 1024);
        assert!(encoded.downscaled);
        assert_eq!(encoded.width, 472);
        assert_eq!(encoded.height, 1024);
        assert!(encoded.width.max(encoded.height) <= 1024);

        // OpenAI 512px vision tile grid: ceil(472/512) * ceil(1024/512) = 1 * 2 = 2 tiles.
        let tiles_x = encoded.width.div_ceil(512);
        let tiles_y = encoded.height.div_ceil(512);
        assert_eq!(tiles_x * tiles_y, 2);

        // ScreenshotBudgetConfig::default() must produce identical tile-optimal dimensions.
        let budgeted = enforce_screenshot_budget(&png, &ScreenshotBudgetConfig::default()).unwrap();
        assert_eq!((budgeted.width, budgeted.height), (472, 1024));
    }
}
