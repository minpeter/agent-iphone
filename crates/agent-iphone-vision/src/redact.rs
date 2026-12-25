//! General-purpose visual screenshot PII & sensitive bounding-box redaction.
//!
//! Complements [`crate::otp_redact`] (which targets CJK/English OTP codes specifically)
//! by redacting arbitrary PII/sensitive bounding boxes (cards, IBANs, RRNs, emails, phones,
//! credential inputs, NER spans, etc.) on PNG/RGBA screenshots before images leave the host.
//!
//! Supports:
//! - Solid opaque masks (with optional accent border) and box-blurred masks
//! - Preserving per-pixel alpha channel when `preserve_alpha` is enabled
//! - Configurable outward bounding-box padding with safe image-bounds clamping
//! - Structured [`ScreenshotRedactionReport`] tracking masked regions and counts
//! - Fail-closed opaque Privacy Curtain frame rendering ([`render_privacy_curtain_png`])

use std::io::Cursor;

use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::{ColorType, ImageEncoder, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::error::VisionResult;
use crate::ocr::Bounds;

/// Default outward safety padding (in pixels) added around each redacted bounding box.
pub const DEFAULT_REDACT_PADDING_PX: i32 = 4;

/// Default solid privacy mask fill (`#141822`, opaque).
pub const DEFAULT_PRIVACY_FILL_RGBA: [u8; 4] = [20, 24, 34, 255];

/// Default solid privacy mask border (`#3A5CFF`, opaque Cobalt accent).
pub const DEFAULT_PRIVACY_BORDER_RGBA: [u8; 4] = [58, 92, 255, 255];

/// Visual masking style applied to each redacted bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedactionMaskStyle {
    /// Solid opaque fill (plus optional 1px border).
    #[default]
    Solid,
    /// Multi-pass separable box blur over the region (strong irreversible obfuscation).
    Blur { radius: u32 },
}

/// One bounding region to redact on a screenshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionRegion {
    pub bounds: Bounds,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl RedactionRegion {
    pub fn new(bounds: Bounds) -> Self {
        Self {
            bounds,
            category: None,
            label: None,
        }
    }

    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        self.category = Some(category.into());
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Configuration controlling screenshot bounding-box redaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenshotRedactionConfig {
    /// Outward pixel padding applied on all 4 edges of each region before clamping.
    pub padding_px: i32,
    /// Mask rendering style (`Solid` or `Blur`).
    pub style: RedactionMaskStyle,
    /// RGBA color used for `RedactionMaskStyle::Solid`.
    pub fill_rgba: [u8; 4],
    /// Optional 1px border color for `RedactionMaskStyle::Solid`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border_rgba: Option<[u8; 4]>,
    /// When `true`, preserves each pixel's original alpha channel while masking RGB channels.
    pub preserve_alpha: bool,
}

impl Default for ScreenshotRedactionConfig {
    fn default() -> Self {
        Self {
            padding_px: DEFAULT_REDACT_PADDING_PX,
            style: RedactionMaskStyle::Solid,
            fill_rgba: DEFAULT_PRIVACY_FILL_RGBA,
            border_rgba: Some(DEFAULT_PRIVACY_BORDER_RGBA),
            preserve_alpha: true,
        }
    }
}

/// Audit record of one redacted rectangle painted onto a screenshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedRegionSummary {
    pub original_bounds: Bounds,
    pub masked_bounds: Bounds,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
}

/// Structured report describing all redactions applied to a screenshot.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ScreenshotRedactionReport {
    pub redacted_count: usize,
    pub regions: Vec<RedactedRegionSummary>,
    pub image_width: u32,
    pub image_height: u32,
}

impl ScreenshotRedactionReport {
    pub fn has_redactions(&self) -> bool {
        self.redacted_count > 0
    }
}

fn clamp_padded_rect(
    bounds: Bounds,
    pad: i32,
    width: u32,
    height: u32,
) -> Option<(u32, u32, u32, u32)> {
    if bounds.width <= 0 || bounds.height <= 0 || width == 0 || height == 0 {
        return None;
    }
    let w_i32 = width as i32;
    let h_i32 = height as i32;
    let pad = pad.max(0);
    let x1 = bounds.x.saturating_sub(pad).clamp(0, w_i32 - 1) as u32;
    let y1 = bounds.y.saturating_sub(pad).clamp(0, h_i32 - 1) as u32;
    let x2 = bounds
        .x
        .saturating_add(bounds.width)
        .saturating_add(pad)
        .clamp(0, w_i32) as u32;
    let y2 = bounds
        .y
        .saturating_add(bounds.height)
        .saturating_add(pad)
        .clamp(0, h_i32) as u32;
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some((x1, y1, x2, y2))
}

fn apply_solid_mask(
    img: &mut RgbaImage,
    rect: (u32, u32, u32, u32),
    fill: [u8; 4],
    border: Option<[u8; 4]>,
    preserve_alpha: bool,
) {
    let (x1, y1, x2, y2) = rect;
    for y in y1..y2 {
        for x in x1..x2 {
            let is_border = x == x1 || x + 1 == x2 || y == y1 || y + 1 == y2;
            let color = if is_border {
                border.unwrap_or(fill)
            } else {
                fill
            };
            let alpha = if preserve_alpha {
                img.get_pixel(x, y).0[3]
            } else {
                color[3]
            };
            img.put_pixel(x, y, Rgba([color[0], color[1], color[2], alpha]));
        }
    }
}

fn apply_box_blur_mask(
    img: &mut RgbaImage,
    rect: (u32, u32, u32, u32),
    radius: u32,
    preserve_alpha: bool,
) {
    let (x1, y1, x2, y2) = rect;
    let rw = (x2 - x1) as usize;
    let rh = (y2 - y1) as usize;
    if rw == 0 || rh == 0 {
        return;
    }
    let r = radius.clamp(1, 32) as usize;
    let mut buf: Vec<[u8; 4]> = Vec::with_capacity(rw * rh);
    for y in y1..y2 {
        for x in x1..x2 {
            buf.push(img.get_pixel(x, y).0);
        }
    }

    // Two separable horizontal+vertical passes approximate a Gaussian blur in O(rw * rh * r).
    let mut temp = vec![[0u8; 4]; rw * rh];
    for _ in 0..2 {
        // Horizontal pass
        for row in 0..rh {
            let row_off = row * rw;
            for col in 0..rw {
                let lo = col.saturating_sub(r);
                let hi = (col + r + 1).min(rw);
                let count = (hi - lo) as u32;
                let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
                for k in lo..hi {
                    let px = buf[row_off + k];
                    sr += u32::from(px[0]);
                    sg += u32::from(px[1]);
                    sb += u32::from(px[2]);
                    sa += u32::from(px[3]);
                }
                temp[row_off + col] = [
                    (sr / count) as u8,
                    (sg / count) as u8,
                    (sb / count) as u8,
                    (sa / count) as u8,
                ];
            }
        }
        // Vertical pass
        for row in 0..rh {
            let lo = row.saturating_sub(r);
            let hi = (row + r + 1).min(rh);
            let count = (hi - lo) as u32;
            for col in 0..rw {
                let (mut sr, mut sg, mut sb, mut sa) = (0u32, 0u32, 0u32, 0u32);
                for k in lo..hi {
                    let px = temp[k * rw + col];
                    sr += u32::from(px[0]);
                    sg += u32::from(px[1]);
                    sb += u32::from(px[2]);
                    sa += u32::from(px[3]);
                }
                buf[row * rw + col] = [
                    (sr / count) as u8,
                    (sg / count) as u8,
                    (sb / count) as u8,
                    (sa / count) as u8,
                ];
            }
        }
    }

    for row in 0..rh {
        for col in 0..rw {
            let x = x1 + col as u32;
            let y = y1 + row as u32;
            let px = buf[row * rw + col];
            let alpha = if preserve_alpha {
                img.get_pixel(x, y).0[3]
            } else {
                px[3]
            };
            img.put_pixel(x, y, Rgba([px[0], px[1], px[2], alpha]));
        }
    }
}

/// Redact arbitrary [`RedactionRegion`]s directly in-place on an [`RgbaImage`].
pub fn redact_rgba_regions(
    img: &mut RgbaImage,
    regions: &[RedactionRegion],
    config: &ScreenshotRedactionConfig,
) -> ScreenshotRedactionReport {
    let (w, h) = img.dimensions();
    let mut summaries = Vec::new();
    for region in regions {
        let Some((x1, y1, x2, y2)) = clamp_padded_rect(region.bounds, config.padding_px, w, h)
        else {
            continue;
        };
        match config.style {
            RedactionMaskStyle::Solid => apply_solid_mask(
                img,
                (x1, y1, x2, y2),
                config.fill_rgba,
                config.border_rgba,
                config.preserve_alpha,
            ),
            RedactionMaskStyle::Blur { radius } => {
                apply_box_blur_mask(img, (x1, y1, x2, y2), radius, config.preserve_alpha);
            }
        }
        summaries.push(RedactedRegionSummary {
            original_bounds: region.bounds,
            masked_bounds: Bounds {
                x: x1 as i32,
                y: y1 as i32,
                width: (x2 - x1) as i32,
                height: (y2 - y1) as i32,
            },
            category: region.category.clone(),
        });
    }
    ScreenshotRedactionReport {
        redacted_count: summaries.len(),
        regions: summaries,
        image_width: w,
        image_height: h,
    }
}

/// Encode an [`RgbaImage`] as PNG bytes with fast adaptive compression.
fn encode_rgba_png(img: &RgbaImage) -> VisionResult<Vec<u8>> {
    let (w, h) = img.dimensions();
    let mut out = Vec::with_capacity((w as usize).saturating_mul(h as usize).min(1024 * 1024));
    let enc = PngEncoder::new_with_quality(
        Cursor::new(&mut out),
        CompressionType::Fast,
        PngFilter::Adaptive,
    );
    enc.write_image(img.as_raw(), w, h, ColorType::Rgba8.into())?;
    Ok(out)
}

/// Redact arbitrary [`RedactionRegion`]s on PNG/JPEG/RGBA image bytes, returning PNG bytes
/// and a structured [`ScreenshotRedactionReport`].
///
/// Returns the original bytes untouched when `regions` or `image_bytes` is empty.
pub fn redact_png_regions(
    image_bytes: &[u8],
    regions: &[RedactionRegion],
    config: &ScreenshotRedactionConfig,
) -> VisionResult<(Vec<u8>, ScreenshotRedactionReport)> {
    if regions.is_empty() || image_bytes.is_empty() {
        return Ok((image_bytes.to_vec(), ScreenshotRedactionReport::default()));
    }
    let mut rgba = image::load_from_memory(image_bytes)?.to_rgba8();
    let report = redact_rgba_regions(&mut rgba, regions, config);
    if !report.has_redactions() {
        return Ok((image_bytes.to_vec(), report));
    }
    let out = encode_rgba_png(&rgba)?;
    Ok((out, report))
}

/// Convenience wrapper accepting raw [`Bounds`] slices with a [`ScreenshotRedactionConfig`].
pub fn redact_png_bounds(
    image_bytes: &[u8],
    bounds: &[Bounds],
    config: &ScreenshotRedactionConfig,
) -> VisionResult<(Vec<u8>, ScreenshotRedactionReport)> {
    let regions: Vec<RedactionRegion> = bounds.iter().copied().map(RedactionRegion::new).collect();
    redact_png_regions(image_bytes, &regions, config)
}

/// Android parity API: mask all `regions` on `png_bytes` with solid opaque privacy boxes
/// (plus 4px safety padding), preserving alpha and returning untouched bytes when empty.
pub fn mask_png_regions(png_bytes: &[u8], regions: &[Bounds]) -> VisionResult<Vec<u8>> {
    let config = ScreenshotRedactionConfig::default();
    let (out, _report) = redact_png_bounds(png_bytes, regions, &config)?;
    Ok(out)
}

/// Render a fail-closed solid dark opaque PNG frame (zero source screen pixels) for
/// Privacy Curtain surfaces.
pub fn render_privacy_curtain_png(width: u32, height: u32) -> VisionResult<Vec<u8>> {
    let w = width.clamp(16, 2048);
    let h = height.clamp(16, 2048);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([11, 13, 16, 255]));
    // Draw subtle centered shield frame lines (pure geometric pixels, no external font needed).
    let cx = w / 2;
    let cy = h / 2;
    let half = (w.min(h) / 8).clamp(8, 64);
    let border = Rgba([255, 196, 107, 255]);
    let x1 = cx.saturating_sub(half);
    let x2 = (cx + half).min(w - 1);
    let y1 = cy.saturating_sub(half);
    let y2 = (cy + half).min(h - 1);
    for x in x1..=x2 {
        img.put_pixel(x, y1, border);
        img.put_pixel(x, y2, border);
    }
    for y in y1..=y2 {
        img.put_pixel(x1, y, border);
        img.put_pixel(x2, y, border);
    }
    encode_rgba_png(&img)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgba_png(w: u32, h: u32, bg: [u8; 4]) -> Vec<u8> {
        let mut img = RgbaImage::from_pixel(w, h, Rgba(bg));
        // Paint a bright test marker inside (25..45, 25..35) with custom alpha 180.
        for y in 25..35.min(h) {
            for x in 25..45.min(w) {
                img.put_pixel(x, y, Rgba([255, 40, 40, 180]));
            }
        }
        encode_rgba_png(&img).unwrap()
    }

    #[test]
    fn solid_redaction_masks_bounds_preserves_alpha_and_reports_regions() {
        let png = make_rgba_png(100, 100, [240, 240, 240, 255]);
        let regions = vec![
            RedactionRegion::new(Bounds {
                x: 20,
                y: 20,
                width: 30,
                height: 20,
            })
            .with_category("CARD"),
        ];
        let cfg = ScreenshotRedactionConfig::default();
        let (masked, report) = redact_png_regions(&png, &regions, &cfg).unwrap();
        assert_eq!(report.redacted_count, 1);
        assert_eq!(report.image_width, 100);
        assert_eq!(report.image_height, 100);
        assert_eq!(report.regions[0].category.as_deref(), Some("CARD"));
        assert_eq!(
            report.regions[0].masked_bounds,
            Bounds {
                x: 16,
                y: 16,
                width: 38,
                height: 28,
            }
        );

        let decoded = image::load_from_memory(&masked).unwrap().to_rgba8();
        // Interior masked pixel preserves original alpha=180 while RGB becomes DEFAULT_PRIVACY_FILL_RGBA.
        assert_eq!(
            decoded.get_pixel(30, 30).0,
            [
                DEFAULT_PRIVACY_FILL_RGBA[0],
                DEFAULT_PRIVACY_FILL_RGBA[1],
                DEFAULT_PRIVACY_FILL_RGBA[2],
                180
            ]
        );
        // Border pixel at (16, 16) uses Cobalt accent with original background alpha=255.
        assert_eq!(decoded.get_pixel(16, 16).0, DEFAULT_PRIVACY_BORDER_RGBA);
        // Outside pixel untouched.
        assert_eq!(decoded.get_pixel(5, 5).0, [240, 240, 240, 255]);
    }

    #[test]
    fn blur_redaction_obscures_interior_and_preserves_alpha() {
        let png = make_rgba_png(100, 100, [240, 240, 240, 255]);
        let cfg = ScreenshotRedactionConfig {
            padding_px: 2,
            style: RedactionMaskStyle::Blur { radius: 8 },
            preserve_alpha: true,
            ..Default::default()
        };
        let (blurred, report) = redact_png_bounds(
            &png,
            &[Bounds {
                x: 20,
                y: 20,
                width: 30,
                height: 20,
            }],
            &cfg,
        )
        .unwrap();
        assert_eq!(report.redacted_count, 1);
        let decoded = image::load_from_memory(&blurred).unwrap().to_rgba8();
        let px = decoded.get_pixel(30, 30).0;
        // Original was [255, 40, 40, 180]; blurring blends with surrounding [240, 240, 240].
        assert!(
            px[1] > 80,
            "expected green channel blended by blur, got {px:?}"
        );
        assert_eq!(px[3], 180, "alpha must be preserved");
        assert_eq!(decoded.get_pixel(2, 2).0, [240, 240, 240, 255]);
    }

    #[test]
    fn mask_png_regions_handles_empty_and_out_of_bounds_safely() {
        let png = make_rgba_png(64, 64, [200, 200, 200, 255]);
        assert_eq!(mask_png_regions(&png, &[]).unwrap(), png);

        let masked = mask_png_regions(
            &png,
            &[
                Bounds {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 10,
                },
                Bounds {
                    x: -5,
                    y: -5,
                    width: 20,
                    height: 20,
                },
            ],
        )
        .unwrap();
        let decoded = image::load_from_memory(&masked).unwrap().to_rgba8();
        assert_eq!(
            decoded.get_pixel(5, 5).0[0..3],
            DEFAULT_PRIVACY_FILL_RGBA[0..3]
        );
        assert_eq!(decoded.get_pixel(50, 50).0, [200, 200, 200, 255]);
    }

    #[test]
    fn privacy_curtain_png_renders_valid_opaque_frame() {
        let png = render_privacy_curtain_png(120, 200).unwrap();
        let decoded = image::load_from_memory(&png).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), (120, 200));
        assert_eq!(decoded.get_pixel(0, 0).0, [11, 13, 16, 255]);
    }
}
