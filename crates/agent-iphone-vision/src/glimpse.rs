//! Native-resolution coarse-to-fine crop-and-zoom (**Glimpse**) pipeline.
//!
//! Crops around a target bounding box, point, or `@eN` element reference from the raw
//! pre-downscale screenshot, zooms by a configurable factor while strictly capping the
//! longest edge to `<= 1920px` (`MAX_MCP_INLINE_IMAGE_DIM`), computes exact reversible
//! crop-to-screen coordinate transform metadata, filters elements intersecting the crop,
//! and optionally overlays Adaptive SoM v2 badges on the magnified region.

use std::io::Cursor;

use image::{DynamicImage, GenericImageView, ImageFormat, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::budget::{
    MAX_RAW_SCREENSHOT_BYTES, ScreenshotBudgetConfig, ScreenshotFormat, enforce_image_budget,
    fit_dimensions_in_box,
};
use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, Point2i, UiElement};
use crate::som::{
    InlineImageBlock, MAX_MCP_INLINE_IMAGE_DIM, SomFilterMode, SomIndexStyle, SomRenderOptions,
    SomRenderReport, clamp_mcp_inline_max_dim, draw_som_markup_v2_rgba,
};

/// Default context padding around a glimpsed target in raw source pixels.
pub const DEFAULT_GLIMPSE_PADDING_PX: u32 = 48;
/// Default point-centered half-window radius in raw source pixels.
pub const DEFAULT_GLIMPSE_POINT_RADIUS_PX: u32 = 96;
/// Default magnification factor applied to the cropped region.
pub const DEFAULT_GLIMPSE_ZOOM: f32 = 2.0;
/// Maximum allowed zoom factor to prevent excessive upscaling artifacts.
pub const MAX_GLIMPSE_ZOOM: f32 = 4.0;
/// Default longest-edge ceiling for Glimpse outputs (hard-capped to `1920px`).
pub const DEFAULT_GLIMPSE_MAX_DIM: u32 = 1280;
/// Hard ceiling matching MCP inline image constraints (`<= 1920px`).
pub const MAX_GLIMPSE_DIM: u32 = MAX_MCP_INLINE_IMAGE_DIM;

/// Target specification for a Glimpse crop-and-zoom request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GlimpseTarget {
    /// Explicit rectangular region in raw source pixels.
    Bounds { bounds: Bounds },
    /// Point-centered window `(x, y)` with half-size `radius_px` in raw source pixels.
    Point {
        x: i32,
        y: i32,
        #[serde(default = "default_point_radius")]
        radius_px: u32,
    },
    /// Element reference (e.g. `@e12`, `e12`, or `12`) resolved against known elements.
    Ref { ref_id: String },
}

fn default_point_radius() -> u32 {
    DEFAULT_GLIMPSE_POINT_RADIUS_PX
}

/// Configuration for [`crop_and_zoom_glimpse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseSpec {
    pub target: GlimpseTarget,
    #[serde(default = "default_padding_px")]
    pub padding_px: u32,
    #[serde(default = "default_zoom")]
    pub zoom: f32,
    #[serde(default = "default_max_dim")]
    pub max_dim: u32,
    #[serde(default = "default_image_format")]
    pub image_format: String,
    #[serde(default = "default_jpeg_quality")]
    pub jpeg_quality: u8,
    #[serde(default)]
    pub draw_som: bool,
    #[serde(default)]
    pub interactive_only_som: bool,
    /// Coordinate space metadata reported in [`GlimpseTransform`] (`"pixel"` or `"point"`).
    #[serde(default = "default_coord_space")]
    pub coord_space: String,
    /// Display scale factor (`pixels / points`, e.g. `3.0` on iPhone Pro). Used when converting
    /// crop coordinates to `"point"` space.
    #[serde(default = "default_screen_scale")]
    pub screen_scale: f64,
}

fn default_padding_px() -> u32 {
    DEFAULT_GLIMPSE_PADDING_PX
}
fn default_zoom() -> f32 {
    DEFAULT_GLIMPSE_ZOOM
}
fn default_max_dim() -> u32 {
    DEFAULT_GLIMPSE_MAX_DIM
}
fn default_image_format() -> String {
    "png".to_string()
}
fn default_jpeg_quality() -> u8 {
    86
}
fn default_coord_space() -> String {
    "pixel".to_string()
}
fn default_screen_scale() -> f64 {
    1.0
}

impl GlimpseSpec {
    pub fn for_bounds(bounds: Bounds) -> Self {
        Self {
            target: GlimpseTarget::Bounds { bounds },
            padding_px: DEFAULT_GLIMPSE_PADDING_PX,
            zoom: DEFAULT_GLIMPSE_ZOOM,
            max_dim: DEFAULT_GLIMPSE_MAX_DIM,
            image_format: "png".to_string(),
            jpeg_quality: 86,
            draw_som: false,
            interactive_only_som: false,
            coord_space: "pixel".to_string(),
            screen_scale: 1.0,
        }
    }

    pub fn for_point(x: i32, y: i32, radius_px: u32) -> Self {
        Self {
            target: GlimpseTarget::Point {
                x,
                y,
                radius_px: radius_px.max(8),
            },
            ..Self::for_bounds(Bounds {
                x,
                y,
                width: 1,
                height: 1,
            })
        }
    }

    pub fn for_ref(ref_id: impl Into<String>) -> Self {
        Self {
            target: GlimpseTarget::Ref {
                ref_id: ref_id.into(),
            },
            ..Self::for_bounds(Bounds {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            })
        }
    }
}

/// Exact reversible mapping between zoomed Glimpse crop coordinates and full-screen coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlimpseTransform {
    /// Crop left offset in raw full-screen source pixels.
    pub origin_x: u32,
    /// Crop top offset in raw full-screen source pixels.
    pub origin_y: u32,
    /// Unscaled crop width in raw source pixels.
    pub crop_width: u32,
    /// Unscaled crop height in raw source pixels.
    pub crop_height: u32,
    /// Output zoomed image width in pixels (`<= 1920`).
    pub output_width: u32,
    /// Output zoomed image height in pixels (`<= 1920`).
    pub output_height: u32,
    /// Effective zoom scale (`output_width / crop_width`).
    pub scale: f64,
    /// Vertical effective scale (`output_height / crop_height`, matches `scale` within rounding).
    pub scale_y: f64,
    /// Full-screen source image width in pixels.
    pub source_width: u32,
    /// Full-screen source image height in pixels.
    pub source_height: u32,
    /// Coordinate space reported to callers (`"pixel"` or `"point"`).
    pub coord_space: String,
    /// Display pixel-to-point density factor (`>= 1.0`).
    pub screen_scale: f64,
}

impl GlimpseTransform {
    /// Convert a point `(cx, cy)` inside the zoomed Glimpse image back to full-screen source pixels.
    pub fn crop_to_screen_px(&self, cx: f64, cy: f64) -> (f64, f64) {
        let sx = if self.scale > 0.0 {
            f64::from(self.origin_x) + cx / self.scale
        } else {
            f64::from(self.origin_x)
        };
        let sy = if self.scale_y > 0.0 {
            f64::from(self.origin_y) + cy / self.scale_y
        } else {
            f64::from(self.origin_y)
        };
        (
            sx.clamp(0.0, f64::from(self.source_width.saturating_sub(1))),
            sy.clamp(0.0, f64::from(self.source_height.saturating_sub(1))),
        )
    }

    /// Convert a point `(cx, cy)` inside the zoomed Glimpse image to the configured `coord_space`
    /// (`"pixel"` or `"point"`).
    pub fn crop_to_screen_coords(&self, cx: f64, cy: f64) -> (f64, f64) {
        let (px, py) = self.crop_to_screen_px(cx, cy);
        if self.coord_space.eq_ignore_ascii_case("point") && self.screen_scale > 0.0 {
            (px / self.screen_scale, py / self.screen_scale)
        } else {
            (px, py)
        }
    }

    /// Map a full-screen source pixel `(sx, sy)` into zoomed Glimpse image pixel coordinates.
    pub fn screen_px_to_crop(&self, sx: f64, sy: f64) -> (f64, f64) {
        (
            (sx - f64::from(self.origin_x)) * self.scale,
            (sy - f64::from(self.origin_y)) * self.scale_y,
        )
    }

    /// Map a full-screen pixel [`Bounds`] into zoomed Glimpse crop pixel coordinates, clipped to
    /// the output canvas. Returns `None` if the box does not intersect the crop.
    pub fn project_bounds_to_crop(&self, bounds: Bounds) -> Option<Bounds> {
        let ox = self.origin_x as i32;
        let oy = self.origin_y as i32;
        let cx2 = ox.saturating_add(self.crop_width as i32);
        let cy2 = oy.saturating_add(self.crop_height as i32);

        let ix1 = bounds.x.max(ox);
        let iy1 = bounds.y.max(oy);
        let ix2 = bounds.x.saturating_add(bounds.width).min(cx2);
        let iy2 = bounds.y.saturating_add(bounds.height).min(cy2);
        if ix2 <= ix1 || iy2 <= iy1 {
            return None;
        }
        let lx1 = (f64::from(ix1 - ox) * self.scale).floor() as i32;
        let ly1 = (f64::from(iy1 - oy) * self.scale_y).floor() as i32;
        let lx2 = (f64::from(ix2 - ox) * self.scale).ceil() as i32;
        let ly2 = (f64::from(iy2 - oy) * self.scale_y).ceil() as i32;
        let out_w = self.output_width as i32;
        let out_h = self.output_height as i32;
        let x = lx1.clamp(0, out_w.saturating_sub(1));
        let y = ly1.clamp(0, out_h.saturating_sub(1));
        let w = (lx2.min(out_w) - x).max(1);
        let h = (ly2.min(out_h) - y).max(1);
        Some(Bounds {
            x,
            y,
            width: w,
            height: h,
        })
    }

    /// Zoom-consistency confidence error (`0.0` at exact crop center, `~1.0` at corners),
    /// matching the zero-cost zoom-consistency routing signal from R09.
    pub fn zoom_consistency_error(&self, crop_x: f64, crop_y: f64) -> f64 {
        let half_w = (f64::from(self.output_width) * 0.5).max(1.0);
        let half_h = (f64::from(self.output_height) * 0.5).max(1.0);
        let dx = (crop_x - half_w) / half_w;
        let dy = (crop_y - half_h) / half_h;
        ((dx * dx + dy * dy).sqrt() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
    }
}

/// Output of a native-resolution Glimpse crop-and-zoom operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlimpseResult {
    /// Raw encoded PNG or JPEG bytes of the zoomed crop (`<= 1920px`).
    #[serde(skip)]
    pub image_bytes: Vec<u8>,
    pub mime_type: String,
    pub inline_image: InlineImageBlock,
    pub transform: GlimpseTransform,
    /// Elements from the source observation intersecting the crop (full-screen coordinates preserved).
    pub elements: Vec<UiElement>,
    /// Intersecting elements projected into zoomed crop pixel coordinates.
    pub local_elements: Vec<UiElement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub som_report: Option<SomRenderReport>,
}

fn normalize_ref_token(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("@e") || trimmed.starts_with("@E") {
        format!("@e{}", &trimmed[2..])
    } else if let Some(rest) = trimmed
        .strip_prefix('e')
        .or_else(|| trimmed.strip_prefix('E'))
        && rest.chars().all(|c| c.is_ascii_digit())
        && !rest.is_empty()
    {
        format!("@e{rest}")
    } else if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
        format!("@e{trimmed}")
    } else {
        trimmed.to_string()
    }
}

/// Resolve a [`GlimpseTarget`] + padding into a clamped raw-pixel `[x, y, width, height]` crop box.
pub fn resolve_glimpse_crop_rect(
    img_w: u32,
    img_h: u32,
    target: &GlimpseTarget,
    elements: &[UiElement],
    padding_px: u32,
) -> VisionResult<([u32; 4], Option<String>)> {
    if img_w == 0 || img_h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions for glimpse: {img_w}x{img_h}"
        )));
    }
    let pad = padding_px as i64;
    let (raw_x1, raw_y1, raw_x2, raw_y2, resolved_ref) = match target {
        GlimpseTarget::Bounds { bounds } => {
            if bounds.width <= 0 || bounds.height <= 0 {
                return Err(VisionError::InvalidParams(format!(
                    "Glimpse bounds must have positive width and height, got {}x{}",
                    bounds.width, bounds.height
                )));
            }
            (
                i64::from(bounds.x) - pad,
                i64::from(bounds.y) - pad,
                i64::from(bounds.x) + i64::from(bounds.width) + pad,
                i64::from(bounds.y) + i64::from(bounds.height) + pad,
                None,
            )
        }
        GlimpseTarget::Point { x, y, radius_px } => {
            let r = i64::from((*radius_px).max(8)) + pad;
            (
                i64::from(*x) - r,
                i64::from(*y) - r,
                i64::from(*x) + r,
                i64::from(*y) + r,
                None,
            )
        }
        GlimpseTarget::Ref { ref_id } => {
            let canonical = normalize_ref_token(ref_id);
            let el = elements
                .iter()
                .find(|e| {
                    e.ref_id.eq_ignore_ascii_case(&canonical)
                        || e.ref_id.eq_ignore_ascii_case(ref_id.trim())
                })
                .ok_or_else(|| {
                    VisionError::InvalidParams(format!(
                        "Glimpse target element ref {ref_id:?} not found in current observation ({} elements)",
                        elements.len()
                    ))
                })?;
            let b = el.bounds;
            (
                i64::from(b.x) - pad,
                i64::from(b.y) - pad,
                i64::from(b.x) + i64::from(b.width) + pad,
                i64::from(b.y) + i64::from(b.height) + pad,
                Some(el.ref_id.clone()),
            )
        }
    };

    let max_x = i64::from(img_w);
    let max_y = i64::from(img_h);
    let x1 = raw_x1.clamp(0, max_x.saturating_sub(1));
    let y1 = raw_y1.clamp(0, max_y.saturating_sub(1));
    let x2 = raw_x2.clamp(x1 + 1, max_x);
    let y2 = raw_y2.clamp(y1 + 1, max_y);
    Ok((
        [x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32],
        resolved_ref,
    ))
}

/// Perform a native-resolution Glimpse crop-and-zoom directly on an in-memory [`DynamicImage`].
pub fn crop_and_zoom_glimpse_image(
    img: &DynamicImage,
    elements: &[UiElement],
    spec: &GlimpseSpec,
) -> VisionResult<GlimpseResult> {
    let (src_w, src_h) = img.dimensions();
    let ([origin_x, origin_y, crop_w, crop_h], resolved_ref) =
        resolve_glimpse_crop_rect(src_w, src_h, &spec.target, elements, spec.padding_px)?;

    let cropped = img.crop_imm(origin_x, origin_y, crop_w, crop_h);
    let clamped_zoom = if spec.zoom.is_finite() {
        spec.zoom.clamp(1.0, MAX_GLIMPSE_ZOOM)
    } else {
        DEFAULT_GLIMPSE_ZOOM
    };
    let effective_max_dim = clamp_mcp_inline_max_dim(Some(spec.max_dim), DEFAULT_GLIMPSE_MAX_DIM);

    let desired_w = ((crop_w as f32) * clamped_zoom).round().max(1.0) as u32;
    let desired_h = ((crop_h as f32) * clamped_zoom).round().max(1.0) as u32;
    let (out_w, out_h) = if desired_w.max(desired_h) > effective_max_dim {
        fit_dimensions_in_box(desired_w, desired_h, effective_max_dim)
    } else {
        (desired_w, desired_h)
    };

    let mut zoomed = if (out_w, out_h) != (crop_w, crop_h) {
        cropped.resize_exact(out_w, out_h, FilterType::Lanczos3)
    } else {
        cropped
    };

    let scale = f64::from(out_w) / f64::from(crop_w.max(1));
    let scale_y = f64::from(out_h) / f64::from(crop_h.max(1));
    let coord_space = if spec.coord_space.eq_ignore_ascii_case("point") {
        "point".to_string()
    } else {
        "pixel".to_string()
    };
    let screen_scale = if spec.screen_scale.is_finite() && spec.screen_scale > 0.0 {
        spec.screen_scale
    } else {
        1.0
    };

    let transform = GlimpseTransform {
        origin_x,
        origin_y,
        crop_width: crop_w,
        crop_height: crop_h,
        output_width: out_w,
        output_height: out_h,
        scale,
        scale_y,
        source_width: src_w,
        source_height: src_h,
        coord_space,
        screen_scale,
    };

    let mut intersecting_elements = Vec::new();
    let mut local_elements = Vec::new();
    for el in elements {
        if let Some(local_bounds) = transform.project_bounds_to_crop(el.bounds) {
            intersecting_elements.push(el.clone());
            let mut local_el = el.clone();
            let (cx, cy) = local_bounds.center();
            local_el.bounds = local_bounds;
            local_el.center = Point2i { x: cx, y: cy };
            local_elements.push(local_el);
        }
    }

    let som_report = if spec.draw_som && !local_elements.is_empty() {
        let mut rgba = zoomed.to_rgba8();
        let som_opts = SomRenderOptions {
            index_style: SomIndexStyle::Compact,
            filter_mode: if spec.interactive_only_som {
                SomFilterMode::InteractiveOnly
            } else {
                SomFilterMode::All
            },
            compact_badges: true,
            contrast_halo: true,
            focus_refs: Vec::new(),
        };
        let report = draw_som_markup_v2_rgba(&mut rgba, &local_elements, &som_opts);
        zoomed = DynamicImage::ImageRgba8(rgba);
        Some(report)
    } else {
        None
    };

    let preferred_format = match spec.image_format.trim().to_ascii_lowercase().as_str() {
        "jpeg" | "jpg" | "image/jpeg" => ScreenshotFormat::Jpeg,
        "" | "png" | "image/png" => ScreenshotFormat::Png,
        other => {
            return Err(VisionError::InvalidParams(format!(
                "Unsupported glimpse image_format {other:?}; expected 'png' or 'jpeg'"
            )));
        }
    };

    let cfg = ScreenshotBudgetConfig {
        max_bytes: MAX_RAW_SCREENSHOT_BYTES,
        max_dim: MAX_GLIMPSE_DIM,
        preferred_format,
        initial_jpeg_quality: spec.jpeg_quality.clamp(1, 100),
        fast_filter: false,
    };
    let encoded = enforce_image_budget(&zoomed, &cfg)?;
    let inline_image = encoded.to_inline_image_block();
    let image_bytes = if encoded.bytes.is_empty() {
        let mut cur = Cursor::new(Vec::new());
        zoomed.to_rgb8().write_to(&mut cur, ImageFormat::Png)?;
        cur.into_inner()
    } else {
        encoded.bytes
    };

    Ok(GlimpseResult {
        image_bytes,
        mime_type: encoded.mime_type,
        inline_image,
        transform,
        elements: intersecting_elements,
        local_elements,
        resolved_ref,
        som_report,
    })
}

/// Decode raw screenshot bytes and perform a native-resolution Glimpse crop-and-zoom.
pub fn crop_and_zoom_glimpse(
    raw_image_bytes: &[u8],
    elements: &[UiElement],
    spec: &GlimpseSpec,
) -> VisionResult<GlimpseResult> {
    let img = image::load_from_memory(raw_image_bytes)?;
    crop_and_zoom_glimpse_image(&img, elements, spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn make_test_png(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbImage::from_pixel(w, h, Rgb([235, 238, 245]));
        for y in 200..260 {
            for x in 100..220 {
                if x < w && y < h {
                    img.put_pixel(x, y, Rgb([42, 110, 240]));
                }
            }
        }
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    #[test]
    fn glimpse_by_ref_crops_zooms_and_roundtrips_coordinates() {
        let png = make_test_png(1179, 2556);
        let elements = vec![
            UiElement::new(
                "@e1",
                "Settings",
                Bounds {
                    x: 100,
                    y: 200,
                    width: 120,
                    height: 60,
                },
                "button",
                Some(99.0),
                "ax",
            ),
            UiElement::new(
                "@e2",
                "Far Bottom",
                Bounds {
                    x: 900,
                    y: 2200,
                    width: 180,
                    height: 60,
                },
                "button",
                Some(99.0),
                "ax",
            ),
        ];

        let mut spec = GlimpseSpec::for_ref("@e1");
        spec.padding_px = 40;
        spec.zoom = 2.0;
        spec.draw_som = true;
        spec.coord_space = "point".to_string();
        spec.screen_scale = 3.0;

        let res = crop_and_zoom_glimpse(&png, &elements, &spec).unwrap();
        assert_eq!(res.resolved_ref.as_deref(), Some("@e1"));
        assert_eq!(res.transform.origin_x, 60);
        assert_eq!(res.transform.origin_y, 160);
        assert_eq!(res.transform.crop_width, 200);
        assert_eq!(res.transform.crop_height, 140);
        assert_eq!(res.transform.output_width, 400);
        assert_eq!(res.transform.output_height, 280);
        assert!((res.transform.scale - 2.0).abs() < 1e-6);
        assert_eq!(res.elements.len(), 1);
        assert_eq!(res.elements[0].ref_id, "@e1");
        assert_eq!(res.local_elements.len(), 1);
        assert_eq!(res.local_elements[0].bounds.x, 80);
        assert_eq!(res.local_elements[0].bounds.y, 80);
        assert_eq!(res.local_elements[0].bounds.width, 240);
        assert_eq!(res.local_elements[0].bounds.height, 120);
        assert!(res.som_report.is_some());

        // Exact crop-to-screen pixel & point round-trip
        let (sx, sy) = res.transform.crop_to_screen_px(200.0, 140.0);
        assert!((sx - 160.0).abs() < 1e-6);
        assert!((sy - 230.0).abs() < 1e-6);
        let (pt_x, pt_y) = res.transform.crop_to_screen_coords(200.0, 140.0);
        assert!((pt_x - 160.0 / 3.0).abs() < 1e-6);
        assert!((pt_y - 230.0 / 3.0).abs() < 1e-6);
        assert!(res.transform.zoom_consistency_error(200.0, 140.0) < 1e-6);
    }

    #[test]
    fn glimpse_enforces_1920px_hard_ceiling_and_jpeg_output() {
        let png = make_test_png(1200, 2400);
        let mut spec = GlimpseSpec::for_bounds(Bounds {
            x: 100,
            y: 100,
            width: 800,
            height: 1000,
        });
        spec.zoom = 4.0;
        spec.max_dim = 4096;
        spec.image_format = "jpeg".to_string();

        let res = crop_and_zoom_glimpse(&png, &[], &spec).unwrap();
        assert_eq!(res.mime_type, "image/jpeg");
        assert!(res.transform.output_width.max(res.transform.output_height) <= MAX_GLIMPSE_DIM);
        let decoded = image::load_from_memory(&res.image_bytes).unwrap();
        assert!(decoded.width().max(decoded.height()) <= MAX_GLIMPSE_DIM);
    }

    #[test]
    fn glimpse_rejects_unknown_ref_and_zero_bounds() {
        let png = make_test_png(390, 844);
        assert!(crop_and_zoom_glimpse(&png, &[], &GlimpseSpec::for_ref("@e99")).is_err());
        assert!(
            crop_and_zoom_glimpse(
                &png,
                &[],
                &GlimpseSpec::for_bounds(Bounds {
                    x: 10,
                    y: 10,
                    width: 0,
                    height: 20,
                })
            )
            .is_err()
        );
    }
}
