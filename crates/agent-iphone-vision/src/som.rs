//! Pure-Rust `#3A5CFF` Electric Cobalt Set-of-Mark (`0001..00NN`) renderer,
//! pixel coordinate grid overlay, and compact MCP inline JPEG/PNG encoder.

use std::io::Cursor;
use std::sync::OnceLock;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use base64::Engine;
use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::budget::{
    MAX_RAW_SCREENSHOT_BYTES, ScreenshotBudgetConfig, ScreenshotFormat, enforce_image_budget,
    fit_dimensions_in_box,
};
use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, UiElement, is_interactive_ui_role};

/// Editorial Cobalt Set-of-Mark palette (`#3A5CFF`).
pub const SOM_COBALT: Rgba<u8> = Rgba([58, 92, 255, 255]);
pub const SOM_COBALT_LINE: Rgba<u8> = Rgba([58, 92, 255, 238]);
pub const SOM_SWITCH_ON: Rgba<u8> = Rgba([16, 138, 72, 255]);
pub const SOM_SWITCH_OFF: Rgba<u8> = Rgba([71, 85, 105, 255]);
pub const SOM_WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);
pub const SOM_HALO_DARK: Rgba<u8> = Rgba([15, 23, 42, 220]);
pub const SOM_HALO_LIGHT: Rgba<u8> = Rgba([255, 255, 255, 220]);

/// Badge numbering format for Set-of-Mark overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomIndexStyle {
    /// Legacy 4-digit zero-padded tags (`0001..00NN`).
    #[default]
    ZeroPadded4,
    /// Adaptive SoM v2 compact numeric tags (`1..N`), cutting badge area by 55-75%.
    Compact,
}

/// Element filtering policy for Set-of-Mark overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomFilterMode {
    /// Mark all provided elements (legacy default).
    #[default]
    All,
    /// Mark only interactive controls/icons/inputs (reducing visual clutter on dense screens).
    InteractiveOnly,
}

/// Configuration for Adaptive SoM v2 rendering ([`draw_som_markup_v2_rgba`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SomRenderOptions {
    #[serde(default)]
    pub index_style: SomIndexStyle,
    #[serde(default)]
    pub filter_mode: SomFilterMode,
    /// When `true`, render compact numeric badges (`1` or `1 ON`) without verbose `LABEL·ROLE` text.
    #[serde(default)]
    pub compact_badges: bool,
    /// When `true`, draw a 1px adaptive high-contrast halo around Cobalt outlines and badges.
    #[serde(default)]
    pub contrast_halo: bool,
    /// Optional explicit whitelist of `@eN` refs to render (empty = render all matching filter).
    #[serde(default)]
    pub focus_refs: Vec<String>,
}

impl Default for SomRenderOptions {
    fn default() -> Self {
        Self {
            index_style: SomIndexStyle::ZeroPadded4,
            filter_mode: SomFilterMode::All,
            compact_badges: false,
            contrast_halo: false,
            focus_refs: Vec::new(),
        }
    }
}

impl SomRenderOptions {
    /// Adaptive SoM v2 preset: compact `1..N` tags, interactive-only filtering, and adaptive halo.
    pub fn adaptive_v2_interactive() -> Self {
        Self {
            index_style: SomIndexStyle::Compact,
            filter_mode: SomFilterMode::InteractiveOnly,
            compact_badges: true,
            contrast_halo: true,
            focus_refs: Vec::new(),
        }
    }
}

/// Placement and occlusion diagnostics for a single rendered SoM badge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SomBadgePlacement {
    pub ref_id: String,
    pub badge_text: String,
    pub badge_bounds: Bounds,
    pub element_bounds: Bounds,
    /// `true` when the chosen badge placement overlapped `>= 20%` of another element's bounding box.
    pub covers_other: bool,
    /// `true` when the badge overlapped a previously placed badge under total-collision fallback.
    pub overlapped_badge: bool,
}

/// Aggregate render diagnostics returned by Adaptive SoM v2.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SomRenderReport {
    pub drawn_count: usize,
    pub skipped_count: usize,
    pub occluding_badge_count: usize,
    pub placements: Vec<SomBadgePlacement>,
}

pub const DEFAULT_INLINE_IMAGE_FORMAT: &str = "jpeg";
pub const DEFAULT_INLINE_IMAGE_MAX_DIM: u32 = 1024;
/// Hard ceiling on the longest edge (in pixels) of MCP inline image responses (`B-P0-4`).
pub const MAX_MCP_INLINE_IMAGE_DIM: u32 = 1920;
pub const DEFAULT_INLINE_IMAGE_QUALITY: u8 = 82;

/// Clamp any caller-requested `max_dim` to the strict `<= 1920px` MCP inline image ceiling.
pub fn clamp_mcp_inline_max_dim(max_dim: Option<u32>, default_dim: u32) -> u32 {
    let raw = match max_dim {
        Some(0) | None => default_dim,
        Some(v) => v,
    };
    raw.min(MAX_MCP_INLINE_IMAGE_DIM)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineImageBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub data: String,
    #[serde(rename = "mimeType")]
    pub mime_type: String,
}

fn alpha_blend_pixel(img: &mut RgbaImage, x: i32, y: i32, color: Rgba<u8>) {
    if x < 0 || y < 0 {
        return;
    }
    let (ux, uy) = (x as u32, y as u32);
    if ux >= img.width() || uy >= img.height() {
        return;
    }
    let a = f32::from(color[3]) / 255.0;
    if a <= 0.0 {
        return;
    }
    let dst = img.get_pixel_mut(ux, uy);
    if a >= 0.999 {
        *dst = Rgba([color[0], color[1], color[2], 255]);
        return;
    }
    let inv = 1.0 - a;
    dst[0] = (f32::from(color[0]) * a + f32::from(dst[0]) * inv).round() as u8;
    dst[1] = (f32::from(color[1]) * a + f32::from(dst[1]) * inv).round() as u8;
    dst[2] = (f32::from(color[2]) * a + f32::from(dst[2]) * inv).round() as u8;
    dst[3] = 255;
}

fn fill_rect(img: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgba<u8>) {
    let min_x = x0.max(0);
    let min_y = y0.max(0);
    let max_x = x1.min(img.width() as i32 - 1);
    let max_y = y1.min(img.height() as i32 - 1);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            alpha_blend_pixel(img, x, y, color);
        }
    }
}

fn stroke_rect(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    width: i32,
    color: Rgba<u8>,
) {
    let w = width.max(1);
    fill_rect(img, x0, y0, x1, y0 + w - 1, color);
    fill_rect(img, x0, y1 - w + 1, x1, y1, color);
    fill_rect(img, x0, y0, x0 + w - 1, y1, color);
    fill_rect(img, x1 - w + 1, y0, x1, y1, color);
}

fn load_ttc_face_covering(bytes: &[u8], probe: Option<char>) -> Option<FontVec> {
    if let Some(ch) = probe {
        for idx in 0..8u32 {
            if let Ok(font) = FontVec::try_from_vec_and_index(bytes.to_vec(), idx) {
                if font.glyph_id(ch).0 != 0 {
                    return Some(font);
                }
            } else {
                break;
            }
        }
    }
    FontVec::try_from_vec(bytes.to_vec()).ok()
}

fn load_system_font(candidates: &[&str], probe: Option<char>) -> Option<FontVec> {
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path)
            && let Some(font) = load_ttc_face_covering(&bytes, probe)
        {
            return Some(font);
        }
    }
    None
}

pub(crate) fn load_som_fonts() -> &'static (Option<FontVec>, Option<FontVec>) {
    static SOM_FONTS: OnceLock<(Option<FontVec>, Option<FontVec>)> = OnceLock::new();
    SOM_FONTS.get_or_init(|| {
        let mono = load_system_font(
            &[
                "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf",
                "/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf",
                "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/System/Library/Fonts/SFNSMono.ttf",
                "/System/Library/Fonts/Monaco.ttf",
                "C:/Windows/Fonts/consola.ttf",
            ],
            Some('0'),
        );
        let ko = load_system_font(
            &[
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                "/System/Library/Fonts/AppleSDGothicNeo.ttc",
                "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
                "C:/Windows/Fonts/malgun.ttf",
            ],
            Some('가'),
        );
        (mono, ko)
    })
}

fn pick_font_for_char<'a>(
    ch: char,
    mono: Option<&'a FontVec>,
    ko: Option<&'a FontVec>,
) -> Option<&'a FontVec> {
    let (primary, secondary) = if ch.is_ascii() {
        (mono, ko)
    } else {
        (ko, mono)
    };
    if let Some(f) = primary
        && f.glyph_id(ch).0 != 0
    {
        return Some(f);
    }
    if let Some(f) = secondary
        && f.glyph_id(ch).0 != 0
    {
        return Some(f);
    }
    None
}

/// Compact built-in 5x7 ASCII bitmap glyph rows for deterministic zero-font fallback.
fn builtin_glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' | '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
        ' ' => [0x00; 7],
        _ => [0x00, 0x0E, 0x0E, 0x0E, 0x0E, 0x00, 0x00],
    }
}

pub(crate) fn measure_text(
    text: &str,
    font_size: f32,
    mono: Option<&FontVec>,
    ko: Option<&FontVec>,
) -> (i32, i32) {
    let px_scale = (font_size / 8.0).round().max(1.0) as i32;
    if mono.is_none() && ko.is_none() {
        let w = (text.chars().count() as i32) * (6 * px_scale);
        let h = 7 * px_scale;
        return (w.max(1), h.max(7));
    }
    let scale = PxScale::from(font_size);
    let mut total_w = 0.0f32;
    let mut max_ascent = font_size * 0.8;
    let mut min_descent = -(font_size * 0.2);
    for ch in text.chars() {
        if let Some(f) = pick_font_for_char(ch, mono, ko) {
            let sf = f.as_scaled(scale);
            let gid = sf.glyph_id(ch);
            total_w += sf.h_advance(gid);
            max_ascent = max_ascent.max(sf.ascent());
            min_descent = min_descent.min(sf.descent());
        } else {
            total_w += (6 * px_scale) as f32;
        }
    }
    let total_h = (max_ascent - min_descent).max(font_size);
    (
        (total_w.ceil() as i32).max(1),
        (total_h.ceil() as i32).max(7),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    text: &str,
    font_size: f32,
    color: Rgba<u8>,
    mono: Option<&FontVec>,
    ko: Option<&FontVec>,
) {
    let px_scale = (font_size / 8.0).round().max(1.0) as i32;
    if mono.is_none() && ko.is_none() {
        let mut cursor_x = x0;
        for ch in text.chars() {
            let rows = builtin_glyph_5x7(ch);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 == 1 {
                        let gx = cursor_x + rx * px_scale;
                        let gy = y0 + (ry as i32) * px_scale;
                        fill_rect(img, gx, gy, gx + px_scale - 1, gy + px_scale - 1, color);
                    }
                }
            }
            cursor_x += 6 * px_scale;
        }
        return;
    }

    let scale = PxScale::from(font_size);
    let mut shared_ascent = font_size * 0.8;
    for ch in text.chars() {
        if let Some(f) = pick_font_for_char(ch, mono, ko) {
            shared_ascent = shared_ascent.max(f.as_scaled(scale).ascent());
        }
    }
    let baseline_y = y0 as f32 + shared_ascent;
    let mut cursor_x = x0 as f32;
    for ch in text.chars() {
        if let Some(f) = pick_font_for_char(ch, mono, ko) {
            let sf = f.as_scaled(scale);
            let gid = sf.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outlined) = f.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let a = (f32::from(color[3]) * cov).round().clamp(0.0, 255.0) as u8;
                    if a > 0 {
                        alpha_blend_pixel(
                            img,
                            bb.min.x.floor() as i32 + gx as i32,
                            bb.min.y.floor() as i32 + gy as i32,
                            Rgba([color[0], color[1], color[2], a]),
                        );
                    }
                });
            }
            cursor_x += sf.h_advance(gid);
        } else {
            let rows = builtin_glyph_5x7(ch);
            let bx = cursor_x.round() as i32;
            let by = (baseline_y - (7 * px_scale) as f32).round().max(y0 as f32) as i32;
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 == 1 {
                        let gx = bx + rx * px_scale;
                        let gy = by + (ry as i32) * px_scale;
                        fill_rect(img, gx, gy, gx + px_scale - 1, gy + px_scale - 1, color);
                    }
                }
            }
            cursor_x += (6 * px_scale) as f32;
        }
    }
}

fn role_badge_suffix(role: &str) -> &'static str {
    match role.trim().to_ascii_lowercase().as_str() {
        "button" | "버튼" => "BTN",
        "tab" | "탭" => "TAB",
        "header" | "머리말" => "HDR",
        "toggle" | "switch" | "토글" => "TOGGLE",
        "slider" | "조절 가능" => "SLIDER",
        "input" | "text_field" | "텍스트 필드" => "INPUT",
        "search" | "search_field" | "검색 필드" => "SEARCH",
        _ => "",
    }
}

/// Overlay `#3A5CFF` Electric Cobalt Set-of-Mark bounding boxes and `0001..00NN` badges
/// in-place on an already-decoded [`RgbaImage`] (zero PNG decode/re-encode roundtrip).
pub fn draw_som_markup_rgba(canvas: &mut RgbaImage, elements: &[UiElement]) {
    let _ = draw_som_markup_v2_rgba(canvas, elements, &SomRenderOptions::default());
}

fn estimate_box_halo_color(canvas: &RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32) -> Rgba<u8> {
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;
    let samples = [
        (x0.clamp(0, w - 1), y0.clamp(0, h - 1)),
        (x1.clamp(0, w - 1), y0.clamp(0, h - 1)),
        (x0.clamp(0, w - 1), y1.clamp(0, h - 1)),
        (x1.clamp(0, w - 1), y1.clamp(0, h - 1)),
    ];
    let mut sum_luma = 0.0f32;
    for &(sx, sy) in &samples {
        let p = canvas.get_pixel(sx as u32, sy as u32);
        sum_luma += 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
    }
    if sum_luma / (samples.len() as f32) < 135.0 {
        SOM_HALO_LIGHT
    } else {
        SOM_HALO_DARK
    }
}

fn rect_inter_area(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> i64 {
    let ix = (a.2.min(b.2) - a.0.max(b.0)).max(0);
    let iy = (a.3.min(b.3) - a.1.max(b.1)).max(0);
    i64::from(ix) * i64::from(iy)
}

fn overlaps_own_interior(cand: (i32, i32, i32, i32), own: (i32, i32, i32, i32)) -> f64 {
    let own_area = i64::from((own.2 - own.0).max(1)) * i64::from((own.3 - own.1).max(1));
    rect_inter_area(cand, own) as f64 / own_area as f64
}

/// Adaptive SoM v2 renderer supporting compact `1..N` indexing, `InteractiveOnly` filtering,
/// `covers_other` occlusion reporting, optional 1px adaptive contrast halos, and `focus_refs`.
pub fn draw_som_markup_v2_rgba(
    canvas: &mut RgbaImage,
    elements: &[UiElement],
    opts: &SomRenderOptions,
) -> SomRenderReport {
    let (width, height) = (canvas.width() as i32, canvas.height() as i32);
    if width <= 0 || height <= 0 {
        return SomRenderReport::default();
    }

    let scale_f = (width.max(height) as f32 / 1360.0).clamp(0.75, 2.5);
    let font_size = (12.0 * scale_f).round().max(10.0);
    let line_w = (1.35 * scale_f).round().max(1.0) as i32;
    let pad_box = (3.0 * scale_f).round().max(2.0) as i32;
    let pad_x = (6.0 * scale_f).round().max(4.0) as i32;
    let pad_y = (3.0 * scale_f).round().max(2.0) as i32;

    let (mono, ko) = load_som_fonts();
    let mut box_coords: Vec<(&UiElement, i32, i32, i32, i32)> = Vec::new();
    let mut skipped_count = 0usize;

    let is_switch_like = |el: &UiElement| -> bool {
        let role_lc = el.role.trim().to_ascii_lowercase();
        if role_lc.contains("switch") || role_lc.contains("toggle") || el.role.contains("토글") {
            return true;
        }
        let b = el.bounds;
        let lbl = el.label.trim();
        let unlabeled = lbl.is_empty() || lbl.eq_ignore_ascii_case("ICON");
        // iOS horizontal toggle pill on right half of screen (aspect ratio ~1.35..2.8)
        unlabeled
            && b.x >= width / 2
            && b.height > 12
            && b.width * 10 >= b.height * 13
            && b.width * 10 <= b.height * 28
            && b.height <= (110.0 * scale_f).round() as i32
    };

    for el in elements {
        if !opts.focus_refs.is_empty()
            && !opts
                .focus_refs
                .iter()
                .any(|f| f.eq_ignore_ascii_case(&el.ref_id))
        {
            skipped_count += 1;
            continue;
        }
        if opts.filter_mode == SomFilterMode::InteractiveOnly {
            let interactive =
                el.clickable || is_interactive_ui_role(&el.role) || is_switch_like(el);
            if !interactive {
                skipped_count += 1;
                continue;
            }
        }
        let b = el.bounds;
        // Frame switch pills slightly further outward so Cobalt borders never obscure green/gray ON/OFF state.
        let extra = if is_switch_like(el) {
            (2.0 * scale_f).round() as i32
        } else {
            0
        };
        let x0 = (b.x - pad_box - extra).max(1);
        let y0 = (b.y - pad_box - extra).max(1);
        let x1 = (b.x + b.width + pad_box + extra).min(width - 2);
        let y1 = (b.y + b.height + pad_box + extra).min(height - 2);
        if x1 <= x0 + 4 || y1 <= y0 + 4 {
            skipped_count += 1;
            continue;
        }
        if opts.contrast_halo {
            let halo = estimate_box_halo_color(canvas, x0, y0, x1, y1);
            stroke_rect(
                canvas,
                (x0 - 1).max(0),
                (y0 - 1).max(0),
                (x1 + 1).min(width - 1),
                (y1 + 1).min(height - 1),
                1,
                halo,
            );
        }
        stroke_rect(canvas, x0, y0, x1, y1, line_w, SOM_COBALT_LINE);
        box_coords.push((el, x0, y0, x1, y1));
    }

    let mut placed_tabs: Vec<(i32, i32, i32, i32)> = Vec::new();
    let mut placements: Vec<SomBadgePlacement> = Vec::with_capacity(box_coords.len());
    let mut occluding_badge_count = 0usize;

    let overlaps_placed = |cand: (i32, i32, i32, i32), placed: &[(i32, i32, i32, i32)]| -> bool {
        let (cx0, cy0, cx1, cy1) = cand;
        placed.iter().any(|&(px0, py0, px1, py1)| {
            !(cx1 + 2 < px0 || cx0 - 2 > px1 || cy1 + 1 < py0 || cy0 - 1 > py1)
        })
    };
    let covers_other = |cand: (i32, i32, i32, i32), own_idx: usize| -> bool {
        let (cx0, cy0, cx1, cy1) = cand;
        let c_area = ((cx1 - cx0) * (cy1 - cy0)).max(1) as f64;
        for (idx, &(_, ox0, oy0, ox1, oy1)) in box_coords.iter().enumerate() {
            if idx == own_idx {
                continue;
            }
            let ix0 = cx0.max(ox0);
            let iy0 = cy0.max(oy0);
            let ix1 = cx1.min(ox1);
            let iy1 = cy1.min(oy1);
            if ix1 > ix0 && iy1 > iy0 {
                let inter = ((ix1 - ix0) * (iy1 - iy0)) as f64;
                if inter / c_area >= 0.20 {
                    return true;
                }
            }
        }
        false
    };

    for (own_idx, &(el, x0, y0, x1, y1)) in box_coords.iter().enumerate() {
        let digits: String = el.ref_id.chars().filter(|c| c.is_ascii_digit()).collect();
        let code = if let Ok(n) = digits.parse::<u32>() {
            match opts.index_style {
                SomIndexStyle::ZeroPadded4 => format!("{n:04}"),
                SomIndexStyle::Compact => n.to_string(),
            }
        } else {
            el.ref_id.to_ascii_uppercase()
        };

        let mut clean_lbl: String = el
            .label
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_uppercase();
        if clean_lbl.chars().count() > 12 {
            clean_lbl = clean_lbl.chars().take(11).collect::<String>() + "…";
        }
        let mapped_role = role_badge_suffix(&el.role);
        let role_suffix = if !mapped_role.is_empty() && clean_lbl != "ICON" {
            format!("·{mapped_role}")
        } else {
            String::new()
        };
        let compact_text = code.clone();
        let full_text = if opts.compact_badges {
            compact_text.clone()
        } else {
            format!("{code} {clean_lbl}{role_suffix}")
                .trim()
                .to_string()
        };
        let switch_state = if is_switch_like(el) {
            el.value
                .as_deref()
                .map(str::trim)
                .and_then(|v| match v.to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    _ => None,
                })
        } else {
            None
        };
        let switch_badge_text = match switch_state {
            Some(true) => format!("{code} ON"),
            Some(false) => format!("{code} OFF"),
            None => compact_text.clone(),
        };
        let badge_bg = match switch_state {
            Some(true) => SOM_SWITCH_ON,
            Some(false) => SOM_SWITCH_OFF,
            None => SOM_COBALT,
        };

        let (tw_f, th_f) = measure_text(&full_text, font_size, mono.as_ref(), ko.as_ref());
        let (fw, fh) = (tw_f + pad_x * 2, th_f + pad_y * 2);
        let (tw_c, th_c) = measure_text(&compact_text, font_size, mono.as_ref(), ko.as_ref());
        let (cw, ch_h) = (tw_c + pad_x * 2, th_c + pad_y * 2);
        let (tw_sw, th_sw) =
            measure_text(&switch_badge_text, font_size, mono.as_ref(), ko.as_ref());
        let (sww, swh) = (tw_sw + pad_x * 2, th_sw + pad_y * 2);

        let own_interior = (
            el.bounds.x,
            el.bounds.y,
            el.bounds.x + el.bounds.width,
            el.bounds.y + el.bounds.height,
        );
        let small_thresh = ((width.min(height) as f32) * 0.075)
            .round()
            .clamp(28.0, 48.0) as i32;
        let own_area = i64::from(el.bounds.width.max(1)) * i64::from(el.bounds.height.max(1));
        let compact_badge_area = i64::from(cw.max(1)) * i64::from(ch_h.max(1));
        let is_small_target = !is_switch_like(el)
            && (el.bounds.width <= small_thresh
                || el.bounds.height <= small_thresh
                || compact_badge_area * 10 >= own_area * 4);

        let tx_f = x0.min((width - fw - 1).max(1));
        let tx_c = x0.min((width - cw - 1).max(1));
        let ty_top_f = if y0 - fh >= 1 { y0 - fh } else { y0 };
        let ty_top_c = if y0 - ch_h >= 1 { y0 - ch_h } else { y0 };
        let ty_bot_f = y1.min(height - fh - 1);
        let ty_bot_c = y1.min(height - ch_h - 1);

        let mut candidates = Vec::with_capacity(24);
        if is_small_target {
            // For small icon targets, expand strictly non-occluding external compact anchors
            // around the outside of the box so the icon glyph remains 100% visible to VLMs.
            let cx_c = ((x0 + x1 - cw) / 2).clamp(1, (width - cw - 1).max(1));
            let rx_c = (x1 - cw).clamp(1, (width - cw - 1).max(1));
            let mid_y = (((y0 + y1) - ch_h) / 2).clamp(1, (height - ch_h - 1).max(1));
            let raw_ext: Vec<(i32, i32, i32, i32)> = vec![
                // Above (left, center, right)
                (tx_c, y0 - ch_h, tx_c + cw, y0),
                (cx_c, y0 - ch_h, cx_c + cw, y0),
                (rx_c, y0 - ch_h, rx_c + cw, y0),
                // Below (left, center, right)
                (tx_c, y1 + 1, tx_c + cw, y1 + 1 + ch_h),
                (cx_c, y1 + 1, cx_c + cw, y1 + 1 + ch_h),
                (rx_c, y1 + 1, rx_c + cw, y1 + 1 + ch_h),
                // Right and left vertically centered
                (x1 + 2, mid_y, x1 + 2 + cw, mid_y + ch_h),
                (x0 - cw - 2, mid_y, x0 - 2, mid_y + ch_h),
                // Outer diagonal corners
                (x1 + 1, y0 - ch_h, x1 + 1 + cw, y0),
                (x0 - cw - 1, y0 - ch_h, x0 - 1, y0),
                (x1 + 1, y1 + 1, x1 + 1 + cw, y1 + 1 + ch_h),
                (x0 - cw - 1, y1 + 1, x0 - 1, y1 + 1 + ch_h),
                // Staggered second-tier above/below rows for tight horizontal icon bars
                (cx_c, y0 - 2 * ch_h - 2, cx_c + cw, y0 - ch_h - 2),
                (cx_c, y1 + ch_h + 3, cx_c + cw, y1 + 2 * ch_h + 3),
                (tx_c, y0 - 2 * ch_h - 2, tx_c + cw, y0 - ch_h - 2),
                (tx_c, y1 + ch_h + 3, tx_c + cw, y1 + 2 * ch_h + 3),
            ];
            let valid_ext: Vec<(i32, i32, i32, i32)> = raw_ext
                .into_iter()
                .filter(|&c| {
                    c.0 >= 1
                        && c.1 >= 1
                        && c.2 < width
                        && c.3 < height
                        && overlaps_own_interior(c, own_interior) == 0.0
                })
                .collect();
            for &cbox in &valid_ext {
                candidates.push((compact_text.as_str(), cbox, true));
            }
            for &cbox in &valid_ext {
                candidates.push((compact_text.as_str(), cbox, false));
            }
        } else if is_switch_like(el) && switch_state.is_some() {
            let cy_mid = ((y0 + y1) - swh) / 2;
            let ty_mid = cy_mid.clamp(1, (height - swh - 1).max(1));
            let tx_sw = x0.min((width - sww - 1).max(1));
            let ty_top_sw = if y0 - swh >= 1 { y0 - swh } else { y0 };
            let ty_bot_sw = y1.min(height - swh - 1);
            if x0 >= sww + 5 {
                candidates.push((
                    switch_badge_text.as_str(),
                    (x0 - sww - 3, ty_mid, x0 - 3, ty_mid + swh),
                    true,
                ));
            }
            if x1 + sww + 5 < width {
                candidates.push((
                    switch_badge_text.as_str(),
                    (x1 + 3, ty_mid, x1 + 3 + sww, ty_mid + swh),
                    true,
                ));
            }
            candidates.push((
                switch_badge_text.as_str(),
                (tx_sw, ty_top_sw, tx_sw + sww, ty_top_sw + swh),
                true,
            ));
            candidates.push((
                switch_badge_text.as_str(),
                (tx_sw, ty_bot_sw, tx_sw + sww, ty_bot_sw + swh),
                true,
            ));
            candidates.push((
                switch_badge_text.as_str(),
                (tx_sw, ty_top_sw, tx_sw + sww, ty_top_sw + swh),
                false,
            ));
            candidates.push((
                switch_badge_text.as_str(),
                (tx_sw, ty_bot_sw, tx_sw + sww, ty_bot_sw + swh),
                false,
            ));
        } else if is_switch_like(el) && x0 >= sww + 5 {
            let cy_mid = ((y0 + y1) - swh) / 2;
            let ty_mid = cy_mid.clamp(1, (height - swh - 1).max(1));
            candidates.push((
                switch_badge_text.as_str(),
                (x0 - sww - 3, ty_mid, x0 - 3, ty_mid + swh),
                true,
            ));
        }
        if !is_small_target {
            candidates.extend([
                (
                    full_text.as_str(),
                    (tx_f, ty_top_f, tx_f + fw, ty_top_f + fh),
                    true,
                ),
                (
                    compact_text.as_str(),
                    (tx_c, ty_top_c, tx_c + cw, ty_top_c + ch_h),
                    true,
                ),
                (
                    full_text.as_str(),
                    (tx_f, ty_bot_f, tx_f + fw, ty_bot_f + fh),
                    true,
                ),
                (
                    compact_text.as_str(),
                    (tx_c, ty_bot_c, tx_c + cw, ty_bot_c + ch_h),
                    true,
                ),
            ]);
            if !is_switch_like(el) && x0 >= cw + 3 {
                candidates.push((compact_text.as_str(), (x0 - cw, y0, x0, y0 + ch_h), true));
            }
            if !is_switch_like(el) && x1 + cw + 3 < width {
                candidates.push((
                    compact_text.as_str(),
                    (x1 + 2, y0, x1 + 2 + cw, y0 + ch_h),
                    true,
                ));
            }
        }
        candidates.push((
            compact_text.as_str(),
            (tx_c, ty_top_c, tx_c + cw, ty_top_c + ch_h),
            false,
        ));
        candidates.push((
            compact_text.as_str(),
            (tx_c, ty_bot_c, tx_c + cw, ty_bot_c + ch_h),
            false,
        ));

        type BadgePlacement<'a> = (&'a str, (i32, i32, i32, i32));
        let mut chosen: Option<BadgePlacement<'_>> = None;
        for &(txt, cbox, check_box) in &candidates {
            if overlaps_placed(cbox, &placed_tabs) {
                continue;
            }
            if check_box && covers_other(cbox, own_idx) {
                continue;
            }
            if is_small_target && check_box && overlaps_own_interior(cbox, own_interior) > 0.0 {
                continue;
            }
            chosen = Some((txt, cbox));
            break;
        }
        let (chosen_txt, chosen_box) = chosen.unwrap_or_else(|| {
            let mut best = (
                compact_text.as_str(),
                (tx_c, ty_top_c, tx_c + cw, ty_top_c + ch_h),
            );
            let mut best_cost = (i64::MAX, i64::MAX, i64::MAX);
            for &(txt, cbox, _) in &candidates {
                let own_overlap = if is_small_target {
                    rect_inter_area(cbox, own_interior)
                } else {
                    0
                };
                let mut other_overlap = 0i64;
                if is_small_target {
                    for (idx, &(oel, _, _, _, _)) in box_coords.iter().enumerate() {
                        if idx == own_idx {
                            continue;
                        }
                        let orect = (
                            oel.bounds.x,
                            oel.bounds.y,
                            oel.bounds.x + oel.bounds.width,
                            oel.bounds.y + oel.bounds.height,
                        );
                        other_overlap += rect_inter_area(cbox, orect);
                    }
                }
                let mut badge_overlap = 0i64;
                for &pbox in &placed_tabs {
                    badge_overlap += rect_inter_area(cbox, pbox);
                }
                let cost = (own_overlap, other_overlap, badge_overlap);
                if cost < best_cost {
                    best_cost = cost;
                    best = (txt, cbox);
                }
            }
            best
        });

        let did_cover_other = covers_other(chosen_box, own_idx);
        let did_overlap_badge = overlaps_placed(chosen_box, &placed_tabs);
        if did_cover_other {
            occluding_badge_count += 1;
        }
        placed_tabs.push(chosen_box);
        placements.push(SomBadgePlacement {
            ref_id: el.ref_id.clone(),
            badge_text: chosen_txt.to_string(),
            badge_bounds: Bounds {
                x: chosen_box.0,
                y: chosen_box.1,
                width: (chosen_box.2 - chosen_box.0).max(1),
                height: (chosen_box.3 - chosen_box.1).max(1),
            },
            element_bounds: el.bounds,
            covers_other: did_cover_other,
            overlapped_badge: did_overlap_badge,
        });

        if opts.contrast_halo {
            let halo = estimate_box_halo_color(
                canvas,
                chosen_box.0,
                chosen_box.1,
                chosen_box.2,
                chosen_box.3,
            );
            stroke_rect(
                canvas,
                (chosen_box.0 - 1).max(0),
                (chosen_box.1 - 1).max(0),
                (chosen_box.2 + 1).min(width - 1),
                (chosen_box.3 + 1).min(height - 1),
                1,
                halo,
            );
        }
        fill_rect(
            canvas,
            chosen_box.0,
            chosen_box.1,
            chosen_box.2,
            chosen_box.3,
            badge_bg,
        );
        draw_text(
            canvas,
            chosen_box.0 + pad_x,
            chosen_box.1 + pad_y,
            chosen_txt,
            font_size,
            SOM_WHITE,
            mono.as_ref(),
            ko.as_ref(),
        );
    }

    SomRenderReport {
        drawn_count: placements.len(),
        skipped_count,
        occluding_badge_count,
        placements,
    }
}

/// Overlay Adaptive SoM v2 markup onto PNG/JPEG bytes and return `(png_bytes, SomRenderReport)`.
pub fn draw_som_markup_v2(
    image_bytes: &[u8],
    elements: &[UiElement],
    opts: &SomRenderOptions,
) -> VisionResult<(Vec<u8>, SomRenderReport)> {
    let mut canvas = image::load_from_memory(image_bytes)?.to_rgba8();
    let report = draw_som_markup_v2_rgba(&mut canvas, elements, opts);
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut out, ImageFormat::Png)?;
    Ok((out.into_inner(), report))
}

/// Overlay `#3A5CFF` Electric Cobalt Set-of-Mark bounding boxes and `0001..00NN` badges
/// aligned 1:1 with `@e1..@eN` elements.
pub fn draw_som_markup(image_bytes: &[u8], elements: &[UiElement]) -> VisionResult<Vec<u8>> {
    let mut canvas = image::load_from_memory(image_bytes)?.to_rgba8();
    draw_som_markup_rgba(&mut canvas, elements);
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Overlay a translucent pixel coordinate grid (`step` px spacing) in-place on an
/// already-decoded [`RgbaImage`] (zero PNG decode/re-encode roundtrip).
pub fn draw_coordinate_grid_rgba(canvas: &mut RgbaImage, step: u32) -> VisionResult<()> {
    if step == 0 || step > i32::MAX as u32 {
        return Err(VisionError::InvalidParams(format!(
            "grid_step must be in 1..={}, got {step}",
            i32::MAX
        )));
    }
    let (w, h) = (canvas.width() as i32, canvas.height() as i32);
    let step_i = step as i32;
    let line_color = Rgba([0, 195, 255, 115]);
    let shadow_color = Rgba([0, 0, 0, 70]);
    let badge_bg = Rgba([0, 0, 0, 185]);
    let badge_fg = Rgba([255, 255, 255, 245]);
    let (mono, _) = load_som_fonts();
    let scale_f = (w.max(h) as f32 / 1360.0).clamp(0.75, 2.5);
    let font_size = (14.0 * scale_f).round().max(10.0);

    let mut last_x_label_right = 0i32;
    let mut x = step_i;
    while x < w {
        if x + 1 < w {
            fill_rect(canvas, x + 1, 0, x + 1, h - 1, shadow_color);
        }
        fill_rect(canvas, x, 0, x, h - 1, line_color);
        let lbl = x.to_string();
        let (tw, th) = measure_text(&lbl, font_size, mono.as_ref(), None);
        if x + 2 > last_x_label_right + 4 && x + tw + 8 < w {
            fill_rect(
                canvas,
                x + 2,
                2,
                (x + tw + 8).min(w - 1),
                (th + 6).min(h - 1),
                badge_bg,
            );
            draw_text(
                canvas,
                x + 5,
                4,
                &lbl,
                font_size,
                badge_fg,
                mono.as_ref(),
                None,
            );
            last_x_label_right = x + tw + 8;
        }
        match x.checked_add(step_i) {
            Some(next) => x = next,
            None => break,
        }
    }

    let mut last_y_label_bottom = (font_size.ceil() as i32) + 12;
    let mut y = step_i;
    while y < h {
        if y + 1 < h {
            fill_rect(canvas, 0, y + 1, w - 1, y + 1, shadow_color);
        }
        fill_rect(canvas, 0, y, w - 1, y, line_color);
        let lbl = y.to_string();
        let (tw, th) = measure_text(&lbl, font_size, mono.as_ref(), None);
        if y + 2 > last_y_label_bottom + 4 && y + th + 6 < h {
            fill_rect(
                canvas,
                2,
                y + 2,
                (tw + 8).min(w - 1),
                (y + th + 6).min(h - 1),
                badge_bg,
            );
            draw_text(
                canvas,
                5,
                y + 4,
                &lbl,
                font_size,
                badge_fg,
                mono.as_ref(),
                None,
            );
            last_y_label_bottom = y + th + 6;
        }
        match y.checked_add(step_i) {
            Some(next) => y = next,
            None => break,
        }
    }

    Ok(())
}

/// Overlay a translucent pixel coordinate grid (`step` px spacing) onto PNG bytes.
pub fn draw_coordinate_grid(image_bytes: &[u8], step: u32) -> VisionResult<Vec<u8>> {
    let mut canvas = image::load_from_memory(image_bytes)?.to_rgba8();
    draw_coordinate_grid_rgba(&mut canvas, step)?;
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Encode raw screenshot bytes into a compact MCP inline image block (strictly under the 2 MiB
/// base64 budget; JPEG max_dim=1024 q=82 or PNG with automatic JPEG fallback when over budget).
pub fn encode_inline_image(
    raw_bytes: &[u8],
    image_format: &str,
    max_dim: Option<u32>,
    target_size: Option<(u32, u32)>,
    quality: u8,
) -> VisionResult<InlineImageBlock> {
    let mut img = image::load_from_memory(raw_bytes)?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(VisionError::InvalidParams(format!(
            "Invalid image dimensions: {w}x{h}"
        )));
    }

    let fmt = image_format.trim().to_ascii_lowercase();
    let preferred_format = match fmt.as_str() {
        "" | "jpeg" | "jpg" | "image/jpeg" => ScreenshotFormat::Jpeg,
        "png" | "image/png" => ScreenshotFormat::Png,
        other => {
            return Err(VisionError::InvalidParams(format!(
                "Unsupported inline image format {other:?}; expected 'jpeg' or 'png'"
            )));
        }
    };

    if let Some((tw, th)) = target_size
        && tw > 0
        && th > 0
    {
        let (capped_w, capped_h) = fit_dimensions_in_box(tw, th, MAX_MCP_INLINE_IMAGE_DIM);
        if (w, h) != (capped_w, capped_h) {
            img = img.resize_exact(capped_w, capped_h, FilterType::Lanczos3);
        }
    } else {
        let effective_max_dim = match max_dim {
            Some(md) if md > 0 => md.min(MAX_MCP_INLINE_IMAGE_DIM),
            _ => MAX_MCP_INLINE_IMAGE_DIM,
        };
        if w.max(h) > effective_max_dim {
            let (nw, nh) = fit_dimensions_in_box(w, h, effective_max_dim);
            img = img.resize_exact(nw, nh, FilterType::Lanczos3);
        }
    }

    let cfg = ScreenshotBudgetConfig {
        max_bytes: MAX_RAW_SCREENSHOT_BYTES,
        max_dim: 0,
        preferred_format,
        initial_jpeg_quality: quality.clamp(1, 100),
        fast_filter: false,
    };
    let encoded = enforce_image_budget(&img, &cfg)?;

    Ok(InlineImageBlock {
        block_type: "image".to_string(),
        data: base64::engine::general_purpose::STANDARD.encode(&encoded.bytes),
        mime_type: encoded.mime_type,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::Bounds;
    use image::{Rgb, RgbImage};

    fn synthetic_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb([240, 242, 246]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        cur.into_inner()
    }

    #[test]
    fn draws_cobalt_som_badges_and_grid_and_encodes_inline_jpeg() {
        let png = synthetic_png(390, 844);
        let els = vec![
            UiElement::new(
                "@e1",
                "설정",
                Bounds {
                    x: 20,
                    y: 120,
                    width: 120,
                    height: 40,
                },
                "button",
                Some(95.0),
                "ocr",
            ),
            UiElement::new(
                "@e2",
                "ICON",
                Bounds {
                    x: 300,
                    y: 120,
                    width: 48,
                    height: 48,
                },
                "button",
                Some(88.0),
                "omniparser",
            ),
        ];
        let som_png = draw_som_markup(&png, &els).unwrap();
        assert_ne!(som_png, png);
        let som_img = image::load_from_memory(&som_png).unwrap().to_rgb8();
        // Verify Cobalt #3A5CFF pixel is present in rendered SoM image
        let has_cobalt = som_img
            .pixels()
            .any(|p| p[0] == 58 && p[1] == 92 && p[2] == 255);
        assert!(has_cobalt, "expected #3A5CFF Cobalt pixels in SoM output");

        let grid_png = draw_coordinate_grid(&png, 100).unwrap();
        assert_ne!(grid_png, png);

        let block = encode_inline_image(&som_png, "jpeg", Some(512), None, 82).unwrap();
        assert_eq!(block.mime_type, "image/jpeg");
        assert!(!block.data.is_empty());
    }

    #[test]
    fn switch_badge_places_to_left_without_occluding_switch_fill() {
        // Draw a bright green iOS toggle switch on the right half of a 390x844 canvas.
        let mut img = RgbImage::from_pixel(390, 844, Rgb([245, 245, 248]));
        let sw = Bounds {
            x: 310,
            y: 300,
            width: 52,
            height: 30,
        };
        for y in sw.y..(sw.y + sw.height) {
            for x in sw.x..(sw.x + sw.width) {
                img.put_pixel(x as u32, y as u32, Rgb([52, 199, 89]));
            }
        }
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        let png = cur.into_inner();

        let els = vec![UiElement::new(
            "@e7",
            "ICON",
            sw,
            "switch",
            Some(91.0),
            "aether-ui-omega",
        )];
        let som_png = draw_som_markup(&png, &els).unwrap();
        let out = image::load_from_memory(&som_png).unwrap().to_rgb8();

        // 1. Interior green fill of the switch must remain 100% unobstructed.
        let center_px = out.get_pixel((sw.x + sw.width / 2) as u32, (sw.y + sw.height / 2) as u32);
        assert_eq!(
            *center_px,
            Rgb([52, 199, 89]),
            "switch interior must not be occluded by Cobalt SoM"
        );

        // 2. Cobalt badge should appear in the clean gutter to the LEFT of the switch (x < sw.x - 6).
        let mut left_cobalt = 0usize;
        for y in (sw.y - 6)..(sw.y + sw.height + 6) {
            for x in (sw.x - 55)..(sw.x - 6) {
                let p = out.get_pixel(x as u32, y as u32);
                if p[0] == 58 && p[1] == 92 && p[2] == 255 {
                    left_cobalt += 1;
                }
            }
        }
        assert!(
            left_cobalt > 40,
            "expected Cobalt badge to the left of switch, found {left_cobalt} pixels"
        );
    }

    #[test]
    fn switch_badge_uses_distinct_on_off_colors_when_value_present() {
        let img = RgbImage::from_pixel(390, 844, Rgb([245, 245, 248]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        let png = cur.into_inner();

        let sw_on = Bounds {
            x: 310,
            y: 260,
            width: 52,
            height: 30,
        };
        let sw_off = Bounds {
            x: 310,
            y: 340,
            width: 52,
            height: 30,
        };
        let mut el_on = UiElement::new(
            "@e1",
            "Wi-Fi (ON)",
            sw_on,
            "switch",
            Some(92.0),
            "aether-ui",
        );
        el_on.value = Some("on".to_string());
        let mut el_off = UiElement::new(
            "@e2",
            "VPN (OFF)",
            sw_off,
            "switch",
            Some(92.0),
            "aether-ui",
        );
        el_off.value = Some("off".to_string());

        let som_png = draw_som_markup(&png, &[el_on, el_off]).unwrap();
        let out = image::load_from_memory(&som_png).unwrap().to_rgb8();

        let mut on_emerald = 0usize;
        for y in (sw_on.y - 6)..(sw_on.y + sw_on.height + 6) {
            for x in (sw_on.x - 95)..(sw_on.x - 4) {
                let p = out.get_pixel(x as u32, y as u32);
                if p[0] == SOM_SWITCH_ON[0] && p[1] == SOM_SWITCH_ON[1] && p[2] == SOM_SWITCH_ON[2]
                {
                    on_emerald += 1;
                }
            }
        }
        let mut off_slate = 0usize;
        for y in (sw_off.y - 6)..(sw_off.y + sw_off.height + 6) {
            for x in (sw_off.x - 95)..(sw_off.x - 4) {
                let p = out.get_pixel(x as u32, y as u32);
                if p[0] == SOM_SWITCH_OFF[0]
                    && p[1] == SOM_SWITCH_OFF[1]
                    && p[2] == SOM_SWITCH_OFF[2]
                {
                    off_slate += 1;
                }
            }
        }
        assert!(
            on_emerald > 40,
            "expected emerald ON badge left of sw_on, got {on_emerald}"
        );
        assert!(
            off_slate > 40,
            "expected slate OFF badge left of sw_off, got {off_slate}"
        );
    }

    #[test]
    fn som_guards_grid_overflow_invalid_format_and_ax_switch_role() {
        let img = RgbImage::from_pixel(400, 200, Rgb([240, 240, 244]));
        let mut cur = Cursor::new(Vec::new());
        img.write_to(&mut cur, ImageFormat::Png).unwrap();
        let png = cur.into_inner();

        assert!(draw_coordinate_grid(&png, u32::MAX).is_err());
        assert!(draw_coordinate_grid(&png, 0).is_err());
        assert!(encode_inline_image(&png, "webp", Some(640), None, 80).is_err());

        let mut ax_sw = UiElement::new(
            "@e1",
            "Dark Mode (ON)",
            Bounds {
                x: 260,
                y: 80,
                width: 52,
                height: 30,
            },
            "XCUIElementTypeSwitch",
            Some(100.0),
            "ax",
        );
        ax_sw.value = Some("on".to_string());
        let som_png = draw_som_markup(&png, &[ax_sw]).unwrap();
        let out = image::load_from_memory(&som_png).unwrap().to_rgb8();
        let emerald_px = out
            .pixels()
            .filter(|p| {
                p[0] == SOM_SWITCH_ON[0] && p[1] == SOM_SWITCH_ON[1] && p[2] == SOM_SWITCH_ON[2]
            })
            .count();
        assert!(
            emerald_px > 30,
            "expected AX switch ON emerald badge, got {emerald_px}"
        );
    }

    #[test]
    fn encode_inline_image_enforces_1920px_ceiling() {
        let oversized = synthetic_png(2400, 1200);
        let block = encode_inline_image(&oversized, "jpeg", Some(4096), None, 80).unwrap();
        let raw = base64::engine::general_purpose::STANDARD
            .decode(&block.data)
            .unwrap();
        let decoded = image::load_from_memory(&raw).unwrap();
        assert!(
            decoded.width().max(decoded.height()) <= MAX_MCP_INLINE_IMAGE_DIM,
            "inline image must not exceed {MAX_MCP_INLINE_IMAGE_DIM}px, got {}x{}",
            decoded.width(),
            decoded.height()
        );
        assert_eq!(clamp_mcp_inline_max_dim(Some(3000), 1024), 1920);
        assert_eq!(clamp_mcp_inline_max_dim(Some(720), 1024), 720);
        assert_eq!(clamp_mcp_inline_max_dim(None, 1024), 1024);
    }

    #[test]
    fn adaptive_som_v2_compact_indexing_interactive_only_and_covers_other() {
        let png = synthetic_png(390, 844);
        let els = vec![
            UiElement::new(
                "@e1",
                "Static Heading",
                Bounds {
                    x: 20,
                    y: 60,
                    width: 240,
                    height: 36,
                },
                "static_text",
                Some(99.0),
                "ax",
            ),
            UiElement::new(
                "@e2",
                "Submit",
                Bounds {
                    x: 40,
                    y: 160,
                    width: 120,
                    height: 44,
                },
                "button",
                Some(99.0),
                "ax",
            ),
            UiElement::new(
                "@e3",
                "Cancel",
                Bounds {
                    x: 200,
                    y: 160,
                    width: 120,
                    height: 44,
                },
                "button",
                Some(99.0),
                "ax",
            ),
        ];

        let opts = SomRenderOptions::adaptive_v2_interactive();
        let (out_png, report) = draw_som_markup_v2(&png, &els, &opts).unwrap();
        assert_ne!(out_png, png);
        assert_eq!(report.drawn_count, 2);
        assert_eq!(report.skipped_count, 1);
        assert_eq!(report.placements[0].badge_text, "2");
        assert_eq!(report.placements[1].badge_text, "3");
        assert!(!report.placements[0].covers_other);
        assert!(!report.placements[1].covers_other);
    }

    #[test]
    fn small_icon_row_badges_do_not_occlude_icon_interiors() {
        let png = synthetic_png(390, 844);
        // Row of 5 small 20x20 icons near the top edge (where naive top-placement clamps
        // straight onto the icon interior!) plus a mid-screen dense row of 5 small 20x20 icons.
        let mut els = Vec::new();
        for i in 0..5 {
            els.push(UiElement::new(
                format!("@e{}", i + 1),
                "ICON",
                Bounds {
                    x: 24 + i * 36,
                    y: 10,
                    width: 20,
                    height: 20,
                },
                "button",
                Some(92.0),
                "aether",
            ));
        }
        for i in 0..5 {
            els.push(UiElement::new(
                format!("@e{}", i + 6),
                "ICON",
                Bounds {
                    x: 24 + i * 36,
                    y: 220,
                    width: 20,
                    height: 20,
                },
                "button",
                Some(92.0),
                "aether",
            ));
        }

        let opts = SomRenderOptions::adaptive_v2_interactive();
        let (_, report) = draw_som_markup_v2(&png, &els, &opts).unwrap();
        assert_eq!(report.drawn_count, 10);

        for p in &report.placements {
            let b = p.badge_bounds;
            let e = p.element_bounds;
            let inter = rect_inter_area(
                (b.x, b.y, b.x + b.width, b.y + b.height),
                (e.x, e.y, e.x + e.width, e.y + e.height),
            );
            assert_eq!(
                inter, 0,
                "badge for {} ({:?}) occluded its own 20x20 icon interior ({:?})",
                p.ref_id, b, e
            );
        }
    }
}
