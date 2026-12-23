//! Blank / capture-protected screen Accessibility (AX) wireframe synthesis.
//!
//! Some iOS views render a solid black or monochrome frame in screenshots
//! while the RemoteAX accessibility tree still exposes interactive layout
//! geometry and labels.
//!
//! When a blank/low-variance frame is detected alongside at least
//! [`DEFAULT_WIREFRAME_MIN_LABELED_ELEMENTS`] (3) labeled AX elements, this
//! module synthesizes a clean, high-contrast wireframe overlay directly onto
//! the screenshot using color-coded role bounding boxes, corner ticks, and an
//! embedded 5x7 bitmap font (zero external font dependencies) for `@eN` tags
//! and labels so VLMs can accurately read and interact with the screen instead
//! of hallucinating a loading state.

use std::io::Cursor;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};
use image::{DynamicImage, ImageFormat, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::diff::{DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO, is_black_frame, is_blank_frame};
use crate::error::VisionResult;
use crate::ocr::{Bounds, UiElement};
use crate::otp_redact::{OTP_REDACTED_PLACEHOLDER, scrub_otp_text};
use crate::som::load_som_fonts;

/// Minimum number of labeled AX elements required to treat a blank frame as a
/// capture-protected screen eligible for wireframe synthesis.
pub const DEFAULT_WIREFRAME_MIN_LABELED_ELEMENTS: usize = 3;

/// Default top status-bar ratio ignored during blank-frame detection.
pub const DEFAULT_WIREFRAME_IGNORE_TOP_RATIO: f64 = DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// High-level UI role bucket used to color-code synthesized wireframe boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireframeRole {
    Button,
    TextField,
    Toggle,
    Text,
    Other,
}

impl WireframeRole {
    /// Short uppercase role tag rendered in labels when space permits.
    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Button => "BTN",
            Self::TextField => "INPUT",
            Self::Toggle => "TGL",
            Self::Text => "TXT",
            Self::Other => "EL",
        }
    }

    /// Stroke color tuned for high contrast on dark or light blank frames.
    pub fn stroke_color(self, dark_background: bool) -> Rgba<u8> {
        if dark_background {
            match self {
                Self::Button => Rgba([0, 229, 255, 255]), // Electric Cyan
                Self::TextField => Rgba([255, 193, 7, 255]), // Bright Amber
                Self::Toggle => Rgba([0, 230, 118, 255]), // Vivid Emerald
                Self::Text => Rgba([186, 152, 255, 255]), // Crisp Lavender
                Self::Other => Rgba([176, 190, 197, 255]), // Cool Silver
            }
        } else {
            match self {
                Self::Button => Rgba([0, 82, 204, 255]),    // Deep Cobalt
                Self::TextField => Rgba([181, 84, 0, 255]), // Deep Amber
                Self::Toggle => Rgba([0, 126, 51, 255]),    // Deep Emerald
                Self::Text => Rgba([94, 53, 177, 255]),     // Deep Indigo
                Self::Other => Rgba([69, 90, 100, 255]),    // Slate
            }
        }
    }

    /// Subtle translucent interior fill so overlapping elements stay legible.
    pub fn fill_color(self, dark_background: bool) -> Rgba<u8> {
        let s = self.stroke_color(dark_background);
        let alpha = if dark_background { 28 } else { 22 };
        Rgba([s[0], s[1], s[2], alpha])
    }

    /// Contrasting text color rendered inside a solid role-colored tag pill.
    pub fn pill_text_color(dark_background: bool) -> Rgba<u8> {
        if dark_background {
            Rgba([10, 12, 16, 255])
        } else {
            Rgba([255, 255, 255, 255])
        }
    }
}

/// Classify a raw AX/UI role string into a [`WireframeRole`] color bucket.
pub fn classify_wireframe_role(role: &str) -> WireframeRole {
    let r = role.trim().to_ascii_lowercase();
    if r.contains("textfield")
        || r.contains("text_field")
        || r.contains("searchfield")
        || r.contains("search_field")
        || r.contains("textarea")
        || r.contains("text_area")
        || r.contains("input")
    {
        WireframeRole::TextField
    } else if r.contains("switch")
        || r.contains("toggle")
        || r.contains("checkbox")
        || r.contains("radio")
        || r.contains("slider")
        || r.contains("stepper")
    {
        WireframeRole::Toggle
    } else if r.contains("button")
        || r.contains("link")
        || r.contains("tab")
        || r.contains("menuitem")
        || r.contains("cell")
    {
        WireframeRole::Button
    } else if r.contains("text")
        || r.contains("label")
        || r.contains("heading")
        || r.contains("title")
    {
        WireframeRole::Text
    } else {
        WireframeRole::Other
    }
}

/// Configuration for blank-screen detection and AX wireframe synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireframeConfig {
    /// Minimum labeled AX elements required to trigger synthesis (default: `3`).
    pub min_labeled_elements: usize,
    /// Top ratio ignored for status bar during blank-frame detection (default: `0.06`).
    pub ignore_top_ratio: f64,
    /// When `true`, synthesize the wireframe even if the frame is not blank.
    pub force_synthesize: bool,
    /// Integer pixel scale for the embedded 5x7 bitmap font (default: `2`).
    pub font_scale: i32,
    /// Bounding-box border stroke width in pixels (default: `2`).
    pub border_width: i32,
    /// Corner tick arm length in pixels (default: `10`).
    pub corner_tick_len: i32,
    /// Draw a top header banner identifying the frame as an AX wireframe.
    pub draw_header_banner: bool,
}

impl Default for WireframeConfig {
    fn default() -> Self {
        Self {
            min_labeled_elements: DEFAULT_WIREFRAME_MIN_LABELED_ELEMENTS,
            ignore_top_ratio: DEFAULT_WIREFRAME_IGNORE_TOP_RATIO,
            force_synthesize: false,
            font_scale: 2,
            border_width: 2,
            corner_tick_len: 10,
            draw_header_banner: true,
        }
    }
}

/// Result of checking whether a screenshot is a capture-protected blank screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrmBlankStatus {
    pub is_blank_frame: bool,
    pub is_black_frame: bool,
    pub labeled_element_count: usize,
    pub should_synthesize: bool,
}

/// Report returned alongside a synthesized (or untouched) wireframe image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireframeReport {
    pub is_blank_frame: bool,
    pub is_black_frame: bool,
    pub labeled_element_count: usize,
    pub synthesized: bool,
    pub drawn_elements: usize,
}

fn is_sensitive_secure_role(el: &UiElement) -> bool {
    let r = el.role.to_ascii_lowercase();
    r.contains("securetextfield")
        || r.contains("secure_text_field")
        || r.contains("password")
        || r.contains("passcode")
        || r.contains("pinfield")
}

fn element_display_label(el: &UiElement) -> Option<String> {
    let is_secure = is_sensitive_secure_role(el);
    let label = el.label.trim();
    if !label.is_empty() {
        let scrubbed = scrub_otp_text(label);
        return Some(if is_secure {
            format!("{scrubbed} [REDACTED]")
        } else {
            scrubbed
        });
    }
    if is_secure {
        return Some("[REDACTED]".to_string());
    }
    el.value
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(scrub_otp_text)
}

fn is_valid_labeled_element(el: &UiElement) -> bool {
    el.bounds.width > 0 && el.bounds.height > 0 && element_display_label(el).is_some()
}

/// Count AX elements with non-empty label/value and positive bounding box.
pub fn count_labeled_elements(elements: &[UiElement]) -> usize {
    elements
        .iter()
        .filter(|el| is_valid_labeled_element(el))
        .count()
}

fn count_onscreen_labeled_elements(
    elements: &[UiElement],
    img_w: i32,
    img_h: i32,
    ignore_top_ratio: f64,
) -> usize {
    let ignore_top_y = (img_h as f64 * ignore_top_ratio.clamp(0.0, 0.45)).round() as i32;
    elements
        .iter()
        .filter(|el| {
            if !is_valid_labeled_element(el) {
                return false;
            }
            let Some((_, y1, _, y2)) = clamped_rect(&el.bounds, img_w, img_h) else {
                return false;
            };
            // Exclude elements that lie entirely or centered inside the ignored top status-bar
            // band so a black app-launch splash screen with only status-bar icons (time, Wi-Fi,
            // battery) does not trigger a false-positive DRM wireframe overlay.
            ignore_top_y <= 0 || ((y1 + y2) / 2) >= ignore_top_y
        })
        .count()
}

/// Detect whether `img` is a capture-protected blank or monochrome screen with
/// enough on-screen labeled AX elements to synthesize an actionable wireframe.
pub fn detect_drm_blank_screen(
    img: &RgbImage,
    elements: &[UiElement],
    config: &WireframeConfig,
) -> VisionResult<DrmBlankStatus> {
    let blank = is_blank_frame(img, config.ignore_top_ratio)?;
    let black = is_black_frame(img, config.ignore_top_ratio)?;
    let labeled_element_count = count_onscreen_labeled_elements(
        elements,
        img.width() as i32,
        img.height() as i32,
        config.ignore_top_ratio,
    );
    let should_synthesize =
        config.force_synthesize || (blank && labeled_element_count >= config.min_labeled_elements);

    Ok(DrmBlankStatus {
        is_blank_frame: blank,
        is_black_frame: black,
        labeled_element_count,
        should_synthesize,
    })
}

fn mean_luma_rgba(img: &RgbaImage) -> f64 {
    let count = (img.width() as usize) * (img.height() as usize);
    if count == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for p in img.pixels() {
        sum += 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
    }
    sum / (count as f64)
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
    if img.width() == 0 || img.height() == 0 {
        return;
    }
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

fn draw_corner_ticks(
    img: &mut RgbaImage,
    rect: (i32, i32, i32, i32),
    tick_len: i32,
    thickness: i32,
    color: Rgba<u8>,
) {
    let (x0, y0, x1, y1) = rect;
    let box_w = (x1 - x0 + 1).max(1);
    let box_h = (y1 - y0 + 1).max(1);
    let len = tick_len.max(2).min(box_w / 3).min(box_h / 3).max(2);
    let t = thickness.max(1);

    // Top-left L
    fill_rect(img, x0, y0, x0 + len - 1, y0 + t - 1, color);
    fill_rect(img, x0, y0, x0 + t - 1, y0 + len - 1, color);
    // Top-right L
    fill_rect(img, x1 - len + 1, y0, x1, y0 + t - 1, color);
    fill_rect(img, x1 - t + 1, y0, x1, y0 + len - 1, color);
    // Bottom-left L
    fill_rect(img, x0, y1 - t + 1, x0 + len - 1, y1, color);
    fill_rect(img, x0, y1 - len + 1, x0 + t - 1, y1, color);
    // Bottom-right L
    fill_rect(img, x1 - len + 1, y1 - t + 1, x1, y1, color);
    fill_rect(img, x1 - t + 1, y1 - len + 1, x1, y1, color);
}

/// Embedded 5x7 bitmap font glyphs (no external font files required).
/// Each byte encodes 5 horizontal pixels in bits `4..=0` (MSB on the left).
fn bitmap_glyph_5x7(ch: char) -> [u8; 7] {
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
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '*' => [0x00, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        ' ' => [0x00; 7],
        // Compact hollow box glyph for non-ASCII characters (e.g. CJK) when
        // rendering strictly with the zero-dependency 5x7 bitmap font.
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}

fn measure_bitmap_text(text: &str, scale: i32) -> (i32, i32) {
    let s = scale.max(1);
    let chars = text.chars().count() as i32;
    if chars == 0 {
        return (0, 7 * s);
    }
    ((chars * 6 - 1) * s, 7 * s)
}

fn draw_bitmap_text(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    text: &str,
    scale: i32,
    max_x: i32,
    color: Rgba<u8>,
) {
    let s = scale.max(1);
    let mut cursor_x = x0;
    for ch in text.chars() {
        if cursor_x + 5 * s > max_x {
            break;
        }
        let rows = bitmap_glyph_5x7(ch);
        for (ry, row) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (row & (1 << (4 - rx))) != 0 {
                    let px = cursor_x + rx * s;
                    let py = y0 + (ry as i32) * s;
                    fill_rect(img, px, py, px + s - 1, py + s - 1, color);
                }
            }
        }
        cursor_x += 6 * s;
    }
}

fn format_ref_tag(ref_id: &str, fallback_index: usize) -> String {
    let trimmed = ref_id.trim();
    if trimmed.is_empty() {
        format!("@e{}", fallback_index + 1)
    } else if trimmed.starts_with('@') {
        trimmed.to_string()
    } else {
        format!("@{trimmed}")
    }
}

fn clamped_rect(bounds: &Bounds, img_w: i32, img_h: i32) -> Option<(i32, i32, i32, i32)> {
    if img_w <= 0 || img_h <= 0 || bounds.width <= 0 || bounds.height <= 0 {
        return None;
    }
    let bx1 = bounds.x.saturating_add(bounds.width);
    let by1 = bounds.y.saturating_add(bounds.height);
    // Reject elements strictly outside the image bounds (e.g., off-screen carousels).
    if bx1 <= 0 || by1 <= 0 || bounds.x >= img_w || bounds.y >= img_h {
        return None;
    }
    let x0 = bounds.x.clamp(0, img_w - 1);
    let y0 = bounds.y.clamp(0, img_h - 1);
    let x1 = bx1.saturating_sub(1).clamp(0, img_w - 1);
    let y1 = by1.saturating_sub(1).clamp(0, img_h - 1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

fn pick_outline_font(fonts: &(Option<FontVec>, Option<FontVec>), ch: char) -> Option<&FontVec> {
    let (primary, cjk) = fonts;
    if !ch.is_ascii() {
        if let Some(f) = cjk.as_ref()
            && f.glyph_id(ch).0 != 0
        {
            return Some(f);
        }
        if let Some(f) = primary.as_ref()
            && f.glyph_id(ch).0 != 0
        {
            return Some(f);
        }
    } else if let Some(f) = primary.as_ref()
        && f.glyph_id(ch).0 != 0
    {
        return Some(f);
    } else if let Some(f) = cjk.as_ref()
        && f.glyph_id(ch).0 != 0
    {
        return Some(f);
    }
    primary.as_ref().or(cjk.as_ref())
}

fn measure_outline_text(
    fonts: &(Option<FontVec>, Option<FontVec>),
    px_size: f32,
    text: &str,
) -> (i32, i32) {
    if (fonts.0.is_none() && fonts.1.is_none()) || text.is_empty() {
        return (0, px_size.ceil() as i32);
    }
    let scale = PxScale::from(px_size);
    let mut pen_x = 0.0f32;
    let mut max_ascent = 0.0f32;
    let mut min_descent = 0.0f32;
    for ch in text.chars() {
        if let Some(f) = pick_outline_font(fonts, ch) {
            let sf = f.as_scaled(scale);
            pen_x += sf.h_advance(sf.glyph_id(ch));
            max_ascent = max_ascent.max(sf.ascent());
            min_descent = min_descent.min(sf.descent());
        }
    }
    let h = (max_ascent - min_descent).max(px_size).ceil() as i32;
    (pen_x.ceil() as i32, h)
}

#[allow(clippy::too_many_arguments)]
fn draw_outline_text(
    img: &mut RgbaImage,
    fonts: &(Option<FontVec>, Option<FontVec>),
    x0: i32,
    y0: i32,
    text: &str,
    px_size: f32,
    max_x: i32,
    color: Rgba<u8>,
) {
    if (fonts.0.is_none() && fonts.1.is_none()) || text.is_empty() {
        return;
    }
    let scale = PxScale::from(px_size);
    let mut max_ascent = 0.0f32;
    for ch in text.chars() {
        if let Some(f) = pick_outline_font(fonts, ch) {
            max_ascent = max_ascent.max(f.as_scaled(scale).ascent());
        }
    }
    let baseline_y = y0 as f32 + max_ascent;
    let mut pen_x = x0 as f32;
    for ch in text.chars() {
        let Some(f) = pick_outline_font(fonts, ch) else {
            continue;
        };
        let sf = f.as_scaled(scale);
        let gid = sf.glyph_id(ch);
        let adv = sf.h_advance(gid);
        if (pen_x + adv).ceil() as i32 > max_x {
            break;
        }
        let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
        if let Some(outlined) = f.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let alpha = (cov * f32::from(color[3])).round().clamp(0.0, 255.0) as u8;
                if alpha > 8 {
                    alpha_blend_pixel(
                        img,
                        bb.min.x as i32 + gx as i32,
                        bb.min.y as i32 + gy as i32,
                        Rgba([color[0], color[1], color[2], alpha]),
                    );
                }
            });
        }
        pen_x += adv;
    }
}

fn rects_overlap_i32(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> bool {
    a.0 <= b.2 && a.2 >= b.0 && a.1 <= b.3 && a.3 >= b.1
}

/// Render an AX wireframe overlay directly onto an [`RgbaImage`].
///
/// Returns the number of elements drawn.
pub fn render_ax_wireframe_rgba(
    img: &mut RgbaImage,
    elements: &[UiElement],
    config: &WireframeConfig,
) -> usize {
    let img_w = img.width() as i32;
    let img_h = img.height() as i32;
    if img_w == 0 || img_h == 0 {
        return 0;
    }

    let dark_bg = mean_luma_rgba(img) < 128.0;
    // Scale visual strokes and fonts automatically on @2x/@3x/iPad resolutions.
    let res_mult = ((img_w.max(img_h) as f32) / 900.0).clamp(1.0, 3.0);
    let font_scale = ((config.font_scale.max(1) as f32 * res_mult).round() as i32).max(1);
    let border_w = ((config.border_width.max(1) as f32 * res_mult.sqrt()).round() as i32).max(1);
    let tick_len = ((config.corner_tick_len.max(4) as f32 * res_mult.sqrt()).round() as i32).max(4);
    let outline_fonts = load_som_fonts();
    let label_px = (7.0 * font_scale as f32).clamp(13.0, 42.0);
    let pill_text_color = WireframeRole::pill_text_color(dark_bg);
    let label_text_color = if dark_bg {
        Rgba([245, 248, 255, 255])
    } else {
        Rgba([18, 22, 28, 255])
    };
    let label_bg_color = if dark_bg {
        Rgba([12, 16, 24, 210])
    } else {
        Rgba([245, 247, 250, 220])
    };

    let banner_h = if config.draw_header_banner {
        let banner_text = "PROTECTED SCREEN WIREFRAME (AX)";
        let banner_scale = font_scale.min(3);
        let (_, text_h) = measure_bitmap_text(banner_text, banner_scale);
        let bh = text_h + 8;
        let banner_bg = if dark_bg {
            Rgba([24, 32, 48, 235])
        } else {
            Rgba([225, 232, 245, 235])
        };
        let banner_fg = if dark_bg {
            Rgba([0, 229, 255, 255])
        } else {
            Rgba([0, 82, 204, 255])
        };
        fill_rect(img, 0, 0, img_w - 1, (bh - 1).min(img_h - 1), banner_bg);
        draw_bitmap_text(img, 8, 4, banner_text, banner_scale, img_w - 8, banner_fg);
        bh
    } else {
        0
    };

    // Draw larger containers first so nested interactive children render on top (Z-order fix).
    type DrawOrderItem = (usize, (i32, i32, i32, i32), i64);
    let mut order: Vec<DrawOrderItem> = elements
        .iter()
        .enumerate()
        .filter_map(|(idx, el)| {
            let rect = clamped_rect(&el.bounds, img_w, img_h)?;
            let area = i64::from(rect.2 - rect.0 + 1) * i64::from(rect.3 - rect.1 + 1);
            Some((idx, rect, area))
        })
        .collect();
    order.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut placed_pills: Vec<(i32, i32, i32, i32)> = Vec::with_capacity(order.len());
    let mut drawn = 0usize;
    for (idx, (x0, y0, x1, y1), _) in order {
        let el = &elements[idx];
        let role = classify_wireframe_role(&el.role);
        let stroke = role.stroke_color(dark_bg);
        let fill = role.fill_color(dark_bg);

        // 1. Subtle interior tint + crisp bounding box + thicker corner ticks.
        fill_rect(img, x0, y0, x1, y1, fill);
        stroke_rect(img, x0, y0, x1, y1, border_w, stroke);
        draw_corner_ticks(img, (x0, y0, x1, y1), tick_len, border_w + 1, stroke);

        // 2. `@eN` tag pill clamped within `[0, img_w)` and below `banner_h`, avoiding collisions.
        let tag = format_ref_tag(&el.ref_id, idx);
        let (tag_w, tag_h) = measure_bitmap_text(&tag, font_scale);
        let pad_x = 3 * font_scale;
        let pad_y = 2 * font_scale;
        let pill_w = tag_w + pad_x * 2;
        let pill_h = tag_h + pad_y * 2;
        let max_px0 = (img_w - pill_w).max(0);
        let min_py0 = banner_h.min((img_h - pill_h).max(0));
        let max_py0 = (img_h - pill_h).max(min_py0);

        let candidates = [
            (x0.clamp(0, max_px0), (y0 - pill_h).clamp(min_py0, max_py0)),
            (x0.clamp(0, max_px0), y0.clamp(min_py0, max_py0)),
            (
                (x1 - pill_w + 1).clamp(0, max_px0),
                y0.clamp(min_py0, max_py0),
            ),
            (
                x0.clamp(0, max_px0),
                (y1 - pill_h + 1).clamp(min_py0, max_py0),
            ),
        ];
        let (pill_x0, pill_y0) = candidates
            .iter()
            .copied()
            .find(|&(px, py)| {
                let rect = (
                    px,
                    py,
                    (px + pill_w - 1).min(img_w - 1),
                    (py + pill_h - 1).min(img_h - 1),
                );
                !placed_pills.iter().any(|&p| rects_overlap_i32(p, rect))
            })
            .unwrap_or(candidates[0]);
        let pill_x1 = (pill_x0 + pill_w - 1).min(img_w - 1);
        let pill_y1 = (pill_y0 + pill_h - 1).min(img_h - 1);
        placed_pills.push((pill_x0, pill_y0, pill_x1, pill_y1));

        fill_rect(img, pill_x0, pill_y0, pill_x1, pill_y1, stroke);
        draw_bitmap_text(
            img,
            pill_x0 + pad_x,
            pill_y0 + pad_y,
            &tag,
            font_scale,
            pill_x1 + 1,
            pill_text_color,
        );

        // 3. Label inside the box (OTP/SecureTextField scrubbed; uses CJK-capable outline fonts when available).
        if let Some(raw_label) = element_display_label(el) {
            let label_str = format!("[{}] {}", role.short_tag(), raw_label);
            let has_outline = outline_fonts.0.is_some() || outline_fonts.1.is_some();
            let use_outline = has_outline && !label_str.is_ascii();
            let (lw, lh) = if use_outline {
                measure_outline_text(outline_fonts, label_px, &label_str)
            } else {
                measure_bitmap_text(&label_str, font_scale)
            };
            let box_w = x1 - x0 + 1;
            let box_h = y1 - y0 + 1;
            let text_x = x0 + border_w + 4;
            let text_y = if pill_y0 >= y0 && pill_y0 <= y0 + pill_h && box_h > pill_h + lh + 6 {
                pill_y1 + 3
            } else {
                y0 + ((box_h - lh) / 2).max(border_w + 2)
            };
            let avail_w = (x1 - border_w - 2) - text_x;
            if avail_w >= 6 * font_scale && text_y + lh <= y1 {
                let bg_x1 = (text_x + lw + 4).min(x1 - border_w);
                let bg_y1 = (text_y + lh + 2).min(y1 - border_w);
                if box_w > 12 {
                    fill_rect(img, text_x - 2, text_y - 2, bg_x1, bg_y1, label_bg_color);
                }
                if use_outline {
                    draw_outline_text(
                        img,
                        outline_fonts,
                        text_x,
                        text_y,
                        &label_str,
                        label_px,
                        x1 - border_w,
                        label_text_color,
                    );
                } else {
                    draw_bitmap_text(
                        img,
                        text_x,
                        text_y,
                        &label_str,
                        font_scale,
                        x1 - border_w,
                        label_text_color,
                    );
                }
            }
        }

        drawn += 1;
    }

    let _ = OTP_REDACTED_PLACEHOLDER;
    drawn
}

/// Detect blank/protected-screen state on `img` and synthesize an AX wireframe overlay
/// when triggered (or when `config.force_synthesize` is `true`).
pub fn synthesize_ax_wireframe_image(
    img: &DynamicImage,
    elements: &[UiElement],
    config: &WireframeConfig,
) -> VisionResult<(DynamicImage, WireframeReport)> {
    let rgb = img.to_rgb8();
    let status = detect_drm_blank_screen(&rgb, elements, config)?;
    if !status.should_synthesize {
        return Ok((
            img.clone(),
            WireframeReport {
                is_blank_frame: status.is_blank_frame,
                is_black_frame: status.is_black_frame,
                labeled_element_count: status.labeled_element_count,
                synthesized: false,
                drawn_elements: 0,
            },
        ));
    }

    let mut rgba = img.to_rgba8();
    let drawn = render_ax_wireframe_rgba(&mut rgba, elements, config);
    tracing::debug!(
        drawn_elements = drawn,
        labeled_elements = status.labeled_element_count,
        is_black = status.is_black_frame,
        "synthesized AX wireframe overlay on protected blank screen"
    );

    Ok((
        DynamicImage::ImageRgba8(rgba),
        WireframeReport {
            is_blank_frame: status.is_blank_frame,
            is_black_frame: status.is_black_frame,
            labeled_element_count: status.labeled_element_count,
            synthesized: true,
            drawn_elements: drawn,
        },
    ))
}

/// Decode a screenshot, detect whether it is a capture-protected blank frame with
/// `>= min_labeled_elements` labeled AX elements, and return PNG bytes with the
/// synthesized AX wireframe overlay (or the original PNG bytes if not triggered).
pub fn synthesize_ax_wireframe_png(
    image_bytes: &[u8],
    elements: &[UiElement],
    config: &WireframeConfig,
) -> VisionResult<(Vec<u8>, WireframeReport)> {
    let img = image::load_from_memory(image_bytes)?;
    let (out_img, report) = synthesize_ax_wireframe_image(&img, elements, config)?;
    if !report.synthesized && image_bytes.starts_with(PNG_MAGIC) {
        return Ok((image_bytes.to_vec(), report));
    }
    let mut out = Vec::new();
    out_img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn make_ax_el(
        ref_id: &str,
        role: &str,
        label: &str,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> UiElement {
        UiElement::new(
            ref_id,
            label,
            Bounds {
                x,
                y,
                width: w,
                height: h,
            },
            role,
            Some(1.0),
            "ax",
        )
    }

    fn encode_rgb_png(img: &RgbImage) -> Vec<u8> {
        let mut out = Vec::new();
        DynamicImage::ImageRgb8(img.clone())
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode png");
        out
    }

    #[test]
    fn classifies_wireframe_roles_with_distinct_colors() {
        let btn = classify_wireframe_role("XCUIElementTypeButton");
        let input = classify_wireframe_role("XCUIElementTypeSecureTextField");
        let toggle = classify_wireframe_role("XCUIElementTypeSwitch");
        let text = classify_wireframe_role("XCUIElementTypeStaticText");
        let other = classify_wireframe_role("XCUIElementTypeImage");

        assert_eq!(btn, WireframeRole::Button);
        assert_eq!(input, WireframeRole::TextField);
        assert_eq!(toggle, WireframeRole::Toggle);
        assert_eq!(text, WireframeRole::Text);
        assert_eq!(other, WireframeRole::Other);

        let dark_colors = [
            btn.stroke_color(true),
            input.stroke_color(true),
            toggle.stroke_color(true),
            text.stroke_color(true),
            other.stroke_color(true),
        ];
        for i in 0..dark_colors.len() {
            for j in (i + 1)..dark_colors.len() {
                assert_ne!(dark_colors[i], dark_colors[j]);
            }
        }
    }

    #[test]
    fn synthesizes_wireframe_on_black_drm_screen_with_three_or_more_ax_elements() {
        let black = RgbImage::from_pixel(390, 844, Rgb([0, 0, 0]));
        let png = encode_rgb_png(&black);
        let elements = vec![
            make_ax_el(
                "e1",
                "XCUIElementTypeStaticText",
                "Transfer Amount",
                24,
                90,
                340,
                40,
            ),
            make_ax_el(
                "e2",
                "XCUIElementTypeTextField",
                "Account Number",
                24,
                160,
                340,
                56,
            ),
            make_ax_el(
                "e3",
                "XCUIElementTypeSwitch",
                "Save Favorite",
                24,
                250,
                340,
                48,
            ),
            make_ax_el("e4", "XCUIElementTypeButton", "Confirm", 24, 340, 340, 60),
        ];

        let (out_png, report) =
            synthesize_ax_wireframe_png(&png, &elements, &WireframeConfig::default())
                .expect("synthesize wireframe");

        assert!(report.is_blank_frame);
        assert!(report.is_black_frame);
        assert_eq!(report.labeled_element_count, 4);
        assert!(report.synthesized);
        assert_eq!(report.drawn_elements, 4);

        let decoded = image::load_from_memory(&out_png)
            .expect("decode synthesized png")
            .to_rgb8();
        assert_eq!(decoded.dimensions(), (390, 844));
        // Synthesized frame must no longer be blank/black!
        assert!(!is_blank_frame(&decoded, DEFAULT_WIREFRAME_IGNORE_TOP_RATIO).unwrap());
        assert!(!is_black_frame(&decoded, DEFAULT_WIREFRAME_IGNORE_TOP_RATIO).unwrap());

        // Verify role-colored border pixels exist on the Button box (`Confirm`).
        let btn_color = WireframeRole::Button.stroke_color(true);
        let border_px = *decoded.get_pixel(24, 399);
        assert_eq!(border_px, Rgb([btn_color[0], btn_color[1], btn_color[2]]));

        // Verify TextField border color differs from Button border color.
        let tf_color = WireframeRole::TextField.stroke_color(true);
        let tf_border_px = *decoded.get_pixel(24, 215);
        assert_eq!(tf_border_px, Rgb([tf_color[0], tf_color[1], tf_color[2]]));
    }

    #[test]
    fn synthesizes_high_contrast_wireframe_on_white_monochrome_screen() {
        let white = RgbImage::from_pixel(320, 480, Rgb([255, 255, 255]));
        let png = encode_rgb_png(&white);
        let elements = vec![
            make_ax_el("e1", "button", "Pay Now", 20, 80, 280, 50),
            make_ax_el("e2", "text_field", "Card PIN", 20, 160, 280, 50),
            make_ax_el("e3", "toggle", "Remember", 20, 240, 280, 50),
        ];

        let (out_png, report) =
            synthesize_ax_wireframe_png(&png, &elements, &WireframeConfig::default())
                .expect("synthesize wireframe on white");

        assert!(report.is_blank_frame);
        assert!(!report.is_black_frame);
        assert!(report.synthesized);
        assert_eq!(report.drawn_elements, 3);

        let decoded = image::load_from_memory(&out_png)
            .expect("decode white wireframe png")
            .to_rgb8();
        let light_btn = WireframeRole::Button.stroke_color(false);
        assert_eq!(
            *decoded.get_pixel(20, 129),
            Rgb([light_btn[0], light_btn[1], light_btn[2]])
        );
    }

    #[test]
    fn skips_synthesis_when_fewer_than_three_labeled_elements() {
        let black = RgbImage::from_pixel(200, 300, Rgb([0, 0, 0]));
        let png = encode_rgb_png(&black);
        let elements = vec![
            make_ax_el("e1", "button", "OK", 20, 50, 100, 40),
            make_ax_el("e2", "button", "Cancel", 20, 110, 100, 40),
            make_ax_el("e3", "text", "   ", 20, 170, 100, 40), // blank label does not count
        ];

        let (out_png, report) =
            synthesize_ax_wireframe_png(&png, &elements, &WireframeConfig::default())
                .expect("skip wireframe");

        assert!(report.is_blank_frame);
        assert_eq!(report.labeled_element_count, 2);
        assert!(!report.synthesized);
        assert_eq!(report.drawn_elements, 0);
        assert_eq!(out_png, png);
    }

    #[test]
    fn wireframe_scrubs_secure_and_otp_values_and_ignores_offscreen_elements() {
        let mut sec = make_ax_el("e1", "XCUIElementTypeSecureTextField", "", 20, 80, 200, 44);
        sec.value = Some("482913".into());
        let label = element_display_label(&sec).unwrap();
        assert!(!label.contains("482913"), "secure value leaked: {label}");
        assert_eq!(label, "[REDACTED]");

        let otp_el = make_ax_el("e2", "text", "인증번호 482913", 20, 140, 200, 40);
        let scrubbed = element_display_label(&otp_el).unwrap();
        assert!(
            !scrubbed.contains("482913"),
            "OTP leaked in wireframe: {scrubbed}"
        );

        // Off-screen elements must NOT trigger synthesis on a black screen.
        let black = RgbImage::from_pixel(390, 844, Rgb([0, 0, 0]));
        let offscreen = vec![
            make_ax_el("e1", "button", "A", 1000, 100, 80, 40),
            make_ax_el("e2", "button", "B", 1000, 200, 80, 40),
            make_ax_el("e3", "button", "C", 1000, 300, 80, 40),
            make_ax_el("e4", "button", "D", 1000, 400, 80, 40),
        ];
        let status =
            detect_drm_blank_screen(&black, &offscreen, &WireframeConfig::default()).unwrap();
        assert_eq!(status.labeled_element_count, 0);
        assert!(!status.should_synthesize);
    }

    #[test]
    fn skips_synthesis_on_non_blank_rich_screenshot() {
        // Checkerboard pattern with high variance (normal visible app screen).
        let mut rich = RgbImage::new(200, 300);
        for y in 0u32..300 {
            for x in 0u32..200 {
                let c = if ((x / 10) + (y / 10)).is_multiple_of(2) {
                    Rgb([30, 60, 180])
                } else {
                    Rgb([240, 240, 240])
                };
                rich.put_pixel(x, y, c);
            }
        }
        let png = encode_rgb_png(&rich);
        let elements = vec![
            make_ax_el("e1", "button", "Home", 10, 40, 180, 40),
            make_ax_el("e2", "button", "Search", 10, 100, 180, 40),
            make_ax_el("e3", "button", "Profile", 10, 160, 180, 40),
        ];

        let (out_png, report) =
            synthesize_ax_wireframe_png(&png, &elements, &WireframeConfig::default())
                .expect("skip rich screen");

        assert!(!report.is_blank_frame);
        assert_eq!(report.labeled_element_count, 3);
        assert!(!report.synthesized);
        assert_eq!(report.drawn_elements, 0);
        assert_eq!(out_png, png);
    }

    #[test]
    fn skips_synthesis_when_only_status_bar_elements_exist_on_blank_frame() {
        // 1206x2622 iPhone 17 Pro black splash frame with ONLY the 4 iOS status-bar items
        // inside the top 6% band (`y < 157`). Must NOT trigger a false-positive DRM wireframe.
        let black = RgbImage::from_pixel(1206, 2622, Rgb([0, 0, 0]));
        let status_bar_only = vec![
            make_ax_el("e1", "text", "10:35 AM", 96, 62, 160, 44),
            make_ax_el("e2", "text", "Cellular", 880, 62, 70, 44),
            make_ax_el("e3", "text", "Wi-Fi", 960, 62, 64, 44),
            make_ax_el("e4", "text", "100% battery power", 1040, 62, 92, 44),
        ];

        let status = detect_drm_blank_screen(&black, &status_bar_only, &WireframeConfig::default())
            .expect("detect status-bar-only blank screen");
        assert!(status.is_blank_frame);
        assert!(status.is_black_frame);
        assert_eq!(status.labeled_element_count, 0);
        assert!(!status.should_synthesize);
    }
}
