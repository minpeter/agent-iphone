//! Pure-Rust `#3A5CFF` Electric Cobalt Set-of-Mark (`0001..00NN`) renderer,
//! pixel coordinate grid overlay, and compact MCP inline JPEG/PNG encoder.

use std::io::Cursor;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use base64::Engine;
use image::{
    DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage, codecs::jpeg::JpegEncoder,
    imageops::FilterType,
};
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::UiElement;

/// Editorial Cobalt Set-of-Mark palette (`#3A5CFF`).
pub const SOM_COBALT: Rgba<u8> = Rgba([58, 92, 255, 255]);
pub const SOM_COBALT_LINE: Rgba<u8> = Rgba([58, 92, 255, 238]);
pub const SOM_SWITCH_ON: Rgba<u8> = Rgba([16, 138, 72, 255]);
pub const SOM_SWITCH_OFF: Rgba<u8> = Rgba([71, 85, 105, 255]);
pub const SOM_WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);

pub const DEFAULT_INLINE_IMAGE_FORMAT: &str = "jpeg";
pub const DEFAULT_INLINE_IMAGE_MAX_DIM: u32 = 1024;
pub const DEFAULT_INLINE_IMAGE_QUALITY: u8 = 82;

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

fn load_system_font(candidates: &[&str]) -> Option<FontVec> {
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            if let Ok(font) = FontVec::try_from_vec(bytes) {
                return Some(font);
            }
        }
    }
    None
}

fn load_som_fonts() -> (Option<FontVec>, Option<FontVec>) {
    let mono = load_system_font(&[
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf",
        "/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Monaco.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]);
    let ko = load_system_font(&[
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "C:/Windows/Fonts/malgun.ttf",
    ]);
    (mono, ko)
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

fn measure_text(
    text: &str,
    font_size: f32,
    mono: Option<&FontVec>,
    ko: Option<&FontVec>,
) -> (i32, i32) {
    if mono.is_none() && ko.is_none() {
        let px_scale = (font_size / 8.0).round().max(1.0) as i32;
        let w = (text.chars().count() as i32) * (6 * px_scale);
        let h = 7 * px_scale;
        return (w.max(1), h.max(7));
    }
    let scale = PxScale::from(font_size);
    let mut total_w = 0.0f32;
    let mut max_h = font_size;
    for ch in text.chars() {
        let font = if ch.is_ascii() {
            mono.or(ko)
        } else {
            ko.or(mono)
        };
        if let Some(f) = font {
            let sf = f.as_scaled(scale);
            let gid = sf.glyph_id(ch);
            total_w += sf.h_advance(gid);
            max_h = max_h.max(sf.height());
        }
    }
    (total_w.ceil() as i32, max_h.ceil() as i32)
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    text: &str,
    font_size: f32,
    color: Rgba<u8>,
    mono: Option<&FontVec>,
    ko: Option<&FontVec>,
) {
    if mono.is_none() && ko.is_none() {
        let px_scale = (font_size / 8.0).round().max(1.0) as i32;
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
    let mut cursor_x = x0 as f32;
    for ch in text.chars() {
        let font = if ch.is_ascii() {
            mono.or(ko)
        } else {
            ko.or(mono)
        };
        let Some(f) = font else { continue };
        let sf = f.as_scaled(scale);
        let gid = sf.glyph_id(ch);
        let baseline_y = y0 as f32 + sf.ascent();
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
/// aligned 1:1 with `@e1..@eN` elements.
pub fn draw_som_markup(image_bytes: &[u8], elements: &[UiElement]) -> VisionResult<Vec<u8>> {
    let mut canvas = image::load_from_memory(image_bytes)?.to_rgba8();
    let (width, height) = (canvas.width() as i32, canvas.height() as i32);

    let scale_f = (height as f32 / 1360.0).max(1.0);
    let font_size = (12.0 * scale_f).round().max(11.0);
    let line_w = (1.35 * scale_f).round().max(1.0) as i32;
    let pad_box = (3.0 * scale_f).round().max(2.0) as i32;
    let pad_x = (6.0 * scale_f).round().max(4.0) as i32;
    let pad_y = (3.0 * scale_f).round().max(2.0) as i32;

    let (mono, ko) = load_som_fonts();
    let mut box_coords: Vec<(&UiElement, i32, i32, i32, i32)> = Vec::new();

    let is_switch_like = |el: &UiElement| -> bool {
        if el.role.eq_ignore_ascii_case("switch") {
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
            continue;
        }
        stroke_rect(&mut canvas, x0, y0, x1, y1, line_w, SOM_COBALT_LINE);
        box_coords.push((el, x0, y0, x1, y1));
    }

    let mut placed_tabs: Vec<(i32, i32, i32, i32)> = Vec::new();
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

    for (own_idx, &(el, x0, y0, _x1, y1)) in box_coords.iter().enumerate() {
        let digits: String = el.ref_id.chars().filter(|c| c.is_ascii_digit()).collect();
        let code = if let Ok(n) = digits.parse::<u32>() {
            format!("{n:04}")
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
        let full_text = format!("{code} {clean_lbl}{role_suffix}")
            .trim()
            .to_string();
        let compact_text = code.clone();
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
        let (tw_sw, th_sw) = measure_text(&switch_badge_text, font_size, mono.as_ref(), ko.as_ref());
        let (sww, swh) = (tw_sw + pad_x * 2, th_sw + pad_y * 2);

        let tx_f = x0.min((width - fw - 1).max(1));
        let tx_c = x0.min((width - cw - 1).max(1));
        let ty_top_f = if y0 - fh >= 1 { y0 - fh } else { y0 };
        let ty_top_c = if y0 - ch_h >= 1 { y0 - ch_h } else { y0 };
        let ty_bot_f = y1.min(height - fh - 1);
        let ty_bot_c = y1.min(height - ch_h - 1);

        let mut candidates = Vec::with_capacity(9);
        // For toggle switches (and right-aligned switch-shaped pills), prefer placing a compact
        // state badge ("0018 OFF" / "0016 ON", or numeric "0018" when state is unknown) to the
        // LEFT in the clean row gutter so the green/gray pill remains 100% visible and adjacent
        // stacked switches never collide vertically.
        if is_switch_like(el) && x0 >= sww + 5 {
            let cy_mid = ((y0 + y1) - swh) / 2;
            let ty_mid = cy_mid.clamp(1, (height - swh - 1).max(1));
            candidates.push((
                switch_badge_text.as_str(),
                (x0 - sww - 3, ty_mid, x0 - 3, ty_mid + swh),
                true,
            ));
        }
        if is_switch_like(el) && switch_state.is_some() && x0 >= cw + 5 {
            let cy_mid = ((y0 + y1) - ch_h) / 2;
            let ty_mid = cy_mid.clamp(1, (height - ch_h - 1).max(1));
            candidates.push((
                compact_text.as_str(),
                (x0 - cw - 3, ty_mid, x0 - 3, ty_mid + ch_h),
                true,
            ));
        }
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
        if is_switch_like(el) && switch_state.is_some() {
            let tx_sw = x0.min((width - sww - 1).max(1));
            let ty_top_sw = if y0 - swh >= 1 { y0 - swh } else { y0 };
            let ty_bot_sw = y1.min(height - swh - 1);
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

        let mut chosen_txt = compact_text.as_str();
        let mut chosen_box = (tx_c, ty_top_c, tx_c + cw, ty_top_c + ch_h);
        for (txt, cbox, check_box) in candidates {
            if overlaps_placed(cbox, &placed_tabs) {
                continue;
            }
            if check_box && covers_other(cbox, own_idx) {
                continue;
            }
            chosen_txt = txt;
            chosen_box = cbox;
            break;
        }

        placed_tabs.push(chosen_box);
        fill_rect(
            &mut canvas,
            chosen_box.0,
            chosen_box.1,
            chosen_box.2,
            chosen_box.3,
            badge_bg,
        );
        draw_text(
            &mut canvas,
            chosen_box.0 + pad_x,
            chosen_box.1 + pad_y,
            chosen_txt,
            font_size,
            SOM_WHITE,
            mono.as_ref(),
            ko.as_ref(),
        );
    }

    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Overlay a translucent pixel coordinate grid (`step` px spacing) onto PNG bytes.
pub fn draw_coordinate_grid(image_bytes: &[u8], step: u32) -> VisionResult<Vec<u8>> {
    if step == 0 {
        return Err(VisionError::InvalidParams(
            "grid_step must be > 0".to_string(),
        ));
    }
    let mut canvas = image::load_from_memory(image_bytes)?.to_rgba8();
    let (w, h) = (canvas.width() as i32, canvas.height() as i32);
    let step_i = step as i32;
    let line_color = Rgba([0, 195, 255, 110]);
    let badge_bg = Rgba([0, 0, 0, 180]);
    let badge_fg = Rgba([255, 255, 255, 245]);
    let (mono, _) = load_som_fonts();
    let font_size = ((h as f32 / 1360.0).max(1.0) * 14.0).round();

    let mut x = step_i;
    while x < w {
        fill_rect(&mut canvas, x, 0, x, h - 1, line_color);
        let lbl = x.to_string();
        let (tw, th) = measure_text(&lbl, font_size, mono.as_ref(), None);
        fill_rect(
            &mut canvas,
            x + 2,
            2,
            (x + tw + 8).min(w - 1),
            th + 6,
            badge_bg,
        );
        draw_text(
            &mut canvas,
            x + 5,
            4,
            &lbl,
            font_size,
            badge_fg,
            mono.as_ref(),
            None,
        );
        x += step_i;
    }

    let mut y = step_i;
    while y < h {
        fill_rect(&mut canvas, 0, y, w - 1, y, line_color);
        let lbl = y.to_string();
        let (tw, th) = measure_text(&lbl, font_size, mono.as_ref(), None);
        fill_rect(
            &mut canvas,
            2,
            y + 2,
            tw + 8,
            (y + th + 6).min(h - 1),
            badge_bg,
        );
        draw_text(
            &mut canvas,
            5,
            y + 4,
            &lbl,
            font_size,
            badge_fg,
            mono.as_ref(),
            None,
        );
        y += step_i;
    }

    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(canvas)
        .to_rgb8()
        .write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Encode raw screenshot bytes into a compact MCP inline image block (JPEG max_dim=1024 q=82 or PNG).
pub fn encode_inline_image(
    raw_bytes: &[u8],
    image_format: &str,
    max_dim: Option<u32>,
    target_size: Option<(u32, u32)>,
    quality: u8,
) -> VisionResult<InlineImageBlock> {
    let mut img = image::load_from_memory(raw_bytes)?;
    let (w, h) = img.dimensions();

    if let Some((tw, th)) = target_size
        && tw > 0
        && th > 0
        && (w, h) != (tw, th)
    {
        img = img.resize_exact(tw, th, FilterType::Lanczos3);
    } else if let Some(md) = max_dim
        && md > 0
        && w.max(h) > md
    {
        let scale = f64::from(md) / f64::from(w.max(h));
        let nw = (f64::from(w) * scale).round().max(1.0) as u32;
        let nh = (f64::from(h) * scale).round().max(1.0) as u32;
        img = img.resize_exact(nw, nh, FilterType::Lanczos3);
    }

    let fmt = image_format.trim().to_ascii_lowercase();
    let mut buf = Vec::new();
    let mime_type = if fmt == "png" || fmt == "image/png" {
        let mut cursor = Cursor::new(&mut buf);
        img.write_to(&mut cursor, ImageFormat::Png)?;
        "image/png"
    } else {
        let rgb = img.to_rgb8();
        let q = quality.clamp(1, 100);
        let mut enc = JpegEncoder::new_with_quality(&mut buf, q);
        enc.encode_image(&rgb)?;
        "image/jpeg"
    };

    Ok(InlineImageBlock {
        block_type: "image".to_string(),
        data: base64::engine::general_purpose::STANDARD.encode(&buf),
        mime_type: mime_type.to_string(),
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

        let sw_on = Bounds { x: 310, y: 260, width: 52, height: 30 };
        let sw_off = Bounds { x: 310, y: 340, width: 52, height: 30 };
        let mut el_on = UiElement::new("@e1", "Wi-Fi (ON)", sw_on, "switch", Some(92.0), "aether-ui");
        el_on.value = Some("on".to_string());
        let mut el_off = UiElement::new("@e2", "VPN (OFF)", sw_off, "switch", Some(92.0), "aether-ui");
        el_off.value = Some("off".to_string());

        let som_png = draw_som_markup(&png, &[el_on, el_off]).unwrap();
        let out = image::load_from_memory(&som_png).unwrap().to_rgb8();

        let mut on_emerald = 0usize;
        for y in (sw_on.y - 6)..(sw_on.y + sw_on.height + 6) {
            for x in (sw_on.x - 95)..(sw_on.x - 4) {
                let p = out.get_pixel(x as u32, y as u32);
                if p[0] == SOM_SWITCH_ON[0] && p[1] == SOM_SWITCH_ON[1] && p[2] == SOM_SWITCH_ON[2] {
                    on_emerald += 1;
                }
            }
        }
        let mut off_slate = 0usize;
        for y in (sw_off.y - 6)..(sw_off.y + sw_off.height + 6) {
            for x in (sw_off.x - 95)..(sw_off.x - 4) {
                let p = out.get_pixel(x as u32, y as u32);
                if p[0] == SOM_SWITCH_OFF[0] && p[1] == SOM_SWITCH_OFF[1] && p[2] == SOM_SWITCH_OFF[2] {
                    off_slate += 1;
                }
            }
        }
        assert!(on_emerald > 40, "expected emerald ON badge left of sw_on, got {on_emerald}");
        assert!(off_slate > 40, "expected slate OFF badge left of sw_off, got {off_slate}");
    }
}
