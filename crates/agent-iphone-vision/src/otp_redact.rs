//! CJK + English OTP / verification-code bounding-box screenshot redaction.
//!
//! Detects one-time passcodes and verification codes in UI elements (OCR or AX)
//! using both inline keyword+code matching and spatial proximity to OTP context
//! labels, then paints solid black redaction rectangles directly onto the
//! screenshot pixels before any image leaves the host.
//!
//! Security invariant: raw OTP digits are NEVER logged or stored in the
//! returned [`OtpRedactionReport`].

use std::io::Cursor;
use std::sync::OnceLock;

use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::VisionResult;
use crate::ocr::{Bounds, UiElement};

/// Default outward padding (in pixels) added around each redacted OTP bounding box.
pub const DEFAULT_OTP_REDACT_PADDING_PX: i32 = 6;

/// Default maximum Euclidean edge-to-edge distance (in pixels) between an OTP
/// context label (e.g. `"인증번호"`) and a standalone 4–8 digit numeric element.
pub const DEFAULT_OTP_CONTEXT_RADIUS_PX: i32 = 220;

/// Replacement token used when scrubbing OTP digits from reported text.
pub const OTP_REDACTED_PLACEHOLDER: &str = "[REDACTED_OTP]";

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Configuration for OTP bounding-box detection and screenshot redaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OtpRedactionConfig {
    /// Extra pixels painted around each matched bounding box on all 4 sides.
    pub padding_px: i32,
    /// Spatial proximity radius (pixels) for pairing standalone numeric codes
    /// with a nearby OTP keyword element.
    pub context_radius_px: i32,
    /// When `true`, also redact the OTP context label element itself when a
    /// nearby numeric code is matched. Defaults to `false`.
    pub redact_context_element: bool,
}

impl Default for OtpRedactionConfig {
    fn default() -> Self {
        Self {
            padding_px: DEFAULT_OTP_REDACT_PADDING_PX,
            context_radius_px: DEFAULT_OTP_CONTEXT_RADIUS_PX,
            redact_context_element: false,
        }
    }
}

/// Why an element was selected for OTP screenshot redaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OtpMatchReason {
    /// Element text contains both an OTP/verification keyword and a 4–8 digit code.
    InlineKeywordAndCode,
    /// Element contains a 4–8 digit code spatially near an OTP keyword element.
    NearKeywordContext,
    /// Element role/identifier indicates an OTP or passcode input containing digits.
    SecureOtpField,
}

/// Metadata for a single redacted bounding box (never contains raw OTP digits).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedBox {
    pub ref_id: String,
    /// Original element bounding box before padding/clamping.
    pub original_bounds: Bounds,
    /// Actual solid-black rectangle painted onto the image (padded & clamped).
    pub bounds: Bounds,
    pub reason: OtpMatchReason,
    /// Element text with all candidate OTP digits replaced by `[REDACTED_OTP]`.
    pub scrubbed_text: String,
}

/// Summary of OTP redaction applied to a screenshot.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OtpRedactionReport {
    pub redacted_count: usize,
    pub redacted_boxes: Vec<RedactedBox>,
    pub scrubbed_texts: Vec<String>,
}

impl OtpRedactionReport {
    /// Returns `true` if at least one OTP bounding box was redacted.
    pub fn has_redactions(&self) -> bool {
        self.redacted_count > 0
    }
}

/// Pure detection result before painting onto an image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtpDetection {
    pub element_index: usize,
    pub ref_id: String,
    pub bounds: Bounds,
    pub reason: OtpMatchReason,
    pub scrubbed_text: String,
}

fn otp_keyword_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)(?:",
            // Korean OTP / verification keywords
            r"인증번호|보안코드|확인코드|인증코드|일회용\s*비밀번호|일회용\s*번호|승인번호|본인확인\s*코드|2단계\s*인증",
            r"|",
            // Japanese / Chinese CJK OTP keywords
            r"認証コード|確認コード|ワンタイムパスワード|验证码|驗證碼|安全码|安全碼|动态密码|動態密碼",
            r"|",
            // English multi-word phrases
            r"verification\s+code|verify\s+code|security\s+code|confirmation\s+code|",
            r"auth(?:entication)?\s+code|login\s+code|sign[\s-]?in\s+code|",
            r"one[\s-]?time\s+(?:code|password|passcode)|two[\s-]?factor|passcode",
            r"|",
            // Short English acronyms with word boundaries to avoid false positives
            r"\b(?:otp|2fa|mfa)\b",
            r")"
        ))
        .expect("OTP keyword regex must compile")
    })
}

fn otp_identifier_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:one[_\-]?time[_\-]?code|otp|passcode|verification[_\-]?code|security[_\-]?code|2fa|mfa)")
            .expect("OTP identifier regex must compile")
    })
}

/// Returns `true` if `text` contains any CJK or English OTP/verification keyword.
pub fn contains_otp_keyword(text: &str) -> bool {
    !text.is_empty() && otp_keyword_regex().is_match(text)
}

/// Find byte ranges of candidate 4–8 digit numeric OTP codes in `text`.
///
/// Supports contiguous 4–8 digit runs (e.g. `482913`, `7418`, `12345678`) and
/// single-separator 6- or 8-digit grouped codes (e.g. `123-456`, `123 456`,
/// `1234-5678`, `1234 5678`). Excludes times (`12:34`), phone numbers
/// (`010-1234-5678`), and numbers longer than 8 digits.
pub fn find_otp_code_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut spans = Vec::new();
    let mut i = 0;

    while i < len {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }

        // Check left boundary: cannot immediately follow a digit or ':'.
        let left_blocked = i > 0 && (bytes[i - 1].is_ascii_digit() || bytes[i - 1] == b':');
        let start = i;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let first_end = i;
        let first_len = first_end - start;

        // Check if this is part of a hyphen/space-separated group chain.
        if !left_blocked
            && (first_len == 3 || first_len == 4)
            && first_end + 1 < len
            && (bytes[first_end] == b'-' || bytes[first_end] == b' ')
            && bytes[first_end + 1].is_ascii_digit()
        {
            let sep = bytes[first_end];
            let second_start = first_end + 1;
            let mut j = second_start;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let second_len = j - second_start;

            // If there is a third group with the same separator (e.g. phone number
            // `010-1234-5678` or date `2026-04-12`), skip the entire chain.
            if j + 1 < len && bytes[j] == sep && bytes[j + 1].is_ascii_digit() {
                let mut k = j;
                while k + 1 < len && bytes[k] == sep && bytes[k + 1].is_ascii_digit() {
                    k += 1;
                    while k < len && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                }
                i = k;
                continue;
            }

            let right_blocked = j < len && (bytes[j].is_ascii_digit() || bytes[j] == b':');
            let combined_digits = first_len + second_len;
            if !right_blocked && second_len == first_len && (6..=8).contains(&combined_digits) {
                spans.push((start, j));
                i = j;
                continue;
            }
        }

        let right_blocked =
            first_end < len && (bytes[first_end].is_ascii_digit() || bytes[first_end] == b':');
        if !left_blocked && !right_blocked && (4..=8).contains(&first_len) {
            spans.push((start, first_end));
        }
    }

    spans
}

/// Scrub all candidate 4–8 digit OTP spans in `text`, replacing them with
/// [`OTP_REDACTED_PLACEHOLDER`].
pub fn scrub_otp_text(text: &str) -> String {
    let spans = find_otp_code_spans(text);
    if spans.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end) in spans {
        if start >= cursor && end <= text.len() {
            out.push_str(&text[cursor..start]);
            out.push_str(OTP_REDACTED_PLACEHOLDER);
            cursor = end;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

fn element_combined_text(el: &UiElement) -> String {
    match el.value.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        Some(val) if el.label.trim().is_empty() => val.to_string(),
        Some(val) if val == el.label.trim() => el.label.clone(),
        Some(val) => format!("{} {}", el.label, val),
        None => el.label.clone(),
    }
}

fn is_secure_otp_field(el: &UiElement) -> bool {
    let role_lower = el.role.to_ascii_lowercase();
    let id_matches = el
        .identifier
        .as_deref()
        .is_some_and(|id| otp_identifier_regex().is_match(id));
    if id_matches {
        return true;
    }
    role_lower.contains("securetextfield")
        && (contains_otp_keyword(&el.label)
            || el
                .identifier
                .as_deref()
                .is_some_and(contains_otp_keyword))
}

/// Edge-to-edge Euclidean distance between two bounding boxes (0.0 if overlapping).
fn bounds_distance(a: &Bounds, b: &Bounds) -> f64 {
    let ax1 = a.x;
    let ay1 = a.y;
    let ax2 = a.x.saturating_add(a.width.max(0));
    let ay2 = a.y.saturating_add(a.height.max(0));

    let bx1 = b.x;
    let by1 = b.y;
    let bx2 = b.x.saturating_add(b.width.max(0));
    let by2 = b.y.saturating_add(b.height.max(0));

    let dx = if ax2 < bx1 {
        bx1 - ax2
    } else if bx2 < ax1 {
        ax1 - bx2
    } else {
        0
    };
    let dy = if ay2 < by1 {
        by1 - ay2
    } else if by2 < ay1 {
        ay1 - by2
    } else {
        0
    };
    ((f64::from(dx)).powi(2) + (f64::from(dy)).powi(2)).sqrt()
}

/// Detect UI elements whose bounding boxes contain sensitive OTP / verification codes.
pub fn detect_otp_elements(
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> Vec<OtpDetection> {
    let radius = f64::from(config.context_radius_px.max(0));

    // Precompute combined text, keyword presence, and numeric code presence.
    let texts: Vec<String> = elements.iter().map(element_combined_text).collect();
    let has_keyword: Vec<bool> = elements
        .iter()
        .enumerate()
        .map(|(idx, el)| {
            contains_otp_keyword(&texts[idx])
                || el
                    .identifier
                    .as_deref()
                    .is_some_and(|id| otp_identifier_regex().is_match(id))
        })
        .collect();
    let has_code: Vec<bool> = texts
        .iter()
        .map(|t| !find_otp_code_spans(t).is_empty())
        .collect();

    let mut matched_reasons: Vec<Option<OtpMatchReason>> = vec![None; elements.len()];

    for (idx, el) in elements.iter().enumerate() {
        if el.bounds.width <= 0 || el.bounds.height <= 0 {
            continue;
        }
        if has_keyword[idx] && has_code[idx] {
            matched_reasons[idx] = Some(OtpMatchReason::InlineKeywordAndCode);
        } else if is_secure_otp_field(el) && has_code[idx] {
            matched_reasons[idx] = Some(OtpMatchReason::SecureOtpField);
        } else if has_code[idx] {
            // Look for any OTP keyword element within `context_radius_px`.
            let near_context = elements.iter().enumerate().any(|(other_idx, other)| {
                other_idx != idx
                    && has_keyword[other_idx]
                    && other.bounds.width > 0
                    && other.bounds.height > 0
                    && bounds_distance(&el.bounds, &other.bounds) <= radius
            });
            if near_context {
                matched_reasons[idx] = Some(OtpMatchReason::NearKeywordContext);
            }
        }
    }

    // Optionally also redact context elements if configured and a nearby code matched.
    if config.redact_context_element {
        let code_indices: Vec<usize> = matched_reasons
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                (*r == Some(OtpMatchReason::NearKeywordContext)).then_some(i)
            })
            .collect();
        for (idx, el) in elements.iter().enumerate() {
            if matched_reasons[idx].is_none()
                && has_keyword[idx]
                && el.bounds.width > 0
                && el.bounds.height > 0
                && code_indices
                    .iter()
                    .any(|&ci| bounds_distance(&el.bounds, &elements[ci].bounds) <= radius)
            {
                matched_reasons[idx] = Some(OtpMatchReason::NearKeywordContext);
            }
        }
    }

    matched_reasons
        .into_iter()
        .enumerate()
        .filter_map(|(idx, reason)| {
            let reason = reason?;
            let el = &elements[idx];
            Some(OtpDetection {
                element_index: idx,
                ref_id: el.ref_id.clone(),
                bounds: el.bounds,
                reason,
                scrubbed_text: scrub_otp_text(&texts[idx]),
            })
        })
        .collect()
}

fn padded_clamped_bounds(bounds: &Bounds, padding_px: i32, img_w: u32, img_h: u32) -> Option<Bounds> {
    if img_w == 0 || img_h == 0 || bounds.width <= 0 || bounds.height <= 0 {
        return None;
    }
    let pad = padding_px.max(0);
    let max_x = img_w as i32;
    let max_y = img_h as i32;

    let x0 = bounds.x.saturating_sub(pad).clamp(0, max_x);
    let y0 = bounds.y.saturating_sub(pad).clamp(0, max_y);
    let x1 = bounds
        .x
        .saturating_add(bounds.width)
        .saturating_add(pad)
        .clamp(0, max_x);
    let y1 = bounds
        .y
        .saturating_add(bounds.height)
        .saturating_add(pad)
        .clamp(0, max_y);

    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Bounds {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// Paint solid black redaction rectangles over detected OTP elements on an [`RgbImage`].
pub fn redact_otp_boxes_in_rgb(
    img: &mut RgbImage,
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> OtpRedactionReport {
    let detections = detect_otp_elements(elements, config);
    let (w, h) = img.dimensions();
    let mut report = OtpRedactionReport::default();

    for det in detections {
        if let Some(clamped) = padded_clamped_bounds(&det.bounds, config.padding_px, w, h) {
            for y in clamped.y..(clamped.y + clamped.height) {
                for x in clamped.x..(clamped.x + clamped.width) {
                    img.put_pixel(x as u32, y as u32, Rgb([0, 0, 0]));
                }
            }
            report.scrubbed_texts.push(det.scrubbed_text.clone());
            report.redacted_boxes.push(RedactedBox {
                ref_id: det.ref_id,
                original_bounds: det.bounds,
                bounds: clamped,
                reason: det.reason,
                scrubbed_text: det.scrubbed_text,
            });
        }
    }
    report.redacted_count = report.redacted_boxes.len();
    if report.redacted_count > 0 {
        tracing::debug!(
            redacted_count = report.redacted_count,
            "redacted OTP bounding boxes in RGB screenshot"
        );
    }
    report
}

/// Paint solid black redaction rectangles over detected OTP elements on an [`RgbaImage`].
pub fn redact_otp_boxes_in_rgba(
    img: &mut RgbaImage,
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> OtpRedactionReport {
    let detections = detect_otp_elements(elements, config);
    let (w, h) = img.dimensions();
    let mut report = OtpRedactionReport::default();

    for det in detections {
        if let Some(clamped) = padded_clamped_bounds(&det.bounds, config.padding_px, w, h) {
            for y in clamped.y..(clamped.y + clamped.height) {
                for x in clamped.x..(clamped.x + clamped.width) {
                    img.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 255]));
                }
            }
            report.scrubbed_texts.push(det.scrubbed_text.clone());
            report.redacted_boxes.push(RedactedBox {
                ref_id: det.ref_id,
                original_bounds: det.bounds,
                bounds: clamped,
                reason: det.reason,
                scrubbed_text: det.scrubbed_text,
            });
        }
    }
    report.redacted_count = report.redacted_boxes.len();
    if report.redacted_count > 0 {
        tracing::debug!(
            redacted_count = report.redacted_count,
            "redacted OTP bounding boxes in RGBA screenshot"
        );
    }
    report
}

/// Paint solid black redaction rectangles over detected OTP elements on a [`DynamicImage`].
///
/// Operates directly on `Rgb8` and `Rgba8` images without format conversion; other
/// color types are converted to `Rgba8` only when at least one OTP box matches.
pub fn redact_otp_boxes_in_image(
    img: &mut DynamicImage,
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> OtpRedactionReport {
    match img {
        DynamicImage::ImageRgb8(rgb) => redact_otp_boxes_in_rgb(rgb, elements, config),
        DynamicImage::ImageRgba8(rgba) => redact_otp_boxes_in_rgba(rgba, elements, config),
        other => {
            let detections = detect_otp_elements(elements, config);
            if detections.is_empty() {
                return OtpRedactionReport::default();
            }
            let (w, h) = other.dimensions();
            let mut rgba = other.to_rgba8();
            let mut report = OtpRedactionReport::default();
            for det in detections {
                if let Some(clamped) = padded_clamped_bounds(&det.bounds, config.padding_px, w, h) {
                    for y in clamped.y..(clamped.y + clamped.height) {
                        for x in clamped.x..(clamped.x + clamped.width) {
                            rgba.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 255]));
                        }
                    }
                    report.scrubbed_texts.push(det.scrubbed_text.clone());
                    report.redacted_boxes.push(RedactedBox {
                        ref_id: det.ref_id,
                        original_bounds: det.bounds,
                        bounds: clamped,
                        reason: det.reason,
                        scrubbed_text: det.scrubbed_text,
                    });
                }
            }
            report.redacted_count = report.redacted_boxes.len();
            *other = DynamicImage::ImageRgba8(rgba);
            report
        }
    }
}

/// Decode an image (PNG or other supported format), redact all matched OTP
/// bounding boxes with solid black rectangles, and return PNG bytes + report.
pub fn redact_otp_in_png(
    image_bytes: &[u8],
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> VisionResult<(Vec<u8>, OtpRedactionReport)> {
    let mut img = image::load_from_memory(image_bytes)?;
    let report = redact_otp_boxes_in_image(&mut img, elements, config);
    if !report.has_redactions() && image_bytes.starts_with(PNG_MAGIC) {
        return Ok((image_bytes.to_vec(), report));
    }
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)?;
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_el(ref_id: &str, label: &str, x: i32, y: i32, w: i32, h: i32) -> UiElement {
        UiElement::new(ref_id, label, Bounds { x, y, width: w, height: h }, "text", Some(0.95), "ocr")
    }

    fn encode_solid_rgb_png(w: u32, h: u32, color: Rgb<u8>) -> Vec<u8> {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, color));
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode test png");
        out
    }

    #[test]
    fn detects_korean_and_english_inline_otp_codes() {
        let elements = vec![
            make_el("e1", "인증번호 [482913]를 입력해주세요", 20, 40, 260, 32),
            make_el("e2", "Your verification code is 839201.", 20, 100, 280, 32),
            make_el("e3", "2FA security code: 123-456", 20, 160, 240, 32),
            make_el("e4", "Passcode 7418 expires in 5m", 20, 220, 240, 32),
            make_el("e5", "Total price $1234", 20, 480, 160, 32),
            make_el("e6", "Photoshop 2026", 20, 540, 160, 32),
        ];

        let detections = detect_otp_elements(&elements, &OtpRedactionConfig::default());
        assert_eq!(detections.len(), 4);
        assert_eq!(detections[0].ref_id, "e1");
        assert_eq!(detections[1].ref_id, "e2");
        assert_eq!(detections[2].ref_id, "e3");
        assert_eq!(detections[3].ref_id, "e4");

        // Ensure raw OTP digits never leak into scrubbed_text.
        for secret in ["482913", "839201", "123-456", "7418"] {
            for det in &detections {
                assert!(
                    !det.scrubbed_text.contains(secret),
                    "raw OTP {secret} leaked in {:?}",
                    det.scrubbed_text
                );
            }
        }
        assert!(detections[0].scrubbed_text.contains(OTP_REDACTED_PLACEHOLDER));
    }

    #[test]
    fn detects_nearby_numeric_code_without_false_positives_far_away() {
        let elements = vec![
            make_el("e1", "보안코드", 40, 100, 100, 30),
            make_el("e2", "951753", 40, 150, 120, 36),
            // Far away numeric box (beyond 220px radius)
            make_el("e3", "2026", 40, 600, 80, 30),
            // Phone number near keyword must not match
            make_el("e4", "010-1234-5678", 40, 200, 160, 30),
            // Time near keyword must not match
            make_el("e5", "12:34", 40, 240, 80, 30),
        ];

        let detections = detect_otp_elements(&elements, &OtpRedactionConfig::default());
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].ref_id, "e2");
        assert_eq!(detections[0].reason, OtpMatchReason::NearKeywordContext);
        assert_eq!(detections[0].scrubbed_text, OTP_REDACTED_PLACEHOLDER);
    }

    #[test]
    fn detects_cjk_and_ax_value_otp_fields() {
        let mut ax_field = make_el("e1", "확인코드", 30, 80, 200, 44);
        ax_field.role = "XCUIElementTypeSecureTextField".into();
        ax_field.identifier = Some("otp_input".into());
        ax_field.value = Some("654321".into());

        let cn_el = make_el("e2", "您的验证码是 884422", 30, 300, 220, 32);
        let jp_el = make_el("e3", "認証コード: 778899", 30, 400, 220, 32);

        let detections = detect_otp_elements(&[ax_field, cn_el, jp_el], &OtpRedactionConfig::default());
        assert_eq!(detections.len(), 3);
        for secret in ["654321", "884422", "778899"] {
            for det in &detections {
                assert!(!det.scrubbed_text.contains(secret));
            }
        }
    }

    #[test]
    fn png_round_trip_paints_solid_black_over_padded_otp_box_only() {
        let png = encode_solid_rgb_png(300, 400, Rgb([240, 245, 250]));
        let elements = vec![
            make_el("e1", "OTP", 50, 60, 60, 24),
            make_el("e2", "482913", 50, 100, 100, 30),
            make_el("e3", "Submit", 50, 320, 120, 40),
        ];
        let cfg = OtpRedactionConfig {
            padding_px: 5,
            ..Default::default()
        };

        let (redacted_png, report) = redact_otp_in_png(&png, &elements, &cfg).expect("redact png");
        assert_eq!(report.redacted_count, 1);
        assert!(report.has_redactions());
        let rbox = &report.redacted_boxes[0];
        assert_eq!(rbox.bounds, Bounds { x: 45, y: 95, width: 110, height: 40 });

        // Verify serialized report contains no raw OTP.
        let report_json = serde_json::to_string(&report).expect("serialize report");
        assert!(!report_json.contains("482913"));

        // Decode redacted PNG and verify pixel values.
        let decoded = image::load_from_memory(&redacted_png)
            .expect("decode redacted png")
            .to_rgb8();
        assert_eq!(decoded.dimensions(), (300, 400));

        // Center and padded corners of redacted box are solid black.
        for (px, py) in [(45, 95), (100, 115), (154, 134)] {
            assert_eq!(
                *decoded.get_pixel(px, py),
                Rgb([0, 0, 0]),
                "pixel ({px}, {py}) inside redacted box must be black"
            );
        }

        // Pixels outside the padded box remain untouched.
        for (px, py) in [(44, 95), (155, 134), (10, 10), (100, 330)] {
            assert_eq!(
                *decoded.get_pixel(px, py),
                Rgb([240, 245, 250]),
                "pixel ({px}, {py}) outside redacted box must remain unchanged"
            );
        }
    }

    #[test]
    fn no_redaction_preserves_original_png_bytes() {
        let png = encode_solid_rgb_png(120, 160, Rgb([200, 210, 220]));
        let elements = vec![make_el("e1", "Settings", 20, 20, 80, 24)];
        let (out_png, report) =
            redact_otp_in_png(&png, &elements, &OtpRedactionConfig::default()).expect("redact png");
        assert!(!report.has_redactions());
        assert_eq!(report.redacted_count, 0);
        assert_eq!(out_png, png);
    }

    #[test]
    fn redacts_rgba_image_preserving_opaque_black_alpha() {
        let mut img = DynamicImage::ImageRgba8(RgbaImage::from_pixel(200, 200, Rgba([100, 150, 200, 255])));
        let elements = vec![make_el("e1", "인증번호 112233", 20, 30, 120, 30)];
        let report = redact_otp_boxes_in_image(&mut img, &elements, &OtpRedactionConfig::default());
        assert_eq!(report.redacted_count, 1);
        let rgba = img.to_rgba8();
        assert_eq!(*rgba.get_pixel(50, 45), Rgba([0, 0, 0, 255]));
        assert_eq!(*rgba.get_pixel(190, 190), Rgba([100, 150, 200, 255]));
    }
}
