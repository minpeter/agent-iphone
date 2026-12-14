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

use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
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
            // Korean OTP / verification keywords (with optional inner whitespace)
            r"인증\s*번호|보안\s*코드|확인\s*코드|인증\s*코드|일회용\s*비밀번호|일회용\s*번호|",
            r"승인\s*번호|본인\s*확인\s*코드|본인\s*인증|문자\s*인증|pin\s*번호|2단계\s*인증",
            r"|",
            // Japanese / Chinese CJK OTP keywords
            r"認証コード|認証番号|確認コード|確認番号|ワンタイムパスワード|ワンタイムコード|",
            r"セキュリティコード|パスコード|二段階認証|2段階認証|",
            r"验证码|驗證碼|安全码|安全碼|动态密码|動態密碼",
            r"|",
            // English multi-word phrases
            r"verification\s+code|verify\s+code|security\s+code|confirmation\s+code|",
            r"auth(?:entication)?\s+code|login\s+code|sign[\s-]?in\s+code|",
            r"pin\s+code|sms\s+code|access\s+code|recovery\s+code|authenticator|",
            r"one[\s-]?time\s+(?:code|password|passcode)|two[\s-]?factor|passcode",
            r"|",
            // Short English acronyms with word boundaries to avoid false positives
            r"\b(?:otp|2fa|mfa|totp)\b",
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

fn to_ascii_digit(ch: char) -> Option<u8> {
    if ch.is_ascii_digit() {
        Some(ch as u8)
    } else if ('\u{FF10}'..='\u{FF19}').contains(&ch) {
        Some((ch as u32 - 0xFF10) as u8 + b'0')
    } else {
        None
    }
}

fn is_otp_group_sep(ch: char) -> bool {
    matches!(
        ch,
        '-' | ' ' | '\u{2013}' | '\u{2014}' | '\u{00B7}' | '\u{3000}'
    )
}

fn is_left_blocked_at(chars: &[(usize, char)], start_idx: usize) -> bool {
    if start_idx == 0 {
        return false;
    }
    let prev = chars[start_idx - 1].1;
    if to_ascii_digit(prev).is_some()
        || prev.is_ascii_alphabetic()
        || matches!(prev, ':' | '_' | '$' | '€' | '£' | '¥' | '₩' | '￦')
    {
        return true;
    }
    // '.' or '/' only blocks on the left when preceded by a digit (e.g. `0.0001`, `192.168.1000`, `2026/04/12`).
    if matches!(prev, '.' | '/')
        && start_idx >= 2
        && to_ascii_digit(chars[start_idx - 2].1).is_some()
    {
        return true;
    }
    false
}

fn is_right_blocked_at(chars: &[(usize, char)], end_idx: usize) -> bool {
    if end_idx >= chars.len() {
        return false;
    }
    let next = chars[end_idx].1;
    if to_ascii_digit(next).is_some()
        || next.is_ascii_alphabetic()
        || matches!(next, ':' | '_' | '%' | '원' | '円' | '¥' | '₩')
    {
        return true;
    }
    // '.' or '/' only blocks on the right when followed by a digit (date/IP/decimal, NOT sentence period `839201.`).
    if matches!(next, '.' | '/')
        && end_idx + 1 < chars.len()
        && to_ascii_digit(chars[end_idx + 1].1).is_some()
    {
        return true;
    }
    false
}

/// Find UTF-8 byte ranges of candidate 4–8 digit numeric OTP codes in `text`.
///
/// Supports contiguous 4–8 digit runs (ASCII or fullwidth `０..９`),
/// single-separator 6- or 8-digit grouped codes (`123-456`, `123–456`, `123·456`,
/// `1234 5678`), and wide-spaced single digits (`"4 8 2 9 1 3"`, `"4-8-2-9-1-3"`).
/// Excludes times (`12:34`), phone numbers (`010-1234-5678`), prices (`$1234`, `50000원`),
/// dates (`2026/04/12`, `2026.04.12`), IPs (`192.168.1000.1`), and word-attached tokens (`port8080`).
pub fn find_otp_code_spans(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut spans = Vec::new();
    let mut i = 0;

    let char_end = |idx: usize| -> usize {
        if idx + 1 < len {
            chars[idx + 1].0
        } else {
            text.len()
        }
    };

    while i < len {
        if to_ascii_digit(chars[i].1).is_none() {
            i += 1;
            continue;
        }

        let left_blocked = is_left_blocked_at(&chars, i);
        let start_idx = i;
        while i < len && to_ascii_digit(chars[i].1).is_some() {
            i += 1;
        }
        let first_end_idx = i;
        let first_len = first_end_idx - start_idx;

        // 1. Wide-spaced single-digit OTP sequence: e.g. `"4 8 2 9 1 3"` or `"4-8-2-9-1-3"`.
        if !left_blocked
            && first_len == 1
            && first_end_idx + 1 < len
            && is_otp_group_sep(chars[first_end_idx].1)
            && to_ascii_digit(chars[first_end_idx + 1].1).is_some()
        {
            let sep = chars[first_end_idx].1;
            let mut j = first_end_idx;
            let mut digit_count = 1usize;
            let mut valid_chain = true;
            while j + 1 < len && chars[j].1 == sep && to_ascii_digit(chars[j + 1].1).is_some() {
                // Ensure each chained token is strictly a single digit.
                if j + 2 < len && to_ascii_digit(chars[j + 2].1).is_some() {
                    valid_chain = false;
                    break;
                }
                digit_count += 1;
                j += 2;
            }
            let right_blocked = is_right_blocked_at(&chars, j);
            if valid_chain && !right_blocked && (4..=8).contains(&digit_count) {
                spans.push((chars[start_idx].0, char_end(j - 1)));
                i = j;
                continue;
            }
        }

        // 2. Two-group 3+3 or 4+4 OTP code: e.g. `123-456`, `123–456`, `123·456`, `1234 5678`.
        if !left_blocked
            && (first_len == 3 || first_len == 4)
            && first_end_idx + 1 < len
            && is_otp_group_sep(chars[first_end_idx].1)
            && to_ascii_digit(chars[first_end_idx + 1].1).is_some()
        {
            let sep = chars[first_end_idx].1;
            let second_start_idx = first_end_idx + 1;
            let mut j = second_start_idx;
            while j < len && to_ascii_digit(chars[j].1).is_some() {
                j += 1;
            }
            let second_len = j - second_start_idx;

            // Skip 3+ group chains (phone numbers `010-1234-5678`, dates `2026-04-12`).
            if j + 1 < len && chars[j].1 == sep && to_ascii_digit(chars[j + 1].1).is_some() {
                let mut k = j;
                while k + 1 < len && chars[k].1 == sep && to_ascii_digit(chars[k + 1].1).is_some() {
                    k += 1;
                    while k < len && to_ascii_digit(chars[k].1).is_some() {
                        k += 1;
                    }
                }
                i = k;
                continue;
            }

            let right_blocked = is_right_blocked_at(&chars, j);
            let combined_digits = first_len + second_len;
            if !right_blocked && second_len == first_len && (6..=8).contains(&combined_digits) {
                spans.push((chars[start_idx].0, char_end(j - 1)));
                i = j;
                continue;
            }
        }

        // 3. Contiguous 4–8 digit run.
        let right_blocked = is_right_blocked_at(&chars, first_end_idx);
        if !left_blocked && !right_blocked && (4..=8).contains(&first_len) {
            spans.push((chars[start_idx].0, char_end(first_end_idx - 1)));
        }
    }

    spans
}

/// Find uppercase alphanumeric 2FA codes (5–8 chars containing both uppercase letters and digits,
/// optionally split with one hyphen like `X4B2-9M7Q`). Only invoked when OTP keyword context holds.
fn find_alphanumeric_2fa_spans(text: &str) -> Vec<(usize, usize)> {
    static ALNUM_RE: OnceLock<Regex> = OnceLock::new();
    let re = ALNUM_RE.get_or_init(|| {
        Regex::new(r"\b(?:[A-Z0-9]{4}-[A-Z0-9]{4}|[A-Z0-9]{5,8})\b")
            .expect("alphanumeric 2FA regex must compile")
    });
    let mut out = Vec::new();
    for m in re.find_iter(text) {
        let s = m.as_str();
        let has_upper = s.bytes().any(|b| b.is_ascii_uppercase());
        let has_digit = s.bytes().any(|b| b.is_ascii_digit());
        // Skip common English/tech tokens like "2FA" (too short anyway) or "SHA256".
        if has_upper && has_digit && !s.eq_ignore_ascii_case("SHA256") {
            out.push((m.start(), m.end()));
        }
    }
    out
}

fn scrub_spans(text: &str, mut spans: Vec<(usize, usize)>) -> String {
    if spans.is_empty() {
        return text.to_string();
    }
    spans.sort_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end) in merged {
        if start >= cursor && end <= text.len() {
            out.push_str(&text[cursor..start]);
            out.push_str(OTP_REDACTED_PLACEHOLDER);
            cursor = end;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

/// Scrub all candidate 4–8 digit OTP spans (and keyword-gated alphanumeric 2FA codes) in `text`,
/// replacing them with [`OTP_REDACTED_PLACEHOLDER`].
pub fn scrub_otp_text(text: &str) -> String {
    let mut spans = find_otp_code_spans(text);
    if contains_otp_keyword(text) {
        spans.extend(find_alphanumeric_2fa_spans(text));
    }
    scrub_spans(text, spans)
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
            || el.identifier.as_deref().is_some_and(contains_otp_keyword))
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

fn is_single_digit_text(text: &str) -> bool {
    let mut chars = text.trim().chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if to_ascii_digit(c).is_some())
}

fn has_masked_or_code_value(el: &UiElement, combined: &str) -> bool {
    if !find_otp_code_spans(combined).is_empty()
        || !find_alphanumeric_2fa_spans(combined).is_empty()
    {
        return true;
    }
    el.value.as_deref().map(str::trim).is_some_and(|v| {
        !v.is_empty()
            && v.chars()
                .any(|c| matches!(c, '•' | '●' | '*' | '◦') || to_ascii_digit(c).is_some())
    })
}

/// Detect UI elements whose bounding boxes contain sensitive OTP / verification codes.
pub fn detect_otp_elements(
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> Vec<OtpDetection> {
    detect_otp_elements_with_image_height(elements, config, None)
}

/// Detect OTP elements with optional DPI-adaptive context radius (`15%` of `img_height` when
/// using the default pixel radius).
pub fn detect_otp_elements_with_image_height(
    elements: &[UiElement],
    config: &OtpRedactionConfig,
    img_height: Option<u32>,
) -> Vec<OtpDetection> {
    let base_radius = f64::from(config.context_radius_px.max(0));
    let radius = match img_height {
        Some(h) if h > 0 && config.context_radius_px == DEFAULT_OTP_CONTEXT_RADIUS_PX => {
            (f64::from(h) * 0.15).max(120.0)
        }
        _ => base_radius,
    };

    // Precompute combined text, keyword presence, and numeric/alphanumeric code presence.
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
    let has_numeric_code: Vec<bool> = texts
        .iter()
        .map(|t| !find_otp_code_spans(t).is_empty())
        .collect();
    let has_alnum_code: Vec<bool> = texts
        .iter()
        .map(|t| !find_alphanumeric_2fa_spans(t).is_empty())
        .collect();

    let mut matched_reasons: Vec<Option<OtpMatchReason>> = vec![None; elements.len()];

    for (idx, el) in elements.iter().enumerate() {
        if el.bounds.width <= 0 || el.bounds.height <= 0 {
            continue;
        }
        // Evaluate SecureOtpField BEFORE InlineKeywordAndCode so SecureTextField / OTP IDs
        // are accurately categorized and redacted even with partial bullet masking.
        if is_secure_otp_field(el) && has_masked_or_code_value(el, &texts[idx]) {
            matched_reasons[idx] = Some(OtpMatchReason::SecureOtpField);
        } else if has_keyword[idx] && (has_numeric_code[idx] || has_alnum_code[idx]) {
            matched_reasons[idx] = Some(OtpMatchReason::InlineKeywordAndCode);
        } else if has_numeric_code[idx] || has_alnum_code[idx] {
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

    // Group 4–8 horizontally aligned split single-digit OTP boxes near an OTP keyword.
    let mut single_digits: Vec<usize> = elements
        .iter()
        .enumerate()
        .filter(|(idx, el)| {
            matched_reasons[*idx].is_none()
                && el.bounds.width > 0
                && el.bounds.height > 0
                && is_single_digit_text(&texts[*idx])
        })
        .map(|(idx, _)| idx)
        .collect();
    single_digits.sort_by_key(|&idx| (elements[idx].bounds.y, elements[idx].bounds.x));
    let mut used = vec![false; single_digits.len()];
    for i in 0..single_digits.len() {
        if used[i] {
            continue;
        }
        let mut cluster = vec![single_digits[i]];
        used[i] = true;
        let first_b = elements[single_digits[i]].bounds;
        let row_cy = f64::from(first_b.y) + f64::from(first_b.height) * 0.5;
        let mut last_b = first_b;
        for j in (i + 1)..single_digits.len() {
            if used[j] {
                continue;
            }
            let cand_b = elements[single_digits[j]].bounds;
            let cand_cy = f64::from(cand_b.y) + f64::from(cand_b.height) * 0.5;
            let max_h = f64::from(last_b.height.max(cand_b.height));
            let max_w = f64::from(last_b.width.max(cand_b.width));
            let h_gap = f64::from(cand_b.x - (last_b.x + last_b.width));
            if (cand_cy - row_cy).abs() <= max_h * 0.8
                && h_gap >= -max_w * 0.5
                && h_gap <= max_w * 3.0
            {
                cluster.push(single_digits[j]);
                used[j] = true;
                last_b = cand_b;
            }
        }
        if (4..=8).contains(&cluster.len()) {
            let near_kw = cluster.iter().any(|&ci| {
                elements.iter().enumerate().any(|(other_idx, other)| {
                    has_keyword[other_idx]
                        && other.bounds.width > 0
                        && other.bounds.height > 0
                        && bounds_distance(&elements[ci].bounds, &other.bounds) <= radius
                })
            });
            if near_kw {
                for ci in cluster {
                    matched_reasons[ci] = Some(OtpMatchReason::NearKeywordContext);
                }
            }
        }
    }

    // Optionally also redact context elements if configured and a nearby code matched.
    if config.redact_context_element {
        let code_indices: Vec<usize> = matched_reasons
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (*r == Some(OtpMatchReason::NearKeywordContext)).then_some(i))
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
            let mut spans = find_otp_code_spans(&texts[idx]);
            spans.extend(find_alphanumeric_2fa_spans(&texts[idx]));
            let scrubbed_text = if spans.is_empty()
                && (is_single_digit_text(&texts[idx]) || reason == OtpMatchReason::SecureOtpField)
            {
                OTP_REDACTED_PLACEHOLDER.to_string()
            } else {
                scrub_spans(&texts[idx], spans)
            };
            Some(OtpDetection {
                element_index: idx,
                ref_id: el.ref_id.clone(),
                bounds: el.bounds,
                reason,
                scrubbed_text,
            })
        })
        .collect()
}

fn padded_clamped_bounds(
    bounds: &Bounds,
    padding_px: i32,
    img_w: u32,
    img_h: u32,
) -> Option<Bounds> {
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

fn apply_detections_rgb(
    img: &mut RgbImage,
    detections: Vec<OtpDetection>,
    padding_px: i32,
) -> OtpRedactionReport {
    let (w, h) = img.dimensions();
    let mut report = OtpRedactionReport::default();

    for det in detections {
        if let Some(clamped) = padded_clamped_bounds(&det.bounds, padding_px, w, h) {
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

fn apply_detections_rgba(
    img: &mut RgbaImage,
    detections: Vec<OtpDetection>,
    padding_px: i32,
) -> OtpRedactionReport {
    let (w, h) = img.dimensions();
    let mut report = OtpRedactionReport::default();

    for det in detections {
        if let Some(clamped) = padded_clamped_bounds(&det.bounds, padding_px, w, h) {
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

/// Paint solid black redaction rectangles over detected OTP elements on an [`RgbImage`].
pub fn redact_otp_boxes_in_rgb(
    img: &mut RgbImage,
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> OtpRedactionReport {
    let detections = detect_otp_elements_with_image_height(elements, config, Some(img.height()));
    apply_detections_rgb(img, detections, config.padding_px)
}

/// Paint solid black redaction rectangles over detected OTP elements on an [`RgbaImage`].
pub fn redact_otp_boxes_in_rgba(
    img: &mut RgbaImage,
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> OtpRedactionReport {
    let detections = detect_otp_elements_with_image_height(elements, config, Some(img.height()));
    apply_detections_rgba(img, detections, config.padding_px)
}

fn redact_detections_in_image(
    img: &mut DynamicImage,
    detections: Vec<OtpDetection>,
    padding_px: i32,
) -> OtpRedactionReport {
    if detections.is_empty() {
        return OtpRedactionReport::default();
    }
    match img {
        DynamicImage::ImageRgb8(rgb) => apply_detections_rgb(rgb, detections, padding_px),
        DynamicImage::ImageRgba8(rgba) => apply_detections_rgba(rgba, detections, padding_px),
        other => {
            let mut rgba = other.to_rgba8();
            let report = apply_detections_rgba(&mut rgba, detections, padding_px);
            *other = DynamicImage::ImageRgba8(rgba);
            report
        }
    }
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
    let detections = detect_otp_elements_with_image_height(elements, config, Some(img.height()));
    redact_detections_in_image(img, detections, config.padding_px)
}

/// Decode an image (PNG or other supported format), redact all matched OTP
/// bounding boxes with solid black rectangles, and return PNG bytes + report.
///
/// Avoids decoding the full pixel buffer when zero OTP elements match on valid PNG input.
pub fn redact_otp_in_png(
    image_bytes: &[u8],
    elements: &[UiElement],
    config: &OtpRedactionConfig,
) -> VisionResult<(Vec<u8>, OtpRedactionReport)> {
    let header_h = image::ImageReader::new(Cursor::new(image_bytes))
        .with_guessed_format()
        .ok()
        .and_then(|r| r.into_dimensions().ok())
        .map(|(_, h)| h);
    let detections = detect_otp_elements_with_image_height(elements, config, header_h);
    if detections.is_empty() && image_bytes.starts_with(PNG_MAGIC) && header_h.is_some() {
        return Ok((image_bytes.to_vec(), OtpRedactionReport::default()));
    }
    let mut img = image::load_from_memory(image_bytes)?;
    let report = redact_detections_in_image(&mut img, detections, config.padding_px);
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
        UiElement::new(
            ref_id,
            label,
            Bounds {
                x,
                y,
                width: w,
                height: h,
            },
            "text",
            Some(0.95),
            "ocr",
        )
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
        assert!(
            detections[0]
                .scrubbed_text
                .contains(OTP_REDACTED_PLACEHOLDER)
        );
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

        let detections =
            detect_otp_elements(&[ax_field, cn_el, jp_el], &OtpRedactionConfig::default());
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
        assert_eq!(
            rbox.bounds,
            Bounds {
                x: 45,
                y: 95,
                width: 110,
                height: 40
            }
        );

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
        let mut img =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(200, 200, Rgba([100, 150, 200, 255])));
        let elements = vec![make_el("e1", "인증번호 112233", 20, 30, 120, 30)];
        let report = redact_otp_boxes_in_image(&mut img, &elements, &OtpRedactionConfig::default());
        assert_eq!(report.redacted_count, 1);
        let rgba = img.to_rgba8();
        assert_eq!(*rgba.get_pixel(50, 45), Rgba([0, 0, 0, 255]));
        assert_eq!(*rgba.get_pixel(190, 190), Rgba([100, 150, 200, 255]));
    }

    #[test]
    fn redacts_spaced_fullwidth_alphanumeric_and_split_digit_otps_without_price_date_fps() {
        let mut secure_field = make_el("e0", "OTP", 20, 40, 200, 36);
        secure_field.role = "XCUIElementTypeSecureTextField".into();
        secure_field.identifier = Some("otp_input".into());
        secure_field.value = Some("654321".into());

        let elements = vec![
            secure_field,
            make_el("e1", "인증 번호: 4 8 2 9 1 3", 20, 100, 240, 32),
            make_el("e2", "認証番号：４８２９１３", 20, 150, 240, 32),
            make_el("e3", "Verification code: A7K9P2", 20, 200, 260, 32),
            // Split 6 single-digit boxes near "Enter OTP"
            make_el("e4", "Enter OTP", 20, 270, 120, 28),
            make_el("d1", "4", 20, 310, 32, 40),
            make_el("d2", "8", 60, 310, 32, 40),
            make_el("d3", "2", 100, 310, 32, 40),
            make_el("d4", "9", 140, 310, 32, 40),
            make_el("d5", "1", 180, 310, 32, 40),
            make_el("d6", "3", 220, 310, 32, 40),
            // False-positive guard items right next to the keyword
            make_el("fp1", "50000원", 20, 365, 100, 28),
            make_el("fp2", "$1234", 130, 365, 80, 28),
            make_el("fp3", "2026/04/12", 220, 365, 120, 28),
            make_el("fp4", "192.168.1000.1", 20, 400, 140, 28),
            make_el("fp5", "port8080", 170, 400, 100, 28),
        ];

        let dets = detect_otp_elements(&elements, &OtpRedactionConfig::default());
        assert_eq!(dets[0].reason, OtpMatchReason::SecureOtpField);
        let ids: Vec<&str> = dets.iter().map(|d| d.ref_id.as_str()).collect();
        for expected in ["e0", "e1", "e2", "e3", "d1", "d2", "d3", "d4", "d5", "d6"] {
            assert!(
                ids.contains(&expected),
                "missing expected OTP detection {expected}: {ids:?}"
            );
        }
        for fp in ["fp1", "fp2", "fp3", "fp4", "fp5"] {
            assert!(
                !ids.contains(&fp),
                "false positive OTP detection {fp}: {ids:?}"
            );
        }
        // @3x DPI height-scaled radius catches 300px spacing on 2556px tall screen
        let tall_els = vec![
            make_el("k", "인증번호", 40, 400, 180, 40),
            make_el("c", "482913", 40, 740, 180, 40),
        ];
        let tall_dets = detect_otp_elements_with_image_height(
            &tall_els,
            &OtpRedactionConfig::default(),
            Some(2556),
        );
        assert_eq!(tall_dets.len(), 1);
    }
}
