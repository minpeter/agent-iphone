//! Native macOS Apple `Vision` framework OCR (`VNRecognizeTextRequest`).
//!
//! Runs directly against Apple's hardware-accelerated Vision neural OCR on macOS
//! (Korean + English in tens of milliseconds, zero Python or Tesseract dependency).
//! On non-macOS targets, compiles cleanly as a stub reporting `is_available() == false`.

use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, OcrEngine, OcrOptions, UiElement};

#[cfg(target_os = "macos")]
use crate::ocr::DEFAULT_APPLE_VISION_MIN_CONFIDENCE;

/// Apple Vision OCR engine (`VNRecognizeTextRequest`).
#[derive(Debug, Default, Clone)]
pub struct AppleVisionEngine;

impl AppleVisionEngine {
    pub fn new() -> Self {
        Self
    }
}

/// Map Tesseract-style (`kor+eng`, `chi_tra`) or BCP-47 (`ko-KR`, `zh-Hant`, `en-US`) language
/// hints into ordered, deduplicated Apple Vision BCP-47 tags without substring false positives.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn map_recognition_languages(lang: Option<&str>) -> Vec<&'static str> {
    let Some(raw) = lang.map(str::trim).filter(|s| !s.is_empty()) else {
        return vec!["ko-KR", "en-US"];
    };
    let mut out: Vec<&'static str> = Vec::new();
    for token in raw.split(|c: char| c == '+' || c == ',' || c.is_whitespace()) {
        let norm = token.trim().to_ascii_lowercase().replace('_', "-");
        if norm.is_empty() {
            continue;
        }
        let mapped: Option<&'static str> = match norm.as_str() {
            "ko" | "kor" | "ko-kr" => Some("ko-KR"),
            "en" | "eng" | "en-us" | "en-gb" => Some("en-US"),
            "ja" | "jpn" | "ja-jp" => Some("ja-JP"),
            "zh-hant" | "zh-tw" | "zh-hk" | "zh-mo" | "chi-tra" => Some("zh-Hant"),
            "zh" | "zh-hans" | "zh-cn" | "zh-sg" | "chi-sim" => Some("zh-Hans"),
            "fr" | "fra" | "fre" | "fr-fr" => Some("fr-FR"),
            "de" | "deu" | "ger" | "de-de" => Some("de-DE"),
            "es" | "spa" | "es-es" => Some("es-ES"),
            "pt" | "por" | "pt-br" => Some("pt-BR"),
            "it" | "ita" | "it-it" => Some("it-IT"),
            "ru" | "rus" | "ru-ru" => Some("ru-RU"),
            "uk" | "ukr" | "uk-ua" => Some("uk-UA"),
            "vi" | "vie" | "vi-vt" | "vi-vn" => Some("vi-VT"),
            "th" | "tha" | "th-th" => Some("th-TH"),
            other => match other.split('-').next().unwrap_or("") {
                "ko" => Some("ko-KR"),
                "en" => Some("en-US"),
                "ja" => Some("ja-JP"),
                "zh" => Some("zh-Hans"),
                "fr" => Some("fr-FR"),
                "de" => Some("de-DE"),
                "es" => Some("es-ES"),
                "pt" => Some("pt-BR"),
                "it" => Some("it-IT"),
                "ru" => Some("ru-RU"),
                "uk" => Some("uk-UA"),
                "vi" => Some("vi-VT"),
                "th" => Some("th-TH"),
                _ => None,
            },
        };
        if let Some(code) = mapped
            && !out.contains(&code)
        {
            out.push(code);
        }
    }
    if out.is_empty() {
        vec!["ko-KR", "en-US"]
    } else {
        out
    }
}

/// Convert a Vision normalized bottom-left bounding box `[0, 1] x [0, 1]` into symmetrically
/// clamped top-left pixel bounds, shifted by `(offset_x, offset_y)`.
///
/// Returns `None` for degenerate, non-finite (`NaN`/`inf`), or zero-area rectangles.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn vision_rect_to_bounds(
    ox: f64,
    oy: f64,
    bw: f64,
    bh: f64,
    img_w: f64,
    img_h: f64,
    offset_x: i32,
    offset_y: i32,
) -> Option<Bounds> {
    if !ox.is_finite()
        || !oy.is_finite()
        || !bw.is_finite()
        || !bh.is_finite()
        || !img_w.is_finite()
        || !img_h.is_finite()
        || img_w <= 0.0
        || img_h <= 0.0
        || bw <= 0.0
        || bh <= 0.0
    {
        return None;
    }
    let x0 = (ox.clamp(0.0, 1.0) * img_w).floor();
    let x1 = ((ox + bw).clamp(0.0, 1.0) * img_w).ceil();
    let y0 = ((1.0 - oy - bh).clamp(0.0, 1.0) * img_h).floor();
    let y1 = ((1.0 - oy).clamp(0.0, 1.0) * img_h).ceil();
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let x0_i = x0 as i32;
    let y0_i = y0 as i32;
    let width = (x1 as i32 - x0_i).max(1);
    let height = (y1 as i32 - y0_i).max(1);
    Some(Bounds {
        x: x0_i + offset_x,
        y: y0_i + offset_y,
        width,
        height,
    })
}

/// Choose the best candidate from Apple Vision's `topCandidates(3)` list.
///
/// Prefers the highest-confidence non-empty candidate above `min_confidence` (0..=100),
/// breaking ties in favor of alphanumeric/CJK text when the top candidate is pure
/// punctuation/symbol noise and a close runner-up (within 8 percentage points) carries
/// real alphanumeric/CJK glyphs.
pub fn select_best_vision_candidate<'a>(
    candidates: &[(&'a str, f64)],
    min_confidence: f64,
) -> Option<(&'a str, f64)> {
    let mut valid: Vec<(&'a str, f64)> = Vec::new();
    for &(raw, conf) in candidates {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pct = if conf <= 1.0 {
            (conf * 1000.0).round() / 10.0
        } else {
            (conf * 10.0).round() / 10.0
        };
        if pct + 1e-9 >= min_confidence {
            valid.push((trimmed, pct));
        }
    }
    let first = *valid.first()?;
    let first_has_alnum = first.0.chars().any(char::is_alphanumeric);
    if !first_has_alnum {
        if let Some(&better) = valid
            .iter()
            .skip(1)
            .find(|&&(s, pct)| s.chars().any(char::is_alphanumeric) && pct + 8.0 >= first.1)
        {
            return Some(better);
        }
    }
    Some(first)
}

/// Sort detected items in top-down Y-sweep reading order so 1–2px vertical jitter between
/// frames does not shuffle `@e1..@eN` indices across fixed modulo bucket boundaries.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn sort_reading_order(items: &mut [(Bounds, String, f64)]) {
    if items.len() <= 1 {
        return;
    }
    let mut heights: Vec<i32> = items.iter().map(|(b, _, _)| b.height.max(1)).collect();
    heights.sort_unstable();
    let median_h = heights[heights.len() / 2];
    let row_tol = f64::from((median_h / 2).max(4));

    // Sort initially by vertical center, then cluster contiguous same-row items and sort each row by x.
    items.sort_by(|(a, _, _), (b, _, _)| {
        let acy = f64::from(a.y) + f64::from(a.height) * 0.5;
        let bcy = f64::from(b.y) + f64::from(b.height) * 0.5;
        acy.total_cmp(&bcy)
            .then_with(|| a.x.cmp(&b.x))
            .then_with(|| a.y.cmp(&b.y))
    });

    let mut row_start = 0usize;
    let mut row_cy_sum = f64::from(items[0].0.y) + f64::from(items[0].0.height) * 0.5;
    let mut row_len = 1usize;

    for idx in 1..items.len() {
        let cy = f64::from(items[idx].0.y) + f64::from(items[idx].0.height) * 0.5;
        let row_mean_cy = row_cy_sum / row_len as f64;
        if (cy - row_mean_cy).abs() <= row_tol {
            row_cy_sum += cy;
            row_len += 1;
        } else {
            items[row_start..idx].sort_by_key(|(b, _, _)| (b.x, b.y));
            row_start = idx;
            row_cy_sum = cy;
            row_len = 1;
        }
    }
    items[row_start..].sort_by_key(|(b, _, _)| (b.x, b.y));
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn cached_supported_languages() -> Option<&'static [String]> {
    use std::panic::AssertUnwindSafe;
    use std::sync::OnceLock;

    use objc2::rc::autoreleasepool;
    use objc2::runtime::AnyClass;
    use objc2_vision::{
        VNRecognizeTextRequest, VNRecognizeTextRequestRevision2, VNRecognizeTextRequestRevision3,
        VNRequestTextRecognitionLevel,
    };

    static SUPPORTED: OnceLock<Vec<String>> = OnceLock::new();
    if let Some(langs) = SUPPORTED.get() {
        return Some(langs.as_slice());
    }
    let probed = objc2::exception::catch(AssertUnwindSafe(|| {
        autoreleasepool(|_| {
            AnyClass::get(c"VNRecognizeTextRequest")?;
            for rev in [
                Some(VNRecognizeTextRequestRevision3),
                Some(VNRecognizeTextRequestRevision2),
                None,
            ] {
                let req = VNRecognizeTextRequest::new();
                if let Some(r) = rev {
                    // SAFETY: Standard Vision revision constants; older macOS rejections
                    // return `Err` or throw an ObjC exception caught above.
                    unsafe {
                        req.setRevision(r);
                    }
                }
                req.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
                // SAFETY: `req` is a validly initialized `VNRecognizeTextRequest`.
                if let Ok(langs) = unsafe { req.supportedRecognitionLanguagesAndReturnError() } {
                    let out: Vec<String> = langs
                        .iter()
                        .map(|s| autoreleasepool(|_| s.to_string()))
                        .collect();
                    if !out.is_empty() {
                        return Some(out);
                    }
                }
            }
            None
        })
    }))
    .ok()
    .flatten()?;
    let _ = SUPPORTED.set(probed);
    SUPPORTED.get().map(Vec::as_slice)
}

#[cfg(target_os = "macos")]
impl AppleVisionEngine {
    fn extract_inner(
        &self,
        image_bytes: &[u8],
        options: &OcrOptions,
    ) -> VisionResult<Vec<UiElement>> {
        use std::io::Cursor;

        use objc2::AnyThread;
        use objc2::rc::{Retained, autoreleasepool};
        use objc2_foundation::{NSArray, NSData, NSDictionary, NSString};
        use objc2_vision::{
            VNImageRequestHandler, VNRecognizeTextRequest, VNRecognizeTextRequestRevision3,
            VNRequest, VNRequestTextRecognitionLevel,
        };

        // Header-only dimension inspection avoids decoding ~12 MB RGBA just to get width/height,
        // while accounting for EXIF orientation (which VNImageRequestHandler honors on JPEG/HEIC).
        let reader = image::ImageReader::new(Cursor::new(image_bytes))
            .with_guessed_format()
            .map_err(VisionError::Io)?;
        let (img_w, img_h) = match reader.into_decoder() {
            Ok(mut decoder) => {
                use image::ImageDecoder;
                let (w, h) = decoder.dimensions();
                let swaps_axes = decoder.orientation().ok().is_some_and(|o| {
                    matches!(
                        o,
                        image::metadata::Orientation::Rotate90
                            | image::metadata::Orientation::Rotate270
                            | image::metadata::Orientation::Rotate90FlipH
                            | image::metadata::Orientation::Rotate270FlipH
                    )
                });
                if swaps_axes { (h, w) } else { (w, h) }
            }
            Err(_) => image::ImageReader::new(Cursor::new(image_bytes))
                .with_guessed_format()
                .map_err(VisionError::Io)?
                .into_dimensions()?,
        };
        if img_w == 0 || img_h == 0 {
            return Err(VisionError::InvalidParams(format!(
                "invalid image dimensions: {img_w}x{img_h}"
            )));
        }
        let w_f = f64::from(img_w);
        let h_f = f64::from(img_h);

        let ns_data = NSData::with_bytes(image_bytes);
        let empty_opts = NSDictionary::new();
        let handler = VNImageRequestHandler::initWithData_options(
            VNImageRequestHandler::alloc(),
            &ns_data,
            &empty_opts,
        );

        let request = VNRecognizeTextRequest::new();
        // SAFETY: Revision 3 is required for accurate Korean (`ko-KR`) recognition and is
        // validated via `cached_supported_languages()` before `is_available()` returns true.
        unsafe {
            request.setRevision(VNRecognizeTextRequestRevision3);
        }
        request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
        // Disable aggressive dictionary autocorrection for short iOS UI tokens (`Wi-Fi`,
        // `iCloud`, `eSIM`, mixed Korean/English buttons).
        request.setUsesLanguageCorrection(false);
        request.setAutomaticallyDetectsLanguage(false);

        let requested = map_recognition_languages(options.lang.as_deref());
        let supported = cached_supported_languages().unwrap_or(&[]);
        let filtered: Vec<&str> = if supported.is_empty() {
            requested
        } else {
            let kept: Vec<&str> = requested
                .into_iter()
                .filter(|code| supported.iter().any(|s| s.eq_ignore_ascii_case(code)))
                .collect();
            if kept.is_empty() {
                if supported.iter().any(|s| s.eq_ignore_ascii_case("en-US")) {
                    vec!["en-US"]
                } else {
                    supported
                        .first()
                        .map(|s| vec![s.as_str()])
                        .unwrap_or_else(|| vec!["en-US"])
                }
            } else {
                kept
            }
        };

        let langs: Vec<Retained<NSString>> = filtered.into_iter().map(NSString::from_str).collect();
        let lang_refs: Vec<&NSString> = langs.iter().map(|s| s.as_ref()).collect();
        let lang_array = NSArray::from_slice(&lang_refs);
        request.setRecognitionLanguages(&lang_array);

        let req_ref: &VNRequest = request.as_ref();
        let requests = NSArray::from_slice(&[req_ref]);
        handler.performRequests_error(&requests).map_err(|err| {
            VisionError::Execution(format!("VNImageRequestHandler failed: {err}"))
        })?;

        let Some(results) = request.results() else {
            return Ok(Vec::new());
        };

        let min_conf = options
            .min_confidence
            .unwrap_or(DEFAULT_APPLE_VISION_MIN_CONFIDENCE);
        let mut detected: Vec<(Bounds, String, f64)> = Vec::new();
        for obs in results.iter() {
            let candidates = obs.topCandidates(3);
            let collected: Vec<(String, f64)> = autoreleasepool(|_| {
                candidates
                    .iter()
                    .map(|cand| (cand.string().to_string(), f64::from(cand.confidence())))
                    .collect()
            });
            let refs: Vec<(&str, f64)> = collected.iter().map(|(s, c)| (s.as_str(), *c)).collect();
            let Some((cleaned, conf_pct)) = select_best_vision_candidate(&refs, min_conf) else {
                continue;
            };
            // SAFETY: `obs` is a live `VNRecognizedTextObservation` owned by `results`;
            // `boundingBox` is a read-only CGRect property getter.
            let bb = unsafe { obs.boundingBox() };
            let Some(bounds) = vision_rect_to_bounds(
                bb.origin.x,
                bb.origin.y,
                bb.size.width,
                bb.size.height,
                w_f,
                h_f,
                options.offset_x,
                options.offset_y,
            ) else {
                continue;
            };
            detected.push((bounds, cleaned.to_string(), conf_pct));
        }

        sort_reading_order(&mut detected);
        Ok(detected
            .into_iter()
            .enumerate()
            .map(|(idx, (bounds, label, conf))| {
                UiElement::new(
                    format!("@e{}", idx + 1),
                    label,
                    bounds,
                    "text",
                    Some(conf),
                    "apple-vision",
                )
            })
            .collect())
    }
}

#[cfg(target_os = "macos")]
impl OcrEngine for AppleVisionEngine {
    fn name(&self) -> &'static str {
        "apple-vision"
    }

    fn is_available(&self) -> bool {
        cached_supported_languages().is_some_and(|langs| !langs.is_empty())
    }

    fn available_languages(&self) -> Vec<String> {
        cached_supported_languages()
            .map(<[String]>::to_vec)
            .unwrap_or_default()
    }

    fn extract(&self, image_bytes: &[u8], options: &OcrOptions) -> VisionResult<Vec<UiElement>> {
        use std::panic::AssertUnwindSafe;

        use objc2::rc::autoreleasepool;

        // Contain both Objective-C NSExceptions and autoreleased Vision/ImageIO temporaries so
        // long-running Tokio/daemon worker threads neither abort nor leak native buffers.
        objc2::exception::catch(AssertUnwindSafe(|| {
            autoreleasepool(|_| self.extract_inner(image_bytes, options))
        }))
        .map_err(|exc| {
            let detail = exc
                .map(|e| e.to_string())
                .unwrap_or_else(|| "unknown Objective-C exception".to_string());
            VisionError::Execution(format!("Apple Vision threw NSException: {detail}"))
        })?
    }
}

#[cfg(not(target_os = "macos"))]
impl OcrEngine for AppleVisionEngine {
    fn name(&self) -> &'static str {
        "apple-vision"
    }

    fn is_available(&self) -> bool {
        false
    }

    fn available_languages(&self) -> Vec<String> {
        Vec::new()
    }

    fn extract(&self, _image_bytes: &[u8], _options: &OcrOptions) -> VisionResult<Vec<UiElement>> {
        Err(VisionError::Unavailable(
            "Apple Vision OCR is only available on macOS".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_language_tokens_exactly_without_substring_false_positives() {
        assert_eq!(map_recognition_languages(None), vec!["ko-KR", "en-US"]);
        assert_eq!(
            map_recognition_languages(Some("kor+eng")),
            vec!["ko-KR", "en-US"]
        );
        assert_eq!(
            map_recognition_languages(Some("en-US, ko-KR, en")),
            vec!["en-US", "ko-KR"]
        );
        assert_eq!(
            map_recognition_languages(Some("zh-Hant+chi_sim")),
            vec!["zh-Hant", "zh-Hans"]
        );
        // "french" contains substring "en" and must NOT map to en-US!
        assert_eq!(
            map_recognition_languages(Some("french")),
            vec!["ko-KR", "en-US"]
        );
        assert_eq!(map_recognition_languages(Some("fr-FR")), vec!["fr-FR"]);
    }

    #[test]
    fn vision_rect_to_bounds_flips_y_clamps_symmetrically_and_rejects_invalid() {
        // Standard bottom-left (0.1, 0.2) size (0.3, 0.1) on 1000x2000 image
        // top = 1.0 - 0.2 - 0.1 = 0.7 -> y = 1400, h = 200
        let b = vision_rect_to_bounds(0.1, 0.2, 0.3, 0.1, 1000.0, 2000.0, 10, 20).unwrap();
        assert_eq!(
            b,
            Bounds {
                x: 110,
                y: 1420,
                width: 300,
                height: 200
            }
        );

        // Edge overshoot must never exceed image bounds
        let clamped = vision_rect_to_bounds(0.95, 0.0, 0.2, 0.05, 1000.0, 1000.0, 0, 0).unwrap();
        assert_eq!(clamped.x, 950);
        assert_eq!(clamped.x + clamped.width, 1000);
        assert_eq!(clamped.y + clamped.height, 1000);

        // Degenerate and NaN inputs rejected cleanly
        assert!(vision_rect_to_bounds(f64::NAN, 0.1, 0.2, 0.1, 1000.0, 1000.0, 0, 0).is_none());
        assert!(vision_rect_to_bounds(0.1, 0.1, 0.0, 0.1, 1000.0, 1000.0, 0, 0).is_none());
        assert!(vision_rect_to_bounds(0.1, 0.1, 0.2, 0.1, 0.0, 1000.0, 0, 0).is_none());
    }

    #[test]
    fn reading_order_sort_is_stable_across_small_vertical_jitter() {
        let mut items = vec![
            (
                Bounds {
                    x: 200,
                    y: 100,
                    width: 80,
                    height: 30,
                },
                "Right".to_string(),
                99.0,
            ),
            (
                Bounds {
                    x: 20,
                    y: 102,
                    width: 80,
                    height: 30,
                },
                "Left".to_string(),
                99.0,
            ),
            (
                Bounds {
                    x: 20,
                    y: 40,
                    width: 80,
                    height: 30,
                },
                "Top".to_string(),
                99.0,
            ),
        ];
        sort_reading_order(&mut items);
        let labels: Vec<&str> = items.iter().map(|(_, s, _)| s.as_str()).collect();
        assert_eq!(labels, vec!["Top", "Left", "Right"]);
    }

    #[test]
    fn reading_order_sort_does_not_flip_across_modulo_bucket_boundary() {
        let mut items = vec![
            (
                Bounds {
                    x: 200,
                    y: 104,
                    width: 80,
                    height: 30,
                },
                "Right".to_string(),
                99.0,
            ),
            (
                Bounds {
                    x: 20,
                    y: 105,
                    width: 80,
                    height: 30,
                },
                "Left".to_string(),
                99.0,
            ),
        ];
        sort_reading_order(&mut items);
        let labels: Vec<&str> = items.iter().map(|(_, s, _)| s.as_str()).collect();
        assert_eq!(labels, vec!["Left", "Right"]);
    }

    #[test]
    fn select_best_vision_candidate_breaks_ties_for_ambiguous_cjk_and_digits() {
        // Skips blank top candidate to pick valid runner-up
        assert_eq!(
            select_best_vision_candidate(&[("  ", 0.99), ("설정", 0.88)], 35.0),
            Some(("설정", 88.0))
        );
        // Pure punctuation noise beaten by close CJK/alnum candidate within 8 percentage points
        assert_eq!(
            select_best_vision_candidate(&[("---", 0.90), ("Wi-Fi", 0.85)], 35.0),
            Some(("Wi-Fi", 85.0))
        );
        assert_eq!(
            select_best_vision_candidate(&[("...", 0.82), ("인증번호", 0.78)], 35.0),
            Some(("인증번호", 78.0))
        );
        // Preserves valid alphanumeric/digit top candidate
        assert_eq!(
            select_best_vision_candidate(&[("123456", 0.92), ("123458", 0.89)], 35.0),
            Some(("123456", 92.0))
        );
        // Rejects below threshold
        assert_eq!(select_best_vision_candidate(&[("Noise", 0.20)], 35.0), None);
    }

    #[test]
    fn map_recognition_languages_supports_regional_bcp47_and_rev3_langs() {
        assert_eq!(
            map_recognition_languages(Some("en-AU, ru-RU, es-MX, vi-VN")),
            vec!["en-US", "ru-RU", "es-ES", "vi-VT"]
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn apple_vision_recognizes_rendered_png_on_macos() {
        use std::io::Cursor;

        use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
        use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};

        let engine = AppleVisionEngine::new();
        assert!(
            engine.is_available(),
            "VNRecognizeTextRequestRevision3 should be available on macOS CI"
        );
        assert!(
            !engine.available_languages().is_empty(),
            "supported recognition languages should be non-empty"
        );

        let font_candidates = [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Monaco.ttf",
        ];
        let font = font_candidates
            .iter()
            .find_map(|p| {
                let data = std::fs::read(p).ok()?;
                FontVec::try_from_vec_and_index(data, 0).ok()
            })
            .expect("macOS system font required for live Apple Vision CI test");

        let mut img = RgbaImage::from_pixel(640, 200, Rgba([255, 255, 255, 255]));
        let scale = PxScale::from(56.0);
        let scaled = font.as_scaled(scale);
        let mut pen_x = 60.0f32;
        let baseline_y = 120.0f32;
        for ch in "Settings 123".chars() {
            let gid = scaled.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(pen_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bb.min.x as i32 + gx as i32;
                    let py = bb.min.y as i32 + gy as i32;
                    if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height()
                    {
                        let v = ((1.0 - cov) * 255.0).round() as u8;
                        img.put_pixel(px as u32, py as u32, Rgba([v, v, v, 255]));
                    }
                });
            }
            pen_x += scaled.h_advance(gid);
        }

        let mut png_bytes = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut png_bytes, ImageFormat::Png)
            .unwrap();

        let elements = engine
            .extract(
                png_bytes.get_ref(),
                &OcrOptions {
                    lang: Some("en-US".to_string()),
                    ..Default::default()
                },
            )
            .expect("Apple Vision extract should succeed on macOS");
        assert!(
            elements
                .iter()
                .any(|el| el.label.to_ascii_lowercase().contains("settings")),
            "expected Apple Vision to detect 'Settings', got: {elements:?}"
        );
        for el in &elements {
            assert!(el.bounds.x >= 0 && el.bounds.x + el.bounds.width <= 640);
            assert!(el.bounds.y >= 0 && el.bounds.y + el.bounds.height <= 200);
        }
    }
}
