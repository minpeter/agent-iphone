//! `agent-iphone-vision`: OCR engine trait, macOS Apple Vision, Tesseract/ONNX backends,
//! Cobalt `#3A5CFF` Set-of-Mark overlays, coordinate transforms, visual diff, and guards.

pub mod budget;
pub mod coordinates;
pub mod diff;
pub mod error;
pub mod fusion;
pub mod glimpse;
pub mod guards;
pub mod macos_vision;
pub mod ocr;
pub mod onnx_vision;
pub mod otp_redact;
pub mod quality;
pub mod redact;
pub mod siglip;
pub mod som;
pub mod widgets;
pub mod wireframe;

pub use budget::{
    DEFAULT_BUDGET_MAX_DIM, DEFAULT_FAST_JPEG_QUALITY, EncodedScreenshot,
    MAX_BASE64_SCREENSHOT_BYTES, MAX_RAW_SCREENSHOT_BYTES, ScreenshotBudgetConfig,
    ScreenshotFormat, base64_encoded_len, downscale_to_box, encode_fast_screenshot,
    encode_fast_screenshot_inline, enforce_image_budget, enforce_screenshot_budget,
    fit_dimensions_in_box, is_high_bit_depth_image, normalize_to_8bit_rgb,
};
pub use coordinates::{
    CoordinateSpace, HID_MAX, Orientation, ScreenGeometry, from_hid_point,
    inverse_transform_hid_point, parse_display_geometry, to_hid_point, to_oriented_hid_point,
    transform_hid_point,
};
pub use diff::{
    DEFAULT_WAIT_AUTH_IGNORE_TOP_RATIO, DEFAULT_WAIT_AUTH_SETTLE, DEFAULT_WAIT_AUTH_THRESHOLD,
    DEFAULT_WAIT_STABLE_IGNORE_TOP_RATIO, DEFAULT_WAIT_STABLE_POLL_INTERVAL,
    DEFAULT_WAIT_STABLE_SETTLE, DEFAULT_WAIT_STABLE_THRESHOLD, DEFAULT_WAIT_STABLE_TIMEOUT,
    VisualDiff, compute_visual_diff, crop_region, decode_rgb, is_black_frame, is_blank_frame,
    recommended_ignore_top_ratio,
};
pub use error::{VisionError, VisionResult};
pub use fusion::{
    DEFAULT_FUSION_CONTAINMENT_THRESHOLD, DEFAULT_FUSION_IOU_THRESHOLD, DEFAULT_FUSION_ROW_BAND_PX,
    DEFAULT_MAX_CONTAINMENT_AREA_RATIO, ElementProvenance, FusedElement, FusionOptions,
    FusionResult, estimate_ax_canvas_coverage, fuse_ax_and_ocr,
};
pub use glimpse::{
    DEFAULT_GLIMPSE_MAX_DIM, DEFAULT_GLIMPSE_PADDING_PX, DEFAULT_GLIMPSE_POINT_RADIUS_PX,
    DEFAULT_GLIMPSE_ZOOM, GlimpseResult, GlimpseSpec, GlimpseTarget, GlimpseTransform,
    MAX_GLIMPSE_DIM, MAX_GLIMPSE_ZOOM, crop_and_zoom_glimpse, crop_and_zoom_glimpse_image,
    resolve_glimpse_crop_rect,
};
pub use guards::{
    BANNER_DISMISS_FROM_NORM, BANNER_DISMISS_TO_NORM, BANNER_GUARD_MAX_Y_RATIO,
    BannerDetectionResult, CallButtonNorm, CallDetectionResult, DEFAULT_BANNER_WAIT_TIMEOUT,
    detect_incoming_call, detect_top_push_banner,
};
pub use macos_vision::AppleVisionEngine;
pub use ocr::{
    BackendProbeStatus, Bounds, ElementChangeItem, ElementDiffItem, ElementsMode, ObservationDiff,
    ObservationGeometry, ObservationRecord, OcrBackendKind, OcrEngine, OcrFallbackDiagnostics,
    OcrOptions, Point2i, TesseractEngine, TesseractInfo, UiElement, choose_ocr_lang,
    detect_tesseract_info, diagnose_ocr_backends, diff_observations, is_interactive_ui_role,
    make_observation_id, merge_ocr_elements, parse_tesseract_tsv, recover_bottom_tab_bar_slots,
    resolve_element_target, sha256_hex, stabilize_element_refs,
};
pub use onnx_vision::{
    AETHER_DYNAMIC_MIN_SIDE, AETHER_DYNAMIC_STRIDE, AETHER_MAX_SIDE_ENV, AETHER_UI_CONF_ENV,
    AETHER_UI_DETECT_FILENAME, AETHER_UI_OMEGA_FILENAME, AetherModelVariant, AetherSlotStatus,
    DBNET_MAX_SIDE_ENV, DEFAULT_AETHER_DEDUP_IOU, DEFAULT_AETHER_DEDUP_NESTED,
    DEFAULT_AETHER_UI_CONF, DEFAULT_AETHER_UI_OMEGA_CONF, DEFAULT_DFINE_CONF, DEFAULT_EP_CASCADE,
    DEFAULT_VISION_RAW_MAX_BOXES, DEFAULT_VISION_RAW_TAIL_CONF, LocalOcrModelsStatus,
    MAX_MODEL_DOWNLOAD_BYTES, ModelCacheInspection, ModelDownloadOutcome, ModelDownloadSpec,
    ModelFetchReport, NO_MODEL_AUTO_FETCH_ENV, OFFLINE_ENV, ONNX_THREADS_ENV, ORT_EP_ENV,
    PINNED_AETHER_COMMIT, PINNED_AETHER_FAST_SHA256, PINNED_AETHER_FAST_URL,
    PINNED_AETHER_M_SHA256, PINNED_AETHER_M_URL, PINNED_AETHER_NANO_SHA256, PINNED_AETHER_NANO_URL,
    PINNED_AETHER_OMEGA_PRO_SHA256, PINNED_AETHER_OMEGA_PRO_URL, PINNED_AETHER_OMEGA_S_SHA256,
    PINNED_AETHER_OMEGA_S_URL, PINNED_AETHER_PRO_SHA256, PINNED_AETHER_PRO_URL,
    PINNED_AETHER_S_SHA256, PINNED_AETHER_S_URL, RawAetherBox, RawOcrBox, UI_SEMANTIC_ROLES_10,
    VisionRawSnapshot, VisionRuntimeInfo, active_execution_provider, active_icon_detector_file,
    aether_auto_routing_ready, aether_model_spec_for_variant, aether_model_specs,
    annotate_switch_states, appearance_from_luma, are_onnx_ocr_models_verified_local,
    candidate_vision_cache_dirs, classify_switch_state_rgb, compute_dark_mode_gamma,
    compute_dynamic_canvas, compute_mean_luma_rgb, decode_dfine_outputs,
    decode_dfine_outputs_with_roles, decode_dfine_outputs_with_roles_xy, decode_dfine_raw_tail_xy,
    dedup_ui_boxes_with_roles, default_vision_model_specs, detect_aether_ui_raw_only_rgb,
    detect_vision_info, discover_ort_dylib_candidates_in_dirs, discover_vision_cache_dir_from,
    download_aether_models_with_options, download_aether_variants_with_options,
    download_vision_models, download_vision_models_with_options, ensure_ocr_models,
    ensure_ocr_models_local_only, ensure_ocr_models_with_options, execution_provider_cascade,
    fuse_text_and_icons, fuse_text_and_icons_with_roles, inspect_aether_slots, inspect_model_cache,
    install_aether_ui_model, is_symbol_soup_ocr_label, model_auto_fetch_disabled, nms_boxes_xyxy,
    normalize_ep_name, normalize_ocr_whitespace, ort_runtime_available,
    recognize_with_onnx_local_only, recognize_with_onnx_local_only_rgb,
    recognize_with_onnx_local_only_rgb_with_raw, resolve_aether_ui_min_conf, resolve_onnx_input_hw,
    resolve_onnx_input_hw_for_image, resolve_onnx_input_size, resolve_vision_cache_dir,
    select_aether_detector_slot, semantic_role_for_class, verify_ocr_models_local_only,
    vision_model_specs_with_options,
};
pub use otp_redact::{
    DEFAULT_OTP_CONTEXT_RADIUS_PX, DEFAULT_OTP_REDACT_PADDING_PX, OTP_REDACTED_PLACEHOLDER,
    OtpDetection, OtpMatchReason, OtpRedactionConfig, OtpRedactionReport, RedactedBox,
    contains_otp_keyword, detect_otp_elements, detect_otp_elements_with_image_height,
    find_otp_code_spans, redact_otp_boxes_in_image, redact_otp_boxes_in_rgb,
    redact_otp_boxes_in_rgba, redact_otp_in_png, scrub_otp_text,
};
pub use quality::{
    AxQuality, AxTreeQuality, BLIND_AREA_PARTIAL_RATIO, BLIND_AREA_UNUSABLE_RATIO,
    assess_ax_tree_quality,
};
pub use redact::{
    DEFAULT_PRIVACY_BORDER_RGBA, DEFAULT_PRIVACY_FILL_RGBA, DEFAULT_REDACT_PADDING_PX,
    RedactedRegionSummary, RedactionMaskStyle, RedactionRegion, ScreenshotRedactionConfig,
    ScreenshotRedactionReport, mask_png_regions, redact_png_bounds, redact_png_regions,
    redact_rgba_regions, render_privacy_curtain_png,
};
pub use siglip::{
    CANONICAL_MOBILE_ICON_PROMPTS, IconPromptEntry, IconPrototype, IconPrototypeBank,
    IconSemanticMatch, IconSemanticsConfig, SIGLIP2_DEFAULT_MIN_MARGIN,
    SIGLIP2_DEFAULT_MIN_SIMILARITY, SIGLIP2_EMBEDDING_DIM, SIGLIP2_INPUT_SIZE,
    SIGLIP2_INT8_SIZE_MIB, SIGLIP2_LICENSE, SIGLIP2_MODEL_ID, SIGLIP2_VISION_INT8_FILENAME,
    SIGLIP2_VISION_INT8_UPSTREAM_PATH, SiglipModelSpec, classify_icon_crop_offline,
    cosine_similarity_l2, enrich_unlabeled_icons_with_siglip, is_license_permitted,
    is_siglip_model_cached, l2_normalize, siglip2_model_spec,
};
pub use som::{
    DEFAULT_INLINE_IMAGE_FORMAT, DEFAULT_INLINE_IMAGE_MAX_DIM, DEFAULT_INLINE_IMAGE_QUALITY,
    InlineImageBlock, MAX_MCP_INLINE_IMAGE_DIM, SOM_COBALT, SOM_HALO_DARK, SOM_HALO_LIGHT,
    SOM_SWITCH_OFF, SOM_SWITCH_ON, SomBadgePlacement, SomFilterMode, SomIndexStyle,
    SomRenderOptions, SomRenderReport, clamp_mcp_inline_max_dim, draw_coordinate_grid,
    draw_coordinate_grid_rgba, draw_som_markup, draw_som_markup_rgba, draw_som_markup_v2,
    draw_som_markup_v2_rgba, encode_inline_image,
};
pub use widgets::{
    DEFAULT_KERNEL_CONSENSUS_RADIUS_PX, DEFAULT_POINT_SNAP_RADIUS_PX, PointSnapResult,
    SoftKeyboardState, SpinnerMotionReport, SpinnerRegion, WidgetStateKind, WidgetStateObservation,
    detect_soft_keyboard, detect_spinner_motion, detect_widget_states, snap_point_to_element,
    spatial_kernel_consensus,
};
pub use wireframe::{
    DEFAULT_WIREFRAME_IGNORE_TOP_RATIO, DEFAULT_WIREFRAME_MIN_LABELED_ELEMENTS, DrmBlankStatus,
    WireframeConfig, WireframeReport, WireframeRole, classify_wireframe_role,
    count_labeled_elements, detect_drm_blank_screen, render_ax_wireframe_rgba,
    synthesize_ax_wireframe_image, synthesize_ax_wireframe_png,
};

/// Name of the active OCR/vision engine that `extract_elements(..., ElementsMode::Auto, ...)` will select.
pub fn active_ocr_engine_name(tess: &TesseractInfo, vision: &VisionRuntimeInfo) -> &'static str {
    if AppleVisionEngine::new().is_available() {
        AppleVisionEngine::new().name()
    } else if vision.onnx_feature_enabled && vision.ocr_available {
        "onnx"
    } else if tess.available {
        "tesseract"
    } else {
        "none"
    }
}

/// Actionable explanation when `elements_engine` resolves to `"none"` on the current OS.
pub fn ocr_unavailable_hint(tess: &TesseractInfo, vision: &VisionRuntimeInfo) -> Option<String> {
    if active_ocr_engine_name(tess, vision) != "none" {
        return None;
    }
    let onnx_note = if !vision.onnx_feature_enabled {
        "ONNX vision feature not enabled in this build"
    } else {
        "ONNX models not cached"
    };
    if cfg!(windows) {
        Some(format!(
            "elements_engine is 'none' because Apple Vision is macOS-only, Tesseract was not found in PATH or Program Files\\Tesseract-OCR, and {onnx_note}. \
Install Tesseract (`winget install UB-Mannheim.TesseractOCR` or `choco install tesseract`) and ensure `tesseract.exe` is in PATH, \
or use `read`/`find` (RemoteAX) which does not require local OCR."
        ))
    } else {
        Some(format!(
            "elements_engine is 'none' because Apple Vision is macOS-only, Tesseract was not found in PATH, and {onnx_note}. \
Install Tesseract (e.g. `sudo apt install tesseract-ocr tesseract-ocr-kor` or `sudo pacman -S tesseract tesseract-data-eng tesseract-data-kor`), \
or use `read`/`find` (RemoteAX) which does not require local OCR."
        ))
    }
}

/// Actionable warning when OCR falls back to degraded Tesseract instead of Apple Vision or ONNX.
pub fn ocr_degraded_warning(tess: &TesseractInfo, vision: &VisionRuntimeInfo) -> Option<String> {
    if active_ocr_engine_name(tess, vision) != "tesseract" {
        return None;
    }
    if !vision.onnx_feature_enabled && vision.models_cached {
        Some(format!(
            "Degraded OCR fallback (tesseract): ONNX vision feature is disabled in this build even though models are cached in '{}'. \
             Korean/UI text accuracy and icon detection are degraded. Rebuild or reinstall with `--features onnx` (or use `read`/`find` RemoteAX).",
            vision.cache_dir
        ))
    } else if !vision.onnx_feature_enabled {
        Some(
            "Degraded OCR fallback (tesseract): ONNX vision feature is disabled in this build. \
             Korean/UI text accuracy and icon detection are degraded. Rebuild or reinstall with `--features onnx` (or use `read`/`find` RemoteAX)."
                .to_string(),
        )
    } else {
        Some(format!(
            "Degraded OCR fallback (tesseract): ONNX vision models are not cached in '{}'. \
             Korean/UI text accuracy and icon detection are degraded. Cache ONNX models or use `read`/`find` RemoteAX.",
            vision.cache_dir
        ))
    }
}

/// Select the best available OCR/vision engine for the requested `ElementsMode`.
pub fn extract_elements(
    image_bytes: &[u8],
    mode: ElementsMode,
    options: &OcrOptions,
) -> VisionResult<(Vec<UiElement>, &'static str)> {
    let (els, eng, _errors) = extract_elements_with_errors(image_bytes, mode, options)?;
    Ok((els, eng))
}

type ExtractedElementsWithErrors = (Vec<UiElement>, &'static str, Vec<(OcrBackendKind, String)>);

fn extract_elements_with_errors(
    image_bytes: &[u8],
    mode: ElementsMode,
    options: &OcrOptions,
) -> VisionResult<ExtractedElementsWithErrors> {
    let mut fallback_errors: Vec<(OcrBackendKind, String)> = Vec::new();
    match mode {
        ElementsMode::None => Ok((Vec::new(), "none", fallback_errors)),
        ElementsMode::Ax => Ok((Vec::new(), "ax", fallback_errors)),
        ElementsMode::Ocr
        | ElementsMode::Hybrid
        | ElementsMode::Vision
        | ElementsMode::VisionOcr
        | ElementsMode::Auto => {
            let prefer_detector_only =
                !options.skip_icon_detector && (options.skip_ocr || mode == ElementsMode::Vision);
            let apple = AppleVisionEngine::new();
            if !prefer_detector_only && apple.is_available() {
                match apple.extract(image_bytes, options) {
                    Ok(els) => return Ok((els, apple.name(), fallback_errors)),
                    Err(err) => {
                        tracing::warn!(
                            "Apple Vision OCR failed ({err}); falling back to ONNX/Tesseract"
                        );
                        fallback_errors.push((OcrBackendKind::AppleVision, err.to_string()));
                    }
                }
            }
            #[cfg(feature = "onnx")]
            {
                let onnx = onnx_vision::onnx_runtime::OnnxVisionEngine::new(None);
                if onnx.is_available() {
                    let mut onnx_opts = options.clone();
                    if mode == ElementsMode::Ocr {
                        onnx_opts.skip_icon_detector = true;
                        onnx_opts.skip_ocr = false;
                    } else if prefer_detector_only {
                        onnx_opts.skip_ocr = true;
                    }
                    match onnx.extract(image_bytes, &onnx_opts) {
                        Ok(els) => return Ok((els, onnx.name(), fallback_errors)),
                        Err(err) => {
                            tracing::warn!(
                                "ONNX vision OCR failed ({err}); falling back to Tesseract"
                            );
                            fallback_errors.push((OcrBackendKind::Onnx, err.to_string()));
                        }
                    }
                }
            }
            if prefer_detector_only && apple.is_available() {
                match apple.extract(image_bytes, options) {
                    Ok(els) => return Ok((els, apple.name(), fallback_errors)),
                    Err(err) => {
                        tracing::warn!(
                            "Apple Vision OCR fallback failed ({err}); falling back to Tesseract"
                        );
                        fallback_errors.push((OcrBackendKind::AppleVision, err.to_string()));
                    }
                }
            }
            let tess = TesseractEngine::default();
            if tess.is_available() {
                Ok((
                    tess.extract(image_bytes, options)?,
                    tess.name(),
                    fallback_errors,
                ))
            } else {
                Ok((Vec::new(), "none", fallback_errors))
            }
        }
    }
}

/// Probe the current host's OCR/vision backends in deterministic `AppleVision -> Onnx -> Tesseract` order.
pub fn probe_ocr_fallback_diagnostics() -> OcrFallbackDiagnostics {
    let apple_available = AppleVisionEngine::new().is_available();
    let vision = detect_vision_info(None);
    let tess = detect_tesseract_info(None);
    diagnose_ocr_backends(&tess, &vision, apple_available)
}

/// Extract UI elements and return deterministic backend fallback diagnostics alongside them.
pub fn extract_elements_with_diagnostics(
    image_bytes: &[u8],
    mode: ElementsMode,
    options: &OcrOptions,
) -> VisionResult<(Vec<UiElement>, OcrFallbackDiagnostics)> {
    if matches!(mode, ElementsMode::None | ElementsMode::Ax) {
        return Ok((
            Vec::new(),
            OcrFallbackDiagnostics {
                selected: OcrBackendKind::None,
                fallback_order: vec![
                    OcrBackendKind::AppleVision,
                    OcrBackendKind::Onnx,
                    OcrBackendKind::Tesseract,
                ],
                probes: Vec::new(),
                hint: None,
            },
        ));
    }
    let mut diag = probe_ocr_fallback_diagnostics();
    let (elements, engine_name, fallback_errors) =
        extract_elements_with_errors(image_bytes, mode, options)?;
    diag.selected = match engine_name {
        "apple-vision" => OcrBackendKind::AppleVision,
        "onnx" | "onnx-vision" => OcrBackendKind::Onnx,
        "tesseract" => OcrBackendKind::Tesseract,
        _ => OcrBackendKind::None,
    };
    for probe in &mut diag.probes {
        probe.selected = probe.backend == diag.selected;
        if let Some((_, err)) = fallback_errors.iter().find(|(b, _)| *b == probe.backend) {
            probe.detail = format!("{} (runtime fallback error: {err})", probe.detail);
        }
    }
    Ok((elements, diag))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_unavailable_hint_explains_missing_engine_when_none() {
        let missing_tess = TesseractInfo {
            available: false,
            binary: None,
            languages: vec![],
        };
        let missing_vision = VisionRuntimeInfo {
            available: false,
            ocr_available: false,
            icon_detector_available: false,
            onnx_feature_enabled: false,
            ort_runtime_available: false,
            models_cached: false,
            omniparser_cached: false,
            korean_rec_cached: false,
            cache_dir: "/tmp/models".into(),
            ocr_engine: None,
            icon_detector: None,
        };
        let hint = ocr_unavailable_hint(&missing_tess, &missing_vision);
        if cfg!(target_os = "macos") {
            assert!(hint.is_none());
        } else {
            let text =
                hint.expect("non-macOS with no tesseract/onnx must explain why engine is none");
            assert!(text.contains("elements_engine is 'none'"));
            assert!(text.contains("Tesseract"));
            assert!(text.contains("RemoteAX"));
        }

        let present_tess = TesseractInfo {
            available: true,
            binary: Some("/usr/bin/tesseract".into()),
            languages: vec!["eng".into()],
        };
        assert!(ocr_unavailable_hint(&present_tess, &missing_vision).is_none());
    }

    #[test]
    fn ocr_degraded_warning_flags_tesseract_fallback() {
        let present_tess = TesseractInfo {
            available: true,
            binary: Some("/usr/bin/tesseract".into()),
            languages: vec!["eng".into(), "kor".into()],
        };
        let cached_disabled = VisionRuntimeInfo {
            available: false,
            ocr_available: false,
            icon_detector_available: false,
            onnx_feature_enabled: false,
            ort_runtime_available: false,
            models_cached: true,
            omniparser_cached: true,
            korean_rec_cached: true,
            cache_dir: "/tmp/models".into(),
            ocr_engine: None,
            icon_detector: None,
        };
        let warn = ocr_degraded_warning(&present_tess, &cached_disabled);
        if cfg!(target_os = "macos") {
            assert!(warn.is_none());
        } else {
            let text = warn.expect("non-macOS tesseract fallback must emit degraded warning");
            assert!(text.contains("Degraded OCR fallback (tesseract)"));
            assert!(text.contains("--features onnx"));
            assert!(text.contains("/tmp/models"));
        }

        let onnx_active = VisionRuntimeInfo {
            available: true,
            ocr_available: true,
            icon_detector_available: true,
            onnx_feature_enabled: true,
            ort_runtime_available: true,
            models_cached: true,
            omniparser_cached: true,
            korean_rec_cached: true,
            cache_dir: "/tmp/models".into(),
            ocr_engine: Some("PP-OCRv5".into()),
            icon_detector: Some("OmniParser".into()),
        };
        assert!(ocr_degraded_warning(&present_tess, &onnx_active).is_none());
    }

    #[test]
    fn icon_detector_only_cache_is_not_reported_as_onnx_ocr() {
        let missing_tess = TesseractInfo {
            available: false,
            binary: None,
            languages: vec![],
        };
        let present_tess = TesseractInfo {
            available: true,
            binary: Some("/usr/bin/tesseract".into()),
            languages: vec!["eng".into(), "kor".into()],
        };
        let icon_only = VisionRuntimeInfo {
            available: true,
            ocr_available: false,
            icon_detector_available: true,
            onnx_feature_enabled: true,
            ort_runtime_available: true,
            models_cached: false,
            omniparser_cached: true,
            korean_rec_cached: false,
            cache_dir: "/tmp/models".into(),
            ocr_engine: None,
            icon_detector: Some("omniparser-yolov8-onnx".into()),
        };
        if !cfg!(target_os = "macos") {
            assert_eq!(active_ocr_engine_name(&missing_tess, &icon_only), "none");
            assert_eq!(
                active_ocr_engine_name(&present_tess, &icon_only),
                "tesseract"
            );
            assert!(ocr_unavailable_hint(&missing_tess, &icon_only).is_some());
            assert!(ocr_degraded_warning(&present_tess, &icon_only).is_some());
        }

        let ocr_only = VisionRuntimeInfo {
            available: true,
            ocr_available: true,
            icon_detector_available: false,
            onnx_feature_enabled: true,
            ort_runtime_available: true,
            models_cached: true,
            omniparser_cached: false,
            korean_rec_cached: true,
            cache_dir: "/tmp/models".into(),
            ocr_engine: Some("ort-rapidocr".into()),
            icon_detector: None,
        };
        if !cfg!(target_os = "macos") {
            assert_eq!(active_ocr_engine_name(&missing_tess, &ocr_only), "onnx");
            assert_eq!(active_ocr_engine_name(&present_tess, &ocr_only), "onnx");
        }
    }

    #[test]
    fn extract_elements_ax_mode_skips_ocr_engines() {
        // Invalid image bytes would fail decoding if Tesseract/ONNX/AppleVision ran.
        let (els, engine) = extract_elements(
            b"not-a-valid-image",
            ElementsMode::Ax,
            &OcrOptions::default(),
        )
        .expect("ElementsMode::Ax must return immediately without invoking OCR");
        assert!(els.is_empty());
        assert_eq!(engine, "ax");

        let (els2, diag) = extract_elements_with_diagnostics(
            b"not-a-valid-image",
            ElementsMode::Ax,
            &OcrOptions::default(),
        )
        .expect("Ax diagnostics must skip OCR probing");
        assert!(els2.is_empty());
        assert_eq!(diag.selected, OcrBackendKind::None);
        assert!(diag.probes.is_empty());
    }

    #[test]
    fn active_ocr_engine_requires_ocr_available_not_just_models_cached() {
        let missing_tess = TesseractInfo {
            available: false,
            binary: None,
            languages: vec![],
        };
        let cached_unavailable = VisionRuntimeInfo {
            available: false,
            ocr_available: false,
            icon_detector_available: false,
            onnx_feature_enabled: true,
            ort_runtime_available: false,
            models_cached: true,
            omniparser_cached: false,
            korean_rec_cached: true,
            cache_dir: "/tmp/models".into(),
            ocr_engine: None,
            icon_detector: None,
        };
        if !cfg!(target_os = "macos") {
            assert_eq!(
                active_ocr_engine_name(&missing_tess, &cached_unavailable),
                "none"
            );
        }
    }
}
