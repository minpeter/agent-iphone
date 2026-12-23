//! Optional ONNX neural vision helpers (RapidOCR + OmniParser YOLOv8 icon fusion).
//!
//! Pure-Rust NMS, text+icon fusion (`fuse_text_and_icons`), and model cache probing
//! are always compiled; ONNX Runtime inference (`ort`) is enabled via the `onnx` feature.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{VisionError, VisionResult};
use crate::ocr::{Bounds, UiElement};

pub const VISION_MODEL_DIR_ENV: &str = "AGENT_IPHONE_MODEL_DIR";
pub const VISION_MODEL_BASE_URL_ENV: &str = "AGENT_IPHONE_MODEL_BASE_URL";
pub const OFFLINE_ENV: &str = "AGENT_IPHONE_OFFLINE";
pub const NO_MODEL_AUTO_FETCH_ENV: &str = "AGENT_IPHONE_NO_MODEL_AUTO_FETCH";
pub const DEFAULT_VISION_MODEL_BASE_URL: &str =
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65";
pub const PINNED_OCR_DET_URL: &str = "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/detection/v5/det.onnx";
pub const PINNED_OCR_DET_SHA256: &str =
    "61824840edf6e74581898930b8091b1b2318f4b2705a2e8a40ad3de7ac480133";
pub const PINNED_OCR_DET_ALT_SHA256S: [&str; 2] = [
    "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
];
pub const PINNED_KOREAN_REC_URL: &str = "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/rec.onnx";
pub const PINNED_KOREAN_REC_SHA256: &str =
    "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa";
pub const PINNED_KOREAN_DICT_URL: &str = "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/dict.txt";
pub const PINNED_KOREAN_DICT_SHA256: &str =
    "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7";
/// Immutable Hugging Face commit for `minpeter/aether` (Apache-2.0, AetherUI v6.0.1 release).
pub const PINNED_AETHER_COMMIT: &str = "6d785bd75c00d24bce3f78d5762a50cfc4402b57";
pub const PINNED_AETHER_NANO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-nano.onnx";
pub const PINNED_AETHER_NANO_SHA256: &str =
    "572a31466a8cb8ea4199c6bebc9a03c2b1af6939af9621a60be4ff71ccfb264e";
pub const PINNED_AETHER_FAST_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-fast.onnx";
pub const PINNED_AETHER_FAST_SHA256: &str =
    "9e97006d19d5ca2a931c754ba24adda4b148e546c83dfff556fabbeed23479fb";
pub const PINNED_AETHER_M_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-m.onnx";
pub const PINNED_AETHER_M_SHA256: &str =
    "772ca887776435265c64584fa42eb8de517309af731945d595852a2f5725b977";
pub const PINNED_AETHER_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-s.onnx";
pub const PINNED_AETHER_S_SHA256: &str =
    "1556a55b443a71c021fb9ffbf967b599cc9bdbcb6dd5e4ae93b2559cc0d8b65e";
pub const PINNED_AETHER_OMEGA_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-v6-omega-s.onnx";
pub const PINNED_AETHER_OMEGA_S_SHA256: &str =
    "3e8f4c053cbd2120400ebf6464afe25fb92ba1a5bae743791ff0fd41eac39295";
pub const PINNED_AETHER_PRO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-pro-v2.onnx";
pub const PINNED_AETHER_PRO_SHA256: &str =
    "89d115cf7fa3ba7adb2ea6742ed879608deb4b4f12e66ce4ba17c7851fb6595a";
pub const PINNED_AETHER_OMEGA_PRO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/6d785bd75c00d24bce3f78d5762a50cfc4402b57/aether-omega-pro-v1.onnx";
pub const PINNED_AETHER_OMEGA_PRO_SHA256: &str =
    "62da87b1488416cb1f63127b05cf2ca2739ebb6ed58912a867308e9f874b2967";
pub const ONNX_THREADS_ENV: &str = "AGENT_IPHONE_ONNX_THREADS";
pub const DBNET_MAX_SIDE_ENV: &str = "AGENT_IPHONE_DBNET_MAX_SIDE";
pub const AETHER_MAX_SIDE_ENV: &str = "AGENT_IPHONE_AETHER_MAX_SIDE";
pub const AETHER_DYNAMIC_STRIDE: u32 = 32;
pub const AETHER_DYNAMIC_MIN_SIDE: u32 = 160;

/// Supported commit-pinned `minpeter/aether@6d785bd7` ONNX UI detector variants (AetherUI v6.0.1 Dynamic + Pro).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AetherModelVariant {
    /// 12.8 MiB 1-class ultra-fast dynamic mobile UI detector (`aether-v6-nano.onnx`, dyn640 s=32, conf 0.45).
    Nano,
    /// 20.2 MiB 1-class default speed/accuracy dynamic mobile UI detector (`aether-v6-fast.onnx`, dyn640 s=32, conf 0.45).
    Fast,
    /// 35.9 MiB 1-class balanced general dynamic UI detector (`aether-v6-m.onnx`, dyn768 s=32, conf 0.45).
    M,
    /// 37.1 MiB 1-class high-resolution dynamic UI detector (`aether-v6-s.onnx`, dyn768 s=32, conf 0.45).
    S,
    /// 160.3 MiB 1-class high-accuracy UI detector (`aether-pro-v2.onnx`, 960px, conf 0.65).
    Pro,
    /// 38.4 MiB 10-role semantic dynamic UI detector (`aether-v6-omega-s.onnx`, dyn768 s=32, conf 0.45).
    OmegaS,
    /// 162.2 MiB 10-role high-accuracy semantic detector (`aether-omega-pro-v1.onnx`, 960px, conf 0.50).
    OmegaPro,
}

impl AetherModelVariant {
    pub const ALL: [Self; 7] = [
        Self::Nano,
        Self::Fast,
        Self::M,
        Self::S,
        Self::Pro,
        Self::OmegaS,
        Self::OmegaPro,
    ];

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "nano" | "aether-nano" | "aether-v6-nano" | "aether-v5-nano" | "aether-nano-v1" => {
                Some(Self::Nano)
            }
            "fast" | "aether-fast" | "aether-v6-fast" | "aether-v5-fast" => Some(Self::Fast),
            "m" | "medium" | "aether-m" | "aether-v6-m" | "aether-v5-m" => Some(Self::M),
            "s" | "small" | "aether-s" | "aether-v6-s" | "aether-v5-s" | "aether-s-v1" => {
                Some(Self::S)
            }
            "pro" | "aether-pro" | "aether-pro-v2" => Some(Self::Pro),
            "omega" | "omega-s" | "aether-omega" | "aether-omega-s" | "aether-v6-omega-s"
            | "aether-v5-omega-s" | "aether-omega-s-v2" => Some(Self::OmegaS),
            "omega-pro" | "aether-omega-pro" | "aether-omega-pro-v1" => Some(Self::OmegaPro),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Fast => "fast",
            Self::M => "m",
            Self::S => "s",
            Self::Pro => "pro",
            Self::OmegaS => "omega-s",
            Self::OmegaPro => "omega-pro",
        }
    }

    pub const fn hf_filename(self) -> &'static str {
        match self {
            Self::Nano => "aether-v6-nano.onnx",
            Self::Fast => "aether-v6-fast.onnx",
            Self::M => "aether-v6-m.onnx",
            Self::S => "aether-v6-s.onnx",
            Self::Pro => "aether-pro-v2.onnx",
            Self::OmegaS => "aether-v6-omega-s.onnx",
            Self::OmegaPro => "aether-omega-pro-v1.onnx",
        }
    }

    pub const fn max_side(self) -> u32 {
        match self {
            Self::Nano | Self::Fast => 640,
            Self::M | Self::S | Self::OmegaS => 768,
            Self::Pro | Self::OmegaPro => 960,
        }
    }

    pub const fn is_dynamic(self) -> bool {
        matches!(
            self,
            Self::Nano | Self::Fast | Self::M | Self::S | Self::OmegaS
        )
    }

    pub const fn slot_filename(self) -> &'static str {
        match self {
            Self::Nano | Self::Fast | Self::M | Self::S | Self::Pro => AETHER_UI_DETECT_FILENAME,
            Self::OmegaS | Self::OmegaPro => AETHER_UI_OMEGA_FILENAME,
        }
    }

    pub const fn is_omega(self) -> bool {
        matches!(self, Self::OmegaS | Self::OmegaPro)
    }

    pub const fn pinned_url(self) -> &'static str {
        match self {
            Self::Nano => PINNED_AETHER_NANO_URL,
            Self::Fast => PINNED_AETHER_FAST_URL,
            Self::M => PINNED_AETHER_M_URL,
            Self::S => PINNED_AETHER_S_URL,
            Self::Pro => PINNED_AETHER_PRO_URL,
            Self::OmegaS => PINNED_AETHER_OMEGA_S_URL,
            Self::OmegaPro => PINNED_AETHER_OMEGA_PRO_URL,
        }
    }

    pub const fn pinned_sha256(self) -> &'static str {
        match self {
            Self::Nano => PINNED_AETHER_NANO_SHA256,
            Self::Fast => PINNED_AETHER_FAST_SHA256,
            Self::M => PINNED_AETHER_M_SHA256,
            Self::S => PINNED_AETHER_S_SHA256,
            Self::Pro => PINNED_AETHER_PRO_SHA256,
            Self::OmegaS => PINNED_AETHER_OMEGA_S_SHA256,
            Self::OmegaPro => PINNED_AETHER_OMEGA_PRO_SHA256,
        }
    }

    pub const fn recommended_conf(self) -> f32 {
        match self {
            Self::Nano | Self::Fast | Self::M | Self::S | Self::OmegaS => 0.45,
            Self::OmegaPro => 0.50,
            Self::Pro => 0.65,
        }
    }

    pub fn identify_by_sha256(sha: &str) -> Option<Self> {
        let norm = sha.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|v| v.pinned_sha256() == norm)
    }
}

/// Default lower confidence floor for pre-fusion raw detector telemetry (`vision_raw`)
/// used for offline self-augmentation and false-negative mining (never alters live agent output).
pub const DEFAULT_VISION_RAW_TAIL_CONF: f32 = 0.15;
/// Maximum number of pre-fusion `aether_boxes` retained in `vision_raw`.
pub const DEFAULT_VISION_RAW_MAX_BOXES: usize = 150;

/// Single pre-fusion UI detector prediction retained in trajectory `vision_raw`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawAetherBox {
    pub bounds: Bounds,
    /// Top predicted probability in `[0.0, 1.0]`.
    pub confidence: f32,
    pub role: String,
    /// Probability for `role` in `[0.0, 1.0]`.
    pub role_confidence: f32,
    /// Top-2 `(role, prob)` pairs for multi-class (e.g. 10-role Omega) detectors.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub role_probs: Vec<(String, f32)>,
}

/// Single pre-fusion OCR line prediction retained in trajectory `vision_raw` (OTP-scrubbed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawOcrBox {
    pub bounds: Bounds,
    pub label: String,
    /// OCR confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Pre-fusion Vision/OCR output and detector metadata recorded in trajectory artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionRawSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_sha256_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conf_threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_tail_conf: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_canvas: Option<[u32; 2]>,
    pub ocr_backend: String,
    #[serde(default)]
    pub aether_boxes: Vec<RawAetherBox>,
    #[serde(default)]
    pub ocr_boxes: Vec<RawOcrBox>,
}

/// Subsampled BT.601 mean luminance (`0.0..=255.0`) of an RGB screenshot.
pub fn compute_mean_luma_rgb(img: &image::RgbImage) -> f32 {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return 255.0;
    }
    let step = 8usize;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in (0..h as usize).step_by(step) {
        for x in (0..w as usize).step_by(step) {
            let p = img.get_pixel(x as u32, y as u32);
            sum += 0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]);
            count += 1;
        }
    }
    if count == 0 {
        255.0
    } else {
        (sum / count as f64) as f32
    }
}

/// Classify coarse UI appearance (`"dark" | "light" | "unknown"`) from subsampled mean luma.
pub fn appearance_from_luma(luma_mean: f32) -> &'static str {
    if luma_mean < 85.0 {
        "dark"
    } else if luma_mean >= 145.0 {
        "light"
    } else {
        "unknown"
    }
}

/// Decode D-FINE / AetherUI raw low-confidence tail predictions (`prob >= raw_tail_conf`)
/// sorted descending by confidence and capped at `max_boxes`, preserving top-2 `role_probs`
/// for multi-class detectors.
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_raw_tail_xy(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_w: f32,
    input_h: f32,
    pad_x: f32,
    pad_y: f32,
    scale_x: f32,
    scale_y: f32,
    orig_w: u32,
    orig_h: u32,
    raw_tail_conf: f32,
    max_boxes: usize,
) -> Vec<RawAetherBox> {
    if num_queries == 0
        || num_classes == 0
        || scale_x <= 0.0
        || scale_y <= 0.0
        || max_boxes == 0
        || logits.len() < num_queries * num_classes
        || pred_boxes.len() < num_queries * 4
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    for q in 0..num_queries {
        let row = &logits[q * num_classes..(q + 1) * num_classes];
        let mut best_cls = 0usize;
        let mut best_prob = 0.0f32;
        let mut second_cls: Option<usize> = None;
        let mut second_prob = -1.0f32;
        for (ci, &v) in row.iter().enumerate() {
            let p = 1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp());
            if p > best_prob {
                if ci > 0 || best_prob > 0.0 {
                    second_cls = Some(best_cls);
                    second_prob = best_prob;
                }
                best_prob = p;
                best_cls = ci;
            } else if p > second_prob {
                second_cls = Some(ci);
                second_prob = p;
            }
        }
        if best_prob < raw_tail_conf {
            continue;
        }
        let b = &pred_boxes[q * 4..(q + 1) * 4];
        let cx = b[0] * input_w;
        let cy = b[1] * input_h;
        let bw = b[2] * input_w;
        let bh = b[3] * input_h;
        let x1 = ((cx - bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y1 = ((cy - bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let x2 = ((cx + bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y2 = ((cy + bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let px_w = (x2 - x1).round() as i32;
        let px_h = (y2 - y1).round() as i32;
        if px_w < 8 || px_h < 8 {
            continue;
        }
        let role = semantic_role_for_class(best_cls, num_classes).to_string();
        let conf_r = (best_prob * 10_000.0).round() / 10_000.0;
        let mut role_probs = Vec::new();
        if num_classes > 1 {
            role_probs.push((role.clone(), conf_r));
            if let Some(sc) = second_cls
                && second_prob > 0.0
            {
                role_probs.push((
                    semantic_role_for_class(sc, num_classes).to_string(),
                    (second_prob * 10_000.0).round() / 10_000.0,
                ));
            }
        }
        out.push(RawAetherBox {
            bounds: Bounds {
                x: x1.round() as i32,
                y: y1.round() as i32,
                width: px_w,
                height: px_h,
            },
            confidence: conf_r,
            role,
            role_confidence: conf_r,
            role_probs,
        });
    }
    out.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if out.len() > max_boxes {
        out.truncate(max_boxes);
    }
    out
}

/// Offline inspection details for one cached AetherUI detector slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AetherSlotStatus {
    pub slot: String,
    pub filename: String,
    pub path: String,
    pub present: bool,
    pub size_bytes: Option<u64>,
    pub sha256: Option<String>,
    pub detected_variant: Option<String>,
    pub verified: Option<bool>,
}
pub const MAX_VISION_MODEL_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_MODEL_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;
pub const AETHER_UI_DETECT_FILENAME: &str = "aether_ui_detect.onnx";
pub const AETHER_UI_OMEGA_FILENAME: &str = "aether_ui_omega_detect.onnx";
pub const AETHER_UI_CONF_ENV: &str = "AGENT_IPHONE_AETHER_CONF";
/// Calibrated default confidence threshold for single-class `AetherUI` v6 models
/// (`aether-v6-nano` / `aether-v6-fast` / `aether-v6-m` / `aether-v6-s` operating point: `0.45`).
pub const DEFAULT_AETHER_UI_CONF: f32 = 0.45;
/// Calibrated default confidence threshold for 10-role semantic `AetherUI-Omega` v6 models.
pub const DEFAULT_AETHER_UI_OMEGA_CONF: f32 = 0.45;
/// Default IoU threshold for deduplicating overlapping Micro/Macro queries from `AetherUI` / D-FINE.
pub const DEFAULT_AETHER_DEDUP_IOU: f64 = 0.50;
/// Default containment (`inter / min_area`) threshold for suppressing concentric Micro/Macro duplicates
/// when `max_area / min_area <= 2.4` (preserves distinct small icons inside larger cards/toolbars).
pub const DEFAULT_AETHER_DEDUP_NESTED: f64 = 0.82;
/// Default confidence threshold for legacy D-FINE / RT-DETRv2 icon detectors.
pub const DEFAULT_DFINE_CONF: f32 = 0.25;
pub const DFINE_ICON_DETECT_FILENAME: &str = "dfine_icon_detect.onnx";
pub const DFINE_ICON_DETECT_UINT8_FILENAME: &str = "dfine_icon_detect_uint8.onnx";
pub const OMNIPARSER_FILENAME: &str = "omniparser_icon_detect.onnx";
pub const OMNIPARSER_UINT8_FILENAME: &str = "omniparser_icon_detect_uint8.onnx";
pub const OCR_DET_FILENAME: &str = "ocr_det.onnx";
pub const KOREAN_REC_FILENAME: &str = "korean_rec.onnx";
pub const KOREAN_DICT_FILENAME: &str = "korean_dict.txt";

/// Environment variable overriding the ONNX Runtime execution provider cascade:
/// a comma/space separated list such as `coreml,cpu` or `cpu`. Unknown names are ignored.
pub const ORT_EP_ENV: &str = "AGENT_IPHONE_ORT_EP";

/// Canonical ONNX execution provider names in default soft-fallback priority order.
/// `"cpu"` is always last. (`"dnnl"` / OneDNN is supported via explicit `AGENT_IPHONE_ORT_EP`
/// opt-in to avoid Linux distro `libonnxruntime_providers_dnnl.so` static teardown crashes.)
pub const DEFAULT_EP_CASCADE: [&str; 5] = ["coreml", "cuda", "directml", "webgpu", "cpu"];

struct EpState {
    active: &'static str,
    #[cfg(any(feature = "onnx", test))]
    disabled: std::collections::HashSet<(PathBuf, &'static str)>,
}

#[cfg(any(feature = "onnx", test))]
impl EpState {
    fn new() -> Self {
        Self {
            active: "cpu",
            disabled: std::collections::HashSet::new(),
        }
    }

    fn is_ep_disabled(&self, model_path: &Path, ep: &'static str) -> bool {
        self.disabled.contains(&(model_path.to_path_buf(), ep))
    }

    fn disable_ep(&mut self, model_path: &Path, ep: &'static str) {
        self.disabled.insert((model_path.to_path_buf(), ep));
    }
}

fn ep_state() -> std::sync::MutexGuard<'static, EpState> {
    static EP_STATE: OnceLock<Mutex<EpState>> = OnceLock::new();
    EP_STATE
        .get_or_init(|| {
            #[cfg(any(feature = "onnx", test))]
            {
                Mutex::new(EpState::new())
            }
            #[cfg(not(any(feature = "onnx", test)))]
            {
                Mutex::new(EpState { active: "cpu" })
            }
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Map a user-supplied EP name to its canonical spelling (`"coreml"`, `"cuda"`, `"directml"`,
/// `"webgpu"`, `"dnnl"`, `"cpu"`); `None` for unknown names.
pub fn normalize_ep_name(name: &str) -> Option<&'static str> {
    match name.trim().to_ascii_lowercase().as_str() {
        "coreml" | "coremlexecutionprovider" => Some("coreml"),
        "cuda" | "cudaexecutionprovider" => Some("cuda"),
        "directml" | "dml" | "dmlexecutionprovider" => Some("directml"),
        "webgpu" | "webgpuexecutionprovider" => Some("webgpu"),
        "dnnl" | "onednn" | "dnnlexecutionprovider" => Some("dnnl"),
        "cpu" | "cpuexecutionprovider" => Some("cpu"),
        _ => None,
    }
}

/// Resolve the ordered ONNX execution provider candidate list from an optional [`ORT_EP_ENV`]
/// string. Results are de-duplicated and always end with `"cpu"`.
pub fn execution_provider_cascade(override_spec: Option<&str>) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    if let Some(spec) = override_spec {
        for part in spec.split([',', ';', ' ']) {
            if let Some(name) = normalize_ep_name(part)
                && !out.contains(&name)
            {
                out.push(name);
            }
        }
    }
    if out.is_empty() {
        out.extend(DEFAULT_EP_CASCADE);
    }
    out.retain(|n| *n != "cpu");
    out.push("cpu");
    out
}

/// Execution provider that served the most recently built ONNX session
/// (`"coreml"`, `"cuda"`, `"directml"`, `"webgpu"`, `"dnnl"`, or `"cpu"`).
pub fn active_execution_provider() -> &'static str {
    ep_state().active
}

static BOGUS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:[|!1Il0O·•.,:;~^_=/\\<>#*@©®↑↓←→√✓×]{1,5}|\|r\d+|8[134])$").unwrap()
});
static BULLET_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[·•∙⋅\s]+").unwrap());
static SHORT_COUNT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d+([.,]\d+)?[KMB만천]?$").unwrap());

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionRuntimeInfo {
    pub available: bool,
    #[serde(default)]
    pub ocr_available: bool,
    #[serde(default)]
    pub icon_detector_available: bool,
    pub onnx_feature_enabled: bool,
    #[serde(default)]
    pub ort_runtime_available: bool,
    pub models_cached: bool,
    pub omniparser_cached: bool,
    pub korean_rec_cached: bool,
    pub cache_dir: String,
    pub ocr_engine: Option<String>,
    pub icon_detector: Option<String>,
}

/// Return the ordered, deduplicated list of candidate model cache directories:
/// 1. `$AGENT_IPHONE_MODEL_DIR` (if set and non-empty)
/// 2. `$XDG_CACHE_HOME/agent-iphone/models` (if set and non-empty)
/// 3. `~/.cache/agent-iphone/models` (cross-platform canonical cache path)
/// 4. OS-native `dirs::cache_dir()/agent-iphone/models`
pub fn candidate_vision_cache_dirs() -> Vec<PathBuf> {
    let mut dirs_out: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs_out.iter().any(|existing| existing == &p) {
            dirs_out.push(p);
        }
    };

    if let Ok(explicit) = std::env::var(VISION_MODEL_DIR_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            push_unique(PathBuf::from(trimmed).join("agent-iphone").join("models"));
        }
    }
    if let Some(home) = dirs::home_dir() {
        push_unique(home.join(".cache").join("agent-iphone").join("models"));
    }
    if let Some(sys_cache) = dirs::cache_dir() {
        push_unique(sys_cache.join("agent-iphone").join("models"));
    }
    if dirs_out.is_empty() {
        dirs_out.push(PathBuf::from(".cache").join("agent-iphone").join("models"));
    }
    dirs_out
}

/// Return the highest-priority cached UI/icon detector `(filename, engine_id)` in `dir`.
///
/// Priority order:
/// 1. `aether_ui_detect.onnx` (`aether-ui-onnx`)
/// 2. `aether_ui_omega_detect.onnx` (`aether-ui-omega-onnx`)
/// 3. `dfine_icon_detect.onnx` / `dfine_icon_detect_uint8.onnx` (`dfine-n-onnx`)
/// 4. `omniparser_icon_detect.onnx` / `omniparser_icon_detect_uint8.onnx` (`omniparser-yolov8-onnx`)
pub fn active_icon_detector_file(dir: &Path) -> Option<(&'static str, &'static str)> {
    const CANDIDATES: [(&str, &str); 6] = [
        (AETHER_UI_DETECT_FILENAME, "aether-ui-onnx"),
        (AETHER_UI_OMEGA_FILENAME, "aether-ui-omega-onnx"),
        (DFINE_ICON_DETECT_FILENAME, "dfine-n-onnx"),
        (DFINE_ICON_DETECT_UINT8_FILENAME, "dfine-n-onnx"),
        (OMNIPARSER_FILENAME, "omniparser-yolov8-onnx"),
        (OMNIPARSER_UINT8_FILENAME, "omniparser-yolov8-onnx"),
    ];
    CANDIDATES
        .into_iter()
        .find(|(file, _)| dir.join(file).is_file())
}

fn dir_has_any_model(dir: &Path) -> bool {
    active_icon_detector_file(dir).is_some()
        || dir.join(OCR_DET_FILENAME).is_file()
        || dir.join(KOREAN_REC_FILENAME).is_file()
}

/// Automatically discover the best model cache directory from an explicit candidate list.
pub fn discover_vision_cache_dir_from(candidates: &[PathBuf]) -> PathBuf {
    if let Some(populated) = candidates.iter().find(|d| dir_has_any_model(d)) {
        return populated.clone();
    }
    if let Some(existing) = candidates.iter().find(|d| d.is_dir()) {
        return existing.clone();
    }
    candidates
        .first()
        .cloned()
        .unwrap_or_else(|| PathBuf::from(".cache").join("agent-iphone").join("models"))
}

/// Resolve the ONNX model cache directory.
///
/// Honors `$AGENT_IPHONE_MODEL_DIR` verbatim when set; otherwise automatically discovers
/// the first populated directory across `$XDG_CACHE_HOME/agent-iphone/models`,
/// `~/.cache/agent-iphone/models`, and OS-native cache directories.
pub fn resolve_vision_cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var(VISION_MODEL_DIR_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let candidates = candidate_vision_cache_dirs();
    discover_vision_cache_dir_from(&candidates)
}

/// Detailed inspection of ONNX model files present/missing in a cache directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCacheInspection {
    pub cache_dir: String,
    pub present_files: Vec<String>,
    pub missing_files: Vec<String>,
    pub ready_for_onnx: bool,
}

/// Download specification for one ONNX vision model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadSpec {
    pub filename: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    #[serde(default = "default_required_true")]
    pub required: bool,
}

const fn default_required_true() -> bool {
    true
}

/// Result of downloading (or reusing a cached) ONNX vision model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadOutcome {
    pub filename: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub sha256: String,
    pub skipped_existing: bool,
}

/// Build the ordered default list of ONNX vision model specs from `base_url` (or
/// `AGENT_IPHONE_MODEL_BASE_URL`, falling back to commit-pinned HuggingFace upstream URLs with
/// mandatory built-in SHA-256 pins) and optional per-filename lowercase hex SHA-256 overrides.
///
/// Uses the exact same canonical [`OCR_ARTIFACTS`] table as [`ensure_ocr_models`] so CLI
/// downloads and automatic runtime fetches never disagree or thrash cached weights.
pub fn default_vision_model_specs(
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
) -> Vec<ModelDownloadSpec> {
    vision_model_specs_with_options(base_url, expected_sha256, false)
}

/// Build the ordered list of ONNX vision model specs with explicit `skip_sha256` control.
///
/// Default upstream HuggingFace downloads always keep their built-in SHA-256 pins. When a
/// custom `base_url` (or `AGENT_IPHONE_MODEL_BASE_URL`) is configured, built-in pins are still
/// preserved by default unless `skip_sha256` is explicitly `true` (and no per-file override is
/// supplied in `expected_sha256`).
pub fn vision_model_specs_with_options(
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> Vec<ModelDownloadSpec> {
    let custom_base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var(VISION_MODEL_BASE_URL_ENV)
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });

    OCR_ARTIFACTS
        .iter()
        .map(|artifact| {
            let explicit_sha = expected_sha256
                .and_then(|map| map.get(artifact.filename))
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty());
            let url = match custom_base.as_deref() {
                Some(raw_base) => {
                    format!("{}/{}", raw_base.trim_end_matches('/'), artifact.filename)
                }
                None => artifact.url.to_owned(),
            };
            let sha = if skip_sha256 && custom_base.is_some() {
                explicit_sha
            } else {
                Some(explicit_sha.unwrap_or_else(|| artifact.sha256.to_owned()))
            };
            ModelDownloadSpec {
                filename: artifact.filename.to_owned(),
                url,
                expected_sha256: sha,
                required: true,
            }
        })
        .collect()
}

#[cfg(test)]
fn vision_sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn cached_digest_matches(filename: &str, expected_sha256: &str, actual_sha256: &str) -> bool {
    if actual_sha256 == expected_sha256 {
        return true;
    }
    filename == OCR_DET_FILENAME
        && expected_sha256 == PINNED_OCR_DET_SHA256
        && PINNED_OCR_DET_ALT_SHA256S.contains(&actual_sha256)
}

#[cfg(test)]
fn write_bytes_atomically_via_temp(
    tmp_path: &Path,
    dest_path: &Path,
    bytes: &[u8],
) -> std::io::Result<()> {
    use std::io::Write as _;
    // Open with O_EXCL first; if create_new fails (e.g. AlreadyExists), return immediately
    // WITHOUT removing `tmp_path` so we never delete a file created by another caller.
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp_path)?;
    let write_res = f.write_all(bytes).and_then(|()| f.sync_all());
    drop(f);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(tmp_path, dest_path) {
        let _ = std::fs::remove_file(tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Download ONNX vision models into `target_dir` (defaulting to [`resolve_vision_cache_dir`])
/// using `ureq`, unique atomic `.partial.<pid>.<uuid>` writes, and mandatory SHA-256 verification.
pub fn download_vision_models(
    target_dir: Option<&Path>,
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    download_vision_models_with_options(target_dir, base_url, expected_sha256, false)
}

/// Build a commit-pinned download spec for a specific [`AetherModelVariant`], honoring
/// explicit `base_url` or [`VISION_MODEL_BASE_URL_ENV`].
pub fn aether_model_spec_for_variant(
    variant: AetherModelVariant,
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> ModelDownloadSpec {
    let custom_base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            std::env::var(VISION_MODEL_BASE_URL_ENV)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let slot_filename = variant.slot_filename();
    let explicit_sha = expected_sha256
        .and_then(|map| {
            map.get(slot_filename)
                .or_else(|| map.get(variant.hf_filename()))
        })
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty());
    let url = match custom_base.as_deref() {
        Some(raw_base) => format!("{}/{}", raw_base.trim_end_matches('/'), slot_filename),
        None => variant.pinned_url().to_owned(),
    };
    let sha = if skip_sha256 && custom_base.is_some() {
        explicit_sha
    } else {
        Some(explicit_sha.unwrap_or_else(|| variant.pinned_sha256().to_owned()))
    };
    ModelDownloadSpec {
        filename: slot_filename.to_owned(),
        url,
        expected_sha256: sha,
        required: true,
    }
}

/// Build the ordered list of commit-pinned `minpeter/aether` UI detector download specs
/// (`aether-v6-fast.onnx` -> `aether_ui_detect.onnx`, `aether-v6-omega-s.onnx` ->
/// `aether_ui_omega_detect.onnx`) for AX-aware dual-slot automatic routing.
pub fn aether_model_specs(
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> Vec<ModelDownloadSpec> {
    [AetherModelVariant::Fast, AetherModelVariant::OmegaS]
        .into_iter()
        .map(|v| aether_model_spec_for_variant(v, base_url, expected_sha256, skip_sha256))
        .collect()
}

/// Download specific commit-pinned `minpeter/aether` variant(s) into `target_dir` with streaming
/// atomic writes, bounded retry on 429/5xx, and mandatory SHA-256 verification.
pub fn download_aether_variants_with_options(
    target_dir: Option<&Path>,
    variants: &[AetherModelVariant],
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    let specs: Vec<ModelDownloadSpec> = variants
        .iter()
        .copied()
        .map(|v| aether_model_spec_for_variant(v, base_url, expected_sha256, skip_sha256))
        .collect();
    download_specs_into_dir(target_dir, specs)
}

/// Inspect both AetherUI slots (`aether_ui_detect.onnx` and `aether_ui_omega_detect.onnx`),
/// reporting presence, file size, and (when `verify_sha256` is true) exact variant identification.
pub fn inspect_aether_slots(
    cache_dir: Option<&Path>,
    verify_sha256: bool,
) -> Vec<AetherSlotStatus> {
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    let slots = [
        ("primary", AETHER_UI_DETECT_FILENAME),
        ("omega", AETHER_UI_OMEGA_FILENAME),
    ];
    slots
        .into_iter()
        .map(|(slot_name, filename)| {
            let path = dir.join(filename);
            let Ok(meta) = std::fs::metadata(&path) else {
                return AetherSlotStatus {
                    slot: slot_name.to_string(),
                    filename: filename.to_string(),
                    path: path.display().to_string(),
                    present: false,
                    size_bytes: None,
                    sha256: None,
                    detected_variant: None,
                    verified: None,
                };
            };
            if !meta.is_file() {
                return AetherSlotStatus {
                    slot: slot_name.to_string(),
                    filename: filename.to_string(),
                    path: path.display().to_string(),
                    present: false,
                    size_bytes: None,
                    sha256: None,
                    detected_variant: None,
                    verified: None,
                };
            }
            let size_bytes = Some(meta.len());
            let stat_key = FileStatKey::from_metadata(&meta);
            let sha = stat_key
                .and_then(|k| lookup_verified_digest(&path, k))
                .or_else(|| {
                    if verify_sha256 {
                        let got = sha256_file(&path).ok()?;
                        if let Some(k) = stat_key {
                            record_verified_digest(path.clone(), k, got.clone());
                        }
                        Some(got)
                    } else {
                        None
                    }
                });
            let detected = sha
                .as_deref()
                .and_then(AetherModelVariant::identify_by_sha256);
            let verified = sha
                .as_ref()
                .map(|_| detected.is_some_and(|v| v.slot_filename() == filename));
            AetherSlotStatus {
                slot: slot_name.to_string(),
                filename: filename.to_string(),
                path: path.display().to_string(),
                present: true,
                size_bytes,
                sha256: sha,
                detected_variant: detected.map(|v| v.hf_filename().to_string()),
                verified,
            }
        })
        .collect()
}

/// Download commit-pinned `minpeter/aether` dual-slot models (`aether_ui_detect.onnx` +
/// `aether_ui_omega_detect.onnx`) into `target_dir` with atomic temp writes and SHA-256 verification.
pub fn download_aether_models_with_options(
    target_dir: Option<&Path>,
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    let specs = aether_model_specs(base_url, expected_sha256, skip_sha256);
    download_specs_into_dir(target_dir, specs)
}

/// Download ONNX vision models into `target_dir` with explicit `skip_sha256` control for
/// custom mirrors (`base_url` / `AGENT_IPHONE_MODEL_BASE_URL`).
pub fn download_vision_models_with_options(
    target_dir: Option<&Path>,
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    let specs = vision_model_specs_with_options(base_url, expected_sha256, skip_sha256);
    download_specs_into_dir(target_dir, specs)
}

/// Remove orphaned `*.partial.*` temp files older than `max_age` left by crashed downloads.
pub(crate) fn prune_stale_partial_files(dir: &Path, max_age: std::time::Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.contains(".partial.") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let is_stale = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .is_some_and(|age| age >= max_age);
        if is_stale && std::fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

fn is_retryable_http_status(status: u16) -> bool {
    matches!(status, 429 | 502 | 503 | 504)
}

fn http_get_with_retry(
    agent: &ureq::Agent,
    url: &str,
    filename: &str,
    max_retries: usize,
) -> crate::error::VisionResult<ureq::http::Response<ureq::Body>> {
    use std::time::Duration;
    let mut attempt = 0usize;
    loop {
        let call_res = agent.get(url).call();
        match call_res {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status == 200 {
                    return Ok(resp);
                }
                if is_retryable_http_status(status) && attempt < max_retries {
                    attempt += 1;
                    let backoff_ms = 150u64 * (1u64 << attempt);
                    tracing::warn!(
                        "HTTP {status} downloading {filename}; retrying attempt {attempt}/{max_retries} in {backoff_ms}ms"
                    );
                    std::thread::sleep(Duration::from_millis(backoff_ms));
                    continue;
                }
                return Err(VisionError::Execution(format!(
                    "HTTP {status} downloading vision model {filename} from {url}"
                )));
            }
            Err(err) => {
                if attempt < max_retries {
                    attempt += 1;
                    let backoff_ms = 150u64 * (1u64 << attempt);
                    tracing::warn!(
                        "Transient HTTP error downloading {filename} ({err}); retrying attempt {attempt}/{max_retries} in {backoff_ms}ms"
                    );
                    std::thread::sleep(Duration::from_millis(backoff_ms));
                    continue;
                }
                return Err(VisionError::Execution(format!(
                    "HTTP request failed downloading vision model {filename} from {url}: {err}"
                )));
            }
        }
    }
}

fn download_specs_into_dir(
    target_dir: Option<&Path>,
    specs: Vec<ModelDownloadSpec>,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    use std::time::Duration;

    let dir = target_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    std::fs::create_dir_all(&dir)?;
    let _ = prune_stale_partial_files(&dir, Duration::from_secs(3600));

    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = config.into();
    let max_bytes = MAX_MODEL_DOWNLOAD_BYTES.min(MAX_VISION_MODEL_BYTES);

    let mut outcomes = Vec::with_capacity(specs.len());
    for spec in specs {
        let dest_path = dir.join(&spec.filename);
        if let Ok(meta) = std::fs::metadata(&dest_path)
            && meta.is_file()
        {
            let stat_key = FileStatKey::from_metadata(&meta);
            let existing_sha = stat_key
                .and_then(|k| lookup_verified_digest(&dest_path, k))
                .or_else(|| sha256_file(&dest_path).ok());
            if let Some(existing_sha) = existing_sha {
                let hash_matches = match spec.expected_sha256.as_deref() {
                    None => true,
                    Some(exp) => cached_digest_matches(&spec.filename, exp, &existing_sha),
                };
                if hash_matches {
                    if let Some(key) = stat_key {
                        record_verified_digest(dest_path.clone(), key, existing_sha.clone());
                    }
                    outcomes.push(ModelDownloadOutcome {
                        filename: spec.filename,
                        path: dest_path,
                        size_bytes: meta.len(),
                        sha256: existing_sha,
                        skipped_existing: true,
                    });
                    continue;
                }
                invalidate_verified_digest(&dest_path);
            }
        }

        let mut resp = http_get_with_retry(&agent, &spec.url, &spec.filename, 2)?;
        let mut reader = resp.body_mut().as_reader();
        let tmp_path = unique_partial_path(&dir, &spec.filename);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let mut writer = CappedHashWriter::new(file, max_bytes);
        let copy_res = std::io::copy(&mut reader, &mut writer);
        let exceeded = writer.exceeded;
        let written_bytes = writer.written;
        if exceeded {
            drop(writer);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(VisionError::Execution(format!(
                "downloading vision model {} aborted: exceeded max download size of {max_bytes} bytes",
                spec.filename
            )));
        }
        if let Err(e) = copy_res {
            drop(writer);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(VisionError::Execution(format!(
                "failed streaming vision model {} body from {}: {e}",
                spec.filename, spec.url
            )));
        }
        let (file, actual_sha) = writer.finish();
        if let Err(e) = file.sync_all() {
            drop(file);
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        drop(file);

        if let Some(ref expected) = spec.expected_sha256 {
            if !cached_digest_matches(&spec.filename, expected, &actual_sha) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(VisionError::Execution(format!(
                    "SHA-256 mismatch for vision model {}: expected {expected}, got {actual_sha}",
                    spec.filename
                )));
            }
        }

        if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(e.into());
        }
        if let Ok(meta) = std::fs::metadata(&dest_path)
            && let Some(key) = FileStatKey::from_metadata(&meta)
        {
            record_verified_digest(dest_path.clone(), key, actual_sha.clone());
        } else {
            invalidate_verified_digest(&dest_path);
        }

        outcomes.push(ModelDownloadOutcome {
            filename: spec.filename,
            path: dest_path,
            size_bytes: written_bytes,
            sha256: actual_sha,
            skipped_existing: false,
        });
    }

    Ok(outcomes)
}

/// Inspect a model cache directory and list which expected model artifacts are present or missing.
pub fn inspect_model_cache(cache_dir: Option<&Path>) -> ModelCacheInspection {
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    let expected = [OCR_DET_FILENAME, KOREAN_REC_FILENAME, KOREAN_DICT_FILENAME];
    let mut present_files = Vec::new();
    let mut missing_files = Vec::new();
    for file in expected {
        if dir.join(file).is_file() {
            present_files.push(file.to_string());
        } else {
            missing_files.push(file.to_string());
        }
    }
    let ocr_cached = missing_files.is_empty();
    let icon_detector_cached = active_icon_detector_file(&dir).is_some();
    let ready_for_onnx = cfg!(feature = "onnx") && (ocr_cached || icon_detector_cached);
    ModelCacheInspection {
        cache_dir: dir.display().to_string(),
        present_files,
        missing_files,
        ready_for_onnx,
    }
}

/// One file the Korean OCR stack needs, and where it comes from.
struct ModelArtifact {
    filename: &'static str,
    /// Commit-pinned Hugging Face resolve URL. The weights are the upstream model's, unchanged.
    url: &'static str,
    sha256: &'static str,
}

/// Canonical PP-OCRv5 mobile detection and Korean recognition weights.
///
/// All three files are pinned to immutable commit `7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65`
/// of `monkt/paddleocr-onnx` (Apache-2.0) and shared by both [`default_vision_model_specs`]
/// and [`ensure_ocr_models`] so CLI downloads and auto-fetches never disagree or thrash the
/// cache. Icon detectors are deliberately not fetched: public OmniParser ONNX exports do not
/// match the input shape this runtime builds, and the D-FINE export is optional/local.
const OCR_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        filename: OCR_DET_FILENAME,
        url: PINNED_OCR_DET_URL,
        sha256: PINNED_OCR_DET_SHA256,
    },
    ModelArtifact {
        filename: KOREAN_REC_FILENAME,
        url: PINNED_KOREAN_REC_URL,
        sha256: PINNED_KOREAN_REC_SHA256,
    },
    ModelArtifact {
        filename: KOREAN_DICT_FILENAME,
        url: PINNED_KOREAN_DICT_URL,
        sha256: PINNED_KOREAN_DICT_SHA256,
    },
];

/// Canonical commit-pinned `minpeter/aether` v6.0.1 dynamic aspect-ratio UI detector pair (Apache-2.0):
/// - `aether_ui_detect.onnx` (`aether-v6-fast.onnx`, 20.2 MiB, 1-class, stride-32 dyn640, ~73 ms 4T CPU on 9:19.5)
/// - `aether_ui_omega_detect.onnx` (`aether-v6-omega-s.onnx`, 38.4 MiB, 10-role semantic, stride-32 dyn768 for sparse/0-AX UIs)
#[allow(dead_code)]
const AETHER_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        filename: AETHER_UI_DETECT_FILENAME,
        url: PINNED_AETHER_FAST_URL,
        sha256: PINNED_AETHER_FAST_SHA256,
    },
    ModelArtifact {
        filename: AETHER_UI_OMEGA_FILENAME,
        url: PINNED_AETHER_OMEGA_S_URL,
        sha256: PINNED_AETHER_OMEGA_S_SHA256,
    },
];

/// What [`ensure_ocr_models`] did for one artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFetchReport {
    pub filename: String,
    /// `present` when the file was already cached, `fetched` when it was downloaded.
    pub status: String,
    pub bytes: u64,
}

/// Strictly local (zero-network-I/O) verification status of the cached ONNX OCR models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum LocalOcrModelsStatus {
    /// All required ONNX OCR files are present on disk and match their pinned SHA-256 digests.
    Ready {
        cache_dir: String,
        reports: Vec<ModelFetchReport>,
    },
    /// One or more required ONNX OCR files are absent on disk; no network fetch was attempted.
    Missing {
        cache_dir: String,
        missing_files: Vec<String>,
    },
    /// One or more cached ONNX OCR files failed SHA-256 verification; no network repair was attempted.
    Corrupt {
        cache_dir: String,
        corrupt_files: Vec<String>,
        missing_files: Vec<String>,
    },
}

impl LocalOcrModelsStatus {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStatKey {
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStatKey {
    fn from_metadata(meta: &std::fs::Metadata) -> Option<Self> {
        let modified = meta.modified().ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            Some(Self {
                len: meta.len(),
                modified,
                ino: meta.ino(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            })
        }
        #[cfg(not(unix))]
        {
            Some(Self {
                len: meta.len(),
                modified,
            })
        }
    }
}

type VerifiedDigestCache = HashMap<PathBuf, (FileStatKey, String)>;

static VERIFIED_MODEL_DIGESTS: OnceLock<Mutex<VerifiedDigestCache>> = OnceLock::new();
static PARTIAL_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_SHA256_HASH_COUNTS: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();

fn verified_digest_cache() -> &'static Mutex<VerifiedDigestCache> {
    VERIFIED_MODEL_DIGESTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_verified_digest(path: &Path, stat_key: FileStatKey) -> Option<String> {
    let guard = verified_digest_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.get(path).and_then(|(cached_key, sha)| {
        if *cached_key == stat_key {
            Some(sha.clone())
        } else {
            None
        }
    })
}

fn record_verified_digest(path: PathBuf, stat_key: FileStatKey, sha256: String) {
    let mut guard = verified_digest_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.insert(path, (stat_key, sha256));
}

fn invalidate_verified_digest(path: &Path) {
    let mut guard = verified_digest_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.remove(path);
}

fn env_flag_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn model_auto_fetch_disabled_with<F>(env_lookup: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    env_lookup(OFFLINE_ENV).is_some_and(|v| env_flag_truthy(&v))
        || env_lookup(NO_MODEL_AUTO_FETCH_ENV).is_some_and(|v| env_flag_truthy(&v))
}

/// Return `true` when network model auto-fetching is disabled via
/// `AGENT_IPHONE_OFFLINE=1` or `AGENT_IPHONE_NO_MODEL_AUTO_FETCH=1`.
pub fn model_auto_fetch_disabled() -> bool {
    model_auto_fetch_disabled_with(|k| std::env::var(k).ok())
}

fn generate_unique_uuid_token(pid: u32, seq: u64, filename: &str) -> String {
    use sha2::{Digest, Sha256};
    let now_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(now_nanos.to_le_bytes());
    hasher.update(filename.as_bytes());
    let digest = hasher.finalize();
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    // Set RFC 4122 version 4 and variant 1 bits for canonical UUID formatting.
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15],
    )
}

fn unique_partial_path(dir: &Path, filename: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = PARTIAL_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let token = generate_unique_uuid_token(pid, seq, filename);
    dir.join(format!("{filename}.partial.{pid}.{token}"))
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    #[cfg(test)]
    {
        let counts = TEST_SHA256_HASH_COUNTS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = counts.lock().unwrap_or_else(|e| e.into_inner());
        *guard.entry(path.to_path_buf()).or_insert(0) += 1;
    }
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        match file.read(&mut buf)? {
            0 => break,
            n => hasher.update(&buf[..n]),
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

struct CappedHashWriter<W> {
    inner: W,
    hasher: sha2::Sha256,
    written: u64,
    max_bytes: u64,
    exceeded: bool,
}

impl<W> CappedHashWriter<W> {
    fn new(inner: W, max_bytes: u64) -> Self {
        use sha2::Digest as _;
        Self {
            inner,
            hasher: sha2::Sha256::new(),
            written: 0,
            max_bytes,
            exceeded: false,
        }
    }

    fn finish(self) -> (W, String) {
        use sha2::Digest as _;
        let digest = format!("{:x}", self.hasher.finalize());
        (self.inner, digest)
    }
}

impl<W: std::io::Write> std::io::Write for CappedHashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        use sha2::Digest as _;
        let next_total = self.written.saturating_add(buf.len() as u64);
        if next_total > self.max_bytes {
            self.exceeded = true;
            return Err(std::io::Error::other(format!(
                "download exceeded limit of {} bytes",
                self.max_bytes
            )));
        }
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn fetch_one_with_options(
    artifact: &ModelArtifact,
    dir: &Path,
    max_bytes: u64,
    auto_fetch_disabled: bool,
) -> VisionResult<ModelFetchReport> {
    let dest = dir.join(artifact.filename);
    if let Ok(meta) = std::fs::metadata(&dest)
        && meta.is_file()
    {
        let len = meta.len();
        let stat_key = FileStatKey::from_metadata(&meta);
        if let Some(key) = stat_key
            && let Some(cached_sha) = lookup_verified_digest(&dest, key)
            && cached_digest_matches(artifact.filename, artifact.sha256, &cached_sha)
        {
            return Ok(ModelFetchReport {
                filename: artifact.filename.to_string(),
                status: "present".to_string(),
                bytes: len,
            });
        }

        if let Ok(actual_sha) = sha256_file(&dest)
            && cached_digest_matches(artifact.filename, artifact.sha256, &actual_sha)
        {
            if let Some(key) = stat_key {
                record_verified_digest(dest, key, actual_sha);
            }
            return Ok(ModelFetchReport {
                filename: artifact.filename.to_string(),
                status: "present".to_string(),
                bytes: len,
            });
        }
        invalidate_verified_digest(&dest);
    }

    if auto_fetch_disabled {
        return Err(VisionError::Execution(format!(
            "skipping network download of {}: auto-fetch disabled ({OFFLINE_ENV}=1 or {NO_MODEL_AUTO_FETCH_ENV}=1)",
            artifact.filename
        )));
    }

    std::fs::create_dir_all(dir)?;
    let _ = prune_stale_partial_files(dir, std::time::Duration::from_secs(3600));

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(180)))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let mut response = http_get_with_retry(&agent, artifact.url, artifact.filename, 2)?;
    let mut reader = response.body_mut().as_reader();
    let tmp = unique_partial_path(dir, artifact.filename);
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let mut writer = CappedHashWriter::new(file, max_bytes);
    let copy_res = std::io::copy(&mut reader, &mut writer);
    let exceeded = writer.exceeded;
    let bytes = writer.written;
    if exceeded {
        drop(writer);
        let _ = std::fs::remove_file(&tmp);
        return Err(VisionError::Execution(format!(
            "downloading {} aborted: exceeded max download size of {max_bytes} bytes",
            artifact.filename
        )));
    }
    if let Err(err) = copy_res {
        drop(writer);
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    let (file, got) = writer.finish();
    if let Err(err) = file.sync_all() {
        drop(file);
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    drop(file);

    if got != artifact.sha256 {
        let _ = std::fs::remove_file(&tmp);
        return Err(VisionError::Execution(format!(
            "{} failed its integrity check: expected {}, got {got}",
            artifact.filename, artifact.sha256
        )));
    }
    if let Err(err) = std::fs::rename(&tmp, &dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Ok(meta) = std::fs::metadata(&dest)
        && let Some(key) = FileStatKey::from_metadata(&meta)
    {
        record_verified_digest(dest, key, got);
    }
    Ok(ModelFetchReport {
        filename: artifact.filename.to_string(),
        status: "fetched".to_string(),
        bytes,
    })
}

fn verify_artifacts_local_only(artifacts: &[ModelArtifact], dir: &Path) -> LocalOcrModelsStatus {
    let cache_dir = dir.display().to_string();
    let mut reports = Vec::with_capacity(artifacts.len());
    let mut missing_files = Vec::new();
    let mut corrupt_files = Vec::new();

    for artifact in artifacts {
        let dest = dir.join(artifact.filename);
        let Ok(meta) = std::fs::metadata(&dest) else {
            invalidate_verified_digest(&dest);
            missing_files.push(artifact.filename.to_string());
            continue;
        };
        if !meta.is_file() {
            invalidate_verified_digest(&dest);
            missing_files.push(artifact.filename.to_string());
            continue;
        }

        let len = meta.len();
        let stat_key = FileStatKey::from_metadata(&meta);
        if let Some(key) = stat_key
            && let Some(cached_sha) = lookup_verified_digest(&dest, key)
            && cached_digest_matches(artifact.filename, artifact.sha256, &cached_sha)
        {
            reports.push(ModelFetchReport {
                filename: artifact.filename.to_string(),
                status: "present".to_string(),
                bytes: len,
            });
            continue;
        }

        if let Ok(actual_sha) = sha256_file(&dest)
            && cached_digest_matches(artifact.filename, artifact.sha256, &actual_sha)
        {
            if let Some(key) = stat_key {
                record_verified_digest(dest, key, actual_sha);
            }
            reports.push(ModelFetchReport {
                filename: artifact.filename.to_string(),
                status: "present".to_string(),
                bytes: len,
            });
        } else {
            invalidate_verified_digest(&dest);
            corrupt_files.push(artifact.filename.to_string());
        }
    }

    if !corrupt_files.is_empty() {
        LocalOcrModelsStatus::Corrupt {
            cache_dir,
            corrupt_files,
            missing_files,
        }
    } else if !missing_files.is_empty() {
        LocalOcrModelsStatus::Missing {
            cache_dir,
            missing_files,
        }
    } else {
        LocalOcrModelsStatus::Ready { cache_dir, reports }
    }
}

/// Inspect and verify ONLY the local ONNX OCR model cache with zero network I/O.
///
/// Uses the process-global `(path, len, mtime)` memoized digest table so steady-state calls
/// complete in microseconds without re-hashing unchanged ONNX weights, and never triggers HTTP
/// downloads or repairs when files are missing or corrupt.
pub fn verify_ocr_models_local_only(cache_dir: Option<&Path>) -> LocalOcrModelsStatus {
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    verify_artifacts_local_only(OCR_ARTIFACTS, &dir)
}

/// Return `true` iff all pinned local ONNX OCR artifacts (`ocr_det.onnx`, `korean_rec.onnx`,
/// `korean_dict.txt`) are present on disk and pass SHA-256 verification.
///
/// Checks ONLY local ONNX OCR artifacts and never conflates macOS Apple Vision availability
/// with ONNX cache readiness. Performs zero network I/O.
pub fn are_onnx_ocr_models_verified_local(cache_dir: Option<&Path>) -> bool {
    verify_ocr_models_local_only(cache_dir).is_ready()
}

/// Strictly local, zero-network-I/O verification of cached ONNX OCR models.
///
/// Returns `Ok(reports)` when all pinned artifacts are verified on disk, or immediately returns
/// `Err(VisionError::Unavailable(..))` if any artifact is missing or corrupt without ever
/// attempting an HTTP download or repair.
pub fn ensure_ocr_models_local_only(
    cache_dir: Option<&Path>,
) -> VisionResult<Vec<ModelFetchReport>> {
    match verify_ocr_models_local_only(cache_dir) {
        LocalOcrModelsStatus::Ready { reports, .. } => Ok(reports),
        LocalOcrModelsStatus::Missing {
            cache_dir,
            missing_files,
        } => Err(VisionError::Unavailable(format!(
            "ONNX OCR models missing in '{cache_dir}' (local-only check, no network download): {}",
            missing_files.join(", ")
        ))),
        LocalOcrModelsStatus::Corrupt {
            cache_dir,
            corrupt_files,
            missing_files,
        } => Err(VisionError::Unavailable(format!(
            "ONNX OCR models failed local SHA-256 verification in '{cache_dir}' (local-only check, no network repair): corrupt=[{}], missing=[{}]",
            corrupt_files.join(", "),
            missing_files.join(", ")
        ))),
    }
}

/// Make sure the Korean OCR models are in the cache, with explicit `allow_download` control.
///
/// When `allow_download` is `false`, performs a strictly local verification with zero network I/O
/// (equivalent to [`ensure_ocr_models_local_only`]). When `allow_download` is `true`, missing or
/// mismatched files are downloaded unless opted out via `AGENT_IPHONE_OFFLINE=1` or
/// `AGENT_IPHONE_NO_MODEL_AUTO_FETCH=1`.
pub fn ensure_ocr_models_with_options(
    cache_dir: Option<&Path>,
    allow_download: bool,
) -> VisionResult<Vec<ModelFetchReport>> {
    if !allow_download {
        return ensure_ocr_models_local_only(cache_dir);
    }
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    let auto_fetch_disabled = model_auto_fetch_disabled();
    if !auto_fetch_disabled {
        std::fs::create_dir_all(&dir)?;
    }
    OCR_ARTIFACTS
        .iter()
        .map(|artifact| {
            fetch_one_with_options(
                artifact,
                &dir,
                MAX_MODEL_DOWNLOAD_BYTES,
                auto_fetch_disabled,
            )
        })
        .collect()
}

/// Make sure the Korean OCR models are in the cache, downloading any that are missing.
///
/// Files already present with the expected digest are verified once per `(path, len, mtime)`
/// and memoized in-process, so subsequent `observe` calls skip re-hashing in microseconds.
/// Respects `AGENT_IPHONE_OFFLINE=1` and `AGENT_IPHONE_NO_MODEL_AUTO_FETCH=1` to opt out of
/// network downloads cleanly. A download that exceeds [`MAX_MODEL_DOWNLOAD_BYTES`] or fails
/// its digest is aborted, discarded, and never renamed into place.
pub fn ensure_ocr_models(cache_dir: Option<&Path>) -> VisionResult<Vec<ModelFetchReport>> {
    ensure_ocr_models_with_options(cache_dir, true)
}

/// Run ONNX OCR recognition directly on an already-decoded [`image::RgbImage`] against
/// already-verified local weights (zero network I/O, zero redundant PNG decode).
pub fn recognize_with_onnx_local_only_rgb(
    rgb: &image::RgbImage,
    fallback_image_bytes: Option<&[u8]>,
    options: &crate::ocr::OcrOptions,
    cache_dir: Option<&Path>,
) -> VisionResult<Vec<UiElement>> {
    recognize_with_onnx_local_only_rgb_with_raw(
        rgb,
        fallback_image_bytes,
        options,
        cache_dir,
        false,
    )
    .map(|(els, _)| els)
}

/// Run ONNX OCR recognition on an already-decoded [`image::RgbImage`] and optionally return
/// the pre-fusion [`VisionRawSnapshot`] for trajectory collection (`capture_raw == false` has
/// zero extra overhead).
pub fn recognize_with_onnx_local_only_rgb_with_raw(
    rgb: &image::RgbImage,
    fallback_image_bytes: Option<&[u8]>,
    options: &crate::ocr::OcrOptions,
    cache_dir: Option<&Path>,
    capture_raw: bool,
) -> VisionResult<(Vec<UiElement>, Option<VisionRawSnapshot>)> {
    // Allow local icon-only caches to keep running ONNX icon detection without performing any
    // network I/O; when `skip_ocr` is requested and a local AetherUI detector is already cached,
    // bypass OCR weight verification entirely.
    let icon_ready = detect_vision_info(cache_dir).omniparser_cached;
    if !(options.skip_ocr && icon_ready) {
        let ocr_check = ensure_ocr_models_local_only(cache_dir);
        if let Err(err) = ocr_check
            && !icon_ready
        {
            return Err(err);
        }
    }
    #[cfg(feature = "onnx")]
    {
        let engine = onnx_runtime::OnnxVisionEngine::new(cache_dir.map(Path::to_path_buf));
        engine.extract_rgb_with_raw(rgb, fallback_image_bytes, options, capture_raw)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgb, fallback_image_bytes, options, capture_raw);
        Err(VisionError::Unavailable(
            "ONNX vision feature is not enabled in this build".to_string(),
        ))
    }
}

/// Standalone pre-fusion AetherUI detector pass on an already-decoded [`image::RgbImage`]
/// (zero OCR, zero network I/O), used by opt-in background dual capture.
pub fn detect_aether_ui_raw_only_rgb(
    rgb: &image::RgbImage,
    prefer_semantic_roles: bool,
    auto_invert_dark: bool,
    cache_dir: Option<&Path>,
) -> VisionResult<Option<VisionRawSnapshot>> {
    #[cfg(feature = "onnx")]
    {
        let engine = onnx_runtime::OnnxVisionEngine::new(cache_dir.map(Path::to_path_buf));
        engine.detect_ui_raw_only_rgb(rgb, prefer_semantic_roles, auto_invert_dark)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (rgb, prefer_semantic_roles, auto_invert_dark, cache_dir);
        Ok(None)
    }
}

/// Run ONNX OCR recognition strictly against already-verified local weights (zero network I/O).
///
/// Immediately returns `Err(VisionError::Unavailable(..))` when the `onnx` feature is disabled
/// or when cached ONNX OCR models are missing or fail SHA-256 verification, ensuring callers
/// like `observe` never stall on network downloads or repairs.
pub fn recognize_with_onnx_local_only(
    image_bytes: &[u8],
    options: &crate::ocr::OcrOptions,
    cache_dir: Option<&Path>,
) -> VisionResult<Vec<UiElement>> {
    // Allow local icon-only caches to keep running ONNX icon detection without performing any
    // network I/O; when `skip_ocr` is requested and a local AetherUI detector is already cached,
    // bypass OCR weight verification entirely.
    let icon_ready = detect_vision_info(cache_dir).omniparser_cached;
    if !(options.skip_ocr && icon_ready) {
        let ocr_check = ensure_ocr_models_local_only(cache_dir);
        if let Err(err) = ocr_check
            && !icon_ready
        {
            return Err(err);
        }
    }
    #[cfg(feature = "onnx")]
    {
        use crate::ocr::OcrEngine as _;
        let engine = onnx_runtime::OnnxVisionEngine::new(cache_dir.map(Path::to_path_buf));
        engine.extract(image_bytes, options)
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (image_bytes, options);
        Err(VisionError::Unavailable(
            "ONNX vision feature is not enabled in this build".to_string(),
        ))
    }
}

/// Extract numeric version components from a shared-library filename so newer ONNX Runtime
/// dylibs sort ahead of older ones (e.g. `libonnxruntime.so.1.23.2` > `libonnxruntime.so.1.19.0`).
fn parse_ort_dylib_version_key(name: &str) -> Vec<u32> {
    name.split('.')
        .filter_map(|part| part.parse::<u32>().ok())
        .collect()
}

/// Discover candidate ONNX Runtime shared-library paths inside `search_dirs` when
/// `ORT_DYLIB_PATH` is unset (handles Linux distros that install versioned
/// `libonnxruntime.so.1.x.y` without an unversioned `.so` symlink).
pub fn discover_ort_dylib_candidates_in_dirs(search_dirs: &[PathBuf]) -> Vec<String> {
    let default_name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let mut out: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut push_unique = |s: String| {
        if seen.insert(s.clone()) {
            out.push(s);
        }
    };

    let mut found: Vec<(Vec<u32>, PathBuf)> = Vec::new();
    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let is_match = if cfg!(target_os = "linux") {
                name == "libonnxruntime.so" || name.starts_with("libonnxruntime.so.")
            } else if cfg!(target_os = "macos") {
                name == "libonnxruntime.dylib"
                    || (name.starts_with("libonnxruntime.") && name.ends_with(".dylib"))
            } else {
                name.eq_ignore_ascii_case("onnxruntime.dll")
            };
            if is_match {
                found.push((parse_ort_dylib_version_key(name), path));
            }
        }
    }
    found.sort_by(|(va, pa), (vb, pb)| vb.cmp(va).then_with(|| pa.cmp(pb)));
    for (_, path) in found {
        push_unique(path.to_string_lossy().into_owned());
    }
    push_unique(default_name);
    out
}

#[cfg(feature = "onnx")]
fn default_ort_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".local").join("lib"));
    }
    if let Some(cache) = dirs::cache_dir() {
        dirs.push(cache.join("agent-iphone").join("lib"));
        dirs.push(cache.join("agent-android").join("lib"));
    }
    #[cfg(target_os = "linux")]
    {
        dirs.push(PathBuf::from("/usr/local/lib"));
        dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib64"));
        dirs.push(PathBuf::from("/usr/lib"));
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/opt/homebrew/lib"));
        dirs.push(PathBuf::from("/usr/local/lib"));
    }
    dirs
}

/// Returns `true` when this binary was compiled with `--features onnx` **and** a compatible
/// `libonnxruntime` shared library can be dynamically loaded at runtime.
pub fn ort_runtime_available() -> bool {
    #[cfg(feature = "onnx")]
    {
        onnx_runtime::shared_ort_env().is_ok()
    }
    #[cfg(not(feature = "onnx"))]
    {
        false
    }
}

fn detect_vision_info_for_runtime(
    dir: &Path,
    onnx_enabled: bool,
    ort_available: bool,
    is_macos: bool,
) -> VisionRuntimeInfo {
    let active_detector = active_icon_detector_file(dir);
    let omni_ok = active_detector.is_some();
    let det_ok = dir.join(OCR_DET_FILENAME).is_file();
    let ko_rec_ok = dir.join(KOREAN_REC_FILENAME).is_file();
    let ko_dict_ok = dir.join(KOREAN_DICT_FILENAME).is_file();
    let ocr_models_cached = det_ok && ko_rec_ok && ko_dict_ok;
    let onnx_ready = onnx_enabled && ort_available;
    let ocr_available = is_macos || (onnx_ready && ocr_models_cached);
    let icon_detector_available = onnx_ready && omni_ok;
    let available = ocr_available || icon_detector_available;
    let ocr_engine = if is_macos {
        Some("apple-vision".to_string())
    } else if onnx_ready && ocr_models_cached {
        Some("ort-rapidocr".to_string())
    } else {
        None
    };
    let icon_detector = if onnx_ready {
        active_detector.map(|(_, id)| id.to_string())
    } else {
        None
    };

    VisionRuntimeInfo {
        available,
        ocr_available,
        icon_detector_available,
        onnx_feature_enabled: onnx_enabled,
        ort_runtime_available: onnx_ready,
        models_cached: ocr_models_cached,
        omniparser_cached: omni_ok,
        korean_rec_cached: ko_rec_ok && ko_dict_ok,
        cache_dir: dir.display().to_string(),
        ocr_engine,
        icon_detector,
    }
}

pub fn detect_vision_info(cache_dir: Option<&Path>) -> VisionRuntimeInfo {
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    detect_vision_info_for_runtime(
        &dir,
        cfg!(feature = "onnx"),
        ort_runtime_available(),
        cfg!(target_os = "macos"),
    )
}

/// Pure-Rust greedy Non-Maximum Suppression on `[x1, y1, x2, y2]` boxes.
pub fn nms_boxes_xyxy(boxes: &[[f32; 4]], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    if boxes.is_empty() || boxes.len() != scores.len() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    let area = |b: &[f32; 4]| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let mut keep = Vec::new();
    let mut suppressed = vec![false; boxes.len()];

    for i in 0..order.len() {
        let idx = order[i];
        if suppressed[idx] {
            continue;
        }
        keep.push(idx);
        let a = boxes[idx];
        let area_a = area(&a);
        for &other_idx in &order[(i + 1)..] {
            if suppressed[other_idx] {
                continue;
            }
            let b = boxes[other_idx];
            let xx1 = a[0].max(b[0]);
            let yy1 = a[1].max(b[1]);
            let xx2 = a[2].min(b[2]);
            let yy2 = a[3].min(b[3]);
            let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
            let iou = inter / (area_a + area(&b) - inter).max(1e-6);
            if iou >= iou_threshold {
                suppressed[other_idx] = true;
            }
        }
    }
    keep
}

fn is_hangul(c: char) -> bool {
    ('\u{ac00}'..='\u{d7a3}').contains(&c)
}

fn is_icon_sized(bounds: &Bounds) -> bool {
    if !(22..=96).contains(&bounds.width) || !(22..=96).contains(&bounds.height) {
        return false;
    }
    let aspect = f64::from(bounds.width) / f64::from(bounds.height.max(1));
    (0.6..=1.6).contains(&aspect)
}

/// Canonical 10-class semantic UI roles emitted by multi-class `AetherUI-2026` (`logits [1, Q, 10]`).
pub const UI_SEMANTIC_ROLES_10: [&str; 10] = [
    "button",
    "icon_button",
    "nav_back_close",
    "search_field",
    "switch",
    "tab",
    "list_row",
    "keyboard_key",
    "media_map_control",
    "chip_or_link",
];

/// Select which cached `Aether` detector slot to run based on whether semantic 10-role
/// classification is preferred (e.g., AX tree absent/sparse `< 3` elements).
///
/// - When `prefer_semantic_roles` is `true` and `has_omega` is `true`: `"aether-ui-omega"`
/// - Otherwise when `has_primary` is `true`: `"aether-ui"`
/// - Fallback when only `has_omega` is `true`: `"aether-ui-omega"`
pub fn select_aether_detector_slot(
    prefer_semantic_roles: bool,
    has_primary: bool,
    has_omega: bool,
) -> Option<&'static str> {
    if prefer_semantic_roles && has_omega {
        Some("aether-ui-omega")
    } else if has_primary {
        Some("aether-ui")
    } else if has_omega {
        Some("aether-ui-omega")
    } else {
        None
    }
}

/// Return `true` when both `aether_ui_detect.onnx` and `aether_ui_omega_detect.onnx` are cached
/// in `dir`, enabling zero-overhead AX-aware automatic routing (`aether-nano/s <-> aether-omega-s`).
pub fn aether_auto_routing_ready(dir: &Path) -> bool {
    dir.join(AETHER_UI_DETECT_FILENAME).is_file() && dir.join(AETHER_UI_OMEGA_FILENAME).is_file()
}

/// Map a predicted class index from `[0, num_classes)` to a canonical UI role string.
pub fn semantic_role_for_class(class_idx: usize, num_classes: usize) -> &'static str {
    if num_classes == UI_SEMANTIC_ROLES_10.len() {
        UI_SEMANTIC_ROLES_10
            .get(class_idx)
            .copied()
            .unwrap_or("button")
    } else {
        "button"
    }
}

/// Resolve the confidence threshold for `AetherUI` or D-FINE/RT-DETR detectors.
///
/// Honors `AGENT_IPHONE_AETHER_CONF` (clamped to `[0.05, 0.95]`) when set; otherwise selects the
/// empirically calibrated operating threshold (`0.48` for 10-role `AetherUI-Omega`, `0.60` for
/// single-class `AetherUI` / `aether-nano-v1`, or `0.25` for legacy D-FINE detectors).
pub fn resolve_aether_ui_min_conf(num_classes: usize, is_aether_ui: bool) -> f32 {
    resolve_aether_ui_min_conf_with(num_classes, is_aether_ui, |k| std::env::var(k).ok())
}

fn resolve_aether_ui_min_conf_with<F>(num_classes: usize, is_aether_ui: bool, env_lookup: F) -> f32
where
    F: Fn(&str) -> Option<String>,
{
    if is_aether_ui
        && let Some(raw) = env_lookup(AETHER_UI_CONF_ENV)
        && let Ok(parsed) = raw.trim().parse::<f32>()
        && parsed.is_finite()
    {
        return parsed.clamp(0.05, 0.95);
    }
    if num_classes == UI_SEMANTIC_ROLES_10.len() {
        DEFAULT_AETHER_UI_OMEGA_CONF
    } else if is_aether_ui {
        DEFAULT_AETHER_UI_CONF
    } else {
        DEFAULT_DFINE_CONF
    }
}

/// Atomically install a local `AetherUI` ONNX export (`Nano` / `S` / `M` / `Pro` / `Omega`) into
/// the model cache directory so `agent-iphone` automatically uses it for UI element detection.
///
/// When `omega` is `false` (default), installs as `aether_ui_detect.onnx` (highest priority;
/// 10-role `AetherUI-Omega` exports also work directly at this path because 10 classes are
/// auto-detected from the ONNX `logits` output tensor). When `omega` is `true`, installs as
/// `aether_ui_omega_detect.onnx`.
pub fn install_aether_ui_model(
    source_onnx: &Path,
    target_dir: Option<&Path>,
    omega: bool,
) -> VisionResult<ModelDownloadOutcome> {
    let meta = std::fs::metadata(source_onnx).map_err(|e| {
        VisionError::Execution(format!(
            "cannot read AetherUI ONNX model '{}': {e}",
            source_onnx.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(VisionError::Execution(format!(
            "AetherUI model path '{}' is not a regular file",
            source_onnx.display()
        )));
    }
    if meta.len() == 0 {
        return Err(VisionError::Execution(format!(
            "AetherUI model file '{}' is empty",
            source_onnx.display()
        )));
    }
    if meta.len() > MAX_VISION_MODEL_BYTES {
        return Err(VisionError::Execution(format!(
            "AetherUI model '{}' ({} bytes) exceeds max allowed size ({MAX_VISION_MODEL_BYTES} bytes)",
            source_onnx.display(),
            meta.len()
        )));
    }
    let has_onnx_ext = source_onnx
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
    if !has_onnx_ext {
        return Err(VisionError::Execution(format!(
            "AetherUI model '{}' must have a .onnx extension",
            source_onnx.display()
        )));
    }

    let dir = target_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    std::fs::create_dir_all(&dir)?;

    let filename = if omega {
        AETHER_UI_OMEGA_FILENAME
    } else {
        AETHER_UI_DETECT_FILENAME
    };
    let dest_path = dir.join(filename);
    let sha256 = sha256_file(source_onnx)?;
    let src_len = std::fs::metadata(source_onnx)?.len();

    if dest_path.is_file()
        && let Ok(existing_sha) = sha256_file(&dest_path)
        && existing_sha == sha256
    {
        return Ok(ModelDownloadOutcome {
            filename: filename.to_string(),
            path: dest_path,
            size_bytes: src_len,
            sha256,
            skipped_existing: true,
        });
    }

    let tmp_path = unique_partial_path(&dir, filename);
    let mut src_file = std::fs::File::open(source_onnx)?;
    let tmp_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    let mut writer = CappedHashWriter::new(tmp_file, MAX_VISION_MODEL_BYTES);
    let copy_res = std::io::copy(&mut src_file, &mut writer);
    let exceeded = writer.exceeded;
    let written = writer.written;
    if exceeded || copy_res.is_err() {
        drop(writer);
        let _ = std::fs::remove_file(&tmp_path);
        return if exceeded {
            Err(VisionError::InvalidParams(format!(
                "source model exceeds max allowed size ({MAX_VISION_MODEL_BYTES} bytes)"
            )))
        } else {
            Err(copy_res.unwrap_err().into())
        };
    }
    let (tmp_file, copied_sha) = writer.finish();
    if let Err(e) = tmp_file.sync_all() {
        drop(tmp_file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    drop(tmp_file);
    if let Err(e) = std::fs::rename(&tmp_path, &dest_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    if let Ok(dest_meta) = std::fs::metadata(&dest_path)
        && let Some(key) = FileStatKey::from_metadata(&dest_meta)
    {
        record_verified_digest(dest_path.clone(), key, copied_sha.clone());
    } else {
        invalidate_verified_digest(&dest_path);
    }

    Ok(ModelDownloadOutcome {
        filename: filename.to_string(),
        path: dest_path,
        size_bytes: written,
        sha256: copied_sha,
        skipped_existing: false,
    })
}

/// Deduplicate overlapping or concentric duplicate UI detections (for example when Dual
/// Micro+Macro query pools in `AetherUI-v3.1` fire twice on the same button/icon/switch).
///
/// Keeps highest-confidence boxes first and suppresses a lower-confidence candidate when:
/// - `IoU(cand, kept) >= iou_threshold`, or
/// - `intersection / min(area_cand, area_kept) >= nested_threshold` AND
///   `max_area / min_area <= 2.4` (suppresses inner-glyph vs outer-circle duplicates while
///   preserving genuine child icons nested inside larger cards or toolbars).
pub fn dedup_ui_boxes_with_roles(
    mut boxes: Vec<(Bounds, f64, &'static str)>,
    iou_threshold: f64,
    nested_threshold: f64,
) -> Vec<(Bounds, f64, &'static str)> {
    if boxes.len() <= 1 {
        return boxes;
    }
    boxes.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| {
                let area_a = i64::from(a.0.width.max(0)) * i64::from(a.0.height.max(0));
                let area_b = i64::from(b.0.width.max(0)) * i64::from(b.0.height.max(0));
                area_b.cmp(&area_a)
            })
            .then_with(|| a.0.y.cmp(&b.0.y))
            .then_with(|| a.0.x.cmp(&b.0.x))
    });

    let mut kept: Vec<(Bounds, f64, &'static str)> = Vec::with_capacity(boxes.len());
    for cand in boxes {
        let (cb, c_conf, c_role) = cand;
        let c_area = (f64::from(cb.width.max(0)) * f64::from(cb.height.max(0))).max(1.0);
        let cx2 = cb.x + cb.width;
        let cy2 = cb.y + cb.height;
        let mut is_dup = false;
        for (kb, k_conf, k_role) in &mut kept {
            let ix1 = cb.x.max(kb.x);
            let iy1 = cb.y.max(kb.y);
            let ix2 = cx2.min(kb.x + kb.width);
            let iy2 = cy2.min(kb.y + kb.height);
            if ix2 <= ix1 || iy2 <= iy1 {
                continue;
            }
            let inter = f64::from(ix2 - ix1) * f64::from(iy2 - iy1);
            let k_area = (f64::from(kb.width.max(0)) * f64::from(kb.height.max(0))).max(1.0);
            let union = (c_area + k_area - inter).max(1.0);
            let iou = inter / union;
            if iou >= iou_threshold {
                // Promote specific Omega semantic role onto a kept generic `"button"` when
                // the overlapping specific-role candidate is within 8 percentage points.
                if *k_role == "button" && c_role != "button" && c_conf + 8.0 >= *k_conf {
                    *k_role = c_role;
                }
                is_dup = true;
                break;
            }
            let min_area = c_area.min(k_area);
            let max_area = c_area.max(k_area);
            // Preserve nested distinct semantic controls (e.g. `icon_button` clear `x` inside `search_field`).
            let distinct_specific_roles =
                *k_role != "button" && c_role != "button" && *k_role != c_role;
            if !distinct_specific_roles
                && inter / min_area >= nested_threshold
                && (max_area / min_area) <= 2.4
            {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            kept.push(cand);
        }
    }
    kept
}

/// Decode NMS-free D-FINE / AetherUI outputs supporting non-square `(input_w, input_h)`
/// and exact `(scale_x, scale_y)` letterbox inversion, Omega specific-role preference,
/// and compact toolbar-peer confidence rescue.
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_outputs_with_roles_xy(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_w: f32,
    input_h: f32,
    pad_x: f32,
    pad_y: f32,
    scale_x: f32,
    scale_y: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(Bounds, f64, &'static str)> {
    if num_queries == 0
        || num_classes == 0
        || scale_x <= 0.0
        || scale_y <= 0.0
        || logits.len() < num_queries * num_classes
        || pred_boxes.len() < num_queries * 4
    {
        return Vec::new();
    }
    let rescue_floor = (min_conf - 0.22).max(0.32);
    let mut out: Vec<(Bounds, f64, &'static str)> = Vec::new();
    let mut rescue_candidates: Vec<(Bounds, f64, &'static str)> = Vec::new();

    for q in 0..num_queries {
        let mut max_logit = f32::NEG_INFINITY;
        let mut best_cls = 0usize;
        let row = &logits[q * num_classes..(q + 1) * num_classes];
        for (ci, &v) in row.iter().enumerate() {
            if v > max_logit {
                max_logit = v;
                best_cls = ci;
            }
        }
        let mut prob = 1.0 / (1.0 + (-max_logit.clamp(-20.0, 20.0)).exp());
        // For 10-role Omega, prefer a specific semantic role (`ci > 0`) over generic `"button"` (`0`)
        // when it passes `min_conf` and sits within 0.08 probability of class 0.
        if num_classes >= 2 && best_cls == 0 && prob >= min_conf {
            let mut best_spec_prob = 0.0f32;
            let mut best_spec_cls = 0usize;
            for (ci, &v) in row.iter().enumerate().skip(1) {
                let p = 1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp());
                if p >= min_conf && p + 0.08 >= prob && p > best_spec_prob {
                    best_spec_prob = p;
                    best_spec_cls = ci;
                }
            }
            if best_spec_cls > 0 {
                best_cls = best_spec_cls;
                prob = best_spec_prob;
            }
        }
        if prob < rescue_floor {
            continue;
        }
        let b = &pred_boxes[q * 4..(q + 1) * 4];
        let cx = b[0] * input_w;
        let cy = b[1] * input_h;
        let bw = b[2] * input_w;
        let bh = b[3] * input_h;
        let x1 = ((cx - bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y1 = ((cy - bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let x2 = ((cx + bw * 0.5 - pad_x) / scale_x).clamp(0.0, orig_w as f32);
        let y2 = ((cy + bh * 0.5 - pad_y) / scale_y).clamp(0.0, orig_h as f32);
        let px_w = (x2 - x1).round() as i32;
        let px_h = (y2 - y1).round() as i32;
        if px_w < 10 || px_h < 10 {
            continue;
        }
        let item = (
            Bounds {
                x: x1.round() as i32,
                y: y1.round() as i32,
                width: px_w,
                height: px_h,
            },
            (f64::from(prob) * 1000.0).round() / 10.0,
            semantic_role_for_class(best_cls, num_classes),
        );
        if prob >= min_conf {
            out.push(item);
        } else if (16..=80).contains(&px_w) && (16..=80).contains(&px_h) {
            rescue_candidates.push(item);
        }
    }

    // Toolbar-peer rescue: keep compact icon-sized sub-threshold detections only if aligned
    // vertically or horizontally with >= 2 same-size toolbar peers.
    if !rescue_candidates.is_empty() {
        let mut pool_centers: Vec<(i32, i32, i32, i32)> = out
            .iter()
            .filter(|(b, _, _)| (16..=88).contains(&b.width) && (16..=88).contains(&b.height))
            .map(|(b, _, _)| {
                let (cx, cy) = b.center();
                (cx, cy, b.width, b.height)
            })
            .collect();
        for (b, _, _) in &rescue_candidates {
            let (cx, cy) = b.center();
            pool_centers.push((cx, cy, b.width, b.height));
        }
        for cand in rescue_candidates {
            let (cx, cy) = cand.0.center();
            let cw = cand.0.width;
            let ch = cand.0.height;
            let mut h_peers = 0usize;
            let mut v_peers = 0usize;
            for &(px, py, pw, ph) in &pool_centers {
                let same_pos = (px - cx).abs() <= 4 && (py - cy).abs() <= 4;
                if same_pos {
                    continue;
                }
                let size_compat =
                    (pw - cw).abs() <= cw.max(pw) / 2 && (ph - ch).abs() <= ch.max(ph) / 2;
                if !size_compat {
                    continue;
                }
                if (py - cy).abs() <= 18 && (px - cx).abs() >= 14 {
                    h_peers += 1;
                }
                if (px - cx).abs() <= 18 && (py - cy).abs() >= 14 {
                    v_peers += 1;
                }
            }
            if h_peers >= 2 || v_peers >= 2 {
                out.push(cand);
            }
        }
    }

    dedup_ui_boxes_with_roles(out, DEFAULT_AETHER_DEDUP_IOU, DEFAULT_AETHER_DEDUP_NESTED)
}

/// Decode NMS-free D-FINE / AetherUI outputs (`logits [Q, C]` + `pred_boxes [Q, 4]` normalized `(cx, cy, w, h)`)
/// back through the letterbox transform into original image pixel `(Bounds, confidence_pct, semantic_role)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_outputs_with_roles(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_size: f32,
    pad_x: f32,
    pad_y: f32,
    scale: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(Bounds, f64, &'static str)> {
    decode_dfine_outputs_with_roles_xy(
        logits,
        num_queries,
        num_classes,
        pred_boxes,
        input_size,
        input_size,
        pad_x,
        pad_y,
        scale,
        scale,
        orig_w,
        orig_h,
        min_conf,
    )
}

/// Decode NMS-free D-FINE outputs (`logits [Q, C]` + `pred_boxes [Q, 4]` normalized `(cx, cy, w, h)`)
/// back through the letterbox transform into original image pixel `Bounds`.
#[allow(clippy::too_many_arguments)]
pub fn decode_dfine_outputs(
    logits: &[f32],
    num_queries: usize,
    num_classes: usize,
    pred_boxes: &[f32],
    input_size: f32,
    pad_x: f32,
    pad_y: f32,
    scale: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(Bounds, f64)> {
    decode_dfine_outputs_with_roles(
        logits,
        num_queries,
        num_classes,
        pred_boxes,
        input_size,
        pad_x,
        pad_y,
        scale,
        orig_w,
        orig_h,
        min_conf,
    )
    .into_iter()
    .map(|(b, c, _)| (b, c))
    .collect()
}

/// Compute stride-aligned minimal-pad `(canvas_h, canvas_w)` preserving aspect ratio,
/// matching `aether_ui.detector.compute_dynamic_canvas` identically:
/// - `scale = max_side / max(orig_w, orig_h)`
/// - `canvas_w = clamp(ceil_multiple(round(orig_w * scale), stride), min_side, max_side)`
/// - `canvas_h = clamp(ceil_multiple(round(orig_h * scale), stride), min_side, max_side)`
pub fn compute_dynamic_canvas(
    orig_w: u32,
    orig_h: u32,
    max_side: u32,
    stride: u32,
    min_side: u32,
) -> (u32, u32) {
    let max_side = max_side.max(min_side.max(1));
    let max_orig = orig_w.max(orig_h).max(1) as f64;
    let scale = f64::from(max_side) / max_orig;
    let nw = ((f64::from(orig_w) * scale).round() as u32).max(1);
    let nh = ((f64::from(orig_h) * scale).round() as u32).max(1);
    let s = stride.max(1);
    let ceil_s = |v: u32| v.div_ceil(s).saturating_mul(s);
    let cw = ceil_s(nw).clamp(min_side, max_side);
    let ch = ceil_s(nh).clamp(min_side, max_side);
    (ch, cw)
}

/// Resolve `(height, width)` for an ONNX NCHW input tensor:
/// - Static spatial dimensions (`H > 0 && W > 0`) are returned verbatim (`v3.1 / v4 / v5 / Pro`).
/// - Dynamic spatial dimensions (`H <= 0 || W <= 0`, e.g. `AetherUI v6`) compute a stride-32
///   minimal-pad canvas via [`compute_dynamic_canvas`] for `(orig_w, orig_h)` up to `max_side`.
pub fn resolve_onnx_input_hw_for_image(
    dims: &[i64],
    orig_w: u32,
    orig_h: u32,
    max_side: u32,
) -> (u32, u32) {
    let static_h = dims
        .get(2)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32);
    let static_w = dims
        .get(3)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32);
    match (static_h, static_w) {
        (Some(h), Some(w)) => (h, w),
        _ => compute_dynamic_canvas(
            orig_w,
            orig_h,
            max_side,
            AETHER_DYNAMIC_STRIDE,
            AETHER_DYNAMIC_MIN_SIDE,
        ),
    }
}

/// Resolve static `(height, width)` from an ONNX NCHW input shape (`[N, C, H, W]`),
/// falling back to `default_size` per axis when dynamic (`<= 0`) or out of range.
pub fn resolve_onnx_input_hw(dims: &[i64], default_size: u32) -> (u32, u32) {
    let h = dims
        .get(2)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32)
        .unwrap_or(default_size);
    let w = dims
        .get(3)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32)
        .unwrap_or(h);
    (h, w)
}

/// Resolve static square spatial input size from an ONNX NCHW input shape (`[N, C, H, W]`),
/// falling back to `default_size` when dynamic (`<= 0`) or out of range.
pub fn resolve_onnx_input_size(dims: &[i64], default_size: u32) -> u32 {
    resolve_onnx_input_hw(dims, default_size).0
}

/// Decode anchor-free, NMS-free CenterNet-UI outputs (`heatmap_boxes [1, 5, H, W]` with channels
/// `(hm_logit, w_norm, h_norm, ox, oy)`) using 3×3 max-pool peak suppression and letterbox
/// inversion back into original image pixel `Bounds`.
#[allow(clippy::too_many_arguments)]
pub fn decode_centernet_ui_outputs(
    heatmap_boxes: &[f32],
    grid_h: usize,
    grid_w: usize,
    input_size: f32,
    pad_x: f32,
    pad_y: f32,
    scale: f32,
    orig_w: u32,
    orig_h: u32,
    min_conf: f32,
) -> Vec<(Bounds, f64)> {
    let plane = grid_h.saturating_mul(grid_w);
    if grid_h == 0 || grid_w == 0 || scale <= 0.0 || heatmap_boxes.len() < plane.saturating_mul(5) {
        return Vec::new();
    }

    let mut hm = Vec::with_capacity(plane);
    for &logit in &heatmap_boxes[..plane] {
        hm.push(1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp()));
    }

    let mut peaks: Vec<(f32, usize, usize)> = Vec::new();
    for y in 0..grid_h {
        let y_start = y.saturating_sub(1);
        let y_end = (y + 1).min(grid_h - 1);
        for x in 0..grid_w {
            let score = hm[y * grid_w + x];
            if score < min_conf {
                continue;
            }
            let x_start = x.saturating_sub(1);
            let x_end = (x + 1).min(grid_w - 1);
            let mut local_max = 0.0f32;
            for ny in y_start..=y_end {
                let row_off = ny * grid_w;
                for nx in x_start..=x_end {
                    let v = hm[row_off + nx];
                    if v > local_max {
                        local_max = v;
                    }
                }
            }
            if score == local_max {
                peaks.push((score, y, x));
            }
        }
    }

    if peaks.len() > 300 {
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        peaks.truncate(300);
    }

    let stride_x = input_size / grid_w as f32;
    let stride_y = input_size / grid_h as f32;
    let mut out = Vec::with_capacity(peaks.len());
    for (score, y, x) in peaks {
        let idx = y * grid_w + x;
        let w_norm = heatmap_boxes[plane + idx].clamp(0.0, 1.0);
        let h_norm = heatmap_boxes[2 * plane + idx].clamp(0.0, 1.0);
        let ox = heatmap_boxes[3 * plane + idx].clamp(0.0, 1.0);
        let oy = heatmap_boxes[4 * plane + idx].clamp(0.0, 1.0);
        let cx = (x as f32 + ox) * stride_x;
        let cy = (y as f32 + oy) * stride_y;
        let bw = w_norm * input_size;
        let bh = h_norm * input_size;
        let x1 = ((cx - bw * 0.5 - pad_x) / scale).clamp(0.0, orig_w as f32);
        let y1 = ((cy - bh * 0.5 - pad_y) / scale).clamp(0.0, orig_h as f32);
        let x2 = ((cx + bw * 0.5 - pad_x) / scale).clamp(0.0, orig_w as f32);
        let y2 = ((cy + bh * 0.5 - pad_y) / scale).clamp(0.0, orig_h as f32);
        let px_w = (x2 - x1).round() as i32;
        let px_h = (y2 - y1).round() as i32;
        if px_w >= 10 && px_h >= 10 {
            out.push((
                Bounds {
                    x: x1.round() as i32,
                    y: y1.round() as i32,
                    width: px_w,
                    height: px_h,
                },
                (f64::from(score) * 1000.0).round() / 10.0,
            ));
        }
    }
    out
}

/// Merge OCR text lines with detected icon/pill boxes into `@e1..@eN` UI elements.
pub fn fuse_text_and_icons(
    text_items: &[(Bounds, String, f64)],
    icon_items: &[(Bounds, f64)],
    image_width: i32,
    image_height: i32,
    is_cropped_region: bool,
) -> Vec<UiElement> {
    let with_roles: Vec<(Bounds, f64, &str)> =
        icon_items.iter().map(|&(b, c)| (b, c, "button")).collect();
    fuse_text_and_icons_with_roles(
        text_items,
        &with_roles,
        image_width,
        image_height,
        is_cropped_region,
        "omniparser",
    )
}

/// Collapse internal whitespace runs and trim OCR labels (`'Notification  Badges'` -> `'Notification Badges'`).
pub fn normalize_ocr_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns `true` when an OCR string looks like icon-row symbol soup (e.g. `"o Q 0 → A i :"`,
/// `"0□→A"`, `"$..."` hallucinated across a toolbar of pure icons) rather than real text.
///
/// Conservative by design: protects all Hangul/CJK text, any 3+ letter word, any 3+ digit
/// number, pure numeric keypads (`"1 2 3"`), `"#000000"`, `"100%"`, `"OK"`, `"X:"`, and `"2 >"`.
pub fn is_symbol_soup_ocr_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut cur_alpha = 0usize;
    let mut max_alpha = 0usize;
    let mut cur_digit = 0usize;
    let mut max_digit = 0usize;
    for ch in trimmed.chars() {
        if is_hangul(ch)
            || ('\u{4E00}'..='\u{9FFF}').contains(&ch)
            || ('\u{3040}'..='\u{30FF}').contains(&ch)
        {
            return false;
        }
        if ch.is_alphabetic() {
            cur_alpha += 1;
            max_alpha = max_alpha.max(cur_alpha);
            cur_digit = 0;
        } else if ch.is_ascii_digit() {
            cur_digit += 1;
            max_digit = max_digit.max(cur_digit);
            cur_alpha = 0;
        } else {
            cur_alpha = 0;
            cur_digit = 0;
        }
    }
    if max_alpha >= 3 || max_digit >= 3 {
        return false;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() < 3 {
        let non_ascii_symbols = trimmed
            .chars()
            .filter(|c| !c.is_ascii() && !c.is_alphanumeric() && !c.is_whitespace())
            .count();
        let punct_count = trimmed.chars().filter(|c| c.is_ascii_punctuation()).count();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if non_ascii_symbols >= 2 && alnum_chars <= 3 {
            return true;
        }
        // Catch 1-token glued symbol hallucinations like `"$..."`, `"#..:"` while keeping
        // `"100%"`, `"OK"`, `"X:"`, `"2 >"`, `"--"` safe.
        if tokens.len() == 1 && punct_count >= 3 && alnum_chars <= 1 {
            return true;
        }
        return false;
    }
    // Preserve numeric keypads / sequences like "1 2 3" or "4 5 6".
    if tokens.iter().all(|t| t.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let short_alnum_tokens = tokens
        .iter()
        .filter(|t| t.chars().filter(|c| c.is_alphanumeric()).count() <= 1)
        .count();
    short_alnum_tokens * 10 >= tokens.len() * 7
}

fn is_status_bar_clock_label(label: &str) -> bool {
    let s = label.trim();
    let Some((hh, mm)) = s.split_once(':') else {
        return false;
    };
    (1..=2).contains(&hh.len())
        && mm.len() == 2
        && hh.bytes().all(|b| b.is_ascii_digit())
        && mm.bytes().all(|b| b.is_ascii_digit())
}

fn is_tiny_accessory_glyph(label: &str) -> bool {
    let s = label.trim();
    !s.is_empty() && s.chars().count() <= 2 && !s.chars().any(char::is_alphanumeric)
}

fn is_meaningful_single_glyph(label: &str) -> bool {
    matches!(label.trim(), "+" | "-" | "×" | "÷" | "?" | "!" | "<" | ">")
}

/// Merge OCR text lines with role-tagged UI detections (`AetherUI` / `AetherUI-Omega` 10-role /
/// D-FINE / OmniParser) into `@e1..@eN` UI elements while preserving semantic roles such as
/// `nav_back_close`, `search_field`, `switch`, `tab`, `list_row`, and `icon_button`.
pub fn fuse_text_and_icons_with_roles(
    text_items: &[(Bounds, String, f64)],
    icon_items: &[(Bounds, f64, &str)],
    image_width: i32,
    image_height: i32,
    is_cropped_region: bool,
    icon_source: &str,
) -> Vec<UiElement> {
    let is_tall = !is_cropped_region && image_height >= 1400 && image_height > image_width;
    let is_landscape_tablet = !is_cropped_region
        && image_width >= 1400
        && image_height >= 1000
        && image_width > image_height;
    let status_bar_y = if is_tall {
        (f64::from(image_height) * 0.052) as i32
    } else if is_landscape_tablet {
        (f64::from(image_height) * 0.030) as i32
    } else {
        0
    };
    let top_clock_y = if is_tall {
        (f64::from(image_height) * 0.033) as i32
    } else if is_landscape_tablet {
        // iPadOS landscape status bar sits in the top ~2.8% (e.g. y=19..45 on 2360x1640),
        // well above app navigation/toolbars (y >= 75).
        (f64::from(image_height) * 0.028) as i32
    } else {
        0
    };
    let home_bar_y = if is_tall {
        (f64::from(image_height) * 0.978) as i32
    } else if is_landscape_tablet {
        (f64::from(image_height) * 0.985) as i32
    } else {
        image_height
    };

    struct Item {
        bounds: Bounds,
        label: String,
        confidence: f64,
        role: String,
        source: String,
        last_line_h: i32,
        absorbed: bool,
    }

    let mut cleaned_texts: Vec<Item> = Vec::new();
    for (bounds, label, conf) in text_items {
        let (cx, cy) = bounds.center();
        if (is_tall || is_landscape_tablet) && cy < top_clock_y {
            continue;
        }
        // Drop Dynamic Island top-left status-bar clock (`9:30` / `11:10` at cy ~ 3.7..4.5%).
        if is_tall
            && cy < status_bar_y
            && cx < (f64::from(image_width) * 0.35) as i32
            && is_status_bar_clock_label(label)
        {
            continue;
        }
        if is_tall
            && cy < (f64::from(image_height) * 0.055) as i32
            && cx > (f64::from(image_width) * 0.70) as i32
        {
            continue;
        }
        if is_tall && cy < status_bar_y && BOGUS_RE.is_match(label) {
            continue;
        }
        // Only suppress low-conf 1-2 char home-indicator artifacts in bottom 5.5% (preserving bottom-bar "OK"/"Go").
        if is_tall && cy >= (f64::from(image_height) * 0.945) as i32 {
            let has_hangul = label.chars().any(is_hangul);
            let alpha_cnt = label.chars().filter(|c| c.is_alphabetic()).count();
            if !has_hangul && alpha_cnt <= 2 && *conf < 92.0 {
                continue;
            }
        }
        if BOGUS_RE.is_match(label) && *conf < 75.0 {
            continue;
        }
        let bullet_stripped = BULLET_RE.replace(label, "");
        let normalized = normalize_ocr_whitespace(&bullet_stripped);
        let clean_lbl = if normalized.is_empty() {
            normalize_ocr_whitespace(label)
        } else {
            normalized
        };
        if clean_lbl.is_empty() {
            continue;
        }
        cleaned_texts.push(Item {
            bounds: *bounds,
            label: clean_lbl,
            confidence: *conf,
            role: "text".to_string(),
            source: "rapidocr".to_string(),
            last_line_h: bounds.height.max(1),
            absorbed: false,
        });
    }

    // Drop wide symbol-soup OCR spans (e.g. "o Q 0 → A i :" or "$..." merged across a pure-icon toolbar)
    // whenever >= 2 distinct smaller UI icon detections sit inside them.
    cleaned_texts.retain(|t_item| {
        let tb = t_item.bounds;
        if tb.height <= 0 || tb.width * 10 < tb.height * 17 {
            return true;
        }
        if !is_symbol_soup_ocr_label(&t_item.label) {
            return true;
        }
        let pad = 10;
        let max_child_w = (tb.width * 7) / 10;
        let contained_icons = icon_items
            .iter()
            .filter(|(ib, ic, _)| {
                if *ic < 15.0 || ib.width > max_child_w || ib.width < 16 || ib.height < 16 {
                    return false;
                }
                let (icx, icy) = ib.center();
                icx >= tb.x - pad
                    && icx <= tb.x + tb.width + pad
                    && icy >= tb.y - pad
                    && icy <= tb.y + tb.height + pad
            })
            .count();
        contained_icons < 2
    });

    let is_aether = icon_source.starts_with("aether-ui");
    let max_icon_w = (f64::from(image_width) * 0.48) as i32;
    let max_wide_control_w = (f64::from(image_width) * 0.96) as i32;
    let max_icon_h = (f64::from(image_height) * 0.14) as i32;
    let is_wide_semantic_role = |role: &str| {
        matches!(
            role,
            "search_field" | "list_row" | "tab" | "switch" | "media_map_control"
        )
    };

    let mut row_anchor_ys: Vec<i32> = Vec::new();
    for (ibounds, icon_conf, _) in icon_items {
        let (_, icy) = ibounds.center();
        if ibounds.width > max_icon_w || ibounds.height > max_icon_h {
            continue;
        }
        if (is_tall || is_landscape_tablet) && (icy < status_bar_y || icy > home_bar_y) {
            continue;
        }
        if *icon_conf >= 10.0 && is_icon_sized(ibounds) {
            row_anchor_ys.push(icy);
        }
    }
    for t_item in &cleaned_texts {
        if SHORT_COUNT_RE.is_match(t_item.label.trim()) {
            row_anchor_ys.push(t_item.bounds.center().1);
        }
    }

    let mut pure_icon_candidates: Vec<(Bounds, f64, &'static str)> = Vec::new();
    let static_role_of = |r: &str| -> &'static str {
        match r {
            "nav_back_close" => "nav_back_close",
            "search_field" => "search_field",
            "text_field" => "text_field",
            "switch" => "switch",
            "tab" => "tab",
            "list_row" => "list_row",
            "icon_button" => "icon_button",
            "media_map_control" => "media_map_control",
            "keyboard_key" => "keyboard_key",
            _ => "button",
        }
    };

    let min_kb_y = if is_tall {
        (f64::from(image_height) * 0.45) as i32
    } else {
        (f64::from(image_height) * 0.40) as i32
    };
    let max_regular_kb_w = (f64::from(image_width) * 0.36) as i32;
    let max_regular_kb_h = (f64::from(image_height) * 0.10) as i32;
    let max_spacebar_kb_w = (f64::from(image_width) * 0.55) as i32;
    let max_spacebar_kb_h = (f64::from(image_height) * 0.11) as i32;
    let min_list_row_w = (f64::from(image_width) * 0.50) as i32;
    let max_list_row_h = (f64::from(image_height) * 0.12) as i32;
    let kb_cluster_count = icon_items
        .iter()
        .filter(|(ib, conf, r)| {
            *conf >= 10.0
                && *r == "keyboard_key"
                && ib.center().1 >= min_kb_y
                && ib.width <= max_regular_kb_w
                && ib.height <= max_regular_kb_h
        })
        .count();

    for (ibounds, icon_conf, raw_role) in icon_items {
        let mut role = if raw_role.trim().is_empty() {
            "button"
        } else {
            static_role_of(raw_role)
        };
        let (_, icy) = ibounds.center();
        if role == "keyboard_key"
            && !(kb_cluster_count >= 4
                && icy >= min_kb_y
                && ibounds.width <= max_spacebar_kb_w
                && ibounds.height <= max_spacebar_kb_h)
        {
            role = if ibounds.width >= min_list_row_w && ibounds.height <= max_list_row_h {
                "list_row"
            } else if is_icon_sized(ibounds) {
                "icon_button"
            } else {
                "button"
            };
        }
        let allowed_max_w = if is_aether || is_wide_semantic_role(role) {
            max_wide_control_w
        } else {
            max_icon_w
        };
        if ibounds.width > allowed_max_w || ibounds.height > max_icon_h {
            continue;
        }
        if ibounds.width < 22 || ibounds.height < 20 {
            continue;
        }
        if (is_tall || is_landscape_tablet) && (icy < status_bar_y || icy > home_bar_y) {
            continue;
        }
        let in_chrome = !is_tall
            || icy <= (f64::from(image_height) * 0.18) as i32
            || icy >= (f64::from(image_height) * 0.81) as i32;
        let min_conf_pct = if in_chrome {
            13.0
        } else if is_icon_sized(ibounds) {
            let row_peers = row_anchor_ys
                .iter()
                .filter(|&&y| (y - icy).abs() <= 18)
                .count();
            if row_peers >= 3 { 10.0 } else { 26.0 }
        } else {
            26.0
        };
        if *icon_conf < min_conf_pct {
            continue;
        }

        let ix2 = ibounds.x + ibounds.width;
        let iy2 = ibounds.y + ibounds.height;
        let i_area = (ibounds.width * ibounds.height).max(1) as f64;
        let mut overlapping = Vec::new();
        for (ti, t_item) in cleaned_texts.iter().enumerate() {
            if t_item.absorbed {
                continue;
            }
            let tb = t_item.bounds;
            let ox1 = ibounds.x.max(tb.x);
            let oy1 = ibounds.y.max(tb.y);
            let ox2 = ix2.min(tb.x + tb.width);
            let oy2 = iy2.min(tb.y + tb.height);
            if ox2 > ox1 && oy2 > oy1 {
                let inter = ((ox2 - ox1) * (oy2 - oy1)) as f64;
                let t_area = (tb.width * tb.height).max(1) as f64;
                if inter / t_area >= 0.35 || inter / i_area >= 0.35 {
                    overlapping.push(ti);
                }
            }
        }

        let max_pill_w = if is_aether || is_wide_semantic_role(role) {
            max_wide_control_w
        } else {
            (f64::from(image_width) * 0.44) as i32
        };

        if overlapping.len() == 1 {
            let idx = overlapping[0];
            let t_item = &mut cleaned_texts[idx];
            if is_icon_sized(ibounds) && SHORT_COUNT_RE.is_match(t_item.label.trim()) {
                pure_icon_candidates.push((*ibounds, *icon_conf, role));
                continue;
            }
            // Do not collapse a wide row box onto a single tiny disclosure chevron (e.g., `">"`).
            if is_tiny_accessory_glyph(&t_item.label) && ibounds.width > t_item.bounds.width * 3 {
                if is_wide_semantic_role(role) {
                    pure_icon_candidates.push((*ibounds, *icon_conf, role));
                }
                continue;
            }
            // Hamburger icon OCR'd as `"="` / `"≡"` on an icon-sized Aether box becomes `"ICON"`.
            if is_icon_sized(ibounds)
                && is_tiny_accessory_glyph(&t_item.label)
                && !is_meaningful_single_glyph(&t_item.label)
            {
                t_item.label = "ICON".to_string();
            }
            if t_item.label.chars().count() <= 32 && ibounds.width <= max_pill_w {
                let tb = t_item.bounds;
                let ux1 = tb.x.min(ibounds.x);
                let uy1 = tb.y.min(ibounds.y);
                let ux2 = (tb.x + tb.width).max(ix2);
                let uy2 = (tb.y + tb.height).max(iy2);
                t_item.bounds = Bounds {
                    x: ux1,
                    y: uy1,
                    width: ux2 - ux1,
                    height: uy2 - uy1,
                };
                t_item.role = role.to_string();
            }
            continue;
        }
        if overlapping.len() >= 2 {
            // Partition into substantive alphanumeric spans vs tiny trailing accessory glyphs (`>`, `›`, `✓`, `•`).
            let mut substantive: Vec<usize> = Vec::new();
            let mut accessories: Vec<usize> = Vec::new();
            for &ti in &overlapping {
                if is_tiny_accessory_glyph(&cleaned_texts[ti].label) {
                    accessories.push(ti);
                } else {
                    substantive.push(ti);
                }
            }
            if substantive.len() == 1 && !accessories.is_empty() && ibounds.width <= max_pill_w {
                let primary_idx = substantive[0];
                let t_item = &mut cleaned_texts[primary_idx];
                if t_item.label.chars().count() <= 40 {
                    let tb = t_item.bounds;
                    let ux1 = tb.x.min(ibounds.x);
                    let uy1 = tb.y.min(ibounds.y);
                    let ux2 = (tb.x + tb.width).max(ix2);
                    let uy2 = (tb.y + tb.height).max(iy2);
                    t_item.bounds = Bounds {
                        x: ux1,
                        y: uy1,
                        width: ux2 - ux1,
                        height: uy2 - uy1,
                    };
                    t_item.role = role.to_string();
                    for acc_idx in accessories {
                        cleaned_texts[acc_idx].absorbed = true;
                    }
                }
            }
            continue;
        }
        // When OCR text items are present, avoid emitting unlabeled full-width generic boxes as
        // "ICON" unless they carry a specific non-button semantic role. When OCR was intentionally
        // skipped (`cleaned_texts.is_empty()`), keep wide AetherUI controls so buttons/pills stay
        // selectable for VLM/SoM workflows and AX enrichment.
        if !cleaned_texts.is_empty() && ibounds.width > max_icon_w && !is_wide_semantic_role(role) {
            continue;
        }
        pure_icon_candidates.push((*ibounds, *icon_conf, role));
    }

    cleaned_texts.retain(|it| !it.absorbed);
    cleaned_texts.sort_by_key(|it| (it.bounds.y, it.bounds.x));
    let mut merged: Vec<Item> = Vec::new();
    let min_wrap_w = (f64::from(image_width) * 0.52) as i32;
    let max_left_delta = ((f64::from(image_width) * 0.025) as i32).max(16);
    let max_v_gap = ((f64::from(image_height) * 0.008) as i32).max(12);
    let max_line_h = ((f64::from(image_height) * 0.032) as i32).max(24);

    for item in cleaned_texts {
        if item.role == "text" {
            if let Some(prev) = merged.last_mut() {
                let pb = prev.bounds;
                let cb = item.bounds;
                let v_gap = cb.y - (pb.y + pb.height);
                let line_h_delta = (prev.last_line_h - cb.height).abs();
                let line_h_tol = (cb.height / 3).max(8);
                let projected_h = (pb.y + pb.height).max(cb.y + cb.height) - pb.y.min(cb.y);
                if prev.role == "text"
                    && pb.width >= min_wrap_w
                    && (-10..=max_v_gap).contains(&v_gap)
                    && (cb.x - pb.x).abs() <= max_left_delta
                    && cb.height <= max_line_h
                    && line_h_delta <= line_h_tol
                    && projected_h <= max_line_h * 3
                {
                    let nx1 = pb.x.min(cb.x);
                    let ny1 = pb.y.min(cb.y);
                    let nx2 = (pb.x + pb.width).max(cb.x + cb.width);
                    let ny2 = (pb.y + pb.height).max(cb.y + cb.height);
                    prev.bounds = Bounds {
                        x: nx1,
                        y: ny1,
                        width: nx2 - nx1,
                        height: ny2 - ny1,
                    };
                    prev.last_line_h = cb.height.max(1);
                    prev.label =
                        normalize_ocr_whitespace(&format!("{} {}", prev.label, item.label));
                    prev.confidence =
                        (((prev.confidence + item.confidence) * 0.5) * 10.0).round() / 10.0;
                    continue;
                }
            }
        }
        merged.push(item);
    }

    // Reuse shared role-aware dedup helper for pure-icon boxes, and drop pure icons
    // heavily duplicated by text-upgraded buttons whose bounds expanded during fusion.
    let deduped_pure = dedup_ui_boxes_with_roles(
        pure_icon_candidates,
        DEFAULT_AETHER_DEDUP_IOU,
        DEFAULT_AETHER_DEDUP_NESTED,
    );
    for (ib, ic, role) in deduped_pure {
        let overlaps_upgraded = merged
            .iter()
            .any(|m| m.role != "text" && m.bounds.iou(&ib) >= DEFAULT_AETHER_DEDUP_IOU);
        if overlaps_upgraded {
            continue;
        }
        merged.push(Item {
            bounds: ib,
            label: "ICON".to_string(),
            confidence: ic,
            role: role.to_string(),
            source: icon_source.to_string(),
            last_line_h: ib.height.max(1),
            absorbed: false,
        });
    }

    let row_band = ((f64::from(image_height) * 0.014).round() as i32).max(16);
    merged.sort_by_key(|it| (it.bounds.y.div_euclid(row_band), it.bounds.x, it.bounds.y));

    merged
        .into_iter()
        .enumerate()
        .map(|(idx, it)| {
            UiElement::new(
                format!("@e{}", idx + 1),
                it.label,
                it.bounds,
                it.role,
                Some(it.confidence),
                it.source,
            )
        })
        .collect()
}

/// Deterministically classify a toggle switch bounding box as `Some(true)` (ON),
/// `Some(false)` (OFF), or `None` (uncertain / not a toggle switch) directly from RGB pixels.
///
/// Uses two complementary cues so both Light/Dark iOS switches and custom colored/monochrome
/// web switches work reliably with sub-millisecond cost:
/// 1. Accent chroma ratio inside the inner pill core (iOS green/blue/orange ON track >= 18%,
///    gray OFF track <= 6%).
/// 2. Bright white thumb horizontal balance (right side brighter when ON, left side brighter
///    when OFF).
pub fn classify_switch_state_rgb(
    rgb: &image::RgbImage,
    bounds: Bounds,
    explicit_switch_role: bool,
) -> Option<bool> {
    let (img_w, img_h) = (rgb.width() as i32, rgb.height() as i32);
    if bounds.width < 24 || bounds.height < 14 || img_w <= 0 || img_h <= 0 {
        return None;
    }
    let x0 = (bounds.x + (bounds.width * 8) / 100).clamp(0, img_w - 1);
    let x1 = (bounds.x + (bounds.width * 92) / 100).clamp(x0 + 1, img_w);
    let y0 = (bounds.y + (bounds.height * 16) / 100).clamp(0, img_h - 1);
    let y1 = (bounds.y + (bounds.height * 84) / 100).clamp(y0 + 1, img_h);
    let inner_w = x1 - x0;
    let inner_h = y1 - y0;
    if inner_w < 12 || inner_h < 6 {
        return None;
    }

    let left_end = x0 + (inner_w * 42) / 100;
    let right_start = x0 + (inner_w * 58) / 100;
    let step = if inner_w > 120 { 2 } else { 1 };

    let mut total = 0u32;
    let mut accent = 0u32;
    let mut left_cnt = 0u32;
    let mut right_cnt = 0u32;
    let mut left_bright = 0u32;
    let mut right_bright = 0u32;
    let mut left_luma_sum = 0.0f64;
    let mut right_luma_sum = 0.0f64;

    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let p = rgb.get_pixel(x as u32, y as u32);
            let (r, g, b) = (p[0], p[1], p[2]);
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let chroma = max_c - min_c;
            let luma = 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);

            total += 1;
            if chroma >= 40 && max_c >= 85 {
                accent += 1;
            }
            let is_white_thumb = luma >= 180.0 && chroma <= 36;
            if x < left_end {
                left_cnt += 1;
                left_luma_sum += luma;
                if is_white_thumb {
                    left_bright += 1;
                }
            } else if x >= right_start {
                right_cnt += 1;
                right_luma_sum += luma;
                if is_white_thumb {
                    right_bright += 1;
                }
            }
            x += step;
        }
        y += step;
    }

    if total < 20 || left_cnt == 0 || right_cnt == 0 {
        return None;
    }
    let accent_ratio = f64::from(accent) / f64::from(total);
    let left_bright_ratio = f64::from(left_bright) / f64::from(left_cnt);
    let right_bright_ratio = f64::from(right_bright) / f64::from(right_cnt);
    let left_luma = left_luma_sum / f64::from(left_cnt);
    let right_luma = right_luma_sum / f64::from(right_cnt);

    // Chromatic ON track (green/blue/orange/teal).
    // When `!explicit_switch_role`, require a bright right-side thumb so solid-colored
    // pill buttons/badges without a toggle knob are never misclassified as `"SWITCH (ON)"`.
    if accent_ratio >= 0.18
        && !(left_bright_ratio > right_bright_ratio + 0.25 && accent_ratio < 0.30)
    {
        if explicit_switch_role || (right_bright_ratio >= 0.12 && right_luma > left_luma + 14.0) {
            return Some(true);
        }
    }

    // Achromatic OFF track (light gray or dark gray track with bright thumb on the left).
    if accent_ratio <= 0.06
        && (left_bright_ratio > right_bright_ratio + 0.08
            || (left_bright_ratio >= 0.10 && left_luma > right_luma + 10.0)
            || left_luma > right_luma + 14.0)
    {
        return Some(false);
    }

    // High-contrast monochrome ON switch (explicit switch role, bright thumb on the right).
    if explicit_switch_role
        && accent_ratio <= 0.06
        && right_bright_ratio > left_bright_ratio + 0.12
        && right_luma > left_luma + 14.0
    {
        return Some(true);
    }

    None
}

/// Annotate toggle-switch elements in `elements` with deterministic pixel-derived `"on"` / `"off"`
/// values and same-row left text labels (e.g., `role = "switch"`, `value = Some("off")`,
/// `label = "Auto-Correction (OFF)"`) while preserving exact tap coordinates on the switch pill.
pub fn annotate_switch_states(elements: &mut [UiElement], rgb: &image::RgbImage) {
    let (img_w, img_h) = (rgb.width() as i32, rgb.height() as i32);
    if img_w <= 0 || img_h <= 0 || elements.is_empty() {
        return;
    }
    let scale_f = (img_h as f32 / 1360.0).max(1.0);
    let max_switch_h = (110.0 * scale_f).round() as i32;
    let min_y = (f64::from(img_h) * 0.06) as i32;
    let max_y = (f64::from(img_h) * 0.975) as i32;

    let row_labels: Vec<(Bounds, String)> = elements
        .iter()
        .filter(|el| {
            let lbl = el.label.trim();
            !el.role.eq_ignore_ascii_case("switch")
                && !lbl.is_empty()
                && !lbl.eq_ignore_ascii_case("ICON")
        })
        .map(|el| (el.bounds, el.label.trim().to_string()))
        .collect();

    for el in elements.iter_mut() {
        let explicit_switch = el.role.eq_ignore_ascii_case("switch");
        let b = el.bounds;
        let lbl = el.label.trim();
        let unlabeled = lbl.is_empty() || lbl.eq_ignore_ascii_case("ICON");
        let switch_shaped_pill = unlabeled
            && b.y >= min_y
            && b.y + b.height <= max_y
            && b.height >= 16
            && b.height <= max_switch_h
            && b.width * 10 >= b.height * 13
            && b.width * 10 <= b.height * 28;
        let sw_cy = b.center().1;
        let max_dy = ((f64::from(b.height) * 0.75).round() as i32).max(28);
        let has_left_row_label = row_labels
            .iter()
            .any(|(lb, _)| (lb.center().1 - sw_cy).abs() <= max_dy && lb.x + lb.width <= b.x + 20);
        let switch_candidate =
            explicit_switch || (switch_shaped_pill && (b.x >= img_w / 2 || has_left_row_label));

        if !switch_candidate {
            continue;
        }
        let Some(is_on) = classify_switch_state_rgb(rgb, b, explicit_switch) else {
            continue;
        };

        let state_val = if is_on { "on" } else { "off" };
        let state_tag = if is_on { "ON" } else { "OFF" };
        el.role = "switch".to_string();
        el.value = Some(state_val.to_string());

        if unlabeled {
            let paired = row_labels
                .iter()
                .filter(|(lb, _)| {
                    let lb_cy = lb.center().1;
                    (lb_cy - sw_cy).abs() <= max_dy && lb.x + lb.width <= b.x + 20
                })
                .min_by_key(|(lb, _)| {
                    (lb.center().1 - sw_cy).abs() * 4 + (b.x - (lb.x + lb.width)).abs()
                })
                .or_else(|| {
                    row_labels
                        .iter()
                        .filter(|(lb, _)| {
                            let lb_cy = lb.center().1;
                            (lb_cy - sw_cy).abs() <= max_dy
                                && lb.x < b.x
                                && lb.x + lb.width >= b.x + b.width - 20
                                && lb.height <= b.height * 3
                        })
                        .min_by_key(|(lb, _)| (lb.center().1 - sw_cy).abs() * 4 + lb.height)
                });

            if let Some((_, row_txt)) = paired {
                el.label = format!("{row_txt} ({state_tag})");
            } else {
                el.label = format!("SWITCH ({state_tag})");
            }
        } else {
            let upper = lbl.to_ascii_uppercase();
            if !upper.ends_with("(ON)") && !upper.ends_with("(OFF)") {
                el.label = format!("{lbl} ({state_tag})");
            }
        }
    }
}

#[cfg(any(feature = "onnx", test))]
static DARK_MODE_GAMMA_LUT: LazyLock<[u8; 256]> = LazyLock::new(|| build_gamma_lut(0.60));

#[cfg(any(feature = "onnx", test))]
static UNIT_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (i as f32) / 255.0;
    }
    lut
});

#[cfg(any(feature = "onnx", test))]
static DARK_GAMMA_UNIT_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let gamma = &*DARK_MODE_GAMMA_LUT;
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = f32::from(gamma[i]) / 255.0;
    }
    lut
});

#[cfg(any(feature = "onnx", test))]
const DBNET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

#[cfg(any(feature = "onnx", test))]
const DBNET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[cfg(any(feature = "onnx", test))]
static DBNET_BGR_F32_LUTS: LazyLock<[[f32; 256]; 3]> = LazyLock::new(|| {
    let mut luts = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (i, slot) in luts[c].iter_mut().enumerate() {
            *slot = ((i as f32) / 255.0 - DBNET_MEAN[c]) / DBNET_STD[c];
        }
    }
    luts
});

#[cfg(any(feature = "onnx", test))]
static DBNET_DARK_BGR_F32_LUTS: LazyLock<[[f32; 256]; 3]> = LazyLock::new(|| {
    let gamma = &*DARK_MODE_GAMMA_LUT;
    let mut luts = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (i, slot) in luts[c].iter_mut().enumerate() {
            *slot = (f32::from(gamma[i]) / 255.0 - DBNET_MEAN[c]) / DBNET_STD[c];
        }
    }
    luts
});

#[cfg(any(feature = "onnx", test))]
static PPOCR_REC_F32_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = ((i as f32) / 255.0 - 0.5) / 0.5;
    }
    lut
});

/// Compute stride-aligned dynamic `(canvas_h, canvas_w)` matching `aether_ui.detector.compute_dynamic_canvas`.
#[cfg(any(feature = "onnx", test))]
pub fn compute_dynamic_canvas_hw(
    orig_w: u32,
    orig_h: u32,
    max_side: u32,
    stride: u32,
    min_side: u32,
) -> (u32, u32) {
    compute_dynamic_canvas(orig_w, orig_h, max_side, stride, min_side)
}

/// Resize an `RgbImage` (or a sub-crop of it) into a reusable tightly-packed RGB byte buffer
/// using SIMD-accelerated bilinear convolution (`fast_image_resize`).
#[cfg(feature = "onnx")]
fn resize_rgb_bilinear_into(
    resizer: &mut fast_image_resize::Resizer,
    src: &image::RgbImage,
    dst_w: u32,
    dst_h: u32,
    crop: Option<(u32, u32, u32, u32)>,
    dst_buf: &mut Vec<u8>,
) -> VisionResult<()> {
    use fast_image_resize::{FilterType as FirFilter, PixelType, ResizeAlg, ResizeOptions, images};

    let (src_w, src_h) = src.dimensions();
    let dst_len = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| VisionError::Execution("resize target dimensions overflow".into()))?;
    if dst_len == 0 || src_w == 0 || src_h == 0 {
        dst_buf.clear();
        return Ok(());
    }
    if crop.is_none() && src_w == dst_w && src_h == dst_h {
        dst_buf.clear();
        dst_buf.extend_from_slice(src.as_raw());
        return Ok(());
    }

    dst_buf.resize(dst_len, 0);
    let src_view = images::ImageRef::new(src_w, src_h, src.as_raw(), PixelType::U8x3)
        .map_err(|e| VisionError::Execution(format!("fast_image_resize src view error: {e}")))?;
    let mut dst_view =
        images::Image::from_slice_u8(dst_w, dst_h, &mut dst_buf[..dst_len], PixelType::U8x3)
            .map_err(|e| {
                VisionError::Execution(format!("fast_image_resize dst view error: {e}"))
            })?;

    let mut opts = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(FirFilter::Bilinear))
        .use_alpha(false);
    if let Some((cx, cy, cw, ch)) = crop {
        opts = opts.crop(f64::from(cx), f64::from(cy), f64::from(cw), f64::from(ch));
    }
    resizer
        .resize(&src_view, &mut dst_view, &opts)
        .map_err(|e| VisionError::Execution(format!("fast_image_resize failed: {e}")))
}

/// Pack a resized RGB buffer into a letterboxed `[1, 3, input_h, input_w]` NCHW FP32 scratch buffer
/// using an arbitrary `[f32; 256]` channel LUT and branch-free planar slice writes.
#[cfg(any(feature = "onnx", test))]
#[allow(clippy::too_many_arguments)]
fn pack_letterbox_nchw_f32_with_lut(
    resized_rgb: &[u8],
    new_w: usize,
    new_h: usize,
    input_w: usize,
    input_h: usize,
    pad_x: usize,
    pad_y: usize,
    lut: &[f32; 256],
    dst: &mut Vec<f32>,
) {
    let hw = input_h * input_w;
    let total = 3 * hw;
    dst.resize(total, 0.0);
    if new_w != input_w || new_h != input_h {
        dst[..total].fill(114.0f32 / 255.0);
    }
    let (r_plane, rest) = dst[..total].split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    let src_stride = new_w * 3;
    for y in 0..new_h {
        let src_row = &resized_rgb[y * src_stride..(y + 1) * src_stride];
        let dst_off = (y + pad_y) * input_w + pad_x;
        let r_dst = &mut r_plane[dst_off..dst_off + new_w];
        let g_dst = &mut g_plane[dst_off..dst_off + new_w];
        let b_dst = &mut b_plane[dst_off..dst_off + new_w];
        for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            r_dst[x] = lut[usize::from(px[0])];
            g_dst[x] = lut[usize::from(px[1])];
            b_dst[x] = lut[usize::from(px[2])];
        }
    }
}

/// Pack a resized RGB buffer into a letterboxed `[1, 3, input_h, input_w]` NCHW FP32 scratch buffer
/// using precomputed `[f32; 256]` LUTs and branch-free planar slice writes.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn pack_letterbox_nchw_f32(
    resized_rgb: &[u8],
    new_w: usize,
    new_h: usize,
    input_w: usize,
    input_h: usize,
    pad_x: usize,
    pad_y: usize,
    gamma_lift: bool,
    dst: &mut Vec<f32>,
) {
    let lut = if gamma_lift {
        &*DARK_GAMMA_UNIT_F32_LUT
    } else {
        &*UNIT_F32_LUT
    };
    pack_letterbox_nchw_f32_with_lut(
        resized_rgb,
        new_w,
        new_h,
        input_w,
        input_h,
        pad_x,
        pad_y,
        lut,
        dst,
    );
}

/// Pack a resized RGB buffer into a `[1, 3, nh, nw]` NCHW FP32 scratch buffer (no letterbox).
#[cfg(any(feature = "onnx", test))]
fn pack_rgb_nchw_f32(resized_rgb: &[u8], hw: usize, gamma_lift: bool, dst: &mut Vec<f32>) {
    let total = 3 * hw;
    dst.resize(total, 0.0);
    let lut = if gamma_lift {
        &*DARK_GAMMA_UNIT_F32_LUT
    } else {
        &*UNIT_F32_LUT
    };
    let (r_plane, rest) = dst[..total].split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    for (idx, px) in resized_rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
        r_plane[idx] = lut[usize::from(px[0])];
        g_plane[idx] = lut[usize::from(px[1])];
        b_plane[idx] = lut[usize::from(px[2])];
    }
}

/// Pack a resized RGB buffer into a PaddleOCR BGR-normalized `[1, 3, nh, nw]` NCHW FP32 buffer
/// using precomputed per-channel LUTs (zero inner-loop divisions or branches).
#[cfg(any(feature = "onnx", test))]
fn pack_dbnet_bgr_nchw_f32(resized_rgb: &[u8], hw: usize, gamma_lift: bool, dst: &mut Vec<f32>) {
    let total = 3 * hw;
    dst.resize(total, 0.0);
    let luts = if gamma_lift {
        &*DBNET_DARK_BGR_F32_LUTS
    } else {
        &*DBNET_BGR_F32_LUTS
    };
    let (lut_b, lut_g, lut_r) = (&luts[0], &luts[1], &luts[2]);
    let (b_plane, rest) = dst[..total].split_at_mut(hw);
    let (g_plane, r_plane) = rest.split_at_mut(hw);
    for (idx, px) in resized_rgb.as_chunks::<3>().0.iter().take(hw).enumerate() {
        b_plane[idx] = lut_b[usize::from(px[2])];
        g_plane[idx] = lut_g[usize::from(px[1])];
        r_plane[idx] = lut_r[usize::from(px[0])];
    }
}

#[cfg(any(feature = "onnx", test))]
fn build_gamma_lut(gamma: f32) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let normalized = (i as f32) / 255.0;
        *slot = (normalized.powf(gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    lut
}

#[cfg(any(feature = "onnx", test))]
fn compute_subsampled_mean_luma(img: &image::RgbImage) -> f32 {
    compute_mean_luma_rgb(img)
}

/// Smooth dark-mode gamma ramp matching `aether_ui.detector.compute_dark_mode_gamma(..., mode="ramp")`:
/// `luma <= 70.0 -> 0.60`, `luma >= 100.0 -> 1.00`, linearly interpolated in `(70.0, 100.0)`.
pub fn compute_dark_mode_gamma(luma: f32) -> f32 {
    const LOW: f32 = 70.0;
    const HIGH: f32 = 100.0;
    const DARK_GAMMA: f32 = 0.60;
    if luma <= LOW {
        DARK_GAMMA
    } else if luma >= HIGH {
        1.0
    } else {
        let t = (luma - LOW) / (HIGH - LOW);
        DARK_GAMMA + (1.0 - DARK_GAMMA) * t
    }
}

#[cfg(test)]
fn dark_mode_gamma_lut_for_image(img: &image::RgbImage) -> Option<[u8; 256]> {
    let gamma = compute_dark_mode_gamma(compute_subsampled_mean_luma(img));
    if gamma >= 0.999 {
        return None;
    }
    if (gamma - 0.60).abs() < 1e-4 {
        Some(*DARK_MODE_GAMMA_LUT)
    } else {
        Some(build_gamma_lut(gamma))
    }
}

/// Build an FP32 `[0.0, 1.0]` channel LUT matching the smooth dark-mode gamma ramp
/// (`luma <= 70 -> 0.60`, `luma >= 100 -> 1.00`), returning `None` when no lift is needed.
#[cfg(feature = "onnx")]
fn dark_mode_gamma_f32_lut_for_image(img: &image::RgbImage) -> Option<[f32; 256]> {
    let gamma = compute_dark_mode_gamma(compute_subsampled_mean_luma(img));
    if gamma >= 0.999 {
        return None;
    }
    if (gamma - 0.60).abs() < 1e-4 {
        return Some(*DARK_GAMMA_UNIT_F32_LUT);
    }
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (f32::from(i as u8) / 255.0).powf(gamma);
    }
    Some(lut)
}

#[cfg(feature = "onnx")]
fn should_gamma_lift_dark_mode(img: &image::RgbImage) -> bool {
    compute_subsampled_mean_luma(img) < 85.0
}

#[cfg(test)]
fn maybe_gamma_lift_dark_mode(img: &image::RgbImage) -> Option<image::RgbImage> {
    let lut = dark_mode_gamma_lut_for_image(img)?;
    let (w, h) = img.dimensions();
    let lifted: Vec<u8> = img.as_raw().iter().map(|&b| lut[usize::from(b)]).collect();
    image::RgbImage::from_raw(w, h, lifted)
}

#[cfg(any(feature = "onnx", test))]
#[allow(clippy::too_many_arguments)]
fn split_wide_component_x(
    data: &[f32],
    comp_id: &[u32],
    current_id: u32,
    map_w: usize,
    x_range: (usize, usize),
    y_range: (usize, usize),
    valley_thresh: f32,
    min_valley_cols: usize,
) -> Vec<(usize, usize)> {
    let (min_x, max_x) = x_range;
    let (min_y, max_y) = y_range;
    let width = max_x - min_x + 1;
    let bh = (max_y - min_y + 1) as f32;
    let mut col_maxes = vec![0.0f32; width];
    let mut is_low = vec![false; width];
    for (i, x) in (min_x..=max_x).enumerate() {
        let mut col_max = 0.0f32;
        for y in min_y..=max_y {
            let idx = y * map_w + x;
            if comp_id[idx] == current_id {
                col_max = col_max.max(data[idx]);
            }
        }
        col_maxes[i] = col_max;
        is_low[i] = col_max < valley_thresh;
    }

    let mut is_cut = vec![false; width];
    let mut i = 0;
    while i < width {
        if is_low[i] {
            let start = i;
            while i < width && is_low[i] {
                i += 1;
            }
            let valley_len = i - start;
            // Allow a 1-column `< 0.42` cut immediately after a square leading icon (`left_w <= 1.4 * bh`).
            let leading_icon_cut = valley_len == 1
                && start >= 3
                && (start as f32) <= bh * 1.4
                && col_maxes[start] < 0.42;
            if valley_len >= min_valley_cols || leading_icon_cut {
                for cut in &mut is_cut[start..i] {
                    *cut = true;
                }
            }
        } else {
            i += 1;
        }
    }

    let mut spans = Vec::new();
    let mut j = 0;
    while j < width {
        if !is_cut[j] {
            let start = j;
            while j < width && !is_cut[j] {
                j += 1;
            }
            spans.push((min_x + start, min_x + j - 1));
        } else {
            j += 1;
        }
    }
    spans
}

#[cfg(any(feature = "onnx", test))]
fn compute_dbnet_resize_dims(
    full_w: u32,
    full_h: u32,
    max_side_override: Option<f32>,
) -> (u32, u32) {
    // 1088px on tall Retina (>=2000px) screenshots is the empirically measured Pareto optimum:
    // recovers full settings row recall & zero-AX icon labels while cutting inference latency
    // 17-35% vs 1280px (and 16% faster than the legacy 960px + unbucketed pipeline).
    let default_max = if full_w.max(full_h) >= 2000 {
        1088.0f32
    } else {
        960.0f32
    };
    let env_max = std::env::var(DBNET_MAX_SIDE_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 320.0 && *v <= 2560.0);
    let max_side = max_side_override.or(env_max).unwrap_or(default_max);
    let longest = full_w.max(full_h).max(1) as f32;
    let ratio = if longest > max_side {
        max_side / longest
    } else {
        1.0
    };
    let nw = (((full_w as f32 * ratio / 32.0).round() as u32) * 32).max(32);
    let nh = (((full_h as f32 * ratio / 32.0).round() as u32) * 32).max(32);
    (nw, nh)
}

#[cfg(any(feature = "onnx", test))]
fn extract_dbnet_boxes(
    data: &[f32],
    map_w: usize,
    map_h: usize,
    full_w: u32,
    full_h: u32,
) -> Vec<Bounds> {
    use std::collections::VecDeque;

    if map_h == 0 || map_w == 0 || data.len() < map_h * map_w {
        return Vec::new();
    }

    let thresh = 0.38f32;
    let mut comp_id = vec![0u32; map_h * map_w];
    let mut next_comp_id = 1u32;
    let mut queue = VecDeque::new();
    let sx = full_w as f32 / map_w as f32;
    let sy = full_h as f32 / map_h as f32;
    let mut boxes = Vec::new();

    for start_y in 0..map_h {
        for start_x in 0..map_w {
            let start_idx = start_y * map_w + start_x;
            if comp_id[start_idx] != 0 || data[start_idx] < thresh {
                continue;
            }
            let current_id = next_comp_id;
            next_comp_id = next_comp_id.saturating_add(1);
            comp_id[start_idx] = current_id;
            queue.push_back((start_x, start_y));
            let (mut min_x, mut max_x) = (start_x, start_x);
            let (mut min_y, mut max_y) = (start_y, start_y);
            let mut sum_prob = 0.0f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let cidx = cy * map_w + cx;
                sum_prob += data[cidx];
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < map_w && ny < map_h {
                        let nidx = ny * map_w + nx;
                        if comp_id[nidx] == 0 && data[nidx] >= thresh {
                            comp_id[nidx] = current_id;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            let mean_score = sum_prob / (count.max(1) as f32);
            if bw < 3.0 || bh < 3.0 || mean_score < 0.50 {
                continue;
            }

            let spans = if bw / bh > 2.4 {
                split_wide_component_x(
                    data,
                    &comp_id,
                    current_id,
                    map_w,
                    (min_x, max_x),
                    (min_y, max_y),
                    0.48,
                    2,
                )
            } else {
                vec![(min_x, max_x)]
            };

            for (seg_min_x, seg_max_x) in spans {
                let seg_bw = (seg_max_x - seg_min_x + 1) as f32;
                if seg_bw < 3.0 {
                    continue;
                }
                let mut seg_min_y = max_y;
                let mut seg_max_y = min_y;
                let mut found_y = false;
                for y in min_y..=max_y {
                    for x in seg_min_x..=seg_max_x {
                        if comp_id[y * map_w + x] == current_id {
                            seg_min_y = seg_min_y.min(y);
                            seg_max_y = seg_max_y.max(y);
                            found_y = true;
                        }
                    }
                }
                if !found_y {
                    seg_min_y = min_y;
                    seg_max_y = max_y;
                }
                let seg_bh = (seg_max_y - seg_min_y + 1) as f32;
                if seg_bh < 3.0 {
                    continue;
                }

                // Calibrated PP-OCR area/perimeter unclip prevents descender ballooning & icon bleed,
                // while preserving horizontal margin on narrow single-glyph buttons (e.g. `'1'`) so
                // SVTR edge padding doesn't distort them into `'7'`.
                let seg_bw = (seg_max_x - seg_min_x + 1) as f32;
                let pad_y = (seg_bh * 0.28).clamp(1.5, 6.0);
                let pad_x = if seg_bw < seg_bh * 0.85 {
                    (seg_bh * 0.30).clamp(2.5, 8.0)
                } else {
                    (seg_bh * 0.16).clamp(1.5, 4.5)
                };
                let x1 = ((seg_min_x as f32 - pad_x).max(0.0) * sx).round() as i32;
                let y1 = ((seg_min_y as f32 - pad_y).max(0.0) * sy).round() as i32;
                let x2 = (((seg_max_x as f32 + 1.0 + pad_x).min(map_w as f32)) * sx).round() as i32;
                let y2 = (((seg_max_y as f32 + 1.0 + pad_y).min(map_h as f32)) * sy).round() as i32;
                if x2 > x1 + 4 && y2 > y1 + 4 {
                    boxes.push(Bounds {
                        x: x1,
                        y: y1,
                        width: x2 - x1,
                        height: y2 - y1,
                    });
                }
            }
        }
    }

    let row_band = (full_h as i32 / 80).max(16);
    boxes.sort_by_key(|b| (b.y.div_euclid(row_band), b.x, b.y));
    boxes
}

#[cfg(any(feature = "onnx", test))]
fn ctc_valid_steps(rec_w: u32, max_w: usize, seq_len: usize) -> usize {
    if seq_len == 0 || max_w == 0 {
        return 0;
    }
    ((rec_w as usize) * seq_len)
        .div_ceil(max_w)
        .clamp(1, seq_len)
}

#[cfg(any(feature = "onnx", test))]
fn partition_rec_batches(
    widths: &[u32],
    max_batch: usize,
    max_ratio: f32,
    max_pad_px: u32,
) -> Vec<std::ops::Range<usize>> {
    if widths.is_empty() || max_batch == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < widths.len() {
        let first_w = widths[start].max(1);
        let mut end = start + 1;
        while end < widths.len() && (end - start) < max_batch {
            let w = widths[end];
            if (w as f32) > (first_w as f32) * max_ratio && w.saturating_sub(first_w) > max_pad_px {
                break;
            }
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

/// Fill a batched PP-OCRv5 recognition NCHW tensor into reusable scratch `dst` using
/// precomputed `PPOCR_REC_F32_LUT` and canonical `0.0f32` right-padding.
#[cfg(any(feature = "onnx", test))]
fn fill_rec_batch_tensor_slices_into(
    crops: &[(&[u8], usize, usize)],
    rec_h: usize,
    max_w: usize,
    dst: &mut Vec<f32>,
) {
    let hw = rec_h * max_w;
    let total = crops.len() * 3 * hw;
    dst.resize(total, 0.0);
    dst[..total].fill(0.0);
    let lut = &*PPOCR_REC_F32_LUT;
    for (b_idx, &(raw, crop_w, crop_h)) in crops.iter().enumerate() {
        let base = b_idx * 3 * hw;
        let (b_plane, rest) = dst[base..base + 3 * hw].split_at_mut(hw);
        let (g_plane, r_plane) = rest.split_at_mut(hw);
        let w = crop_w.min(max_w);
        let h = crop_h.min(rec_h);
        let src_stride = crop_w * 3;
        for y in 0..h {
            let src_row = &raw[y * src_stride..y * src_stride + w * 3];
            let dst_off = y * max_w;
            let b_dst = &mut b_plane[dst_off..dst_off + w];
            let g_dst = &mut g_plane[dst_off..dst_off + w];
            let r_dst = &mut r_plane[dst_off..dst_off + w];
            for (x, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
                b_dst[x] = lut[usize::from(px[2])];
                g_dst[x] = lut[usize::from(px[1])];
                r_dst[x] = lut[usize::from(px[0])];
            }
            // x in w..max_w remains strictly 0.0f32 (mid-gray zero padding).
        }
    }
}

/// Fill a batched PP-OCRv5 recognition NCHW tensor using canonical `0.0f32` right-padding
/// (PP-OCRv5 SVTR zero-padding instead of `border_median_rgb` white-slab padding).
#[cfg(test)]
fn fill_rec_batch_tensor(crops: &[&image::RgbImage], rec_h: usize, max_w: usize) -> Vec<f32> {
    let slices: Vec<(&[u8], usize, usize)> = crops
        .iter()
        .map(|img| {
            (
                img.as_raw().as_slice(),
                img.width() as usize,
                img.height() as usize,
            )
        })
        .collect();
    let mut out = Vec::new();
    fill_rec_batch_tensor_slices_into(&slices, rec_h, max_w, &mut out);
    out
}

/// Decode one CTC sequence (`[seq_len, num_classes]`), auto-detecting post-Softmax probabilities vs
/// raw logits, excluding trimmed edge spaces from confidence, and collapsing multi-space runs.
#[cfg(any(feature = "onnx", test))]
fn decode_ctc_sequence(
    seq_data: &[f32],
    seq_len: usize,
    num_classes: usize,
    valid_steps: usize,
    dict: &[String],
) -> Option<(String, f64)> {
    if seq_len == 0 || num_classes == 0 || valid_steps == 0 {
        return None;
    }
    let steps = valid_steps.min(seq_len);
    if seq_data.len() < steps * num_classes {
        return None;
    }
    let mut tokens: Vec<(&str, f64)> = Vec::new();
    let mut prev_idx: usize = 0;

    for t in 0..steps {
        let row = &seq_data[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut is_raw_logits = false;
        for (c, &v) in row.iter().enumerate() {
            if !(-0.01..=1.01).contains(&v) {
                is_raw_logits = true;
            }
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            let ch_opt = if best_idx <= dict.len() {
                Some(dict[best_idx - 1].as_str())
            } else if best_idx == dict.len() + 1 {
                Some(" ")
            } else {
                None
            };
            if let Some(ch) = ch_opt {
                let prob = if is_raw_logits {
                    let denom: f64 = row
                        .iter()
                        .map(|&v| f64::from(v - best_val).clamp(-60.0, 0.0).exp())
                        .sum();
                    if denom > 0.0 { 1.0 / denom } else { 0.0 }
                } else {
                    f64::from(best_val.clamp(0.0, 1.0))
                };
                tokens.push((ch, prob));
            }
        }
        prev_idx = best_idx;
    }

    // Trim leading/trailing whitespace tokens before computing average confidence.
    let first_non_ws = tokens.iter().position(|(s, _)| !s.trim().is_empty())?;
    let last_non_ws = tokens.iter().rposition(|(s, _)| !s.trim().is_empty())?;
    let core = &tokens[first_non_ws..=last_non_ws];
    let mut raw_text = String::new();
    let mut conf_sum = 0.0f64;
    for &(s, p) in core {
        raw_text.push_str(s);
        conf_sum += p;
    }
    let normalized = normalize_ocr_whitespace(&raw_text);
    if normalized.is_empty() {
        return None;
    }
    let avg_conf = (conf_sum / core.len() as f64) * 100.0;
    Some((normalized, avg_conf))
}

#[cfg(any(feature = "onnx", test))]
fn accept_rec_token_with_min_conf(
    trimmed: &str,
    avg_conf: f64,
    min_confidence: Option<f64>,
) -> bool {
    let floor = min_confidence.unwrap_or(45.0).clamp(0.0, 100.0);
    if trimmed.is_empty() || avg_conf < floor {
        return false;
    }
    let char_count = trimmed.chars().count();
    // Reject 1-2 char decorative dot/bullet/colon OCR noise (e.g. from multicolor avatar rings)
    // while preserving `...` / `•••` "More" menus, `<`/`>`/`+`/`-`/`=` controls, and text/digits.
    if char_count <= 2
        && trimmed.chars().all(|c| {
            matches!(
                c,
                '.' | '•' | '·' | '∙' | '⋅' | ':' | ',' | '`' | '\'' | '´'
            )
        })
    {
        return false;
    }
    let has_hangul = trimmed.chars().any(is_hangul);
    let short_floor = floor.max(72.0);
    has_hangul || char_count > 2 || avg_conf >= short_floor
}

#[cfg(test)]
fn accept_rec_token(trimmed: &str, avg_conf: f64) -> bool {
    accept_rec_token_with_min_conf(trimmed, avg_conf, None)
}

#[cfg(any(feature = "onnx", test))]
fn resolve_onnx_intra_threads() -> usize {
    if let Ok(raw) = std::env::var(ONNX_THREADS_ENV)
        && let Ok(n) = raw.trim().parse::<usize>()
        && n >= 1
    {
        return n.clamp(1, 16);
    }
    // 4 intra-op threads is the measured Pareto optimum for parallel OCR + AetherUI inference
    // without oversubscribing CPU cores or thrashing L3 cache.
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 4)
}

#[cfg(any(feature = "onnx", test))]
const SMALL_FINGERPRINT_HASH_MAX_BYTES: u64 = 1024 * 1024;

#[cfg(test)]
const ONNX_SESSION_WATCHED_FILES: [&str; 9] = [
    AETHER_UI_DETECT_FILENAME,
    AETHER_UI_OMEGA_FILENAME,
    DFINE_ICON_DETECT_FILENAME,
    DFINE_ICON_DETECT_UINT8_FILENAME,
    OMNIPARSER_FILENAME,
    OMNIPARSER_UINT8_FILENAME,
    OCR_DET_FILENAME,
    KOREAN_REC_FILENAME,
    KOREAN_DICT_FILENAME,
];

#[cfg(any(feature = "onnx", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ArtifactFileFingerprint {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    unix_identity: (u64, i64, i64),
    digest: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheDirFingerprint {
    cache_dir: PathBuf,
    files: Vec<(&'static str, Option<ArtifactFileFingerprint>)>,
}

#[cfg(any(feature = "onnx", test))]
fn fingerprint_artifact_file(path: &Path) -> Option<ArtifactFileFingerprint> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = meta.len();
    let modified = meta.modified().ok();
    #[cfg(unix)]
    let unix_identity = {
        use std::os::unix::fs::MetadataExt as _;
        (meta.ino(), meta.ctime(), meta.ctime_nsec())
    };
    let stat_key = FileStatKey::from_metadata(&meta);
    let digest = if len <= SMALL_FINGERPRINT_HASH_MAX_BYTES || modified.is_none() {
        // Always hash small files (<= 1 MiB) directly instead of trusting stat-key
        // memoization: on coarse-mtime filesystems (Windows ~15.6 ms ticks, FAT, or
        // same-tick overwrites), an in-place same-length overwrite keeps an identical
        // `(len, mtime)` key and would otherwise return a stale cached digest.
        sha256_file(path).ok()
    } else {
        stat_key.and_then(|key| lookup_verified_digest(path, key))
    };
    Some(ArtifactFileFingerprint {
        len,
        modified,
        #[cfg(unix)]
        unix_identity,
        digest,
    })
}

#[cfg(test)]
fn compute_cache_dir_fingerprint(
    cache_dir: &Path,
    watched_files: &[&'static str],
) -> CacheDirFingerprint {
    let files = watched_files
        .iter()
        .map(|&name| (name, fingerprint_artifact_file(&cache_dir.join(name))))
        .collect();
    CacheDirFingerprint {
        cache_dir: cache_dir.to_path_buf(),
        files,
    }
}

#[cfg(test)]
fn onnx_session_cache_needs_reload(
    cached: Option<&CacheDirFingerprint>,
    current: &CacheDirFingerprint,
) -> bool {
    match cached {
        Some(prev) => prev != current,
        None => true,
    }
}

#[cfg(any(feature = "onnx", test))]
fn preserve_ocr_on_icon_detector_error(
    detector_name: &str,
    icon_result: VisionResult<Vec<(Bounds, f64)>>,
) -> Vec<(Bounds, f64)> {
    match icon_result {
        Ok(items) => items,
        Err(err) => {
            tracing::warn!(
                "Optional icon detector ({detector_name}) inference failed ({err}); preserving extracted OCR text elements"
            );
            Vec::new()
        }
    }
}

#[cfg(feature = "onnx")]
fn preserve_ocr_on_icon_detector_error_with_roles(
    detector_name: &str,
    icon_result: VisionResult<Vec<(Bounds, f64, &'static str)>>,
) -> Vec<(Bounds, f64, &'static str)> {
    match icon_result {
        Ok(items) => items,
        Err(err) => {
            tracing::warn!(
                "Optional icon detector ({detector_name}) inference failed ({err}); preserving extracted OCR text elements"
            );
            Vec::new()
        }
    }
}

#[cfg(feature = "onnx")]
pub mod onnx_runtime {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, OnceLock};

    use crate::error::{VisionError, VisionResult};
    use crate::ocr::{Bounds, OcrEngine, OcrOptions, TesseractEngine, UiElement};
    use crate::onnx_vision::{
        AETHER_DYNAMIC_MIN_SIDE, AETHER_DYNAMIC_STRIDE, AETHER_MAX_SIDE_ENV,
        AETHER_UI_DETECT_FILENAME, AETHER_UI_OMEGA_FILENAME, AetherModelVariant,
        ArtifactFileFingerprint, DEFAULT_DFINE_CONF, DEFAULT_VISION_RAW_MAX_BOXES,
        DEFAULT_VISION_RAW_TAIL_CONF, DFINE_ICON_DETECT_FILENAME, DFINE_ICON_DETECT_UINT8_FILENAME,
        KOREAN_DICT_FILENAME, KOREAN_REC_FILENAME, OCR_DET_FILENAME, OMNIPARSER_FILENAME,
        OMNIPARSER_UINT8_FILENAME, ORT_EP_ENV, RawAetherBox, RawOcrBox, UNIT_F32_LUT,
        VisionRawSnapshot, accept_rec_token_with_min_conf, annotate_switch_states,
        compute_dbnet_resize_dims, compute_dynamic_canvas, ctc_valid_steps,
        dark_mode_gamma_f32_lut_for_image, decode_centernet_ui_outputs, decode_ctc_sequence,
        decode_dfine_outputs_with_roles_xy, decode_dfine_raw_tail_xy, detect_vision_info, ep_state,
        execution_provider_cascade, extract_dbnet_boxes, fill_rec_batch_tensor_slices_into,
        fingerprint_artifact_file, fuse_text_and_icons_with_roles, nms_boxes_xyxy,
        pack_dbnet_bgr_nchw_f32, pack_letterbox_nchw_f32_with_lut, pack_rgb_nchw_f32,
        partition_rec_batches, preserve_ocr_on_icon_detector_error,
        preserve_ocr_on_icon_detector_error_with_roles, resize_rgb_bilinear_into,
        resolve_aether_ui_min_conf, resolve_onnx_input_hw_for_image, resolve_onnx_intra_threads,
        resolve_vision_cache_dir, select_aether_detector_slot, sha256_file,
        should_gamma_lift_dark_mode,
    };
    use ort::environment::Environment;
    use ort::ep::ExecutionProviderDispatch;
    use ort::session::Session;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::value::{TensorRef, ValueType};

    static SHARED_ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

    /// Process-wide dynamically loaded ONNX Runtime environment initializer.
    ///
    /// Uses `ort::init_from` (never panicking `ort::init()`) across `ORT_DYLIB_PATH` or standard
    /// versioned library search paths so binaries built with default `onnx` gracefully fall back
    /// to Tesseract when `libonnxruntime` is absent on the host.
    pub(crate) fn shared_ort_env() -> VisionResult<&'static Environment> {
        let res = SHARED_ORT_ENV.get_or_init(|| {
            let candidates: Vec<String> = match std::env::var("ORT_DYLIB_PATH")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                Some(explicit) => vec![explicit],
                None => {
                    super::discover_ort_dylib_candidates_in_dirs(&super::default_ort_search_dirs())
                }
            };

            let mut last_err = String::from("no ONNX Runtime shared library candidates found");
            for dylib_path in &candidates {
                let builder = match ort::init_from(dylib_path) {
                    Ok(b) => b,
                    Err(e) => {
                        last_err = format!("failed to load ONNX Runtime dylib '{dylib_path}': {e}");
                        continue;
                    }
                };
                match builder
                    .with_name("agent-iphone-vision")
                    .with_telemetry(false)
                    .build()
                {
                    Ok(env) => return Ok(env),
                    Err(e) => {
                        last_err = format!(
                            "failed to initialize ONNX Runtime environment from '{dylib_path}': {e}"
                        );
                    }
                }
            }
            Err(last_err)
        });
        match res {
            Ok(env) => Ok(env),
            Err(msg) => Err(VisionError::Unavailable(msg.clone())),
        }
    }

    fn dispatch_for_ep(name: &str) -> Option<ExecutionProviderDispatch> {
        let dispatch = match name {
            "coreml" => ort::ep::CoreML::default().build(),
            "cuda" => ort::ep::CUDA::default().build(),
            "directml" => ort::ep::DirectML::default().build(),
            "webgpu" => ort::ep::WebGPU::default().build(),
            "dnnl" => ort::ep::OneDNN::default().build(),
            _ => return None,
        };
        Some(dispatch)
    }

    /// Reusable per-worker SIMD resizer and scratch buffers to eliminate per-frame heap
    /// allocations across scoped parallel threads and steady-state `observe` calls.
    struct OnnxPreprocScratch {
        resizer: fast_image_resize::Resizer,
        rgb_buf: Vec<u8>,
        tensor_buf: Vec<f32>,
    }

    impl OnnxPreprocScratch {
        fn new() -> Self {
            Self {
                resizer: fast_image_resize::Resizer::new(),
                rgb_buf: Vec::new(),
                tensor_buf: Vec::new(),
            }
        }
    }

    const MAX_SCRATCH_POOL_LEN: usize = 8;

    fn preproc_scratch_pool() -> &'static Mutex<Vec<OnnxPreprocScratch>> {
        static POOL: OnceLock<Mutex<Vec<OnnxPreprocScratch>>> = OnceLock::new();
        POOL.get_or_init(|| Mutex::new(Vec::new()))
    }

    struct ScratchGuard(Option<OnnxPreprocScratch>);

    impl ScratchGuard {
        fn checkout() -> Self {
            let item = preproc_scratch_pool()
                .lock()
                .ok()
                .and_then(|mut pool| pool.pop())
                .unwrap_or_else(OnnxPreprocScratch::new);
            Self(Some(item))
        }
    }

    impl std::ops::Deref for ScratchGuard {
        type Target = OnnxPreprocScratch;
        fn deref(&self) -> &Self::Target {
            self.0.as_ref().expect("scratch present")
        }
    }

    impl std::ops::DerefMut for ScratchGuard {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.0.as_mut().expect("scratch present")
        }
    }

    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            if let Some(scratch) = self.0.take()
                && let Ok(mut pool) = preproc_scratch_pool().lock()
                && pool.len() < MAX_SCRATCH_POOL_LEN
            {
                pool.push(scratch);
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct DynamicHwSymbols {
        batch: Option<String>,
        height: String,
        width: String,
    }

    fn extract_dynamic_hw_symbols(session: &Session) -> Option<DynamicHwSymbols> {
        let input = session.inputs().first()?;
        let ValueType::Tensor {
            shape,
            dimension_symbols,
            ..
        } = input.dtype()
        else {
            return None;
        };
        if shape.len() < 4 || dimension_symbols.len() < 4 {
            return None;
        }
        let h_dyn = shape[2] <= 0 && !dimension_symbols[2].is_empty();
        let w_dyn = shape[3] <= 0 && !dimension_symbols[3].is_empty();
        if !h_dyn || !w_dyn {
            return None;
        }
        let batch = (shape[0] <= 0 && !dimension_symbols[0].is_empty())
            .then(|| dimension_symbols[0].clone());
        Some(DynamicHwSymbols {
            batch,
            height: dimension_symbols[2].clone(),
            width: dimension_symbols[3].clone(),
        })
    }

    fn load_ort_session(env: &Environment, model_path: &Path) -> Option<Session> {
        load_ort_session_with_overrides(env, model_path, &[])
    }

    fn load_ort_session_with_overrides(
        env: &Environment,
        model_path: &Path,
        dim_overrides: &[(&str, i64)],
    ) -> Option<Session> {
        if !model_path.is_file() {
            return None;
        }
        let ep_spec = std::env::var(ORT_EP_ENV).ok();
        let cascade = execution_provider_cascade(ep_spec.as_deref());
        let intra = resolve_onnx_intra_threads();

        for ep in cascade {
            if ep != "cpu" && ep_state().is_ep_disabled(model_path, ep) {
                continue;
            }
            let builder = match Session::builder(env) {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        "Failed to create ONNX SessionBuilder for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            let builder = match builder.with_optimization_level(GraphOptimizationLevel::Level3) {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        "Failed to set optimization level for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            let builder = match builder.with_memory_pattern(true) {
                Ok(b) => b,
                Err(e) => {
                    tracing::debug!(
                        "Failed to enable memory pattern for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            let builder = match builder.with_intra_threads(intra) {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        "Failed to set intra_threads({intra}) for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            let builder = match builder.with_inter_threads(1) {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(
                        "Failed to set inter_threads(1) for '{}': {e}",
                        p_disp(model_path)
                    );
                    return None;
                }
            };
            let builder = match builder.with_intra_op_spinning(false) {
                Ok(b) => b,
                Err(e) => {
                    tracing::debug!(
                        "Failed to disable intra-op spinning for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            let mut builder = match builder.with_inter_op_spinning(false) {
                Ok(b) => b,
                Err(e) => {
                    tracing::debug!(
                        "Failed to disable inter-op spinning for '{}': {e}",
                        model_path.display()
                    );
                    return None;
                }
            };
            // Best-effort CPU throughput tuning (safe to ignore on older libonnxruntime builds).
            for (k, v) in [
                ("session.set_denormal_as_zero", "1"),
                ("optimization.enable_gelu_approximation", "1"),
                ("optimization.enable_cast_chain_elimination", "1"),
            ] {
                if let Ok(next) = builder.with_config_entry(k, v) {
                    builder = next;
                } else {
                    // `with_config_entry` consumes `builder` on error; should never fail for valid ASCII.
                    return None;
                }
            }
            for &(dim_name, dim_val) in dim_overrides {
                match builder.with_dimension_override(dim_name, dim_val) {
                    Ok(next) => builder = next,
                    Err(e) => {
                        tracing::debug!(
                            "Failed to set dimension override {dim_name}={dim_val} for '{}': {e}",
                            model_path.display()
                        );
                        return None;
                    }
                }
            }
            if let Some(dispatch) = dispatch_for_ep(ep)
                && let Err(e) = dispatch.register(&mut builder)
            {
                tracing::debug!(
                    "ONNX EP '{ep}' registration unavailable for '{}': {e}",
                    model_path.display()
                );
                ep_state().disable_ep(model_path, ep);
                continue;
            }
            match builder.commit_from_file(model_path) {
                Ok(s) => {
                    ep_state().active = ep;
                    return Some(s);
                }
                Err(e) => {
                    if ep == "cpu" {
                        tracing::warn!(
                            "Failed to load ONNX model '{}' on CPU fallback: {e}",
                            model_path.display()
                        );
                    } else {
                        tracing::debug!(
                            "ONNX model '{}' failed to commit with EP '{ep}' ({e}); trying next EP",
                            model_path.display()
                        );
                        ep_state().disable_ep(model_path, ep);
                    }
                }
            }
        }
        None
    }

    fn p_disp(p: &Path) -> std::path::Display<'_> {
        p.display()
    }

    const MAX_STATIC_SHAPE_SESSIONS_PER_MODEL: usize = 4;

    struct StaticShapeBucket {
        fingerprint: ArtifactFileFingerprint,
        /// Ordered `(input_h, input_w, session)` list; most recently used at the back.
        entries: Vec<(u32, u32, Arc<Mutex<Session>>)>,
    }

    type StaticShapeCacheMap = HashMap<PathBuf, StaticShapeBucket>;

    fn static_shape_session_cache() -> &'static Mutex<StaticShapeCacheMap> {
        static CACHE: OnceLock<Mutex<StaticShapeCacheMap>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Return a static-shape specialized `Session` for a dynamic-H/W ONNX model (such as
    /// AetherUI v6 `[1, 3, height, width]`) by binding its symbolic spatial dims via
    /// `AddFreeDimensionOverrideByName`. This allows ORT L3 to constant-fold all `Shape`/anchor/
    /// pos-embed subgraphs (`~173` fewer nodes on `v6-s`) and run with a static `memory_pattern`
    /// arena. Falls back seamlessly to `base_sess` if the model is already static or override fails.
    pub(crate) fn cached_ort_session_for_hw(
        path: &Path,
        base_sess: &Arc<Mutex<Session>>,
        target_h: u32,
        target_w: u32,
    ) -> VisionResult<Arc<Mutex<Session>>> {
        let dyn_syms = {
            let guard = base_sess
                .lock()
                .map_err(|_| VisionError::Execution("ONNX session mutex poisoned".into()))?;
            extract_dynamic_hw_symbols(&guard)
        };
        let Some(syms) = dyn_syms else {
            return Ok(Arc::clone(base_sess));
        };
        let Some(fp) = fingerprint_artifact_file(path) else {
            return Ok(Arc::clone(base_sess));
        };
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

        // Fast path: check LRU static-shape cache.
        {
            let mut guard = static_shape_session_cache().lock().map_err(|_| {
                VisionError::Execution("ONNX static-shape session cache mutex poisoned".into())
            })?;
            if let Some(bucket) = guard.get_mut(&canonical)
                && bucket.fingerprint == fp
                && let Some(pos) = bucket
                    .entries
                    .iter()
                    .position(|(h, w, _)| *h == target_h && *w == target_w)
            {
                let entry = bucket.entries.remove(pos);
                let sess = Arc::clone(&entry.2);
                bucket.entries.push(entry);
                return Ok(sess);
            }
        }

        // Slow path: compile static-shape session specialized for (target_h, target_w).
        let env = shared_ort_env()?;
        let mut overrides: Vec<(&str, i64)> = Vec::with_capacity(3);
        if let Some(ref b_sym) = syms.batch {
            overrides.push((b_sym.as_str(), 1));
        }
        overrides.push((syms.height.as_str(), i64::from(target_h)));
        overrides.push((syms.width.as_str(), i64::from(target_w)));

        let Some(specialized) = load_ort_session_with_overrides(env, &canonical, &overrides) else {
            return Ok(Arc::clone(base_sess));
        };
        let shared = Arc::new(Mutex::new(specialized));
        let mut guard = static_shape_session_cache().lock().map_err(|_| {
            VisionError::Execution("ONNX static-shape session cache mutex poisoned".into())
        })?;
        let bucket = guard.entry(canonical).or_insert_with(|| StaticShapeBucket {
            fingerprint: fp.clone(),
            entries: Vec::new(),
        });
        if bucket.fingerprint != fp {
            bucket.fingerprint = fp;
            bucket.entries.clear();
        }
        if let Some(pos) = bucket
            .entries
            .iter()
            .position(|(h, w, _)| *h == target_h && *w == target_w)
        {
            let entry = bucket.entries.remove(pos);
            let existing = Arc::clone(&entry.2);
            bucket.entries.push(entry);
            return Ok(existing);
        }
        if bucket.entries.len() >= MAX_STATIC_SHAPE_SESSIONS_PER_MODEL {
            bucket.entries.remove(0);
        }
        bucket
            .entries
            .push((target_h, target_w, Arc::clone(&shared)));
        Ok(shared)
    }

    /// Upgrade a dynamic-H/W detector session to a static-shape specialized session for `rgb`
    /// using AetherUI v6's stride-32 aspect-preserving canvas. Static-shape models pass through
    /// untouched with zero overhead.
    fn specialize_detector_session_for_rgb(
        base_sess: Arc<Mutex<Session>>,
        kind: DetectorKind,
        model_path: &Path,
        rgb: &image::RgbImage,
    ) -> VisionResult<Arc<Mutex<Session>>> {
        if !matches!(
            kind,
            DetectorKind::AetherPrimary | DetectorKind::AetherOmega | DetectorKind::Dfine
        ) {
            return Ok(base_sess);
        }
        let has_dyn = base_sess
            .lock()
            .map_err(|_| VisionError::Execution("ONNX session mutex poisoned".into()))
            .map(|s| extract_dynamic_hw_symbols(&s).is_some())?;
        if !has_dyn {
            return Ok(base_sess);
        }
        let max_side = cached_detector_meta(model_path, kind).max_side_hint;
        let (orig_w, orig_h) = rgb.dimensions();
        let (target_h, target_w) = compute_dynamic_canvas(
            orig_w,
            orig_h,
            max_side,
            AETHER_DYNAMIC_STRIDE,
            AETHER_DYNAMIC_MIN_SIDE,
        );
        cached_ort_session_for_hw(model_path, &base_sess, target_h, target_w)
    }

    type SessionCacheMap = HashMap<PathBuf, (ArtifactFileFingerprint, Arc<Mutex<Session>>)>;
    type DictCacheMap = HashMap<PathBuf, (ArtifactFileFingerprint, Arc<Vec<String>>)>;

    /// Per-model session cache keyed by canonical model path + file fingerprint.
    ///
    /// The map lock is held only for cache lookup / initial model load and released immediately
    /// before inference, so DBNet + PP-OCRv5 Rec + AetherUI and concurrent `--canvas` devices
    /// each lock only their own `Arc<Mutex<Session>>` instead of serializing globally.
    fn session_cache() -> &'static Mutex<SessionCacheMap> {
        static ORT_SESSION_CACHE: OnceLock<Mutex<SessionCacheMap>> = OnceLock::new();
        ORT_SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn dict_cache() -> &'static Mutex<DictCacheMap> {
        static DICT_CACHE: OnceLock<Mutex<DictCacheMap>> = OnceLock::new();
        DICT_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Return a per-model `Arc<Mutex<Session>>` for `path`, building or hot-reloading it when
    /// the file's `(len, mtime, digest)` fingerprint changes.
    pub(crate) fn cached_ort_session(path: &Path) -> VisionResult<Option<Arc<Mutex<Session>>>> {
        let Some(fp) = fingerprint_artifact_file(path) else {
            return Ok(None);
        };
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

        // Fast path: check cache under short lock.
        {
            let guard = session_cache()
                .lock()
                .map_err(|_| VisionError::Execution("ONNX session cache mutex poisoned".into()))?;
            if let Some((cached_fp, sess)) = guard.get(&canonical)
                && *cached_fp == fp
            {
                return Ok(Some(Arc::clone(sess)));
            }
        }

        // Load outside the global cache map lock? Holding map lock prevents duplicate 200MB builds
        // for the same model on first use, while already-cached models on other paths are only
        // touched on cold loads.
        let env = shared_ort_env()?;
        let mut guard = session_cache()
            .lock()
            .map_err(|_| VisionError::Execution("ONNX session cache mutex poisoned".into()))?;
        if let Some((cached_fp, sess)) = guard.get(&canonical)
            && *cached_fp == fp
        {
            return Ok(Some(Arc::clone(sess)));
        }
        let Some(session) = load_ort_session(env, &canonical) else {
            guard.remove(&canonical);
            return Ok(None);
        };
        let shared = Arc::new(Mutex::new(session));
        guard.insert(canonical, (fp, Arc::clone(&shared)));
        Ok(Some(shared))
    }

    fn cached_dict(cache_dir: &Path) -> Arc<Vec<String>> {
        let dict_path = cache_dir.join(KOREAN_DICT_FILENAME);
        let Some(fp) = fingerprint_artifact_file(&dict_path) else {
            return Arc::new(Vec::new());
        };
        let canonical = std::fs::canonicalize(&dict_path).unwrap_or(dict_path);
        let Ok(mut guard) = dict_cache().lock() else {
            return Arc::new(Vec::new());
        };
        if let Some((cached_fp, dict)) = guard.get(&canonical)
            && *cached_fp == fp
        {
            return Arc::clone(dict);
        }
        let lines: Vec<String> = std::fs::read_to_string(&canonical)
            .map(|s| {
                s.lines()
                    .map(|l| l.trim_end_matches('\r').to_string())
                    .collect()
            })
            .unwrap_or_default();
        let shared = Arc::new(lines);
        guard.insert(canonical, (fp, Arc::clone(&shared)));
        shared
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DetectorKind {
        AetherOmega,
        AetherPrimary,
        Dfine,
        OmniParser,
    }

    #[derive(Clone, Debug)]
    struct DetectorMeta {
        model_name: String,
        sha256_prefix: Option<String>,
        max_side_hint: u32,
    }

    #[derive(Clone, Debug)]
    struct DetectorRawOutput {
        conf_threshold: f32,
        raw_tail_conf: f32,
        input_canvas: [u32; 2],
        aether_boxes: Vec<RawAetherBox>,
    }

    fn resolve_dynamic_max_side_hint(
        variant: Option<AetherModelVariant>,
        path: &Path,
        file_len: u64,
        kind: DetectorKind,
    ) -> u32 {
        if let Ok(raw) = std::env::var(AETHER_MAX_SIDE_ENV)
            && let Ok(v) = raw.trim().parse::<u32>()
            && (160..=1536).contains(&v)
        {
            return v;
        }
        if let Some(v) = variant {
            return v.max_side();
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if stem.contains("nano") || stem.contains("fast") || stem.contains("640") {
            return 640;
        }
        if stem.contains("pro") || stem.contains("960") {
            return 960;
        }
        if stem.contains("omega") || stem.contains("768") || kind == DetectorKind::AetherOmega {
            return 768;
        }
        // Heuristic for generic `aether_ui_detect.onnx` when unpinned: nano (~13 MB) & fast (~21 MB)
        // target dyn640; m (~36 MB) & s (~39 MB) target dyn768.
        if file_len > 0 && file_len < 28_000_000 {
            640
        } else {
            768
        }
    }

    fn cached_detector_meta(path: &Path, kind: DetectorKind) -> DetectorMeta {
        type DetectorMetaCache = HashMap<PathBuf, (u64, DetectorMeta)>;
        static META_CACHE: OnceLock<Mutex<DetectorMetaCache>> = OnceLock::new();
        let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let cache = META_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some((cached_len, meta)) = guard.get(path)
            && *cached_len == file_len
        {
            let mut out = meta.clone();
            if let Ok(raw) = std::env::var(AETHER_MAX_SIDE_ENV)
                && let Ok(v) = raw.trim().parse::<u32>()
                && (160..=1536).contains(&v)
            {
                out.max_side_hint = v;
            }
            return out;
        }
        let sha_opt = sha256_file(path).ok();
        let sha_prefix = sha_opt.as_deref().map(|s| s.chars().take(12).collect());
        let variant = sha_opt
            .as_deref()
            .and_then(AetherModelVariant::identify_by_sha256);
        let model_name = variant
            .map(|v| v.hf_filename().trim_end_matches(".onnx").to_string())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| match kind {
                        DetectorKind::AetherOmega => "aether-ui-omega".to_string(),
                        DetectorKind::AetherPrimary => "aether-ui".to_string(),
                        DetectorKind::Dfine => "dfine".to_string(),
                        DetectorKind::OmniParser => "omniparser".to_string(),
                    })
            });
        let max_side_hint = resolve_dynamic_max_side_hint(variant, path, file_len, kind);
        let meta = DetectorMeta {
            model_name,
            sha256_prefix: sha_prefix,
            max_side_hint,
        };
        if let Ok(mut guard) = cache.lock() {
            guard.insert(path.to_path_buf(), (file_len, meta.clone()));
        }
        meta
    }

    type ResolvedDetectorSession = (Arc<Mutex<Session>>, DetectorKind, PathBuf);

    fn resolve_detector_session_with_path(
        cache_dir: &Path,
        prefer_semantic_roles: bool,
    ) -> VisionResult<Option<ResolvedDetectorSession>> {
        let primary_path = cache_dir.join(AETHER_UI_DETECT_FILENAME);
        let omega_path = cache_dir.join(AETHER_UI_OMEGA_FILENAME);
        let has_primary = primary_path.is_file();
        let has_omega = omega_path.is_file();

        let slot = select_aether_detector_slot(prefer_semantic_roles, has_primary, has_omega);
        if slot == Some("aether-ui-omega")
            && let Some(sess) = cached_ort_session(&omega_path)?
        {
            return Ok(Some((sess, DetectorKind::AetherOmega, omega_path)));
        }
        if has_primary && let Some(sess) = cached_ort_session(&primary_path)? {
            return Ok(Some((sess, DetectorKind::AetherPrimary, primary_path)));
        }
        if has_omega && let Some(sess) = cached_ort_session(&omega_path)? {
            return Ok(Some((sess, DetectorKind::AetherOmega, omega_path)));
        }

        for (fname, kind) in [
            (DFINE_ICON_DETECT_FILENAME, DetectorKind::Dfine),
            (DFINE_ICON_DETECT_UINT8_FILENAME, DetectorKind::Dfine),
            (OMNIPARSER_FILENAME, DetectorKind::OmniParser),
            (OMNIPARSER_UINT8_FILENAME, DetectorKind::OmniParser),
        ] {
            let p = cache_dir.join(fname);
            if p.is_file()
                && let Some(sess) = cached_ort_session(&p)?
            {
                return Ok(Some((sess, kind, p)));
            }
        }
        Ok(None)
    }

    /// Run DBNet (`ocr_det.onnx`) to find text-line bounding boxes in image pixel space.
    ///
    /// Specializes dynamic-H/W DBNet sessions into a static-shape ORT session keyed by
    /// `(nh, nw)` via `cached_ort_session_for_hw` so repeated frames skip dynamic-shape kernel
    /// dispatch overhead.
    fn run_dbnet_det(
        det_path: &Path,
        det_base: &Arc<Mutex<Session>>,
        img: &image::RgbImage,
        auto_invert_dark: bool,
    ) -> VisionResult<Vec<Bounds>> {
        let (full_w, full_h) = img.dimensions();
        let gamma_lift = auto_invert_dark && should_gamma_lift_dark_mode(img);
        let (nw, nh) = compute_dbnet_resize_dims(full_w, full_h, None);
        let hw = (nh as usize) * (nw as usize);
        let det_sess = cached_ort_session_for_hw(det_path, det_base, nh, nw)?;

        let mut scratch = ScratchGuard::checkout();
        let scratch = &mut *scratch;
        resize_rgb_bilinear_into(
            &mut scratch.resizer,
            img,
            nw,
            nh,
            None,
            &mut scratch.rgb_buf,
        )?;
        pack_dbnet_bgr_nchw_f32(&scratch.rgb_buf, hw, gamma_lift, &mut scratch.tensor_buf);

        let mut session = det_sess
            .lock()
            .map_err(|_| VisionError::Execution("ONNX det session mutex poisoned".into()))?;
        let input_name = session.inputs()[0].name().to_string();
        let tensor = TensorRef::from_array_view((
            [1usize, 3, nh as usize, nw as usize],
            &scratch.tensor_buf[..3 * hw],
        ))
        .map_err(|e| VisionError::Execution(e.to_string()))?;
        let outputs = session
            .run(ort::inputs![input_name => tensor])
            .map_err(|e| VisionError::Execution(e.to_string()))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Execution(e.to_string()))?;
        if shape.len() != 4 {
            return Ok(Vec::new());
        }
        let map_h = shape[2] as usize;
        let map_w = shape[3] as usize;
        Ok(extract_dbnet_boxes(data, map_w, map_h, full_w, full_h))
    }

    /// Run batched PP-OCRv5 Korean/English recognition (`korean_rec.onnx`) across detected text boxes.
    ///
    /// Crops are sorted by resized width and bucketed by bounded width ratio (`<= 1.35x` or `<= 64px`)
    /// with canonical `0.0f32` zero-padding so PP-OCRv5 SVTR global attention never degrades on
    /// shorter crops inside mixed batches.
    fn run_ppocr_rec_batch(
        session: &mut Session,
        dict: &[String],
        img: &image::RgbImage,
        boxes: &[Bounds],
        min_confidence: Option<f64>,
    ) -> VisionResult<Vec<(Bounds, String, f64)>> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let (full_w, full_h) = img.dimensions();
        let rec_h: u32 = 48;

        struct PreparedCrop {
            orig_idx: usize,
            bounds: Bounds,
            rec_w: u32,
            /// Byte range inside `crop_arena` storing tightly-packed `rec_w * rec_h * 3` RGB bytes.
            buf_range: std::ops::Range<usize>,
        }

        let mut scratch = ScratchGuard::checkout();
        let scratch = &mut *scratch;
        let mut crop_arena: Vec<u8> = Vec::new();
        let mut prepared = Vec::with_capacity(boxes.len());
        for (orig_idx, bounds) in boxes.iter().enumerate() {
            let x1 = bounds.x.clamp(0, full_w.saturating_sub(1) as i32) as u32;
            let y1 = bounds.y.clamp(0, full_h.saturating_sub(1) as i32) as u32;
            let x2 = (bounds.x + bounds.width).clamp(0, full_w as i32) as u32;
            let y2 = (bounds.y + bounds.height).clamp(0, full_h as i32) as u32;
            if x2 <= x1 + 2 || y2 <= y1 + 2 {
                continue;
            }
            let crop_w = x2 - x1;
            let crop_h = y2 - y1;
            let rec_w: u32 = ((crop_w as f32 / crop_h as f32) * rec_h as f32)
                .ceil()
                .clamp(16.0, 1280.0) as u32;
            // Single-pass SIMD crop + bilinear resize directly from `&img` (zero intermediate crop copy).
            resize_rgb_bilinear_into(
                &mut scratch.resizer,
                img,
                rec_w,
                rec_h,
                Some((x1, y1, crop_w, crop_h)),
                &mut scratch.rgb_buf,
            )?;
            let start = crop_arena.len();
            crop_arena.extend_from_slice(&scratch.rgb_buf);
            let end = crop_arena.len();
            prepared.push(PreparedCrop {
                orig_idx,
                bounds: *bounds,
                rec_w,
                buf_range: start..end,
            });
        }

        if prepared.is_empty() {
            return Ok(Vec::new());
        }

        // Sort by width and partition by bounded width ratio so each batch has tight padding.
        prepared.sort_by_key(|p| p.rec_w);
        let widths: Vec<u32> = prepared.iter().map(|p| p.rec_w).collect();
        let batch_ranges = partition_rec_batches(&widths, 16, 1.35, 64);

        let input_name = session.inputs()[0].name().to_string();
        let mut results: Vec<(usize, Bounds, String, f64)> = Vec::with_capacity(prepared.len());

        for range in batch_ranges {
            let chunk = &prepared[range];
            let batch_size = chunk.len();
            let max_w = chunk
                .iter()
                .map(|c| c.rec_w)
                .max()
                .unwrap_or(16)
                .next_multiple_of(8) as usize;
            let h = rec_h as usize;
            let crop_slices: Vec<(&[u8], usize, usize)> = chunk
                .iter()
                .map(|c| (&crop_arena[c.buf_range.clone()], c.rec_w as usize, h))
                .collect();
            fill_rec_batch_tensor_slices_into(&crop_slices, h, max_w, &mut scratch.tensor_buf);
            let tensor_len = batch_size * 3 * h * max_w;

            let tensor = TensorRef::from_array_view((
                [batch_size, 3, h, max_w],
                &scratch.tensor_buf[..tensor_len],
            ))
            .map_err(|e| VisionError::Execution(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_name.as_str() => tensor])
                .map_err(|e| VisionError::Execution(e.to_string()))?;

            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            if shape.len() != 3 {
                continue;
            }
            let seq_len = shape[1] as usize;
            let num_classes = shape[2] as usize;
            if seq_len == 0 || num_classes == 0 {
                continue;
            }
            let stride_b = seq_len * num_classes;

            for (b_idx, item) in chunk.iter().enumerate() {
                let b_off = b_idx * stride_b;
                let valid_steps = ctc_valid_steps(item.rec_w, max_w, seq_len);
                let Some((trimmed, avg_conf)) = decode_ctc_sequence(
                    &data[b_off..b_off + stride_b],
                    seq_len,
                    num_classes,
                    valid_steps,
                    dict,
                ) else {
                    continue;
                };
                if !accept_rec_token_with_min_conf(&trimmed, avg_conf, min_confidence) {
                    continue;
                }
                results.push((
                    item.orig_idx,
                    item.bounds,
                    trimmed,
                    (avg_conf * 10.0).round() / 10.0,
                ));
            }
        }

        // Restore original reading order
        results.sort_by_key(|r| r.0);
        Ok(results.into_iter().map(|(_, b, t, c)| (b, t, c)).collect())
    }

    pub struct OnnxVisionEngine {
        cache_dir: PathBuf,
    }

    impl OnnxVisionEngine {
        pub fn new(cache_dir: Option<PathBuf>) -> Self {
            Self {
                cache_dir: cache_dir.unwrap_or_else(resolve_vision_cache_dir),
            }
        }

        fn detect_icons_with_session(
            session: &mut Session,
            img: &image::RgbImage,
            min_confidence: f32,
        ) -> VisionResult<Vec<(Bounds, f64)>> {
            let (full_w, full_h) = img.dimensions();
            let scale = 960.0f32 / (full_w.max(full_h) as f32);
            let nw = (((full_w as f32 * scale / 32.0).round() as u32) * 32).max(32);
            let nh = (((full_h as f32 * scale / 32.0).round() as u32) * 32).max(32);
            let gamma_lift = should_gamma_lift_dark_mode(img);
            let hw = (nh as usize) * (nw as usize);

            let mut scratch = ScratchGuard::checkout();
            let scratch = &mut *scratch;
            resize_rgb_bilinear_into(
                &mut scratch.resizer,
                img,
                nw,
                nh,
                None,
                &mut scratch.rgb_buf,
            )?;
            pack_rgb_nchw_f32(&scratch.rgb_buf, hw, gamma_lift, &mut scratch.tensor_buf);

            let input_name = session.inputs()[0].name().to_string();
            let tensor = TensorRef::from_array_view((
                [1usize, 3, nh as usize, nw as usize],
                &scratch.tensor_buf[..3 * hw],
            ))
            .map_err(|e| VisionError::Execution(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_name => tensor])
                .map_err(|e| VisionError::Execution(e.to_string()))?;

            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            if shape.len() != 3 || shape[1] < 5 {
                return Ok(Vec::new());
            }
            let n = shape[2] as usize;
            let sx = full_w as f32 / nw as f32;
            let sy = full_h as f32 / nh as f32;
            let mut boxes = Vec::new();
            let mut scores = Vec::new();
            for i in 0..n {
                let conf = data[4 * n + i];
                if conf < min_confidence {
                    continue;
                }
                let cx = data[i];
                let cy = data[n + i];
                let bw = data[2 * n + i];
                let bh = data[3 * n + i];
                let x1 = ((cx - bw * 0.5) * sx).clamp(0.0, full_w as f32);
                let y1 = ((cy - bh * 0.5) * sy).clamp(0.0, full_h as f32);
                let x2 = ((cx + bw * 0.5) * sx).clamp(0.0, full_w as f32);
                let y2 = ((cy + bh * 0.5) * sy).clamp(0.0, full_h as f32);
                boxes.push([x1, y1, x2, y2]);
                scores.push(conf);
            }
            let keep = nms_boxes_xyxy(&boxes, &scores, 0.42);
            let mut out = Vec::new();
            for k in keep {
                let [x1, y1, x2, y2] = boxes[k];
                let (ix1, iy1, ix2, iy2) = (
                    x1.round() as i32,
                    y1.round() as i32,
                    x2.round() as i32,
                    y2.round() as i32,
                );
                if ix2 > ix1 + 8 && iy2 > iy1 + 8 {
                    out.push((
                        Bounds {
                            x: ix1,
                            y: iy1,
                            width: ix2 - ix1,
                            height: iy2 - iy1,
                        },
                        ((f64::from(scores[k]) * 1000.0).round()) / 10.0,
                    ));
                }
            }
            Ok(out)
        }

        /// Run NMS-free UI detector (`AetherUI` 1-class / 10-role Omega, `D-FINE`, `RT-DETRv2`,
        /// or `CenterNet-UI`) on an RGB screenshot, returning `(Bounds, confidence_pct, role)`.
        ///
        /// Auto-detects native spatial size `S` (`640`, `768`, `896`, `960`) from `session.inputs()[0]`
        /// and 1-class vs 10-role semantic output from `logits [1, Q, C]`.
        pub fn detect_icons_with_dfine_roles(
            session: &mut Session,
            rgb: &image::RgbImage,
            min_conf_override: Option<f32>,
            is_aether_ui: bool,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            Self::detect_icons_with_dfine_roles_opts(
                session,
                rgb,
                min_conf_override,
                is_aether_ui,
                true,
            )
        }

        fn detect_icons_with_dfine_roles_opts(
            session: &mut Session,
            rgb: &image::RgbImage,
            min_conf_override: Option<f32>,
            is_aether_ui: bool,
            auto_invert_dark: bool,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            Self::detect_icons_with_dfine_roles_opts_raw(
                session,
                rgb,
                min_conf_override,
                is_aether_ui,
                auto_invert_dark,
                false,
                None,
            )
            .map(|(boxes, _)| boxes)
        }

        #[allow(clippy::type_complexity, clippy::too_many_arguments)]
        fn detect_icons_with_dfine_roles_opts_raw(
            session: &mut Session,
            rgb: &image::RgbImage,
            min_conf_override: Option<f32>,
            is_aether_ui: bool,
            auto_invert_dark: bool,
            capture_raw: bool,
            max_side_hint: Option<u32>,
        ) -> VisionResult<(Vec<(Bounds, f64, &'static str)>, Option<DetectorRawOutput>)> {
            let (orig_w, orig_h) = rgb.dimensions();
            let input_name = session.inputs()[0].name().to_string();
            let dynamic_max_side = max_side_hint.unwrap_or(768);
            let (input_h, input_w) = session.inputs()[0]
                .dtype()
                .tensor_shape()
                .map(|dims| resolve_onnx_input_hw_for_image(dims, orig_w, orig_h, dynamic_max_side))
                .unwrap_or_else(|| {
                    compute_dynamic_canvas(
                        orig_w,
                        orig_h,
                        dynamic_max_side,
                        AETHER_DYNAMIC_STRIDE,
                        AETHER_DYNAMIC_MIN_SIDE,
                    )
                });
            let is_centernet_ui = session.outputs().len() == 1
                && session.outputs()[0]
                    .dtype()
                    .tensor_shape()
                    .is_some_and(|dims| dims.len() == 4 && dims[1] == 5);

            let gamma_lut_opt = if auto_invert_dark {
                dark_mode_gamma_f32_lut_for_image(rgb)
            } else {
                None
            };

            let scale =
                (input_w as f32 / orig_w.max(1) as f32).min(input_h as f32 / orig_h.max(1) as f32);
            let new_w = ((orig_w as f32 * scale).round() as u32).clamp(1, input_w);
            let new_h = ((orig_h as f32 * scale).round() as u32).clamp(1, input_h);
            let pad_x = (input_w - new_w) / 2;
            let pad_y = (input_h - new_h) / 2;
            let scale_x = new_w as f32 / orig_w.max(1) as f32;
            let scale_y = new_h as f32 / orig_h.max(1) as f32;
            let hw = (input_h as usize) * (input_w as usize);

            let mut scratch = ScratchGuard::checkout();
            let scratch = &mut *scratch;
            resize_rgb_bilinear_into(
                &mut scratch.resizer,
                rgb,
                new_w,
                new_h,
                None,
                &mut scratch.rgb_buf,
            )?;
            let lut = gamma_lut_opt.as_ref().unwrap_or(&UNIT_F32_LUT);
            pack_letterbox_nchw_f32_with_lut(
                &scratch.rgb_buf,
                new_w as usize,
                new_h as usize,
                input_w as usize,
                input_h as usize,
                pad_x as usize,
                pad_y as usize,
                lut,
                &mut scratch.tensor_buf,
            );

            let tensor = TensorRef::from_array_view((
                [1usize, 3, input_h as usize, input_w as usize],
                &scratch.tensor_buf[..3 * hw],
            ))
            .map_err(|e| VisionError::Execution(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_name.as_str() => tensor])
                .map_err(|e| VisionError::Execution(e.to_string()))?;

            if is_centernet_ui || outputs.len() == 1 {
                let (h_shape, h_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| VisionError::Execution(e.to_string()))?;
                if h_shape.len() != 4 || h_shape[1] != 5 {
                    return Ok((Vec::new(), None));
                }
                let grid_h = h_shape[2] as usize;
                let grid_w = h_shape[3] as usize;
                let min_conf = min_conf_override.unwrap_or(0.35).max(0.35);
                let items: Vec<(Bounds, f64, &'static str)> = decode_centernet_ui_outputs(
                    h_data,
                    grid_h,
                    grid_w,
                    input_w.max(input_h) as f32,
                    pad_x as f32,
                    pad_y as f32,
                    scale,
                    orig_w,
                    orig_h,
                    min_conf,
                )
                .into_iter()
                .map(|(b, c)| (b, c, "button"))
                .collect();
                let raw_out = capture_raw.then(|| DetectorRawOutput {
                    conf_threshold: min_conf,
                    raw_tail_conf: DEFAULT_VISION_RAW_TAIL_CONF,
                    input_canvas: [input_w, input_h],
                    aether_boxes: items
                        .iter()
                        .take(DEFAULT_VISION_RAW_MAX_BOXES)
                        .map(|(b, c, role)| {
                            let conf = ((*c as f32) / 100.0).clamp(0.0, 1.0);
                            RawAetherBox {
                                bounds: *b,
                                confidence: conf,
                                role: (*role).to_string(),
                                role_confidence: conf,
                                role_probs: Vec::new(),
                            }
                        })
                        .collect(),
                });
                return Ok((items, raw_out));
            }

            let logits_val = outputs
                .get("logits")
                .or_else(|| outputs.get("pred_logits"))
                .or_else(|| (outputs.len() >= 2).then(|| &outputs[0]))
                .ok_or_else(|| {
                    VisionError::Execution("ONNX UI detector missing 'logits' output tensor".into())
                })?;
            let boxes_val = outputs
                .get("pred_boxes")
                .or_else(|| outputs.get("boxes"))
                .or_else(|| (outputs.len() >= 2).then(|| &outputs[1]))
                .ok_or_else(|| {
                    VisionError::Execution(
                        "ONNX UI detector missing 'pred_boxes' output tensor".into(),
                    )
                })?;
            let (l_shape, l_data) = logits_val
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            let (b_shape, b_data) = boxes_val
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            if l_shape.len() != 3 || b_shape.len() != 3 || b_shape[2] != 4 {
                return Ok((Vec::new(), None));
            }
            let num_queries = l_shape[1] as usize;
            let num_classes = l_shape[2] as usize;
            let min_conf = min_conf_override
                .unwrap_or_else(|| resolve_aether_ui_min_conf(num_classes, is_aether_ui));
            let decoded = decode_dfine_outputs_with_roles_xy(
                l_data,
                num_queries,
                num_classes,
                b_data,
                input_w as f32,
                input_h as f32,
                pad_x as f32,
                pad_y as f32,
                scale_x,
                scale_y,
                orig_w,
                orig_h,
                min_conf,
            );
            let raw_out = capture_raw.then(|| {
                let raw_tail_conf = DEFAULT_VISION_RAW_TAIL_CONF.min(min_conf);
                let aether_boxes = decode_dfine_raw_tail_xy(
                    l_data,
                    num_queries,
                    num_classes,
                    b_data,
                    input_w as f32,
                    input_h as f32,
                    pad_x as f32,
                    pad_y as f32,
                    scale_x,
                    scale_y,
                    orig_w,
                    orig_h,
                    raw_tail_conf,
                    DEFAULT_VISION_RAW_MAX_BOXES,
                );
                DetectorRawOutput {
                    conf_threshold: min_conf,
                    raw_tail_conf,
                    input_canvas: [input_w, input_h],
                    aether_boxes,
                }
            });
            Ok((decoded, raw_out))
        }

        /// Standalone pre-fusion AetherUI detector pass (zero OCR) for opt-in async dual capture.
        pub fn detect_ui_raw_only_rgb(
            &self,
            rgb: &image::RgbImage,
            prefer_semantic_roles: bool,
            auto_invert_dark: bool,
        ) -> VisionResult<Option<VisionRawSnapshot>> {
            let Some((base_sess, kind, model_path)) =
                resolve_detector_session_with_path(&self.cache_dir, prefer_semantic_roles)?
            else {
                return Ok(None);
            };
            let sess_arc = specialize_detector_session_for_rgb(base_sess, kind, &model_path, rgb)?;
            let meta = cached_detector_meta(&model_path, kind);
            let mut session = sess_arc
                .lock()
                .map_err(|_| VisionError::Execution("ONNX detector mutex poisoned".into()))?;
            let raw_opt = match kind {
                DetectorKind::AetherOmega | DetectorKind::AetherPrimary => {
                    Self::detect_icons_with_dfine_roles_opts_raw(
                        &mut session,
                        rgb,
                        None,
                        true,
                        auto_invert_dark,
                        true,
                        Some(meta.max_side_hint),
                    )?
                    .1
                }
                DetectorKind::Dfine => {
                    Self::detect_icons_with_dfine_roles_opts_raw(
                        &mut session,
                        rgb,
                        Some(DEFAULT_DFINE_CONF),
                        false,
                        auto_invert_dark,
                        true,
                        Some(meta.max_side_hint),
                    )?
                    .1
                }
                DetectorKind::OmniParser => {
                    let items = Self::detect_icons_with_session(&mut session, rgb, 0.07)?;
                    Some(DetectorRawOutput {
                        conf_threshold: 0.07,
                        raw_tail_conf: 0.07,
                        input_canvas: [640, 640],
                        aether_boxes: items
                            .into_iter()
                            .take(DEFAULT_VISION_RAW_MAX_BOXES)
                            .map(|(b, c)| {
                                let conf = ((c as f32) / 100.0).clamp(0.0, 1.0);
                                RawAetherBox {
                                    bounds: b,
                                    confidence: conf,
                                    role: "button".to_string(),
                                    role_confidence: conf,
                                    role_probs: Vec::new(),
                                }
                            })
                            .collect(),
                    })
                }
            };
            Ok(raw_opt.map(|r| VisionRawSnapshot {
                detector_model: Some(meta.model_name),
                detector_sha256_prefix: meta.sha256_prefix,
                conf_threshold: Some(r.conf_threshold),
                raw_tail_conf: Some(r.raw_tail_conf),
                input_canvas: Some(r.input_canvas),
                ocr_backend: "none".to_string(),
                aether_boxes: r.aether_boxes,
                ocr_boxes: Vec::new(),
            }))
        }

        /// Standalone `AetherUI` detection helper operating directly on an already-decoded
        /// [`image::RgbImage`] (zero PNG decode) with per-model session locking.
        pub fn detect_ui_boxes_with_options_rgb(
            &self,
            rgb: &image::RgbImage,
            min_conf_override: Option<f32>,
            prefer_semantic_roles: bool,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            let Some((base_sess, kind, model_path)) =
                resolve_detector_session_with_path(&self.cache_dir, prefer_semantic_roles)?
            else {
                return Ok(Vec::new());
            };
            let meta = cached_detector_meta(&model_path, kind);
            let sess_arc = specialize_detector_session_for_rgb(base_sess, kind, &model_path, rgb)?;
            let mut session = sess_arc
                .lock()
                .map_err(|_| VisionError::Execution("ONNX detector mutex poisoned".into()))?;
            match kind {
                DetectorKind::AetherOmega | DetectorKind::AetherPrimary => {
                    Self::detect_icons_with_dfine_roles_opts_raw(
                        &mut session,
                        rgb,
                        min_conf_override,
                        true,
                        true,
                        false,
                        Some(meta.max_side_hint),
                    )
                    .map(|(boxes, _)| boxes)
                }
                DetectorKind::Dfine => Self::detect_icons_with_dfine_roles_opts_raw(
                    &mut session,
                    rgb,
                    min_conf_override,
                    false,
                    true,
                    false,
                    Some(meta.max_side_hint),
                )
                .map(|(boxes, _)| boxes),
                DetectorKind::OmniParser => Ok(Self::detect_icons_with_session(
                    &mut session,
                    rgb,
                    min_conf_override.unwrap_or(0.07),
                )?
                .into_iter()
                .map(|(b, c)| (b, c, "button"))
                .collect()),
            }
        }

        /// Standalone `AetherUI` detection helper with explicit AX-semantic routing control
        /// (falls back seamlessly to `aether_ui_omega_detect.onnx` when only Omega is cached).
        pub fn detect_ui_boxes_with_options(
            &self,
            image_bytes: &[u8],
            min_conf_override: Option<f32>,
            prefer_semantic_roles: bool,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            let rgb = image::load_from_memory(image_bytes)?.to_rgb8();
            self.detect_ui_boxes_with_options_rgb(&rgb, min_conf_override, prefer_semantic_roles)
        }

        /// Standalone `AetherUI` detection helper (usable on both macOS and Linux) returning
        /// raw role-tagged boxes `(Bounds, confidence_pct, semantic_role)` from the cached
        /// `aether_ui_detect.onnx` / `aether_ui_omega_detect.onnx` / `dfine_icon_detect.onnx` model.
        pub fn detect_ui_boxes(
            &self,
            image_bytes: &[u8],
            min_conf_override: Option<f32>,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            self.detect_ui_boxes_with_options(image_bytes, min_conf_override, false)
        }

        /// Run PP-OCRv5 + AetherUI extraction directly on an already-decoded [`image::RgbImage`],
        /// running OCR and UI box detection in parallel on independent per-model session locks.
        pub fn extract_rgb(
            &self,
            rgb: &image::RgbImage,
            fallback_image_bytes: Option<&[u8]>,
            options: &OcrOptions,
        ) -> VisionResult<Vec<UiElement>> {
            self.extract_rgb_with_raw(rgb, fallback_image_bytes, options, false)
                .map(|(els, _)| els)
        }

        /// Same as [`Self::extract_rgb`], optionally returning the pre-fusion [`VisionRawSnapshot`]
        /// (low-conf tail boxes + raw OCR boxes + detector metadata) when `capture_raw` is `true`.
        pub fn extract_rgb_with_raw(
            &self,
            rgb: &image::RgbImage,
            fallback_image_bytes: Option<&[u8]>,
            options: &OcrOptions,
            capture_raw: bool,
        ) -> VisionResult<(Vec<UiElement>, Option<VisionRawSnapshot>)> {
            let (w, h) = rgb.dimensions();

            // Acquire per-model session handles without holding any global inference mutex.
            let detector_triple = if options.skip_icon_detector {
                None
            } else {
                resolve_detector_session_with_path(&self.cache_dir, options.prefer_semantic_roles)?
            };
            let has_detector = detector_triple.is_some();
            // Skip PaddleOCR completely when `options.skip_ocr` is requested and a local UI
            // detector is available (falling back cleanly to OCR if no detector is cached).
            let skip_ocr_effective = options.skip_ocr && has_detector;
            let det_path = self.cache_dir.join(OCR_DET_FILENAME);
            let (det_sess, rec_sess, dict) = if skip_ocr_effective {
                (None, None, Arc::new(Vec::new()))
            } else {
                (
                    cached_ort_session(&det_path)?,
                    cached_ort_session(&self.cache_dir.join(KOREAN_REC_FILENAME))?,
                    cached_dict(&self.cache_dir),
                )
            };
            let ocr_backend_label = if skip_ocr_effective {
                "skipped"
            } else if det_sess.is_some() && rec_sess.is_some() && !dict.is_empty() {
                "ppocr-v5-onnx"
            } else {
                "tesseract"
            };

            let run_ocr = || -> VisionResult<Vec<(Bounds, String, f64)>> {
                if let (Some(det_arc), Some(rec_arc)) = (det_sess, rec_sess)
                    && !dict.is_empty()
                {
                    let boxes = run_dbnet_det(&det_path, &det_arc, rgb, options.auto_invert_dark)?;
                    let mut rec = rec_arc.lock().map_err(|_| {
                        VisionError::Execution("ONNX rec session mutex poisoned".into())
                    })?;
                    run_ppocr_rec_batch(&mut rec, &dict, rgb, &boxes, options.min_confidence)
                } else {
                    tracing::warn!(
                        "ONNX OCR models incomplete in '{}' (need {}, {}, {}); falling back to Tesseract for text",
                        self.cache_dir.display(),
                        OCR_DET_FILENAME,
                        KOREAN_REC_FILENAME,
                        KOREAN_DICT_FILENAME
                    );
                    let owned_png;
                    let bytes_for_tess: &[u8] = if let Some(b) = fallback_image_bytes {
                        b
                    } else {
                        let mut cur = std::io::Cursor::new(Vec::new());
                        rgb.write_to(&mut cur, image::ImageFormat::Png)?;
                        owned_png = cur.into_inner();
                        &owned_png
                    };
                    let text_els = TesseractEngine::default().extract(
                        bytes_for_tess,
                        &OcrOptions {
                            offset_x: 0,
                            offset_y: 0,
                            ..options.clone()
                        },
                    )?;
                    Ok(text_els
                        .into_iter()
                        .map(|e| (e.bounds, e.label, e.confidence.unwrap_or(80.0)))
                        .collect())
                }
            };

            type DetRunOut = (
                Vec<(Bounds, f64, &'static str)>,
                &'static str,
                Option<(DetectorMeta, DetectorRawOutput)>,
            );
            let run_detector = || -> DetRunOut {
                let Some((base_sess, kind, model_path)) = detector_triple else {
                    return (Vec::new(), "omniparser", None);
                };
                let meta = cached_detector_meta(&model_path, kind);
                let max_side_hint = Some(meta.max_side_hint);
                let meta_opt = capture_raw.then_some(meta);
                let sess_arc =
                    match specialize_detector_session_for_rgb(base_sess, kind, &model_path, rgb) {
                        Ok(s) => s,
                        Err(err) => {
                            tracing::warn!("ONNX static-shape specialization failed ({err})");
                            return (Vec::new(), "omniparser", None);
                        }
                    };
                let Ok(mut session) = sess_arc.lock() else {
                    tracing::warn!("ONNX detector session mutex poisoned");
                    return (Vec::new(), "omniparser", None);
                };
                match kind {
                    DetectorKind::AetherOmega => {
                        match Self::detect_icons_with_dfine_roles_opts_raw(
                            &mut session,
                            rgb,
                            None,
                            true,
                            options.auto_invert_dark,
                            capture_raw,
                            max_side_hint,
                        ) {
                            Ok((items, raw_out)) => {
                                (items, "aether-ui-omega", meta_opt.zip(raw_out))
                            }
                            Err(err) => (
                                preserve_ocr_on_icon_detector_error_with_roles(
                                    "aether-ui-omega-onnx",
                                    Err(err),
                                ),
                                "aether-ui-omega",
                                None,
                            ),
                        }
                    }
                    DetectorKind::AetherPrimary => {
                        match Self::detect_icons_with_dfine_roles_opts_raw(
                            &mut session,
                            rgb,
                            None,
                            true,
                            options.auto_invert_dark,
                            capture_raw,
                            max_side_hint,
                        ) {
                            Ok((items, raw_out)) => (items, "aether-ui", meta_opt.zip(raw_out)),
                            Err(err) => (
                                preserve_ocr_on_icon_detector_error_with_roles(
                                    "aether-ui-onnx",
                                    Err(err),
                                ),
                                "aether-ui",
                                None,
                            ),
                        }
                    }
                    DetectorKind::Dfine => match Self::detect_icons_with_dfine_roles_opts_raw(
                        &mut session,
                        rgb,
                        Some(DEFAULT_DFINE_CONF),
                        false,
                        options.auto_invert_dark,
                        capture_raw,
                        max_side_hint,
                    ) {
                        Ok((items, raw_out)) => (items, "dfine", meta_opt.zip(raw_out)),
                        Err(err) => (
                            preserve_ocr_on_icon_detector_error_with_roles(
                                "dfine-n-onnx",
                                Err(err),
                            ),
                            "dfine",
                            None,
                        ),
                    },
                    DetectorKind::OmniParser => {
                        let items: Vec<(Bounds, f64, &'static str)> =
                            preserve_ocr_on_icon_detector_error(
                                "omniparser-yolov8-onnx",
                                Self::detect_icons_with_session(&mut session, rgb, 0.07),
                            )
                            .into_iter()
                            .map(|(b, c)| (b, c, "button"))
                            .collect();
                        let raw_pair = meta_opt.map(|m| {
                            let boxes = items
                                .iter()
                                .take(DEFAULT_VISION_RAW_MAX_BOXES)
                                .map(|(b, c, role)| {
                                    let conf = ((*c as f32) / 100.0).clamp(0.0, 1.0);
                                    RawAetherBox {
                                        bounds: *b,
                                        confidence: conf,
                                        role: (*role).to_string(),
                                        role_confidence: conf,
                                        role_probs: Vec::new(),
                                    }
                                })
                                .collect();
                            (
                                m,
                                DetectorRawOutput {
                                    conf_threshold: 0.07,
                                    raw_tail_conf: 0.07,
                                    input_canvas: [640, 640],
                                    aether_boxes: boxes,
                                },
                            )
                        });
                        (items, "omniparser", raw_pair)
                    }
                }
            };

            // Run detector-only directly when OCR is skipped (`skip_ocr_effective`), OCR-only when
            // icon detection is skipped, or both in parallel on separate per-model session locks.
            let (text_items_res, (icon_items, icon_source, det_raw_pair)) = if skip_ocr_effective {
                (Ok(Vec::new()), run_detector())
            } else if !has_detector {
                (run_ocr(), (Vec::new(), "ocr_only", None))
            } else {
                std::thread::scope(|s| {
                    let det_handle = s.spawn(run_detector);
                    let ocr_res = run_ocr();
                    let det_res = det_handle.join().unwrap_or_else(|_| {
                        tracing::warn!("ONNX detector thread panicked; preserving OCR elements");
                        (Vec::new(), "omniparser", None)
                    });
                    (ocr_res, det_res)
                })
            };
            let text_items = text_items_res?;

            let is_cropped = options.offset_x != 0 || options.offset_y != 0;
            let raw_snapshot = capture_raw.then(|| {
                let (
                    detector_model,
                    detector_sha256_prefix,
                    conf_threshold,
                    raw_tail_conf,
                    input_canvas,
                    mut aether_boxes,
                ) = if let Some((meta, raw_out)) = det_raw_pair {
                    (
                        Some(meta.model_name),
                        meta.sha256_prefix,
                        Some(raw_out.conf_threshold),
                        Some(raw_out.raw_tail_conf),
                        Some(raw_out.input_canvas),
                        raw_out.aether_boxes,
                    )
                } else {
                    (None, None, None, None, None, Vec::new())
                };
                let mut ocr_boxes: Vec<RawOcrBox> = text_items
                    .iter()
                    .map(|(b, lbl, conf)| RawOcrBox {
                        bounds: *b,
                        label: lbl.clone(),
                        confidence: (((*conf as f32) / 100.0).clamp(0.0, 1.0) * 10_000.0).round()
                            / 10_000.0,
                    })
                    .collect();
                if is_cropped {
                    for b in &mut aether_boxes {
                        b.bounds.x += options.offset_x;
                        b.bounds.y += options.offset_y;
                    }
                    for b in &mut ocr_boxes {
                        b.bounds.x += options.offset_x;
                        b.bounds.y += options.offset_y;
                    }
                }
                VisionRawSnapshot {
                    detector_model,
                    detector_sha256_prefix,
                    conf_threshold,
                    raw_tail_conf,
                    input_canvas,
                    ocr_backend: ocr_backend_label.to_string(),
                    aether_boxes,
                    ocr_boxes,
                }
            });

            let mut fused = fuse_text_and_icons_with_roles(
                &text_items,
                &icon_items,
                w as i32,
                h as i32,
                is_cropped,
                icon_source,
            );
            annotate_switch_states(&mut fused, rgb);
            let out_els = if is_cropped {
                fused
                    .into_iter()
                    .map(|el| el.with_offset(options.offset_x, options.offset_y))
                    .collect()
            } else {
                fused
            };
            Ok((out_els, raw_snapshot))
        }
    }

    impl OcrEngine for OnnxVisionEngine {
        fn name(&self) -> &'static str {
            "onnx-vision"
        }

        fn is_available(&self) -> bool {
            if shared_ort_env().is_err() {
                return false;
            }
            let info = detect_vision_info(Some(&self.cache_dir));
            info.omniparser_cached
                || (info.korean_rec_cached && self.cache_dir.join(OCR_DET_FILENAME).is_file())
        }

        fn available_languages(&self) -> Vec<String> {
            vec!["kor".into(), "eng".into()]
        }

        fn extract(
            &self,
            image_bytes: &[u8],
            options: &OcrOptions,
        ) -> VisionResult<Vec<UiElement>> {
            let rgb = image::load_from_memory(image_bytes)?.to_rgb8();
            self.extract_rgb(&rgb, Some(image_bytes), options)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_suppresses_overlapping_lower_score_box() {
        let boxes = [
            [10.0, 10.0, 100.0, 100.0],
            [12.0, 12.0, 98.0, 98.0],
            [200.0, 200.0, 260.0, 260.0],
        ];
        let scores = [0.6, 0.9, 0.8];
        let kept = nms_boxes_xyxy(&boxes, &scores, 0.42);
        assert_eq!(kept, vec![1, 2]);
    }

    #[test]
    fn fuses_text_pill_and_pure_icon_elements() {
        let texts = vec![(
            Bounds {
                x: 40,
                y: 400,
                width: 120,
                height: 32,
            },
            "Confirm".into(),
            94.0,
        )];
        let icons = vec![
            (
                Bounds {
                    x: 28,
                    y: 390,
                    width: 144,
                    height: 52,
                },
                82.0,
            ), // wraps Confirm -> upgrades to button
            (
                Bounds {
                    x: 320,
                    y: 120,
                    width: 44,
                    height: 44,
                },
                65.0,
            ), // pure chrome icon
        ];
        let fused = fuse_text_and_icons(&texts, &icons, 1179, 2556, false);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].ref_id, "@e1");
        assert_eq!(fused[0].label, "ICON");
        assert_eq!(fused[0].role, "button");
        assert_eq!(fused[1].ref_id, "@e2");
        assert_eq!(fused[1].label, "Confirm");
        assert_eq!(fused[1].role, "button");
    }

    #[test]
    fn discovers_populated_model_cache_and_inspects_artifacts() {
        let empty_dir = tempfile::tempdir().unwrap();
        let populated_dir = tempfile::tempdir().unwrap();
        std::fs::write(populated_dir.path().join(OMNIPARSER_FILENAME), b"onnx").unwrap();

        let candidates = vec![
            empty_dir.path().to_path_buf(),
            populated_dir.path().to_path_buf(),
        ];
        let discovered = discover_vision_cache_dir_from(&candidates);
        assert_eq!(discovered, populated_dir.path());

        let inspection = inspect_model_cache(Some(populated_dir.path()));
        assert!(inspection.present_files.is_empty());
        assert_eq!(
            inspection.missing_files,
            vec![OCR_DET_FILENAME, KOREAN_REC_FILENAME, KOREAN_DICT_FILENAME]
        );
        assert_eq!(inspection.ready_for_onnx, cfg!(feature = "onnx"));

        let info = detect_vision_info(Some(populated_dir.path()));
        assert!(info.omniparser_cached);
        assert!(!info.korean_rec_cached);
        assert!(!info.models_cached);
        assert_eq!(info.icon_detector_available, ort_runtime_available());
    }

    #[test]
    fn a_stand_in_file_does_not_match_the_pinned_digest() {
        let dir = tempfile::tempdir().unwrap();
        let artifact = &OCR_ARTIFACTS[0];
        let dest = dir.path().join(artifact.filename);
        std::fs::write(&dest, b"not the published model").unwrap();
        assert_ne!(sha256_file(&dest).unwrap(), artifact.sha256);
        assert_eq!(OCR_ARTIFACTS.len(), 3);
        assert!(
            OCR_ARTIFACTS
                .iter()
                .any(|a| a.filename == KOREAN_DICT_FILENAME)
        );
    }

    #[test]
    fn detect_vision_info_recognizes_uint8_omniparser() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OMNIPARSER_UINT8_FILENAME), b"uint8-onnx").unwrap();

        let empty = tempfile::tempdir().unwrap();
        let discovered =
            discover_vision_cache_dir_from(&[empty.path().to_path_buf(), dir.path().to_path_buf()]);
        assert_eq!(discovered, dir.path());

        let info = detect_vision_info(Some(dir.path()));
        assert!(info.omniparser_cached);
        assert_eq!(
            info.icon_detector.as_deref(),
            if ort_runtime_available() {
                Some("omniparser-yolov8-onnx")
            } else {
                None
            }
        );

        let inspection = inspect_model_cache(Some(dir.path()));
        assert_eq!(inspection.ready_for_onnx, cfg!(feature = "onnx"));
    }

    #[test]
    fn dark_mode_gamma_lift_activates_only_below_luma_85() {
        let mut dark = image::RgbImage::from_pixel(32, 32, image::Rgb([16, 16, 16]));
        dark.put_pixel(10, 10, image::Rgb([100, 100, 100]));
        assert!(compute_subsampled_mean_luma(&dark) < 85.0);
        let lifted = maybe_gamma_lift_dark_mode(&dark).expect("dark image should be gamma-lifted");
        let px = lifted.get_pixel(10, 10);
        assert!(px[0] > 140 && px[0] < 155, "expected ~146, got {}", px[0]);

        let light = image::RgbImage::from_pixel(32, 32, image::Rgb([235, 235, 235]));
        assert!(compute_subsampled_mean_luma(&light) >= 85.0);
        assert!(maybe_gamma_lift_dark_mode(&light).is_none());
    }

    #[test]
    fn fuse_keeps_low_conf_body_icon_row_and_drops_isolated_low_conf_icon() {
        let texts = vec![(
            Bounds {
                x: 260,
                y: 1205,
                width: 48,
                height: 30,
            },
            "1.2K".into(),
            92.0,
        )];
        let icons = vec![
            // Row of 2 icon-sized boxes + 1 short count "1.2K" within +-18px center-y at y~1220
            (
                Bounds {
                    x: 100,
                    y: 1200,
                    width: 44,
                    height: 44,
                },
                12.0,
            ),
            (
                Bounds {
                    x: 200,
                    y: 1204,
                    width: 44,
                    height: 44,
                },
                11.5,
            ),
            // Isolated low-conf icon in body band -> dropped
            (
                Bounds {
                    x: 100,
                    y: 1500,
                    width: 44,
                    height: 44,
                },
                18.0,
            ),
            // Isolated icon >= 26% in body band -> kept
            (
                Bounds {
                    x: 100,
                    y: 1700,
                    width: 44,
                    height: 44,
                },
                28.0,
            ),
        ];
        let fused = fuse_text_and_icons(&texts, &icons, 1179, 2556, false);
        let icon_ys: Vec<i32> = fused
            .iter()
            .filter(|el| el.label == "ICON")
            .map(|el| el.bounds.y)
            .collect();
        assert_eq!(icon_ys, vec![1200, 1204, 1700]);
    }

    #[test]
    fn fuse_keeps_square_icon_separate_from_short_numeric_counter() {
        let texts = vec![
            (
                Bounds {
                    x: 120,
                    y: 1006,
                    width: 42,
                    height: 28,
                },
                "42".into(),
                95.0,
            ),
            (
                Bounds {
                    x: 320,
                    y: 1006,
                    width: 52,
                    height: 28,
                },
                "3.5만".into(),
                94.0,
            ),
        ];
        let icons = vec![
            // Overlaps "42" but is a pure square icon -> must NOT be absorbed
            (
                Bounds {
                    x: 104,
                    y: 1000,
                    width: 40,
                    height: 40,
                },
                45.0,
            ),
            // Overlaps "3.5만" and is a pure square icon -> must NOT be absorbed
            (
                Bounds {
                    x: 304,
                    y: 1000,
                    width: 40,
                    height: 40,
                },
                45.0,
            ),
        ];
        let fused = fuse_text_and_icons(&texts, &icons, 1179, 2556, false);
        assert_eq!(fused.len(), 4);
        assert_eq!(fused.iter().filter(|e| e.label == "ICON").count(), 2);
        assert!(fused.iter().any(|e| e.label == "42" && e.role == "text"));
        assert!(fused.iter().any(|e| e.label == "3.5만" && e.role == "text"));
    }

    #[test]
    fn bogus_re_filters_unicode_arrows_and_checks_at_low_conf() {
        let texts = vec![
            (
                Bounds {
                    x: 100,
                    y: 500,
                    width: 30,
                    height: 30,
                },
                "→".into(),
                60.0,
            ),
            (
                Bounds {
                    x: 150,
                    y: 500,
                    width: 30,
                    height: 30,
                },
                "✓".into(),
                65.0,
            ),
            (
                Bounds {
                    x: 200,
                    y: 500,
                    width: 30,
                    height: 30,
                },
                "×".into(),
                82.0,
            ),
        ];
        let fused = fuse_text_and_icons(&texts, &[], 1179, 2556, false);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].label, "×");
    }

    #[test]
    fn dbnet_splits_wide_horizontal_chips_and_respects_thresh_038() {
        let map_w = 64usize;
        let map_h = 16usize;
        let mut data = vec![0.0f32; map_w * map_h];

        // Two chips (x=2..=22 and x=25..=48, y=4..=10) joined by a 2-col bridge of 0.40
        // (above 0.38 component thresh, below 0.45 valley split thresh; bw/bh = 47/7 > 4.0).
        for y in 4..=10 {
            for x in 2..=22 {
                data[y * map_w + x] = 0.85;
            }
            for x in 23..=24 {
                data[y * map_w + x] = 0.40;
            }
            for x in 25..=48 {
                data[y * map_w + x] = 0.85;
            }
        }
        // Weak noise blob below 0.38 should be ignored.
        for y in 12..=15 {
            for x in 2..=10 {
                data[y * map_w + x] = 0.35;
            }
        }

        let boxes = extract_dbnet_boxes(&data, map_w, map_h, 640, 160);
        assert_eq!(
            boxes.len(),
            2,
            "expected wide chip row to split into 2 boxes: {boxes:?}"
        );
        assert!(boxes[0].x < boxes[1].x);
    }

    #[test]
    fn ctc_valid_steps_and_short_non_hangul_filter() {
        assert_eq!(ctc_valid_steps(48, 192, 48), 12);
        assert_eq!(ctc_valid_steps(192, 192, 48), 48);
        assert!(!accept_rec_token("ab", 68.0));
        assert!(accept_rec_token("ab", 72.0));
        assert!(accept_rec_token("홈", 55.0));
        assert!(accept_rec_token("hello", 55.0));
        assert!(!accept_rec_token("hello", 44.0));
    }

    #[test]
    fn gpu_ep_cascade_defaults_and_per_model_disable_scoping() {
        assert_eq!(
            execution_provider_cascade(None),
            vec!["coreml", "cuda", "directml", "webgpu", "cpu"]
        );
        assert_eq!(execution_provider_cascade(Some("")), DEFAULT_EP_CASCADE);
        assert_eq!(
            execution_provider_cascade(Some("bogus")),
            DEFAULT_EP_CASCADE
        );
        assert_eq!(
            execution_provider_cascade(Some("DML, cuda,cuda coreml,onednn")),
            vec!["directml", "cuda", "coreml", "dnnl", "cpu"]
        );
        assert_eq!(execution_provider_cascade(Some("cpu")), vec!["cpu"]);
        assert_eq!(
            execution_provider_cascade(Some("cpu,coreml")),
            vec!["coreml", "cpu"]
        );
        assert_eq!(normalize_ep_name("CoreMLExecutionProvider"), Some("coreml"));
        assert_eq!(normalize_ep_name("CUDAExecutionProvider"), Some("cuda"));
        assert_eq!(normalize_ep_name("WebGPU"), Some("webgpu"));
        assert_eq!(normalize_ep_name("oneDNN"), Some("dnnl"));
        assert_eq!(normalize_ep_name("tensorrt"), None);

        let mut state = EpState::new();
        let model_a = PathBuf::from("/models/aether_ui_detect.onnx");
        let model_b = PathBuf::from("/models/ocr_det.onnx");
        state.disable_ep(&model_a, "coreml");
        assert!(state.is_ep_disabled(&model_a, "coreml"));
        assert!(!state.is_ep_disabled(&model_a, "cuda"));
        assert!(!state.is_ep_disabled(&model_b, "coreml"));

        assert!(DEFAULT_EP_CASCADE.contains(&active_execution_provider()));
    }

    #[test]
    fn decode_dfine_outputs_inverts_letterbox_and_filters_confidence() {
        // 1200x2400 image letterboxed into 960x960: scale=0.4, new_w=480, new_h=960, pad_x=240, pad_y=0
        // Query 0: high confidence (+2.0 -> sigmoid ~0.8808), centered in letterbox (cx=0.5, cy=0.5, w=0.1, h=0.05)
        // Query 1: low confidence (-2.0 -> sigmoid ~0.1192) -> dropped
        let logits = [2.0f32, -2.0f32];
        let pred_boxes = [
            0.5, 0.5, 0.1, 0.05, // query 0
            0.5, 0.5, 0.1, 0.05, // query 1
        ];
        let dets = decode_dfine_outputs(
            &logits,
            2,
            1,
            &pred_boxes,
            960.0,
            240.0,
            0.0,
            0.4,
            1200,
            2400,
            0.25,
        );
        assert_eq!(dets.len(), 1);
        let (b, conf) = &dets[0];
        assert!(*conf > 87.0 && *conf < 89.0);
        // cx in letterbox = 480 -> (480 - 240)/0.4 = 600; bw = 96/0.4 = 240 -> x=480, w=240
        assert_eq!(b.x, 480);
        assert_eq!(b.width, 240);
        assert_eq!(b.height, 120);
    }

    #[test]
    fn decode_dfine_outputs_with_roles_maps_10_class_semantic_roles() {
        let mut logits = vec![-4.0f32; 20];
        logits[3] = 3.0; // query 0 -> class 3 ("search_field")
        logits[10 + 4] = 2.5; // query 1 -> class 4 ("switch")
        let pred_boxes = [0.5, 0.2, 0.6, 0.08, 0.8, 0.5, 0.1, 0.06];
        let dets = super::decode_dfine_outputs_with_roles(
            &logits,
            2,
            10,
            &pred_boxes,
            768.0,
            0.0,
            0.0,
            1.0,
            768,
            768,
            0.25,
        );
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].2, "search_field");
        assert_eq!(dets[1].2, "switch");
    }

    #[test]
    fn resolve_onnx_input_size_reads_static_dims_and_falls_back_on_dynamic() {
        assert_eq!(resolve_onnx_input_size(&[1, 3, 640, 640], 960), 640);
        assert_eq!(resolve_onnx_input_size(&[1, 3, 768, 768], 960), 768);
        assert_eq!(resolve_onnx_input_size(&[1, 3, 960, 960], 960), 960);
        assert_eq!(resolve_onnx_input_size(&[1, 3, -1, -1], 960), 960);
        assert_eq!(resolve_onnx_input_size(&[1, 3], 960), 960);
    }

    #[test]
    fn decode_centernet_ui_outputs_suppresses_non_max_and_inverts_letterbox() {
        // 4x4 grid over 768x768 letterbox (stride=192) for a 768x768 image (scale=1, pad=0).
        // Cell (y=1, x=2): strong peak (+3.0 -> sigmoid ~0.9526), w=0.25 (192px), h=0.125 (96px), ox=0.5, oy=0.5
        // Cell (y=1, x=1): adjacent weaker cell (+2.0) -> must be suppressed by 3x3 maxpool!
        // Cell (y=3, x=0): distant weaker cell (+1.0 -> sigmoid ~0.7311), w=0.1, h=0.1 -> kept!
        let gh = 4usize;
        let gw = 4usize;
        let plane = gh * gw;
        let mut buf = vec![-10.0f32; 5 * plane];

        let set_cell =
            |buf: &mut [f32], y: usize, x: usize, logit: f32, w: f32, h: f32, ox: f32, oy: f32| {
                let idx = y * gw + x;
                buf[idx] = logit;
                buf[plane + idx] = w;
                buf[2 * plane + idx] = h;
                buf[3 * plane + idx] = ox;
                buf[4 * plane + idx] = oy;
            };
        set_cell(&mut buf, 1, 2, 3.0, 0.25, 0.125, 0.5, 0.5);
        set_cell(&mut buf, 1, 1, 2.0, 0.25, 0.125, 0.5, 0.5);
        set_cell(&mut buf, 3, 0, 1.0, 0.1, 0.1, 0.5, 0.5);

        let dets = decode_centernet_ui_outputs(&buf, gh, gw, 768.0, 0.0, 0.0, 1.0, 768, 768, 0.35);
        assert_eq!(dets.len(), 2, "adjacent non-max cell should be suppressed");
        let peak = dets
            .iter()
            .find(|(_, conf)| *conf > 94.0)
            .expect("strong peak present");
        // cx = (2 + 0.5) * 192 = 480, cy = (1 + 0.5) * 192 = 288; bw = 192, bh = 96 -> x=384, y=240
        assert_eq!(peak.0.x, 384);
        assert_eq!(peak.0.y, 240);
        assert_eq!(peak.0.width, 192);
        assert_eq!(peak.0.height, 96);
    }

    fn spawn_local_model_server(
        files: std::collections::HashMap<String, Vec<u8>>,
        expected_requests: usize,
    ) -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            for _ in 0..expected_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let Ok(n) = stream.read(&mut buf) else {
                    continue;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let key = path.trim_start_matches('/');
                if let Some(body) = files.get(key) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let body = b"missing";
                    let hdr = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                }
                let _ = stream.flush();
            }
        });
        (addr, handle)
    }

    #[test]
    fn download_vision_models_fetches_verifies_sha256_and_skips_cached() {
        use std::collections::HashMap;
        let files = HashMap::from([
            (OCR_DET_FILENAME.to_owned(), b"det-onnx-bytes".to_vec()),
            (KOREAN_REC_FILENAME.to_owned(), b"rec-onnx-bytes".to_vec()),
            (KOREAN_DICT_FILENAME.to_owned(), b"a\nb\nc\n".to_vec()),
        ]);
        let hashes: HashMap<String, String> = files
            .iter()
            .map(|(k, v)| (k.clone(), vision_sha256_hex(v)))
            .collect();

        let (addr, server) = spawn_local_model_server(files, 3);
        let base_url = format!("http://{addr}");
        let tmp = tempfile::tempdir().unwrap();

        let first = download_vision_models(Some(tmp.path()), Some(&base_url), Some(&hashes))
            .expect("first download should succeed");
        server.join().unwrap();
        assert_eq!(first.len(), 3);
        assert!(first.iter().all(|o| !o.skipped_existing));
        assert!(first.iter().all(|o| o.path.is_file()));
        assert!(!tmp.path().join(OMNIPARSER_FILENAME).exists());

        // Second call verifies cached SHA-256 and skips all HTTP fetches.
        let second = download_vision_models(Some(tmp.path()), Some(&base_url), Some(&hashes))
            .expect("cached run should succeed without server");
        assert_eq!(second.len(), 3);
        assert!(second.iter().all(|o| o.skipped_existing));
    }

    #[test]
    fn download_vision_models_rejects_sha256_mismatch_and_404() {
        use std::collections::HashMap;
        let files = HashMap::from([(OCR_DET_FILENAME.to_owned(), b"corrupt-bytes".to_vec())]);
        let bad_hashes = HashMap::from([(OCR_DET_FILENAME.to_owned(), "0".repeat(64))]);
        let (addr, server) = spawn_local_model_server(files, 2);
        let base_url = format!("http://{addr}");
        let tmp = tempfile::tempdir().unwrap();

        let err = download_vision_models(Some(tmp.path()), Some(&base_url), Some(&bad_hashes))
            .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(!tmp.path().join(OCR_DET_FILENAME).exists());

        // Missing second file returns HTTP 404 cleanly.
        let ok_first = HashMap::from([(
            OCR_DET_FILENAME.to_owned(),
            vision_sha256_hex(b"corrupt-bytes"),
        )]);
        std::fs::write(tmp.path().join(OCR_DET_FILENAME), b"corrupt-bytes").unwrap();
        let err_404 =
            download_vision_models(Some(tmp.path()), Some(&base_url), Some(&ok_first)).unwrap_err();
        assert!(err_404.to_string().contains("HTTP 404"));
        server.join().unwrap();
    }

    #[test]
    fn default_vision_model_specs_pin_immutable_commits_and_sha256() {
        let specs = default_vision_model_specs(None, None);
        assert_eq!(specs.len(), 3);
        assert!(
            !specs
                .iter()
                .any(|s| s.filename == OMNIPARSER_FILENAME
                    || s.filename == OMNIPARSER_UINT8_FILENAME),
            "incompatible public OmniParser must not be in default_vision_model_specs"
        );
        for spec in &specs {
            if std::env::var(VISION_MODEL_BASE_URL_ENV)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .is_none()
            {
                assert!(
                    spec.url.starts_with("https://huggingface.co/"),
                    "expected live HuggingFace URL, got {}",
                    spec.url
                );
                assert!(
                    !spec.url.contains("/resolve/main/"),
                    "URL must be commit-pinned, not floating main: {}",
                    spec.url
                );
                let sha = spec
                    .expected_sha256
                    .as_deref()
                    .expect("default spec must carry SHA-256 pin");
                assert_eq!(sha.len(), 64);
                assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
            }
        }
    }

    fn sha256_hash_count_for(path: &Path) -> usize {
        let counts = TEST_SHA256_HASH_COUNTS.get_or_init(|| Mutex::new(HashMap::new()));
        let guard = counts.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(path).copied().unwrap_or(0)
    }

    #[test]
    fn unified_specs_and_ocr_artifacts_have_zero_disagreement() {
        let specs = default_vision_model_specs(None, None);
        assert_eq!(specs.len(), OCR_ARTIFACTS.len());
        assert_eq!(specs.len(), 3);
        for (spec, artifact) in specs.iter().zip(OCR_ARTIFACTS.iter()) {
            assert_eq!(spec.filename, artifact.filename);
            assert_eq!(spec.expected_sha256.as_deref(), Some(artifact.sha256));
            if std::env::var(VISION_MODEL_BASE_URL_ENV)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .is_none()
            {
                assert_eq!(spec.url, artifact.url);
            }
            assert!(
                !artifact.url.contains("/resolve/main/"),
                "OCR_ARTIFACTS URL must be commit-pinned: {}",
                artifact.url
            );
            assert_eq!(artifact.sha256.len(), 64);
        }
        // Verify legacy Rheechan det.onnx hash is accepted as a cached alt without thrashing.
        assert!(cached_digest_matches(
            OCR_DET_FILENAME,
            PINNED_OCR_DET_SHA256,
            "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"
        ));
    }

    #[test]
    fn detect_vision_info_available_true_with_ocr_only_cache() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OCR_DET_FILENAME), b"det").unwrap();
        std::fs::write(dir.path().join(KOREAN_REC_FILENAME), b"rec").unwrap();
        std::fs::write(dir.path().join(KOREAN_DICT_FILENAME), b"dict\n").unwrap();

        // Non-macOS with ONNX feature enabled, ORT runtime available, and OCR-only cache:
        let linux_onnx = detect_vision_info_for_runtime(dir.path(), true, true, false);
        assert!(linux_onnx.available);
        assert!(linux_onnx.ocr_available);
        assert!(!linux_onnx.icon_detector_available);
        assert!(linux_onnx.ort_runtime_available);
        assert!(linux_onnx.models_cached);
        assert!(!linux_onnx.omniparser_cached);
        assert!(linux_onnx.korean_rec_cached);
        assert_eq!(linux_onnx.ocr_engine.as_deref(), Some("ort-rapidocr"));
        assert_eq!(linux_onnx.icon_detector, None);

        // Non-macOS with ONNX feature enabled + models cached, but ORT runtime dylib MISSING:
        // must honestly report available == false (prevents false-positive doctor/capabilities).
        let linux_no_dylib = detect_vision_info_for_runtime(dir.path(), true, false, false);
        assert!(!linux_no_dylib.available);
        assert!(!linux_no_dylib.ocr_available);
        assert!(!linux_no_dylib.icon_detector_available);
        assert!(linux_no_dylib.onnx_feature_enabled);
        assert!(!linux_no_dylib.ort_runtime_available);
        assert!(linux_no_dylib.models_cached);
        assert_eq!(linux_no_dylib.ocr_engine, None);

        // Non-macOS with empty cache reports available == false:
        let empty = tempfile::tempdir().unwrap();
        let linux_empty = detect_vision_info_for_runtime(empty.path(), true, true, false);
        assert!(!linux_empty.available);
        assert!(!linux_empty.ocr_available);
        assert!(!linux_empty.icon_detector_available);
        assert!(!linux_empty.models_cached);
        assert_eq!(linux_empty.ocr_engine, None);

        // Host detect_vision_info agrees with runtime flags (including ort_runtime_available):
        let host = detect_vision_info(Some(dir.path()));
        assert_eq!(
            host.ocr_available,
            cfg!(target_os = "macos") || ort_runtime_available()
        );
        assert!(!host.icon_detector_available);
        assert_eq!(
            host.available,
            host.ocr_available || host.icon_detector_available
        );
        assert!(host.models_cached);

        let inspection = inspect_model_cache(Some(dir.path()));
        assert!(inspection.missing_files.is_empty());
        assert_eq!(inspection.present_files.len(), 3);
        assert_eq!(inspection.ready_for_onnx, cfg!(feature = "onnx"));

        // Serde backwards compatibility: legacy JSON missing new fields deserializes cleanly.
        let legacy_json = r#"{
            "available": false,
            "onnx_feature_enabled": true,
            "models_cached": false,
            "omniparser_cached": false,
            "korean_rec_cached": false,
            "cache_dir": "/tmp/models",
            "ocr_engine": null,
            "icon_detector": null
        }"#;
        let parsed: VisionRuntimeInfo =
            serde_json::from_str(legacy_json).expect("legacy JSON must deserialize");
        assert!(!parsed.ocr_available);
        assert!(!parsed.icon_detector_available);
    }

    #[test]
    fn fetch_one_memoizes_verified_digest_and_skips_rehashing_on_second_call() {
        let dir = tempfile::tempdir().unwrap();
        let payload = b"cached-korean-ocr-model-bytes";
        let sha: &'static str = Box::leak(vision_sha256_hex(payload).into_boxed_str());
        let artifact = ModelArtifact {
            filename: "memo_test.onnx",
            url: "http://127.0.0.1:1/unreachable",
            sha256: sha,
        };
        let dest = dir.path().join(artifact.filename);
        std::fs::write(&dest, payload).unwrap();

        assert_eq!(sha256_hash_count_for(&dest), 0);

        let first = fetch_one_with_options(&artifact, dir.path(), MAX_MODEL_DOWNLOAD_BYTES, true)
            .expect("first verification should hash and succeed");
        assert_eq!(first.status, "present");
        assert_eq!(first.bytes, payload.len() as u64);
        assert_eq!(sha256_hash_count_for(&dest), 1);

        // Second call hits (path, len, mtime) memoization cache and skips sha256_file completely.
        let second = fetch_one_with_options(&artifact, dir.path(), MAX_MODEL_DOWNLOAD_BYTES, true)
            .expect("second verification should hit memoized cache");
        assert_eq!(second.status, "present");
        assert_eq!(second.bytes, payload.len() as u64);
        assert_eq!(
            sha256_hash_count_for(&dest),
            1,
            "second call must skip re-hashing unchanged file"
        );

        // Tampering with file size invalidates the memoized entry and triggers re-hashing.
        std::fs::write(&dest, b"tampered-different-length-payload").unwrap();
        let err = fetch_one_with_options(&artifact, dir.path(), MAX_MODEL_DOWNLOAD_BYTES, true)
            .unwrap_err();
        assert_eq!(sha256_hash_count_for(&dest), 2);
        assert!(err.to_string().contains("auto-fetch disabled"));
    }

    #[test]
    fn offline_and_no_auto_fetch_opt_out_skips_network_cleanly() {
        assert!(model_auto_fetch_disabled_with(|k| {
            (k == OFFLINE_ENV).then(|| "1".to_string())
        }));
        assert!(model_auto_fetch_disabled_with(|k| {
            (k == NO_MODEL_AUTO_FETCH_ENV).then(|| "true".to_string())
        }));
        assert!(!model_auto_fetch_disabled_with(|k| {
            (k == OFFLINE_ENV).then(|| "0".to_string())
        }));
        assert!(!model_auto_fetch_disabled_with(|_| None));

        let dir = tempfile::tempdir().unwrap();
        let payload = b"model-payload";
        let sha: &'static str = Box::leak(vision_sha256_hex(payload).into_boxed_str());
        let artifact = ModelArtifact {
            filename: "offline_test.onnx",
            url: "http://127.0.0.1:1/must-not-connect",
            sha256: sha,
        };

        // Missing file + auto_fetch_disabled = true must fail immediately without hitting network.
        let err = fetch_one_with_options(&artifact, dir.path(), MAX_MODEL_DOWNLOAD_BYTES, true)
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(OFFLINE_ENV));
        assert!(msg.contains(NO_MODEL_AUTO_FETCH_ENV));
        assert!(!dir.path().join(artifact.filename).exists());

        // Already-cached valid file still succeeds even when offline opt-out is enabled.
        std::fs::write(dir.path().join(artifact.filename), payload).unwrap();
        let ok = fetch_one_with_options(&artifact, dir.path(), MAX_MODEL_DOWNLOAD_BYTES, true)
            .expect("cached valid artifact must still succeed offline");
        assert_eq!(ok.status, "present");
    }

    #[test]
    fn unique_partial_path_and_streaming_size_cap_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let p1 = unique_partial_path(dir.path(), OCR_DET_FILENAME);
        let p2 = unique_partial_path(dir.path(), OCR_DET_FILENAME);
        assert_ne!(p1, p2, "temp paths must be unique per call");

        let prefix = format!("{OCR_DET_FILENAME}.partial.{pid}.");
        for p in [&p1, &p2] {
            let name = p.file_name().unwrap().to_str().unwrap();
            assert!(
                name.starts_with(&prefix),
                "expected temp filename starting with {prefix}, got {name}"
            );
            let uuid_part = &name[prefix.len()..];
            assert_eq!(
                uuid_part.len(),
                36,
                "expected 36-char UUID, got {uuid_part}"
            );
            assert_eq!(&uuid_part[8..9], "-");
            assert_eq!(&uuid_part[13..14], "-");
            assert_eq!(&uuid_part[18..19], "-");
            assert_eq!(&uuid_part[23..24], "-");
        }

        // Streaming size cap aborts oversized download and deletes temporary partial file.
        let oversized = vec![0x5Au8; 4096];
        let oversized_sha: &'static str = Box::leak(vision_sha256_hex(&oversized).into_boxed_str());
        let small = b"small-valid-onnx-payload".to_vec();
        let small_sha: &'static str = Box::leak(vision_sha256_hex(&small).into_boxed_str());
        let files = HashMap::from([
            ("big.onnx".to_owned(), oversized),
            ("small.onnx".to_owned(), small.clone()),
        ]);
        let (addr, server) = spawn_local_model_server(files, 2);

        let big_url: &'static str = Box::leak(format!("http://{addr}/big.onnx").into_boxed_str());
        let big_artifact = ModelArtifact {
            filename: "big.onnx",
            url: big_url,
            sha256: oversized_sha,
        };
        let cap_err = fetch_one_with_options(&big_artifact, dir.path(), 1024, false).unwrap_err();
        assert!(
            cap_err.to_string().contains("exceeded max download size"),
            "unexpected error: {cap_err}"
        );
        assert!(!dir.path().join("big.onnx").exists());
        let leftover: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(
            leftover.is_empty(),
            "oversized download must clean up its partial temp file: {leftover:?}"
        );

        // Within-cap download succeeds, writes destination, leaves zero partials, and memoizes.
        let small_url: &'static str =
            Box::leak(format!("http://{addr}/small.onnx").into_boxed_str());
        let small_artifact = ModelArtifact {
            filename: "small.onnx",
            url: small_url,
            sha256: small_sha,
        };
        let fetched = fetch_one_with_options(&small_artifact, dir.path(), 1024, false)
            .expect("download within cap must succeed");
        server.join().unwrap();
        assert_eq!(fetched.status, "fetched");
        assert_eq!(fetched.bytes, small.len() as u64);
        assert!(dir.path().join("small.onnx").is_file());
        let entries: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["small.onnx".to_string()]);

        // Immediate follow-up call hits memoization with zero re-hashing.
        let dest = dir.path().join("small.onnx");
        assert_eq!(sha256_hash_count_for(&dest), 0);
        let cached = fetch_one_with_options(&small_artifact, dir.path(), 1024, true)
            .expect("post-fetch call should hit memoized cache");
        assert_eq!(cached.status, "present");
        assert_eq!(sha256_hash_count_for(&dest), 0);
    }

    #[test]
    fn atomic_temp_write_preserves_preexisting_temp_and_cleans_owned_temp_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let preexisting = dir.path().join("other-owner.partial");
        std::fs::write(&preexisting, b"keep-me").unwrap();
        let dest = dir.path().join("target.onnx");

        // create_new fails -> must NOT delete pre-existing file at tmp_path.
        let err = write_bytes_atomically_via_temp(&preexisting, &dest, b"new-data").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&preexisting).unwrap(), b"keep-me");
        assert!(!dest.exists());

        // create_new succeeds, rename fails (dest is a non-empty directory) -> cleans owned temp.
        let blocking_dir = dir.path().join("blocking_dest");
        std::fs::create_dir_all(&blocking_dir).unwrap();
        std::fs::write(blocking_dir.join("child"), b"x").unwrap();
        let owned_tmp = unique_partial_path(dir.path(), "target.onnx");
        let rename_err =
            write_bytes_atomically_via_temp(&owned_tmp, &blocking_dir, b"new-data").unwrap_err();
        assert_ne!(rename_err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(
            !owned_tmp.exists(),
            "owned temp file must be removed when rename fails"
        );
    }

    #[test]
    fn explicit_skip_sha256_honored_for_custom_mirror_while_defaults_stay_pinned() {
        // Default upstream URLs stay strictly SHA-256 pinned even if skip_sha256 is true.
        if std::env::var(VISION_MODEL_BASE_URL_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_none()
        {
            let default_specs = vision_model_specs_with_options(None, None, true);
            assert!(default_specs.iter().all(|s| s.expected_sha256.is_some()));
        }

        // Custom mirror keeps built-in pins by default (skip_sha256 = false).
        let custom_pinned =
            vision_model_specs_with_options(Some("http://127.0.0.1:9"), None, false);
        assert!(custom_pinned.iter().all(|s| s.expected_sha256.is_some()));

        // Custom mirror with explicit skip_sha256 = true clears pins and downloads custom weights.
        let custom_unpinned =
            vision_model_specs_with_options(Some("http://127.0.0.1:9"), None, true);
        assert!(custom_unpinned.iter().all(|s| s.expected_sha256.is_none()));

        let files = HashMap::from([
            (OCR_DET_FILENAME.to_owned(), b"custom-det".to_vec()),
            (KOREAN_REC_FILENAME.to_owned(), b"custom-rec".to_vec()),
            (KOREAN_DICT_FILENAME.to_owned(), b"custom-dict\n".to_vec()),
        ]);
        let (addr, server) = spawn_local_model_server(files, 4);
        let base_url = format!("http://{addr}");
        let tmp = tempfile::tempdir().unwrap();

        // Default download_vision_models rejects custom bytes because built-in pins stay active.
        let err = download_vision_models(Some(tmp.path()), Some(&base_url), None).unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));

        // Explicit skip_sha256 = true succeeds without re-injecting built-in pins.
        let ok = download_vision_models_with_options(Some(tmp.path()), Some(&base_url), None, true)
            .expect("explicit skip_sha256 with custom base_url should succeed");
        server.join().unwrap();
        assert_eq!(ok.len(), 3);
        assert!(ok.iter().all(|o| !o.skipped_existing && o.path.is_file()));
    }

    #[test]
    fn icon_detector_error_preserves_extracted_ocr_text_elements() {
        let text_items = vec![(
            Bounds {
                x: 40,
                y: 400,
                width: 140,
                height: 36,
            },
            "설정".to_string(),
            96.0,
        )];
        let icon_items = preserve_ocr_on_icon_detector_error(
            "omniparser-yolov8-onnx",
            Err(VisionError::Execution("incompatible input shape".into())),
        );
        assert!(icon_items.is_empty());
        let fused = fuse_text_and_icons(&text_items, &icon_items, 1179, 2556, false);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].label, "설정");
        assert_eq!(fused[0].source, "rapidocr");
    }

    #[test]
    fn local_only_verification_reports_missing_corrupt_and_ready_with_zero_network() {
        let dir = tempfile::tempdir().unwrap();
        let det_bytes = b"det-local-only-bytes";
        let rec_bytes = b"rec-local-only-bytes";
        let dict_bytes = b"a\nb\n";
        let det_sha: &'static str = Box::leak(vision_sha256_hex(det_bytes).into_boxed_str());
        let rec_sha: &'static str = Box::leak(vision_sha256_hex(rec_bytes).into_boxed_str());
        let dict_sha: &'static str = Box::leak(vision_sha256_hex(dict_bytes).into_boxed_str());
        let artifacts = [
            ModelArtifact {
                filename: OCR_DET_FILENAME,
                url: "http://127.0.0.1:1/must-never-connect",
                sha256: det_sha,
            },
            ModelArtifact {
                filename: KOREAN_REC_FILENAME,
                url: "http://127.0.0.1:1/must-never-connect",
                sha256: rec_sha,
            },
            ModelArtifact {
                filename: KOREAN_DICT_FILENAME,
                url: "http://127.0.0.1:1/must-never-connect",
                sha256: dict_sha,
            },
        ];

        // 1. Empty dir -> Missing (never touches network).
        let status_missing = verify_artifacts_local_only(&artifacts, dir.path());
        assert!(!status_missing.is_ready());
        assert!(matches!(
            status_missing,
            LocalOcrModelsStatus::Missing { ref missing_files, .. } if missing_files.len() == 3
        ));

        // 2. Corrupt file present -> Corrupt (never attempts network repair).
        std::fs::write(dir.path().join(OCR_DET_FILENAME), b"corrupt-det").unwrap();
        std::fs::write(dir.path().join(KOREAN_REC_FILENAME), rec_bytes).unwrap();
        std::fs::write(dir.path().join(KOREAN_DICT_FILENAME), dict_bytes).unwrap();
        let status_corrupt = verify_artifacts_local_only(&artifacts, dir.path());
        assert!(!status_corrupt.is_ready());
        assert!(matches!(
            status_corrupt,
            LocalOcrModelsStatus::Corrupt { ref corrupt_files, ref missing_files, .. }
                if corrupt_files == &vec![OCR_DET_FILENAME.to_string()] && missing_files.is_empty()
        ));

        // 3. All valid -> Ready, and second call hits memoized cache with zero re-hashing.
        let det_path = dir.path().join(OCR_DET_FILENAME);
        std::fs::write(&det_path, det_bytes).unwrap();
        let before_hashes = sha256_hash_count_for(&det_path);
        let status_ready = verify_artifacts_local_only(&artifacts, dir.path());
        assert!(status_ready.is_ready());
        assert_eq!(sha256_hash_count_for(&det_path), before_hashes + 1);

        let status_ready_second = verify_artifacts_local_only(&artifacts, dir.path());
        assert!(status_ready_second.is_ready());
        assert_eq!(
            sha256_hash_count_for(&det_path),
            before_hashes + 1,
            "second local-only check must skip re-hashing unchanged file"
        );

        // Public local-only helpers against canonical pins report false/Unavailable on dummy bytes
        // without attempting any network I/O (even on macOS where Apple Vision is available).
        assert!(!are_onnx_ocr_models_verified_local(Some(dir.path())));
        let err = ensure_ocr_models_local_only(Some(dir.path())).unwrap_err();
        assert!(
            matches!(err, VisionError::Unavailable(_)),
            "expected VisionError::Unavailable, got {err:?}"
        );
        let opt_err = ensure_ocr_models_with_options(Some(dir.path()), false).unwrap_err();
        assert!(matches!(opt_err, VisionError::Unavailable(_)));

        let rec_err = recognize_with_onnx_local_only(
            b"not-decoded-because-missing-models",
            &crate::ocr::OcrOptions::default(),
            Some(dir.path()),
        )
        .unwrap_err();
        assert!(matches!(rec_err, VisionError::Unavailable(_)));
    }

    #[test]
    fn onnx_session_cache_fingerprint_invalidates_on_artifact_install_replace_or_remove() {
        let dir = tempfile::tempdir().unwrap();
        let fp_empty = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(None, &fp_empty));
        assert!(!onnx_session_cache_needs_reload(Some(&fp_empty), &fp_empty));

        // Installing a new artifact in the same directory invalidates the cached session state.
        let det_path = dir.path().join(OCR_DET_FILENAME);
        std::fs::write(&det_path, b"model-v1").unwrap();
        let fp_v1 = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_empty), &fp_v1));
        assert!(!onnx_session_cache_needs_reload(Some(&fp_v1), &fp_v1));

        // Replacing the file with same-length different bytes in the same directory invalidates!
        std::fs::write(&det_path, b"model-v2").unwrap();
        let fp_v2 = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_v1), &fp_v2));

        // Replacing the file with different size invalidates!
        std::fs::write(&det_path, b"model-v3-longer-weights").unwrap();
        let fp_v3 = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_v2), &fp_v3));

        // Removing the file invalidates!
        std::fs::remove_file(&det_path).unwrap();
        let fp_removed = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_v3), &fp_removed));
    }

    #[test]
    fn aether_ui_priority_beats_dfine_and_omniparser_and_hot_reloads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OMNIPARSER_FILENAME), b"omni").unwrap();
        std::fs::write(dir.path().join(DFINE_ICON_DETECT_FILENAME), b"dfine").unwrap();
        let before = detect_vision_info_for_runtime(dir.path(), true, true, false);
        assert_eq!(before.icon_detector.as_deref(), Some("dfine-n-onnx"));

        let fp_before = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);

        // Installing AetherUI-Omega takes priority over D-FINE and OmniParser.
        std::fs::write(dir.path().join(AETHER_UI_OMEGA_FILENAME), b"omega").unwrap();
        let omega_info = detect_vision_info_for_runtime(dir.path(), true, true, false);
        assert_eq!(
            omega_info.icon_detector.as_deref(),
            Some("aether-ui-omega-onnx")
        );
        assert!(omega_info.icon_detector_available);
        let fp_omega = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_before), &fp_omega));

        // Installing canonical aether_ui_detect.onnx takes top priority and triggers reload.
        std::fs::write(dir.path().join(AETHER_UI_DETECT_FILENAME), b"aether-v31").unwrap();
        let aether_info = detect_vision_info_for_runtime(dir.path(), true, true, false);
        assert_eq!(aether_info.icon_detector.as_deref(), Some("aether-ui-onnx"));
        let fp_aether = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_omega), &fp_aether));
    }

    #[test]
    fn resolve_aether_ui_min_conf_selects_calibrated_defaults_and_honors_env() {
        assert!(
            (resolve_aether_ui_min_conf_with(1, true, |_| None) - DEFAULT_AETHER_UI_CONF).abs()
                < 1e-6
        );
        assert!(
            (resolve_aether_ui_min_conf_with(10, true, |_| None) - DEFAULT_AETHER_UI_OMEGA_CONF)
                .abs()
                < 1e-6
        );
        assert!(
            (resolve_aether_ui_min_conf_with(1, false, |_| None) - DEFAULT_DFINE_CONF).abs() < 1e-6
        );
        // Env override applies to AetherUI and clamps out-of-range values safely.
        assert!(
            (resolve_aether_ui_min_conf_with(1, true, |_| Some("0.62".into())) - 0.62).abs() < 1e-6
        );
        assert!(
            (resolve_aether_ui_min_conf_with(1, true, |_| Some("2.0".into())) - 0.95).abs() < 1e-6
        );
        assert!(
            (resolve_aether_ui_min_conf_with(1, false, |_| Some("0.62".into()))
                - DEFAULT_DFINE_CONF)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn fuse_text_and_icons_with_roles_preserves_omega_10role_semantics() {
        let texts = vec![
            (
                Bounds {
                    x: 100,
                    y: 200,
                    width: 300,
                    height: 42,
                },
                "검색어를 입력하세요".into(),
                95.0,
            ),
            (
                Bounds {
                    x: 520,
                    y: 2350,
                    width: 80,
                    height: 34,
                },
                "홈".into(),
                96.0,
            ),
        ];
        let icons = vec![
            // Wide search bar wrapping text -> role becomes "search_field"
            (
                Bounds {
                    x: 40,
                    y: 185,
                    width: 1080,
                    height: 72,
                },
                78.0,
                "search_field",
            ),
            // Pure back button in top chrome -> role preserved as "nav_back_close"
            (
                Bounds {
                    x: 24,
                    y: 145,
                    width: 48,
                    height: 48,
                },
                84.0,
                "nav_back_close",
            ),
            // Bottom tab wrapping label -> role becomes "tab"
            (
                Bounds {
                    x: 480,
                    y: 2330,
                    width: 160,
                    height: 74,
                },
                81.0,
                "tab",
            ),
            // Pure toggle switch -> role preserved as "switch"
            (
                Bounds {
                    x: 1020,
                    y: 640,
                    width: 104,
                    height: 62,
                },
                76.0,
                "switch",
            ),
        ];
        let fused = fuse_text_and_icons_with_roles(&texts, &icons, 1179, 2556, false, "aether-ui");
        assert_eq!(fused.len(), 4);

        let find_role = |label: &str| {
            fused
                .iter()
                .find(|el| el.label == label)
                .map(|el| el.role.as_str())
        };
        assert_eq!(find_role("검색어를 입력하세요"), Some("search_field"));
        assert_eq!(find_role("홈"), Some("tab"));
        assert!(fused.iter().any(|el| el.label == "ICON"
            && el.role == "nav_back_close"
            && el.source == "aether-ui"));
        assert!(
            fused
                .iter()
                .any(|el| el.label == "ICON" && el.role == "switch" && el.source == "aether-ui")
        );
    }

    #[test]
    fn fuse_text_and_icons_with_roles_preserves_wide_buttons_when_ocr_skipped() {
        // When OCR is intentionally skipped (`text_items` is empty), wide AetherUI buttons
        // and pills must remain selectable instead of being filtered by `max_icon_w`.
        let icons = vec![
            (
                Bounds {
                    x: 80,
                    y: 420,
                    width: 1020,
                    height: 96,
                },
                82.0,
                "button",
            ),
            (
                Bounds {
                    x: 40,
                    y: 160,
                    width: 64,
                    height: 64,
                },
                78.0,
                "nav_back_close",
            ),
        ];
        let fused = fuse_text_and_icons_with_roles(&[], &icons, 1179, 2556, false, "aether-ui");
        assert_eq!(fused.len(), 2);
        assert!(
            fused
                .iter()
                .any(|el| el.role == "button" && el.bounds.width == 1020)
        );
        assert!(fused.iter().any(|el| el.role == "nav_back_close"));
    }

    #[test]
    fn install_aether_ui_model_copies_atomically_and_rejects_bad_inputs() {
        let src_dir = tempfile::tempdir().unwrap();
        let cache_dir = tempfile::tempdir().unwrap();

        // Rejects non-.onnx extension
        let bad_ext = src_dir.path().join("model.bin");
        std::fs::write(&bad_ext, b"weights").unwrap();
        assert!(install_aether_ui_model(&bad_ext, Some(cache_dir.path()), false).is_err());

        // Rejects empty .onnx
        let empty_onnx = src_dir.path().join("empty.onnx");
        std::fs::write(&empty_onnx, b"").unwrap();
        assert!(install_aether_ui_model(&empty_onnx, Some(cache_dir.path()), false).is_err());

        // Installs valid .onnx cleanly and idempotently skips identical re-install
        let good_onnx = src_dir.path().join("aether_ui_s_v1.onnx");
        std::fs::write(&good_onnx, b"fake-aether-onnx-payload").unwrap();
        let out1 = install_aether_ui_model(&good_onnx, Some(cache_dir.path()), false).unwrap();
        assert_eq!(out1.filename, AETHER_UI_DETECT_FILENAME);
        assert!(!out1.skipped_existing);
        assert_eq!(out1.path, cache_dir.path().join(AETHER_UI_DETECT_FILENAME));

        let out2 = install_aether_ui_model(&good_onnx, Some(cache_dir.path()), false).unwrap();
        assert!(out2.skipped_existing);
        assert_eq!(out2.sha256, out1.sha256);

        // Omega flag installs to aether_ui_omega_detect.onnx
        let omega_out = install_aether_ui_model(&good_onnx, Some(cache_dir.path()), true).unwrap();
        assert_eq!(omega_out.filename, AETHER_UI_OMEGA_FILENAME);
        assert!(cache_dir.path().join(AETHER_UI_OMEGA_FILENAME).is_file());
        assert!(aether_auto_routing_ready(cache_dir.path()));
    }

    #[test]
    fn aether_model_specs_pin_immutable_commit_and_sha256() {
        let specs = aether_model_specs(None, None, false);
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].filename, AETHER_UI_DETECT_FILENAME);
        assert_eq!(specs[0].url, PINNED_AETHER_FAST_URL);
        assert_eq!(
            specs[0].expected_sha256.as_deref(),
            Some(PINNED_AETHER_FAST_SHA256)
        );
        assert_eq!(specs[1].filename, AETHER_UI_OMEGA_FILENAME);
        assert_eq!(specs[1].url, PINNED_AETHER_OMEGA_S_URL);
        assert_eq!(
            specs[1].expected_sha256.as_deref(),
            Some(PINNED_AETHER_OMEGA_S_SHA256)
        );
        for spec in &specs {
            assert!(
                spec.url.contains(PINNED_AETHER_COMMIT),
                "Aether URL must be commit-pinned: {}",
                spec.url
            );
            assert!(
                !spec.url.contains("/resolve/main/"),
                "Aether URL must not use floating /main/: {}",
                spec.url
            );
            assert_eq!(spec.expected_sha256.as_ref().map(String::len), Some(64));
        }
    }

    #[test]
    fn dedup_ui_boxes_suppresses_micro_macro_duplicates_and_preserves_distinct_children() {
        // 1. High-IoU duplicate on the same Play button (92% vs 74%) -> keep 92% only.
        let play_outer = Bounds {
            x: 500,
            y: 800,
            width: 120,
            height: 120,
        };
        let play_dup = Bounds {
            x: 504,
            y: 803,
            width: 116,
            height: 116,
        };
        // 2. Concentric inner-glyph box on the same Play button (area ratio = 1.78 <= 2.4, nested = 1.0) -> suppressed!
        let play_inner = Bounds {
            x: 515,
            y: 815,
            width: 90,
            height: 90,
        };
        // 3. Large card + small child heart icon inside it (area ratio = 20.0 > 2.4) -> keep BOTH!
        let card = Bounds {
            x: 40,
            y: 200,
            width: 400,
            height: 400,
        };
        let card_heart = Bounds {
            x: 340,
            y: 220,
            width: 80,
            height: 100,
        };
        // 4. Adjacent distinct switch -> kept!
        let switch_box = Bounds {
            x: 920,
            y: 800,
            width: 140,
            height: 80,
        };

        let deduped = dedup_ui_boxes_with_roles(
            vec![
                (play_dup, 74.0, "icon_button"),
                (play_outer, 92.0, "media_map_control"),
                (play_inner, 68.0, "button"),
                (card, 81.0, "button"),
                (card_heart, 88.0, "icon_button"),
                (switch_box, 90.0, "switch"),
            ],
            DEFAULT_AETHER_DEDUP_IOU,
            DEFAULT_AETHER_DEDUP_NESTED,
        );

        assert_eq!(
            deduped.len(),
            4,
            "expected 4 distinct elements, got {deduped:?}"
        );
        assert_eq!(deduped[0], (play_outer, 92.0, "media_map_control"));
        assert!(deduped.contains(&(switch_box, 90.0, "switch")));
        assert!(deduped.contains(&(card_heart, 88.0, "icon_button")));
        assert!(deduped.contains(&(card, 81.0, "button")));
        assert!(
            !deduped
                .iter()
                .any(|(b, _, _)| *b == play_dup || *b == play_inner)
        );
    }

    #[test]
    fn download_aether_models_fetches_verifies_sha256_and_skips_cached() {
        use std::collections::HashMap;
        let files = HashMap::from([
            (
                AETHER_UI_DETECT_FILENAME.to_owned(),
                b"aether-s-v1-onnx-bytes".to_vec(),
            ),
            (
                AETHER_UI_OMEGA_FILENAME.to_owned(),
                b"aether-omega-s-v2-onnx-bytes".to_vec(),
            ),
        ]);
        let hashes: HashMap<String, String> = files
            .iter()
            .map(|(k, v)| (k.clone(), vision_sha256_hex(v)))
            .collect();

        let (addr, server) = spawn_local_model_server(files, 2);
        let base_url = format!("http://{addr}");
        let tmp = tempfile::tempdir().unwrap();

        let first = download_aether_models_with_options(
            Some(tmp.path()),
            Some(&base_url),
            Some(&hashes),
            false,
        )
        .expect("first Aether download should succeed");
        server.join().unwrap();
        assert_eq!(first.len(), 2);
        assert!(first.iter().all(|o| !o.skipped_existing));
        assert!(aether_auto_routing_ready(tmp.path()));

        // Second call verifies local SHA-256 and skips network completely.
        let second = download_aether_models_with_options(
            Some(tmp.path()),
            Some(&base_url),
            Some(&hashes),
            false,
        )
        .expect("cached Aether download should skip network");
        assert_eq!(second.len(), 2);
        assert!(second.iter().all(|o| o.skipped_existing));
    }

    #[test]
    fn select_aether_detector_slot_routes_by_ax_semantic_preference_with_fallback() {
        // Both cached: rich AX (prefer_semantic_roles=false) -> aether-s; sparse AX (true) -> omega-s.
        assert_eq!(
            select_aether_detector_slot(false, true, true),
            Some("aether-ui")
        );
        assert_eq!(
            select_aether_detector_slot(true, true, true),
            Some("aether-ui-omega")
        );
        // Only primary cached -> always falls back to primary.
        assert_eq!(
            select_aether_detector_slot(true, true, false),
            Some("aether-ui")
        );
        assert_eq!(
            select_aether_detector_slot(false, true, false),
            Some("aether-ui")
        );
        // Only omega cached -> always uses omega.
        assert_eq!(
            select_aether_detector_slot(false, false, true),
            Some("aether-ui-omega")
        );
        assert_eq!(
            select_aether_detector_slot(true, false, true),
            Some("aether-ui-omega")
        );
        // Neither cached -> None.
        assert_eq!(select_aether_detector_slot(false, false, false), None);
        assert_eq!(select_aether_detector_slot(true, false, false), None);
    }

    #[test]
    fn symbol_soup_ocr_guard_drops_merged_icon_bar_and_preserves_real_text() {
        assert!(is_symbol_soup_ocr_label("o Q 0 → A i :"));
        assert!(is_symbol_soup_ocr_label("0 Q 0 -> A I ..."));
        assert!(is_symbol_soup_ocr_label("0 □→A"));
        assert!(!is_symbol_soup_ocr_label("Hardware Keyboard"));
        assert!(!is_symbol_soup_ocr_label("100% + Fit"));
        assert!(!is_symbol_soup_ocr_label("1 2 3"));
        assert!(!is_symbol_soup_ocr_label("2 >"));
        assert!(!is_symbol_soup_ocr_label("설정 홈 뒤로"));

        // Excalidraw-style bottom toolbar: fake OCR line spans 5 distinct icon boxes.
        let texts = vec![
            (
                Bounds {
                    x: 332,
                    y: 2190,
                    width: 786,
                    height: 82,
                },
                "o Q 0 → A i :".to_string(),
                88.0,
            ),
            (
                Bounds {
                    x: 120,
                    y: 400,
                    width: 420,
                    height: 54,
                },
                "Hardware Keyboard".to_string(),
                96.0,
            ),
        ];
        let icons = vec![
            (
                Bounds {
                    x: 350,
                    y: 2196,
                    width: 64,
                    height: 64,
                },
                78.0,
                "icon_button",
            ),
            (
                Bounds {
                    x: 470,
                    y: 2196,
                    width: 64,
                    height: 64,
                },
                82.0,
                "icon_button",
            ),
            (
                Bounds {
                    x: 590,
                    y: 2196,
                    width: 64,
                    height: 64,
                },
                85.0,
                "icon_button",
            ),
            (
                Bounds {
                    x: 710,
                    y: 2196,
                    width: 64,
                    height: 64,
                },
                80.0,
                "icon_button",
            ),
            (
                Bounds {
                    x: 830,
                    y: 2196,
                    width: 64,
                    height: 64,
                },
                79.0,
                "icon_button",
            ),
        ];
        let fused = fuse_text_and_icons_with_roles(&texts, &icons, 1206, 2622, false, "aether-ui");
        assert!(
            !fused.iter().any(|e| e.label.contains("o Q 0")),
            "symbol-soup OCR span covering icons must be dropped"
        );
        let icon_cnt = fused.iter().filter(|e| e.label == "ICON").count();
        assert_eq!(
            icon_cnt, 5,
            "all 5 toolbar icons must survive as separate refs"
        );
        assert!(
            fused.iter().any(|e| e.label == "Hardware Keyboard"),
            "real text button must remain intact"
        );
    }

    #[test]
    fn annotate_switch_states_detects_on_and_off_and_pairs_row_labels() {
        let mut rgb = image::RgbImage::from_pixel(1206, 2622, image::Rgb([250, 250, 252]));
        let sw_on = Bounds {
            x: 920,
            y: 1680,
            width: 180,
            height: 92,
        };
        let sw_off = Bounds {
            x: 920,
            y: 1850,
            width: 180,
            height: 92,
        };
        // Green ON switch: green left track + white right thumb.
        for y in sw_on.y..(sw_on.y + sw_on.height) {
            for x in sw_on.x..(sw_on.x + sw_on.width) {
                let px = if x >= sw_on.x + 100 {
                    image::Rgb([255, 255, 255])
                } else {
                    image::Rgb([52, 199, 89])
                };
                rgb.put_pixel(x as u32, y as u32, px);
            }
        }
        // Gray OFF switch: white left thumb + gray right track.
        for y in sw_off.y..(sw_off.y + sw_off.height) {
            for x in sw_off.x..(sw_off.x + sw_off.width) {
                let px = if x < sw_off.x + 80 {
                    image::Rgb([255, 255, 255])
                } else {
                    image::Rgb([205, 205, 210])
                };
                rgb.put_pixel(x as u32, y as u32, px);
            }
        }

        let mut els = vec![
            UiElement::new(
                "@e1",
                "Auto-Capitalization",
                Bounds {
                    x: 100,
                    y: 1700,
                    width: 420,
                    height: 52,
                },
                "text",
                Some(97.0),
                "rapidocr",
            ),
            UiElement::new("@e2", "ICON", sw_on, "button", Some(88.0), "aether-ui"),
            UiElement::new(
                "@e3",
                "Auto-Correction",
                Bounds {
                    x: 100,
                    y: 1870,
                    width: 360,
                    height: 52,
                },
                "text",
                Some(97.0),
                "rapidocr",
            ),
            UiElement::new("@e4", "ICON", sw_off, "button", Some(86.0), "aether-ui"),
        ];

        annotate_switch_states(&mut els, &rgb);
        assert_eq!(els[1].role, "switch");
        assert_eq!(els[1].value.as_deref(), Some("on"));
        assert_eq!(els[1].label, "Auto-Capitalization (ON)");
        assert_eq!(
            els[1].bounds, sw_on,
            "switch tap box must stay on right pill"
        );

        assert_eq!(els[3].role, "switch");
        assert_eq!(els[3].value.as_deref(), Some("off"));
        assert_eq!(els[3].label, "Auto-Correction (OFF)");
        assert_eq!(
            els[3].bounds, sw_off,
            "switch tap box must stay on right pill"
        );
    }

    #[test]
    fn ppocr_rec_zero_padding_width_bucketing_whitespace_and_ctc_logits() {
        // #017: fill_rec_batch_tensor uses strictly 0.0f32 right-padding (no white slab)
        let white = image::RgbImage::from_pixel(100, 48, image::Rgb([255, 255, 255]));
        let black = image::RgbImage::from_pixel(100, 48, image::Rgb([0, 0, 0]));
        let tensor = fill_rec_batch_tensor(&[&white, &black], 48, 256);
        let hw = 48 * 256;
        assert!((tensor[0] - 1.0).abs() < 1e-5);
        assert_eq!(tensor[100], 0.0);
        assert_eq!(tensor[hw + 200], 0.0);
        assert!((tensor[3 * hw] - (-1.0)).abs() < 1e-5);
        assert_eq!(tensor[3 * hw + 150], 0.0);

        // #018: partition_rec_batches bounds width disparity
        let widths = [32, 42, 58, 102, 143, 225, 280, 353, 474];
        let batches = partition_rec_batches(&widths, 16, 1.35, 64);
        assert!(batches.len() >= 3);
        let mut covered = 0usize;
        for r in &batches {
            let min_w = widths[r.start];
            let max_w = widths[r.end - 1];
            assert!(
                (max_w as f32) <= ((min_w as f32) * 1.35).max((min_w + 64) as f32) + 0.01,
                "bucket {r:?} exceeded width bound ({min_w}..{max_w})"
            );
            covered += r.len();
        }
        assert_eq!(covered, widths.len());

        // #019 & #020: whitespace collapse + CTC raw logits vs probabilities + trimmed edge space
        assert_eq!(
            normalize_ocr_whitespace("  Notification  Badges\t\t "),
            "Notification Badges"
        );
        let dict = vec!["A".to_string(), "B".to_string()]; // 0=blank, 1=A, 2=B, 3=space
        // Sequence: [space, A, blank, B, space]
        let probs: Vec<f32> = vec![
            0.05, 0.05, 0.05, 0.85, // leading space (excluded from conf)
            0.02, 0.96, 0.01, 0.01, // A (0.96)
            0.95, 0.02, 0.02, 0.01, // blank
            0.02, 0.01, 0.94, 0.03, // B (0.94)
            0.05, 0.05, 0.05, 0.85, // trailing space (excluded from conf)
        ];
        let (txt, conf) = decode_ctc_sequence(&probs, 5, 4, 5, &dict).unwrap();
        assert_eq!(txt, "AB");
        assert!(
            (conf - 95.0).abs() < 0.2,
            "expected 95.0 ignoring edge spaces, got {conf}"
        );

        let logits: Vec<f32> = vec![
            0.0, 6.0, 0.0, 0.0, // raw logit softmax peak ~0.9926
            0.0, 0.0, 6.0, 0.0,
        ];
        let (ltxt, lconf) = decode_ctc_sequence(&logits, 2, 4, 2, &dict).unwrap();
        assert_eq!(ltxt, "AB");
        assert!(
            lconf > 98.0 && lconf < 99.9,
            "expected calibrated softmax conf, got {lconf}"
        );

        // #021: DBNet tall Retina resize dims (Pareto-optimal 1088px) & accept_rec_token_with_min_conf
        assert_eq!(compute_dbnet_resize_dims(1206, 2622, None), (512, 1088));
        assert!(!accept_rec_token_with_min_conf("..", 99.0, None));
        assert!(!accept_rec_token_with_min_conf("•", 99.0, None));
        assert!(accept_rec_token_with_min_conf("...", 95.0, None));
        assert!(!accept_rec_token_with_min_conf("Test", 70.0, Some(80.0)));
        assert!(accept_rec_token_with_min_conf("Test", 85.0, Some(80.0)));
        assert!((1..=16).contains(&resolve_onnx_intra_threads()));
    }

    #[test]
    fn aether_five_variants_toolbar_rescue_omega_role_pref_and_dedup() {
        // #023: All 5 variants pinned to PINNED_AETHER_COMMIT with 64-hex SHA-256
        for v in AetherModelVariant::ALL {
            let spec = aether_model_spec_for_variant(v, None, None, false);
            assert!(spec.url.contains(PINNED_AETHER_COMMIT));
            assert_eq!(v.pinned_sha256().len(), 64);
            assert_eq!(
                AetherModelVariant::identify_by_sha256(v.pinned_sha256()),
                Some(v)
            );
            assert_eq!(AetherModelVariant::parse(v.as_str()), Some(v));
        }

        // #024: Toolbar-peer rescue keeps 4 aligned 38x38 icons at 0.42 & drops isolated 0.42
        let mut logits = Vec::new();
        let mut boxes = Vec::new();
        let prob_042 = (0.42f32 / 0.58f32).ln();
        // 4 vertically aligned icons at x=30, y=100,150,200,250
        for &cy in &[100.0f32, 150.0, 200.0, 250.0] {
            logits.push(prob_042);
            boxes.extend_from_slice(&[30.0 / 640.0, cy / 640.0, 38.0 / 640.0, 38.0 / 640.0]);
        }
        // 1 isolated box at x=500, y=500 at 0.42 -> must be dropped
        logits.push(prob_042);
        boxes.extend_from_slice(&[500.0 / 640.0, 500.0 / 640.0, 38.0 / 640.0, 38.0 / 640.0]);
        let decoded = decode_dfine_outputs_with_roles(
            &logits, 5, 1, &boxes, 640.0, 0.0, 0.0, 1.0, 640, 640, 0.60,
        );
        assert_eq!(
            decoded.len(),
            4,
            "expected 4 rescued toolbar peers and isolated dropped: {decoded:?}"
        );

        // #024: Omega 10-class specific role ("switch", idx 4, p=0.61) beats generic "button" (idx 0, p=0.64)
        let mut omega_logits = vec![-10.0f32; 10];
        omega_logits[0] = (0.64f32 / 0.36f32).ln();
        omega_logits[4] = (0.61f32 / 0.39f32).ln();
        let omega_boxes = [0.5, 0.5, 0.12, 0.06];
        let omega_dec = decode_dfine_outputs_with_roles(
            &omega_logits,
            1,
            10,
            &omega_boxes,
            640.0,
            0.0,
            0.0,
            1.0,
            640,
            640,
            0.48,
        );
        assert_eq!(omega_dec.len(), 1);
        assert_eq!(omega_dec[0].2, "switch");

        // #025: resolve_onnx_input_hw handles rectangular inputs + v6 dynamic stride-32 canvas
        assert_eq!(resolve_onnx_input_hw(&[1, 3, 768, 512], 960), (768, 512));
        // iPhone 9:19.5 (1206x2622) -> dyn768: 384x768, dyn640: 320x640
        assert_eq!(compute_dynamic_canvas(1206, 2622, 768, 32, 160), (768, 384));
        assert_eq!(compute_dynamic_canvas(1206, 2622, 640, 32, 160), (640, 320));
        // Android 9:20 (1080x2400) -> dyn768: 352x768, dyn640: 288x640
        assert_eq!(compute_dynamic_canvas(1080, 2400, 768, 32, 160), (768, 352));
        assert_eq!(compute_dynamic_canvas(1080, 2400, 640, 32, 160), (640, 288));
        // Desktop 16:9 (1920x1080) -> dyn768: 768x448
        assert_eq!(compute_dynamic_canvas(1920, 1080, 768, 32, 160), (448, 768));
        // Static v5 model keeps fixed square dims; dynamic v6 model uses compute_dynamic_canvas
        assert_eq!(
            resolve_onnx_input_hw_for_image(&[1, 3, 640, 640], 1206, 2622, 768),
            (640, 640)
        );
        assert_eq!(
            resolve_onnx_input_hw_for_image(&[1, 3, -1, -1], 1206, 2622, 768),
            (768, 384)
        );
        // Dark gamma ramp: <=70 -> 0.60, 85 -> 0.80, >=100 -> 1.00
        assert!((compute_dark_mode_gamma(50.0) - 0.60).abs() < 1e-6);
        assert!((compute_dark_mode_gamma(85.0) - 0.80).abs() < 1e-6);
        assert!((compute_dark_mode_gamma(120.0) - 1.00).abs() < 1e-6);

        // #026: role-aware dedup promotes specific role & retains nested distinct roles
        let btn = Bounds {
            x: 100,
            y: 100,
            width: 80,
            height: 40,
        };
        let deduped = dedup_ui_boxes_with_roles(
            vec![(btn, 82.0, "button"), (btn, 80.0, "switch")],
            DEFAULT_AETHER_DEDUP_IOU,
            DEFAULT_AETHER_DEDUP_NESTED,
        );
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].2, "switch");

        let search = Bounds {
            x: 20,
            y: 20,
            width: 200,
            height: 60,
        };
        let clear = Bounds {
            x: 110,
            y: 25,
            width: 100,
            height: 50,
        }; // area ratio 2.4 <= 2.4
        let nested = dedup_ui_boxes_with_roles(
            vec![(search, 90.0, "search_field"), (clear, 85.0, "icon_button")],
            DEFAULT_AETHER_DEDUP_IOU,
            DEFAULT_AETHER_DEDUP_NESTED,
        );
        assert_eq!(
            nested.len(),
            2,
            "distinct semantic nested controls must both survive"
        );
    }

    #[test]
    fn fusion_chevron_collapse_multispan_soup_clock_wrap_and_switch_guards() {
        // #028: Solid green button without thumb is NOT classified as switch when !explicit_switch_role
        let solid_green = image::RgbImage::from_pixel(300, 200, image::Rgb([52, 199, 89]));
        assert_eq!(
            classify_switch_state_rgb(
                &solid_green,
                Bounds {
                    x: 40,
                    y: 40,
                    width: 180,
                    height: 92
                },
                false
            ),
            None
        );

        // #031: 1-token soup + wide row chevron collapse + multi-span row absorption
        assert!(is_symbol_soup_ocr_label("$..."));
        assert!(is_symbol_soup_ocr_label("0□→A"));
        assert!(!is_symbol_soup_ocr_label("100%"));
        assert!(!is_symbol_soup_ocr_label("#000000"));

        let row = Bounds {
            x: 44,
            y: 1729,
            width: 658,
            height: 113,
        };
        let chevron = Bounds {
            x: 643,
            y: 1764,
            width: 30,
            height: 39,
        };
        let pref = Bounds {
            x: 100,
            y: 1764,
            width: 220,
            height: 42,
        };
        // Single chevron must NOT expand to 658x113 labeled ">"
        let only_chev = fuse_text_and_icons_with_roles(
            &[(chevron, ">".to_string(), 88.0)],
            &[(row, 90.0, "list_row")],
            1206,
            2622,
            false,
            "aether-ui-omega",
        );
        assert!(
            !only_chev
                .iter()
                .any(|e| e.label == ">" && e.bounds.width > 500)
        );

        // Multi-span row ("Preferences" + ">") must fuse into 1 "Preferences" list_row with no stray ">"
        let with_pref = fuse_text_and_icons_with_roles(
            &[
                (pref, "Preferences".to_string(), 96.0),
                (chevron, ">".to_string(), 88.0),
            ],
            &[(row, 90.0, "list_row")],
            1206,
            2622,
            false,
            "aether-ui-omega",
        );
        assert_eq!(
            with_pref.len(),
            1,
            "expected chevron absorbed into Preferences row: {with_pref:?}"
        );
        assert_eq!(with_pref[0].label, "Preferences");
        assert_eq!(with_pref[0].role, "list_row");
        assert_eq!(with_pref[0].bounds, row);

        // #032: Dynamic Island clock dropped, bottom "OK" kept, hamburger "=" -> "ICON", heading+subtitle not merged
        let misc = fuse_text_and_icons_with_roles(
            &[
                (
                    Bounds {
                        x: 154,
                        y: 65,
                        width: 133,
                        height: 64,
                    },
                    "9:30".to_string(),
                    95.0,
                ),
                (
                    Bounds {
                        x: 520,
                        y: 2360,
                        width: 90,
                        height: 44,
                    },
                    "OK".to_string(),
                    85.0,
                ),
                (
                    Bounds {
                        x: 40,
                        y: 200,
                        width: 44,
                        height: 44,
                    },
                    "=".to_string(),
                    84.0,
                ),
                (
                    Bounds {
                        x: 60,
                        y: 500,
                        width: 700,
                        height: 68,
                    },
                    "Big Heading".to_string(),
                    96.0,
                ),
                (
                    Bounds {
                        x: 60,
                        y: 578,
                        width: 700,
                        height: 34,
                    },
                    "Small subtitle caption".to_string(),
                    94.0,
                ),
            ],
            &[(
                Bounds {
                    x: 38,
                    y: 198,
                    width: 48,
                    height: 48,
                },
                88.0,
                "icon_button",
            )],
            1206,
            2622,
            false,
            "aether-ui-omega",
        );
        assert!(
            !misc.iter().any(|e| e.label == "9:30"),
            "Dynamic Island clock must be dropped"
        );
        assert!(
            misc.iter().any(|e| e.label == "OK"),
            "bottom bar OK button must be kept"
        );
        assert!(
            misc.iter()
                .any(|e| e.label == "ICON" && e.role == "icon_button"),
            "hamburger '=' must become ICON"
        );
        assert!(
            misc.iter().any(|e| e.label == "Big Heading"),
            "heading must stay distinct from smaller subtitle"
        );
        assert!(misc.iter().any(|e| e.label == "Small subtitle caption"));
    }

    #[test]
    fn discover_ort_dylib_candidates_prefers_newest_versioned_so_and_falls_back_to_default() {
        let empty = tempfile::tempdir().unwrap();
        let fallback_only = discover_ort_dylib_candidates_in_dirs(&[empty.path().to_path_buf()]);
        assert_eq!(fallback_only.len(), 1);
        assert!(fallback_only[0].contains("onnxruntime"));

        #[cfg(target_os = "linux")]
        {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("libonnxruntime.so.1.19.0"), b"old").unwrap();
            std::fs::write(dir.path().join("libonnxruntime.so.1.23.2"), b"new").unwrap();
            std::fs::write(dir.path().join("libonnxruntime.so"), b"unversioned").unwrap();
            std::fs::write(dir.path().join("libother.so"), b"ignore").unwrap();

            let cands = discover_ort_dylib_candidates_in_dirs(&[dir.path().to_path_buf()]);
            assert!(
                cands[0].ends_with("libonnxruntime.so.1.23.2"),
                "got {cands:?}"
            );
            assert!(
                cands[1].ends_with("libonnxruntime.so.1.19.0"),
                "got {cands:?}"
            );
            assert!(cands[2].ends_with("libonnxruntime.so"), "got {cands:?}");
            assert_eq!(cands.last().map(String::as_str), Some("libonnxruntime.so"));
            assert!(!cands.iter().any(|c| c.contains("libother")));
        }
    }

    #[test]
    fn filters_ipad_landscape_status_bar_while_keeping_app_content() {
        let text_items = vec![
            (
                Bounds {
                    x: 36,
                    y: 19,
                    width: 117,
                    height: 26,
                },
                "오전2:35".to_string(),
                99.5,
            ),
            (
                Bounds {
                    x: 2092,
                    y: 19,
                    width: 128,
                    height: 24,
                },
                "QVPN".to_string(),
                68.6,
            ),
            (
                Bounds {
                    x: 1673,
                    y: 951,
                    width: 127,
                    height: 132,
                },
                "7".to_string(),
                98.0,
            ),
        ];
        let els = fuse_text_and_icons_with_roles(&text_items, &[], 2360, 1640, false, "aether");
        let labels: Vec<&str> = els.iter().map(|e| e.label.as_str()).collect();
        assert!(
            !labels.contains(&"오전2:35") && !labels.contains(&"QVPN"),
            "iPad landscape status bar should be filtered out: {labels:?}"
        );
        assert!(
            labels.contains(&"7"),
            "app UI content must be preserved: {labels:?}"
        );
    }

    #[test]
    fn reclassifies_isolated_false_positive_keyboard_keys_while_preserving_real_keyboard_cluster() {
        // Case 1: Isolated false-positive `keyboard_key` detections on a portrait app screen
        // (top header button, wide account-switcher row, single small icon) must be reclassified.
        let text_items = vec![
            (
                Bounds {
                    x: 40,
                    y: 260,
                    width: 240,
                    height: 60,
                },
                "minpeterx".to_string(),
                98.0,
            ),
            (
                Bounds {
                    x: 120,
                    y: 1620,
                    width: 300,
                    height: 55,
                },
                "dev_account".to_string(),
                97.0,
            ),
        ];
        let icon_items = vec![
            (
                Bounds {
                    x: 32,
                    y: 250,
                    width: 280,
                    height: 80,
                },
                82.0,
                "keyboard_key",
            ),
            (
                Bounds {
                    x: 40,
                    y: 1590,
                    width: 1080,
                    height: 120,
                },
                75.0,
                "keyboard_key",
            ),
            (
                Bounds {
                    x: 1020,
                    y: 250,
                    width: 72,
                    height: 72,
                },
                79.0,
                "keyboard_key",
            ),
        ];
        let els = fuse_text_and_icons_with_roles(
            &text_items,
            &icon_items,
            1170,
            2532,
            false,
            "aether-ui-omega",
        );
        let header = els
            .iter()
            .find(|e| e.label == "minpeterx")
            .expect("header element");
        assert_eq!(header.role, "button");
        let row = els
            .iter()
            .find(|e| e.label == "dev_account")
            .expect("wide row element");
        assert_eq!(row.role, "list_row");
        assert!(
            !els.iter().any(|e| e.role == "keyboard_key"),
            "no isolated false positive should remain keyboard_key: {els:?}"
        );

        // Case 2: Real soft keyboard cluster (>= 4 keys in bottom half + spacebar) stays `keyboard_key`.
        let kb_texts = vec![
            (
                Bounds {
                    x: 20,
                    y: 1700,
                    width: 90,
                    height: 110,
                },
                "Q".to_string(),
                96.0,
            ),
            (
                Bounds {
                    x: 130,
                    y: 1700,
                    width: 90,
                    height: 110,
                },
                "W".to_string(),
                96.0,
            ),
            (
                Bounds {
                    x: 240,
                    y: 1700,
                    width: 90,
                    height: 110,
                },
                "E".to_string(),
                96.0,
            ),
            (
                Bounds {
                    x: 350,
                    y: 1700,
                    width: 90,
                    height: 110,
                },
                "R".to_string(),
                96.0,
            ),
            (
                Bounds {
                    x: 300,
                    y: 2150,
                    width: 560,
                    height: 110,
                },
                "space".to_string(),
                95.0,
            ),
        ];
        let kb_icons: Vec<(Bounds, f64, &str)> = kb_texts
            .iter()
            .map(|(b, _, _)| (*b, 85.0, "keyboard_key"))
            .collect();
        let kb_els = fuse_text_and_icons_with_roles(
            &kb_texts,
            &kb_icons,
            1170,
            2532,
            false,
            "aether-ui-omega",
        );
        for key_label in ["Q", "W", "E", "R", "space"] {
            let el = kb_els
                .iter()
                .find(|e| e.label == key_label)
                .unwrap_or_else(|| panic!("missing key {key_label}: {kb_els:?}"));
            assert_eq!(
                el.role, "keyboard_key",
                "key {key_label} should stay keyboard_key"
            );
        }
    }

    #[test]
    fn decode_dfine_raw_tail_xy_and_luma_appearance() {
        // 3 queries, 10-role Omega logits:
        // q0: high-conf button (logit 2.5 on idx 0, 1.0 on idx 1) -> kept
        // q1: tail-conf icon (logit -1.2 => sigmoid ~0.231 >= 0.15) -> kept
        // q2: noise (all logits -4.0 => sigmoid ~0.018 < 0.15) -> dropped
        let mut logits = vec![-5.0f32; 3 * 10];
        logits[0] = 2.5;
        logits[1] = 1.0;
        logits[10 + 2] = -1.2;
        logits[10 + 3] = -2.0;
        for c in 0..10 {
            logits[20 + c] = -4.0;
        }
        let boxes = vec![
            0.5f32, 0.5, 0.2, 0.1, // q0
            0.25, 0.25, 0.1, 0.1, // q1
            0.8, 0.8, 0.1, 0.1, // q2
        ];
        let raw = decode_dfine_raw_tail_xy(
            &logits,
            3,
            10,
            &boxes,
            640.0,
            640.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1000,
            2000,
            DEFAULT_VISION_RAW_TAIL_CONF,
            10,
        );
        assert_eq!(raw.len(), 2, "expected 2 boxes above tail conf: {raw:?}");
        assert!(raw[0].confidence > raw[1].confidence);
        assert_eq!(raw[0].role.as_str(), "button");
        assert_eq!(raw[0].role_probs.len(), 2);
        assert!(raw[1].confidence >= DEFAULT_VISION_RAW_TAIL_CONF);

        // Dark vs light luma classification.
        let dark = image::RgbImage::from_pixel(32, 32, image::Rgb([18, 20, 24]));
        let light = image::RgbImage::from_pixel(32, 32, image::Rgb([238, 240, 244]));
        assert_eq!(appearance_from_luma(compute_mean_luma_rgb(&dark)), "dark");
        assert_eq!(appearance_from_luma(compute_mean_luma_rgb(&light)), "light");
    }

    #[test]
    fn compute_dynamic_canvas_hw_matches_aether_v6_contract() {
        // iPhone 15 Pro (1179x2556) @768 -> 768x384 (H, W) stride-32 aligned
        assert_eq!(
            compute_dynamic_canvas_hw(1179, 2556, 768, 32, 160),
            (768, 384)
        );
        // Android 9:20 (1080x2400) @768 -> 768x352
        assert_eq!(
            compute_dynamic_canvas_hw(1080, 2400, 768, 32, 160),
            (768, 352)
        );
        // Desktop 16:9 (1920x1080) @768 -> 448x768
        assert_eq!(
            compute_dynamic_canvas_hw(1920, 1080, 768, 32, 160),
            (448, 768)
        );
        // iPhone 15 Pro Max (1290x2796) @640 -> 640x320
        assert_eq!(
            compute_dynamic_canvas_hw(1290, 2796, 640, 32, 160),
            (640, 320)
        );
        // Extreme narrow aspect clamps short side to min_side=160
        assert_eq!(
            compute_dynamic_canvas_hw(2000, 100, 768, 32, 160),
            (160, 768)
        );
    }

    #[test]
    fn lut_packers_match_scalar_reference_normal_and_dark() {
        let w = 7usize;
        let h = 5usize;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 37 + y * 19) % 256) as u8);
                rgb.push(((x * 13 + y * 53 + 7) % 256) as u8);
                rgb.push(((x * 71 + y * 29 + 11) % 256) as u8);
            }
        }
        let gamma_lut = &*DARK_MODE_GAMMA_LUT;

        for gamma_lift in [false, true] {
            // 1. Letterbox packer (new_w=7, new_h=5 into 11x9 with pad_x=2, pad_y=2)
            let mut lb = Vec::new();
            pack_letterbox_nchw_f32(&rgb, w, h, 11, 9, 2, 2, gamma_lift, &mut lb);
            let hw = 11 * 9;
            assert_eq!(lb.len(), 3 * hw);
            let pad_val = 114.0f32 / 255.0;
            // Corner pixel is gray padding
            assert!((lb[0] - pad_val).abs() < 1e-6);
            assert!((lb[hw] - pad_val).abs() < 1e-6);
            assert!((lb[2 * hw] - pad_val).abs() < 1e-6);
            // Interior pixels match scalar reference
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = (y + 2) * 11 + (x + 2);
                    let r = if gamma_lift {
                        gamma_lut[usize::from(rgb[s])]
                    } else {
                        rgb[s]
                    };
                    let g = if gamma_lift {
                        gamma_lut[usize::from(rgb[s + 1])]
                    } else {
                        rgb[s + 1]
                    };
                    let b = if gamma_lift {
                        gamma_lut[usize::from(rgb[s + 2])]
                    } else {
                        rgb[s + 2]
                    };
                    assert!((lb[d] - f32::from(r) / 255.0).abs() < 1e-6);
                    assert!((lb[hw + d] - f32::from(g) / 255.0).abs() < 1e-6);
                    assert!((lb[2 * hw + d] - f32::from(b) / 255.0).abs() < 1e-6);
                }
            }

            // 2. Direct RGB packer
            let mut flat = Vec::new();
            pack_rgb_nchw_f32(&rgb, w * h, gamma_lift, &mut flat);
            assert_eq!(flat.len(), 3 * w * h);
            for i in 0..(w * h) {
                let r = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3])]
                } else {
                    rgb[i * 3]
                };
                let g = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3 + 1])]
                } else {
                    rgb[i * 3 + 1]
                };
                let b = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3 + 2])]
                } else {
                    rgb[i * 3 + 2]
                };
                assert!((flat[i] - f32::from(r) / 255.0).abs() < 1e-6);
                assert!((flat[w * h + i] - f32::from(g) / 255.0).abs() < 1e-6);
                assert!((flat[2 * w * h + i] - f32::from(b) / 255.0).abs() < 1e-6);
            }

            // 3. DBNet BGR packer
            let mut db = Vec::new();
            pack_dbnet_bgr_nchw_f32(&rgb, w * h, gamma_lift, &mut db);
            assert_eq!(db.len(), 3 * w * h);
            for i in 0..(w * h) {
                let r = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3])]
                } else {
                    rgb[i * 3]
                };
                let g = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3 + 1])]
                } else {
                    rgb[i * 3 + 1]
                };
                let b = if gamma_lift {
                    gamma_lut[usize::from(rgb[i * 3 + 2])]
                } else {
                    rgb[i * 3 + 2]
                };
                let eb = (f32::from(b) / 255.0 - DBNET_MEAN[0]) / DBNET_STD[0];
                let eg = (f32::from(g) / 255.0 - DBNET_MEAN[1]) / DBNET_STD[1];
                let er = (f32::from(r) / 255.0 - DBNET_MEAN[2]) / DBNET_STD[2];
                assert!((db[i] - eb).abs() < 1e-6);
                assert!((db[w * h + i] - eg).abs() < 1e-6);
                assert!((db[2 * w * h + i] - er).abs() < 1e-6);
            }
        }
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn simd_resize_and_crop_match_image_triangle_filter() {
        use image::imageops::FilterType;

        let mut img = image::RgbImage::new(240, 360);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let r = ((x * 255) / 240) as u8;
            let g = ((y * 255) / 360) as u8;
            let b = (((x + y) * 127) / 600) as u8;
            *px = image::Rgb([r, g, b]);
        }

        let mut resizer = fast_image_resize::Resizer::new();
        let mut buf = Vec::new();

        // Full-frame resize parity
        resize_rgb_bilinear_into(&mut resizer, &img, 80, 120, None, &mut buf).unwrap();
        let ref_img = image::imageops::resize(&img, 80, 120, FilterType::Triangle);
        assert_eq!(buf.len(), ref_img.as_raw().len());
        let max_diff_full = buf
            .iter()
            .zip(ref_img.as_raw().iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff_full <= 2,
            "full SIMD resize max pixel diff {max_diff_full} exceeded tolerance"
        );

        // Single-pass crop+resize parity (PP-OCRv5 Rec path)
        let (cx, cy, cw, ch) = (32, 80, 160, 44);
        resize_rgb_bilinear_into(
            &mut resizer,
            &img,
            174,
            48,
            Some((cx, cy, cw, ch)),
            &mut buf,
        )
        .unwrap();
        let ref_crop = image::imageops::crop_imm(&img, cx, cy, cw, ch).to_image();
        let ref_crop_resized = image::imageops::resize(&ref_crop, 174, 48, FilterType::Triangle);
        assert_eq!(buf.len(), ref_crop_resized.as_raw().len());
        let max_diff_crop = buf
            .iter()
            .zip(ref_crop_resized.as_raw().iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff_crop <= 2,
            "crop+resize SIMD max pixel diff {max_diff_crop} exceeded tolerance"
        );
    }
}
