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
/// Immutable Hugging Face commit for `minpeter/aether` (Apache-2.0, Aether v3.1 release).
pub const PINNED_AETHER_COMMIT: &str = "5af4a28e674303cd26e97a0d55dfd34fd2d18740";
pub const PINNED_AETHER_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/5af4a28e674303cd26e97a0d55dfd34fd2d18740/aether-s-v1.onnx";
pub const PINNED_AETHER_S_SHA256: &str =
    "7e98b625eaadb09096294d953d7da434d8f9b7b66dad066f62d1b2443087b323";
pub const PINNED_AETHER_OMEGA_S_URL: &str = "https://huggingface.co/minpeter/aether/resolve/5af4a28e674303cd26e97a0d55dfd34fd2d18740/aether-omega-s-v2.onnx";
pub const PINNED_AETHER_OMEGA_S_SHA256: &str =
    "502a02377023a8429731950b81577ea6533d351341fa4b45741437a1ffa589df";
pub const PINNED_AETHER_NANO_URL: &str = "https://huggingface.co/minpeter/aether/resolve/5af4a28e674303cd26e97a0d55dfd34fd2d18740/aether-nano-v1.onnx";
pub const PINNED_AETHER_NANO_SHA256: &str =
    "74e713034f211ac3ac1f5c57cf57e149169237c1b944c9e6dd6eba6e309aa8d2";
pub const MAX_VISION_MODEL_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_MODEL_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;
pub const AETHER_UI_DETECT_FILENAME: &str = "aether_ui_detect.onnx";
pub const AETHER_UI_OMEGA_FILENAME: &str = "aether_ui_omega_detect.onnx";
pub const AETHER_UI_CONF_ENV: &str = "AGENT_IPHONE_AETHER_CONF";
/// Calibrated default confidence threshold for single-class `AetherUI-v3.1` models
/// (empirically Pareto-optimal `0.60` for `aether-nano-v1` in 50-trial real E2E iPhone-use runs).
pub const DEFAULT_AETHER_UI_CONF: f32 = 0.60;
/// Calibrated default confidence threshold for 10-role semantic `AetherUI-Omega` models.
pub const DEFAULT_AETHER_UI_OMEGA_CONF: f32 = 0.48;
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
pub const ICON_CLS_SUBDIR: &str = "icon_cls";
pub const ICON_CLS_MODEL_FILENAME: &str = "visual.onnx";
pub const ICON_CLS_PROTOTYPES_FILENAME: &str = "icon_prototypes.json";
pub const DEFAULT_ICON_CLS_MIN_SIMILARITY: f32 = 0.25;
pub const ICON_CLS_MIN_MARGIN: f32 = 0.025;
pub const OCR_DET_FILENAME: &str = "ocr_det.onnx";
pub const KOREAN_REC_FILENAME: &str = "korean_rec.onnx";
pub const KOREAN_DICT_FILENAME: &str = "korean_dict.txt";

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

/// Build the ordered list of commit-pinned `minpeter/aether` UI detector download specs
/// (`aether-nano-v1.onnx` -> `aether_ui_detect.onnx`, `aether-omega-s-v2.onnx` ->
/// `aether_ui_omega_detect.onnx`) for AX-aware dual-slot automatic routing.
pub fn aether_model_specs(
    base_url: Option<&str>,
    expected_sha256: Option<&std::collections::HashMap<String, String>>,
    skip_sha256: bool,
) -> Vec<ModelDownloadSpec> {
    let custom_base = base_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    AETHER_ARTIFACTS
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

fn download_specs_into_dir(
    target_dir: Option<&Path>,
    specs: Vec<ModelDownloadSpec>,
) -> crate::error::VisionResult<Vec<ModelDownloadOutcome>> {
    use crate::error::VisionError;
    use std::time::Duration;

    let dir = target_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(resolve_vision_cache_dir);
    std::fs::create_dir_all(&dir)?;

    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = config.into();

    let mut outcomes = Vec::with_capacity(specs.len());
    for spec in specs {
        let dest_path = dir.join(&spec.filename);
        if dest_path.is_file() {
            let existing_bytes = std::fs::read(&dest_path)?;
            let existing_sha = vision_sha256_hex(&existing_bytes);
            let hash_matches = match spec.expected_sha256.as_deref() {
                None => true,
                Some(exp) => cached_digest_matches(&spec.filename, exp, &existing_sha),
            };
            if hash_matches {
                if let Ok(meta) = std::fs::metadata(&dest_path)
                    && let Some(key) = FileStatKey::from_metadata(&meta)
                {
                    record_verified_digest(dest_path.clone(), key, existing_sha.clone());
                }
                outcomes.push(ModelDownloadOutcome {
                    filename: spec.filename,
                    path: dest_path,
                    size_bytes: existing_bytes.len() as u64,
                    sha256: existing_sha,
                    skipped_existing: true,
                });
                continue;
            }
        }

        let mut resp = agent.get(&spec.url).call().map_err(|e| {
            VisionError::Execution(format!(
                "HTTP request failed downloading vision model {} from {}: {e}",
                spec.filename, spec.url
            ))
        })?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(VisionError::Execution(format!(
                "HTTP {status} downloading vision model {} from {}",
                spec.filename, spec.url
            )));
        }

        let bytes = resp
            .body_mut()
            .with_config()
            .limit(MAX_MODEL_DOWNLOAD_BYTES.min(MAX_VISION_MODEL_BYTES))
            .read_to_vec()
            .map_err(|e| {
                VisionError::Execution(format!(
                    "failed reading vision model {} body from {}: {e}",
                    spec.filename, spec.url
                ))
            })?;

        let actual_sha = vision_sha256_hex(&bytes);
        if let Some(ref expected) = spec.expected_sha256 {
            if &actual_sha != expected {
                return Err(VisionError::Execution(format!(
                    "SHA-256 mismatch for vision model {}: expected {expected}, got {actual_sha}",
                    spec.filename
                )));
            }
        }

        let tmp_path = unique_partial_path(&dir, &spec.filename);
        write_bytes_atomically_via_temp(&tmp_path, &dest_path, &bytes)?;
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
            size_bytes: bytes.len() as u64,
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

/// Canonical commit-pinned `minpeter/aether` v3.1 UI detector pair (Apache-2.0):
/// - `aether_ui_detect.onnx` (`aether-nano-v1.onnx`, 12.3 MB, 1-class, E2E Pareto #1: 90% success, 136 ms 4T CPU)
/// - `aether_ui_omega_detect.onnx` (`aether-omega-s-v2.onnx`, 31.5 MB, 10-role semantic for sparse/0-AX UIs)
const AETHER_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        filename: AETHER_UI_DETECT_FILENAME,
        url: PINNED_AETHER_NANO_URL,
        sha256: PINNED_AETHER_NANO_SHA256,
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

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(180)))
        .build()
        .new_agent();
    let mut response = agent.get(artifact.url).call().map_err(|err| {
        VisionError::Execution(format!("downloading {} failed: {err}", artifact.filename))
    })?;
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
    // Allow local icon-only caches to keep running ONNX icon detection (with Tesseract
    // text fallback inside `OnnxVisionEngine::extract`) without performing any network I/O.
    let ocr_check = ensure_ocr_models_local_only(cache_dir);
    let icon_ready = detect_vision_info(cache_dir).omniparser_cached;
    if let Err(err) = ocr_check
        && !icon_ready
    {
        return Err(err);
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

fn detect_vision_info_for_runtime(
    dir: &Path,
    onnx_enabled: bool,
    is_macos: bool,
) -> VisionRuntimeInfo {
    let active_detector = active_icon_detector_file(dir);
    let omni_ok = active_detector.is_some();
    let det_ok = dir.join(OCR_DET_FILENAME).is_file();
    let ko_rec_ok = dir.join(KOREAN_REC_FILENAME).is_file();
    let ko_dict_ok = dir.join(KOREAN_DICT_FILENAME).is_file();
    let ocr_models_cached = det_ok && ko_rec_ok && ko_dict_ok;
    let ocr_available = is_macos || (onnx_enabled && ocr_models_cached);
    let icon_detector_available = onnx_enabled && omni_ok;
    let available = ocr_available || icon_detector_available;
    let ocr_engine = if is_macos {
        Some("apple-vision".to_string())
    } else if onnx_enabled && ocr_models_cached {
        Some("ort-rapidocr".to_string())
    } else {
        None
    };
    let icon_detector = if onnx_enabled {
        active_detector.map(|(_, id)| id.to_string())
    } else {
        None
    };

    VisionRuntimeInfo {
        available,
        ocr_available,
        icon_detector_available,
        onnx_feature_enabled: onnx_enabled,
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
    detect_vision_info_for_runtime(&dir, cfg!(feature = "onnx"), cfg!(target_os = "macos"))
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
    let bytes = std::fs::read(source_onnx)?;
    let sha256 = vision_sha256_hex(&bytes);

    if dest_path.is_file()
        && let Ok(existing_sha) = sha256_file(&dest_path)
        && existing_sha == sha256
    {
        return Ok(ModelDownloadOutcome {
            filename: filename.to_string(),
            path: dest_path,
            size_bytes: bytes.len() as u64,
            sha256,
            skipped_existing: true,
        });
    }

    let tmp_path = unique_partial_path(&dir, filename);
    write_bytes_atomically_via_temp(&tmp_path, &dest_path, &bytes)?;
    if let Ok(dest_meta) = std::fs::metadata(&dest_path)
        && let Some(key) = FileStatKey::from_metadata(&dest_meta)
    {
        record_verified_digest(dest_path.clone(), key, sha256.clone());
    } else {
        invalidate_verified_digest(&dest_path);
    }

    Ok(ModelDownloadOutcome {
        filename: filename.to_string(),
        path: dest_path,
        size_bytes: bytes.len() as u64,
        sha256,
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
        let cb = cand.0;
        let c_area = (f64::from(cb.width.max(0)) * f64::from(cb.height.max(0))).max(1.0);
        let cx2 = cb.x + cb.width;
        let cy2 = cb.y + cb.height;
        let is_dup = kept.iter().any(|(kb, _, _)| {
            let ix1 = cb.x.max(kb.x);
            let iy1 = cb.y.max(kb.y);
            let ix2 = cx2.min(kb.x + kb.width);
            let iy2 = cy2.min(kb.y + kb.height);
            if ix2 <= ix1 || iy2 <= iy1 {
                return false;
            }
            let inter = f64::from(ix2 - ix1) * f64::from(iy2 - iy1);
            let k_area = (f64::from(kb.width.max(0)) * f64::from(kb.height.max(0))).max(1.0);
            let union = (c_area + k_area - inter).max(1.0);
            let iou = inter / union;
            if iou >= iou_threshold {
                return true;
            }
            let min_area = c_area.min(k_area);
            let max_area = c_area.max(k_area);
            inter / min_area >= nested_threshold && (max_area / min_area) <= 2.4
        });
        if !is_dup {
            kept.push(cand);
        }
    }
    kept
}

/// Decode NMS-free D-FINE / AetherUI outputs (`logits [Q, C]` + `pred_boxes [Q, 4]` normalized `(cx, cy, w, h)`)
/// back through the letterbox transform into original image pixel `(Bounds, confidence_pct, semantic_role)`.
///
/// Applies lightweight IoU + concentric-box deduplication ([`dedup_ui_boxes_with_roles`]) so dual
/// Micro/Macro queries firing on the same control never emit overlapping Set-of-Mark badges.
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
    if num_queries == 0
        || num_classes == 0
        || scale <= 0.0
        || logits.len() < num_queries * num_classes
        || pred_boxes.len() < num_queries * 4
    {
        return Vec::new();
    }
    let mut out = Vec::new();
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
        let prob = 1.0 / (1.0 + (-max_logit.clamp(-20.0, 20.0)).exp());
        if prob < min_conf {
            continue;
        }
        let b = &pred_boxes[q * 4..(q + 1) * 4];
        let cx = b[0] * input_size;
        let cy = b[1] * input_size;
        let bw = b[2] * input_size;
        let bh = b[3] * input_size;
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
                (f64::from(prob) * 1000.0).round() / 10.0,
                semantic_role_for_class(best_cls, num_classes),
            ));
        }
    }
    dedup_ui_boxes_with_roles(out, DEFAULT_AETHER_DEDUP_IOU, DEFAULT_AETHER_DEDUP_NESTED)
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

/// Resolve static square spatial input size from an ONNX NCHW input shape (`[N, C, H, W]`),
/// falling back to `default_size` when dynamic (`<= 0`) or out of range.
pub fn resolve_onnx_input_size(dims: &[i64], default_size: u32) -> u32 {
    dims.get(2)
        .copied()
        .filter(|&d| d > 0 && d <= 2048)
        .map(|d| d as u32)
        .unwrap_or(default_size)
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

/// Returns `true` when an OCR string looks like icon-row symbol soup (e.g. `"o Q 0 → A i :"`
/// hallucinated across a toolbar of pure icons) rather than real text.
///
/// Conservative by design: protects all Hangul/CJK text, any 3+ letter word, any 3+ digit
/// number, pure numeric keypads (`"1 2 3"`), and short 1–2 token labels (`"2 >"`, `"127.0.0.1"`).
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
        // Also catch compact 2-token icon-row hallucinations glued by geometric/arrow glyphs
        // such as `"0 □→A"` (multiple non-ASCII graphic symbols, no real 3+ char words/numbers).
        let non_ascii_symbols = trimmed
            .chars()
            .filter(|c| !c.is_ascii() && !c.is_alphanumeric() && !c.is_whitespace())
            .count();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        return tokens.len() == 2 && non_ascii_symbols >= 2 && alnum_chars <= 3;
    }
    // Preserve numeric keypads / sequences like "1 2 3" or "4 5 6".
    if tokens
        .iter()
        .all(|t| t.chars().all(|c| c.is_ascii_digit()))
    {
        return false;
    }
    let short_alnum_tokens = tokens
        .iter()
        .filter(|t| t.chars().filter(|c| c.is_alphanumeric()).count() <= 1)
        .count();
    short_alnum_tokens * 10 >= tokens.len() * 7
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
    let status_bar_y = if is_tall {
        (f64::from(image_height) * 0.050) as i32
    } else {
        0
    };
    let top_clock_y = if is_tall {
        (f64::from(image_height) * 0.033) as i32
    } else {
        0
    };
    let home_bar_y = if is_tall {
        (f64::from(image_height) * 0.978) as i32
    } else {
        image_height
    };

    struct Item {
        bounds: Bounds,
        label: String,
        confidence: f64,
        role: String,
        source: String,
    }

    let mut cleaned_texts: Vec<Item> = Vec::new();
    for (bounds, label, conf) in text_items {
        let (cx, cy) = bounds.center();
        if is_tall && cy < top_clock_y {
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
        if is_tall && cy >= (f64::from(image_height) * 0.89) as i32 {
            let has_hangul = label.chars().any(is_hangul);
            let alpha_cnt = label.chars().filter(|c| c.is_alphabetic()).count();
            if !has_hangul && alpha_cnt <= 2 && *conf < 92.0 {
                continue;
            }
        }
        if BOGUS_RE.is_match(label) && *conf < 75.0 {
            continue;
        }
        let trimmed = BULLET_RE.replace(label, "").trim().to_string();
        let clean_lbl = if trimmed.is_empty() {
            label.clone()
        } else {
            trimmed
        };
        cleaned_texts.push(Item {
            bounds: *bounds,
            label: clean_lbl,
            confidence: *conf,
            role: "text".to_string(),
            source: "rapidocr".to_string(),
        });
    }

    // Drop wide symbol-soup OCR spans (e.g. "o Q 0 → A i :" merged across a pure-icon toolbar)
    // whenever >= 2 distinct smaller UI icon detections sit inside them, so individual icons
    // are preserved as separate `@eN` targets instead of collapsed into one fake text box.
    cleaned_texts.retain(|t_item| {
        let tb = t_item.bounds;
        if tb.height <= 0 || tb.width * 10 < tb.height * 22 {
            return true;
        }
        if !is_symbol_soup_ocr_label(&t_item.label) {
            return true;
        }
        let pad = 10;
        let max_child_w = (tb.width * 6) / 10;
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

    // Precompute center-y anchors for horizontal icon/action-bar row alignment
    // (candidate icon-sized boxes down to 10% confidence + short numeric counters).
    let mut row_anchor_ys: Vec<i32> = Vec::new();
    for (ibounds, icon_conf, _) in icon_items {
        let (_, icy) = ibounds.center();
        if ibounds.width > max_icon_w || ibounds.height > max_icon_h {
            continue;
        }
        if is_tall && (icy < status_bar_y || icy > home_bar_y) {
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

    let mut pure_icons: Vec<Item> = Vec::new();
    for (ibounds, icon_conf, raw_role) in icon_items {
        let role = if raw_role.trim().is_empty() {
            "button"
        } else {
            *raw_role
        };
        let (_, icy) = ibounds.center();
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
        if is_tall && (icy < status_bar_y || icy > home_bar_y) {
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

        if overlapping.len() == 1 {
            let t_item = &mut cleaned_texts[overlapping[0]];
            if is_icon_sized(ibounds) && SHORT_COUNT_RE.is_match(t_item.label.trim()) {
                pure_icons.push(Item {
                    bounds: *ibounds,
                    label: "ICON".to_string(),
                    confidence: *icon_conf,
                    role: role.to_string(),
                    source: icon_source.to_string(),
                });
                continue;
            }
            let max_pill_w = if is_aether || is_wide_semantic_role(role) {
                max_wide_control_w
            } else {
                (f64::from(image_width) * 0.44) as i32
            };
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
            continue;
        }
        // Avoid emitting unlabeled full-width generic boxes as "ICON" unless they carry a
        // specific non-button semantic role (e.g., search_field / switch / media_map_control).
        if ibounds.width > max_icon_w && !is_wide_semantic_role(role) {
            continue;
        }
        pure_icons.push(Item {
            bounds: *ibounds,
            label: "ICON".to_string(),
            confidence: *icon_conf,
            role: role.to_string(),
            source: icon_source.to_string(),
        });
    }

    cleaned_texts.sort_by_key(|it| (it.bounds.y, it.bounds.x));
    let mut merged: Vec<Item> = Vec::new();
    let min_wrap_w = (f64::from(image_width) * 0.44) as i32;
    let max_left_delta = ((f64::from(image_width) * 0.025) as i32).max(16);
    let max_v_gap = ((f64::from(image_height) * 0.008) as i32).max(12);
    let max_line_h = ((f64::from(image_height) * 0.032) as i32).max(24);

    for item in cleaned_texts {
        if item.role == "text" {
            if let Some(prev) = merged.last_mut() {
                let pb = prev.bounds;
                let cb = item.bounds;
                let v_gap = cb.y - (pb.y + pb.height);
                if prev.role == "text"
                    && pb.width >= min_wrap_w
                    && (-10..=max_v_gap).contains(&v_gap)
                    && (cb.x - pb.x).abs() <= max_left_delta
                    && cb.height <= max_line_h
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
                    prev.label = format!("{} {}", prev.label, item.label).trim().to_string();
                    prev.confidence =
                        (((prev.confidence + item.confidence) * 0.5) * 10.0).round() / 10.0;
                    continue;
                }
            }
        }
        merged.push(item);
    }

    // Deduplicate overlapping pure-icon boxes (regardless of detector family) so VLM Set-of-Mark
    // screenshots never render nested duplicate badges over the same button or switch.
    pure_icons.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.bounds.y.cmp(&b.bounds.y))
            .then_with(|| a.bounds.x.cmp(&b.bounds.x))
    });
    let mut dedup_icons: Vec<Item> = Vec::with_capacity(pure_icons.len());
    for cand in pure_icons {
        let cb = cand.bounds;
        let c_area = (f64::from(cb.width.max(0)) * f64::from(cb.height.max(0))).max(1.0);
        let cx2 = cb.x + cb.width;
        let cy2 = cb.y + cb.height;
        let is_dup = dedup_icons.iter().any(|kept| {
            let kb = kept.bounds;
            let ix1 = cb.x.max(kb.x);
            let iy1 = cb.y.max(kb.y);
            let ix2 = cx2.min(kb.x + kb.width);
            let iy2 = cy2.min(kb.y + kb.height);
            if ix2 <= ix1 || iy2 <= iy1 {
                return false;
            }
            let inter = f64::from(ix2 - ix1) * f64::from(iy2 - iy1);
            let k_area = (f64::from(kb.width.max(0)) * f64::from(kb.height.max(0))).max(1.0);
            let union = (c_area + k_area - inter).max(1.0);
            let iou = inter / union;
            let min_area = c_area.min(k_area);
            let max_area = c_area.max(k_area);
            iou >= DEFAULT_AETHER_DEDUP_IOU
                || (inter / min_area >= DEFAULT_AETHER_DEDUP_NESTED && (max_area / min_area) <= 2.4)
        });
        if !is_dup {
            dedup_icons.push(cand);
        }
    }

    merged.extend(dedup_icons);
    let row_band = ((f64::from(image_height) * 0.014).round() as i32).max(16);
    merged.sort_by_key(|it| (it.bounds.y / row_band, it.bounds.x));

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
            let is_white_thumb = luma >= 215.0 && chroma <= 32;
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

    // Chromatic ON track (green/blue/orange/teal). Guard against a non-switch colored icon
    // whose bright part is strongly on the left when chroma is borderline.
    if accent_ratio >= 0.18
        && !(left_bright_ratio > right_bright_ratio + 0.25 && accent_ratio < 0.30)
    {
        return Some(true);
    }

    // Achromatic OFF track (light gray or dark gray track with bright white thumb on the left).
    if accent_ratio <= 0.06
        && (left_bright_ratio > right_bright_ratio + 0.08 || left_luma > right_luma + 10.0)
    {
        return Some(false);
    }

    // High-contrast monochrome ON switch (explicit switch role, white thumb on the right).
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

    // Snapshot non-switch text labels before mutating so we can pair each right-aligned switch
    // with its left row label cleanly.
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
        let switch_shaped_right_pill = unlabeled
            && b.x >= img_w / 2
            && b.y >= min_y
            && b.y + b.height <= max_y
            && b.height >= 16
            && b.height <= max_switch_h
            && b.width * 10 >= b.height * 13
            && b.width * 10 <= b.height * 28;

        if !explicit_switch && !switch_shaped_right_pill {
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
            let sw_cy = b.center().1;
            let max_dy = ((f64::from(b.height) * 0.75).round() as i32).max(28);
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
                    // Fallback for full-row card containers that wrap both the row label on the
                    // left and the switch pill on the right (e.g. iOS Settings "Show Notifications").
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
        }
    }
}

#[cfg(any(feature = "onnx", test))]
static DARK_MODE_GAMMA_LUT: LazyLock<[u8; 256]> = LazyLock::new(|| build_gamma_lut(0.60));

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

#[cfg(any(feature = "onnx", test))]
fn maybe_gamma_lift_dark_mode(img: &image::RgbImage) -> Option<image::RgbImage> {
    if compute_subsampled_mean_luma(img) >= 85.0 {
        return None;
    }
    let lut = &*DARK_MODE_GAMMA_LUT;
    let (w, h) = img.dimensions();
    let lifted: Vec<u8> = img.as_raw().iter().map(|&b| lut[usize::from(b)]).collect();
    image::RgbImage::from_raw(w, h, lifted)
}

#[cfg(any(feature = "onnx", test))]
fn border_median_rgb(img: &image::RgbImage) -> [u8; 3] {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return [0, 0, 0];
    }
    let cap = (2 * (w as usize + h as usize)).max(4);
    let mut rs = Vec::with_capacity(cap);
    let mut gs = Vec::with_capacity(cap);
    let mut bs = Vec::with_capacity(cap);
    let mut push_px = |x: u32, y: u32| {
        let p = img.get_pixel(x, y);
        rs.push(p[0]);
        gs.push(p[1]);
        bs.push(p[2]);
    };
    for x in 0..w {
        push_px(x, 0);
        if h > 1 {
            push_px(x, h - 1);
        }
    }
    for y in 1..h.saturating_sub(1) {
        push_px(0, y);
        if w > 1 {
            push_px(w - 1, y);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    [rs[mid], gs[mid], bs[mid]]
}

#[cfg(any(feature = "onnx", test))]
fn split_wide_component_x(
    data: &[f32],
    map_w: usize,
    x_range: (usize, usize),
    y_range: (usize, usize),
    valley_thresh: f32,
    min_valley_cols: usize,
) -> Vec<(usize, usize)> {
    let (min_x, max_x) = x_range;
    let (min_y, max_y) = y_range;
    let width = max_x - min_x + 1;
    let mut is_low = vec![false; width];
    for (i, x) in (min_x..=max_x).enumerate() {
        let mut col_max = 0.0f32;
        for y in min_y..=max_y {
            col_max = col_max.max(data[y * map_w + x]);
        }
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
            if i - start >= min_valley_cols {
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
    let mut visited = vec![false; map_h * map_w];
    let mut queue = VecDeque::new();
    let sx = full_w as f32 / map_w as f32;
    let sy = full_h as f32 / map_h as f32;
    let mut boxes = Vec::new();

    for start_y in 0..map_h {
        for start_x in 0..map_w {
            let start_idx = start_y * map_w + start_x;
            if visited[start_idx] || data[start_idx] < thresh {
                continue;
            }
            visited[start_idx] = true;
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
                        if !visited[nidx] && data[nidx] >= thresh {
                            visited[nidx] = true;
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

            let spans = if bw / bh > 4.0 {
                split_wide_component_x(data, map_w, (min_x, max_x), (min_y, max_y), 0.45, 2)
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
                        if data[y * map_w + x] >= thresh {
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

                // DBNet unclip expansion proportional to line height
                let pad_y = (seg_bh * 0.40).clamp(2.0, 24.0);
                let pad_x = (seg_bh * 0.25).clamp(2.0, 12.0);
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

    boxes.sort_by_key(|b| (b.y / 24, b.x));
    boxes
}

#[cfg(any(feature = "onnx", test))]
fn ctc_valid_steps(rec_w: u32, max_w: usize, seq_len: usize) -> usize {
    if seq_len == 0 || max_w == 0 {
        return 0;
    }
    (((rec_w as usize) * seq_len).div_ceil(max_w) + 1).min(seq_len)
}

#[cfg(any(feature = "onnx", test))]
fn accept_rec_token(trimmed: &str, avg_conf: f64) -> bool {
    if trimmed.is_empty() || avg_conf < 45.0 {
        return false;
    }
    let has_hangul = trimmed.chars().any(is_hangul);
    has_hangul || trimmed.chars().count() > 2 || avg_conf >= 72.0
}

#[cfg(any(feature = "onnx", test))]
fn is_icon_placeholder_label(label: &str) -> bool {
    let trimmed = label.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("ICON")
        || !trimmed.chars().any(char::is_alphanumeric)
}

#[cfg(any(feature = "onnx", test))]
fn prepare_icon_cls_crop(
    rgb: &image::RgbImage,
    bounds: &Bounds,
    offset_x: i32,
    offset_y: i32,
    target_size: u32,
) -> Option<image::RgbImage> {
    let (full_w, full_h) = rgb.dimensions();
    if full_w == 0 || full_h == 0 || bounds.width <= 0 || bounds.height <= 0 {
        return None;
    }
    let pad_x = ((bounds.width as f32) * 0.15).round() as i32;
    let pad_y = ((bounds.height as f32) * 0.15).round() as i32;
    let lx1 = (bounds.x - offset_x - pad_x).clamp(0, full_w.saturating_sub(1) as i32) as u32;
    let ly1 = (bounds.y - offset_y - pad_y).clamp(0, full_h.saturating_sub(1) as i32) as u32;
    let lx2 = (bounds.x + bounds.width - offset_x + pad_x).clamp(0, full_w as i32) as u32;
    let ly2 = (bounds.y + bounds.height - offset_y + pad_y).clamp(0, full_h as i32) as u32;
    if lx2 <= lx1 + 4 || ly2 <= ly1 + 4 {
        return None;
    }

    let crop = image::imageops::crop_imm(rgb, lx1, ly1, lx2 - lx1, ly2 - ly1).to_image();
    let (cw, ch) = crop.dimensions();
    let square = if cw == ch {
        crop
    } else {
        let side = cw.max(ch);
        let bg = image::Rgb(border_median_rgb(&crop));
        let mut canvas = image::RgbImage::from_pixel(side, side, bg);
        let ox = (side - cw) / 2;
        let oy = (side - ch) / 2;
        image::imageops::overlay(&mut canvas, &crop, i64::from(ox), i64::from(oy));
        canvas
    };
    Some(image::imageops::resize(
        &square,
        target_size,
        target_size,
        image::imageops::FilterType::Triangle,
    ))
}

#[cfg(any(feature = "onnx", test))]
fn select_icon_cls_label<'a>(
    sims: &[f32],
    labels: &'a [String],
    min_similarity: f32,
    min_margin: f32,
) -> Option<(&'a str, f32)> {
    if sims.is_empty() || sims.len() != labels.len() {
        return None;
    }
    let mut best_c = 0usize;
    let mut best_sim = f32::NEG_INFINITY;
    let mut second_sim = f32::NEG_INFINITY;
    for (c, &sim) in sims.iter().enumerate() {
        if sim > best_sim {
            second_sim = best_sim;
            best_sim = sim;
            best_c = c;
        } else if sim > second_sim {
            second_sim = sim;
        }
    }
    let margin_ok = second_sim == f32::NEG_INFINITY || (best_sim - second_sim) >= min_margin;
    if best_sim >= min_similarity && margin_ok {
        let label = labels[best_c].as_str();
        if label.starts_with("__reject") {
            return None;
        }
        return Some((label, best_sim));
    }
    None
}

#[cfg(any(feature = "onnx", test))]
const SMALL_FINGERPRINT_HASH_MAX_BYTES: u64 = 1024 * 1024;

#[cfg(any(feature = "onnx", test))]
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
const ICON_CLS_WATCHED_FILES: [&str; 2] = [ICON_CLS_MODEL_FILENAME, ICON_CLS_PROTOTYPES_FILENAME];

#[cfg(any(feature = "onnx", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ArtifactFileFingerprint {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    unix_identity: (u64, i64, i64),
    digest: Option<String>,
}

#[cfg(any(feature = "onnx", test))]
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
    let digest = FileStatKey::from_metadata(&meta)
        .and_then(|key| lookup_verified_digest(path, key))
        .or_else(|| {
            if len <= SMALL_FINGERPRINT_HASH_MAX_BYTES || modified.is_none() {
                sha256_file(path).ok()
            } else {
                None
            }
        });
    Some(ArtifactFileFingerprint {
        len,
        modified,
        #[cfg(unix)]
        unix_identity,
        digest,
    })
}

#[cfg(any(feature = "onnx", test))]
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

#[cfg(any(feature = "onnx", test))]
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
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    use crate::error::{VisionError, VisionResult};
    use crate::ocr::{Bounds, OcrEngine, OcrOptions, TesseractEngine, UiElement};
    use crate::onnx_vision::{
        AETHER_UI_DETECT_FILENAME, AETHER_UI_OMEGA_FILENAME, CacheDirFingerprint,
        DEFAULT_DFINE_CONF, DFINE_ICON_DETECT_FILENAME, DFINE_ICON_DETECT_UINT8_FILENAME,
        ICON_CLS_MIN_MARGIN, ICON_CLS_WATCHED_FILES, KOREAN_DICT_FILENAME, KOREAN_REC_FILENAME,
        OCR_DET_FILENAME, OMNIPARSER_FILENAME, OMNIPARSER_UINT8_FILENAME,
        ONNX_SESSION_WATCHED_FILES, accept_rec_token, annotate_switch_states, border_median_rgb,
        compute_cache_dir_fingerprint, ctc_valid_steps, decode_centernet_ui_outputs,
        decode_dfine_outputs_with_roles, detect_vision_info, extract_dbnet_boxes,
        fuse_text_and_icons_with_roles, is_icon_placeholder_label, maybe_gamma_lift_dark_mode,
        nms_boxes_xyxy, onnx_session_cache_needs_reload, prepare_icon_cls_crop,
        preserve_ocr_on_icon_detector_error, preserve_ocr_on_icon_detector_error_with_roles,
        resolve_aether_ui_min_conf, resolve_onnx_input_size, resolve_vision_cache_dir,
        select_aether_detector_slot, select_icon_cls_label,
    };
    use image::imageops::FilterType;
    use ort::environment::Environment;
    use ort::session::Session;
    use ort::value::Tensor;

    struct CachedOnnxState {
        cache_dir: PathBuf,
        fingerprint: CacheDirFingerprint,
        env: Environment,
        aether: Option<Session>,
        aether_omega: Option<Session>,
        aether_omega_attempted: bool,
        dfine: Option<Session>,
        omni: Option<Session>,
        det: Option<Session>,
        rec: Option<Session>,
        dict: Vec<String>,
    }

    fn load_ort_session(env: &Environment, cache_dir: &Path, filename: &str) -> Option<Session> {
        let p = cache_dir.join(filename);
        if !p.is_file() {
            return None;
        }
        let builder = match Session::builder(env) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    "Failed to create ONNX SessionBuilder for '{}': {e}",
                    p.display()
                );
                return None;
            }
        };
        let mut builder = match builder.with_intra_threads(4) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("Failed to set intra_threads for '{}': {e}", p.display());
                return None;
            }
        };
        match builder.commit_from_file(&p) {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!("Failed to load ONNX model '{}': {e}", p.display());
                None
            }
        }
    }

    impl CachedOnnxState {
        fn ensure_aether_omega(&mut self) -> Option<&mut Session> {
            if self.aether_omega.is_none() && !self.aether_omega_attempted {
                self.aether_omega_attempted = true;
                self.aether_omega =
                    load_ort_session(&self.env, &self.cache_dir, AETHER_UI_OMEGA_FILENAME);
            }
            self.aether_omega.as_mut()
        }
    }

    static ONNX_CACHE: OnceLock<Mutex<Option<CachedOnnxState>>> = OnceLock::new();

    fn with_onnx_state<F, R>(cache_dir: &Path, f: F) -> VisionResult<R>
    where
        F: FnOnce(&mut CachedOnnxState) -> VisionResult<R>,
    {
        let mutex = ONNX_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = mutex
            .lock()
            .map_err(|_| VisionError::Execution("ONNX session mutex poisoned".into()))?;
        let current_fp = compute_cache_dir_fingerprint(cache_dir, &ONNX_SESSION_WATCHED_FILES);
        let needs_init =
            onnx_session_cache_needs_reload(guard.as_ref().map(|st| &st.fingerprint), &current_fp);
        if needs_init {
            let env = ort::init()
                .build()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            // Priority 1: Native Aether (`aether_ui_detect.onnx` primary; `aether_ui_omega_detect.onnx`
            // is loaded lazily on first AX-sparse/semantic request so normal AX-rich apps pay 0 MB RAM,
            // or eagerly when primary is absent).
            let aether = load_ort_session(&env, cache_dir, AETHER_UI_DETECT_FILENAME);
            let (aether_omega, aether_omega_attempted) = if aether.is_none() {
                (
                    load_ort_session(&env, cache_dir, AETHER_UI_OMEGA_FILENAME),
                    true,
                )
            } else {
                (None, false)
            };
            let has_any_aether = aether.is_some()
                || aether_omega.is_some()
                || cache_dir.join(AETHER_UI_OMEGA_FILENAME).is_file();
            // Priority 2: Apache-2.0 D-FINE-N (FP32 is faster than uint8 on x86_64 AVX CPU at 960px
            // with zero dark-mode quantization loss), falling back to OmniParser YOLO when absent.
            let dfine = if has_any_aether {
                None
            } else {
                load_ort_session(&env, cache_dir, DFINE_ICON_DETECT_FILENAME)
                    .or_else(|| load_ort_session(&env, cache_dir, DFINE_ICON_DETECT_UINT8_FILENAME))
            };
            // Priority 3: FP32 OmniParser (faster on x86_64 AVX CPU: 99.9ms vs 151.6ms uint8,
            // and +2.7%p F1 / +2.8%p R@50 on dark-mode iOS/iPadOS) when cached, falling back to uint8.
            let omni = if has_any_aether || dfine.is_some() {
                None
            } else {
                load_ort_session(&env, cache_dir, OMNIPARSER_FILENAME)
                    .or_else(|| load_ort_session(&env, cache_dir, OMNIPARSER_UINT8_FILENAME))
            };
            let det = load_ort_session(&env, cache_dir, OCR_DET_FILENAME);
            let rec = load_ort_session(&env, cache_dir, KOREAN_REC_FILENAME);
            let dict_path = cache_dir.join(KOREAN_DICT_FILENAME);
            let dict = if dict_path.is_file() {
                std::fs::read_to_string(&dict_path)
                    .map(|s| {
                        s.lines()
                            .map(|l| l.trim_end_matches('\r').to_string())
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            *guard = Some(CachedOnnxState {
                cache_dir: cache_dir.to_path_buf(),
                fingerprint: current_fp,
                env,
                aether,
                aether_omega,
                aether_omega_attempted,
                dfine,
                omni,
                det,
                rec,
                dict,
            });
        }
        let state = guard.as_mut().expect("ONNX state initialized");
        f(state)
    }

    /// Run DBNet (`ocr_det.onnx`) to find text-line bounding boxes in image pixel space.
    fn run_dbnet_det(session: &mut Session, img: &image::RgbImage) -> VisionResult<Vec<Bounds>> {
        let (full_w, full_h) = img.dimensions();
        let max_side = 960.0f32;
        let ratio = if (full_w.max(full_h) as f32) > max_side {
            max_side / (full_w.max(full_h) as f32)
        } else {
            1.0
        };
        let nw = (((full_w as f32 * ratio / 32.0).round() as u32) * 32).max(32);
        let nh = (((full_h as f32 * ratio / 32.0).round() as u32) * 32).max(32);
        let resized = image::imageops::resize(img, nw, nh, FilterType::Triangle);

        let hw = (nh as usize) * (nw as usize);
        let mut input_data = vec![0.0f32; 3 * hw];
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        for y in 0..nh as usize {
            for x in 0..nw as usize {
                let p = resized.get_pixel(x as u32, y as u32);
                let idx = y * (nw as usize) + x;
                // BGR order matching OpenCV/PaddleOCR
                input_data[idx] = (f32::from(p[2]) / 255.0 - MEAN[0]) / STD[0];
                input_data[hw + idx] = (f32::from(p[1]) / 255.0 - MEAN[1]) / STD[1];
                input_data[2 * hw + idx] = (f32::from(p[0]) / 255.0 - MEAN[2]) / STD[2];
            }
        }

        let input_name = session.inputs()[0].name().to_string();
        let tensor = Tensor::from_array(([1usize, 3, nh as usize, nw as usize], input_data))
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
    /// Crops are sorted by resized width and chunked into batches (up to 16) with minimal right-padding
    /// to avoid per-box ONNX runtime overhead while preserving original reading order.
    fn run_ppocr_rec_batch(
        session: &mut Session,
        dict: &[String],
        img: &image::RgbImage,
        boxes: &[Bounds],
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
            resized: image::RgbImage,
        }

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
            let crop = image::imageops::crop_imm(img, x1, y1, crop_w, crop_h).to_image();
            let rec_w: u32 = ((crop_w as f32 / crop_h as f32) * rec_h as f32)
                .ceil()
                .clamp(16.0, 1280.0) as u32;
            let resized = image::imageops::resize(&crop, rec_w, rec_h, FilterType::Triangle);
            prepared.push(PreparedCrop {
                orig_idx,
                bounds: *bounds,
                rec_w,
                resized,
            });
        }

        if prepared.is_empty() {
            return Ok(Vec::new());
        }

        // Sort by width so boxes in each batch have similar aspect ratios (minimal right padding).
        prepared.sort_by_key(|p| p.rec_w);

        let input_name = session.inputs()[0].name().to_string();
        let mut results: Vec<(usize, Bounds, String, f64)> = Vec::with_capacity(prepared.len());

        for chunk in prepared.chunks(16) {
            let batch_size = chunk.len();
            let max_w = chunk
                .iter()
                .map(|c| c.rec_w)
                .max()
                .unwrap_or(16)
                .next_multiple_of(8) as usize;
            let h = rec_h as usize;
            let hw = h * max_w;
            let mut input_data = vec![0.0f32; batch_size * 3 * hw];

            for (b_idx, item) in chunk.iter().enumerate() {
                let base = b_idx * 3 * hw;
                let w = item.rec_w as usize;
                let [mr, mg, mb] = border_median_rgb(&item.resized);
                let pad_b = (f32::from(mb) / 255.0 - 0.5) / 0.5;
                let pad_g = (f32::from(mg) / 255.0 - 0.5) / 0.5;
                let pad_r = (f32::from(mr) / 255.0 - 0.5) / 0.5;
                for y in 0..h {
                    let row_off = y * max_w;
                    for x in 0..w {
                        let p = item.resized.get_pixel(x as u32, y as u32);
                        let idx = row_off + x;
                        input_data[base + idx] = (f32::from(p[2]) / 255.0 - 0.5) / 0.5;
                        input_data[base + hw + idx] = (f32::from(p[1]) / 255.0 - 0.5) / 0.5;
                        input_data[base + 2 * hw + idx] = (f32::from(p[0]) / 255.0 - 0.5) / 0.5;
                    }
                    for x in w..max_w {
                        let idx = row_off + x;
                        input_data[base + idx] = pad_b;
                        input_data[base + hw + idx] = pad_g;
                        input_data[base + 2 * hw + idx] = pad_r;
                    }
                }
            }

            let tensor = Tensor::from_array(([batch_size, 3, h, max_w], input_data))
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
                let mut text = String::new();
                let mut conf_sum = 0.0f64;
                let mut char_count = 0usize;
                let mut prev_idx: usize = 0;

                for t in 0..valid_steps {
                    let row = &data[b_off + t * num_classes..b_off + (t + 1) * num_classes];
                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for (c, &v) in row.iter().enumerate() {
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
                            text.push_str(ch);
                            conf_sum += f64::from(best_val.clamp(0.0, 1.0));
                            char_count += 1;
                        }
                    }
                    prev_idx = best_idx;
                }

                let trimmed = text.trim().to_string();
                if trimmed.is_empty() || char_count == 0 {
                    continue;
                }
                let avg_conf = (conf_sum / char_count as f64) * 100.0;
                if !accept_rec_token(&trimmed, avg_conf) {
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
            let lifted_img = maybe_gamma_lift_dark_mode(img);
            let src_img = lifted_img.as_ref().unwrap_or(img);
            let resized = image::imageops::resize(src_img, nw, nh, FilterType::Triangle);

            let hw = (nh as usize) * (nw as usize);
            let mut input_data = vec![0.0f32; 3 * hw];
            for y in 0..nh as usize {
                for x in 0..nw as usize {
                    let p = resized.get_pixel(x as u32, y as u32);
                    let idx = y * (nw as usize) + x;
                    input_data[idx] = f32::from(p[0]) / 255.0;
                    input_data[hw + idx] = f32::from(p[1]) / 255.0;
                    input_data[2 * hw + idx] = f32::from(p[2]) / 255.0;
                }
            }

            let input_name = session.inputs()[0].name().to_string();
            let tensor = Tensor::from_array(([1usize, 3, nh as usize, nw as usize], input_data))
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
            let input_name = session.inputs()[0].name().to_string();
            let input_size = session.inputs()[0]
                .dtype()
                .tensor_shape()
                .map(|dims| resolve_onnx_input_size(dims, 960))
                .unwrap_or(960);
            let is_centernet_ui = session.outputs().len() == 1
                && session.outputs()[0]
                    .dtype()
                    .tensor_shape()
                    .is_some_and(|dims| dims.len() == 4 && dims[1] == 5);

            let (orig_w, orig_h) = rgb.dimensions();
            let lifted = maybe_gamma_lift_dark_mode(rgb);
            let src_img = lifted.as_ref().unwrap_or(rgb);

            let scale = (input_size as f32 / orig_w.max(1) as f32)
                .min(input_size as f32 / orig_h.max(1) as f32);
            let new_w = ((orig_w as f32 * scale).round() as u32).clamp(1, input_size);
            let new_h = ((orig_h as f32 * scale).round() as u32).clamp(1, input_size);
            let pad_x = (input_size - new_w) / 2;
            let pad_y = (input_size - new_h) / 2;
            let resized = image::imageops::resize(src_img, new_w, new_h, FilterType::Triangle);

            let hw = (input_size as usize) * (input_size as usize);
            let mut input_data = vec![114.0f32 / 255.0; 3 * hw];
            for y in 0..new_h as usize {
                let dst_y = y + pad_y as usize;
                for x in 0..new_w as usize {
                    let dst_x = x + pad_x as usize;
                    let idx = dst_y * (input_size as usize) + dst_x;
                    let p = resized.get_pixel(x as u32, y as u32);
                    input_data[idx] = f32::from(p[0]) / 255.0;
                    input_data[hw + idx] = f32::from(p[1]) / 255.0;
                    input_data[2 * hw + idx] = f32::from(p[2]) / 255.0;
                }
            }

            let tensor = Tensor::from_array((
                [1usize, 3, input_size as usize, input_size as usize],
                input_data,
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
                    return Ok(Vec::new());
                }
                let grid_h = h_shape[2] as usize;
                let grid_w = h_shape[3] as usize;
                let min_conf = min_conf_override.unwrap_or(0.35).max(0.35);
                return Ok(decode_centernet_ui_outputs(
                    h_data,
                    grid_h,
                    grid_w,
                    input_size as f32,
                    pad_x as f32,
                    pad_y as f32,
                    scale,
                    orig_w,
                    orig_h,
                    min_conf,
                )
                .into_iter()
                .map(|(b, c)| (b, c, "button"))
                .collect());
            }

            let (l_shape, l_data) = outputs["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            let (b_shape, b_data) = outputs["pred_boxes"]
                .try_extract_tensor::<f32>()
                .map_err(|e| VisionError::Execution(e.to_string()))?;
            if l_shape.len() != 3 || b_shape.len() != 3 || b_shape[2] != 4 {
                return Ok(Vec::new());
            }
            let num_queries = l_shape[1] as usize;
            let num_classes = l_shape[2] as usize;
            let min_conf = min_conf_override
                .unwrap_or_else(|| resolve_aether_ui_min_conf(num_classes, is_aether_ui));
            Ok(decode_dfine_outputs_with_roles(
                l_data,
                num_queries,
                num_classes,
                b_data,
                input_size as f32,
                pad_x as f32,
                pad_y as f32,
                scale,
                orig_w,
                orig_h,
                min_conf,
            ))
        }

        /// Standalone `AetherUI` detection helper (usable on both macOS and Linux) returning
        /// raw role-tagged boxes `(Bounds, confidence_pct, semantic_role)` from the cached
        /// `aether_ui_detect.onnx` / `aether_ui_omega_detect.onnx` / `dfine_icon_detect.onnx` model.
        pub fn detect_ui_boxes(
            &self,
            image_bytes: &[u8],
            min_conf_override: Option<f32>,
        ) -> VisionResult<Vec<(Bounds, f64, &'static str)>> {
            let rgb = image::load_from_memory(image_bytes)?.to_rgb8();
            with_onnx_state(&self.cache_dir, |state| {
                if let Some(aether) = state.aether.as_mut() {
                    Self::detect_icons_with_dfine_roles(aether, &rgb, min_conf_override, true)
                } else if let Some(dfine) = state.dfine.as_mut() {
                    Self::detect_icons_with_dfine_roles(dfine, &rgb, min_conf_override, false)
                } else if let Some(omni) = state.omni.as_mut() {
                    Ok(Self::detect_icons_with_session(
                        omni,
                        &rgb,
                        min_conf_override.unwrap_or(0.07),
                    )?
                    .into_iter()
                    .map(|(b, c)| (b, c, "button"))
                    .collect())
                } else {
                    Ok(Vec::new())
                }
            })
        }
    }

    impl OcrEngine for OnnxVisionEngine {
        fn name(&self) -> &'static str {
            "onnx-vision"
        }

        fn is_available(&self) -> bool {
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
            let (w, h) = rgb.dimensions();

            let (text_items, icon_items, icon_source) = with_onnx_state(
                &self.cache_dir,
                |state| {
                    let text_items: Vec<(Bounds, String, f64)> = if let (Some(det), Some(rec)) =
                        (state.det.as_mut(), state.rec.as_mut())
                        && !state.dict.is_empty()
                    {
                        let boxes = run_dbnet_det(det, &rgb)?;
                        run_ppocr_rec_batch(rec, &state.dict, &rgb, &boxes)?
                    } else {
                        tracing::warn!(
                            "ONNX OCR models incomplete in '{}' (need {}, {}, {}); falling back to Tesseract for text",
                            state.cache_dir.display(),
                            OCR_DET_FILENAME,
                            KOREAN_REC_FILENAME,
                            KOREAN_DICT_FILENAME
                        );
                        let text_els = TesseractEngine::default().extract(
                            image_bytes,
                            &OcrOptions {
                                offset_x: 0,
                                offset_y: 0,
                                ..options.clone()
                            },
                        )?;
                        text_els
                            .into_iter()
                            .map(|e| (e.bounds, e.label, e.confidence.unwrap_or(80.0)))
                            .collect()
                    };

                    let has_primary = state.aether.is_some();
                    let has_omega_candidate = state.aether_omega.is_some()
                        || (!state.aether_omega_attempted
                            && state.cache_dir.join(AETHER_UI_OMEGA_FILENAME).is_file());
                    let aether_slot = select_aether_detector_slot(
                        options.prefer_semantic_roles,
                        has_primary,
                        has_omega_candidate,
                    );

                    let (icon_items, icon_source): (
                        Vec<(Bounds, f64, &'static str)>,
                        &'static str,
                    ) = if aether_slot == Some("aether-ui-omega")
                        && let Some(omega) = state.ensure_aether_omega()
                    {
                        (
                            preserve_ocr_on_icon_detector_error_with_roles(
                                "aether-ui-omega-onnx",
                                Self::detect_icons_with_dfine_roles(omega, &rgb, None, true),
                            ),
                            "aether-ui-omega",
                        )
                    } else if let Some(aether) = state.aether.as_mut() {
                        (
                            preserve_ocr_on_icon_detector_error_with_roles(
                                "aether-ui-onnx",
                                Self::detect_icons_with_dfine_roles(aether, &rgb, None, true),
                            ),
                            "aether-ui",
                        )
                    } else if let Some(omega) = state.ensure_aether_omega() {
                        (
                            preserve_ocr_on_icon_detector_error_with_roles(
                                "aether-ui-omega-onnx",
                                Self::detect_icons_with_dfine_roles(omega, &rgb, None, true),
                            ),
                            "aether-ui-omega",
                        )
                    } else if let Some(dfine) = state.dfine.as_mut() {
                        (
                            preserve_ocr_on_icon_detector_error_with_roles(
                                "dfine-n-onnx",
                                Self::detect_icons_with_dfine_roles(
                                    dfine,
                                    &rgb,
                                    Some(DEFAULT_DFINE_CONF),
                                    false,
                                ),
                            ),
                            "dfine",
                        )
                    } else if let Some(omni) = state.omni.as_mut() {
                        (
                            preserve_ocr_on_icon_detector_error(
                                "omniparser-yolov8-onnx",
                                Self::detect_icons_with_session(omni, &rgb, 0.07),
                            )
                            .into_iter()
                            .map(|(b, c)| (b, c, "button"))
                            .collect(),
                            "omniparser",
                        )
                    } else {
                        (Vec::new(), "omniparser")
                    };

                    Ok((text_items, icon_items, icon_source))
                },
            )?;

            let is_cropped = options.offset_x != 0 || options.offset_y != 0;
            let mut fused = fuse_text_and_icons_with_roles(
                &text_items,
                &icon_items,
                w as i32,
                h as i32,
                is_cropped,
                icon_source,
            );
            annotate_switch_states(&mut fused, &rgb);
            if is_cropped {
                Ok(fused
                    .into_iter()
                    .map(|el| el.with_offset(options.offset_x, options.offset_y))
                    .collect())
            } else {
                Ok(fused)
            }
        }
    }

    #[derive(Debug, serde::Deserialize)]
    struct IconPrototypeTable {
        dim: usize,
        labels: Vec<String>,
        embeddings: Vec<Vec<f32>>,
    }

    struct CachedIconClsState {
        fingerprint: CacheDirFingerprint,
        _env: Environment,
        session: Option<Session>,
        labels: Vec<String>,
        embeddings: Vec<f32>, // flattened [num_classes * dim]
        dim: usize,
    }

    static ICON_CLS_CACHE: OnceLock<Mutex<Option<CachedIconClsState>>> = OnceLock::new();

    pub(crate) fn classify_remaining_icons_impl(
        image_bytes: &[u8],
        elements: &mut [UiElement],
        offset_x: i32,
        offset_y: i32,
        cache_dir: Option<&Path>,
        min_similarity: f32,
    ) -> usize {
        // Fast path: if AX fusion already labeled all icons, do zero disk/ML work.
        let target_indices: Vec<usize> = elements
            .iter()
            .enumerate()
            .filter(|(_, el)| is_icon_placeholder_label(&el.label))
            .map(|(i, _)| i)
            .collect();
        if target_indices.is_empty() {
            return 0;
        }

        let base_dir = cache_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(resolve_vision_cache_dir);
        let cls_dir = base_dir.join(crate::onnx_vision::ICON_CLS_SUBDIR);
        let model_path = cls_dir.join(crate::onnx_vision::ICON_CLS_MODEL_FILENAME);
        let proto_path = cls_dir.join(crate::onnx_vision::ICON_CLS_PROTOTYPES_FILENAME);
        if !model_path.is_file() || !proto_path.is_file() {
            return 0;
        }

        let Ok(rgb) = image::load_from_memory(image_bytes).map(|im| im.to_rgb8()) else {
            return 0;
        };

        let mutex = ICON_CLS_CACHE.get_or_init(|| Mutex::new(None));
        let Ok(mut guard) = mutex.lock() else {
            return 0;
        };
        let current_fp = compute_cache_dir_fingerprint(&cls_dir, &ICON_CLS_WATCHED_FILES);
        let needs_init =
            onnx_session_cache_needs_reload(guard.as_ref().map(|st| &st.fingerprint), &current_fp);
        if needs_init {
            let Ok(env) = ort::init().build() else {
                return 0;
            };
            let session = Session::builder(&env)
                .ok()
                .and_then(|b| b.with_intra_threads(4).ok())
                .and_then(|mut b| b.commit_from_file(&model_path).ok());
            let proto: Option<IconPrototypeTable> = std::fs::read_to_string(&proto_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
            let (labels, embeddings, dim) = match proto {
                Some(p) if p.dim > 0 && p.labels.len() == p.embeddings.len() => {
                    let mut flat = Vec::with_capacity(p.labels.len() * p.dim);
                    for row in &p.embeddings {
                        if row.len() == p.dim {
                            flat.extend_from_slice(row);
                        }
                    }
                    if flat.len() == p.labels.len() * p.dim {
                        (p.labels, flat, p.dim)
                    } else {
                        (Vec::new(), Vec::new(), 0)
                    }
                }
                _ => (Vec::new(), Vec::new(), 0),
            };
            *guard = Some(CachedIconClsState {
                fingerprint: current_fp,
                _env: env,
                session,
                labels,
                embeddings,
                dim,
            });
        }

        let Some(state) = guard.as_mut() else {
            return 0;
        };
        let Some(session) = state.session.as_mut() else {
            return 0;
        };
        if state.labels.is_empty() || state.dim == 0 {
            return 0;
        }

        // Prepare valid crops (256x256 RGB normalized to [0, 1])
        const SIZE: usize = 256;
        const HW: usize = SIZE * SIZE;
        let mut valid_indices = Vec::with_capacity(target_indices.len());
        let mut input_data = Vec::<f32>::new();

        for &el_idx in &target_indices {
            let b = &elements[el_idx].bounds;
            let Some(resized) = prepare_icon_cls_crop(&rgb, b, offset_x, offset_y, SIZE as u32)
            else {
                continue;
            };
            let base = input_data.len();
            input_data.resize(base + 3 * HW, 0.0f32);
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let p = resized.get_pixel(x as u32, y as u32);
                    let idx = y * SIZE + x;
                    input_data[base + idx] = f32::from(p[0]) / 255.0;
                    input_data[base + HW + idx] = f32::from(p[1]) / 255.0;
                    input_data[base + 2 * HW + idx] = f32::from(p[2]) / 255.0;
                }
            }
            valid_indices.push(el_idx);
        }

        if valid_indices.is_empty() {
            return 0;
        }

        let batch_n = valid_indices.len();
        let input_name = session.inputs()[0].name().to_string();
        let Ok(tensor) = Tensor::from_array(([batch_n, 3, SIZE, SIZE], input_data)) else {
            return 0;
        };
        let Ok(outputs) = session.run(ort::inputs![input_name.as_str() => tensor]) else {
            return 0;
        };
        let Ok((shape, out_data)) = outputs[0].try_extract_tensor::<f32>() else {
            return 0;
        };
        if shape.len() != 2 || (shape[1] as usize) != state.dim {
            return 0;
        }

        let dim = state.dim;
        let num_classes = state.labels.len();
        let mut sims = vec![0.0f32; num_classes];
        let mut enriched = 0usize;

        for (b_idx, &el_idx) in valid_indices.iter().enumerate() {
            let emb = &out_data[b_idx * dim..(b_idx + 1) * dim];
            let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);

            for (c, sim_slot) in sims.iter_mut().enumerate() {
                let proto = &state.embeddings[c * dim..(c + 1) * dim];
                let dot: f32 = emb.iter().zip(proto.iter()).map(|(a, b)| a * b).sum();
                *sim_slot = dot / norm;
            }

            if let Some((label, best_sim)) =
                select_icon_cls_label(&sims, &state.labels, min_similarity, ICON_CLS_MIN_MARGIN)
            {
                let el = &mut elements[el_idx];
                el.label = label.to_string();
                if !el.source.ends_with("+clip") {
                    el.source = format!("{}+clip", el.source);
                }
                el.confidence = Some(((f64::from(best_sim) * 1000.0).round()) / 10.0);
                enriched += 1;
            }
        }

        enriched
    }
}

/// Optional 2nd-tier zero-shot icon classifier (MobileCLIP2-S0 `visual.onnx` + 80KB prototypes).
///
/// Only runs on elements that still have placeholder `"ICON"` labels after AX fusion.
/// Returns the number of icons enriched; returns `0` immediately (0 ms / 0 MB) when no
/// `"ICON"` placeholders remain or when the optional `icon_cls` model is not cached.
pub fn classify_remaining_icons(
    image_bytes: &[u8],
    elements: &mut [UiElement],
    offset_x: i32,
    offset_y: i32,
    cache_dir: Option<&Path>,
    min_similarity: f32,
) -> usize {
    #[cfg(feature = "onnx")]
    {
        onnx_runtime::classify_remaining_icons_impl(
            image_bytes,
            elements,
            offset_x,
            offset_y,
            cache_dir,
            min_similarity,
        )
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (
            image_bytes,
            elements,
            offset_x,
            offset_y,
            cache_dir,
            min_similarity,
        );
        0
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
        assert_eq!(info.icon_detector_available, cfg!(feature = "onnx"));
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
            if cfg!(feature = "onnx") {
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
        assert_eq!(ctc_valid_steps(48, 192, 48), 13);
        assert_eq!(ctc_valid_steps(192, 192, 48), 48);
        assert!(!accept_rec_token("ab", 68.0));
        assert!(accept_rec_token("ab", 72.0));
        assert!(accept_rec_token("홈", 55.0));
        assert!(accept_rec_token("hello", 55.0));
        assert!(!accept_rec_token("hello", 44.0));
    }

    #[test]
    fn icon_crop_expands_and_letterboxes_with_border_median() {
        let bg = image::Rgb([12, 24, 36]);
        let mut img = image::RgbImage::from_pixel(120, 120, bg);
        for y in 50..70 {
            for x in 40..80 {
                img.put_pixel(x, y, image::Rgb([240, 240, 240]));
            }
        }
        let bounds = Bounds {
            x: 40,
            y: 50,
            width: 40,
            height: 20,
        };
        let out = prepare_icon_cls_crop(&img, &bounds, 0, 0, 256).expect("valid crop");
        assert_eq!(out.dimensions(), (256, 256));
        // Top letterbox margin should match border median color.
        assert_eq!(*out.get_pixel(128, 2), bg);
        // Center should contain the bright icon.
        assert!(out.get_pixel(128, 128)[0] > 200);
    }

    #[test]
    fn icon_cls_placeholder_margin_and_reject_handling() {
        assert!(is_icon_placeholder_label("ICON"));
        assert!(is_icon_placeholder_label(""));
        assert!(is_icon_placeholder_label("→"));
        assert!(is_icon_placeholder_label("✓"));
        assert!(!is_icon_placeholder_label("OK"));
        assert!(!is_icon_placeholder_label("42"));
        assert!(!is_icon_placeholder_label("홈"));

        let labels = vec![
            "reply".to_string(),
            "repost".to_string(),
            "__reject_photo".to_string(),
        ];
        assert_eq!(
            select_icon_cls_label(
                &[0.29, 0.25, 0.10],
                &labels,
                DEFAULT_ICON_CLS_MIN_SIMILARITY,
                ICON_CLS_MIN_MARGIN
            ),
            Some(("reply", 0.29))
        );
        // Margin too small (0.28 - 0.265 = 0.015 < 0.025)
        assert_eq!(
            select_icon_cls_label(
                &[0.28, 0.265, 0.10],
                &labels,
                DEFAULT_ICON_CLS_MIN_SIMILARITY,
                ICON_CLS_MIN_MARGIN
            ),
            None
        );
        // Below min similarity (0.24 < 0.25)
        assert_eq!(
            select_icon_cls_label(
                &[0.24, 0.10, 0.05],
                &labels,
                DEFAULT_ICON_CLS_MIN_SIMILARITY,
                ICON_CLS_MIN_MARGIN
            ),
            None
        );
        // __reject_* winner must be skipped
        assert_eq!(
            select_icon_cls_label(
                &[0.20, 0.18, 0.45],
                &labels,
                DEFAULT_ICON_CLS_MIN_SIMILARITY,
                ICON_CLS_MIN_MARGIN
            ),
            None
        );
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

        // Non-macOS with ONNX feature enabled and OCR-only cache (no OmniParser / D-FINE):
        let linux_onnx = detect_vision_info_for_runtime(dir.path(), true, false);
        assert!(linux_onnx.available);
        assert!(linux_onnx.ocr_available);
        assert!(!linux_onnx.icon_detector_available);
        assert!(linux_onnx.models_cached);
        assert!(!linux_onnx.omniparser_cached);
        assert!(linux_onnx.korean_rec_cached);
        assert_eq!(linux_onnx.ocr_engine.as_deref(), Some("ort-rapidocr"));
        assert_eq!(linux_onnx.icon_detector, None);

        // Non-macOS with empty cache reports available == false:
        let empty = tempfile::tempdir().unwrap();
        let linux_empty = detect_vision_info_for_runtime(empty.path(), true, false);
        assert!(!linux_empty.available);
        assert!(!linux_empty.ocr_available);
        assert!(!linux_empty.icon_detector_available);
        assert!(!linux_empty.models_cached);
        assert_eq!(linux_empty.ocr_engine, None);

        // Host detect_vision_info agrees with runtime flags and inspect_model_cache:
        let host = detect_vision_info(Some(dir.path()));
        assert_eq!(
            host.ocr_available,
            cfg!(target_os = "macos") || cfg!(feature = "onnx")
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

        // Icon classifier cache fingerprint also invalidates on prototype update.
        let proto_path = dir.path().join(ICON_CLS_PROTOTYPES_FILENAME);
        std::fs::write(&proto_path, b"{\"dim\":1,\"labels\":[],\"embeddings\":[]}").unwrap();
        let cls_v1 = compute_cache_dir_fingerprint(dir.path(), &ICON_CLS_WATCHED_FILES);
        std::fs::write(&proto_path, b"{\"dim\":2,\"labels\":[],\"embeddings\":[]}").unwrap();
        let cls_v2 = compute_cache_dir_fingerprint(dir.path(), &ICON_CLS_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&cls_v1), &cls_v2));
    }

    #[test]
    fn aether_ui_priority_beats_dfine_and_omniparser_and_hot_reloads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OMNIPARSER_FILENAME), b"omni").unwrap();
        std::fs::write(dir.path().join(DFINE_ICON_DETECT_FILENAME), b"dfine").unwrap();
        let before = detect_vision_info_for_runtime(dir.path(), true, false);
        assert_eq!(before.icon_detector.as_deref(), Some("dfine-n-onnx"));

        let fp_before = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);

        // Installing AetherUI-Omega takes priority over D-FINE and OmniParser.
        std::fs::write(dir.path().join(AETHER_UI_OMEGA_FILENAME), b"omega").unwrap();
        let omega_info = detect_vision_info_for_runtime(dir.path(), true, false);
        assert_eq!(
            omega_info.icon_detector.as_deref(),
            Some("aether-ui-omega-onnx")
        );
        assert!(omega_info.icon_detector_available);
        let fp_omega = compute_cache_dir_fingerprint(dir.path(), &ONNX_SESSION_WATCHED_FILES);
        assert!(onnx_session_cache_needs_reload(Some(&fp_before), &fp_omega));

        // Installing canonical aether_ui_detect.onnx takes top priority and triggers reload.
        std::fs::write(dir.path().join(AETHER_UI_DETECT_FILENAME), b"aether-v31").unwrap();
        let aether_info = detect_vision_info_for_runtime(dir.path(), true, false);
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
        assert_eq!(specs[0].url, PINNED_AETHER_NANO_URL);
        assert_eq!(
            specs[0].expected_sha256.as_deref(),
            Some(PINNED_AETHER_NANO_SHA256)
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
            (Bounds { x: 350, y: 2196, width: 64, height: 64 }, 78.0, "icon_button"),
            (Bounds { x: 470, y: 2196, width: 64, height: 64 }, 82.0, "icon_button"),
            (Bounds { x: 590, y: 2196, width: 64, height: 64 }, 85.0, "icon_button"),
            (Bounds { x: 710, y: 2196, width: 64, height: 64 }, 80.0, "icon_button"),
            (Bounds { x: 830, y: 2196, width: 64, height: 64 }, 79.0, "icon_button"),
        ];
        let fused = fuse_text_and_icons_with_roles(&texts, &icons, 1206, 2622, false, "aether-ui");
        assert!(
            !fused.iter().any(|e| e.label.contains("o Q 0")),
            "symbol-soup OCR span covering icons must be dropped"
        );
        let icon_cnt = fused.iter().filter(|e| e.label == "ICON").count();
        assert_eq!(icon_cnt, 5, "all 5 toolbar icons must survive as separate refs");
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
                Bounds { x: 100, y: 1700, width: 420, height: 52 },
                "text",
                Some(97.0),
                "rapidocr",
            ),
            UiElement::new("@e2", "ICON", sw_on, "button", Some(88.0), "aether-ui"),
            UiElement::new(
                "@e3",
                "Auto-Correction",
                Bounds { x: 100, y: 1870, width: 360, height: 52 },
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
        assert_eq!(els[1].bounds, sw_on, "switch tap box must stay on right pill");

        assert_eq!(els[3].role, "switch");
        assert_eq!(els[3].value.as_deref(), Some("off"));
        assert_eq!(els[3].label, "Auto-Correction (OFF)");
        assert_eq!(els[3].bounds, sw_off, "switch tap box must stay on right pill");
    }
}
