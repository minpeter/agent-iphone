//! System audio perception (`phone_audio` / `agent-iphone audio`):
//! `-50 dB` RMS silence gate (`compute_rms_dbfs`, `is_below_silence_gate`),
//! resident local `whisper-server` worker pool (eliminating per-utterance GGUF cold reloads
//! and temp WAV files), and graceful `whisper.cpp` CLI fallback (`AudioTranscriber`).

use std::collections::HashMap;
use std::io::Write as _;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use uuid::Uuid;

/// Default RMS silence gate threshold in dBFS (`-50.0 dBFS`).
pub const DEFAULT_SILENCE_GATE_DBFS: f64 = -50.0;
/// Floor value returned in JSON when a buffer is pure digital silence (`-120.0 dBFS`).
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;
/// Maximum WAV file size read into memory for silence gating / transcription (64 MiB).
pub const MAX_WAV_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Default timeout waiting for a freshly spawned resident `whisper-server` to become ready.
pub const DEFAULT_WHISPER_SERVER_STARTUP_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid WAV audio: {0}")]
    InvalidWav(String),
    #[error("Invalid audio configuration: {0}")]
    InvalidConfig(String),
    #[error("whisper.cpp binary not found (set WHISPER_CPP_BIN or pass --whisper-bin)")]
    WhisperBinaryNotFound,
    #[error("whisper.cpp model path is required (set WHISPER_CPP_MODEL or pass --model)")]
    WhisperModelMissing,
    #[error("whisper.cpp exited with status {code}: {stderr}")]
    WhisperFailed { code: i32, stderr: String },
    #[error("resident whisper-server error: {0}")]
    WhisperServerFailed(String),
    #[error("whisper.cpp timed out after {0:?}")]
    Timeout(Duration),
}

/// Validate a `whisper.cpp` `-l` language parameter against `"auto"` or strict ISO-639
/// (`^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,4})?$`).
pub fn validate_whisper_language(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("language must not be empty".to_string());
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok("auto".to_string());
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "Invalid language {raw:?}; must be 'auto' or an ISO-639 code (e.g. 'en', 'ko', 'zh-CN')"
        ));
    }
    let mut parts = trimmed.split('-');
    let primary = parts.next().unwrap_or("");
    let subtag = parts.next();
    let extra = parts.next();
    let primary_ok =
        (2..=3).contains(&primary.len()) && primary.bytes().all(|b| b.is_ascii_alphabetic());
    let subtag_ok = match subtag {
        None => true,
        Some(s) => (2..=4).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric()),
    };
    if primary_ok && subtag_ok && extra.is_none() {
        Ok(trimmed.to_string())
    } else {
        Err(format!(
            "Invalid language {raw:?}; must be 'auto' or an ISO-639 code (e.g. 'en', 'ko', 'zh-CN')"
        ))
    }
}

/// Validate a silence gate threshold in dBFS (`-120.0..=0.0`, finite).
pub fn validate_silence_gate_dbfs(db: f64) -> Result<f64, String> {
    if !db.is_finite() || !(-120.0..=0.0).contains(&db) {
        return Err(format!(
            "Invalid silence_gate_db {db:?}; expected a finite value in -120.0..=0.0"
        ));
    }
    Ok(db)
}

/// Compute the RMS level in dBFS (`20 * log10(rms / 32768.0)`) for 16-bit signed PCM samples.
///
/// Returns `f64::NEG_INFINITY` for an empty buffer or pure digital silence (all zeros).
pub fn compute_rms_dbfs(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return f64::NEG_INFINITY;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / 32768.0;
            norm * norm
        })
        .sum();
    let mean_sq = sum_sq / (samples.len() as f64);
    if mean_sq <= 0.0 {
        return f64::NEG_INFINITY;
    }
    20.0 * mean_sq.sqrt().log10()
}

/// Compute the RMS level in dBFS for normalized `f32` PCM samples in `[-1.0, 1.0]`.
///
/// Non-finite (`NaN` / `±inf`) samples are ignored so invalid floats can never poison the
/// silence gate with `NaN`.
pub fn compute_rms_dbfs_f32(samples: &[f32]) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for &s in samples {
        if !s.is_finite() {
            continue;
        }
        let v = f64::from(s);
        let sq = v * v;
        if sq.is_finite() {
            sum_sq += sq;
            count += 1;
        }
    }
    if count == 0 {
        return f64::NEG_INFINITY;
    }
    let mean_sq = sum_sq / (count as f64);
    if !mean_sq.is_finite() || mean_sq <= 0.0 {
        return f64::NEG_INFINITY;
    }
    20.0 * mean_sq.sqrt().log10()
}

/// Return `true` when the 16-bit PCM buffer's RMS level falls strictly below `threshold_dbfs`
/// (default [`DEFAULT_SILENCE_GATE_DBFS`] = `-50.0 dBFS`).
pub fn is_below_silence_gate(samples: &[i16], threshold_dbfs: f64) -> bool {
    compute_rms_dbfs(samples) < threshold_dbfs
}

/// Clamp non-finite dBFS values (`-inf`) to [`SILENCE_FLOOR_DBFS`] for JSON serialization.
pub fn sanitize_dbfs_for_json(dbfs: f64) -> f64 {
    if dbfs.is_finite() {
        (dbfs * 100.0).round() / 100.0
    } else {
        SILENCE_FLOOR_DBFS
    }
}

/// Parsed 16-bit PCM WAV buffer.
#[derive(Debug, Clone)]
pub struct WavPcm16 {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

impl WavPcm16 {
    pub fn duration_secs(&self) -> f64 {
        let denom = f64::from(self.sample_rate) * f64::from(self.channels.max(1));
        if denom <= 0.0 {
            0.0
        } else {
            self.samples.len() as f64 / denom
        }
    }
}

/// Parse a standard uncompressed 16-bit PCM RIFF/WAVE file into [`WavPcm16`].
pub fn parse_wav_pcm16(bytes: &[u8]) -> Result<WavPcm16, AudioError> {
    if bytes.len() < 44 {
        return Err(AudioError::InvalidWav(
            "WAV buffer shorter than 44-byte header".into(),
        ));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::InvalidWav("Missing RIFF/WAVE magic".into()));
    }

    let mut offset = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let data_end = data_start.saturating_add(chunk_size).min(bytes.len());

        if chunk_id == b"fmt " && data_end >= data_start + 16 {
            audio_format = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
            channels = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[data_start + 4],
                bytes[data_start + 5],
                bytes[data_start + 6],
                bytes[data_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[data_start..data_end]);
        }

        // RIFF chunks are word-aligned (pad byte when chunk_size is odd).
        let padded = chunk_size + (chunk_size & 1);
        offset = data_start.saturating_add(padded);
    }

    if audio_format != 1 || bits_per_sample != 16 || sample_rate == 0 || channels == 0 {
        return Err(AudioError::InvalidWav(format!(
            "Unsupported WAV format (format={audio_format}, bits={bits_per_sample}, rate={sample_rate}, ch={channels}); expected PCM16"
        )));
    }
    let data = data_slice.ok_or_else(|| AudioError::InvalidWav("Missing data chunk".into()))?;
    let mut samples = Vec::with_capacity(data.len() / 2);
    // An odd trailing byte is not a sample and is ignored, as before.
    for pair in data.as_chunks::<2>().0 {
        samples.push(i16::from_le_bytes(*pair));
    }

    Ok(WavPcm16 {
        sample_rate,
        channels,
        samples,
    })
}

/// Checked variant of [`encode_wav_pcm16`] rejecting `sample_rate == 0`, `channels == 0`,
/// or `u32` RIFF/header overflow.
pub fn try_encode_wav_pcm16(
    sample_rate: u32,
    channels: u16,
    samples: &[i16],
) -> Result<Vec<u8>, AudioError> {
    if sample_rate == 0 {
        return Err(AudioError::InvalidWav(
            "WAV sample_rate must be greater than 0".into(),
        ));
    }
    if channels == 0 {
        return Err(AudioError::InvalidWav(
            "WAV channels must be greater than 0".into(),
        ));
    }
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| AudioError::InvalidWav("WAV block_align overflow".into()))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| AudioError::InvalidWav("WAV byte_rate overflow".into()))?;
    let data_bytes_usize = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| AudioError::InvalidWav("WAV data size overflow".into()))?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| AudioError::InvalidWav("WAV data chunk exceeds u32::MAX bytes".into()))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| AudioError::InvalidWav("WAV RIFF chunk size exceeds u32::MAX".into()))?;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

/// Encode 16-bit signed PCM samples into a RIFF/WAVE byte vector.
///
/// Guards against `channels == 0`, `sample_rate == 0`, and `u32` header overflow by clamping
/// invalid zero parameters to `1` and bounding encoded sample count to fit in a valid RIFF chunk.
pub fn encode_wav_pcm16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let safe_rate = sample_rate.max(1);
    let safe_channels = channels.max(1);
    let max_samples = ((u32::MAX - 36) / 2) as usize;
    let bounded = &samples[..samples.len().min(max_samples)];
    let data_bytes = (bounded.len() * 2) as u32;
    let block_align = safe_channels.saturating_mul(2);
    let byte_rate = safe_rate.saturating_mul(u32::from(block_align));
    let riff_size = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&safe_channels.to_le_bytes());
    out.extend_from_slice(&safe_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in bounded {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Configuration for [`AudioTranscriber`].
#[derive(Debug, Clone)]
pub struct AudioTranscriberConfig {
    pub whisper_bin: Option<PathBuf>,
    pub model_path: Option<PathBuf>,
    pub silence_gate_dbfs: f64,
    pub language: Option<String>,
    pub timeout: Duration,
    /// Optional explicit loopback `whisper-server` HTTP URL (e.g. `http://127.0.0.1:8080`).
    /// When set, audio is posted in-memory to `POST /inference` with zero GGUF reloads.
    pub server_url: Option<String>,
    /// Optional explicit `whisper-server` executable used to auto-spawn a process-resident
    /// loopback worker so GGUF weights stay loaded across utterances.
    pub server_bin: Option<PathBuf>,
    /// Enable resident `whisper-server` fast path (falls back to `whisper_bin` CLI on error).
    pub use_resident_server: bool,
}

impl Default for AudioTranscriberConfig {
    fn default() -> Self {
        let whisper_bin = discover_whisper_binary();
        let server_bin = discover_whisper_server_binary(whisper_bin.as_deref());
        Self {
            whisper_bin,
            model_path: std::env::var_os("WHISPER_CPP_MODEL").map(PathBuf::from),
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: None,
            timeout: Duration::from_secs(30),
            server_url: discover_whisper_server_url(),
            server_bin,
            use_resident_server: !resident_server_disabled_by_env(),
        }
    }
}

impl AudioTranscriberConfig {
    pub fn with_server_url(mut self, url: impl Into<String>) -> Self {
        let trimmed = url.into().trim().to_string();
        if !trimmed.is_empty() {
            self.server_url = Some(trimmed);
        }
        self
    }

    pub fn with_server_bin(mut self, bin: PathBuf) -> Self {
        self.server_bin = Some(bin);
        self
    }

    pub fn with_resident_server(mut self, enabled: bool) -> Self {
        self.use_resident_server = enabled;
        self
    }
}

/// Structured result returned by [`AudioTranscriber`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptResult {
    pub ok: bool,
    pub silent: bool,
    pub rms_dbfs: f64,
    pub silence_gate_dbfs: f64,
    pub text: String,
    pub sample_rate: Option<u32>,
    pub duration_secs: Option<f64>,
    pub backend: String,
}

/// Read the server-configured `whisper.cpp` binary path ONLY from `AGENT_IPHONE_WHISPER_BIN`,
/// verifying that it points to an existing regular file.
pub fn server_whisper_bin_from_env() -> Option<PathBuf> {
    std::env::var_os("AGENT_IPHONE_WHISPER_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
}

/// Read the server-configured `whisper.cpp` model path ONLY from `AGENT_IPHONE_WHISPER_MODEL`,
/// verifying that it points to an existing regular file.
pub fn server_whisper_model_from_env() -> Option<PathBuf> {
    std::env::var_os("AGENT_IPHONE_WHISPER_MODEL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
}

const RESERVED_RUNTIME_FILENAMES: &[&str] = &[
    "pause.json",
    "active_agent_pids.json",
    "control_lock.json",
    "estop.json",
    "ca_key.pem",
    "ca_cert.pem",
    "audit.jsonl",
];

const RESERVED_RUNTIME_DIRS: &[&str] = &["mitm-ca", "quarantine"];

/// Strictly confine an MCP `phone_audio` file path inside `runtime_dir`.
///
/// Rejects empty paths, `..` traversal components, Windows drive prefixes, reserved runtime
/// control files/directories, non-`.wav` extensions, intermediate or leaf symlinks, and any
/// canonical target outside `runtime_dir`.
pub fn confine_audio_path(raw_path: &str, runtime_dir: &Path) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("audio_path must not be empty".to_string());
    }
    if trimmed.contains('\0') {
        return Err("audio_path must not contain NUL bytes".to_string());
    }
    let raw = Path::new(trimmed);
    for (idx, comp) in raw.components().enumerate() {
        match comp {
            Component::ParentDir => {
                return Err(format!(
                    "audio_path {raw_path:?} contains forbidden parent-directory traversal ('..')"
                ));
            }
            Component::Prefix(prefix) => {
                let allowed_win_disk = idx == 0
                    && raw.is_absolute()
                    && matches!(
                        prefix.kind(),
                        std::path::Prefix::Disk(_) | std::path::Prefix::VerbatimDisk(_)
                    );
                if !allowed_win_disk {
                    return Err(format!(
                        "audio_path {raw_path:?} contains a forbidden path prefix"
                    ));
                }
            }
            Component::Normal(os) => {
                let s = os.to_string_lossy();
                if idx == 0
                    && (s == "~"
                        || s.starts_with('~')
                        || (s.len() >= 2
                            && s.as_bytes()[0].is_ascii_alphabetic()
                            && s.as_bytes()[1] == b':'))
                {
                    return Err(format!(
                        "audio_path {raw_path:?} escapes private runtime directory"
                    ));
                }
            }
            Component::RootDir | Component::CurDir => {}
        }
    }

    let canon_root = std::fs::canonicalize(runtime_dir).map_err(|e| {
        format!(
            "Failed to resolve private runtime directory {}: {e}",
            runtime_dir.display()
        )
    })?;

    let rel_path: PathBuf = if raw.is_absolute() {
        if let Ok(stripped) = raw.strip_prefix(&canon_root) {
            stripped.to_path_buf()
        } else if let Ok(stripped) = raw.strip_prefix(runtime_dir) {
            stripped.to_path_buf()
        } else {
            return Err(format!(
                "audio_path {} escapes private runtime directory {}",
                raw.display(),
                canon_root.display()
            ));
        }
    } else {
        raw.to_path_buf()
    };

    // Block reserved runtime control directories & filenames before touching the filesystem.
    for comp in rel_path.components() {
        if let Component::Normal(os) = comp {
            let lower = os.to_string_lossy().to_ascii_lowercase();
            if RESERVED_RUNTIME_DIRS.contains(&lower.as_str())
                || RESERVED_RUNTIME_FILENAMES.contains(&lower.as_str())
            {
                return Err(format!(
                    "audio_path {raw_path:?} targets a reserved runtime control path"
                ));
            }
        }
    }

    // Require `.wav` extension (case-insensitive).
    let ext_ok = rel_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !ext_ok {
        return Err(format!(
            "audio_path {raw_path:?} must have a .wav extension"
        ));
    }

    // Walk every component from `canon_root` down to the leaf, rejecting intermediate or leaf symlinks.
    let mut cur = canon_root.clone();
    let mut saw_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::CurDir => continue,
            Component::Normal(seg) => {
                saw_normal = true;
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur).map_err(|e| {
                    format!(
                        "audio_path {} is not accessible inside runtime directory: {e}",
                        cur.display()
                    )
                })?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Symlink component {} in audio_path is not allowed",
                        cur.display()
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "audio_path {raw_path:?} contains an invalid path component"
                ));
            }
        }
    }
    if !saw_normal {
        return Err("audio_path must point to a .wav file inside runtime directory".to_string());
    }

    let canon_target = std::fs::canonicalize(&cur)
        .map_err(|e| format!("Failed to canonicalize audio_path {}: {e}", cur.display()))?;
    if !canon_target.starts_with(&canon_root) {
        return Err(format!(
            "audio_path {} escapes private runtime directory {}",
            canon_target.display(),
            canon_root.display()
        ));
    }
    if !canon_target.is_file() {
        return Err(format!(
            "audio_path {} is not a regular file",
            canon_target.display()
        ));
    }
    Ok(canon_target)
}

/// Discover a local `whisper.cpp` CLI executable via `AGENT_IPHONE_WHISPER_BIN`,
/// `WHISPER_CPP_BIN`, or `PATH`.
pub fn discover_whisper_binary() -> Option<PathBuf> {
    for var in ["AGENT_IPHONE_WHISPER_BIN", "WHISPER_CPP_BIN"] {
        if let Some(env_bin) = std::env::var_os(var) {
            let path = PathBuf::from(env_bin);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for candidate in ["whisper-cli", "whisper-cpp", "whisper"] {
            let full = dir.join(candidate);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

/// Returns `true` when `AGENT_IPHONE_WHISPER_NO_SERVER` explicitly disables resident server mode.
pub fn resident_server_disabled_by_env() -> bool {
    std::env::var("AGENT_IPHONE_WHISPER_NO_SERVER")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Read an explicit loopback `whisper-server` HTTP URL from
/// `AGENT_IPHONE_WHISPER_SERVER_URL` or `WHISPER_SERVER_URL`.
///
/// Only loopback endpoints (`127.0.0.1`, `localhost`, `[::1]`) are accepted from env to prevent
/// accidental audio exfiltration to remote hosts.
pub fn discover_whisper_server_url() -> Option<String> {
    for var in ["AGENT_IPHONE_WHISPER_SERVER_URL", "WHISPER_SERVER_URL"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && is_loopback_http_url(trimmed) {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Discover a local `whisper-server` executable via `AGENT_IPHONE_WHISPER_SERVER_BIN`,
/// `WHISPER_SERVER_BIN`, sibling of `whisper_bin`, or `PATH`.
pub fn discover_whisper_server_binary(whisper_bin: Option<&Path>) -> Option<PathBuf> {
    for var in ["AGENT_IPHONE_WHISPER_SERVER_BIN", "WHISPER_SERVER_BIN"] {
        if let Some(env_bin) = std::env::var_os(var) {
            let path = PathBuf::from(env_bin);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    if let Some(cli) = whisper_bin {
        if let Some(parent) = cli.parent() {
            for candidate in ["whisper-server", "whisper-cpp-server", "whisper-server.exe"] {
                let sibling = parent.join(candidate);
                if sibling.is_file() {
                    return Some(sibling);
                }
            }
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for candidate in ["whisper-server", "whisper-cpp-server", "whisper-server.exe"] {
            let full = dir.join(candidate);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ResidentServerKey {
    server_bin: PathBuf,
    model_path: Option<PathBuf>,
}

struct ResidentWhisperWorker {
    child: tokio::process::Child,
    addr: SocketAddr,
}

fn resident_whisper_pool() -> &'static Mutex<HashMap<ResidentServerKey, ResidentWhisperWorker>> {
    static POOL: OnceLock<Mutex<HashMap<ResidentServerKey, ResidentWhisperWorker>>> =
        OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Shut down all process-resident `whisper-server` child workers managed by this process.
pub async fn shutdown_resident_whisper_servers() {
    let mut guard = resident_whisper_pool().lock().await;
    for (_, mut worker) in guard.drain() {
        let _ = worker.child.kill().await;
        let _ = worker.child.wait().await;
    }
}

/// Ensure a resident local `whisper-server` process is running for `(server_bin, model_path)`
/// and return its loopback base URL (`http://127.0.0.1:<port>`).
///
/// Reuses the live process across utterances so GGUF weights stay resident in memory instead of
/// being reloaded from disk on every transcription call.
async fn ensure_resident_whisper_server(
    server_bin: &Path,
    model_path: Option<&Path>,
    startup_timeout: Duration,
) -> Result<String, AudioError> {
    let key = ResidentServerKey {
        server_bin: server_bin.to_path_buf(),
        model_path: model_path.map(Path::to_path_buf),
    };

    let mut guard = resident_whisper_pool().lock().await;
    if let Some(worker) = guard.get_mut(&key) {
        match worker.child.try_wait() {
            Ok(None) => {
                return Ok(format!("http://{}", worker.addr));
            }
            Ok(Some(_)) | Err(_) => {
                guard.remove(&key);
            }
        }
    }

    // Reserve an ephemeral loopback port, then immediately hand it to `whisper-server`.
    let probe_listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = probe_listener.local_addr()?;
    drop(probe_listener);

    let mut cmd = tokio::process::Command::new(server_bin);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    cmd.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(addr.port().to_string());
    if let Some(model) = model_path {
        cmd.arg("-m").arg(model);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|e| {
        AudioError::WhisperServerFailed(format!(
            "failed to spawn resident whisper-server '{}': {e}",
            server_bin.display()
        ))
    })?;

    let deadline = Instant::now() + startup_timeout;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(AudioError::WhisperServerFailed(format!(
                "resident whisper-server exited prematurely with status {status}"
            )));
        }
        if TcpStream::connect(addr).await.is_ok() {
            break;
        }
        if Instant::now() >= deadline {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(AudioError::WhisperServerFailed(format!(
                "resident whisper-server failed to listen on {addr} within {startup_timeout:?}"
            )));
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    guard.insert(key, ResidentWhisperWorker { child, addr });
    Ok(format!("http://{addr}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpEndpoint {
    host: String,
    port: u16,
    path: String,
}

fn parse_http_endpoint(raw_url: &str) -> Result<ParsedHttpEndpoint, AudioError> {
    let trimmed = raw_url.trim();
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        AudioError::WhisperServerFailed(format!(
            "unsupported whisper-server URL {raw_url:?} (expected http://host:port)"
        ))
    })?;
    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed.find(']').ok_or_else(|| {
            AudioError::WhisperServerFailed(format!("invalid IPv6 host in {raw_url:?}"))
        })?;
        let h = &bracketed[..end];
        let after = &bracketed[end + 1..];
        let p = if let Some(port_str) = after.strip_prefix(':') {
            port_str.parse::<u16>().map_err(|_| {
                AudioError::WhisperServerFailed(format!("invalid port in {raw_url:?}"))
            })?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let p = port_str
            .parse::<u16>()
            .map_err(|_| AudioError::WhisperServerFailed(format!("invalid port in {raw_url:?}")))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return Err(AudioError::WhisperServerFailed(format!(
            "empty host in whisper-server URL {raw_url:?}"
        )));
    }
    let path = if raw_path.is_empty() || raw_path == "/" {
        "/inference".to_string()
    } else if raw_path.ends_with("/inference") {
        raw_path.to_string()
    } else {
        format!("{}/inference", raw_path.trim_end_matches('/'))
    };
    Ok(ParsedHttpEndpoint { host, port, path })
}

fn is_loopback_http_url(raw_url: &str) -> bool {
    let Ok(ep) = parse_http_endpoint(raw_url) else {
        return false;
    };
    matches!(
        ep.host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let line_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let size_str = std::str::from_utf8(&raw[pos..pos + line_end])
            .ok()?
            .split(';')
            .next()?
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16).ok()?;
        pos += line_end + 2;
        if chunk_len == 0 {
            return Some(out);
        }
        if pos + chunk_len + 2 > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
    Some(out)
}

fn extract_whisper_server_text(body: &[u8]) -> String {
    if let Ok(json) = serde_json::from_slice::<serde_json::Value>(body) {
        if let Some(text) = json.get("text").and_then(|v| v.as_str()) {
            return text.trim().to_string();
        }
    }
    String::from_utf8_lossy(body).trim().to_string()
}

/// Submit in-memory WAV bytes directly to a resident `whisper-server` HTTP `/inference` endpoint
/// using pure async `tokio::net::TcpStream` (`multipart/form-data`, zero temp files).
async fn post_whisper_inference(
    base_url: &str,
    wav_bytes: &[u8],
    language: Option<&str>,
    timeout: Duration,
) -> Result<String, AudioError> {
    let endpoint = parse_http_endpoint(base_url)?;
    let boundary = format!("----agent-iphone-whisper-{}", uuid::Uuid::new_v4().simple());

    let mut body = Vec::with_capacity(wav_bytes.len() + 512);
    // Field 1: response_format=json
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n",
    );
    // Field 2: temperature=0.0
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"temperature\"\r\n\r\n0.0\r\n");
    // Optional Field 3: language
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"language\"\r\n\r\n{lang}\r\n")
                .as_bytes(),
        );
    }
    // Field 4: file=@audio.wav
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let host_header = if endpoint.host.contains(':') {
        format!("[{}]:{}", endpoint.host, endpoint.port)
    } else {
        format!("{}:{}", endpoint.host, endpoint.port)
    };
    let req_head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: multipart/form-data; boundary={}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        host_header,
        boundary,
        body.len()
    );

    let io_future = async {
        let mut stream = TcpStream::connect((endpoint.host.as_str(), endpoint.port))
            .await
            .map_err(|e| {
                AudioError::WhisperServerFailed(format!(
                    "failed to connect to whisper-server at {host_header}: {e}"
                ))
            })?;
        stream.write_all(req_head.as_bytes()).await?;
        stream.write_all(&body).await?;
        stream.flush().await?;

        let mut raw_resp = Vec::new();
        stream.read_to_end(&mut raw_resp).await?;

        let header_end = raw_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| {
                AudioError::WhisperServerFailed(
                    "malformed HTTP response from whisper-server".into(),
                )
            })?;
        let header_str = String::from_utf8_lossy(&raw_resp[..header_end]);
        let status_code = header_str
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        let raw_body = &raw_resp[header_end + 4..];
        let is_chunked = header_str.lines().any(|line| {
            line.to_ascii_lowercase().starts_with("transfer-encoding:")
                && line.to_ascii_lowercase().contains("chunked")
        });
        let decoded_body = if is_chunked {
            decode_chunked_body(raw_body).unwrap_or_else(|| raw_body.to_vec())
        } else {
            raw_body.to_vec()
        };

        if !(200..300).contains(&status_code) {
            return Err(AudioError::WhisperServerFailed(format!(
                "whisper-server HTTP {status_code}: {}",
                String::from_utf8_lossy(&decoded_body).trim()
            )));
        }
        Ok(extract_whisper_server_text(&decoded_body))
    };

    tokio::time::timeout(timeout, io_future)
        .await
        .map_err(|_| AudioError::Timeout(timeout))?
}

/// Local Whisper transcriber gated by a `-50 dB` RMS silence gate.
///
/// Prefers a persistent resident `whisper-server` (keeping GGUF weights hot in memory with
/// zero per-utterance process spawns or temp WAV files) and falls back cleanly to the
/// `whisper.cpp` CLI when no resident server is configured or available.
#[derive(Debug, Clone)]
pub struct AudioTranscriber {
    config: AudioTranscriberConfig,
}

impl AudioTranscriber {
    pub fn new(config: AudioTranscriberConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &AudioTranscriberConfig {
        &self.config
    }

    /// Inspect silence level of a local WAV file without invoking Whisper.
    pub fn check_wav_silence(&self, wav_path: &Path) -> Result<AudioTranscriptResult, AudioError> {
        let gate = validate_silence_gate_dbfs(self.config.silence_gate_dbfs)
            .map_err(AudioError::InvalidConfig)?;
        let meta = std::fs::metadata(wav_path)?;
        if meta.len() > MAX_WAV_FILE_BYTES {
            return Err(AudioError::InvalidWav(format!(
                "WAV file size {} bytes exceeds maximum limit of {} bytes",
                meta.len(),
                MAX_WAV_FILE_BYTES
            )));
        }
        let bytes = std::fs::read(wav_path)?;
        let wav = parse_wav_pcm16(&bytes)?;
        let rms = compute_rms_dbfs(&wav.samples);
        let silent = rms < gate;
        Ok(AudioTranscriptResult {
            ok: true,
            silent,
            rms_dbfs: sanitize_dbfs_for_json(rms),
            silence_gate_dbfs: gate,
            text: String::new(),
            sample_rate: Some(wav.sample_rate),
            duration_secs: Some((wav.duration_secs() * 1000.0).round() / 1000.0),
            backend: "silence_gate".to_string(),
        })
    }

    /// Try the resident `whisper-server` fast path (either explicit `server_url` or an
    /// auto-spawned process-resident `whisper-server` worker). Returns `Ok(Some(text))` on
    /// success, `Ok(None)` when no resident server is configured/discovered, or `Err` on failure.
    async fn try_resident_server_inference(
        &self,
        wav_bytes: &[u8],
        validated_lang: Option<&str>,
    ) -> Result<Option<String>, AudioError> {
        if !self.config.use_resident_server {
            return Ok(None);
        }

        let target_url = if let Some(ref url) = self.config.server_url {
            url.clone()
        } else if let Some(ref server_bin) = self.config.server_bin {
            let startup_timeout = self
                .config
                .timeout
                .min(DEFAULT_WHISPER_SERVER_STARTUP_TIMEOUT);
            ensure_resident_whisper_server(
                server_bin,
                self.config.model_path.as_deref(),
                startup_timeout,
            )
            .await?
        } else {
            return Ok(None);
        };

        let text =
            post_whisper_inference(&target_url, wav_bytes, validated_lang, self.config.timeout)
                .await?;
        Ok(Some(text))
    }

    /// Run the cold-start `whisper.cpp` CLI fallback on `wav_path`.
    async fn run_whisper_cli(
        &self,
        wav_path: &Path,
        validated_lang: Option<&str>,
    ) -> Result<String, AudioError> {
        let bin = self
            .config
            .whisper_bin
            .as_ref()
            .ok_or(AudioError::WhisperBinaryNotFound)?;
        let mut cmd = tokio::process::Command::new(bin);
        cmd.kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        if let Some(ref model) = self.config.model_path {
            cmd.arg("-m").arg(model);
        }
        cmd.arg("-f").arg(wav_path).arg("--no-timestamps");
        if let Some(lang) = validated_lang {
            cmd.arg("-l").arg(lang);
        }

        let output = tokio::time::timeout(self.config.timeout, cmd.output())
            .await
            .map_err(|_| AudioError::Timeout(self.config.timeout))??;

        if !output.status.success() {
            return Err(AudioError::WhisperFailed {
                code: output.status.code().unwrap_or(-1),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
            });
        }

        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    /// Shared core for transcribing in-memory WAV bytes (with optional on-disk path for CLI fallback).
    async fn transcribe_wav_bytes(
        &self,
        wav_bytes: &[u8],
        existing_wav_path: Option<&Path>,
    ) -> Result<AudioTranscriptResult, AudioError> {
        let gate = validate_silence_gate_dbfs(self.config.silence_gate_dbfs)
            .map_err(AudioError::InvalidConfig)?;
        let validated_lang = match self
            .config
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(lang) => Some(validate_whisper_language(lang).map_err(AudioError::InvalidConfig)?),
            None => None,
        };
        let wav = parse_wav_pcm16(wav_bytes)?;
        let rms = compute_rms_dbfs(&wav.samples);
        let duration_secs = (wav.duration_secs() * 1000.0).round() / 1000.0;

        if rms < gate {
            return Ok(AudioTranscriptResult {
                ok: true,
                silent: true,
                rms_dbfs: sanitize_dbfs_for_json(rms),
                silence_gate_dbfs: gate,
                text: String::new(),
                sample_rate: Some(wav.sample_rate),
                duration_secs: Some(duration_secs),
                backend: "silence_gate".to_string(),
            });
        }

        // 1. Fast path: resident `whisper-server` (in-memory WAV POST, zero GGUF reload).
        match self
            .try_resident_server_inference(wav_bytes, validated_lang.as_deref())
            .await
        {
            Ok(Some(text)) => {
                return Ok(AudioTranscriptResult {
                    ok: true,
                    silent: false,
                    rms_dbfs: sanitize_dbfs_for_json(rms),
                    silence_gate_dbfs: gate,
                    text,
                    sample_rate: Some(wav.sample_rate),
                    duration_secs: Some(duration_secs),
                    backend: "whisper-server".to_string(),
                });
            }
            Ok(None) => {}
            Err(err) => {
                if self.config.whisper_bin.is_some() {
                    tracing::warn!(
                        "resident whisper-server failed ({err}); falling back to whisper.cpp CLI"
                    );
                } else {
                    return Err(err);
                }
            }
        }

        // 2. Graceful fallback: `whisper.cpp` CLI subprocess (private `0600` temp WAV in `0700` dir
        //    when transcribing raw PCM16 samples).
        let text = if let Some(path) = existing_wav_path {
            self.run_whisper_cli(path, validated_lang.as_deref())
                .await?
        } else {
            let tmp_guard = create_private_temp_wav(wav_bytes)?;
            self.run_whisper_cli(&tmp_guard.file_path, validated_lang.as_deref())
                .await?
        };

        Ok(AudioTranscriptResult {
            ok: true,
            silent: false,
            rms_dbfs: sanitize_dbfs_for_json(rms),
            silence_gate_dbfs: gate,
            text,
            sample_rate: Some(wav.sample_rate),
            duration_secs: Some(duration_secs),
            backend: "whisper.cpp".to_string(),
        })
    }

    /// Transcribe a local WAV file via resident `whisper-server` (with graceful `whisper.cpp`
    /// CLI fallback), short-circuiting immediately when the audio RMS level is below the
    /// configured silence gate (`-50 dB` by default).
    pub async fn transcribe_wav_file(
        &self,
        wav_path: &Path,
    ) -> Result<AudioTranscriptResult, AudioError> {
        let meta = tokio::fs::metadata(wav_path).await?;
        if meta.len() > MAX_WAV_FILE_BYTES {
            return Err(AudioError::InvalidWav(format!(
                "WAV file size {} bytes exceeds maximum limit of {} bytes",
                meta.len(),
                MAX_WAV_FILE_BYTES
            )));
        }
        let bytes = tokio::fs::read(wav_path).await?;
        self.transcribe_wav_bytes(&bytes, Some(wav_path)).await
    }

    /// Transcribe raw 16-bit PCM samples by checking the silence gate first, then posting
    /// in-memory WAV bytes to a resident `whisper-server` (zero temp files) or falling back
    /// to `whisper.cpp` CLI on a private `0600` temporary WAV file inside a `0700` directory
    /// (cleaned up deterministically on drop/cancellation).
    pub async fn transcribe_pcm16(
        &self,
        sample_rate: u32,
        channels: u16,
        samples: &[i16],
    ) -> Result<AudioTranscriptResult, AudioError> {
        let gate = validate_silence_gate_dbfs(self.config.silence_gate_dbfs)
            .map_err(AudioError::InvalidConfig)?;
        let rms = compute_rms_dbfs(samples);
        let duration_secs = if sample_rate > 0 && channels > 0 {
            let d = samples.len() as f64 / (f64::from(sample_rate) * f64::from(channels));
            (d * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        if rms < gate {
            return Ok(AudioTranscriptResult {
                ok: true,
                silent: true,
                rms_dbfs: sanitize_dbfs_for_json(rms),
                silence_gate_dbfs: gate,
                text: String::new(),
                sample_rate: Some(sample_rate),
                duration_secs: Some(duration_secs),
                backend: "silence_gate".to_string(),
            });
        }

        let wav_bytes = try_encode_wav_pcm16(sample_rate, channels, samples)?;
        self.transcribe_wav_bytes(&wav_bytes, None).await
    }
}

struct PrivateTempWavGuard {
    dir_path: PathBuf,
    file_path: PathBuf,
}

impl Drop for PrivateTempWavGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file_path);
        let _ = std::fs::remove_dir(&self.dir_path);
    }
}

fn create_private_temp_wav(wav_bytes: &[u8]) -> Result<PrivateTempWavGuard, AudioError> {
    let base = std::env::temp_dir();
    let dir_path = base.join(format!("agent-iphone-audio-{}", Uuid::new_v4()));
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut dir_builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        dir_builder.mode(0o700);
    }
    dir_builder.create(&dir_path)?;

    let file_path = dir_path.join(format!("clip-{}.wav", Uuid::new_v4()));
    let guard = PrivateTempWavGuard {
        dir_path: dir_path.clone(),
        file_path: file_path.clone(),
    };

    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let mut file = open_opts.open(&file_path)?;
    file.write_all(wav_bytes)?;
    file.flush()?;

    Ok(guard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_dbfs_and_silence_gate_behave_accurately() {
        // Pure silence -> -inf -> below -50 dB gate
        let silence = vec![0i16; 1600];
        assert!(compute_rms_dbfs(&silence).is_infinite());
        assert!(is_below_silence_gate(&silence, DEFAULT_SILENCE_GATE_DBFS));
        assert_eq!(
            sanitize_dbfs_for_json(compute_rms_dbfs(&silence)),
            SILENCE_FLOOR_DBFS
        );

        // Very quiet noise (~10 / 32768 ~= -70.3 dBFS) -> below -50 dB gate
        let quiet = vec![10i16; 1600];
        let quiet_db = compute_rms_dbfs(&quiet);
        assert!(quiet_db < -65.0 && quiet_db > -75.0, "quiet_db={quiet_db}");
        assert!(is_below_silence_gate(&quiet, DEFAULT_SILENCE_GATE_DBFS));

        // Loud signal (~16384 / 32768 = -6.02 dBFS) -> above -50 dB gate
        let loud = vec![16384i16; 1600];
        let loud_db = compute_rms_dbfs(&loud);
        assert!((loud_db - (-6.02)).abs() < 0.1, "loud_db={loud_db}");
        assert!(!is_below_silence_gate(&loud, DEFAULT_SILENCE_GATE_DBFS));
    }

    #[test]
    fn wav_pcm16_encode_and_decode_round_trip() {
        let samples: Vec<i16> = vec![0, 1000, -1000, 16000, -16000, 32767, -32768];
        let wav_bytes = encode_wav_pcm16(16_000, 1, &samples);
        let parsed = parse_wav_pcm16(&wav_bytes).unwrap();
        assert_eq!(parsed.sample_rate, 16_000);
        assert_eq!(parsed.channels, 1);
        assert_eq!(parsed.samples, samples);
    }

    #[tokio::test]
    async fn silence_gate_short_circuits_without_whisper_binary() {
        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: None, // No whisper binary configured
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: None,
            timeout: Duration::from_secs(5),
            server_url: None,
            server_bin: None,
            use_resident_server: false,
        });
        let silent_samples = vec![5i16; 16_000]; // ~ -76 dBFS
        let res = transcriber
            .transcribe_pcm16(16_000, 1, &silent_samples)
            .await
            .unwrap();
        assert!(res.ok);
        assert!(res.silent);
        assert_eq!(res.backend, "silence_gate");
        assert!(res.text.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn whisper_cli_adapter_invokes_executable_for_audible_wav() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let fake_whisper = tmp.path().join("fake-whisper-cli.sh");
        std::fs::write(&fake_whisper, "#!/bin/sh\necho 'Hello from iPhone audio'\n").unwrap();
        let mut perms = std::fs::metadata(&fake_whisper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_whisper, perms).unwrap();

        let wav_path = tmp.path().join("audible.wav");
        let loud = vec![12_000i16; 8_000];
        std::fs::write(&wav_path, encode_wav_pcm16(16_000, 1, &loud)).unwrap();

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: Some(fake_whisper),
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: Some("en".into()),
            timeout: Duration::from_secs(5),
            server_url: None,
            server_bin: None,
            use_resident_server: false,
        });
        let res = transcriber.transcribe_wav_file(&wav_path).await.unwrap();
        assert!(res.ok);
        assert!(!res.silent);
        assert_eq!(res.backend, "whisper.cpp");
        assert_eq!(res.text, "Hello from iPhone audio");
    }

    #[test]
    fn audit18_language_silence_gate_f32_nan_wav_guards_and_size_cap() {
        // Strict ISO-639 language allowlist
        for ok in ["auto", "en", "ko", "ja", "zh-CN", "pt-BR", "fil"] {
            assert!(validate_whisper_language(ok).is_ok(), "should accept {ok}");
        }
        for bad in [
            "", "   ", "--help", "-l", "en;id", "english", "en-12345", "a",
        ] {
            assert!(
                validate_whisper_language(bad).is_err(),
                "should reject {bad:?}"
            );
        }

        // Silence gate validation
        assert!(validate_silence_gate_dbfs(-50.0).is_ok());
        assert!(validate_silence_gate_dbfs(0.0).is_ok());
        assert!(validate_silence_gate_dbfs(-120.0).is_ok());
        assert!(validate_silence_gate_dbfs(f64::NAN).is_err());
        assert!(validate_silence_gate_dbfs(f64::INFINITY).is_err());
        assert!(validate_silence_gate_dbfs(f64::NEG_INFINITY).is_err());
        assert!(validate_silence_gate_dbfs(1.0).is_err());
        assert!(validate_silence_gate_dbfs(-121.0).is_err());

        // f32 RMS never returns NaN even with NaN/inf samples
        assert!(compute_rms_dbfs_f32(&[f32::NAN, f32::INFINITY]).is_infinite());
        assert!(!compute_rms_dbfs_f32(&[f32::NAN, 0.5]).is_nan());

        // encode_wav_pcm16 guards zero channels / zero sample_rate
        assert!(try_encode_wav_pcm16(0, 1, &[100]).is_err());
        assert!(try_encode_wav_pcm16(16_000, 0, &[100]).is_err());
        let safe_wav = encode_wav_pcm16(0, 0, &[100, -100]);
        let parsed = parse_wav_pcm16(&safe_wav).expect("clamped WAV must parse cleanly");
        assert_eq!(parsed.sample_rate, 1);
        assert_eq!(parsed.channels, 1);

        // Oversized WAV file rejected before reading into RAM (sparse file, zero disk blocks)
        let tmp = tempfile::tempdir().unwrap();
        let big_wav = tmp.path().join("huge.wav");
        let f = std::fs::File::create(&big_wav).unwrap();
        f.set_len(MAX_WAV_FILE_BYTES + 1).unwrap();
        drop(f);
        let transcriber = AudioTranscriber::new(AudioTranscriberConfig::default());
        let err = transcriber.check_wav_silence(&big_wav).unwrap_err();
        assert!(
            matches!(err, AudioError::InvalidWav(_)),
            "expected InvalidWav size cap error, got {err:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn audit18_slow_whisper_subprocess_killed_on_timeout() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let pid_file = tmp.path().join("child.pid");
        let fake_whisper = tmp.path().join("slow-whisper.sh");
        std::fs::write(
            &fake_whisper,
            format!(
                "#!/bin/sh\necho $$ > {}\nexec sleep 10\n",
                pid_file.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_whisper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_whisper, perms).unwrap();

        let wav_path = tmp.path().join("audible.wav");
        let loud = vec![12_000i16; 8_000];
        std::fs::write(&wav_path, encode_wav_pcm16(16_000, 1, &loud)).unwrap();

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: Some(fake_whisper),
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: Some("en".into()),
            timeout: Duration::from_millis(120),
            server_url: None,
            server_bin: None,
            use_resident_server: false,
        });
        let err = transcriber
            .transcribe_wav_file(&wav_path)
            .await
            .unwrap_err();
        assert!(
            matches!(err, AudioError::Timeout(_)),
            "expected Timeout, got {err:?}"
        );

        // Give the kernel a brief moment to reap the killed child.
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Ok(pid_str) = std::fs::read_to_string(&pid_file) {
            let pid = pid_str.trim();
            if !pid.is_empty() {
                let proc_stat = PathBuf::from(format!("/proc/{pid}/stat"));
                if let Ok(stat) = std::fs::read_to_string(&proc_stat) {
                    // Zombie ('Z') or gone means the process was killed by kill_on_drop(true).
                    assert!(
                        stat.contains(") Z "),
                        "orphaned whisper subprocess pid={pid} still running: {stat}"
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn audit19_transcribe_pcm16_0600_cleanup_and_confine_audio_path_guards() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let seen_file = tmp.path().join("seen_wav_path.txt");
        let fake_whisper = tmp.path().join("inspect-whisper.sh");
        std::fs::write(
            &fake_whisper,
            format!(
                "#!/bin/sh\nwav=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-f\" ]; then wav=\"$2\"; shift 2; else shift; fi\ndone\nprintf '%s' \"$wav\" > {}\n(stat -c '%a' \"$wav\" 2>/dev/null || stat -f '%Lp' \"$wav\")\n",
                seen_file.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&fake_whisper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_whisper, perms).unwrap();

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: Some(fake_whisper),
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: Some("en".into()),
            timeout: Duration::from_secs(5),
            server_url: None,
            server_bin: None,
            use_resident_server: false,
        });
        let loud = vec![12_000i16; 8_000];
        let res = transcriber
            .transcribe_pcm16(16_000, 1, &loud)
            .await
            .unwrap();
        assert_eq!(
            res.text.trim(),
            "600",
            "temp WAV must be created with 0600 permissions"
        );
        let created_path = PathBuf::from(std::fs::read_to_string(&seen_file).unwrap());
        assert!(
            !created_path.exists(),
            "private temp WAV {} must be cleaned up on drop",
            created_path.display()
        );
        if let Some(parent) = created_path.parent() {
            assert!(
                !parent.exists(),
                "private temp dir {} must be cleaned up on drop",
                parent.display()
            );
        }

        // confine_audio_path rejects reserved files, non-.wav extensions, and intermediate symlinks
        let rt = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(rt.path().join("mitm-ca")).unwrap();
        std::fs::write(rt.path().join("mitm-ca/ca_key.pem"), b"secret").unwrap();
        std::fs::write(rt.path().join("pause.json"), b"{}").unwrap();
        std::fs::write(rt.path().join("notes.txt"), b"hello").unwrap();
        std::fs::write(
            rt.path().join("valid.wav"),
            encode_wav_pcm16(16_000, 1, &[0i16; 100]),
        )
        .unwrap();

        assert!(confine_audio_path("mitm-ca/ca_key.pem", rt.path()).is_err());
        assert!(confine_audio_path("pause.json", rt.path()).is_err());
        assert!(confine_audio_path("notes.txt", rt.path()).is_err());
        assert!(confine_audio_path("valid.wav", rt.path()).is_ok());

        // Intermediate directory symlink inside runtime_dir must be rejected
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(
            outside.path().join("ext.wav"),
            encode_wav_pcm16(16_000, 1, &[0i16; 100]),
        )
        .unwrap();
        std::os::unix::fs::symlink(outside.path(), rt.path().join("symdir")).unwrap();
        assert!(confine_audio_path("symdir/ext.wav", rt.path()).is_err());
    }

    #[tokio::test]
    async fn resident_whisper_server_reuses_hot_endpoint_across_utterances_without_cli() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let srv = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let n = hits_bg.fetch_add(1, Ordering::SeqCst) + 1;
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut content_len: Option<usize> = None;
                let mut header_end: Option<usize> = None;
                loop {
                    let read = sock.read(&mut chunk).await.unwrap();
                    if read == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..read]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let h = String::from_utf8_lossy(&buf[..pos]);
                            for line in h.lines() {
                                if let Some(val) =
                                    line.to_ascii_lowercase().strip_prefix("content-length:")
                                {
                                    content_len = val.trim().parse().ok();
                                }
                            }
                        }
                    }
                    if let (Some(he), Some(cl)) = (header_end, content_len) {
                        if buf.len() >= he + cl {
                            break;
                        }
                    }
                }
                let body = format!(r#"{{"text":"utterance #{n}"}}"#);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: None,
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: Some("ko".into()),
            timeout: Duration::from_secs(5),
            server_url: Some(format!("http://{addr}")),
            server_bin: None,
            use_resident_server: true,
        });

        let loud = vec![12_000i16; 1600];
        for expected in 1..=3 {
            let res = transcriber
                .transcribe_pcm16(16_000, 1, &loud)
                .await
                .unwrap();
            assert!(res.ok);
            assert!(!res.silent);
            assert_eq!(res.backend, "whisper-server");
            assert_eq!(res.text, format!("utterance #{expected}"));
        }
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        srv.await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resident_whisper_server_failure_falls_back_gracefully_to_cli() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let fake_whisper = tmp.path().join("fake-whisper-cli.sh");
        std::fs::write(&fake_whisper, "#!/bin/sh\necho 'CLI fallback transcript'\n").unwrap();
        let mut perms = std::fs::metadata(&fake_whisper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_whisper, perms).unwrap();

        // Bind then drop a port so connecting to server_url fails immediately.
        let dead_port = TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap()
            .local_addr()
            .unwrap()
            .port();

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: Some(fake_whisper),
            model_path: None,
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: None,
            timeout: Duration::from_secs(5),
            server_url: Some(format!("http://127.0.0.1:{dead_port}")),
            server_bin: None,
            use_resident_server: true,
        });

        let loud = vec![12_000i16; 1600];
        let res = transcriber
            .transcribe_pcm16(16_000, 1, &loud)
            .await
            .unwrap();
        assert!(res.ok);
        assert_eq!(res.backend, "whisper.cpp");
        assert_eq!(res.text, "CLI fallback transcript");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resident_whisper_server_auto_spawns_once_and_reuses_same_pid_across_utterances() {
        use std::os::unix::fs::PermissionsExt;

        // Only run if python3 is present on the host (standard on Linux/macOS CI).
        if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }

        let tmp = tempfile::tempdir().unwrap();
        let fake_server = tmp.path().join("fake-whisper-server.py");
        let script = r#"#!/usr/bin/env python3
import http.server, json, os, sys
port = 0
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
pid = os.getpid()
count = 0
class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        global count
        count += 1
        cl = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(cl)
        body = json.dumps({"text": f"pid={pid} count={count}"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;
        std::fs::write(&fake_server, script).unwrap();
        let mut perms = std::fs::metadata(&fake_server).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake_server, perms).unwrap();

        let transcriber = AudioTranscriber::new(AudioTranscriberConfig {
            whisper_bin: None,
            model_path: Some(tmp.path().join("fake-model.gguf")),
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: Some("en".into()),
            timeout: Duration::from_secs(5),
            server_url: None,
            server_bin: Some(fake_server),
            use_resident_server: true,
        });

        let loud = vec![12_000i16; 1600];
        let r1 = transcriber
            .transcribe_pcm16(16_000, 1, &loud)
            .await
            .unwrap();
        let r2 = transcriber
            .transcribe_pcm16(16_000, 1, &loud)
            .await
            .unwrap();
        let r3 = transcriber
            .transcribe_pcm16(16_000, 1, &loud)
            .await
            .unwrap();

        assert_eq!(r1.backend, "whisper-server");
        assert_eq!(r2.backend, "whisper-server");
        assert_eq!(r3.backend, "whisper-server");
        // Verify all 3 utterances hit the exact same resident PID with incrementing counter (0 reloads).
        let pid1 = r1.text.split_whitespace().next().unwrap();
        assert_eq!(r1.text, format!("{pid1} count=1"));
        assert_eq!(r2.text, format!("{pid1} count=2"));
        assert_eq!(r3.text, format!("{pid1} count=3"));

        shutdown_resident_whisper_servers().await;
    }
}
