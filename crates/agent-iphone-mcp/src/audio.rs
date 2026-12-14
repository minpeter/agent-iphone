//! System audio perception (`phone_audio` / `agent-iphone audio`):
//! `-50 dB` RMS silence gate (`compute_rms_dbfs`, `is_below_silence_gate`) and
//! local `whisper.cpp` CLI adapter (`AudioTranscriber`).

use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Default RMS silence gate threshold in dBFS (`-50.0 dBFS`).
pub const DEFAULT_SILENCE_GATE_DBFS: f64 = -50.0;
/// Floor value returned in JSON when a buffer is pure digital silence (`-120.0 dBFS`).
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;
/// Maximum WAV file size read into memory for silence gating / transcription (64 MiB).
pub const MAX_WAV_FILE_BYTES: u64 = 64 * 1024 * 1024;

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
}

impl Default for AudioTranscriberConfig {
    fn default() -> Self {
        Self {
            whisper_bin: discover_whisper_binary(),
            model_path: std::env::var_os("WHISPER_CPP_MODEL").map(PathBuf::from),
            silence_gate_dbfs: DEFAULT_SILENCE_GATE_DBFS,
            language: None,
            timeout: Duration::from_secs(30),
        }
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

/// Local `whisper.cpp` CLI adapter gated by a `-50 dB` RMS silence gate.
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

    /// Inspect silence level of a local WAV file without invoking `whisper.cpp`.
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

    /// Transcribe a local WAV file via `whisper.cpp`, short-circuiting immediately when the
    /// audio RMS level is below the configured silence gate (`-50 dB` by default).
    pub async fn transcribe_wav_file(
        &self,
        wav_path: &Path,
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
        let meta = tokio::fs::metadata(wav_path).await?;
        if meta.len() > MAX_WAV_FILE_BYTES {
            return Err(AudioError::InvalidWav(format!(
                "WAV file size {} bytes exceeds maximum limit of {} bytes",
                meta.len(),
                MAX_WAV_FILE_BYTES
            )));
        }
        let bytes = tokio::fs::read(wav_path).await?;
        let wav = parse_wav_pcm16(&bytes)?;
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

        let bin = self
            .config
            .whisper_bin
            .as_ref()
            .ok_or(AudioError::WhisperBinaryNotFound)?;
        let mut cmd = tokio::process::Command::new(bin);
        cmd.kill_on_drop(true);
        if let Some(ref model) = self.config.model_path {
            cmd.arg("-m").arg(model);
        }
        cmd.arg("-f").arg(wav_path).arg("--no-timestamps");
        if let Some(ref lang) = validated_lang {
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

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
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

    /// Transcribe raw 16-bit PCM samples by checking the silence gate first and invoking
    /// `whisper.cpp` on a private `0600` temporary WAV file inside a `0700` directory (cleaned
    /// up deterministically on drop/cancellation) only when above the threshold.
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
        let tmp_guard = create_private_temp_wav(&wav_bytes)?;
        self.transcribe_wav_file(&tmp_guard.file_path).await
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
}
