//! System audio perception (`phone_audio` / `agent-iphone audio`):
//! `-50 dB` RMS silence gate (`compute_rms_dbfs`, `is_below_silence_gate`) and
//! local `whisper.cpp` CLI adapter (`AudioTranscriber`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default RMS silence gate threshold in dBFS (`-50.0 dBFS`).
pub const DEFAULT_SILENCE_GATE_DBFS: f64 = -50.0;
/// Floor value returned in JSON when a buffer is pure digital silence (`-120.0 dBFS`).
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid WAV audio: {0}")]
    InvalidWav(String),
    #[error("whisper.cpp binary not found (set WHISPER_CPP_BIN or pass --whisper-bin)")]
    WhisperBinaryNotFound,
    #[error("whisper.cpp model path is required (set WHISPER_CPP_MODEL or pass --model)")]
    WhisperModelMissing,
    #[error("whisper.cpp exited with status {code}: {stderr}")]
    WhisperFailed { code: i32, stderr: String },
    #[error("whisper.cpp timed out after {0:?}")]
    Timeout(Duration),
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
pub fn compute_rms_dbfs_f32(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return f64::NEG_INFINITY;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    let mean_sq = sum_sq / (samples.len() as f64);
    if mean_sq <= 0.0 {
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

/// Encode 16-bit signed PCM samples into a RIFF/WAVE byte vector.
pub fn encode_wav_pcm16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let riff_size = 36u32.saturating_add(data_bytes);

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

/// Read the server-configured `whisper.cpp` binary path ONLY from `AGENT_IPHONE_WHISPER_BIN`.
pub fn server_whisper_bin_from_env() -> Option<PathBuf> {
    std::env::var_os("AGENT_IPHONE_WHISPER_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Read the server-configured `whisper.cpp` model path ONLY from `AGENT_IPHONE_WHISPER_MODEL`.
pub fn server_whisper_model_from_env() -> Option<PathBuf> {
    std::env::var_os("AGENT_IPHONE_WHISPER_MODEL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Strictly confine an MCP `phone_audio` file path inside `runtime_dir`.
///
/// Rejects empty paths, `..` traversal components, symlinks, and any canonical target
/// outside `runtime_dir`.
pub fn confine_audio_path(raw_path: &str, runtime_dir: &Path) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("audio_path must not be empty".to_string());
    }
    let raw = Path::new(trimmed);
    if raw
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "audio_path {raw_path:?} contains forbidden parent-directory traversal ('..')"
        ));
    }

    let canon_root = std::fs::canonicalize(runtime_dir).map_err(|e| {
        format!(
            "Failed to resolve private runtime directory {}: {e}",
            runtime_dir.display()
        )
    })?;

    let candidate = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        canon_root.join(raw)
    };

    let meta = std::fs::symlink_metadata(&candidate).map_err(|e| {
        format!(
            "audio_path {} is not accessible inside runtime directory: {e}",
            candidate.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Symlink audio_path {} is not allowed",
            candidate.display()
        ));
    }

    let canon_target = std::fs::canonicalize(&candidate).map_err(|e| {
        format!(
            "Failed to canonicalize audio_path {}: {e}",
            candidate.display()
        )
    })?;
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
        let bytes = std::fs::read(wav_path)?;
        let wav = parse_wav_pcm16(&bytes)?;
        let rms = compute_rms_dbfs(&wav.samples);
        let silent = rms < self.config.silence_gate_dbfs;
        Ok(AudioTranscriptResult {
            ok: true,
            silent,
            rms_dbfs: sanitize_dbfs_for_json(rms),
            silence_gate_dbfs: self.config.silence_gate_dbfs,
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
        let bytes = tokio::fs::read(wav_path).await?;
        let wav = parse_wav_pcm16(&bytes)?;
        let rms = compute_rms_dbfs(&wav.samples);
        let duration_secs = (wav.duration_secs() * 1000.0).round() / 1000.0;

        if rms < self.config.silence_gate_dbfs {
            return Ok(AudioTranscriptResult {
                ok: true,
                silent: true,
                rms_dbfs: sanitize_dbfs_for_json(rms),
                silence_gate_dbfs: self.config.silence_gate_dbfs,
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
        if let Some(ref model) = self.config.model_path {
            cmd.arg("-m").arg(model);
        }
        cmd.arg("-f").arg(wav_path).arg("--no-timestamps");
        if let Some(ref lang) = self.config.language {
            if !lang.trim().is_empty() {
                cmd.arg("-l").arg(lang.trim());
            }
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
            silence_gate_dbfs: self.config.silence_gate_dbfs,
            text,
            sample_rate: Some(wav.sample_rate),
            duration_secs: Some(duration_secs),
            backend: "whisper.cpp".to_string(),
        })
    }

    /// Transcribe raw 16-bit PCM samples by checking the silence gate first and invoking
    /// `whisper.cpp` on a temporary WAV file only when above the threshold.
    pub async fn transcribe_pcm16(
        &self,
        sample_rate: u32,
        channels: u16,
        samples: &[i16],
    ) -> Result<AudioTranscriptResult, AudioError> {
        let rms = compute_rms_dbfs(samples);
        let duration_secs = if sample_rate > 0 && channels > 0 {
            let d = samples.len() as f64 / (f64::from(sample_rate) * f64::from(channels));
            (d * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        if rms < self.config.silence_gate_dbfs {
            return Ok(AudioTranscriptResult {
                ok: true,
                silent: true,
                rms_dbfs: sanitize_dbfs_for_json(rms),
                silence_gate_dbfs: self.config.silence_gate_dbfs,
                text: String::new(),
                sample_rate: Some(sample_rate),
                duration_secs: Some(duration_secs),
                backend: "silence_gate".to_string(),
            });
        }

        let wav_bytes = encode_wav_pcm16(sample_rate, channels, samples);
        let tmp_path = std::env::temp_dir().join(format!(
            "agent-iphone-audio-{}-{}.wav",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        tokio::fs::write(&tmp_path, &wav_bytes).await?;
        let res = self.transcribe_wav_file(&tmp_path).await;
        let _ = tokio::fs::remove_file(&tmp_path).await;
        res
    }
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
        assert_eq!(sanitize_dbfs_for_json(compute_rms_dbfs(&silence)), SILENCE_FLOOR_DBFS);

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
        std::fs::write(
            &fake_whisper,
            "#!/bin/sh\necho 'Hello from iPhone audio'\n",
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
            timeout: Duration::from_secs(5),
        });
        let res = transcriber.transcribe_wav_file(&wav_path).await.unwrap();
        assert!(res.ok);
        assert!(!res.silent);
        assert_eq!(res.backend, "whisper.cpp");
        assert_eq!(res.text, "Hello from iPhone audio");
    }
}
