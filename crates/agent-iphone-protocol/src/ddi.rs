//! Auto Cryptex Developer Disk Image (DDI) downloader, SHA-256 verifier, and `cryptexd` mounter.
//!
//! Supports iOS `< 17.0` Legacy, `17.0..=26.3` PersonalizedDMG, and `>= 26.4` Cryptex1 DDI workflows:
//! - Parses Cryptex DDI manifest metadata (`CryptexDdiManifest` / `CryptexDdiArtifact`)
//! - Verifies local or downloaded `.dmg` / `.trustcache` / `BuildManifest.plist` artifacts
//!   against pinned/expected SHA-256 digests and byte lengths (`verify_sha256_bytes`, `verify_sha256_file`)
//! - Uses `BuildManifest.plist`-aware asset discovery (falling back to flat filenames only when
//!   `BuildManifest.plist` is absent) and version/build-keyed cache subdirectories (`<os_version>_<build>`)
//! - Exposes `ensure_ddi_installed` and `install_cryptex_ddi` with bounded `cryptexd` timeout
//!   (`DEFAULT_CRYPTEX_INSTALL_TIMEOUT`).

use std::collections::BTreeMap;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use idevice::provider::{IdeviceProvider, RsdProvider};
use idevice::rsd::RsdHandshake;
use idevice::services::cryptexd::{Cryptex1Assets, CryptexdClient, install_ddi};
use idevice::services::mobile_image_mounter::ImageMounter;
use idevice::{IdeviceError, IdeviceService, RsdService};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{ProtocolError, ProtocolResult};
use crate::preflight::{
    DEFAULT_CRYPTEX_INSTALL_TIMEOUT, DdiBuildInfo, DdiMountMechanism, IosOsVersion,
};

/// Default upper bound for DDI artifact downloads when `size_bytes` is omitted (512 MiB).
pub const DEFAULT_MAX_DDI_ARTIFACT_BYTES: u64 = 512 * 1024 * 1024;

/// Upper bound for reading `BuildManifest.plist` / `version.plist` files (16 MiB).
pub const MAX_BUILD_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// Environment variable specifying an optional user-configured DDI base URL.
pub const DDI_BASE_URL_ENV: &str = "AGENT_IPHONE_DDI_URL";

/// Required files for an iOS `>= 26.4` Cryptex1 DDI bundle.
pub const CRYPTEX_DDI_FILES: &[&str] = &[
    "BuildManifest.plist",
    "Image.dmg",
    "Image.dmg.trustcache",
    "Image.dmg.cryptex_info",
    "Image.dmg.root_hash",
];

/// Required files for an iOS `17.0..=26.3` Personalized DDI bundle.
pub const PERSONALIZED_DDI_FILES: &[&str] =
    &["BuildManifest.plist", "Image.dmg", "Image.dmg.trustcache"];

/// Required files for a legacy iOS `< 17.0` Developer Disk Image bundle.
pub const LEGACY_DDI_FILES: &[&str] =
    &["DeveloperDiskImage.dmg", "DeveloperDiskImage.dmg.signature"];

/// Canonical RSD service name for `cryptexd` on iOS 27+.
pub const RSD_SVC_CRYPTEXD: &str = "com.apple.security.cryptexd.remote";
/// Canonical lockdown service name for `mobile_image_mounter`.
pub const SVC_MOBILE_IMAGE_MOUNTER: &str = "com.apple.mobile.mobile_image_mounter";

/// Resolved automatic Developer Disk Image bundle on disk (either from local Xcode or cached HTTP download).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoDdiBundle {
    /// Directory containing `BuildManifest.plist` and the required DDI payload files.
    pub dir: PathBuf,
    /// Mount mechanism corresponding to this bundle (`Cryptex` or `PersonalizedDmg`).
    pub mechanism: DdiMountMechanism,
    /// Source base URL if resolved via HTTP catalog, or `None` for local macOS Xcode discovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// `true` when satisfied from existing cache or local Xcode without downloading any files.
    pub from_cache: bool,
    /// Ordered list of verified bundle file paths on disk.
    pub files: Vec<PathBuf>,
    /// SHA-256 verification results for files that had expected digests provided.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verified_artifacts: Vec<DdiVerifyResult>,
}

/// Single Cryptex / Personalized DDI artifact entry in a manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CryptexDdiArtifact {
    /// Relative filename (e.g. `"Image.dmg"`, `"Image.dmg.trustcache"`, `"BuildManifest.plist"`).
    pub filename: String,
    /// Download URL (or local path URI) for the artifact.
    pub url: String,
    /// Expected lowercase hex SHA-256 digest (64 hex chars).
    pub sha256: String,
    /// Optional expected byte length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

/// Cryptex / Personalized DDI manifest entry for one iOS build train.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CryptexDdiManifest {
    /// Target iOS version prefix (e.g. `"27.0"`, `"27.3"`, `"26.2"`).
    pub ios_version: String,
    /// Apple build train identifier (e.g. `"27B52"`, `"26A340"`).
    pub build_version: String,
    /// Mount mechanism required for this bundle.
    pub mount_mechanism: DdiMountMechanism,
    /// Ordered list of required artifacts (image, trustcache, manifest/signature).
    pub artifacts: Vec<CryptexDdiArtifact>,
}

/// Result of verifying one artifact's SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DdiVerifyResult {
    pub filename: String,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub size_bytes: u64,
    pub verified: bool,
}

/// Actionable plan produced before downloading/mounting a Cryptex DDI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DdiInstallPlan {
    pub ios_version: String,
    pub mechanism: DdiMountMechanism,
    pub cache_dir: PathBuf,
    pub timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<CryptexDdiManifest>,
}

/// High-level state of [`ensure_ddi_installed`] / [`install_cryptex_ddi`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DdiInstallState {
    AlreadyMounted,
    InstalledAndMounted,
    VerifiedPendingMount,
}

/// Outcome returned by [`ensure_ddi_installed`] and [`install_cryptex_ddi`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DdiInstallOutcome {
    pub state: DdiInstallState,
    pub mechanism: DdiMountMechanism,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_version: Option<String>,
    pub cache_dir: PathBuf,
    #[serde(default)]
    pub verified_artifacts: Vec<DdiVerifyResult>,
}

/// Compute lowercase hex SHA-256 for an in-memory byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Verify an in-memory byte buffer against an expected hex SHA-256 digest.
pub fn verify_sha256_bytes(filename: &str, bytes: &[u8], expected_sha256: &str) -> DdiVerifyResult {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    let actual = sha256_hex(bytes);
    let verified = !expected.is_empty() && expected == actual;
    DdiVerifyResult {
        filename: filename.to_owned(),
        expected_sha256: expected,
        actual_sha256: actual,
        size_bytes: bytes.len() as u64,
        verified,
    }
}

/// Read a local file with a strict byte cap (`max_bytes`) using both metadata check and bounded `Read::take`.
fn read_bounded_file(path: &Path, max_bytes: u64, label: &str) -> ProtocolResult<Vec<u8>> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(ProtocolError::InvalidArgument(format!(
            "{label} is not a regular file: {}",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: format!(
                "{label} ({} bytes) exceeds maximum allowed size of {max_bytes} bytes: {}",
                meta.len(),
                path.display()
            ),
        });
    }
    let file = std::fs::File::open(path)?;
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    limited.read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: format!(
                "{label} exceeded maximum allowed size of {max_bytes} bytes while reading: {}",
                path.display()
            ),
        });
    }
    Ok(buf)
}

/// Verify a file on disk against an expected hex SHA-256 digest (bounded by [`DEFAULT_MAX_DDI_ARTIFACT_BYTES`]).
pub fn verify_sha256_file(path: &Path, expected_sha256: &str) -> ProtocolResult<DdiVerifyResult> {
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let bytes = read_bounded_file(path, DEFAULT_MAX_DDI_ARTIFACT_BYTES, filename)?;
    Ok(verify_sha256_bytes(filename, &bytes, expected_sha256))
}

/// Parse a JSON array or single-object Cryptex DDI manifest catalog.
pub fn parse_ddi_manifest_json(raw: &str) -> ProtocolResult<Vec<CryptexDdiManifest>> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        Ok(serde_json::from_str(trimmed)?)
    } else {
        let single: CryptexDdiManifest = serde_json::from_str(trimmed)?;
        Ok(vec![single])
    }
}

/// Default host cache directory for verified Cryptex / Personalized DDI artifacts.
pub fn default_ddi_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
        .join("ddi")
}

/// Select the best matching [`CryptexDdiManifest`] for `device_os` from `catalog`.
///
/// Prefers the highest patch/build version matching `major.minor`, then highest
/// version/build train within the same `major`.
pub fn select_ddi_for_ios_version(
    catalog: &[CryptexDdiManifest],
    device_os: IosOsVersion,
) -> Option<&CryptexDdiManifest> {
    let mut exact_minor: Vec<&CryptexDdiManifest> = Vec::new();
    let mut same_major: Vec<&CryptexDdiManifest> = Vec::new();

    for entry in catalog {
        let Some(ver) = IosOsVersion::parse(&entry.ios_version) else {
            continue;
        };
        if ver.major == device_os.major && ver.minor == device_os.minor {
            exact_minor.push(entry);
        } else if ver.major == device_os.major {
            same_major.push(entry);
        }
    }

    let cmp_manifest = |a: &&CryptexDdiManifest, b: &&CryptexDdiManifest| {
        let va = IosOsVersion::parse(&a.ios_version);
        let vb = IosOsVersion::parse(&b.ios_version);
        va.cmp(&vb)
            .then_with(|| a.build_version.cmp(&b.build_version))
    };

    if !exact_minor.is_empty() {
        exact_minor.sort_by(cmp_manifest);
        return exact_minor.pop();
    }

    same_major.sort_by(cmp_manifest);
    same_major.pop()
}

/// Local on-disk cache helper for storing and verifying Cryptex DDI bundles.
#[derive(Debug, Clone)]
pub struct CryptexDdiStore {
    root_dir: PathBuf,
}

impl Default for CryptexDdiStore {
    fn default() -> Self {
        Self::new(default_ddi_cache_dir())
    }
}

fn sanitize_cache_key_segment(raw: &str) -> String {
    let safe: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() || safe == "." || safe == ".." {
        "unknown".to_owned()
    } else {
        safe
    }
}

/// Format a collision-free `<os_version>_<build>` cache subdirectory name.
pub fn ddi_cache_subdir_key(ios_version: IosOsVersion, build_version: Option<&str>) -> String {
    let os_str = format!(
        "{}.{}.{}",
        ios_version.major, ios_version.minor, ios_version.patch
    );
    let build_str = build_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(sanitize_cache_key_segment)
        .unwrap_or_else(|| match ios_version.expected_ddi_mount_mechanism() {
            DdiMountMechanism::Cryptex => "cryptex".to_owned(),
            DdiMountMechanism::PersonalizedDmg => "personalized".to_owned(),
            DdiMountMechanism::LegacyDeveloperDiskImage => "legacy".to_owned(),
        });
    format!("{os_str}_{build_str}")
}

impl CryptexDdiStore {
    pub fn new(root_dir: PathBuf) -> Self {
        Self { root_dir }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Directory where artifacts for a specific `build_version` are cached.
    pub fn build_dir(&self, build_version: &str) -> PathBuf {
        self.root_dir
            .join(sanitize_cache_key_segment(build_version))
    }

    /// Collision-free `<os_version>_<build>` cache directory for a manifest or iOS build.
    pub fn version_build_dir(&self, ios_version: &str, build_version: &str) -> PathBuf {
        let os_seg = sanitize_cache_key_segment(ios_version);
        let build_seg = sanitize_cache_key_segment(build_version);
        self.root_dir.join(format!("{os_seg}_{build_seg}"))
    }

    /// Resolve `artifact.filename` strictly as a single filename inside `dir`,
    /// rejecting path traversal (`..`), path separators (`/`, `\`), NUL bytes,
    /// and absolute paths.
    fn resolve_confined_artifact_path(dir: &Path, filename: &str) -> ProtocolResult<PathBuf> {
        let trimmed = filename.trim();
        if trimmed.is_empty()
            || trimmed.contains('\0')
            || trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed == "."
            || trimmed == ".."
        {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid DDI artifact filename (must be a single confined filename): {filename:?}"
            )));
        }
        let rel = Path::new(trimmed);
        let mut comps = rel.components();
        match (comps.next(), comps.next()) {
            (Some(std::path::Component::Normal(_)), None) => Ok(dir.join(rel)),
            _ => Err(ProtocolError::InvalidArgument(format!(
                "DDI artifact filename escapes cache directory: {filename:?}"
            ))),
        }
    }

    /// Store one artifact into an explicit `dir` after verifying its SHA-256 digest and optional size.
    fn store_verified_artifact_in_dir(
        dir: &Path,
        artifact: &CryptexDdiArtifact,
        bytes: &[u8],
    ) -> ProtocolResult<(PathBuf, DdiVerifyResult)> {
        let path = Self::resolve_confined_artifact_path(dir, &artifact.filename)?;
        if let Some(expected_len) = artifact.size_bytes {
            if bytes.len() as u64 != expected_len {
                return Err(ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!(
                        "DDI artifact {} size mismatch: expected {expected_len} bytes, got {}",
                        artifact.filename,
                        bytes.len()
                    ),
                });
            }
        }
        let verify = verify_sha256_bytes(&artifact.filename, bytes, &artifact.sha256);
        if !verify.verified {
            return Err(ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!(
                    "DDI artifact {} SHA-256 mismatch: expected {}, got {}",
                    artifact.filename, verify.expected_sha256, verify.actual_sha256
                ),
            });
        }
        std::fs::create_dir_all(dir)?;
        write_file_atomic(&path, bytes)?;
        Ok((path, verify))
    }

    /// Store one artifact after verifying its SHA-256 digest (and optional expected size).
    pub fn store_verified_artifact(
        &self,
        build_version: &str,
        artifact: &CryptexDdiArtifact,
        bytes: &[u8],
    ) -> ProtocolResult<(PathBuf, DdiVerifyResult)> {
        let dir = self.build_dir(build_version);
        Self::store_verified_artifact_in_dir(&dir, artifact, bytes)
    }

    /// Store one artifact into the version/build-keyed `<os_version>_<build>` subdirectory.
    pub fn store_verified_artifact_for_manifest(
        &self,
        manifest: &CryptexDdiManifest,
        artifact: &CryptexDdiArtifact,
        bytes: &[u8],
    ) -> ProtocolResult<(PathBuf, DdiVerifyResult)> {
        let dir = self.version_build_dir(&manifest.ios_version, &manifest.build_version);
        Self::store_verified_artifact_in_dir(&dir, artifact, bytes)
    }

    /// Verify all artifacts of `manifest` already present in the local store.
    pub fn verify_cached_manifest(
        &self,
        manifest: &CryptexDdiManifest,
    ) -> ProtocolResult<Vec<DdiVerifyResult>> {
        let dir = self.version_build_dir(&manifest.ios_version, &manifest.build_version);
        let mut results = Vec::with_capacity(manifest.artifacts.len());
        for artifact in &manifest.artifacts {
            let path = Self::resolve_confined_artifact_path(&dir, &artifact.filename)?;
            if !path.exists() {
                return Err(ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!("cached DDI artifact missing: {}", path.display()),
                });
            }
            let res = verify_sha256_file(&path, &artifact.sha256)?;
            if let Some(expected_len) = artifact.size_bytes {
                if res.size_bytes != expected_len {
                    return Err(ProtocolError::Service {
                        service: RSD_SVC_CRYPTEXD.to_owned(),
                        message: format!(
                            "cached DDI artifact {} size mismatch (expected {expected_len}, got {})",
                            artifact.filename, res.size_bytes
                        ),
                    });
                }
            }
            if !res.verified {
                return Err(ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!(
                        "cached DDI artifact {} failed SHA-256 check (expected {}, got {})",
                        artifact.filename, res.expected_sha256, res.actual_sha256
                    ),
                });
            }
            results.push(res);
        }
        Ok(results)
    }
}

/// Async artifact downloader trait for Cryptex DDI manifests.
#[async_trait]
pub trait DdiArtifactFetcher: Send + Sync {
    async fn fetch_artifact(&self, artifact: &CryptexDdiArtifact) -> ProtocolResult<Vec<u8>>;
}

/// Real HTTP/HTTPS and local-filesystem (`file://` or direct path) [`DdiArtifactFetcher`].
///
/// Uses blocking `ureq` inside [`tokio::task::spawn_blocking`] so downloads work cleanly across
/// async Tokio runtimes without adding extra HTTP stacks, enforces `artifact.size_bytes` caps,
/// and rejects non-200 HTTP responses.
#[derive(Debug, Clone)]
pub struct HttpOrLocalDdiFetcher {
    pub timeout: Duration,
}

impl Default for HttpOrLocalDdiFetcher {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(60),
        }
    }
}

impl HttpOrLocalDdiFetcher {
    pub fn new(timeout: Duration) -> Self {
        Self { timeout }
    }
}

fn decode_file_uri(raw: &str) -> PathBuf {
    let rest = raw
        .strip_prefix("file://localhost")
        .or_else(|| raw.strip_prefix("file://"))
        .unwrap_or(raw);
    PathBuf::from(rest)
}

#[async_trait]
impl DdiArtifactFetcher for HttpOrLocalDdiFetcher {
    async fn fetch_artifact(&self, artifact: &CryptexDdiArtifact) -> ProtocolResult<Vec<u8>> {
        let url = artifact.url.trim().to_owned();
        if url.is_empty() {
            return Err(ProtocolError::InvalidArgument(format!(
                "DDI artifact {} has an empty URL",
                artifact.filename
            )));
        }
        let max_bytes = artifact
            .size_bytes
            .unwrap_or(DEFAULT_MAX_DDI_ARTIFACT_BYTES);

        if url.starts_with("http://") || url.starts_with("https://") {
            let timeout = self.timeout;
            let filename = artifact.filename.clone();
            let expected_size = artifact.size_bytes;
            return tokio::task::spawn_blocking(move || -> ProtocolResult<Vec<u8>> {
                let config = ureq::Agent::config_builder()
                    .timeout_global(Some(timeout))
                    .http_status_as_error(false)
                    .build();
                let agent: ureq::Agent = config.into();
                let mut resp = agent.get(&url).call().map_err(|e| ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!("HTTP request failed for {filename} ({url}): {e}"),
                })?;

                let status = resp.status().as_u16();
                if status != 200 {
                    return Err(ProtocolError::Service {
                        service: RSD_SVC_CRYPTEXD.to_owned(),
                        message: format!(
                            "HTTP {status} fetching DDI artifact {filename} from {url}"
                        ),
                    });
                }

                let bytes = resp
                    .body_mut()
                    .with_config()
                    .limit(max_bytes)
                    .read_to_vec()
                    .map_err(|e| match e {
                        ureq::Error::BodyExceedsLimit(_) => ProtocolError::Service {
                            service: RSD_SVC_CRYPTEXD.to_owned(),
                            message: format!(
                                "DDI artifact {filename} exceeded size cap of {max_bytes} bytes"
                            ),
                        },
                        other => ProtocolError::Service {
                            service: RSD_SVC_CRYPTEXD.to_owned(),
                            message: format!(
                                "failed reading DDI artifact {filename} from {url} (cap {max_bytes} bytes): {other}"
                            ),
                        },
                    })?;

                if (bytes.len() as u64) > max_bytes {
                    return Err(ProtocolError::Service {
                        service: RSD_SVC_CRYPTEXD.to_owned(),
                        message: format!(
                            "DDI artifact {filename} exceeded size cap of {max_bytes} bytes"
                        ),
                    });
                }
                if let Some(expected) = expected_size {
                    if (bytes.len() as u64) != expected {
                        return Err(ProtocolError::Service {
                            service: RSD_SVC_CRYPTEXD.to_owned(),
                            message: format!(
                                "DDI artifact {filename} size mismatch: expected {expected} bytes, got {}",
                                bytes.len()
                            ),
                        });
                    }
                }
                Ok(bytes)
            })
            .await
            .map_err(|e| ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!("DDI download worker panicked: {e}"),
            })?;
        }

        // Local file path or `file://` URI.
        let path = if url.starts_with("file://") {
            decode_file_uri(&url)
        } else {
            PathBuf::from(&url)
        };
        let meta = tokio::fs::metadata(&path)
            .await
            .map_err(|e| ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!(
                    "local DDI artifact {} unreadable at {}: {e}",
                    artifact.filename,
                    path.display()
                ),
            })?;
        if meta.len() > max_bytes {
            return Err(ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!(
                    "local DDI artifact {} ({} bytes) exceeds cap of {max_bytes} bytes",
                    artifact.filename,
                    meta.len()
                ),
            });
        }
        let bytes = tokio::fs::read(&path).await?;
        if let Some(expected) = artifact.size_bytes {
            if (bytes.len() as u64) != expected {
                return Err(ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!(
                        "local DDI artifact {} size mismatch: expected {expected} bytes, got {}",
                        artifact.filename,
                        bytes.len()
                    ),
                });
            }
        }
        Ok(bytes)
    }
}

/// Query installed Cryptexes over RSD (`com.apple.security.cryptexd.remote`).
///
/// Returns `(identifier, version)` pairs (e.g. `("com.apple.MobileAsset.DDI", "27.3")`).
pub async fn query_installed_cryptexes_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
) -> ProtocolResult<Vec<(String, String)>> {
    let client = CryptexdClient::connect_rsd(provider, handshake).await?;
    let installed = client.copy_installed().await?;
    Ok(installed
        .into_iter()
        .map(|c| (c.identifier, c.version))
        .collect())
}

/// Filter installed cryptex `(identifier, version)` pairs and return the first actual
/// DeveloperDiskImage cryptex rather than arbitrary system cryptexes.
pub fn find_mounted_ddi_cryptex(cryptexes: &[(String, String)]) -> Option<(String, String)> {
    cryptexes
        .iter()
        .find(|(id, _)| {
            let lower = id.trim().to_ascii_lowercase();
            lower == "com.apple.mobile.developerdiskimage"
                || lower.starts_with("com.apple.mobile.developerdiskimage.")
                || lower.starts_with("com.apple.ddi.")
                || lower.ends_with(".developerdiskimage")
                || lower.contains("developerdiskimage")
                || lower.split(['.', '-', '_', '/']).any(|seg| seg == "ddi")
        })
        .cloned()
}

/// Query the currently installed DeveloperDiskImage cryptex over RSD, if any.
pub async fn query_installed_ddi_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
) -> ProtocolResult<Option<(String, String)>> {
    let installed = query_installed_cryptexes_rsd(provider, handshake).await?;
    Ok(find_mounted_ddi_cryptex(&installed))
}

fn required_auto_ddi_files(
    ios_version: IosOsVersion,
) -> (&'static [&'static str], DdiMountMechanism, &'static str) {
    match ios_version.expected_ddi_mount_mechanism() {
        DdiMountMechanism::Cryptex => (CRYPTEX_DDI_FILES, DdiMountMechanism::Cryptex, "cryptex"),
        DdiMountMechanism::PersonalizedDmg => (
            PERSONALIZED_DDI_FILES,
            DdiMountMechanism::PersonalizedDmg,
            "personalized",
        ),
        DdiMountMechanism::LegacyDeveloperDiskImage => (
            LEGACY_DDI_FILES,
            DdiMountMechanism::LegacyDeveloperDiskImage,
            "legacy",
        ),
    }
}

/// Validate that `BuildManifest.plist` bytes parse as a non-empty `plist::Dictionary`
/// containing `"BuildIdentities"` (catches HTML 404/gateway pages and truncated downloads).
pub fn validate_build_manifest_plist(bytes: &[u8]) -> ProtocolResult<()> {
    if bytes.is_empty() {
        return Err(ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: "BuildManifest.plist is empty".to_owned(),
        });
    }
    let val: plist::Value = plist::from_bytes(bytes).map_err(|e| ProtocolError::Service {
        service: RSD_SVC_CRYPTEXD.to_owned(),
        message: format!("BuildManifest.plist is not a valid plist (possible HTML error page or truncated download): {e}"),
    })?;
    let dict = val.as_dictionary().ok_or_else(|| ProtocolError::Service {
        service: RSD_SVC_CRYPTEXD.to_owned(),
        message: "BuildManifest.plist root must be a plist dictionary".to_owned(),
    })?;
    if dict.is_empty() || !dict.contains_key("BuildIdentities") {
        return Err(ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: "BuildManifest.plist missing required 'BuildIdentities' dictionary entry"
                .to_owned(),
        });
    }
    Ok(())
}

/// Safely resolve a manifest-declared relative asset path inside `restore_dir`,
/// rejecting path traversal (`..`), absolute paths, backslashes, and NUL bytes.
fn resolve_confined_manifest_path(restore_dir: &Path, rel: &str) -> ProtocolResult<PathBuf> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('\\') {
        return Err(ProtocolError::InvalidArgument(format!(
            "unsafe BuildManifest.plist asset path: {rel:?}"
        )));
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            std::path::Component::Normal(seg) => clean.push(seg),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(ProtocolError::InvalidArgument(format!(
                    "BuildManifest.plist asset path escapes restore dir: {rel:?}"
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(ProtocolError::InvalidArgument(format!(
            "empty BuildManifest.plist asset path: {rel:?}"
        )));
    }
    Ok(restore_dir.join(clean))
}

/// Enforce canonical symlink confinement: `candidate` must exist as a regular non-empty file
/// whose `canonicalize()`d path remains strictly inside `canonicalize(root_dir)`.
fn ensure_confined_existing_file(root_dir: &Path, candidate: &Path) -> ProtocolResult<PathBuf> {
    let canon_root = std::fs::canonicalize(root_dir).map_err(|e| {
        ProtocolError::InvalidArgument(format!(
            "cannot canonicalize DDI bundle root {}: {e}",
            root_dir.display()
        ))
    })?;
    let canon_file = std::fs::canonicalize(candidate).map_err(|e| ProtocolError::Service {
        service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
        message: format!(
            "DDI asset missing or unreadable ({}): {e}",
            candidate.display()
        ),
    })?;
    if !canon_file.starts_with(&canon_root) {
        return Err(ProtocolError::InvalidArgument(format!(
            "DDI asset '{}' escapes bundle root '{}' via symlink",
            candidate.display(),
            root_dir.display()
        )));
    }
    let meta = std::fs::metadata(&canon_file)?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "DDI asset is empty or not a regular file: {}",
                candidate.display()
            ),
        });
    }
    if meta.len() > DEFAULT_MAX_DDI_ARTIFACT_BYTES {
        return Err(ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "DDI asset '{}' exceeds size limit ({} > {} bytes)",
                candidate.display(),
                meta.len(),
                DEFAULT_MAX_DDI_ARTIFACT_BYTES
            ),
        });
    }
    Ok(candidate.to_path_buf())
}

/// Resolve `dir` or `dir/Restore`, verifying that any `Restore/` subdirectory stays canonically
/// confined inside `dir` (rejecting symlink escape).
fn resolve_restore_dir_confined(dir: &Path) -> ProtocolResult<PathBuf> {
    let canon_root = std::fs::canonicalize(dir).map_err(|e| {
        ProtocolError::InvalidArgument(format!(
            "cannot canonicalize DDI directory {}: {e}",
            dir.display()
        ))
    })?;
    let direct_manifest = dir.join("BuildManifest.plist");
    if direct_manifest.exists() || std::fs::symlink_metadata(&direct_manifest).is_ok() {
        let _ = ensure_confined_existing_file(dir, &direct_manifest)?;
        return Ok(dir.to_path_buf());
    }
    let restore_sub = dir.join("Restore");
    if restore_sub.exists() || std::fs::symlink_metadata(&restore_sub).is_ok() {
        let canon_sub = std::fs::canonicalize(&restore_sub)?;
        if !canon_sub.starts_with(&canon_root) {
            return Err(ProtocolError::InvalidArgument(format!(
                "DDI Restore subdirectory '{}' escapes bundle root '{}' via symlink",
                restore_sub.display(),
                dir.display()
            )));
        }
        let sub_manifest = restore_sub.join("BuildManifest.plist");
        if sub_manifest.exists() || std::fs::symlink_metadata(&sub_manifest).is_ok() {
            let _ = ensure_confined_existing_file(&restore_sub, &sub_manifest)?;
            return Ok(restore_sub);
        }
    }
    Ok(dir.to_path_buf())
}

/// Validate that a Cryptex1 DDI bundle directory has a valid, confined `BuildManifest.plist`
/// and that every referenced Cryptex1 asset (and present `Image.dmg*` payload) stays strictly
/// confined within the canonical bundle root (no symlink escape).
pub fn validate_cryptex1_bundle_confinement(dir: &Path) -> ProtocolResult<PathBuf> {
    let resolved_dir = resolve_restore_dir_confined(dir)?;
    let manifest_path = resolved_dir.join("BuildManifest.plist");
    ensure_confined_existing_file(&resolved_dir, &manifest_path)?;
    let manifest_bytes = read_bounded_file(
        &manifest_path,
        MAX_BUILD_MANIFEST_BYTES,
        "BuildManifest.plist",
    )?;
    validate_build_manifest_plist(&manifest_bytes)?;
    let asset_paths = extract_build_manifest_asset_paths(&manifest_bytes)?;
    for rel in &asset_paths {
        let p = resolve_confined_manifest_path(&resolved_dir, rel)?;
        ensure_confined_existing_file(&resolved_dir, &p)?;
    }
    for &flat in &CRYPTEX_DDI_FILES[1..] {
        let p = resolved_dir.join(flat);
        if p.exists() || std::fs::symlink_metadata(&p).is_ok() {
            ensure_confined_existing_file(&resolved_dir, &p)?;
        }
    }
    Ok(resolved_dir)
}

/// Extract `ProductBuildVersion` from `BuildManifest.plist` bytes (if present).
pub fn extract_build_manifest_build_version(manifest_bytes: &[u8]) -> Option<String> {
    let val: plist::Value = plist::from_bytes(manifest_bytes).ok()?;
    val.as_dictionary()?
        .get("ProductBuildVersion")?
        .as_string()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Extract ALL deduplicated, relative `Info.Path` asset entries from `BuildManifest.plist`
/// (`BuildIdentities[*].Manifest[*]`) — covering BOTH personalized and non-personalized
/// payload entries so symlink confinement and integrity checks never skip non-personalized
/// Cryptex1/trustcache/metadata payloads.
pub fn extract_build_manifest_asset_paths(manifest_bytes: &[u8]) -> ProtocolResult<Vec<String>> {
    validate_build_manifest_plist(manifest_bytes)?;
    let val: plist::Value = plist::from_bytes(manifest_bytes)?;
    let dict = val.as_dictionary().ok_or_else(|| ProtocolError::Service {
        service: RSD_SVC_CRYPTEXD.to_owned(),
        message: "BuildManifest.plist root must be a plist dictionary".to_owned(),
    })?;
    let identities = dict
        .get("BuildIdentities")
        .and_then(plist::Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut all_paths = Vec::new();
    for identity in &identities {
        let Some(manifest) = identity
            .as_dictionary()
            .and_then(|d| d.get("Manifest"))
            .and_then(plist::Value::as_dictionary)
        else {
            continue;
        };
        for entry in manifest.values() {
            let Some(info) = entry
                .as_dictionary()
                .and_then(|d| d.get("Info"))
                .and_then(plist::Value::as_dictionary)
            else {
                continue;
            };
            let Some(path) = info
                .get("Path")
                .and_then(plist::Value::as_string)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            // Validate path safety upfront so malicious manifests fail closed.
            let _ = resolve_confined_manifest_path(Path::new("."), path)?;
            if !all_paths.iter().any(|p| p == path) {
                all_paths.push(path.to_owned());
            }
        }
    }

    Ok(all_paths)
}

/// Inspect `BuildManifest.plist` at `manifest_path` using bounded reads ([`MAX_BUILD_MANIFEST_BYTES`])
/// and structured plist parsing, returning `true` iff any `BuildIdentity` declares Cryptex1
/// manifest entries (e.g. `Cryptex1,AppOS`, `Cryptex1,SystemOS`, `Cryptex1,AppTrustCache`,
/// `Cryptex1,SystemTrustCache`, or `Info.RestoreBehavior` containing `"Cryptex"`).
pub fn is_cryptex1_build_manifest(manifest_path: &Path) -> ProtocolResult<bool> {
    let manifest_bytes = read_bounded_file(
        manifest_path,
        MAX_BUILD_MANIFEST_BYTES,
        "BuildManifest.plist",
    )?;
    validate_build_manifest_plist(&manifest_bytes)?;
    Ok(build_manifest_has_cryptex1_entries(&manifest_bytes))
}

fn parse_manifest_id_u64(val: &plist::Value) -> Option<u64> {
    match val {
        plist::Value::Integer(n) => n.as_unsigned(),
        plist::Value::String(s) => {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).ok()
            } else {
                trimmed.parse::<u64>().ok()
            }
        }
        _ => None,
    }
}

/// Resolved PersonalizedDMG DDI asset paths discovered from `BuildManifest.plist`
/// (or flat filenames only when `BuildManifest.plist` is absent).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedPersonalizedDdiAssets {
    pub restore_dir: PathBuf,
    pub build_manifest_path: Option<PathBuf>,
    pub image_path: PathBuf,
    pub trustcache_path: PathBuf,
    pub build_version: Option<String>,
}

/// Discover PersonalizedDMG assets (`image_path` + `trustcache_path`) inside `dir` (or `dir/Restore`),
/// optionally pinning selection to the `BuildIdentity` matching the target device's `(ApBoardID, ApChipID)`.
///
/// When `BuildManifest.plist` is present, parses `BuildIdentities[*]` to select BOTH the
/// PersonalizedDMG image and LoadableTrustCache from the **same** `BuildIdentity` (matching
/// `board_id` / `chip_id` whenever provided, so TSS personalization and mounted payloads always
/// come from the exact same identity) and enforces canonical symlink confinement + size bounds
/// strictly inside `restore_dir`. Falls back to flat filenames (`Image.dmg` / `Image.dmg.trustcache`)
/// ONLY when `BuildManifest.plist` is absent.
pub fn discover_personalized_ddi_assets_for_device(
    dir: &Path,
    board_id: Option<u64>,
    chip_id: Option<u64>,
) -> ProtocolResult<ResolvedPersonalizedDdiAssets> {
    let resolved_dir = resolve_restore_dir_confined(dir)?;
    let build_manifest_path = resolved_dir.join("BuildManifest.plist");

    if build_manifest_path.exists() || std::fs::symlink_metadata(&build_manifest_path).is_ok() {
        ensure_confined_existing_file(&resolved_dir, &build_manifest_path)?;
        let manifest_bytes = read_bounded_file(
            &build_manifest_path,
            MAX_BUILD_MANIFEST_BYTES,
            "BuildManifest.plist",
        )?;
        validate_build_manifest_plist(&manifest_bytes)?;
        let build_version = extract_build_manifest_build_version(&manifest_bytes).or_else(|| {
            resolved_dir
                .parent()
                .and_then(|p| {
                    let vp = p.join("version.plist");
                    ensure_confined_existing_file(p, &vp).ok()?;
                    read_bounded_file(&vp, MAX_BUILD_MANIFEST_BYTES, "version.plist").ok()
                })
                .and_then(|b| extract_build_manifest_build_version(&b))
        });

        let val: plist::Value = plist::from_bytes(&manifest_bytes)?;
        let identities = val
            .as_dictionary()
            .and_then(|d| d.get("BuildIdentities"))
            .and_then(plist::Value::as_array)
            .cloned()
            .unwrap_or_default();

        // Select BOTH PersonalizedDMG and LoadableTrustCache from the SAME BuildIdentity
        // (and matching `(ApBoardID, ApChipID)` whenever provided).
        let mut last_identity_err: Option<ProtocolError> = None;
        for identity in &identities {
            let Some(id_dict) = identity.as_dictionary() else {
                continue;
            };
            if let Some(want_board) = board_id {
                let id_board = id_dict.get("ApBoardID").and_then(parse_manifest_id_u64);
                if id_board != Some(want_board) {
                    continue;
                }
            }
            if let Some(want_chip) = chip_id {
                let id_chip = id_dict.get("ApChipID").and_then(parse_manifest_id_u64);
                if id_chip != Some(want_chip) {
                    continue;
                }
            }
            let Some(manifest) = id_dict
                .get("Manifest")
                .and_then(plist::Value::as_dictionary)
            else {
                continue;
            };

            let mut preferred_dmg: Option<String> = None;
            let mut fallback_dmg: Option<String> = None;
            let mut preferred_tc: Option<String> = None;
            let mut fallback_tc: Option<String> = None;

            for (key, entry) in manifest {
                let Some(path) = entry
                    .as_dictionary()
                    .and_then(|d| d.get("Info"))
                    .and_then(plist::Value::as_dictionary)
                    .and_then(|i| i.get("Path"))
                    .and_then(plist::Value::as_string)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                // Validate path syntax immediately so malicious manifests fail closed.
                let _ = resolve_confined_manifest_path(&resolved_dir, path)?;
                let key_lower = key.to_ascii_lowercase();
                let path_lower = path.to_ascii_lowercase();

                if key == "PersonalizedDMG"
                    || key_lower.contains("personalizeddmg")
                    || key_lower.contains("developerdiskimage")
                {
                    if preferred_dmg.is_none() {
                        preferred_dmg = Some(path.to_owned());
                    }
                } else if path_lower.ends_with(".dmg")
                    && !key_lower.starts_with("cryptex1")
                    && fallback_dmg.is_none()
                {
                    fallback_dmg = Some(path.to_owned());
                }

                if key == "LoadableTrustCache"
                    || (key_lower.contains("trustcache") && !key_lower.starts_with("cryptex1"))
                {
                    if preferred_tc.is_none() {
                        preferred_tc = Some(path.to_owned());
                    }
                } else if path_lower.ends_with(".trustcache")
                    && !key_lower.starts_with("cryptex1")
                    && fallback_tc.is_none()
                {
                    fallback_tc = Some(path.to_owned());
                }
            }

            let (Some(dmg_rel), Some(tc_rel)) =
                (preferred_dmg.or(fallback_dmg), preferred_tc.or(fallback_tc))
            else {
                continue;
            };

            let image_candidate = resolve_confined_manifest_path(&resolved_dir, &dmg_rel)?;
            let tc_candidate = resolve_confined_manifest_path(&resolved_dir, &tc_rel)?;
            match (
                ensure_confined_existing_file(&resolved_dir, &image_candidate),
                ensure_confined_existing_file(&resolved_dir, &tc_candidate),
            ) {
                (Ok(image_path), Ok(trustcache_path)) => {
                    return Ok(ResolvedPersonalizedDdiAssets {
                        restore_dir: resolved_dir,
                        build_manifest_path: Some(build_manifest_path),
                        image_path,
                        trustcache_path,
                        build_version,
                    });
                }
                (Err(err), _) | (_, Err(err)) => {
                    // Fail immediately on symlink escape; record missing asset error otherwise.
                    if matches!(err, ProtocolError::InvalidArgument(_)) {
                        return Err(err);
                    }
                    last_identity_err = Some(err);
                }
            }
        }

        if let Some(err) = last_identity_err {
            return Err(err);
        }
        return Err(ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "BuildManifest.plist in {} contains no single BuildIdentity matching (board_id={board_id:?}, chip_id={chip_id:?}) with both PersonalizedDMG and LoadableTrustCache assets",
                resolved_dir.display()
            ),
        });
    }

    // Flat filename fallback ONLY when BuildManifest.plist is absent (still enforcing symlink confinement).
    let image_candidate = if resolved_dir.join("Image.dmg").exists()
        || std::fs::symlink_metadata(resolved_dir.join("Image.dmg")).is_ok()
    {
        resolved_dir.join("Image.dmg")
    } else if resolved_dir.join("Firmware").join("Image.dmg").exists()
        || std::fs::symlink_metadata(resolved_dir.join("Firmware").join("Image.dmg")).is_ok()
    {
        resolved_dir.join("Firmware").join("Image.dmg")
    } else {
        return Err(ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "BuildManifest.plist absent and flat Image.dmg missing in {}",
                resolved_dir.display()
            ),
        });
    };
    let image_path = ensure_confined_existing_file(&resolved_dir, &image_candidate)?;

    let tc_candidate = if resolved_dir.join("Image.dmg.trustcache").exists()
        || std::fs::symlink_metadata(resolved_dir.join("Image.dmg.trustcache")).is_ok()
    {
        resolved_dir.join("Image.dmg.trustcache")
    } else if resolved_dir
        .join("Firmware")
        .join("Image.dmg.trustcache")
        .exists()
        || std::fs::symlink_metadata(resolved_dir.join("Firmware").join("Image.dmg.trustcache"))
            .is_ok()
    {
        resolved_dir.join("Firmware").join("Image.dmg.trustcache")
    } else {
        return Err(ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "BuildManifest.plist absent and flat Image.dmg.trustcache missing in {}",
                resolved_dir.display()
            ),
        });
    };
    let trustcache_path = ensure_confined_existing_file(&resolved_dir, &tc_candidate)?;

    Ok(ResolvedPersonalizedDdiAssets {
        restore_dir: resolved_dir,
        build_manifest_path: None,
        image_path,
        trustcache_path,
        build_version: None,
    })
}

/// Discover PersonalizedDMG assets (`image_path` + `trustcache_path`) inside `dir` (or `dir/Restore`)
/// without filtering by device `(ApBoardID, ApChipID)`. Prefer
/// [`discover_personalized_ddi_assets_for_device`] when device hardware IDs are known.
pub fn discover_personalized_ddi_assets(
    dir: &Path,
) -> ProtocolResult<ResolvedPersonalizedDdiAssets> {
    discover_personalized_ddi_assets_for_device(dir, None, None)
}

fn build_manifest_has_cryptex1_entries(manifest_bytes: &[u8]) -> bool {
    let Ok(val) = plist::from_bytes::<plist::Value>(manifest_bytes) else {
        return false;
    };
    let Some(identities) = val
        .as_dictionary()
        .and_then(|d| d.get("BuildIdentities"))
        .and_then(plist::Value::as_array)
    else {
        return false;
    };
    identities.iter().any(|identity| {
        let Some(id_dict) = identity.as_dictionary() else {
            return false;
        };
        let has_cryptex_manifest = id_dict
            .get("Manifest")
            .and_then(plist::Value::as_dictionary)
            .is_some_and(|manifest| {
                manifest
                    .keys()
                    .any(|k| k.to_ascii_lowercase().starts_with("cryptex1"))
            });
        let has_cryptex_behavior = id_dict
            .get("Info")
            .and_then(plist::Value::as_dictionary)
            .and_then(|info| info.get("RestoreBehavior"))
            .and_then(plist::Value::as_string)
            .is_some_and(|rb| rb.to_ascii_lowercase().contains("cryptex"));
        has_cryptex_manifest || has_cryptex_behavior
    })
}

fn directory_has_cryptex1_metadata(candidate: &Path, manifest_bytes: &[u8]) -> bool {
    if build_manifest_has_cryptex1_entries(manifest_bytes) {
        return true;
    }
    let has_info =
        ensure_confined_existing_file(candidate, &candidate.join("Image.dmg.cryptex_info")).is_ok();
    let has_root_hash =
        ensure_confined_existing_file(candidate, &candidate.join("Image.dmg.root_hash")).is_ok();
    has_info && has_root_hash
}

fn directory_has_valid_ddi_files(
    dir: &Path,
    mechanism: DdiMountMechanism,
    required: &[&str],
) -> Option<PathBuf> {
    let candidate = resolve_restore_dir_confined(dir).ok()?;
    if mechanism == DdiMountMechanism::LegacyDeveloperDiskImage {
        for filename in required {
            ensure_confined_existing_file(&candidate, &candidate.join(filename)).ok()?;
        }
        return Some(candidate);
    }

    let manifest_path = candidate.join("BuildManifest.plist");
    if manifest_path.is_file() {
        ensure_confined_existing_file(&candidate, &manifest_path).ok()?;
        let manifest_bytes = read_bounded_file(
            &manifest_path,
            MAX_BUILD_MANIFEST_BYTES,
            "BuildManifest.plist",
        )
        .ok()?;
        validate_build_manifest_plist(&manifest_bytes).ok()?;
        if mechanism == DdiMountMechanism::Cryptex
            && !directory_has_cryptex1_metadata(&candidate, &manifest_bytes)
        {
            return None;
        }
        let manifest_paths = extract_build_manifest_asset_paths(&manifest_bytes).ok()?;
        if !manifest_paths.is_empty() {
            // Verify every BuildManifest.plist-declared asset exists, is non-empty, and is canonically confined.
            for rel in &manifest_paths {
                let p = resolve_confined_manifest_path(&candidate, rel).ok()?;
                ensure_confined_existing_file(&candidate, &p).ok()?;
            }
            if mechanism == DdiMountMechanism::PersonalizedDmg {
                // Ensure a single BuildIdentity names both personalized DMG + trustcache assets.
                discover_personalized_ddi_assets(&candidate).ok()?;
            }
            return Some(candidate);
        }
        // Empty BuildIdentities fallback (e.g. minimal manifest in unit tests): verify flat required files.
        for filename in required {
            ensure_confined_existing_file(&candidate, &candidate.join(filename)).ok()?;
        }
        return Some(candidate);
    }

    None
}

/// Discover a locally installed macOS Xcode Developer Disk Image directory for an exact
/// [`IosOsVersion`] within the provided search roots.
pub fn discover_local_xcode_ddi_dir_for_version_in(
    ios_version: IosOsVersion,
    search_roots: &[&Path],
) -> Option<PathBuf> {
    let (required, mechanism, _) = required_auto_ddi_files(ios_version);
    let mut best_match: Option<(u8, String, PathBuf)> = None;

    for root in search_roots {
        if !root.is_dir() {
            continue;
        }
        if let Some(valid) = directory_has_valid_ddi_files(root, mechanism, required) {
            return Some(valid);
        }

        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();

        for sub in subdirs {
            let Some(valid) = directory_has_valid_ddi_files(&sub, mechanism, required) else {
                continue;
            };
            let name = sub
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();
            let lower = name.to_ascii_lowercase();
            let exact_ver = format!("{}.{}", ios_version.major, ios_version.minor);
            let priority = if ios_version.major > 0
                && (name.starts_with(&exact_ver)
                    || name.starts_with(&format!("{}.", ios_version.major))
                    || name == ios_version.major.to_string())
            {
                3
            } else if (mechanism == DdiMountMechanism::Cryptex && lower.contains("cryptex"))
                || (mechanism == DdiMountMechanism::PersonalizedDmg
                    && (lower.contains("personalized") || lower.contains("ios_ddi")))
                || (mechanism == DdiMountMechanism::LegacyDeveloperDiskImage
                    && lower.contains("legacy"))
            {
                2
            } else {
                1
            };

            let replace = match &best_match {
                None => true,
                Some((best_p, best_name, _)) => {
                    priority > *best_p || (priority == *best_p && name > *best_name)
                }
            };
            if replace {
                best_match = Some((priority, name, valid));
            }
        }
    }

    best_match.map(|(_, _, p)| p)
}

/// Discover a locally installed macOS Xcode Developer Disk Image directory for `ios_version`,
/// checking `/Library/Developer/DeveloperDiskImages` and
/// `/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/DeviceSupport`.
pub fn discover_local_xcode_ddi_dir_for_version(ios_version: IosOsVersion) -> Option<PathBuf> {
    let roots = [
        Path::new("/Library/Developer/DeveloperDiskImages"),
        Path::new(
            "/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/DeviceSupport",
        ),
    ];
    discover_local_xcode_ddi_dir_for_version_in(ios_version, &roots)
}

/// Discover a locally installed macOS Xcode Developer Disk Image directory for `ios_major`
/// within the provided search roots (helper enabling deterministic testing on all platforms).
pub fn discover_local_xcode_ddi_dir_in(ios_major: u16, search_roots: &[&Path]) -> Option<PathBuf> {
    let ver = if ios_major == 0 {
        IosOsVersion::new(27, 0, 0)
    } else {
        IosOsVersion::new(ios_major, 0, 0)
    };
    discover_local_xcode_ddi_dir_for_version_in(ver, search_roots)
}

/// Discover a locally installed macOS Xcode Developer Disk Image directory for `ios_major`,
/// checking `/Library/Developer/DeveloperDiskImages` and
/// `/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/DeviceSupport`.
pub fn discover_local_xcode_ddi_dir(ios_major: u16) -> Option<PathBuf> {
    let roots = [
        Path::new("/Library/Developer/DeveloperDiskImages"),
        Path::new(
            "/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/DeviceSupport",
        ),
    ];
    discover_local_xcode_ddi_dir_in(ios_major, &roots)
}

/// Return default local Developer Disk Image search roots:
/// macOS Xcode locations, `agent-iphone`'s local DDI cache (`~/.cache/agent-iphone/ddi`),
/// and existing local `~/.pymobiledevice3` DDI cache directories when present.
pub fn default_local_ddi_search_roots(cache_root: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = vec![
        PathBuf::from("/Library/Developer/DeveloperDiskImages"),
        PathBuf::from(
            "/Applications/Xcode.app/Contents/Developer/Platforms/iPhoneOS.platform/DeviceSupport",
        ),
    ];
    let local_cache = cache_root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_ddi_cache_dir);
    roots.push(local_cache);
    if let Some(home) = dirs::home_dir() {
        let pmd3_root = home.join(".pymobiledevice3");
        if pmd3_root.is_dir() {
            roots.push(pmd3_root.join("PersonalizedImages"));
            roots.push(pmd3_root.join("DeveloperDiskImages"));
            roots.push(pmd3_root);
        }
    }
    roots
}

/// Discover a locally staged Developer Disk Image directory for `ios_version` across
/// local macOS Xcode installations and user DDI caches (`~/.cache/agent-iphone/ddi` and
/// `~/.pymobiledevice3` if present).
pub fn discover_local_ddi_dir_for_version(
    ios_version: IosOsVersion,
    cache_root: Option<&Path>,
) -> Option<PathBuf> {
    let roots = default_local_ddi_search_roots(cache_root);
    let refs: Vec<&Path> = roots.iter().map(PathBuf::as_path).collect();
    discover_local_xcode_ddi_dir_for_version_in(ios_version, &refs)
}

fn write_file_atomic(target: &Path, bytes: &[u8]) -> ProtocolResult<()> {
    let parent = target.parent().ok_or_else(|| {
        ProtocolError::InvalidArgument(format!("target path has no parent: {}", target.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    let filename = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp_name = format!(
        ".{filename}.part.{}.{}",
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);
    let write_res: ProtocolResult<()> = (|| {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    #[cfg(windows)]
    let rename_res = match std::fs::rename(&tmp_path, target) {
        Ok(()) => Ok(()),
        Err(_) => {
            if target.exists() {
                let _ = std::fs::remove_file(target);
            }
            std::fs::rename(&tmp_path, target)
        }
    };
    #[cfg(not(windows))]
    let rename_res = std::fs::rename(&tmp_path, target);
    if let Err(err) = rename_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn resolve_auto_ddi_base_url(base_url_override: Option<&str>) -> Option<String> {
    if let Some(raw) = base_url_override.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(raw.trim_end_matches('/').to_owned());
    }
    if let Ok(env_url) = std::env::var(DDI_BASE_URL_ENV) {
        let trimmed = env_url.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.trim_end_matches('/').to_owned());
        }
    }
    None
}

fn ensure_auto_ddi_bundle_for_build_with_roots_blocking(
    ios_version: IosOsVersion,
    build_version: Option<&str>,
    cache_root: Option<&Path>,
    local_search_roots: &[&Path],
    base_url_override: Option<&str>,
    expected_sha256: Option<&BTreeMap<String, String>>,
) -> ProtocolResult<AutoDdiBundle> {
    let (required_files, mechanism, mech_tag) = required_auto_ddi_files(ios_version);
    let explicit_base_url = resolve_auto_ddi_base_url(base_url_override);

    // Prefer local Xcode / cached DDI directories whenever no explicit URL override is given.
    if explicit_base_url.is_none() {
        if let Some(local_dir) =
            discover_local_xcode_ddi_dir_for_version_in(ios_version, local_search_roots)
        {
            let mut verified_artifacts = Vec::new();
            let mut all_digests_ok = true;
            if let Some(digests) = expected_sha256 {
                for &filename in required_files {
                    if let Some(expected) = digests.get(filename) {
                        let p = local_dir.join(filename);
                        if !p.is_file() {
                            all_digests_ok = false;
                            break;
                        }
                        let res = verify_sha256_file(&p, expected)?;
                        if !res.verified {
                            all_digests_ok = false;
                            break;
                        }
                        verified_artifacts.push(res);
                    }
                }
            }
            if all_digests_ok {
                let files = if mechanism == DdiMountMechanism::PersonalizedDmg {
                    match discover_personalized_ddi_assets(&local_dir) {
                        Ok(assets) => {
                            let mut out = Vec::new();
                            if let Some(mp) = assets.build_manifest_path {
                                out.push(mp);
                            }
                            out.push(assets.image_path);
                            out.push(assets.trustcache_path);
                            out
                        }
                        Err(_) => required_files.iter().map(|f| local_dir.join(f)).collect(),
                    }
                } else {
                    required_files.iter().map(|f| local_dir.join(f)).collect()
                };
                return Ok(AutoDdiBundle {
                    dir: local_dir,
                    mechanism,
                    source_url: None,
                    from_cache: true,
                    files,
                    verified_artifacts,
                });
            }
        }

        return Err(ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: format!(
                "No local Developer Disk Image (DDI) found for iOS {}.{}.{} ({mech_tag}) and {DDI_BASE_URL_ENV} is not set. Mount the Developer Disk Image once via Xcode, pass `--ddi-dir <path>` or `--ddi-manifest <manifest.json>`, or set `{DDI_BASE_URL_ENV}=<base-url>` to download from a DDI mirror you control.",
                ios_version.major, ios_version.minor, ios_version.patch
            ),
        });
    }

    let base_url = explicit_base_url.expect("checked is_some above");

    // Build version/build-keyed cache directory (`<os_version>_<build>`).
    let effective_build_tag = build_version
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(mech_tag);
    let subdir_name = ddi_cache_subdir_key(ios_version, Some(effective_build_tag));

    let root = cache_root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_ddi_cache_dir);
    let target_dir = root.join(subdir_name);
    std::fs::create_dir_all(&target_dir)?;

    let source_stamp_path = target_dir.join(".source");
    let source_matches = std::fs::read_to_string(&source_stamp_path)
        .ok()
        .is_some_and(|s| s.trim() == base_url);

    if !source_matches && source_stamp_path.exists() {
        for &filename in required_files {
            let _ = std::fs::remove_file(target_dir.join(filename));
        }
        let _ = std::fs::remove_file(&source_stamp_path);
    }

    // Build effective caller-provided SHA-256 verification expectations.
    let mut effective_pins: BTreeMap<String, (String, Option<u64>)> = BTreeMap::new();
    if let Some(caller_digests) = expected_sha256 {
        for (filename, sha) in caller_digests {
            effective_pins.insert(filename.clone(), (sha.clone(), None));
        }
    }

    let agent_config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build();
    let agent: ureq::Agent = agent_config.into();

    let mut downloaded_any = false;
    let mut files = Vec::with_capacity(required_files.len());
    let mut verified_artifacts = Vec::new();

    for &filename in required_files {
        let dest_path = target_dir.join(filename);
        let pin = effective_pins.get(filename);

        let cached_valid = if source_matches && dest_path.is_file() {
            let read_cap = if filename == "BuildManifest.plist" {
                MAX_BUILD_MANIFEST_BYTES
            } else {
                pin.and_then(|(_, sz)| *sz)
                    .unwrap_or(DEFAULT_MAX_DDI_ARTIFACT_BYTES)
            };
            match ensure_confined_existing_file(&target_dir, &dest_path)
                .and_then(|p| read_bounded_file(&p, read_cap, filename))
            {
                Ok(existing) if !existing.is_empty() => {
                    let manifest_ok = if filename == "BuildManifest.plist" {
                        validate_build_manifest_plist(&existing).is_ok()
                    } else {
                        true
                    };
                    if !manifest_ok {
                        false
                    } else if let Some((expected_sha, expected_size)) = pin {
                        let size_ok = expected_size.is_none_or(|sz| existing.len() as u64 == sz);
                        if !size_ok {
                            false
                        } else {
                            let res = verify_sha256_bytes(filename, &existing, expected_sha);
                            if res.verified {
                                verified_artifacts.push(res);
                                true
                            } else {
                                false
                            }
                        }
                    } else {
                        true
                    }
                }
                _ => false,
            }
        } else {
            false
        };

        if cached_valid {
            files.push(dest_path);
            continue;
        }

        let url = format!("{base_url}/{filename}");
        let mut resp = agent.get(&url).call().map_err(|e| ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: format!("HTTP request failed for auto DDI {filename} ({url}): {e}"),
        })?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!("HTTP {status} fetching auto DDI artifact {filename} from {url}"),
            });
        }

        let read_limit = pin
            .and_then(|(_, sz)| *sz)
            .unwrap_or(DEFAULT_MAX_DDI_ARTIFACT_BYTES);
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(read_limit)
            .read_to_vec()
            .map_err(|e| ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!("failed reading auto DDI artifact {filename} from {url}: {e}"),
            })?;

        if bytes.is_empty() {
            return Err(ProtocolError::Service {
                service: RSD_SVC_CRYPTEXD.to_owned(),
                message: format!("downloaded auto DDI artifact {filename} from {url} is empty"),
            });
        }

        if filename == "BuildManifest.plist" {
            validate_build_manifest_plist(&bytes)?;
        }

        if let Some((expected_sha, expected_size)) = pin {
            if let Some(sz) = expected_size {
                if bytes.len() as u64 != *sz {
                    return Err(ProtocolError::Service {
                        service: RSD_SVC_CRYPTEXD.to_owned(),
                        message: format!(
                            "auto DDI artifact {filename} size mismatch: expected {sz} bytes, got {}",
                            bytes.len()
                        ),
                    });
                }
            }
            let res = verify_sha256_bytes(filename, &bytes, expected_sha);
            if !res.verified {
                return Err(ProtocolError::Service {
                    service: RSD_SVC_CRYPTEXD.to_owned(),
                    message: format!(
                        "auto DDI artifact {filename} SHA-256 mismatch: expected {}, got {}",
                        res.expected_sha256, res.actual_sha256
                    ),
                });
            }
            verified_artifacts.push(res);
        }

        write_file_atomic(&dest_path, &bytes)?;
        downloaded_any = true;
        files.push(dest_path);
    }

    if !source_matches || downloaded_any {
        write_file_atomic(&source_stamp_path, base_url.as_bytes())?;
    }

    Ok(AutoDdiBundle {
        dir: target_dir,
        mechanism,
        source_url: Some(base_url),
        from_cache: !downloaded_any,
        files,
        verified_artifacts,
    })
}

/// Blocking DDI resolver, downloader, validator, and cache manager with an explicit
/// optional `build_version` for collision-free `<os_version>_<build>` cache subdirectories.
///
/// 1. Routes strictly via [`IosOsVersion::expected_ddi_mount_mechanism`] (`>= 26.4` Cryptex1,
///    `17.0..=26.3` PersonalizedDMG, `< 17.0` LegacyDeveloperDiskImage).
/// 2. When no explicit `base_url_override` / `AGENT_IPHONE_DDI_URL` is configured, checks
///    local macOS Xcode DDI directories and local user DDI caches (`~/.cache/agent-iphone/ddi`,
///    `~/.pymobiledevice3`) via [`discover_local_ddi_dir_for_version`]. Returns an actionable
///    guidance error if no local DDI exists and no download URL is configured.
/// 3. When a user-configured URL (`base_url_override` or `AGENT_IPHONE_DDI_URL`) is supplied,
///    stores downloads in `<cache_root>/<os_version>_<build>`, verifies caller-provided
///    `expected_sha256`, writes atomically via `.part.<pid>.<uuid>` + `sync_all()` + `rename()`,
///    and validates `BuildManifest.plist` contains `"BuildIdentities"`.
pub fn ensure_auto_ddi_bundle_for_build_blocking(
    ios_version: IosOsVersion,
    build_version: Option<&str>,
    cache_root: Option<&Path>,
    base_url_override: Option<&str>,
    expected_sha256: Option<&BTreeMap<String, String>>,
) -> ProtocolResult<AutoDdiBundle> {
    let default_roots = default_local_ddi_search_roots(cache_root);
    let root_refs: Vec<&Path> = default_roots.iter().map(PathBuf::as_path).collect();
    ensure_auto_ddi_bundle_for_build_with_roots_blocking(
        ios_version,
        build_version,
        cache_root,
        &root_refs,
        base_url_override,
        expected_sha256,
    )
}

/// Blocking zero-config DDI resolver, downloader, validator, and cache manager.
pub fn ensure_auto_ddi_bundle_blocking(
    ios_version: IosOsVersion,
    cache_root: Option<&Path>,
    base_url_override: Option<&str>,
    expected_sha256: Option<&BTreeMap<String, String>>,
) -> ProtocolResult<AutoDdiBundle> {
    ensure_auto_ddi_bundle_for_build_blocking(
        ios_version,
        None,
        cache_root,
        base_url_override,
        expected_sha256,
    )
}

/// Async zero-config DDI resolver with explicit optional `build_version` for `<os_version>_<build>` caching.
pub async fn ensure_auto_ddi_bundle_for_build(
    ios_version: IosOsVersion,
    build_version: Option<&str>,
    cache_root: Option<&Path>,
    base_url_override: Option<&str>,
    expected_sha256: Option<&BTreeMap<String, String>>,
) -> ProtocolResult<AutoDdiBundle> {
    let build_owned = build_version.map(ToOwned::to_owned);
    let cache_root_owned = cache_root.map(Path::to_path_buf);
    let base_url_owned = base_url_override.map(ToOwned::to_owned);
    let expected_owned = expected_sha256.cloned();

    tokio::task::spawn_blocking(move || {
        ensure_auto_ddi_bundle_for_build_blocking(
            ios_version,
            build_owned.as_deref(),
            cache_root_owned.as_deref(),
            base_url_owned.as_deref(),
            expected_owned.as_ref(),
        )
    })
    .await
    .map_err(|e| ProtocolError::Service {
        service: RSD_SVC_CRYPTEXD.to_owned(),
        message: format!("auto DDI worker task panicked: {e}"),
    })?
}

/// Async zero-config DDI resolver, downloader, validator, and cache manager.
///
/// Offloads blocking HTTP and filesystem operations onto [`tokio::task::spawn_blocking`].
pub async fn ensure_auto_ddi_bundle(
    ios_version: IosOsVersion,
    cache_root: Option<&Path>,
    base_url_override: Option<&str>,
    expected_sha256: Option<&BTreeMap<String, String>>,
) -> ProtocolResult<AutoDdiBundle> {
    ensure_auto_ddi_bundle_for_build(
        ios_version,
        None,
        cache_root,
        base_url_override,
        expected_sha256,
    )
    .await
}

/// Personalize (via Apple TSS) and install a Cryptex1 DDI bundle from `restore_dir` over RSD
/// (`com.apple.security.cryptexd.remote`).
///
/// `restore_dir` must contain `BuildManifest.plist` and the four Cryptex1 payloads referenced
/// therein (or a `Restore/` subdirectory with the same layout), all canonically confined inside
/// `restore_dir` (symlink escapes are rejected before loading). Returns `(identifier, version)`.
pub async fn mount_cryptex1_bundle_rsd<P: RsdProvider>(
    provider: &mut P,
    handshake: &mut RsdHandshake,
    restore_dir: &Path,
) -> ProtocolResult<(String, String)> {
    let resolved_dir = validate_cryptex1_bundle_confinement(restore_dir)?;
    let assets = Cryptex1Assets::load(&resolved_dir).await?;
    let installed = install_ddi(provider, handshake, &assets).await?;
    Ok((installed.identifier, installed.version))
}

/// Query whether a DDI of `image_type` (e.g. `"Personalized"` or `"Developer"`) is currently
/// mounted over USB lockdownd `com.apple.mobile.mobile_image_mounter`.
pub async fn lookup_mounted_ddi_usb(
    provider: &dyn IdeviceProvider,
    image_type: &str,
) -> ProtocolResult<Option<Vec<u8>>> {
    let mut mounter = ImageMounter::connect(provider).await?;
    match mounter.lookup_image(image_type).await {
        Ok(sig) => Ok(Some(sig)),
        Err(IdeviceError::NotFound) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Mount a Personalized DeveloperDiskImage bundle from `restore_dir` over USB lockdownd
/// `com.apple.mobile.mobile_image_mounter`, selecting the exact `BuildIdentity` matching
/// `(board_id, chip_id)` when provided so TSS ticket and mounted payloads stay coupled.
pub async fn mount_personalized_ddi_usb_for_device(
    provider: &dyn IdeviceProvider,
    restore_dir: &Path,
    unique_chip_id: u64,
    board_id: Option<u64>,
    chip_id: Option<u64>,
) -> ProtocolResult<()> {
    let restore_dir_owned = restore_dir.to_path_buf();
    let (build_manifest, image, trust_cache) = tokio::task::spawn_blocking(move || {
        let assets =
            discover_personalized_ddi_assets_for_device(&restore_dir_owned, board_id, chip_id)?;
        let build_manifest_path = assets.build_manifest_path.ok_or_else(|| ProtocolError::Service {
            service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
            message: format!(
                "missing BuildManifest.plist in {} (required for PersonalizedDMG TSS personalization)",
                assets.restore_dir.display()
            ),
        })?;
        let build_manifest = read_bounded_file(
            &build_manifest_path,
            MAX_BUILD_MANIFEST_BYTES,
            "BuildManifest.plist",
        )?;
        let image = read_bounded_file(
            &assets.image_path,
            DEFAULT_MAX_DDI_ARTIFACT_BYTES,
            "PersonalizedDMG",
        )?;
        let trust_cache = read_bounded_file(
            &assets.trustcache_path,
            DEFAULT_MAX_DDI_ARTIFACT_BYTES,
            "LoadableTrustCache",
        )?;
        Ok::<_, ProtocolError>((build_manifest, image, trust_cache))
    })
    .await
    .map_err(|e| ProtocolError::Service {
        service: SVC_MOBILE_IMAGE_MOUNTER.to_owned(),
        message: format!("DDI bundle read task failed: {e}"),
    })??;

    let mut mounter = ImageMounter::connect(provider).await?;
    mounter
        .mount_personalized(
            provider,
            image,
            trust_cache,
            &build_manifest,
            None,
            unique_chip_id,
        )
        .await?;
    Ok(())
}

/// Mount a Personalized DeveloperDiskImage bundle from `restore_dir` over USB lockdownd
/// `com.apple.mobile.mobile_image_mounter` (fallback when RSD tunnel is not yet active).
pub async fn mount_personalized_ddi_usb(
    provider: &dyn IdeviceProvider,
    restore_dir: &Path,
    unique_chip_id: u64,
) -> ProtocolResult<()> {
    mount_personalized_ddi_usb_for_device(provider, restore_dir, unique_chip_id, None, None).await
}

/// Async device mounter trait abstracting `cryptexd` (iOS 27+) and `mobile_image_mounter`.
#[async_trait]
pub trait CryptexMounter: Send + Sync {
    /// Returns currently mounted DDI build string if any (e.g. `"27B52"`).
    async fn mounted_ddi_build(&mut self) -> ProtocolResult<Option<String>>;

    /// Mount verified local DDI artifacts from `build_dir` onto the target device.
    async fn mount_cryptex_bundle(
        &mut self,
        manifest: &CryptexDdiManifest,
        build_dir: &Path,
    ) -> ProtocolResult<()>;
}

/// Download (if needed), SHA-256 verify, and mount a Cryptex DDI via `cryptexd` within `timeout`.
pub async fn install_cryptex_ddi<F, M>(
    manifest: &CryptexDdiManifest,
    store: &CryptexDdiStore,
    fetcher: &F,
    mounter: &mut M,
    timeout: Duration,
) -> ProtocolResult<DdiInstallOutcome>
where
    F: DdiArtifactFetcher,
    M: CryptexMounter,
{
    let build_dir = store.version_build_dir(&manifest.ios_version, &manifest.build_version);
    let verified_artifacts = match store.verify_cached_manifest(manifest) {
        Ok(existing) => existing,
        Err(_) => {
            let mut verified = Vec::with_capacity(manifest.artifacts.len());
            for artifact in &manifest.artifacts {
                let bytes = fetcher.fetch_artifact(artifact).await?;
                let (_, res) =
                    store.store_verified_artifact_for_manifest(manifest, artifact, &bytes)?;
                verified.push(res);
            }
            verified
        }
    };

    tokio::time::timeout(timeout, mounter.mount_cryptex_bundle(manifest, &build_dir))
        .await
        .map_err(|_| {
            ProtocolError::Timeout(format!(
                "cryptexd DDI mount timed out after {:.0}s for build {}",
                timeout.as_secs_f64(),
                manifest.build_version
            ))
        })??;

    Ok(DdiInstallOutcome {
        state: DdiInstallState::InstalledAndMounted,
        mechanism: manifest.mount_mechanism,
        build_version: Some(manifest.build_version.clone()),
        cache_dir: build_dir,
        verified_artifacts,
    })
}

/// Ensure a compatible DDI is mounted for `device_os`, automatically downloading, verifying
/// SHA-256 digests, and mounting via `cryptexd` when missing or older than `device_os`.
pub async fn ensure_ddi_installed<F, M>(
    device_os: IosOsVersion,
    catalog: &[CryptexDdiManifest],
    store: &CryptexDdiStore,
    fetcher: &F,
    mounter: &mut M,
) -> ProtocolResult<DdiInstallOutcome>
where
    F: DdiArtifactFetcher,
    M: CryptexMounter,
{
    if let Some(current_build) = mounter.mounted_ddi_build().await? {
        let info = DdiBuildInfo::parse(&current_build);
        if !info.is_older_than_os(device_os) {
            return Ok(DdiInstallOutcome {
                state: DdiInstallState::AlreadyMounted,
                mechanism: device_os.expected_ddi_mount_mechanism(),
                build_version: Some(current_build.clone()),
                cache_dir: store.build_dir(&current_build),
                verified_artifacts: Vec::new(),
            });
        }
    }

    let manifest =
        select_ddi_for_ios_version(catalog, device_os).ok_or_else(|| ProtocolError::Service {
            service: RSD_SVC_CRYPTEXD.to_owned(),
            message: format!(
                "no Cryptex DDI manifest available for iOS {}.{}.{}",
                device_os.major, device_os.minor, device_os.patch
            ),
        })?;

    install_cryptex_ddi(
        manifest,
        store,
        fetcher,
        mounter,
        DEFAULT_CRYPTEX_INSTALL_TIMEOUT,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MemoryFetcher {
        blobs: HashMap<String, Vec<u8>>,
    }

    #[async_trait]
    impl DdiArtifactFetcher for MemoryFetcher {
        async fn fetch_artifact(&self, artifact: &CryptexDdiArtifact) -> ProtocolResult<Vec<u8>> {
            self.blobs
                .get(&artifact.url)
                .cloned()
                .ok_or_else(|| ProtocolError::InvalidArgument(format!("missing {}", artifact.url)))
        }
    }

    struct MockMounter {
        mounted: Option<String>,
        mount_calls: usize,
    }

    #[async_trait]
    impl CryptexMounter for MockMounter {
        async fn mounted_ddi_build(&mut self) -> ProtocolResult<Option<String>> {
            Ok(self.mounted.clone())
        }

        async fn mount_cryptex_bundle(
            &mut self,
            manifest: &CryptexDdiManifest,
            _build_dir: &Path,
        ) -> ProtocolResult<()> {
            self.mount_calls += 1;
            self.mounted = Some(manifest.build_version.clone());
            Ok(())
        }
    }

    #[tokio::test]
    async fn downloads_verifies_sha256_and_mounts_cryptex_ddi() {
        let dmg_bytes = b"fake-cryptex-ddi-image-bytes".to_vec();
        let tc_bytes = b"fake-trustcache-bytes".to_vec();
        let manifest = CryptexDdiManifest {
            ios_version: "27.3".into(),
            build_version: "27D50".into(),
            mount_mechanism: DdiMountMechanism::Cryptex,
            artifacts: vec![
                CryptexDdiArtifact {
                    filename: "Image.dmg".into(),
                    url: "https://example.invalid/27D50/Image.dmg".into(),
                    sha256: sha256_hex(&dmg_bytes),
                    size_bytes: Some(dmg_bytes.len() as u64),
                },
                CryptexDdiArtifact {
                    filename: "Image.dmg.trustcache".into(),
                    url: "https://example.invalid/27D50/Image.dmg.trustcache".into(),
                    sha256: sha256_hex(&tc_bytes),
                    size_bytes: Some(tc_bytes.len() as u64),
                },
            ],
        };

        let tmp = tempfile::tempdir().unwrap();
        let store = CryptexDdiStore::new(tmp.path().to_path_buf());
        let fetcher = MemoryFetcher {
            blobs: HashMap::from([
                ("https://example.invalid/27D50/Image.dmg".into(), dmg_bytes),
                (
                    "https://example.invalid/27D50/Image.dmg.trustcache".into(),
                    tc_bytes,
                ),
            ]),
        };
        let mut mounter = MockMounter {
            mounted: Some("26A340".into()), // too old for iOS 27.3
            mount_calls: 0,
        };

        let outcome = ensure_ddi_installed(
            IosOsVersion::new(27, 3, 0),
            std::slice::from_ref(&manifest),
            &store,
            &fetcher,
            &mut mounter,
        )
        .await
        .unwrap();
        assert_eq!(outcome.state, DdiInstallState::InstalledAndMounted);
        assert_eq!(outcome.build_version.as_deref(), Some("27D50"));
        assert_eq!(outcome.verified_artifacts.len(), 2);
        assert!(outcome.verified_artifacts.iter().all(|v| v.verified));
        assert_eq!(mounter.mount_calls, 1);

        // Second call sees 27D50 already mounted -> no-op.
        let second = ensure_ddi_installed(
            IosOsVersion::new(27, 3, 0),
            &[manifest],
            &store,
            &fetcher,
            &mut mounter,
        )
        .await
        .unwrap();
        assert_eq!(second.state, DdiInstallState::AlreadyMounted);
        assert_eq!(mounter.mount_calls, 1);
    }

    #[tokio::test]
    async fn rejects_corrupted_sha256_artifact() {
        let manifest = CryptexDdiManifest {
            ios_version: "27.3".into(),
            build_version: "27D50".into(),
            mount_mechanism: DdiMountMechanism::Cryptex,
            artifacts: vec![CryptexDdiArtifact {
                filename: "Image.dmg".into(),
                url: "https://example.invalid/bad".into(),
                sha256: "0".repeat(64),
                size_bytes: None,
            }],
        };
        let tmp = tempfile::tempdir().unwrap();
        let store = CryptexDdiStore::new(tmp.path().to_path_buf());
        let fetcher = MemoryFetcher {
            blobs: HashMap::from([("https://example.invalid/bad".into(), b"corrupt".to_vec())]),
        };
        let mut mounter = MockMounter {
            mounted: None,
            mount_calls: 0,
        };
        let err = install_cryptex_ddi(
            &manifest,
            &store,
            &fetcher,
            &mut mounter,
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert_eq!(mounter.mount_calls, 0);
    }

    async fn spawn_test_http_server(
        routes: HashMap<String, (u16, Vec<u8>)>,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let Ok(n) = sock.read(&mut buf).await else {
                    continue;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (status, body) = routes
                    .get(path)
                    .cloned()
                    .unwrap_or_else(|| (404, b"not found".to_vec()));
                let reason = match status {
                    200 => "OK",
                    404 => "Not Found",
                    _ => "Error",
                };
                let header = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(&body).await;
                let _ = sock.shutdown().await;
            }
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn http_or_local_fetcher_downloads_verifies_and_rejects_tampering() {
        let dmg_bytes = b"real-http-cryptex-dmg-payload".to_vec();
        let tc_bytes = b"real-http-trustcache-payload".to_vec();
        let tampered_bytes = b"tampered-bytes-do-not-match!".to_vec();
        let (addr, server) = spawn_test_http_server(HashMap::from([
            ("/27D50/Image.dmg".to_owned(), (200, dmg_bytes.clone())),
            (
                "/27D50/Image.dmg.trustcache".to_owned(),
                (200, tc_bytes.clone()),
            ),
            ("/27D50/Tampered.dmg".to_owned(), (200, tampered_bytes)),
            ("/27D50/Oversized.dmg".to_owned(), (200, vec![b'X'; 64])),
        ]))
        .await;

        let fetcher = HttpOrLocalDdiFetcher::new(Duration::from_secs(5));
        let manifest = CryptexDdiManifest {
            ios_version: "27.3".into(),
            build_version: "27D50".into(),
            mount_mechanism: DdiMountMechanism::Cryptex,
            artifacts: vec![
                CryptexDdiArtifact {
                    filename: "Image.dmg".into(),
                    url: format!("http://{addr}/27D50/Image.dmg"),
                    sha256: sha256_hex(&dmg_bytes),
                    size_bytes: Some(dmg_bytes.len() as u64),
                },
                CryptexDdiArtifact {
                    filename: "Image.dmg.trustcache".into(),
                    url: format!("http://{addr}/27D50/Image.dmg.trustcache"),
                    sha256: sha256_hex(&tc_bytes),
                    size_bytes: Some(tc_bytes.len() as u64),
                },
            ],
        };

        let tmp = tempfile::tempdir().unwrap();
        let store = CryptexDdiStore::new(tmp.path().to_path_buf());
        let mut mounter = MockMounter {
            mounted: None,
            mount_calls: 0,
        };
        let outcome = install_cryptex_ddi(
            &manifest,
            &store,
            &fetcher,
            &mut mounter,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        assert_eq!(outcome.state, DdiInstallState::InstalledAndMounted);
        assert_eq!(outcome.verified_artifacts.len(), 2);
        assert_eq!(mounter.mount_calls, 1);

        // Tampered payload fails SHA-256 verification and never calls mounter.
        let tampered_manifest = CryptexDdiManifest {
            ios_version: "27.3".into(),
            build_version: "27D51".into(),
            mount_mechanism: DdiMountMechanism::Cryptex,
            artifacts: vec![CryptexDdiArtifact {
                filename: "Image.dmg".into(),
                url: format!("http://{addr}/27D50/Tampered.dmg"),
                sha256: sha256_hex(&dmg_bytes),
                size_bytes: None,
            }],
        };
        let err = install_cryptex_ddi(
            &tampered_manifest,
            &store,
            &fetcher,
            &mut mounter,
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert_eq!(mounter.mount_calls, 1);

        // HTTP 404 rejected.
        let missing = CryptexDdiArtifact {
            filename: "Missing.dmg".into(),
            url: format!("http://{addr}/27D50/does-not-exist"),
            sha256: sha256_hex(&dmg_bytes),
            size_bytes: None,
        };
        let err_404 = fetcher.fetch_artifact(&missing).await.unwrap_err();
        assert!(err_404.to_string().contains("HTTP 404"));

        // Size cap enforcement.
        let oversized = CryptexDdiArtifact {
            filename: "Oversized.dmg".into(),
            url: format!("http://{addr}/27D50/Oversized.dmg"),
            sha256: sha256_hex(&[b'X'; 64]),
            size_bytes: Some(16),
        };
        let err_cap = fetcher.fetch_artifact(&oversized).await.unwrap_err();
        assert!(err_cap.to_string().contains("exceeded size cap"));

        // Local path and file:// URI support.
        let local_file = tmp.path().join("local_image.dmg");
        std::fs::write(&local_file, &dmg_bytes).unwrap();
        let local_artifact = CryptexDdiArtifact {
            filename: "local_image.dmg".into(),
            url: format!("file://{}", local_file.display()),
            sha256: sha256_hex(&dmg_bytes),
            size_bytes: Some(dmg_bytes.len() as u64),
        };
        let fetched = fetcher.fetch_artifact(&local_artifact).await.unwrap();
        assert_eq!(fetched, dmg_bytes);

        server.abort();
    }

    fn valid_build_manifest_bytes() -> Vec<u8> {
        let mut root = plist::Dictionary::new();
        root.insert("BuildIdentities".into(), plist::Value::Array(vec![]));
        let mut buf = Vec::new();
        plist::to_writer_xml(&mut buf, &plist::Value::Dictionary(root)).unwrap();
        buf
    }

    #[test]
    fn filters_ddi_cryptex_identifiers_and_discovers_local_xcode_ddi() {
        let cryptexes = vec![
            ("com.apple.cryptex.app.os".to_owned(), "27.3".to_owned()),
            (
                "com.apple.MobileAsset.OSBrain".to_owned(),
                "27.3".to_owned(),
            ),
            (
                "com.apple.MobileAsset.DeveloperDiskImage".to_owned(),
                "27.3".to_owned(),
            ),
        ];
        assert_eq!(
            find_mounted_ddi_cryptex(&cryptexes),
            Some((
                "com.apple.MobileAsset.DeveloperDiskImage".to_owned(),
                "27.3".to_owned()
            ))
        );

        let non_ddi = vec![
            ("com.apple.cryptex.system".to_owned(), "27.3".to_owned()),
            ("com.apple.os.cryptex".to_owned(), "27.3".to_owned()),
        ];
        assert_eq!(find_mounted_ddi_cryptex(&non_ddi), None);

        let ddi_short = vec![
            ("com.apple.cryptex.system".to_owned(), "27.3".to_owned()),
            ("com.apple.MobileAsset.DDI".to_owned(), "27.3".to_owned()),
        ];
        assert_eq!(
            find_mounted_ddi_cryptex(&ddi_short),
            Some(("com.apple.MobileAsset.DDI".to_owned(), "27.3".to_owned()))
        );

        // Local Xcode DDI discovery test
        let tmp = tempfile::tempdir().unwrap();
        let cryptex_dir = tmp.path().join("Xcode_iOS_DDI_Cryptex");
        std::fs::create_dir_all(&cryptex_dir).unwrap();
        std::fs::write(
            cryptex_dir.join("BuildManifest.plist"),
            valid_build_manifest_bytes(),
        )
        .unwrap();
        for f in &CRYPTEX_DDI_FILES[1..] {
            std::fs::write(cryptex_dir.join(f), b"payload-data").unwrap();
        }
        let found = discover_local_xcode_ddi_dir_in(27, &[tmp.path()]);
        assert_eq!(found, Some(cryptex_dir));
    }

    #[tokio::test]
    async fn auto_ddi_downloads_caches_invalidates_source_and_rejects_html_manifest() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let manifest_v1 = valid_build_manifest_bytes();
        let manifest_v2 = {
            let mut root = plist::Dictionary::new();
            root.insert("BuildIdentities".into(), plist::Value::Array(vec![]));
            root.insert("ManifestVersion".into(), plist::Value::String("v2".into()));
            let mut buf = Vec::new();
            plist::to_writer_xml(&mut buf, &plist::Value::Dictionary(root)).unwrap();
            buf
        };

        let hits = Arc::new(AtomicUsize::new(0));
        let routes: Arc<HashMap<String, (u16, Vec<u8>)>> = Arc::new(HashMap::from([
            ("/v1/BuildManifest.plist".into(), (200, manifest_v1.clone())),
            ("/v1/Image.dmg".into(), (200, b"v1-dmg-bytes".to_vec())),
            (
                "/v1/Image.dmg.trustcache".into(),
                (200, b"v1-trustcache".to_vec()),
            ),
            (
                "/v1/Image.dmg.cryptex_info".into(),
                (200, b"v1-cryptex-info".to_vec()),
            ),
            (
                "/v1/Image.dmg.root_hash".into(),
                (200, b"v1-root-hash".to_vec()),
            ),
            ("/v2/BuildManifest.plist".into(), (200, manifest_v2.clone())),
            ("/v2/Image.dmg".into(), (200, b"v2-dmg-bytes".to_vec())),
            (
                "/v2/Image.dmg.trustcache".into(),
                (200, b"v2-trustcache".to_vec()),
            ),
            (
                "/v2/Image.dmg.cryptex_info".into(),
                (200, b"v2-cryptex-info".to_vec()),
            ),
            (
                "/v2/Image.dmg.root_hash".into(),
                (200, b"v2-root-hash".to_vec()),
            ),
            (
                "/html-error/BuildManifest.plist".into(),
                (200, b"<html><body>404 Gateway Page</body></html>".to_vec()),
            ),
            (
                "/pers/BuildManifest.plist".into(),
                (200, manifest_v1.clone()),
            ),
            ("/pers/Image.dmg".into(), (200, b"pers-dmg".to_vec())),
            (
                "/pers/Image.dmg.trustcache".into(),
                (200, b"pers-tc".to_vec()),
            ),
        ]));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits_srv = Arc::clone(&hits);
        let routes_srv = Arc::clone(&routes);
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let Ok(n) = sock.read(&mut buf).await else {
                    continue;
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (status, body) = routes_srv
                    .get(path)
                    .cloned()
                    .unwrap_or_else(|| (404, b"not found".to_vec()));
                let header = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(header.as_bytes()).await;
                let _ = sock.write_all(&body).await;
                let _ = sock.shutdown().await;
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let v1_url = format!("http://{addr}/v1");
        let digests = BTreeMap::from([
            ("Image.dmg".to_owned(), sha256_hex(b"v1-dmg-bytes")),
            ("BuildManifest.plist".to_owned(), sha256_hex(&manifest_v1)),
        ]);

        // 1. Fresh download (Cryptex1 for iOS 27.3)
        let bundle1 = ensure_auto_ddi_bundle(
            IosOsVersion::new(27, 3, 0),
            Some(tmp.path()),
            Some(&v1_url),
            Some(&digests),
        )
        .await
        .unwrap();
        assert!(!bundle1.from_cache);
        assert_eq!(bundle1.mechanism, DdiMountMechanism::Cryptex);
        assert_eq!(bundle1.files.len(), 5);
        assert_eq!(bundle1.verified_artifacts.len(), 2);
        assert_eq!(hits.load(Ordering::SeqCst), 5);
        assert_eq!(
            std::fs::read(bundle1.dir.join("Image.dmg")).unwrap(),
            b"v1-dmg-bytes"
        );

        // 2. Cache hit -> zero HTTP requests
        let bundle2 = ensure_auto_ddi_bundle(
            IosOsVersion::new(27, 3, 0),
            Some(tmp.path()),
            Some(&v1_url),
            Some(&digests),
        )
        .await
        .unwrap();
        assert!(bundle2.from_cache);
        assert_eq!(hits.load(Ordering::SeqCst), 5);

        // 3. `.source` URL change -> invalidates stale cache and redownloads v2
        let v2_url = format!("http://{addr}/v2");
        let bundle3 = ensure_auto_ddi_bundle(
            IosOsVersion::new(27, 3, 0),
            Some(tmp.path()),
            Some(&v2_url),
            None,
        )
        .await
        .unwrap();
        assert!(!bundle3.from_cache);
        assert_eq!(hits.load(Ordering::SeqCst), 10);
        assert_eq!(
            std::fs::read(bundle3.dir.join("Image.dmg")).unwrap(),
            b"v2-dmg-bytes"
        );

        // 4. HTML error page disguised as HTTP 200 BuildManifest.plist is rejected
        let html_url = format!("http://{addr}/html-error");
        let err = ensure_auto_ddi_bundle(
            IosOsVersion::new(27, 3, 0),
            Some(tmp.path()),
            Some(&html_url),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("BuildManifest.plist"),
            "unexpected error: {err}"
        );

        // 5. Personalized DDI for iOS 18.5 downloads 3 files into version/build-keyed `18.5.0_personalized`
        let pers_url = format!("http://{addr}/pers");
        let pers_bundle = ensure_auto_ddi_bundle(
            IosOsVersion::new(18, 5, 0),
            Some(tmp.path()),
            Some(&pers_url),
            None,
        )
        .await
        .unwrap();
        assert_eq!(pers_bundle.mechanism, DdiMountMechanism::PersonalizedDmg);
        assert_eq!(pers_bundle.files.len(), 3);
        assert!(pers_bundle.dir.ends_with("18.5.0_personalized"));

        // 6. Exact 26.3 vs 26.4 routing boundary + collision-free `<os_version>_<build>` cache subdirs!
        let b263 = ensure_auto_ddi_bundle_for_build(
            IosOsVersion::new(26, 3, 0),
            Some("26C50"),
            Some(tmp.path()),
            Some(&pers_url),
            None,
        )
        .await
        .unwrap();
        assert_eq!(b263.mechanism, DdiMountMechanism::PersonalizedDmg);
        assert_eq!(b263.files.len(), 3);
        assert!(b263.dir.ends_with("26.3.0_26C50"));

        let b264 = ensure_auto_ddi_bundle_for_build(
            IosOsVersion::new(26, 4, 0),
            Some("26D50"),
            Some(tmp.path()),
            Some(&v1_url),
            None,
        )
        .await
        .unwrap();
        assert_eq!(b264.mechanism, DdiMountMechanism::Cryptex);
        assert_eq!(b264.files.len(), 5);
        assert!(b264.dir.ends_with("26.4.0_26D50"));
        assert_ne!(b263.dir, b264.dir);
        assert!(b263.dir.join("Image.dmg").is_file());
        assert!(b264.dir.join("Image.dmg").is_file());

        server.abort();
    }

    #[test]
    fn c1_7_routing_boundary_pinned_digests_and_build_manifest_asset_discovery() {
        // 1. Exact routing alignment between preflight.rs and ddi.rs:
        //    < 17.0 -> Legacy, 17.0..=26.3 -> PersonalizedDmg, >= 26.4 -> Cryptex
        let cases = [
            (
                IosOsVersion::new(16, 7, 8),
                DdiMountMechanism::LegacyDeveloperDiskImage,
                2usize,
            ),
            (
                IosOsVersion::new(17, 0, 0),
                DdiMountMechanism::PersonalizedDmg,
                3,
            ),
            (
                IosOsVersion::new(26, 3, 9),
                DdiMountMechanism::PersonalizedDmg,
                3,
            ),
            (IosOsVersion::new(26, 4, 0), DdiMountMechanism::Cryptex, 5),
            (IosOsVersion::new(27, 3, 0), DdiMountMechanism::Cryptex, 5),
        ];
        for (ver, expected_mech, expected_files) in cases {
            assert_eq!(ver.expected_ddi_mount_mechanism(), expected_mech);
            let (files, mech, _) = required_auto_ddi_files(ver);
            assert_eq!(mech, expected_mech);
            assert_eq!(files.len(), expected_files);
        }

        // 2. When no local DDI exists and no AGENT_IPHONE_DDI_URL is configured, fail closed
        //    with an actionable message guiding the user to Xcode, --ddi-dir, or AGENT_IPHONE_DDI_URL.
        let empty_tmp = tempfile::tempdir().unwrap();
        let missing_err = ensure_auto_ddi_bundle_for_build_with_roots_blocking(
            IosOsVersion::new(27, 3, 0),
            None,
            Some(empty_tmp.path()),
            &[empty_tmp.path()],
            None,
            None,
        )
        .unwrap_err();
        let missing_msg = missing_err.to_string();
        assert!(
            missing_msg.contains("Xcode")
                && missing_msg.contains("--ddi-dir")
                && missing_msg.contains(DDI_BASE_URL_ENV),
            "expected actionable missing-DDI error, got: {missing_msg}"
        );

        // 2b. Locally cached DDI inside a user cache directory (e.g. ~/.cache/agent-iphone/ddi
        //     or ~/.pymobiledevice3) is discovered and reused with zero HTTP downloads.
        let cached_cryptex_dir = empty_tmp.path().join("27.3.0_cryptex");
        std::fs::create_dir_all(&cached_cryptex_dir).unwrap();
        std::fs::write(
            cached_cryptex_dir.join("BuildManifest.plist"),
            valid_build_manifest_bytes(),
        )
        .unwrap();
        for f in &CRYPTEX_DDI_FILES[1..] {
            std::fs::write(cached_cryptex_dir.join(f), b"cached-payload").unwrap();
        }
        let local_bundle = ensure_auto_ddi_bundle_for_build_with_roots_blocking(
            IosOsVersion::new(27, 3, 0),
            None,
            Some(empty_tmp.path()),
            &[empty_tmp.path()],
            None,
            None,
        )
        .unwrap();
        assert!(local_bundle.from_cache);
        assert_eq!(local_bundle.source_url, None);
        assert_eq!(local_bundle.dir, cached_cryptex_dir);
        assert_eq!(local_bundle.mechanism, DdiMountMechanism::Cryptex);

        // 3. BuildManifest.plist-aware asset discovery (e.g. Apple Xcode `022-22070-072.dmg` +
        //    `Firmware/022-22070-072.dmg.trustcache`)
        let tmp = tempfile::tempdir().unwrap();
        let restore_dir = tmp.path().join("iOS_DDI").join("Restore");
        std::fs::create_dir_all(restore_dir.join("Firmware")).unwrap();

        let make_manifest = |dmg_path: &str, tc_path: &str| -> Vec<u8> {
            let mut dmg_info = plist::Dictionary::new();
            dmg_info.insert("Path".into(), plist::Value::String(dmg_path.into()));
            dmg_info.insert("Personalize".into(), plist::Value::Boolean(true));
            let mut dmg_entry = plist::Dictionary::new();
            dmg_entry.insert("Info".into(), plist::Value::Dictionary(dmg_info));

            let mut tc_info = plist::Dictionary::new();
            tc_info.insert("Path".into(), plist::Value::String(tc_path.into()));
            tc_info.insert("Personalize".into(), plist::Value::Boolean(true));
            let mut tc_entry = plist::Dictionary::new();
            tc_entry.insert("Info".into(), plist::Value::Dictionary(tc_info));

            let mut manifest = plist::Dictionary::new();
            manifest.insert(
                "PersonalizedDMG".into(),
                plist::Value::Dictionary(dmg_entry),
            );
            manifest.insert(
                "LoadableTrustCache".into(),
                plist::Value::Dictionary(tc_entry),
            );

            let mut identity = plist::Dictionary::new();
            identity.insert("Manifest".into(), plist::Value::Dictionary(manifest));

            let mut root = plist::Dictionary::new();
            root.insert(
                "ProductBuildVersion".into(),
                plist::Value::String("27A5228h".into()),
            );
            root.insert(
                "BuildIdentities".into(),
                plist::Value::Array(vec![plist::Value::Dictionary(identity)]),
            );
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();
            xml
        };

        let manifest_xml =
            make_manifest("022-22070-072.dmg", "Firmware/022-22070-072.dmg.trustcache");
        std::fs::write(restore_dir.join("BuildManifest.plist"), &manifest_xml).unwrap();
        std::fs::write(
            restore_dir.join("022-22070-072.dmg"),
            b"xcode-personalized-dmg",
        )
        .unwrap();
        std::fs::write(
            restore_dir.join("Firmware/022-22070-072.dmg.trustcache"),
            b"xcode-trustcache",
        )
        .unwrap();

        let assets = discover_personalized_ddi_assets(&tmp.path().join("iOS_DDI")).unwrap();
        assert_eq!(assets.restore_dir, restore_dir);
        assert_eq!(assets.image_path, restore_dir.join("022-22070-072.dmg"));
        assert_eq!(
            assets.trustcache_path,
            restore_dir.join("Firmware/022-22070-072.dmg.trustcache")
        );
        assert_eq!(assets.build_version.as_deref(), Some("27A5228h"));

        // Local Xcode discovery ALSO recognizes BuildManifest.plist-referenced filenames for iOS 26.3!
        let found =
            discover_local_xcode_ddi_dir_for_version_in(IosOsVersion::new(26, 3, 0), &[tmp.path()]);
        assert_eq!(found, Some(restore_dir.clone()));

        // A PersonalizedDMG-only directory (no Cryptex1* manifest entries and no cryptex_info/root_hash)
        // MUST NOT falsely match as a valid iOS 26.4+ / 27+ Cryptex DDI!
        assert_eq!(
            discover_local_xcode_ddi_dir_for_version_in(IosOsVersion::new(26, 4, 0), &[tmp.path()],),
            None,
            "PersonalizedDMG-only dir must not match as Cryptex DDI"
        );
        assert_eq!(
            discover_local_xcode_ddi_dir_for_version_in(IosOsVersion::new(27, 3, 0), &[tmp.path()],),
            None
        );

        // A directory with Cryptex1* entries in BuildManifest.plist DOES match iOS 26.4+ Cryptex!
        let cryptex_root = tmp.path().join("cryptex-manifest-only");
        let cryptex_restore = cryptex_root.join("Restore");
        std::fs::create_dir_all(&cryptex_restore).unwrap();
        let cryptex_manifest_xml = {
            let mut app_os_info = plist::Dictionary::new();
            app_os_info.insert("Path".into(), plist::Value::String("Image.dmg".into()));
            app_os_info.insert("Personalize".into(), plist::Value::Boolean(true));
            let mut app_os = plist::Dictionary::new();
            app_os.insert("Info".into(), plist::Value::Dictionary(app_os_info));
            let mut manifest = plist::Dictionary::new();
            manifest.insert("Cryptex1,AppOS".into(), plist::Value::Dictionary(app_os));
            let mut identity = plist::Dictionary::new();
            identity.insert("Manifest".into(), plist::Value::Dictionary(manifest));
            let mut root = plist::Dictionary::new();
            root.insert(
                "BuildIdentities".into(),
                plist::Value::Array(vec![plist::Value::Dictionary(identity)]),
            );
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();
            xml
        };
        std::fs::write(
            cryptex_restore.join("BuildManifest.plist"),
            &cryptex_manifest_xml,
        )
        .unwrap();
        std::fs::write(cryptex_restore.join("Image.dmg"), b"cryptex-dmg").unwrap();
        assert_eq!(
            discover_local_xcode_ddi_dir_for_version_in(
                IosOsVersion::new(26, 4, 0),
                &[&cryptex_root],
            ),
            Some(cryptex_restore)
        );

        // When BuildManifest.plist IS present and references a missing file, MUST NOT fall back to flat Image.dmg!
        let broken_dir = tmp.path().join("broken-manifest");
        std::fs::create_dir_all(&broken_dir).unwrap();
        std::fs::write(broken_dir.join("BuildManifest.plist"), &manifest_xml).unwrap();
        std::fs::write(broken_dir.join("Image.dmg"), b"flat-dmg").unwrap();
        std::fs::write(broken_dir.join("Image.dmg.trustcache"), b"flat-tc").unwrap();
        assert!(
            discover_personalized_ddi_assets(&broken_dir).is_err(),
            "must not silently fall back to flat Image.dmg when BuildManifest.plist names missing assets"
        );

        // Path traversal in BuildManifest.plist MUST be rejected!
        let evil_dir = tmp.path().join("evil-manifest");
        std::fs::create_dir_all(&evil_dir).unwrap();
        std::fs::write(
            evil_dir.join("BuildManifest.plist"),
            make_manifest("../outside.dmg", "Firmware/tc"),
        )
        .unwrap();
        assert!(discover_personalized_ddi_assets(&evil_dir).is_err());

        // Flat filename fallback works ONLY when BuildManifest.plist is absent!
        let flat_dir = tmp.path().join("flat-only");
        std::fs::create_dir_all(&flat_dir).unwrap();
        std::fs::write(flat_dir.join("Image.dmg"), b"flat-dmg").unwrap();
        std::fs::write(flat_dir.join("Image.dmg.trustcache"), b"flat-tc").unwrap();
        let flat_assets = discover_personalized_ddi_assets(&flat_dir).unwrap();
        assert_eq!(flat_assets.build_manifest_path, None);
        assert_eq!(flat_assets.image_path, flat_dir.join("Image.dmg"));
        assert_eq!(
            flat_assets.trustcache_path,
            flat_dir.join("Image.dmg.trustcache")
        );

        // 4. Single-BuildIdentity pairing: DMG from identity 0 + TrustCache from identity 1 MUST be rejected!
        let split_dir = tmp.path().join("split-identities");
        std::fs::create_dir_all(&split_dir).unwrap();
        std::fs::write(split_dir.join("id0.dmg"), b"dmg0").unwrap();
        std::fs::write(split_dir.join("id1.trustcache"), b"tc1").unwrap();
        let split_manifest_xml = {
            let mut dmg_info = plist::Dictionary::new();
            dmg_info.insert("Path".into(), plist::Value::String("id0.dmg".into()));
            let mut dmg_entry = plist::Dictionary::new();
            dmg_entry.insert("Info".into(), plist::Value::Dictionary(dmg_info));
            let mut m0 = plist::Dictionary::new();
            m0.insert(
                "PersonalizedDMG".into(),
                plist::Value::Dictionary(dmg_entry),
            );
            let mut id0 = plist::Dictionary::new();
            id0.insert("Manifest".into(), plist::Value::Dictionary(m0));

            let mut tc_info = plist::Dictionary::new();
            tc_info.insert("Path".into(), plist::Value::String("id1.trustcache".into()));
            let mut tc_entry = plist::Dictionary::new();
            tc_entry.insert("Info".into(), plist::Value::Dictionary(tc_info));
            let mut m1 = plist::Dictionary::new();
            m1.insert(
                "LoadableTrustCache".into(),
                plist::Value::Dictionary(tc_entry),
            );
            let mut id1 = plist::Dictionary::new();
            id1.insert("Manifest".into(), plist::Value::Dictionary(m1));

            let mut root = plist::Dictionary::new();
            root.insert(
                "BuildIdentities".into(),
                plist::Value::Array(vec![
                    plist::Value::Dictionary(id0),
                    plist::Value::Dictionary(id1),
                ]),
            );
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();
            xml
        };
        std::fs::write(split_dir.join("BuildManifest.plist"), &split_manifest_xml).unwrap();
        assert!(
            discover_personalized_ddi_assets(&split_dir).is_err(),
            "must NOT mix DMG from identity 0 with TrustCache from identity 1"
        );

        // 5. Symlink escape rejection for BOTH PersonalizedDMG and Cryptex1 bundles!
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = tempfile::tempdir().unwrap();
            let secret_file = outside.path().join("outside-secret.bin");
            std::fs::write(&secret_file, b"outside-data").unwrap();

            let sym_pers = tmp.path().join("symlink-escape-pers");
            std::fs::create_dir_all(&sym_pers).unwrap();
            std::fs::write(
                sym_pers.join("BuildManifest.plist"),
                make_manifest("escaped.dmg", "tc.trustcache"),
            )
            .unwrap();
            symlink(&secret_file, sym_pers.join("escaped.dmg")).unwrap();
            std::fs::write(sym_pers.join("tc.trustcache"), b"tc").unwrap();
            let sym_err = discover_personalized_ddi_assets(&sym_pers).unwrap_err();
            assert!(
                sym_err.to_string().contains("symlink"),
                "expected symlink escape error, got: {sym_err}"
            );

            let sym_cryptex = tmp.path().join("symlink-escape-cryptex");
            std::fs::create_dir_all(&sym_cryptex).unwrap();
            std::fs::write(
                sym_cryptex.join("BuildManifest.plist"),
                &cryptex_manifest_xml,
            )
            .unwrap();
            symlink(&secret_file, sym_cryptex.join("Image.dmg")).unwrap();
            let c_err = validate_cryptex1_bundle_confinement(&sym_cryptex).unwrap_err();
            assert!(
                c_err.to_string().contains("symlink"),
                "expected Cryptex1 symlink escape error, got: {c_err}"
            );
        }

        // 6. Version/build-keyed CryptexDdiStore directories never collide across builds
        let store = CryptexDdiStore::new(tmp.path().join("store"));
        assert_ne!(
            store.version_build_dir("26.3", "26C10"),
            store.version_build_dir("26.4", "26D10")
        );
        assert!(
            store
                .version_build_dir("27.3", "27A5228h")
                .ends_with("27.3_27A5228h")
        );
    }

    #[test]
    fn gpt_v8_p1_2_cryptex1_manifest_detection_full_confinement_and_device_identity_selection() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. `is_cryptex1_build_manifest` distinguishes Cryptex1 vs PersonalizedDMG manifests via bounded plist parsing.
        let make_entry = |path: &str, personalize: bool| {
            let mut info = plist::Dictionary::new();
            info.insert("Path".into(), plist::Value::String(path.into()));
            info.insert("Personalize".into(), plist::Value::Boolean(personalize));
            let mut entry = plist::Dictionary::new();
            entry.insert("Info".into(), plist::Value::Dictionary(info));
            plist::Value::Dictionary(entry)
        };

        let cryptex_dir = tmp.path().join("cryptex-mixed");
        std::fs::create_dir_all(cryptex_dir.join("Firmware")).unwrap();
        let cryptex_manifest_bytes = {
            let mut manifest = plist::Dictionary::new();
            manifest.insert("Cryptex1,AppOS".into(), make_entry("app.dmg", true));
            manifest.insert(
                "Cryptex1,SystemTrustCache".into(),
                make_entry("Firmware/sys.trustcache", false),
            );
            let mut id = plist::Dictionary::new();
            id.insert("Manifest".into(), plist::Value::Dictionary(manifest));
            let mut root = plist::Dictionary::new();
            root.insert(
                "BuildIdentities".into(),
                plist::Value::Array(vec![plist::Value::Dictionary(id)]),
            );
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();
            xml
        };
        let cryptex_manifest_path = cryptex_dir.join("BuildManifest.plist");
        std::fs::write(&cryptex_manifest_path, &cryptex_manifest_bytes).unwrap();
        assert!(is_cryptex1_build_manifest(&cryptex_manifest_path).unwrap());

        // Non-personalized Cryptex1 payload (`Personalize: false`) escaping via symlink MUST fail confinement!
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = tempfile::tempdir().unwrap();
            let secret = outside.path().join("escaped-tc.bin");
            std::fs::write(&secret, b"outside-tc").unwrap();
            std::fs::write(cryptex_dir.join("app.dmg"), b"app-dmg").unwrap();
            symlink(&secret, cryptex_dir.join("Firmware/sys.trustcache")).unwrap();
            let err = validate_cryptex1_bundle_confinement(&cryptex_dir).unwrap_err();
            assert!(
                err.to_string().contains("symlink"),
                "non-personalized Cryptex1 asset symlink escape must be rejected, got: {err}"
            );
        }

        // 2. `discover_personalized_ddi_assets_for_device` selects the exact `(ApBoardID, ApChipID)` BuildIdentity.
        let multi_dir = tmp.path().join("multi-identity-pers");
        std::fs::create_dir_all(multi_dir.join("Firmware")).unwrap();
        std::fs::write(multi_dir.join("board8.dmg"), b"dmg-a").unwrap();
        std::fs::write(multi_dir.join("Firmware/board8.dmg.trustcache"), b"tc-a").unwrap();
        std::fs::write(multi_dir.join("board16.dmg"), b"dmg-b").unwrap();
        std::fs::write(multi_dir.join("Firmware/board16.dmg.trustcache"), b"tc-b").unwrap();

        let make_pers_id = |board: &str, chip: &str, dmg: &str, tc: &str| {
            let mut m = plist::Dictionary::new();
            m.insert("PersonalizedDMG".into(), make_entry(dmg, true));
            m.insert("LoadableTrustCache".into(), make_entry(tc, true));
            let mut id = plist::Dictionary::new();
            id.insert("ApBoardID".into(), plist::Value::String(board.into()));
            id.insert("ApChipID".into(), plist::Value::String(chip.into()));
            id.insert("Manifest".into(), plist::Value::Dictionary(m));
            plist::Value::Dictionary(id)
        };
        let multi_manifest_bytes = {
            let mut root = plist::Dictionary::new();
            root.insert(
                "BuildIdentities".into(),
                plist::Value::Array(vec![
                    make_pers_id(
                        "0x08",
                        "0x8120",
                        "board8.dmg",
                        "Firmware/board8.dmg.trustcache",
                    ),
                    make_pers_id(
                        "0x10",
                        "0x8130",
                        "board16.dmg",
                        "Firmware/board16.dmg.trustcache",
                    ),
                ]),
            );
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();
            xml
        };
        let multi_manifest_path = multi_dir.join("BuildManifest.plist");
        std::fs::write(&multi_manifest_path, &multi_manifest_bytes).unwrap();
        assert!(!is_cryptex1_build_manifest(&multi_manifest_path).unwrap());

        let selected_b =
            discover_personalized_ddi_assets_for_device(&multi_dir, Some(0x10), Some(0x8130))
                .unwrap();
        assert!(selected_b.image_path.ends_with("board16.dmg"));
        assert!(
            selected_b
                .trustcache_path
                .ends_with("board16.dmg.trustcache")
        );

        let selected_a =
            discover_personalized_ddi_assets_for_device(&multi_dir, Some(0x08), Some(0x8120))
                .unwrap();
        assert!(selected_a.image_path.ends_with("board8.dmg"));
        assert!(
            selected_a
                .trustcache_path
                .ends_with("board8.dmg.trustcache")
        );

        assert!(
            discover_personalized_ddi_assets_for_device(&multi_dir, Some(0x99), Some(0x9999))
                .is_err(),
            "unknown (ApBoardID, ApChipID) must fail closed"
        );
    }

    #[test]
    fn cryptex_ddi_store_rejects_path_traversal_and_selects_highest_patch_version() {
        let tmp = tempfile::tempdir().unwrap();
        let store = CryptexDdiStore::new(tmp.path().join("cache"));
        let payload = b"evil-payload";
        let digest = sha256_hex(payload);

        for bad_name in [
            "../escape.dmg",
            "../../outside.dmg",
            "/tmp/abs.dmg",
            "sub/nested.dmg",
            "sub\\win.dmg",
            "..",
            "",
        ] {
            let art = CryptexDdiArtifact {
                filename: bad_name.to_string(),
                url: "https://example.invalid/ddi.dmg".into(),
                sha256: digest.clone(),
                size_bytes: Some(payload.len() as u64),
            };
            let manifest = CryptexDdiManifest {
                ios_version: "27.3.0".into(),
                build_version: "24C100".into(),
                mount_mechanism: DdiMountMechanism::Cryptex,
                artifacts: vec![art.clone()],
            };
            assert!(
                store
                    .store_verified_artifact_for_manifest(&manifest, &art, payload)
                    .is_err(),
                "store must reject traversal filename {bad_name:?}"
            );
            assert!(
                store.verify_cached_manifest(&manifest).is_err(),
                "verify must reject traversal filename {bad_name:?}"
            );
        }
        assert!(!tmp.path().join("escape.dmg").exists());

        // `select_ddi_for_ios_version` must pick the highest patch/build within `major.minor`.
        let catalog = vec![
            CryptexDdiManifest {
                ios_version: "27.3.0".into(),
                build_version: "24C100".into(),
                mount_mechanism: DdiMountMechanism::Cryptex,
                artifacts: vec![],
            },
            CryptexDdiManifest {
                ios_version: "27.3.2".into(),
                build_version: "24C210".into(),
                mount_mechanism: DdiMountMechanism::Cryptex,
                artifacts: vec![],
            },
            CryptexDdiManifest {
                ios_version: "27.3.1".into(),
                build_version: "24C150".into(),
                mount_mechanism: DdiMountMechanism::Cryptex,
                artifacts: vec![],
            },
        ];
        let picked =
            select_ddi_for_ios_version(&catalog, IosOsVersion::parse("27.3.0").unwrap()).unwrap();
        assert_eq!(picked.ios_version, "27.3.2");
        assert_eq!(picked.build_version, "24C210");
    }
}
