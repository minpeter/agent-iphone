//! Pure-Rust `.app` -> `.ipa` ZIP packager, `Info.plist` inspector, `installation_proxy`
//! wire client (USB lockdown & RSD shim), and iOS URL scheme -> bundle ID resolver.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher as Crc32Hasher;
use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use idevice::services::afc::{AfcClient, opcode::AfcFopenMode};
use idevice::{Idevice, IdeviceError, IdeviceService, ReadWrite, RsdService};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::error::{ProtocolError, ProtocolResult};

/// Lockdown service name for Apple `installation_proxy`.
pub const INSTALLATION_PROXY_SERVICE: &str = "com.apple.mobile.installation_proxy";
/// RSD shim service name for Apple `installation_proxy` over CoreDevice tunnels.
pub const INSTALLATION_PROXY_RSD_SERVICE: &str = "com.apple.mobile.installation_proxy.shim.remote";
/// AFC staging directory where `.ipa` packages are uploaded before `Install` / `Upgrade`.
pub const PUBLIC_STAGING_DIR: &str = "/PublicStaging";

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;

/// Maximum uncompressed `Info.plist` size accepted when reading from an `.ipa` archive (8 MiB).
const MAX_INFO_PLIST_BYTES: usize = 8 * 1024 * 1024;
/// Chunk size used when streaming `.ipa` bytes to AFC `/PublicStaging`.
const AFC_UPLOAD_CHUNK_BYTES: usize = 512 * 1024;

/// Metadata extracted from `Payload/<App>.app/Info.plist` inside an `.ipa` or `.app` bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPackageMetadata {
    pub bundle_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_version: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub url_schemes: Vec<String>,
}

/// Summary returned after installing or upgrading an `.ipa` / `.app` onto an iOS device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInstallSummary {
    pub bundle_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_version: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub url_schemes: Vec<String>,
    pub staging_path: String,
    pub ipa_size_bytes: u64,
    pub upgraded: bool,
}

/// Resolved destination application for an iOS deep-link or web URL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedUrlTarget {
    pub url: String,
    pub scheme: String,
    pub bundle_id: String,
    pub is_telephony: bool,
    pub source: String,
}

struct CentralDirRecord {
    name: Vec<u8>,
    method: u16,
    crc32: u32,
    compressed_size: u32,
    uncompressed_size: u32,
    external_attrs: u32,
    local_header_offset: u32,
}

/// Pure-Rust ZIP archive writer for packaging a macOS/iOS `.app` bundle directory into an `.ipa`
/// (`Payload/<AppName>.app/...`) using `flate2` deflate + `crc32fast`.
pub fn pack_app_dir_to_ipa_bytes(app_dir: &Path) -> ProtocolResult<Vec<u8>> {
    if !app_dir.is_dir() {
        return Err(ProtocolError::InvalidArgument(format!(
            "app bundle path is not a directory: {}",
            app_dir.display()
        )));
    }
    let app_name = app_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| s.ends_with(".app") && *s != ".app")
        .ok_or_else(|| {
            ProtocolError::InvalidArgument(format!(
                "directory must have a `.app` suffix: {}",
                app_dir.display()
            ))
        })?;

    let mut entries: Vec<(String, Option<PathBuf>, u32)> = Vec::new();
    entries.push(("Payload/".to_owned(), None, 0o040_755u32 << 16));
    let root_prefix = format!("Payload/{app_name}");
    entries.push((format!("{root_prefix}/"), None, 0o040_755u32 << 16));
    collect_dir_entries(app_dir, &root_prefix, &mut entries)?;

    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<CentralDirRecord> = Vec::with_capacity(entries.len());

    for (archive_name, src_file, external_attrs) in entries {
        let local_offset = u32::try_from(out.len()).map_err(|_| {
            ProtocolError::InvalidArgument("IPA archive exceeds 4 GiB ZIP32 limit".to_owned())
        })?;
        let name_bytes = archive_name.as_bytes().to_vec();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            ProtocolError::InvalidArgument(format!("ZIP entry path too long: {archive_name}"))
        })?;

        let (method, crc32, uncompressed_len, payload) = if let Some(path) = src_file {
            let raw = std::fs::read(&path)?;
            let uncompressed_len = u32::try_from(raw.len()).map_err(|_| {
                ProtocolError::InvalidArgument(format!(
                    "file exceeds 4 GiB ZIP32 limit: {}",
                    path.display()
                ))
            })?;
            let mut hasher = Crc32Hasher::new();
            hasher.update(&raw);
            let crc = hasher.finalize();

            if raw.is_empty() {
                (ZIP_METHOD_STORED, crc, 0, Vec::new())
            } else {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(&raw)?;
                let deflated = enc.finish()?;
                if deflated.len() < raw.len() {
                    (ZIP_METHOD_DEFLATE, crc, uncompressed_len, deflated)
                } else {
                    (ZIP_METHOD_STORED, crc, uncompressed_len, raw)
                }
            }
        } else {
            (ZIP_METHOD_STORED, 0, 0, Vec::new())
        };

        let compressed_len = u32::try_from(payload.len()).map_err(|_| {
            ProtocolError::InvalidArgument("compressed ZIP entry exceeds 4 GiB".to_owned())
        })?;

        // Local file header (30 bytes + filename).
        out.extend_from_slice(&ZIP_LOCAL_HEADER_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc32.to_le_bytes());
        out.extend_from_slice(&compressed_len.to_le_bytes());
        out.extend_from_slice(&uncompressed_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&name_bytes);
        out.extend_from_slice(&payload);

        central.push(CentralDirRecord {
            name: name_bytes,
            method,
            crc32,
            compressed_size: compressed_len,
            uncompressed_size: uncompressed_len,
            external_attrs,
            local_header_offset: local_offset,
        });
    }

    let cd_offset = u32::try_from(out.len()).map_err(|_| {
        ProtocolError::InvalidArgument("IPA central directory offset exceeds 4 GiB".to_owned())
    })?;
    let entry_count = u16::try_from(central.len()).map_err(|_| {
        ProtocolError::InvalidArgument("IPA archive exceeds 65535 ZIP entries".to_owned())
    })?;

    for rec in &central {
        let name_len = rec.name.len() as u16;
        out.extend_from_slice(&ZIP_CENTRAL_HEADER_SIG.to_le_bytes());
        out.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes()); // version made by: Unix, 2.0
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&rec.method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&rec.crc32.to_le_bytes());
        out.extend_from_slice(&rec.compressed_size.to_le_bytes());
        out.extend_from_slice(&rec.uncompressed_size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&rec.external_attrs.to_le_bytes());
        out.extend_from_slice(&rec.local_header_offset.to_le_bytes());
        out.extend_from_slice(&rec.name);
    }

    let cd_size = u32::try_from(out.len().saturating_sub(cd_offset as usize)).map_err(|_| {
        ProtocolError::InvalidArgument("IPA central directory exceeds 4 GiB".to_owned())
    })?;

    // End of Central Directory (22 bytes).
    out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    Ok(out)
}

fn collect_dir_entries(
    dir: &Path,
    prefix: &str,
    out: &mut Vec<(String, Option<PathBuf>, u32)>,
) -> ProtocolResult<()> {
    let mut children: Vec<std::fs::DirEntry> =
        std::fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    children.sort_by_key(|e| e.file_name());

    for entry in children {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let arc_path = format!("{prefix}/{name}");
        let meta = entry.metadata()?;
        if meta.is_dir() {
            out.push((format!("{arc_path}/"), None, 0o040_755u32 << 16));
            collect_dir_entries(&path, &arc_path, out)?;
        } else if meta.is_file() {
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt;
                0o100_000 | (meta.permissions().mode() & 0o777)
            };
            #[cfg(not(unix))]
            let mode = 0o100_644u32;
            out.push((arc_path, Some(path), mode << 16));
        }
    }
    Ok(())
}

fn is_top_level_app_info_plist(entry_name: &str) -> bool {
    let normalized = entry_name.trim_start_matches('/');
    let mut parts = normalized.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some("Payload"), Some(app), Some("Info.plist"), None)
            if app.ends_with(".app") && app.len() > 4
    )
}

fn read_u16_le(bytes: &[u8], off: usize) -> ProtocolResult<u16> {
    let slice = bytes.get(off..off + 2).ok_or_else(|| {
        ProtocolError::InvalidArgument("truncated ZIP archive while reading u16".to_owned())
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> ProtocolResult<u32> {
    let slice = bytes.get(off..off + 4).ok_or_else(|| {
        ProtocolError::InvalidArgument("truncated ZIP archive while reading u32".to_owned())
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Locate and decompress `Payload/<AppName>.app/Info.plist` from raw `.ipa` ZIP bytes.
pub fn extract_info_plist_from_ipa_bytes(ipa_bytes: &[u8]) -> ProtocolResult<Vec<u8>> {
    if ipa_bytes.len() < 22 {
        return Err(ProtocolError::InvalidArgument(
            "IPA archive is too small to be a valid ZIP file".to_owned(),
        ));
    }

    // Scan backwards up to 65557 bytes for EOCD signature `0x06054b50`.
    let scan_start = ipa_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (scan_start..=ipa_bytes.len() - 22).rev() {
        if read_u32_le(ipa_bytes, pos)? == ZIP_EOCD_SIG {
            let comment_len = read_u16_le(ipa_bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == ipa_bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        ProtocolError::InvalidArgument(
            "IPA archive missing ZIP End-of-Central-Directory record".to_owned(),
        )
    })?;

    let total_entries = read_u16_le(ipa_bytes, eocd + 10)? as usize;
    let cd_size = read_u32_le(ipa_bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(ipa_bytes, eocd + 16)? as usize;
    let cd_end = cd_offset.checked_add(cd_size).ok_or_else(|| {
        ProtocolError::InvalidArgument("ZIP central directory range overflow".to_owned())
    })?;
    if cd_end > ipa_bytes.len() {
        return Err(ProtocolError::InvalidArgument(
            "ZIP central directory extends past end of IPA archive".to_owned(),
        ));
    }

    let mut cursor = cd_offset;
    for _ in 0..total_entries {
        if cursor + 46 > cd_end {
            break;
        }
        if read_u32_le(ipa_bytes, cursor)? != ZIP_CENTRAL_HEADER_SIG {
            return Err(ProtocolError::InvalidArgument(
                "invalid ZIP central directory header signature".to_owned(),
            ));
        }
        let method = read_u16_le(ipa_bytes, cursor + 10)?;
        let expected_crc = read_u32_le(ipa_bytes, cursor + 16)?;
        let compressed_size = read_u32_le(ipa_bytes, cursor + 20)? as usize;
        let uncompressed_size = read_u32_le(ipa_bytes, cursor + 24)? as usize;
        let name_len = read_u16_le(ipa_bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(ipa_bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(ipa_bytes, cursor + 32)? as usize;
        let local_off = read_u32_le(ipa_bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end > cd_end {
            return Err(ProtocolError::InvalidArgument(
                "truncated ZIP central directory filename".to_owned(),
            ));
        }
        let entry_name = String::from_utf8_lossy(&ipa_bytes[name_start..name_end]);
        if is_top_level_app_info_plist(&entry_name) {
            if uncompressed_size > MAX_INFO_PLIST_BYTES {
                return Err(ProtocolError::InvalidArgument(format!(
                    "Info.plist exceeds maximum allowed size ({uncompressed_size} bytes)"
                )));
            }
            if local_off + 30 > ipa_bytes.len()
                || read_u32_le(ipa_bytes, local_off)? != ZIP_LOCAL_HEADER_SIG
            {
                return Err(ProtocolError::InvalidArgument(
                    "invalid ZIP local file header for Info.plist".to_owned(),
                ));
            }
            let local_name_len = read_u16_le(ipa_bytes, local_off + 26)? as usize;
            let local_extra_len = read_u16_le(ipa_bytes, local_off + 28)? as usize;
            let data_start = local_off + 30 + local_name_len + local_extra_len;
            let data_end = data_start.checked_add(compressed_size).ok_or_else(|| {
                ProtocolError::InvalidArgument("ZIP Info.plist data offset overflow".to_owned())
            })?;
            let compressed = ipa_bytes.get(data_start..data_end).ok_or_else(|| {
                ProtocolError::InvalidArgument("truncated Info.plist payload in IPA".to_owned())
            })?;

            let raw = match method {
                ZIP_METHOD_STORED => compressed.to_vec(),
                ZIP_METHOD_DEFLATE => {
                    let mut dec = DeflateDecoder::new(compressed);
                    let mut buf = Vec::with_capacity(uncompressed_size.min(65_536));
                    let mut limited = (&mut dec).take((MAX_INFO_PLIST_BYTES + 1) as u64);
                    limited.read_to_end(&mut buf)?;
                    if buf.len() > MAX_INFO_PLIST_BYTES {
                        return Err(ProtocolError::InvalidArgument(
                            "decompressed Info.plist exceeds maximum allowed size".to_owned(),
                        ));
                    }
                    buf
                }
                other => {
                    return Err(ProtocolError::Unsupported(format!(
                        "unsupported ZIP compression method {other} for Info.plist"
                    )));
                }
            };

            let mut hasher = Crc32Hasher::new();
            hasher.update(&raw);
            let actual_crc = hasher.finalize();
            if actual_crc != expected_crc {
                return Err(ProtocolError::InvalidArgument(format!(
                    "Info.plist CRC-32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
                )));
            }
            return Ok(raw);
        }

        cursor = name_end + extra_len + comment_len;
    }

    Err(ProtocolError::InvalidArgument(
        "IPA archive does not contain Payload/<AppName>.app/Info.plist".to_owned(),
    ))
}

/// Extract URL schemes declared under `CFBundleURLTypes` in an `Info.plist` dictionary.
pub fn extract_url_schemes_from_plist(dict: &plist::Dictionary) -> Vec<String> {
    let mut schemes = BTreeSet::new();
    if let Some(url_types) = dict
        .get("CFBundleURLTypes")
        .and_then(plist::Value::as_array)
    {
        for entry in url_types {
            let Some(entry_dict) = entry.as_dictionary() else {
                continue;
            };
            let Some(arr) = entry_dict
                .get("CFBundleURLSchemes")
                .and_then(plist::Value::as_array)
            else {
                continue;
            };
            for s in arr {
                if let Some(raw) = s.as_string() {
                    let trimmed = raw.trim().to_ascii_lowercase();
                    if !trimmed.is_empty() {
                        schemes.insert(trimmed);
                    }
                }
            }
        }
    }
    schemes.into_iter().collect()
}

/// Parse an `Info.plist` binary or XML byte slice into [`AppPackageMetadata`].
pub fn parse_info_plist_metadata(info_plist_bytes: &[u8]) -> ProtocolResult<AppPackageMetadata> {
    let value: plist::Value = plist::from_bytes(info_plist_bytes)?;
    let dict = value.as_dictionary().ok_or_else(|| {
        ProtocolError::InvalidArgument("Info.plist root must be a dictionary".to_owned())
    })?;
    let bundle_id = dict
        .get("CFBundleIdentifier")
        .and_then(plist::Value::as_string)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ProtocolError::InvalidArgument("Info.plist missing CFBundleIdentifier".to_owned())
        })?
        .to_owned();
    let display_name = dict
        .get("CFBundleDisplayName")
        .or_else(|| dict.get("CFBundleName"))
        .and_then(plist::Value::as_string)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let short_version = dict
        .get("CFBundleShortVersionString")
        .and_then(plist::Value::as_string)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let bundle_version = dict
        .get("CFBundleVersion")
        .and_then(plist::Value::as_string)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let url_schemes = extract_url_schemes_from_plist(dict);
    Ok(AppPackageMetadata {
        bundle_id,
        display_name,
        short_version,
        bundle_version,
        url_schemes,
    })
}

/// Inspect an `.ipa` byte buffer and extract [`AppPackageMetadata`] from its `Info.plist`.
pub fn inspect_ipa_bytes(ipa_bytes: &[u8]) -> ProtocolResult<AppPackageMetadata> {
    let info_plist = extract_info_plist_from_ipa_bytes(ipa_bytes)?;
    parse_info_plist_metadata(&info_plist)
}

/// Prepare a local `.ipa` file or `.app` directory for installation, returning
/// `(ipa_bytes, metadata, sanitized_staging_filename)`.
pub fn prepare_ipa_package(
    local_path: &Path,
) -> ProtocolResult<(Vec<u8>, AppPackageMetadata, String)> {
    let ipa_bytes = if local_path.is_dir() {
        pack_app_dir_to_ipa_bytes(local_path)?
    } else if local_path.is_file() {
        std::fs::read(local_path)?
    } else {
        return Err(ProtocolError::InvalidArgument(format!(
            "app package path does not exist: {}",
            local_path.display()
        )));
    };
    let metadata = inspect_ipa_bytes(&ipa_bytes)?;
    let raw_stem = local_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(&metadata.bundle_id);
    let sanitized_stem = sanitize_staging_filename(raw_stem);
    let staging_name = format!("{sanitized_stem}.ipa");
    Ok((ipa_bytes, metadata, staging_name))
}

/// Async wrapper around [`prepare_ipa_package`] offloading blocking filesystem/ZIP I/O
/// onto `tokio::task::spawn_blocking`.
pub async fn prepare_ipa_package_async(
    local_path: PathBuf,
) -> ProtocolResult<(Vec<u8>, AppPackageMetadata, String)> {
    tokio::task::spawn_blocking(move || prepare_ipa_package(&local_path))
        .await
        .map_err(|e| ProtocolError::InvalidArgument(format!("IPA preparation task failed: {e}")))?
}

fn sanitize_staging_filename(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.').trim_matches('_');
    if trimmed.is_empty() {
        "app_package".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Pure-Rust `installation_proxy` wire client supporting both USB lockdownd
/// (`com.apple.mobile.installation_proxy`) and CoreDevice RSD tunnels
/// (`com.apple.mobile.installation_proxy.shim.remote` with `rsd_checkin()`).
#[derive(Debug)]
pub struct InstallationProxyRsdOrUsb {
    pub idevice: Idevice,
}

impl IdeviceService for InstallationProxyRsdOrUsb {
    fn service_name() -> Cow<'static, str> {
        Cow::Borrowed(INSTALLATION_PROXY_SERVICE)
    }

    async fn from_stream(idevice: Idevice) -> Result<Self, IdeviceError> {
        Ok(Self::new(idevice))
    }
}

impl RsdService for InstallationProxyRsdOrUsb {
    fn rsd_service_name() -> Cow<'static, str> {
        Cow::Borrowed(INSTALLATION_PROXY_RSD_SERVICE)
    }

    async fn from_stream(stream: Box<dyn ReadWrite>) -> Result<Self, IdeviceError> {
        let mut idev = Idevice::new(stream, "agent-iphone-rs");
        idev.rsd_checkin().await?;
        Ok(Self::new(idev))
    }
}

/// Maximum plist frame accepted from `installation_proxy` (64 MiB).
const MAX_INSTALL_PROXY_PLIST_BYTES: usize = 64 * 1024 * 1024;

async fn send_idevice_plist(idev: &mut Idevice, value: &plist::Value) -> ProtocolResult<()> {
    let mut xml = Vec::new();
    plist::to_writer_xml(&mut xml, value)?;
    let len = u32::try_from(xml.len()).map_err(|_| {
        ProtocolError::InvalidArgument("installation_proxy plist exceeds u32 length".to_owned())
    })?;
    let mut framed = Vec::with_capacity(4 + xml.len());
    framed.extend_from_slice(&len.to_be_bytes());
    framed.extend_from_slice(&xml);
    idev.send_raw(&framed).await?;
    Ok(())
}

async fn read_idevice_plist(idev: &mut Idevice) -> ProtocolResult<plist::Dictionary> {
    let hdr = idev.read_raw(4).await?;
    let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    if len == 0 || len > MAX_INSTALL_PROXY_PLIST_BYTES {
        return Err(ProtocolError::Service {
            service: INSTALLATION_PROXY_SERVICE.to_owned(),
            message: format!("invalid installation_proxy plist frame length ({len} bytes)"),
        });
    }
    let payload = idev.read_raw(len).await?;
    let val: plist::Value = plist::from_bytes(&payload)?;
    val.into_dictionary().ok_or_else(|| ProtocolError::Service {
        service: INSTALLATION_PROXY_SERVICE.to_owned(),
        message: "expected plist dictionary from installation_proxy".to_owned(),
    })
}

impl InstallationProxyRsdOrUsb {
    pub fn new(idevice: Idevice) -> Self {
        Self { idevice }
    }

    /// Send `Command: "Install"` or `"Upgrade"` for `package_path` (inside AFC `/PublicStaging`)
    /// and stream progress until `Status == "Complete"` or `ErrorDescription` is returned.
    pub async fn install_or_upgrade(
        &mut self,
        package_path: &str,
        upgrade: bool,
        options: Option<plist::Dictionary>,
    ) -> ProtocolResult<u64> {
        let command_name = if upgrade { "Upgrade" } else { "Install" };
        let mut req = plist::Dictionary::new();
        req.insert("Command".into(), plist::Value::String(command_name.into()));
        req.insert(
            "PackagePath".into(),
            plist::Value::String(package_path.to_owned()),
        );
        req.insert(
            "ClientOptions".into(),
            plist::Value::Dictionary(options.unwrap_or_default()),
        );
        send_idevice_plist(&mut self.idevice, &plist::Value::Dictionary(req)).await?;
        self.watch_completion(command_name).await
    }

    /// Uninstall an installed application by bundle identifier (`Command: "Uninstall"`).
    pub async fn uninstall(&mut self, bundle_id: &str) -> ProtocolResult<()> {
        let trimmed = bundle_id.trim();
        if trimmed.is_empty() {
            return Err(ProtocolError::InvalidArgument(
                "bundle_id must not be empty".to_owned(),
            ));
        }
        let mut req = plist::Dictionary::new();
        req.insert("Command".into(), plist::Value::String("Uninstall".into()));
        req.insert(
            "ApplicationIdentifier".into(),
            plist::Value::String(trimmed.to_owned()),
        );
        req.insert(
            "ClientOptions".into(),
            plist::Value::Dictionary(plist::Dictionary::new()),
        );
        send_idevice_plist(&mut self.idevice, &plist::Value::Dictionary(req)).await?;
        let _ = self.watch_completion("Uninstall").await?;
        Ok(())
    }

    /// Query installed application metadata via `Command: "Lookup"`.
    pub async fn lookup(
        &mut self,
        application_type: Option<&str>,
        return_attributes: Option<&[&str]>,
    ) -> ProtocolResult<HashMap<String, plist::Dictionary>> {
        let mut client_opts = plist::Dictionary::new();
        client_opts.insert(
            "ApplicationType".into(),
            plist::Value::String(application_type.unwrap_or("Any").to_owned()),
        );
        let attrs = return_attributes.unwrap_or(&[
            "CFBundleIdentifier",
            "CFBundleDisplayName",
            "CFBundleURLTypes",
        ]);
        client_opts.insert(
            "ReturnAttributes".into(),
            plist::Value::Array(
                attrs
                    .iter()
                    .map(|a| plist::Value::String((*a).to_owned()))
                    .collect(),
            ),
        );

        let mut req = plist::Dictionary::new();
        req.insert("Command".into(), plist::Value::String("Lookup".into()));
        req.insert(
            "ClientOptions".into(),
            plist::Value::Dictionary(client_opts),
        );
        send_idevice_plist(&mut self.idevice, &plist::Value::Dictionary(req)).await?;

        let mut res = read_idevice_plist(&mut self.idevice).await?;
        if let Some(err) = res
            .get("ErrorDescription")
            .and_then(plist::Value::as_string)
        {
            return Err(ProtocolError::Service {
                service: INSTALLATION_PROXY_SERVICE.to_owned(),
                message: format!("installation_proxy Lookup failed: {err}"),
            });
        }
        let Some(plist::Value::Dictionary(lookup_dict)) = res.remove("LookupResult") else {
            return Err(ProtocolError::Service {
                service: INSTALLATION_PROXY_SERVICE.to_owned(),
                message: "installation_proxy Lookup response missing LookupResult".to_owned(),
            });
        };
        let mut out = HashMap::with_capacity(lookup_dict.len());
        for (bundle_id, entry) in lookup_dict {
            if let Some(d) = entry.into_dictionary() {
                out.insert(bundle_id, d);
            }
        }
        Ok(out)
    }

    /// Build a map of lowercased custom URL scheme -> `bundle_id` from installed apps'
    /// `CFBundleURLTypes`.
    pub async fn lookup_url_schemes(&mut self) -> ProtocolResult<HashMap<String, String>> {
        let apps = self
            .lookup(
                Some("Any"),
                Some(&[
                    "CFBundleIdentifier",
                    "CFBundleDisplayName",
                    "CFBundleURLTypes",
                ]),
            )
            .await?;
        Ok(build_url_scheme_map(&apps))
    }

    async fn watch_completion(&mut self, command_name: &str) -> ProtocolResult<u64> {
        let mut last_percent = 0u64;
        loop {
            let res = read_idevice_plist(&mut self.idevice).await?;
            if let Some(err) = res
                .get("ErrorDescription")
                .and_then(plist::Value::as_string)
            {
                let code = res
                    .get("Error")
                    .and_then(plist::Value::as_string)
                    .unwrap_or("Error");
                return Err(ProtocolError::Service {
                    service: INSTALLATION_PROXY_SERVICE.to_owned(),
                    message: format!("installation_proxy {command_name} failed ({code}): {err}"),
                });
            }
            if let Some(pct) = res
                .get("PercentComplete")
                .and_then(plist::Value::as_unsigned_integer)
            {
                last_percent = pct;
            }
            if res
                .get("Status")
                .and_then(plist::Value::as_string)
                .is_some_and(|s| s == "Complete")
            {
                return Ok(last_percent.max(100));
            }
        }
    }
}

/// Extract a deterministic lowercased URL scheme -> `bundle_id` lookup map from an
/// `installation_proxy` `LookupResult` dictionary.
pub fn build_url_scheme_map(apps: &HashMap<String, plist::Dictionary>) -> HashMap<String, String> {
    let mut keys: Vec<&String> = apps.keys().collect();
    keys.sort();
    let mut scheme_map = HashMap::new();
    for key in keys {
        let dict = &apps[key];
        let bundle_id = dict
            .get("CFBundleIdentifier")
            .and_then(plist::Value::as_string)
            .unwrap_or(key.as_str())
            .to_owned();
        for scheme in extract_url_schemes_from_plist(dict) {
            scheme_map
                .entry(scheme)
                .or_insert_with(|| bundle_id.clone());
        }
    }
    scheme_map
}

/// Upload `ipa_bytes` to AFC `/PublicStaging/<staging_filename>`, trigger `Install`/`Upgrade`
/// via `installation_proxy`, and clean up the staged `.ipa` best-effort afterwards.
pub async fn stage_and_install_ipa(
    afc: &mut AfcClient,
    proxy: &mut InstallationProxyRsdOrUsb,
    ipa_bytes: &[u8],
    staging_filename: &str,
    upgrade: bool,
) -> ProtocolResult<String> {
    let sanitized = sanitize_staging_filename(staging_filename.trim_end_matches(".ipa"));
    let remote_path = format!("{PUBLIC_STAGING_DIR}/{sanitized}.ipa");
    let _ = afc.mk_dir(PUBLIC_STAGING_DIR).await;

    let mut fd = afc.open(&remote_path, AfcFopenMode::WrOnly).await?;
    let write_res: ProtocolResult<()> = async {
        for chunk in ipa_bytes.chunks(AFC_UPLOAD_CHUNK_BYTES) {
            fd.write_all(chunk).await?;
        }
        fd.flush().await?;
        Ok(())
    }
    .await;
    let close_res = fd.close().await;
    if let Err(err) = write_res {
        let _ = afc.remove(&remote_path).await;
        return Err(err);
    }
    if let Err(err) = close_res {
        let _ = afc.remove(&remote_path).await;
        return Err(err.into());
    }

    let install_res = proxy.install_or_upgrade(&remote_path, upgrade, None).await;
    let _ = afc.remove(&remote_path).await;
    install_res?;
    Ok(remote_path)
}

/// Validate a URL string for iOS launching (`open_url`), returning `(normalized_url, scheme)`.
///
/// Rejects empty strings, whitespace, control characters, malformed schemes, and `http`/`https`
/// URLs without a non-empty host.
pub fn validate_url(raw: &str) -> ProtocolResult<(String, String)> {
    if raw.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "URL must not be empty".to_owned(),
        ));
    }
    if raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(ProtocolError::InvalidArgument(format!(
            "URL must not contain whitespace or control characters: {raw:?}"
        )));
    }
    let Some((scheme_raw, rest)) = raw.split_once(':') else {
        return Err(ProtocolError::InvalidArgument(format!(
            "URL is missing a scheme (expected `<scheme>:`): {raw:?}"
        )));
    };
    let mut chars = scheme_raw.chars();
    let Some(first) = chars.next() else {
        return Err(ProtocolError::InvalidArgument(format!(
            "URL has an empty scheme: {raw:?}"
        )));
    };
    if !first.is_ascii_alphabetic()
        || !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return Err(ProtocolError::InvalidArgument(format!(
            "invalid URL scheme {scheme_raw:?} in {raw:?}"
        )));
    }
    let scheme = scheme_raw.to_ascii_lowercase();
    if matches!(scheme.as_str(), "http" | "https") {
        let Some(after_slashes) = rest.strip_prefix("//") else {
            return Err(ProtocolError::InvalidArgument(format!(
                "{scheme} URL must include `://` and a host: {raw:?}"
            )));
        };
        let authority = after_slashes
            .split(&['/', '?', '#'][..])
            .next()
            .unwrap_or("");
        let host = authority
            .rsplit('@')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("");
        if host.is_empty() {
            return Err(ProtocolError::InvalidArgument(format!(
                "{scheme} URL is missing a host: {raw:?}"
            )));
        }
    } else if rest.is_empty() {
        return Err(ProtocolError::InvalidArgument(format!(
            "URL has no target after `{scheme}:`: {raw:?}"
        )));
    }
    Ok((raw.to_owned(), scheme))
}

/// Resolve the target iOS application bundle identifier for `url` using:
/// 1. Caller-supplied `explicit_bundle_id`
/// 2. Built-in Apple system & web URL schemes (`http`/`https` -> Safari, `prefs`/`app-settings` ->
///    Settings, `maps` -> Maps, `mailto` -> Mail, `sms` -> Messages, `tel`/`facetime` -> Phone/FaceTime)
/// 3. Installed app `CFBundleURLTypes` map (`custom_scheme_map`)
pub fn resolve_url_target_app(
    url: &str,
    explicit_bundle_id: Option<&str>,
    custom_scheme_map: Option<&HashMap<String, String>>,
) -> ProtocolResult<ResolvedUrlTarget> {
    let (validated_url, scheme) = validate_url(url)?;
    let is_telephony = matches!(
        scheme.as_str(),
        "tel" | "telprompt" | "facetime" | "facetime-audio"
    );

    if let Some(bundle_id) = explicit_bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(ResolvedUrlTarget {
            url: validated_url,
            scheme,
            bundle_id: bundle_id.to_owned(),
            is_telephony,
            source: "explicit".to_owned(),
        });
    }

    let builtin = match scheme.as_str() {
        "http" | "https" => Some(("com.apple.mobilesafari", "builtin_web")),
        "prefs" | "app-settings" => Some(("com.apple.Preferences", "builtin_system")),
        "maps" => Some(("com.apple.Maps", "builtin_system")),
        "mailto" => Some(("com.apple.mobilemail", "builtin_system")),
        "sms" | "imessage" => Some(("com.apple.MobileSMS", "builtin_system")),
        "tel" | "telprompt" => Some(("com.apple.mobilephone", "builtin_telephony")),
        "facetime" | "facetime-audio" => Some(("com.apple.facetime", "builtin_telephony")),
        _ => None,
    };
    if let Some((bundle_id, source)) = builtin {
        return Ok(ResolvedUrlTarget {
            url: validated_url,
            scheme,
            bundle_id: bundle_id.to_owned(),
            is_telephony,
            source: source.to_owned(),
        });
    }

    if let Some(map) = custom_scheme_map {
        if let Some(bundle_id) = map.get(&scheme) {
            return Ok(ResolvedUrlTarget {
                url: validated_url,
                scheme,
                bundle_id: bundle_id.clone(),
                is_telephony,
                source: "installed_app_url_types".to_owned(),
            });
        }
    }

    Err(ProtocolError::InvalidArgument(format!(
        "no installed app found claiming URL scheme `{scheme}://`; pass an explicit bundle_id"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_sample_app_bundle(root: &Path) -> PathBuf {
        let app_dir = root.join("DemoApp.app");
        std::fs::create_dir_all(app_dir.join("PlugIns").join("Widget.appex")).unwrap();

        let mut url_type = plist::Dictionary::new();
        url_type.insert(
            "CFBundleURLSchemes".into(),
            plist::Value::Array(vec![
                plist::Value::String("demoapp".into()),
                plist::Value::String("DemoAlt".into()),
            ]),
        );
        let mut info = plist::Dictionary::new();
        info.insert(
            "CFBundleIdentifier".into(),
            plist::Value::String("com.example.demoapp".into()),
        );
        info.insert(
            "CFBundleDisplayName".into(),
            plist::Value::String("Demo App".into()),
        );
        info.insert(
            "CFBundleShortVersionString".into(),
            plist::Value::String("1.2.3".into()),
        );
        info.insert("CFBundleVersion".into(), plist::Value::String("42".into()));
        info.insert(
            "CFBundleURLTypes".into(),
            plist::Value::Array(vec![plist::Value::Dictionary(url_type)]),
        );
        let mut info_bytes = Vec::new();
        plist::to_writer_binary(&mut info_bytes, &plist::Value::Dictionary(info)).unwrap();
        std::fs::write(app_dir.join("Info.plist"), &info_bytes).unwrap();
        std::fs::write(
            app_dir.join("DemoApp"),
            b"fake-mach-o-binary-data-repeated-repeated-repeated",
        )
        .unwrap();

        // Nested extension Info.plist that must NOT shadow the main app's Info.plist.
        let mut ext_info = plist::Dictionary::new();
        ext_info.insert(
            "CFBundleIdentifier".into(),
            plist::Value::String("com.example.demoapp.widget".into()),
        );
        let mut ext_bytes = Vec::new();
        plist::to_writer_xml(&mut ext_bytes, &plist::Value::Dictionary(ext_info)).unwrap();
        std::fs::write(
            app_dir
                .join("PlugIns")
                .join("Widget.appex")
                .join("Info.plist"),
            &ext_bytes,
        )
        .unwrap();

        app_dir
    }

    #[test]
    fn packs_app_dir_into_ipa_and_extracts_info_plist_metadata() {
        let tmp = tempfile::tempdir().unwrap();
        let app_dir = write_sample_app_bundle(tmp.path());

        let (ipa_bytes, meta, staging_name) = prepare_ipa_package(&app_dir).unwrap();
        assert!(!ipa_bytes.is_empty());
        assert_eq!(staging_name, "DemoApp.ipa");
        assert_eq!(meta.bundle_id, "com.example.demoapp");
        assert_eq!(meta.display_name.as_deref(), Some("Demo App"));
        assert_eq!(meta.short_version.as_deref(), Some("1.2.3"));
        assert_eq!(meta.bundle_version.as_deref(), Some("42"));
        assert_eq!(meta.url_schemes, vec!["demoalt", "demoapp"]);

        // Write .ipa to disk and inspect directly as a file.
        let ipa_file = tmp.path().join("DemoApp.ipa");
        std::fs::write(&ipa_file, &ipa_bytes).unwrap();
        let (_, file_meta, _) = prepare_ipa_package(&ipa_file).unwrap();
        assert_eq!(file_meta, meta);
    }

    #[test]
    fn validates_urls_and_resolves_builtin_and_custom_schemes() {
        assert!(validate_url("").is_err());
        assert!(validate_url("https://example.com/has space").is_err());
        assert!(validate_url("https://example.com/\nnewline").is_err());
        assert!(validate_url("https://").is_err());
        assert!(validate_url("https:///no-host").is_err());
        assert!(validate_url("noscheme.com").is_err());

        let web = resolve_url_target_app("https://apple.com/iphone", None, None).unwrap();
        assert_eq!(web.bundle_id, "com.apple.mobilesafari");
        assert!(!web.is_telephony);

        let override_web =
            resolve_url_target_app("https://apple.com", Some("org.mozilla.ios.Firefox"), None)
                .unwrap();
        assert_eq!(override_web.bundle_id, "org.mozilla.ios.Firefox");
        assert_eq!(override_web.source, "explicit");

        let prefs = resolve_url_target_app("prefs:root=WIFI", None, None).unwrap();
        assert_eq!(prefs.bundle_id, "com.apple.Preferences");
        assert!(!prefs.is_telephony);

        let tel = resolve_url_target_app("tel:+14085551234", None, None).unwrap();
        assert_eq!(tel.bundle_id, "com.apple.mobilephone");
        assert!(tel.is_telephony);

        let ft = resolve_url_target_app("facetime://user@example.com", None, None).unwrap();
        assert_eq!(ft.bundle_id, "com.apple.facetime");
        assert!(ft.is_telephony);

        let custom_map = HashMap::from([("myapp".to_owned(), "com.example.myapp".to_owned())]);
        let custom =
            resolve_url_target_app("myapp://open/item/42", None, Some(&custom_map)).unwrap();
        assert_eq!(custom.bundle_id, "com.example.myapp");
        assert_eq!(custom.source, "installed_app_url_types");

        assert!(resolve_url_target_app("unknownscheme://foo", None, Some(&custom_map)).is_err());
    }

    #[tokio::test]
    async fn installation_proxy_wire_roundtrips_install_lookup_and_uninstall() {
        let (client_io, server_io) = tokio::io::duplex(65_536);
        let server = tokio::spawn(async move {
            let mut dev = Idevice::new(Box::new(server_io), "mock-device");

            // 1. Lookup request
            let req = read_idevice_plist(&mut dev).await.unwrap();
            assert_eq!(
                req.get("Command").and_then(plist::Value::as_string),
                Some("Lookup")
            );
            let mut url_type = plist::Dictionary::new();
            url_type.insert(
                "CFBundleURLSchemes".into(),
                plist::Value::Array(vec![plist::Value::String("customapp".into())]),
            );
            let mut app_entry = plist::Dictionary::new();
            app_entry.insert(
                "CFBundleIdentifier".into(),
                plist::Value::String("com.example.custom".into()),
            );
            app_entry.insert(
                "CFBundleURLTypes".into(),
                plist::Value::Array(vec![plist::Value::Dictionary(url_type)]),
            );
            let mut lookup_result = plist::Dictionary::new();
            lookup_result.insert(
                "com.example.custom".into(),
                plist::Value::Dictionary(app_entry),
            );
            let mut resp = plist::Dictionary::new();
            resp.insert(
                "LookupResult".into(),
                plist::Value::Dictionary(lookup_result),
            );
            send_idevice_plist(&mut dev, &plist::Value::Dictionary(resp))
                .await
                .unwrap();

            // 2. Install request with progress + completion
            let req2 = read_idevice_plist(&mut dev).await.unwrap();
            assert_eq!(
                req2.get("Command").and_then(plist::Value::as_string),
                Some("Install")
            );
            assert_eq!(
                req2.get("PackagePath").and_then(plist::Value::as_string),
                Some("/PublicStaging/Demo.ipa")
            );
            let mut p50 = plist::Dictionary::new();
            p50.insert("PercentComplete".into(), plist::Value::Integer(50.into()));
            p50.insert("Status".into(), plist::Value::String("Installing".into()));
            send_idevice_plist(&mut dev, &plist::Value::Dictionary(p50))
                .await
                .unwrap();

            let mut done = plist::Dictionary::new();
            done.insert("Status".into(), plist::Value::String("Complete".into()));
            send_idevice_plist(&mut dev, &plist::Value::Dictionary(done))
                .await
                .unwrap();

            // 3. Uninstall request
            let req3 = read_idevice_plist(&mut dev).await.unwrap();
            assert_eq!(
                req3.get("Command").and_then(plist::Value::as_string),
                Some("Uninstall")
            );
            assert_eq!(
                req3.get("ApplicationIdentifier")
                    .and_then(plist::Value::as_string),
                Some("com.example.custom")
            );
            let mut u_done = plist::Dictionary::new();
            u_done.insert("Status".into(), plist::Value::String("Complete".into()));
            send_idevice_plist(&mut dev, &plist::Value::Dictionary(u_done))
                .await
                .unwrap();
        });

        let mut proxy = InstallationProxyRsdOrUsb::new(Idevice::new(Box::new(client_io), "test"));
        let schemes = proxy.lookup_url_schemes().await.unwrap();
        assert_eq!(
            schemes.get("customapp").map(String::as_str),
            Some("com.example.custom")
        );

        let pct = proxy
            .install_or_upgrade("/PublicStaging/Demo.ipa", false, None)
            .await
            .unwrap();
        assert_eq!(pct, 100);

        proxy.uninstall("com.example.custom").await.unwrap();
        server.await.unwrap();
    }
}
