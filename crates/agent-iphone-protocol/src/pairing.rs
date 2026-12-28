//! Seamless RemotePairing record discovery & saved Wi-Fi device address store.
//!
//! Loads both native `idevice` `RpPairingFile` plists (`identifier`, `alt_irk`)
//! AND existing `pymobiledevice3` `remote_<UDID>.plist` files
//! (`remote_unlock_host_key`, `peer_alt_irk`) so existing setups work with zero re-pairing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use idevice::remote_pairing::RpPairingFile;
use serde::{Deserialize, Serialize};

use crate::error::{ProtocolError, ProtocolResult};

/// Default port for iOS RemotePairing TCP listener over Wi-Fi.
pub const DEFAULT_WIFI_PAIRING_PORT: u16 = 49152;

/// Persistent saved Wi-Fi endpoint for a paired iOS device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedWifiEndpoint {
    pub udid: String,
    pub ip: String,
    #[serde(default = "default_wifi_port")]
    pub port: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

fn default_wifi_port() -> u16 {
    DEFAULT_WIFI_PAIRING_PORT
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct SavedDevicesFile {
    #[serde(default)]
    devices: BTreeMap<String, SavedWifiEndpoint>,
}

/// Primary directory where `agent-iphone` writes cached `remote_<UDID>.plist` files.
///
/// Honors `AGENT_IPHONE_PAIRING_DIR` when set; otherwise defaults to:
/// - Windows: `%APPDATA%\agent-iphone\pairings`
/// - macOS: `~/Library/Application Support/agent-iphone/pairings`
/// - Linux: `~/.config/agent-iphone/pairings`
pub fn primary_pairing_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("AGENT_IPHONE_PAIRING_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("agent-iphone")
        .join("pairings")
}

/// Canonical path for a cached `remote_<UDID>.plist` file in [`primary_pairing_dir`].
pub fn remote_pairing_file_path(udid: &str) -> PathBuf {
    primary_pairing_dir().join(format!("remote_{}.plist", udid.trim()))
}

/// Persist an `RpPairingFile` as `remote_<UDID>.plist` in `dir` (or [`primary_pairing_dir`] when `None`).
pub fn save_rp_pairing_file_in_dir(
    udid: &str,
    rp: &RpPairingFile,
    dir: Option<&Path>,
) -> ProtocolResult<PathBuf> {
    let clean_udid = udid.trim();
    if clean_udid.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "UDID must not be empty when saving a RemotePairing record".to_string(),
        ));
    }
    let target_dir = dir
        .map(Path::to_path_buf)
        .unwrap_or_else(primary_pairing_dir);
    std::fs::create_dir_all(&target_dir)?;
    let path = target_dir.join(format!("remote_{clean_udid}.plist"));
    let bytes = rp.to_bytes();
    std::fs::write(&path, &bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

/// Persist an `RpPairingFile` into [`primary_pairing_dir`] as `remote_<UDID>.plist`.
pub fn save_rp_pairing_file(udid: &str, rp: &RpPairingFile) -> ProtocolResult<PathBuf> {
    save_rp_pairing_file_in_dir(udid, rp, None)
}

/// Async wrapper around [`save_rp_pairing_file`] offloading file I/O onto `tokio::task::spawn_blocking`.
pub async fn save_rp_pairing_file_async(
    udid: String,
    rp: RpPairingFile,
) -> ProtocolResult<PathBuf> {
    tokio::task::spawn_blocking(move || save_rp_pairing_file(&udid, &rp))
        .await
        .map_err(|e| ProtocolError::Pairing(format!("pairing save task failed: {e}")))?
}

/// Diagnostic inspection result for one RemotePairing search directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairingSearchDirStatus {
    pub path: String,
    pub exists: bool,
    pub broken_symlink: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Inspect a single candidate pairing directory path, detecting broken symlinks/junctions.
pub fn inspect_pairing_dir_path(dir: &Path) -> PairingSearchDirStatus {
    let path_str = dir.display().to_string();
    match std::fs::symlink_metadata(dir) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => PairingSearchDirStatus {
            path: path_str,
            exists: false,
            broken_symlink: false,
            warning: None,
        },
        Err(err) => PairingSearchDirStatus {
            path: path_str,
            exists: false,
            broken_symlink: false,
            warning: Some(format!(
                "Pairing directory {} could not be inspected: {err}",
                dir.display()
            )),
        },
        Ok(meta) => match std::fs::read_dir(dir) {
            Ok(_) => PairingSearchDirStatus {
                path: path_str,
                exists: true,
                broken_symlink: false,
                warning: None,
            },
            Err(read_err) => {
                let is_broken_link = meta.file_type().is_symlink() || !dir.exists();
                let warning = if is_broken_link {
                    format!(
                        "Pairing directory {} is a broken symlink/junction ({read_err}); remove or repair it.",
                        dir.display()
                    )
                } else if meta.is_file() {
                    format!(
                        "Pairing path {} is a regular file instead of a directory.",
                        dir.display()
                    )
                } else {
                    format!(
                        "Pairing directory {} is not readable: {read_err}",
                        dir.display()
                    )
                };
                PairingSearchDirStatus {
                    path: path_str,
                    exists: false,
                    broken_symlink: is_broken_link,
                    warning: Some(warning),
                }
            }
        },
    }
}

/// Inspect all candidate RemotePairing search directories for existence and broken symlinks/junctions.
pub fn inspect_remote_pairing_dirs() -> Vec<PairingSearchDirStatus> {
    remote_pairing_search_dirs()
        .iter()
        .map(|d| inspect_pairing_dir_path(d))
        .collect()
}

/// Build an actionable, cross-OS error message when no cached `remote_<UDID>.plist` is found.
pub fn format_missing_remote_pairing_error(udid_filter: Option<&str>) -> String {
    let primary = primary_pairing_dir();
    let os_hint = if cfg!(windows) {
        r"%APPDATA%\agent-iphone\pairings"
    } else if cfg!(target_os = "macos") {
        "~/Library/Application Support/agent-iphone/pairings"
    } else {
        "~/.config/agent-iphone/pairings"
    };
    let target_desc = match udid_filter.map(str::trim).filter(|s| !s.is_empty()) {
        Some(u) => format!("`remote_{u}.plist`"),
        None => "`remote_<UDID>.plist`".to_string(),
    };
    let broken_warnings: Vec<String> = inspect_remote_pairing_dirs()
        .into_iter()
        .filter_map(|st| st.warning)
        .collect();
    let mut msg = format!(
        "No cached RemotePairing record ({target_desc}) found for Wi-Fi connection. \
Note: regular USB `status`/`doctor` uses usbmuxd Lockdown and does not automatically create a Wi-Fi RemotePairing record. \
Connect the iPhone via USB and run `agent-iphone connect pair` (tap Trust on the iPhone if prompted) to cache {target_desc} into {} (default: {os_hint}), \
or copy an existing `remote_<UDID>.plist` there / set `AGENT_IPHONE_PAIRING_DIR`.",
        primary.display()
    );
    if !broken_warnings.is_empty() {
        msg.push_str(" Warnings: ");
        msg.push_str(&broken_warnings.join(" | "));
    }
    msg
}

/// Candidate directories searched for cached `remote_<UDID>.plist` RemotePairing records.
pub fn remote_pairing_search_dirs() -> Vec<PathBuf> {
    let mut dirs_out = Vec::new();
    if let Ok(custom) = std::env::var("AGENT_IPHONE_PAIRING_DIR") {
        if !custom.trim().is_empty() {
            dirs_out.push(PathBuf::from(custom));
        }
    }
    if let Some(config_dir) = dirs::config_dir() {
        dirs_out.push(config_dir.join("agent-iphone").join("pairings"));
    }
    if let Some(data_dir) = dirs::data_local_dir() {
        dirs_out.push(data_dir.join("pymobiledevice3"));
    }
    if let Some(home) = dirs::home_dir() {
        dirs_out.push(home.join(".local/share/pymobiledevice3"));
        dirs_out.push(home.join(".pymobiledevice3"));
    }
    // Deduplicate preserving order
    let mut seen = Vec::new();
    for d in dirs_out {
        if !seen.contains(&d) {
            seen.push(d);
        }
    }
    seen
}

/// Discover all cached RemotePairing UDIDs and their plist paths.
pub fn discover_cached_remote_pairings() -> Vec<(String, PathBuf)> {
    let mut found: BTreeMap<String, PathBuf> = BTreeMap::new();
    for dir in remote_pairing_search_dirs() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Some(rest) = fname
                .strip_prefix("remote_")
                .and_then(|s| s.strip_suffix(".plist"))
            {
                if !rest.is_empty() {
                    found.entry(rest.to_string()).or_insert(path);
                }
            }
        }
    }
    found.into_iter().collect()
}

/// Load a RemotePairing plist file into an `idevice::remote_pairing::RpPairingFile`.
///
/// Automatically bridges `pymobiledevice3`'s schema (`remote_unlock_host_key` / `peer_alt_irk`)
/// into `idevice`'s `RpPairingFile` schema (`identifier` / `alt_irk`).
pub fn load_rp_pairing_file(path: &Path) -> ProtocolResult<RpPairingFile> {
    let raw = std::fs::read(path)?;
    load_rp_pairing_bytes(&raw)
}

/// Async wrapper around [`load_rp_pairing_file`] offloading file read + plist parsing onto
/// `tokio::task::spawn_blocking`.
pub async fn load_rp_pairing_file_async(path: PathBuf) -> ProtocolResult<RpPairingFile> {
    tokio::task::spawn_blocking(move || load_rp_pairing_file(&path))
        .await
        .map_err(|e| ProtocolError::Pairing(format!("pairing load task failed: {e}")))?
}

/// Hostname used as the RemotePairing `sendingHost` / default host identifier seed.
pub fn system_hostname_for_pairing() -> String {
    system_hostname()
}

/// Compute the deterministic uppercase UUIDv3 host identifier matching
/// `pymobiledevice3.remote.common.generate_host_id()` (`uuid3(NAMESPACE_DNS, hostname).upper()`).
pub fn default_host_identifier() -> String {
    let host = system_hostname();
    uuid::Uuid::new_v3(&uuid::Uuid::NAMESPACE_DNS, host.as_bytes())
        .to_string()
        .to_ascii_uppercase()
}

fn system_hostname() -> String {
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/proc/sys/kernel/hostname") {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Ok(s) = std::env::var("HOSTNAME") {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Ok(s) = std::env::var("COMPUTERNAME") {
        let t = s.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let mut hostname_cmd = std::process::Command::new("hostname");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        hostname_cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    if let Ok(out) = hostname_cmd.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    "localhost".to_string()
}

/// Parse either an `idevice` or `pymobiledevice3` RemotePairing plist byte slice.
pub fn load_rp_pairing_bytes(raw: &[u8]) -> ProtocolResult<RpPairingFile> {
    // Fast path: native idevice RpPairingFile format
    if let Ok(rp) = RpPairingFile::from_bytes(raw) {
        return Ok(rp);
    }

    // Compatibility path: pymobiledevice3 remote_<UDID>.plist format
    // In pymobiledevice3, `remote_unlock_host_key` is the escrow bag, NOT the pairing
    // identifier; the pairing identifier is `host_identifier` if present, otherwise
    // `uuid3(NAMESPACE_DNS, platform.node()).upper()`.
    let mut dict: plist::Dictionary = plist::from_bytes(raw)?;
    if !dict.contains_key("identifier") {
        let fallback_id = dict
            .get("host_identifier")
            .and_then(plist::Value::as_string)
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(default_host_identifier);
        dict.insert("identifier".to_string(), plist::Value::String(fallback_id));
    }
    if !dict.contains_key("alt_irk") {
        if let Some(peer_irk) = dict.get("peer_alt_irk").cloned() {
            dict.insert("alt_irk".to_string(), peer_irk);
        }
    }

    let mut normalized = Vec::new();
    plist::to_writer_xml(&mut normalized, &plist::Value::Dictionary(dict))?;
    RpPairingFile::from_bytes(&normalized).map_err(|e| ProtocolError::Pairing(e.to_string()))
}

/// Path to the saved Wi-Fi device addresses JSON file.
pub fn saved_wifi_devices_path() -> PathBuf {
    if let Ok(p) = std::env::var("AGENT_IPHONE_DEVICES_FILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("agent-iphone")
        .join("devices.json")
}

/// Read all saved Wi-Fi device endpoints, giving primary `devices.json` precedence over
/// legacy `addresses.json` so freshly verified ports are never shadowed by stale entries.
pub fn list_saved_wifi_endpoints() -> Vec<SavedWifiEndpoint> {
    let mut paths = vec![saved_wifi_devices_path()];
    if let Ok(explicit) = std::env::var("AGENT_IPHONE_ADDRESSES") {
        if !explicit.trim().is_empty() {
            paths.push(PathBuf::from(explicit));
        }
    } else if let Some(cfg) = dirs::config_dir() {
        paths.push(cfg.join("agent-iphone").join("addresses.json"));
    }
    list_saved_wifi_endpoints_from_paths(&paths)
}

/// Read saved Wi-Fi endpoints from an ordered slice of candidate store files.
/// Earlier paths take precedence when the same UDID appears in multiple files.
pub fn list_saved_wifi_endpoints_from_paths(paths: &[PathBuf]) -> Vec<SavedWifiEndpoint> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        if let Ok(parsed) = serde_json::from_str::<SavedDevicesFile>(&text)
            && !parsed.devices.is_empty()
        {
            for ep in parsed.devices.into_values() {
                if seen.insert(ep.udid.clone()) {
                    out.push(ep);
                }
            }
            continue;
        }
        if let Ok(map) = serde_json::from_str::<BTreeMap<String, serde_json::Value>>(&text) {
            for (udid, v) in map {
                if let Some(ip) = v
                    .get("ip")
                    .or_else(|| v.get("host"))
                    .and_then(|s| s.as_str())
                {
                    let port = v
                        .get("port")
                        .and_then(|p| p.as_u64())
                        .unwrap_or(u64::from(DEFAULT_WIFI_PAIRING_PORT))
                        as u16;
                    if seen.insert(udid.clone()) {
                        out.push(SavedWifiEndpoint {
                            udid,
                            ip: ip.to_string(),
                            port,
                            name: v
                                .get("name")
                                .and_then(|s| s.as_str())
                                .map(ToString::to_string),
                            updated_at: v
                                .get("updated_at")
                                .and_then(|s| s.as_str())
                                .map(ToString::to_string),
                        });
                    }
                }
            }
        }
    }
    out
}

/// Persist a verified Wi-Fi device endpoint.
pub fn save_wifi_endpoint(endpoint: SavedWifiEndpoint) -> ProtocolResult<()> {
    let path = saved_wifi_devices_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut store = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<SavedDevicesFile>(&t).ok())
        .unwrap_or_default();
    store.devices.insert(endpoint.udid.clone(), endpoint);
    let data = serde_json::to_string_pretty(&store)?;
    std::fs::write(&path, data)?;
    Ok(())
}

/// Remove a saved Wi-Fi device endpoint by UDID.
pub fn remove_wifi_endpoint(udid: &str) -> ProtocolResult<bool> {
    let path = saved_wifi_devices_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(false);
    };
    let mut store: SavedDevicesFile = serde_json::from_str(&text).unwrap_or_default();
    let removed = store.devices.remove(udid).is_some();
    if removed {
        std::fs::write(&path, serde_json::to_string_pretty(&store)?)?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_pymobiledevice3_remote_pairing_schema() {
        let mut dict = plist::Dictionary::new();
        dict.insert("public_key".into(), plist::Value::Data(vec![1u8; 32]));
        dict.insert("private_key".into(), plist::Value::Data(vec![2u8; 32]));
        dict.insert("peer_alt_irk".into(), plist::Value::Data(vec![3u8; 16]));
        dict.insert(
            "host_identifier".into(),
            plist::Value::String("7A1A9344-4619-3121-9C30-9C38ECD5A746".into()),
        );
        dict.insert(
            "remote_unlock_host_key".into(),
            plist::Value::String("base64-escrow-bag==".into()),
        );
        let mut bytes = Vec::new();
        plist::to_writer_binary(&mut bytes, &plist::Value::Dictionary(dict)).unwrap();

        let rp = load_rp_pairing_bytes(&bytes).unwrap();
        assert_eq!(rp.identifier(), "7A1A9344-4619-3121-9C30-9C38ECD5A746");
        assert_eq!(rp.alt_irk(), Some(&[3u8; 16][..]));
        assert_eq!(rp.public_key_bytes().len(), 32);
        assert_eq!(rp.private_key_bytes().len(), 32);
    }

    #[test]
    fn saves_and_reloads_native_rp_pairing_file() {
        let dir = tempfile::tempdir().unwrap();
        let rp = RpPairingFile::generate("test-workstation");
        let saved = save_rp_pairing_file_in_dir("00008140-TEST", &rp, Some(dir.path())).unwrap();
        assert_eq!(
            saved.file_name().and_then(|s| s.to_str()),
            Some("remote_00008140-TEST.plist")
        );
        let loaded = load_rp_pairing_file(&saved).unwrap();
        assert_eq!(loaded.identifier(), rp.identifier());
        assert_eq!(loaded.public_key_bytes(), rp.public_key_bytes());
        assert_eq!(loaded.private_key_bytes(), rp.private_key_bytes());
    }

    #[test]
    fn inspect_pairing_dir_detects_existing_missing_file_and_broken_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let existing = inspect_pairing_dir_path(dir.path());
        assert!(existing.exists);
        assert!(!existing.broken_symlink);
        assert!(existing.warning.is_none());

        let missing = inspect_pairing_dir_path(&dir.path().join("does-not-exist"));
        assert!(!missing.exists);
        assert!(!missing.broken_symlink);
        assert!(missing.warning.is_none());

        let file_path = dir.path().join("not-a-dir");
        std::fs::write(&file_path, b"hello").unwrap();
        let file_st = inspect_pairing_dir_path(&file_path);
        assert!(!file_st.exists);
        assert!(file_st.warning.as_deref().unwrap().contains("regular file"));

        #[cfg(unix)]
        {
            let broken = dir.path().join("broken-pymobiledevice3");
            std::os::unix::fs::symlink(dir.path().join("missing-target"), &broken).unwrap();
            let broken_st = inspect_pairing_dir_path(&broken);
            assert!(!broken_st.exists);
            assert!(broken_st.broken_symlink);
            assert!(
                broken_st
                    .warning
                    .as_deref()
                    .unwrap()
                    .contains("broken symlink/junction")
            );
        }
    }

    #[test]
    fn missing_pairing_error_includes_actionable_guidance() {
        let msg = format_missing_remote_pairing_error(Some("00008140-ABCD"));
        assert!(msg.contains("remote_00008140-ABCD.plist"));
        assert!(msg.contains("agent-iphone connect pair"));
        assert!(msg.contains("AGENT_IPHONE_PAIRING_DIR"));
    }

    #[test]
    fn devices_json_takes_precedence_over_legacy_addresses_json() {
        let dir = tempfile::tempdir().unwrap();
        let devices_path = dir.path().join("devices.json");
        let legacy_path = dir.path().join("addresses.json");

        std::fs::write(
            &devices_path,
            serde_json::json!({
                "devices": {
                    "00008140-LIVE": {
                        "udid": "00008140-LIVE",
                        "ip": "100.80.140.22",
                        "port": 59761,
                        "name": "Fresh Phone"
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            &legacy_path,
            serde_json::json!({
                "00008140-LIVE": {
                    "ip": "100.80.140.22",
                    "port": 49152,
                    "name": "Stale Phone"
                },
                "00008140-LEGACY-ONLY": {
                    "ip": "192.168.1.55",
                    "port": 51234
                }
            })
            .to_string(),
        )
        .unwrap();

        let endpoints = list_saved_wifi_endpoints_from_paths(&[devices_path, legacy_path]);
        assert_eq!(endpoints.len(), 2);
        let live = endpoints
            .iter()
            .find(|e| e.udid == "00008140-LIVE")
            .expect("live entry");
        assert_eq!(live.port, 59761);
        assert_eq!(live.name.as_deref(), Some("Fresh Phone"));
        let legacy_only = endpoints
            .iter()
            .find(|e| e.udid == "00008140-LEGACY-ONLY")
            .expect("legacy-only entry");
        assert_eq!(legacy_only.port, 51234);
    }
}
