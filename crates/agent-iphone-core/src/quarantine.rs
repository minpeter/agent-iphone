//! Persistent fail-closed `HIDInputQuarantine` (`#4a`).
//!
//! Whenever touch-up or key-up HID cleanup is uncertain (e.g., tunnel drop mid-drag,
//! timeout during long-press, or unexpected disconnect while a modifier key is held),
//! the runtime persists `<udid>.quarantine.json` (`0600` on Unix) so ALL future processes
//! fail closed (`HID_INPUT_QUARANTINED`) until a human operator inspects the device and
//! explicitly clears quarantine via [`HIDInputQuarantine::clear_quarantine`].

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::control_lock::resolve_runtime_dir;
use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;

/// Persistent quarantine record stored as `<udid>.quarantine.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    pub udid: String,
    pub reason: String,
    pub quarantined_at_ms: u64,
    pub process_pid: u32,
    #[serde(default = "default_true")]
    pub dirty_touch_or_key: bool,
}

const fn default_true() -> bool {
    true
}

/// Sanitize a device UDID for safe filesystem use while preventing path traversal.
fn sanitize_udid_filename(udid: &str) -> String {
    let trimmed = udid.trim();
    if !trimmed.is_empty()
        && trimmed.len() <= 128
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return format!("{trimmed}.quarantine.json");
    }
    let digest = Sha256::digest(trimmed.as_bytes());
    let mut hex = String::with_capacity(32);
    for &b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    format!("dev-{hex}.quarantine.json")
}

#[cfg(unix)]
fn set_file_mode_0600(path: &Path) -> CoreResult<()> {
    use std::os::unix::fs::PermissionsExt;
    let perms = fs::Permissions::from_mode(0o600);
    fs::set_permissions(path, perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn set_file_mode_0600(_path: &Path) -> CoreResult<()> {
    Ok(())
}

/// Persistent cross-process fail-closed HID input quarantine store.
#[derive(Debug, Clone)]
pub struct HIDInputQuarantine {
    root_dir: PathBuf,
}

impl Default for HIDInputQuarantine {
    fn default() -> Self {
        Self::default_store()
    }
}

impl HIDInputQuarantine {
    /// Create a quarantine store rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    /// Default quarantine directory under `<runtime_dir>/hid-quarantine`.
    pub fn default_store() -> Self {
        Self::new(resolve_runtime_dir().join("hid-quarantine"))
    }

    /// Root directory where per-device `.quarantine.json` files are persisted.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Resolve the `.quarantine.json` file path for `udid`.
    pub fn quarantine_path(&self, udid: &str) -> PathBuf {
        self.root_dir.join(sanitize_udid_filename(udid))
    }

    /// Persist a fail-closed quarantine marker (`0600` on Unix) for `udid`.
    pub fn mark_quarantined(
        &self,
        udid: &str,
        reason: impl Into<String>,
    ) -> CoreResult<QuarantineRecord> {
        fs::create_dir_all(&self.root_dir)?;
        let record = QuarantineRecord {
            udid: udid.to_string(),
            reason: reason.into(),
            quarantined_at_ms: now_epoch_ms(),
            process_pid: std::process::id(),
            dirty_touch_or_key: true,
        };
        let target = self.quarantine_path(udid);
        let tmp_name = format!(
            ".tmp-{}-{}.quarantine.json",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = self.root_dir.join(tmp_name);
        let payload = serde_json::to_vec_pretty(&record)?;

        {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts.open(&tmp_path)?;
            file.write_all(&payload)?;
            file.sync_all()?;
        }
        set_file_mode_0600(&tmp_path)?;
        fs::rename(&tmp_path, &target)?;
        set_file_mode_0600(&target)?;

        Ok(record)
    }

    fn marker_present_or_suspicious(path: &Path) -> bool {
        match fs::symlink_metadata(path) {
            Ok(_) => true, // File, directory, or even dangling symlink -> fail closed!
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => true, // EACCES / I/O error -> fail closed!
        }
    }

    /// Returns `true` if a quarantine marker exists (or cannot be safely proven absent) for `udid`.
    pub fn is_quarantined(&self, udid: &str) -> bool {
        Self::marker_present_or_suspicious(&self.quarantine_path(udid))
    }

    /// Read the persisted [`QuarantineRecord`] for `udid`, if quarantined.
    pub fn status(&self, udid: &str) -> CoreResult<Option<QuarantineRecord>> {
        let path = self.quarantine_path(udid);
        match fs::read(&path) {
            Ok(raw) => {
                let record: QuarantineRecord = serde_json::from_slice(&raw)?;
                Ok(Some(record))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if fs::symlink_metadata(&path).is_ok() {
                    return Err(CoreError::coded(
                        "HID_INPUT_QUARANTINED",
                        format!("Dangling symlink quarantine marker at {}", path.display()),
                    ));
                }
                Ok(None)
            }
            Err(e) => Err(CoreError::Io(e)),
        }
    }

    /// Fail-closed check blocking ALL future processes while `udid` is quarantined.
    ///
    /// Even if the `.quarantine.json` file is corrupted, a dangling symlink, or unreadable
    /// (`EACCES`), this fails closed with `HID_INPUT_QUARANTINED`.
    pub fn check_quarantine(&self, udid: &str) -> CoreResult<()> {
        let path = self.quarantine_path(udid);
        if !Self::marker_present_or_suspicious(&path) {
            return Ok(());
        }
        match fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<QuarantineRecord>(&bytes).ok())
        {
            Some(record) => Err(CoreError::with_details(
                "HID_INPUT_QUARANTINED",
                format!(
                    "Device {udid:?} is in persistent HID input quarantine: {}",
                    record.reason
                ),
                Some(
                    "Inspect the device for stuck touch/key state, then run clear_quarantine explicitly."
                        .into(),
                ),
                serde_json::json!({
                    "quarantine": record,
                    "path": path.to_string_lossy(),
                }),
            )),
            None => Err(CoreError::with_details(
                "HID_INPUT_QUARANTINED",
                format!(
                    "Device {udid:?} has an unreadable/corrupted quarantine marker at {}; failing closed.",
                    path.display()
                ),
                Some(
                    "Inspect the device for stuck touch/key state, then run clear_quarantine explicitly."
                        .into(),
                ),
                serde_json::json!({
                    "udid": udid,
                    "corrupt_marker": true,
                    "path": path.to_string_lossy(),
                }),
            )),
        }
    }

    /// Explicitly clear quarantine for `udid` after human verification.
    /// Returns `true` if a quarantine marker existed and was removed.
    pub fn clear_quarantine(&self, udid: &str) -> CoreResult<bool> {
        let path = self.quarantine_path(udid);
        if !path.exists() {
            return Ok(false);
        }
        fs::remove_file(&path)?;
        Ok(true)
    }

    /// List all valid quarantined device records in this store.
    pub fn list_quarantined(&self) -> CoreResult<Vec<QuarantineRecord>> {
        if !self.root_dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.root_dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".quarantine.json") || name.starts_with(".tmp-") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path)
                && let Ok(rec) = serde_json::from_slice::<QuarantineRecord>(&bytes)
            {
                out.push(rec);
            }
        }
        out.sort_by(|a, b| a.udid.cmp(&b.udid));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn persists_quarantine_blocks_new_instances_and_clears() {
        let tmp = TempDir::new().unwrap();
        let store1 = HIDInputQuarantine::new(tmp.path());
        let udid = "00008140-001234567890ABCD";

        assert!(store1.check_quarantine(udid).is_ok());
        assert!(!store1.is_quarantined(udid));

        let rec = store1
            .mark_quarantined(udid, "touch-up failed after tunnel drop")
            .unwrap();
        assert_eq!(rec.udid, udid);
        assert!(rec.dirty_touch_or_key);

        let path = store1.quarantine_path(udid);
        assert!(path.exists());
        assert!(path.to_string_lossy().ends_with(".quarantine.json"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "quarantine file must have 0600 permissions");
        }

        // A completely separate instance (simulating a future process) is blocked
        let store2 = HIDInputQuarantine::new(tmp.path());
        let err = store2.check_quarantine(udid).unwrap_err();
        assert_eq!(err.code(), "HID_INPUT_QUARANTINED");
        assert_eq!(store2.list_quarantined().unwrap().len(), 1);

        // Clearing restores access
        assert!(store2.clear_quarantine(udid).unwrap());
        assert!(!store2.clear_quarantine(udid).unwrap());
        assert!(store2.check_quarantine(udid).is_ok());
    }

    #[test]
    fn corrupt_quarantine_file_fails_closed() {
        let tmp = TempDir::new().unwrap();
        let store = HIDInputQuarantine::new(tmp.path());
        let udid = "device-corrupt";
        let path = store.quarantine_path(udid);
        fs::write(&path, b"{not valid json").unwrap();

        let err = store.check_quarantine(udid).unwrap_err();
        assert_eq!(err.code(), "HID_INPUT_QUARANTINED");
    }

    #[test]
    fn path_traversal_udid_is_sanitized() {
        let tmp = TempDir::new().unwrap();
        let store = HIDInputQuarantine::new(tmp.path());
        let path = store.quarantine_path("../../etc/passwd");
        assert_eq!(path.parent().unwrap(), tmp.path());
        assert!(path.to_string_lossy().ends_with(".quarantine.json"));
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_quarantine_file_fails_closed() {
        let tmp = TempDir::new().unwrap();
        let store = HIDInputQuarantine::new(tmp.path());
        let udid = "device-dangling-symlink";
        let path = store.quarantine_path(udid);
        std::os::unix::fs::symlink(tmp.path().join("nonexistent-target.json"), &path).unwrap();

        let err = store.check_quarantine(udid).unwrap_err();
        assert_eq!(err.code(), "HID_INPUT_QUARANTINED");
        assert!(store.is_quarantined(udid));
    }
}
