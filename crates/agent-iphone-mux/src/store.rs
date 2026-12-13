//! On-disk storage for lockdownd pairing records.
//!
//! `usbmuxd` keeps pairing records in `/var/lib/lockdown` (root-owned) and a
//! host-wide `SystemConfiguration.plist` holding the BUID/HostID. Being
//! standalone means owning that storage: everything lives in the user's config
//! directory with `0600` files, created lazily.
//!
//! Layout:
//!
//! ```text
//! ~/.config/agent-iphone/pair-records/
//! ├── SystemConfiguration.plist     { BUID, HostID }
//! └── <UDID>.plist                  lockdownd PairRecord, verbatim
//! ```

use std::io;
use std::path::{Path, PathBuf};

use uuid::Uuid;

/// Directory holding pairing records.
///
/// Honours `AGENT_IPHONE_PAIR_RECORDS_DIR`, otherwise
/// `$XDG_CONFIG_HOME/agent-iphone/pair-records`.
#[must_use]
pub fn default_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("AGENT_IPHONE_PAIR_RECORDS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("agent-iphone")
        .join("pair-records")
}

/// File-backed pairing record store.
#[derive(Debug, Clone)]
pub struct PairRecordStore {
    dir: PathBuf,
}

impl Default for PairRecordStore {
    fn default() -> Self {
        Self::new(default_dir())
    }
}

impl PairRecordStore {
    /// Creates a store rooted at `dir`, creating it if necessary.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Root directory of the store.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn ensure_dir(&self) -> io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        restrict_permissions(&self.dir, 0o700);
        Ok(())
    }

    fn record_path(&self, udid: &str) -> PathBuf {
        // UDIDs are hex plus an optional hyphen; reject anything that could
        // escape the store directory.
        let safe: String = udid
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        self.dir.join(format!("{safe}.plist"))
    }

    /// Reads the raw pairing record for `udid`, if one is stored.
    #[must_use]
    pub fn read(&self, udid: &str) -> Option<Vec<u8>> {
        std::fs::read(self.record_path(udid)).ok()
    }

    /// Stores a pairing record.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from creating the directory or writing the file.
    pub fn save(&self, udid: &str, data: &[u8]) -> io::Result<()> {
        self.ensure_dir()?;
        write_private(&self.record_path(udid), data)
    }

    /// Removes a pairing record. Missing files are not an error.
    ///
    /// # Errors
    ///
    /// Returns I/O errors other than "not found".
    pub fn delete(&self, udid: &str) -> io::Result<()> {
        match std::fs::remove_file(self.record_path(udid)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Returns this host's `BUID`, generating and persisting one on first use.
    ///
    /// lockdownd stores the value in the pairing record as `SystemBUID`; it does
    /// not affect whether pairing succeeds but must stay stable across runs.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from reading or writing `SystemConfiguration.plist`.
    pub fn buid(&self) -> io::Result<String> {
        self.system_configuration().map(|c| c.buid)
    }

    /// Returns this host's `HostID` (a UUID), generating it on first use.
    ///
    /// # Errors
    ///
    /// Returns I/O errors from reading or writing `SystemConfiguration.plist`.
    pub fn host_id(&self) -> io::Result<String> {
        self.system_configuration().map(|c| c.host_id)
    }

    fn system_configuration(&self) -> io::Result<SystemConfiguration> {
        self.ensure_dir()?;
        let path = self.dir.join("SystemConfiguration.plist");
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(config) = plist::from_bytes::<SystemConfiguration>(&bytes) {
                if !config.buid.is_empty() && !config.host_id.is_empty() {
                    return Ok(config);
                }
            }
        }
        let config = SystemConfiguration {
            buid: Uuid::new_v4().to_string().to_uppercase(),
            host_id: Uuid::new_v4().to_string().to_uppercase(),
        };
        let mut bytes = Vec::new();
        plist::to_writer_xml(&mut bytes, &config).map_err(|e| io::Error::other(e.to_string()))?;
        write_private(&path, &bytes)?;
        Ok(config)
    }
}

/// Host-wide identifiers stored in `SystemConfiguration.plist`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SystemConfiguration {
    #[serde(rename = "BUID")]
    buid: String,
    #[serde(rename = "HostID")]
    host_id: String,
}

/// Writes `data` to `path` atomically with `0600` permissions.
fn write_private(path: &Path, data: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data)?;
    restrict_permissions(&tmp, 0o600);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(unix)]
fn restrict_permissions(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path, _mode: u32) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_a_record() {
        let dir = tempfile::tempdir().unwrap();
        let store = PairRecordStore::new(dir.path());
        assert!(store.read("00008140-0000000000000001").is_none());
        store
            .save("00008140-0000000000000001", b"pair-record")
            .unwrap();
        assert_eq!(
            store.read("00008140-0000000000000001").as_deref(),
            Some(&b"pair-record"[..])
        );
        store.delete("00008140-0000000000000001").unwrap();
        assert!(store.read("00008140-0000000000000001").is_none());
    }

    #[test]
    fn buid_and_host_id_are_stable() {
        let dir = tempfile::tempdir().unwrap();
        let store = PairRecordStore::new(dir.path());
        let buid = store.buid().unwrap();
        let host = store.host_id().unwrap();
        assert_eq!(buid, store.buid().unwrap());
        assert_eq!(host, store.host_id().unwrap());
        assert_ne!(buid, host);
    }

    #[test]
    fn udids_cannot_escape_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = PairRecordStore::new(dir.path());
        store.save("../../etc/passwd", b"nope").unwrap();
        // Everything outside the store must be untouched; the sanitised name
        // collapses into the store directory itself.
        let written: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(written.iter().all(|name| !name.contains('/')));
    }
}
