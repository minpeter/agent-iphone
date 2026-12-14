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

use std::io::{self, Write};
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
        let meta = std::fs::symlink_metadata(&self.dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pair record store directory must be a real directory, not a symlink",
            ));
        }
        restrict_permissions(&self.dir, 0o700)?;
        Ok(())
    }

    fn record_path(&self, udid: &str) -> io::Result<PathBuf> {
        validate_udid(udid)?;
        Ok(self.dir.join(format!("{udid}.plist")))
    }

    /// Reads the raw pairing record for `udid`, if one is stored.
    #[must_use]
    pub fn read(&self, udid: &str) -> Option<Vec<u8>> {
        let path = self.record_path(udid).ok()?;
        std::fs::read(path).ok()
    }

    /// Stores a pairing record.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] for empty or invalid UDIDs, or
    /// I/O errors from creating the directory or writing the file.
    pub fn save(&self, udid: &str, data: &[u8]) -> io::Result<()> {
        let path = self.record_path(udid)?;
        self.ensure_dir()?;
        write_private(&path, data)
    }

    /// Removes a pairing record. Missing files are not an error.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] for invalid UDIDs, or I/O errors
    /// other than "not found".
    pub fn delete(&self, udid: &str) -> io::Result<()> {
        let path = self.record_path(udid)?;
        match std::fs::remove_file(path) {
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

/// Rejects empty, oversized, or non-UDID identifiers so callers cannot escape
/// the store directory or collapse distinct invalid inputs onto `.plist`.
fn validate_udid(udid: &str) -> io::Result<()> {
    if udid.is_empty()
        || udid.len() > 128
        || !udid.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid device UDID for pair record store",
        ));
    }
    Ok(())
}

/// Writes `data` to `path` atomically with `0600` permissions using a unique
/// temporary file so concurrent writers never collide and secret material is
/// never created world-readable.
fn write_private(path: &Path, data: &[u8]) -> io::Result<()> {
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("record");
    let tmp = path.with_file_name(format!(".{stem}.{}.tmp", Uuid::new_v4()));

    let write_result = (|| -> io::Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        restrict_permissions(&tmp, 0o600)?;
        replace_file_atomic(&tmp, path)
    })();

    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_result
}

fn replace_file_atomic(tmp: &Path, target: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        match std::fs::rename(tmp, target) {
            Ok(()) => Ok(()),
            Err(_) => {
                if target.exists() {
                    let _ = std::fs::remove_file(target);
                }
                std::fs::rename(tmp, target)
            }
        }
    }
    #[cfg(not(windows))]
    {
        std::fs::rename(tmp, target)
    }
}

#[cfg(unix)]
fn restrict_permissions(path: &Path, mode: u32) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn restrict_permissions(_path: &Path, _mode: u32) -> io::Result<()> {
    Ok(())
}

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
        for bad in [
            "../../etc/passwd",
            "",
            "../..",
            "abc/def",
            "bad udid",
            "a.plist",
        ] {
            let err = store.save(bad, b"nope").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "bad udid: {bad:?}");
            assert!(store.read(bad).is_none());
            let del_err = store.delete(bad).unwrap_err();
            assert_eq!(del_err.kind(), io::ErrorKind::InvalidInput);
        }
        assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn store_enforces_private_unix_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("pair-records");
        let store = PairRecordStore::new(&nested);
        store.save("00008140-0000000000000002", b"secret").unwrap();

        let dir_mode = std::fs::metadata(&nested).unwrap().permissions().mode() & 0o777;
        let file_mode = std::fs::metadata(nested.join("00008140-0000000000000002.plist"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
    }

    #[test]
    fn concurrent_saves_do_not_clobber_temp_files() {
        let dir = tempfile::tempdir().unwrap();
        let store = PairRecordStore::new(dir.path());
        std::thread::scope(|s| {
            for idx in 0..8 {
                let store = store.clone();
                s.spawn(move || {
                    let udid = format!("00008140-00000000000000{idx:02}");
                    let payload = format!("record-{idx}");
                    for _ in 0..4 {
                        store.save(&udid, payload.as_bytes()).unwrap();
                    }
                });
            }
        });
        for idx in 0..8 {
            let udid = format!("00008140-00000000000000{idx:02}");
            assert_eq!(
                store.read(&udid).as_deref(),
                Some(format!("record-{idx}").as_bytes())
            );
        }
    }
}
