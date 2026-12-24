//! Persistent user configuration (`agent-iphone config show|path|get|set|unset`).
//!
//! Stored in `$AGENT_IPHONE_CONFIG` or `$XDG_CONFIG_HOME/agent-iphone/config.toml`
//! (falling back to `~/.config/agent-iphone/config.toml`) with `0600` Unix permissions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agent_iphone_core::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

pub const CONFIG_ENV_VAR: &str = "AGENT_IPHONE_CONFIG";

const ALLOWED_KEYS: &[&str] = &[
    "udid",
    "platform",
    "lang",
    "model_dir",
    "transport",
    "wifi_host",
    "lock_policy",
    "trajectory_capture",
    "trajectory_dir",
    "trajectory_dual_capture",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wifi_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_policy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_capture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_dual_capture: Option<String>,
}

fn parse_bool_config_value(key: &str, trimmed: &str) -> CoreResult<String> {
    let low = trimmed.to_ascii_lowercase();
    match low.as_str() {
        "1" | "true" | "yes" | "on" => Ok("true".to_string()),
        "0" | "false" | "no" | "off" => Ok("false".to_string()),
        _ => Err(CoreError::coded(
            "INVALID_PARAMS",
            format!("Invalid {key} {trimmed:?}; expected true or false"),
        )),
    }
}

impl UserConfig {
    pub fn get(&self, key: &str) -> CoreResult<Option<&str>> {
        match normalize_key(key)? {
            "udid" => Ok(self.udid.as_deref()),
            "platform" => Ok(self.platform.as_deref()),
            "lang" => Ok(self.lang.as_deref()),
            "model_dir" => Ok(self.model_dir.as_deref()),
            "transport" => Ok(self.transport.as_deref()),
            "wifi_host" => Ok(self.wifi_host.as_deref()),
            "lock_policy" => Ok(self.lock_policy.as_deref()),
            "trajectory_capture" => Ok(self.trajectory_capture.as_deref()),
            "trajectory_dir" => Ok(self.trajectory_dir.as_deref()),
            "trajectory_dual_capture" => Ok(self.trajectory_dual_capture.as_deref()),
            _ => unreachable!(),
        }
    }

    pub fn set(&mut self, key: &str, value: String) -> CoreResult<()> {
        let trimmed = value.trim().to_string();
        if trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "config value for {key:?} must not be empty; use `config unset {key}` to clear"
                ),
            ));
        }
        match normalize_key(key)? {
            "udid" => self.udid = Some(trimmed),
            "platform" => {
                if !matches!(trimmed.as_str(), "ios" | "simulator" | "android") {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Invalid platform {trimmed:?}; expected ios, simulator, or android"
                        ),
                    ));
                }
                self.platform = Some(trimmed);
            }
            "lang" => {
                let low = trimmed.to_ascii_lowercase();
                if !matches!(low.as_str(), "en" | "ko") {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!("Invalid lang {trimmed:?}; expected en or ko"),
                    ));
                }
                self.lang = Some(low);
            }
            "model_dir" => self.model_dir = Some(trimmed),
            "transport" => {
                let low = trimmed.to_ascii_lowercase();
                if !matches!(low.as_str(), "auto" | "usb" | "wifi" | "tunneld") {
                    return Err(CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Invalid transport {trimmed:?}; expected auto, usb, wifi, or tunneld"
                        ),
                    ));
                }
                self.transport = Some(low);
            }
            "wifi_host" => self.wifi_host = Some(trimmed),
            "lock_policy" => {
                let parsed = agent_iphone_core::LockPolicy::parse(&trimmed).ok_or_else(|| {
                    CoreError::coded(
                        "INVALID_PARAMS",
                        format!(
                            "Invalid lock_policy {trimmed:?}; expected auto, strict, or advisory"
                        ),
                    )
                })?;
                self.lock_policy = Some(parsed.as_str().to_string());
            }
            "trajectory_capture" => {
                self.trajectory_capture =
                    Some(parse_bool_config_value("trajectory_capture", &trimmed)?);
            }
            "trajectory_dir" => self.trajectory_dir = Some(trimmed),
            "trajectory_dual_capture" => {
                self.trajectory_dual_capture = Some(parse_bool_config_value(
                    "trajectory_dual_capture",
                    &trimmed,
                )?);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    pub fn unset(&mut self, key: &str) -> CoreResult<()> {
        match normalize_key(key)? {
            "udid" => self.udid = None,
            "platform" => self.platform = None,
            "lang" => self.lang = None,
            "model_dir" => self.model_dir = None,
            "transport" => self.transport = None,
            "wifi_host" => self.wifi_host = None,
            "lock_policy" => self.lock_policy = None,
            "trajectory_capture" => self.trajectory_capture = None,
            "trajectory_dir" => self.trajectory_dir = None,
            "trajectory_dual_capture" => self.trajectory_dual_capture = None,
            _ => unreachable!(),
        }
        Ok(())
    }

    pub fn parsed_lock_policy(&self) -> Option<agent_iphone_core::LockPolicy> {
        self.lock_policy
            .as_deref()
            .and_then(agent_iphone_core::LockPolicy::parse)
    }

    pub fn trajectory_capture_enabled(&self) -> bool {
        self.trajectory_capture
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
    }

    pub fn trajectory_dir_path(&self) -> Option<&Path> {
        self.trajectory_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Path::new)
    }

    pub fn trajectory_dual_capture_enabled(&self) -> bool {
        self.trajectory_dual_capture
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
    }
}

fn normalize_key(raw: &str) -> CoreResult<&'static str> {
    let low = raw.trim().to_ascii_lowercase().replace('-', "_");
    ALLOWED_KEYS
        .iter()
        .copied()
        .find(|&k| k == low)
        .ok_or_else(|| {
            CoreError::coded(
                "INVALID_PARAMS",
                format!(
                    "Unsupported config key {raw:?}; supported keys: {}",
                    ALLOWED_KEYS.join(", ")
                ),
            )
        })
}

pub fn default_config_path() -> PathBuf {
    if let Ok(raw) = std::env::var(CONFIG_ENV_VAR)
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg.trim())
            .join("agent-iphone")
            .join("config.toml");
    }
    dirs::config_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".config")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("agent-iphone")
        .join("config.toml")
}

/// Minimal flat `key = "value"` TOML loader (zero extra crate dependency).
pub fn load_config_at(path: &Path) -> CoreResult<UserConfig> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(UserConfig::default()),
        Err(err) => {
            return Err(CoreError::coded(
                "IO_ERROR",
                format!("Failed reading config {}: {err}", path.display()),
            ));
        }
    };
    let mut cfg = UserConfig::default();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('[') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = unquote_toml_string(v.trim());
        if ALLOWED_KEYS.contains(&key) && !val.is_empty() {
            let _ = cfg.set(key, val);
        }
    }
    Ok(cfg)
}

fn unquote_toml_string(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn quote_toml_string(val: &str) -> String {
    let mut out = String::with_capacity(val.len() + 2);
    out.push('"');
    for c in val.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

pub fn save_config_at(path: &Path, cfg: &UserConfig) -> CoreResult<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(CoreError::coded(
            "PATH_NOT_ALLOWED",
            format!(
                "Refusing to write config through symlink {}",
                path.display()
            ),
        ));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }

    let mut pairs: BTreeMap<&str, &str> = BTreeMap::new();
    if let Some(ref v) = cfg.lang {
        pairs.insert("lang", v);
    }
    if let Some(ref v) = cfg.lock_policy {
        pairs.insert("lock_policy", v);
    }
    if let Some(ref v) = cfg.model_dir {
        pairs.insert("model_dir", v);
    }
    if let Some(ref v) = cfg.platform {
        pairs.insert("platform", v);
    }
    if let Some(ref v) = cfg.trajectory_capture {
        pairs.insert("trajectory_capture", v);
    }
    if let Some(ref v) = cfg.trajectory_dir {
        pairs.insert("trajectory_dir", v);
    }
    if let Some(ref v) = cfg.trajectory_dual_capture {
        pairs.insert("trajectory_dual_capture", v);
    }
    if let Some(ref v) = cfg.transport {
        pairs.insert("transport", v);
    }
    if let Some(ref v) = cfg.udid {
        pairs.insert("udid", v);
    }
    if let Some(ref v) = cfg.wifi_host {
        pairs.insert("wifi_host", v);
    }

    let mut buf = String::from("# agent-iphone persistent CLI configuration (0600)\n");
    for (k, v) in pairs {
        buf.push_str(&format!("{k} = {}\n", quote_toml_string(v)));
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config.toml");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = opts.open(&tmp_path)?;
        f.write_all(buf.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    #[cfg(windows)]
    let rename_res = match std::fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(_) => {
            if path.exists() {
                let _ = std::fs::remove_file(path);
            }
            std::fs::rename(&tmp_path, path)
        }
    };
    #[cfg(not(windows))]
    let rename_res = std::fs::rename(&tmp_path, path);
    if let Err(err) = rename_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_config_set_get_and_precedence_with_temp_config_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_path = tmp.path().join("agent-iphone").join("config.toml");

        let mut cfg = load_config_at(&cfg_path).unwrap();
        assert_eq!(cfg, UserConfig::default());

        cfg.set("lang", "ko".into()).unwrap();
        cfg.set("udid", "00008140-CFG-1".into()).unwrap();
        save_config_at(&cfg_path, &cfg).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "config.toml must have 0600 permissions");
        }

        let loaded = load_config_at(&cfg_path).unwrap();
        assert_eq!(loaded.get("lang").unwrap(), Some("ko"));
        assert_eq!(loaded.get("udid").unwrap(), Some("00008140-CFG-1"));

        // Explicit CLI flag overrides config value
        let cli_lang = Some("en".to_string());
        let effective_lang = cli_lang
            .as_deref()
            .or(loaded.lang.as_deref())
            .unwrap_or("en");
        assert_eq!(effective_lang, "en");

        // Invalid key or invalid lang fails closed
        let mut bad = loaded;
        assert!(bad.set("unknown_key", "x".into()).is_err());
        assert!(bad.set("lang", "fr".into()).is_err());
        bad.unset("lang").unwrap();
        assert_eq!(bad.get("lang").unwrap(), None);

        // Lock policy and persistent trajectory keys round-trip cleanly and validate inputs.
        bad.set("lock_policy", "strict".into()).unwrap();
        bad.set("trajectory_capture", "true".into()).unwrap();
        bad.set("trajectory_dir", "/tmp/ios-trajectories".into())
            .unwrap();
        bad.set("trajectory_dual_capture", "1".into()).unwrap();
        save_config_at(&cfg_path, &bad).unwrap();
        let reloaded = load_config_at(&cfg_path).unwrap();
        assert_eq!(
            reloaded.parsed_lock_policy(),
            Some(agent_iphone_core::LockPolicy::Strict)
        );
        assert!(reloaded.trajectory_capture_enabled());
        assert_eq!(
            reloaded.trajectory_dir_path(),
            Some(Path::new("/tmp/ios-trajectories"))
        );
        assert!(reloaded.trajectory_dual_capture_enabled());
        let mut check_bad = reloaded;
        assert!(check_bad.set("lock_policy", "bogus".into()).is_err());
        assert!(check_bad.set("trajectory_capture", "maybe".into()).is_err());
        assert!(
            check_bad
                .set("trajectory_dual_capture", "nope".into())
                .is_err()
        );
    }
}
