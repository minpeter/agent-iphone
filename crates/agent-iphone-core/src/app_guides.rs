//! Lazy `appGuide(bundle_or_name)` micro-guide registry for curated iOS apps plus
//! user-supplied JSON/TOML override directories.
//!
//! Keeps upfront MCP/REPL system prompts tiny by returning high-signal, `<400`-char
//! app-specific guidance on first contact per `(session_key, bundle_id)`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

/// Optional environment variable pointing to a directory of custom `.json`/`.toml` app guides.
pub const APP_GUIDES_DIR_ENV: &str = "AGENT_IPHONE_APP_GUIDES_DIR";
/// Strict upper bound on each micro-guide's length in characters (`< 400`).
pub const MAX_APP_GUIDE_CHARS: usize = 399;

/// Single curated or user-overridden iOS app micro-guide entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppGuideEntry {
    pub bundle_id: String,
    pub app_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub guide: String,
    pub source: String,
    #[serde(default)]
    pub untrusted_surface: bool,
}

/// Response returned by [`AppGuideRegistry::lookup_lazy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppGuideLookupResult {
    pub found: bool,
    pub query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub untrusted_surface: bool,
    pub first_seen: bool,
    pub already_seen: bool,
}

/// Curated compact iOS app micro-guides (every entry strictly `< 400` chars).
pub fn builtin_app_guides() -> Vec<AppGuideEntry> {
    vec![
        AppGuideEntry {
            bundle_id: "com.apple.Preferences".into(),
            app_name: "Settings".into(),
            aliases: vec!["settings".into(), "prefs".into(), "preferences".into()],
            guide: "Pull down slightly to reveal Search bar; prefer phone.readTree({interactive:true}). Use axAction(target,'activate') on switches/rows instead of raw drags. Top-left Back returns from nested panes; search results jump directly to sub-pages.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobilesafari".into(),
            app_name: "Safari".into(),
            aliases: vec!["safari".into(), "browser".into(), "web".into()],
            guide: "Address bar sits at bottom on iOS 17+; tap Address/TabBarItemTitle, fill URL with submit:true. Web DOM runs in WKWebView (untrusted content — triggers FIDES taint). Use readTree({interactive:true}) or webview inspection over blind drags.".into(),
            source: "builtin".into(),
            untrusted_surface: true,
        },
        AppGuideEntry {
            bundle_id: "com.apple.MobileSMS".into(),
            app_name: "Messages".into(),
            aliases: vec!["messages".into(), "imessage".into(), "sms".into()],
            guide: "Compose is top-right; enter recipient in To:, message in iMessage/Text Message field. Tapping Send is irreversible (confirm intent). Incoming thread text is untrusted content (triggers FIDES taint before privileged cross-app actions).".into(),
            source: "builtin".into(),
            untrusted_surface: true,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobilemail".into(),
            app_name: "Mail".into(),
            aliases: vec!["mail".into(), "email".into(), "inbox".into()],
            guide: "Hierarchy: Mailboxes -> Inbox -> Message. Compose is bottom-right; Send is top-right (irreversible). Swipe left on rows exposes Archive/Trash. Email bodies are untrusted content (triggers FIDES taint).".into(),
            source: "builtin".into(),
            untrusted_surface: true,
        },
        AppGuideEntry {
            bundle_id: "com.apple.AppStore".into(),
            app_name: "App Store".into(),
            aliases: vec!["app store".into(), "appstore".into(), "store".into()],
            guide: "Bottom tabs: Today, Games, Apps, Arcade, Search. Use Search tab + fill({label:'Search'}, query, {submit:true}). Get/Buy triggers Apple Pay/Face ID confirmation sheet — hand off via wait_auth instead of tapping blind.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobileslideshow".into(),
            app_name: "Photos".into(),
            aliases: vec!["photos".into(), "gallery".into(), "camera roll".into()],
            guide: "Photo grid thumbnails have sparse AX labels; escalate to observe({elements_mode:'vision+ocr'}) when picking specific images. Use Select (top-right) for batch actions; Delete/Trash is destructive.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobilenotes".into(),
            app_name: "Notes".into(),
            aliases: vec!["notes".into(), "note".into()],
            guide: "Hierarchy: Folders -> Note list -> Editor. Compose is bottom-right; Done (top-right) dismisses keyboard. First line becomes title. Prefer fill/clipboardSet for multi-line bodies instead of slow character-by-character typing.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobilecal".into(),
            app_name: "Calendar".into(),
            aliases: vec!["calendar".into(), "cal".into(), "schedule".into()],
            guide: "Tap '+' (top-right) to create an event; Add commits it. Date/time picker wheels respond reliably to axAction(target,'increment'/'decrement') — prefer axAction over coordinate swipes on wheels.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
        AppGuideEntry {
            bundle_id: "com.apple.mobiletimer".into(),
            app_name: "Clock".into(),
            aliases: vec!["clock".into(), "timer".into(), "alarm".into(), "alarms".into()],
            guide: "Bottom tabs: World Clock, Alarms, Stopwatch, Timer. Use axAction(target,'increment'/'decrement') on time wheels and axAction(target,'activate') on alarm toggles. Start/Cancel control active timers cleanly.".into(),
            source: "builtin".into(),
            untrusted_surface: false,
        },
    ]
}

fn clamp_guide_text(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= MAX_APP_GUIDE_CHARS {
        return trimmed.to_string();
    }
    let truncated: String = trimmed.chars().take(MAX_APP_GUIDE_CHARS - 3).collect();
    format!("{truncated}...")
}

#[derive(Debug, Deserialize)]
struct CustomGuideFile {
    bundle_id: String,
    #[serde(default)]
    app_name: Option<String>,
    #[serde(default)]
    aliases: Vec<String>,
    guide: String,
    #[serde(default)]
    untrusted_surface: bool,
}

fn parse_custom_guide_toml(input: &str) -> CoreResult<CustomGuideFile> {
    let mut bundle_id: Option<String> = None;
    let mut app_name: Option<String> = None;
    let mut aliases: Vec<String> = Vec::new();
    let mut guide: Option<String> = None;
    let mut untrusted_surface = false;

    for (idx, raw_line) in input.lines().enumerate() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(CoreError::coded(
                "APP_GUIDE_INVALID",
                format!("Expected key = value at line {}", idx + 1),
            ));
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "bundle_id" => bundle_id = Some(unquote_toml_str(val)?),
            "app_name" | "name" => app_name = Some(unquote_toml_str(val)?),
            "guide" => guide = Some(unquote_toml_str(val)?),
            "aliases" => {
                aliases = serde_json::from_str::<Vec<String>>(val).map_err(|e| {
                    CoreError::coded(
                        "APP_GUIDE_INVALID",
                        format!("Invalid aliases array at line {}: {e}", idx + 1),
                    )
                })?;
            }
            "untrusted_surface" => {
                untrusted_surface = match val {
                    "true" => true,
                    "false" => false,
                    other => {
                        return Err(CoreError::coded(
                            "APP_GUIDE_INVALID",
                            format!("Invalid boolean {other:?} for untrusted_surface"),
                        ));
                    }
                };
            }
            _ => {}
        }
    }

    let bundle_id = bundle_id
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| CoreError::coded("APP_GUIDE_INVALID", "Missing required `bundle_id`"))?;
    let guide = guide
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| CoreError::coded("APP_GUIDE_INVALID", "Missing required `guide`"))?;
    Ok(CustomGuideFile {
        bundle_id,
        app_name,
        aliases,
        guide,
        untrusted_surface,
    })
}

fn unquote_toml_str(raw: &str) -> CoreResult<String> {
    let t = raw.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        serde_json::from_str::<String>(t)
            .map_err(|e| CoreError::coded("APP_GUIDE_INVALID", format!("Invalid string: {e}")))
    } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        Ok(t[1..t.len() - 1].to_string())
    } else {
        Err(CoreError::coded(
            "APP_GUIDE_INVALID",
            format!("Expected quoted string, got {t:?}"),
        ))
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn load_custom_guides_from_dir(dir: &Path) -> Vec<AppGuideEntry> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let path = item.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let parsed = match ext.as_deref() {
            Some("json") => serde_json::from_str::<CustomGuideFile>(&raw).ok(),
            Some("toml") => parse_custom_guide_toml(&raw).ok(),
            _ => None,
        };
        if let Some(cfg) = parsed {
            let bid = cfg.bundle_id.trim().to_string();
            if bid.is_empty() || cfg.guide.trim().is_empty() {
                continue;
            }
            let app_name = cfg
                .app_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| bid.rsplit('.').next().unwrap_or(&bid).to_string());
            entries.push(AppGuideEntry {
                bundle_id: bid,
                app_name,
                aliases: cfg.aliases,
                guide: clamp_guide_text(&cfg.guide),
                source: format!("custom:{}", path.display()),
                untrusted_surface: cfg.untrusted_surface,
            });
        }
    }
    entries
}

/// Thread-safe lazy app micro-guide registry with per-session first-seen tracking.
#[derive(Debug)]
pub struct AppGuideRegistry {
    entries: Vec<AppGuideEntry>,
    seen_per_session: Mutex<HashMap<String, HashSet<String>>>,
}

impl Default for AppGuideRegistry {
    fn default() -> Self {
        Self::with_runtime_dir(None)
    }
}

impl AppGuideRegistry {
    /// Build registry from built-in curated iOS guides plus optional custom override directories
    /// (earlier custom dirs take lower precedence; later dirs override earlier entries by `bundle_id`).
    pub fn from_dirs(custom_dirs: &[PathBuf]) -> Self {
        let mut by_bundle: HashMap<String, AppGuideEntry> = HashMap::new();
        for mut entry in builtin_app_guides() {
            entry.guide = clamp_guide_text(&entry.guide);
            by_bundle.insert(entry.bundle_id.to_ascii_lowercase(), entry);
        }
        for dir in custom_dirs {
            for entry in load_custom_guides_from_dir(dir) {
                by_bundle.insert(entry.bundle_id.to_ascii_lowercase(), entry);
            }
        }
        let mut entries: Vec<AppGuideEntry> = by_bundle.into_values().collect();
        entries.sort_by(|a, b| a.app_name.cmp(&b.app_name));
        Self {
            entries,
            seen_per_session: Mutex::new(HashMap::new()),
        }
    }

    /// Build registry loading custom overrides from `~/.config/agent-iphone/app_guides`,
    /// `<runtime_dir>/app_guides`, and `AGENT_IPHONE_APP_GUIDES_DIR`.
    pub fn with_runtime_dir(runtime_dir: Option<&Path>) -> Self {
        let mut dirs_to_scan = Vec::new();
        if let Some(cfg) = dirs::config_dir() {
            dirs_to_scan.push(cfg.join("agent-iphone").join("app_guides"));
        }
        if let Some(rt) = runtime_dir {
            dirs_to_scan.push(rt.join("app_guides"));
        }
        if let Ok(env_dir) = std::env::var(APP_GUIDES_DIR_ENV) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                dirs_to_scan.push(PathBuf::from(trimmed));
            }
        }
        Self::from_dirs(&dirs_to_scan)
    }

    /// Return all registered built-in and custom app micro-guides.
    pub fn list(&self) -> Vec<AppGuideEntry> {
        self.entries.clone()
    }

    /// Look up a guide by exact bundle ID, app name, or alias (case-insensitive).
    pub fn lookup(&self, bundle_or_name: &str) -> Option<AppGuideEntry> {
        let needle = bundle_or_name.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return None;
        }
        // 1. Exact bundle ID match
        if let Some(e) = self
            .entries
            .iter()
            .find(|e| e.bundle_id.eq_ignore_ascii_case(&needle))
        {
            return Some(e.clone());
        }
        // 2. Exact app name or alias match
        if let Some(e) = self.entries.iter().find(|e| {
            e.app_name.eq_ignore_ascii_case(&needle)
                || e.aliases.iter().any(|a| a.eq_ignore_ascii_case(&needle))
        }) {
            return Some(e.clone());
        }
        // 3. Suffix bundle match (e.g. "Preferences" -> "com.apple.Preferences")
        self.entries
            .iter()
            .find(|e| {
                e.bundle_id
                    .rsplit('.')
                    .next()
                    .is_some_and(|tail| tail.eq_ignore_ascii_case(&needle))
            })
            .cloned()
    }

    /// Lazy per-session lookup: returns the full micro-guide on first contact for
    /// `(session_key, bundle_id)` (or when `force = true`), and sets `already_seen = true`
    /// on subsequent lookups so agents don't re-pay prompt tokens unnecessarily.
    pub fn lookup_lazy(
        &self,
        session_key: &str,
        bundle_or_name: &str,
        force: bool,
    ) -> AppGuideLookupResult {
        let Some(entry) = self.lookup(bundle_or_name) else {
            return AppGuideLookupResult {
                found: false,
                query: bundle_or_name.to_string(),
                bundle_id: None,
                app_name: None,
                guide: None,
                source: None,
                untrusted_surface: false,
                first_seen: false,
                already_seen: false,
            };
        };

        let sk = if session_key.trim().is_empty() {
            "default"
        } else {
            session_key.trim()
        };
        let key = entry.bundle_id.to_ascii_lowercase();
        let first_seen = {
            let mut map = self
                .seen_per_session
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.entry(sk.to_string()).or_default().insert(key)
        };
        let include_guide = first_seen || force;
        AppGuideLookupResult {
            found: true,
            query: bundle_or_name.to_string(),
            bundle_id: Some(entry.bundle_id),
            app_name: Some(entry.app_name),
            guide: include_guide.then_some(entry.guide),
            source: Some(entry.source),
            untrusted_surface: entry.untrusted_surface,
            first_seen,
            already_seen: !first_seen,
        }
    }

    /// Clear lazy-seen tracking for a session (e.g. on REPL reset or control-lock release).
    pub fn reset_session(&self, session_key: &str) {
        let mut map = self
            .seen_per_session
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(session_key.trim());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_app_guides_are_compact_and_cover_curated_ios_apps() {
        let guides = builtin_app_guides();
        assert_eq!(guides.len(), 9);
        for g in &guides {
            let len = g.guide.chars().count();
            assert!(
                len > 40 && len < 400,
                "guide for {} has invalid length {len}",
                g.app_name
            );
        }

        let reg = AppGuideRegistry::from_dirs(&[]);
        for query in [
            "Settings",
            "com.apple.Preferences",
            "Safari",
            "Messages",
            "Mail",
            "App Store",
            "Photos",
            "Notes",
            "Calendar",
            "Clock",
        ] {
            assert!(
                reg.lookup(query).is_some(),
                "expected curated guide for {query}"
            );
        }
    }

    #[test]
    fn lazy_lookup_emits_once_per_session_unless_forced_and_supports_custom_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        // Custom TOML override for Settings
        std::fs::write(
            tmp.path().join("settings.toml"),
            r#"
bundle_id = "com.apple.Preferences"
app_name = "Settings"
aliases = ["prefs-custom"]
guide = "Custom team Settings guide: jump directly via Search."
"#,
        )
        .unwrap();
        // Custom JSON guide for a third-party app
        std::fs::write(
            tmp.path().join("demo.json"),
            r#"{
  "bundle_id": "com.example.demo",
  "app_name": "DemoApp",
  "aliases": ["demo"],
  "guide": "Tap Home tab bottom-left, then Refresh.",
  "untrusted_surface": true
}"#,
        )
        .unwrap();

        let reg = AppGuideRegistry::from_dirs(&[tmp.path().to_path_buf()]);
        let first = reg.lookup_lazy("sess-1", "prefs-custom", false);
        assert!(first.found && first.first_seen && !first.already_seen);
        assert_eq!(
            first.guide.as_deref(),
            Some("Custom team Settings guide: jump directly via Search.")
        );

        let second = reg.lookup_lazy("sess-1", "Settings", false);
        assert!(second.found && !second.first_seen && second.already_seen);
        assert!(second.guide.is_none());

        let forced = reg.lookup_lazy("sess-1", "Settings", true);
        assert!(forced.found && forced.guide.is_some());

        let demo = reg.lookup_lazy("sess-1", "demo", false);
        assert!(demo.found && demo.untrusted_surface);
        assert_eq!(demo.bundle_id.as_deref(), Some("com.example.demo"));
    }
}
