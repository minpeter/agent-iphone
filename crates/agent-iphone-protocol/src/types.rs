//! Shared device, transport, lock-state, app, icon, and syslog types.
//!
//! Designed so external Rust host embedders can depend on `agent-iphone-protocol` /
//! `agent-iphone-core` directly as a single source of truth.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Physical Apple device class inferred from `ProductType` or CoreDevice info.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    #[default]
    #[serde(rename = "iphone", alias = "i_phone")]
    IPhone,
    #[serde(rename = "ipad", alias = "i_pad")]
    IPad,
    AppleTv,
    Watch,
    Unknown,
}

impl DeviceClass {
    pub fn from_product_type(product_type: &str) -> Self {
        let lower = product_type.to_ascii_lowercase();
        if lower.starts_with("iphone") {
            Self::IPhone
        } else if lower.starts_with("ipad") {
            Self::IPad
        } else if lower.starts_with("appletv") {
            Self::AppleTv
        } else if lower.starts_with("watch") {
            Self::Watch
        } else {
            Self::Unknown
        }
    }
}

/// Transport backing the active CoreDevice tunnel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TransportKind {
    #[default]
    Usb,
    Wifi,
    Tunneld,
    Mock,
}

impl TransportKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Usb => "usb",
            Self::Wifi => "wifi",
            Self::Tunneld => "tunneld",
            Self::Mock => "mock",
        }
    }
}

/// Device orientation matching CoreDevice and external embedders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    #[default]
    Portrait,
    LandscapeRight,
    PortraitUpsideDown,
    LandscapeLeft,
}

impl Orientation {
    pub fn as_canonical_str(&self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::LandscapeRight => "landscape_right",
            Self::PortraitUpsideDown => "portrait_upside_down",
            Self::LandscapeLeft => "landscape_left",
        }
    }

    pub fn as_legacy_str(&self) -> &'static str {
        match self {
            Self::Portrait | Self::PortraitUpsideDown => "portrait",
            Self::LandscapeLeft | Self::LandscapeRight => "landscape",
        }
    }

    pub fn from_wire(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "landscape_right" | "landscaperight" | "rot90" | "90" => Self::LandscapeRight,
            "portrait_upside_down" | "portraitupsidedown" | "rot180" | "180" => {
                Self::PortraitUpsideDown
            }
            "landscape_left" | "landscapeleft" | "landscape" | "rot270" | "270" => {
                Self::LandscapeLeft
            }
            _ => Self::Portrait,
        }
    }
}

/// Summary of an iOS device discovered over USB, tunneld, or Wi-Fi config.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredDevice {
    pub udid: String,
    pub connection_type: String,
    pub transport: TransportKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub product_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ios_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub address: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    #[serde(default)]
    pub paired: bool,
}

/// Detailed physical iOS device status suitable for both MCP JSON and Rust embedders.
///
/// Crucially, `locked` is `Option<bool>`: on iOS 27.3 beta where `getlockstate`
/// returns `Unimplemented getlockstate action`, `locked` is `None` rather than
/// falsely inferring `true` from `PasswordProtected`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalDeviceInfo {
    pub connected: bool,
    pub udid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub product_type: Option<String>,
    pub device_class: DeviceClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ios_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_version: Option<String>,
    pub transport: TransportKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    pub orientation: Orientation,
    pub locked: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lock_state_source: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub developer_mode_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ddi_mounted: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rsd_services: Vec<String>,
}

/// Application entry returned by CoreDevice `AppServiceClient::list_apps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppInfoEntry {
    pub bundle_id: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_version: Option<String>,
    #[serde(default)]
    pub is_removable: bool,
    #[serde(default)]
    pub is_first_party: bool,
    #[serde(default)]
    pub is_developer_app: bool,
    #[serde(default)]
    pub is_hidden: bool,
    #[serde(default)]
    pub is_internal: bool,
}

/// CoreDevice file-service domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum FileDomain {
    #[default]
    Temporary,
    AppDataContainer,
    AppGroupDataContainer,
    SystemCrashLogs,
}

impl FileDomain {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "temporary" | "tmp" => Some(Self::Temporary),
            "appdatacontainer" | "app_data_container" => Some(Self::AppDataContainer),
            "appgroupdatacontainer" | "app_group_data_container" => {
                Some(Self::AppGroupDataContainer)
            }
            "systemcrashlogs" | "system_crash_logs" => Some(Self::SystemCrashLogs),
            _ => None,
        }
    }

    pub fn to_idevice_domain(self) -> idevice::services::core_device::Domain {
        use idevice::services::core_device::Domain;
        match self {
            Self::Temporary => Domain::Temporary,
            Self::AppDataContainer => Domain::AppDataContainer,
            Self::AppGroupDataContainer => Domain::AppGroupDataContainer,
            Self::SystemCrashLogs => Domain::SystemCrashLogs,
        }
    }
}

/// File transfer transport kind (`coredevice` over Wi-Fi/USB RSD or `afc` over USB lockdown).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FileTransport {
    #[default]
    Coredevice,
    Afc,
}

/// Home-screen icon/widget/folder entry extracted from SpringBoard `get_icon_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IconEntry {
    pub page: usize,
    pub slot: usize,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<IconEntry>,
}

/// Persisted per-UDID SpringBoard icon layout snapshot for Wi-Fi-only fallback (`#19`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedIconLayout {
    pub udid: String,
    pub captured_at: String,
    pub transport: TransportKind,
    pub icons: Vec<IconEntry>,
}

/// Result returned by cache-aware icon layout queries (`phone_icons` Wi-Fi-only fallback).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IconLayoutResult {
    pub icons: Vec<IconEntry>,
    #[serde(default)]
    pub stale_cache: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_at: Option<String>,
    pub source: String,
}

/// Default cache directory for per-UDID SpringBoard icon layouts.
pub fn default_icon_cache_dir() -> std::path::PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("agent-iphone")
        .join("icons")
}

/// Path to the cached SpringBoard icon layout JSON file for `udid` inside `dir`.
pub fn icon_cache_path_in_dir(dir: &std::path::Path, udid: &str) -> std::path::PathBuf {
    let safe: String = udid
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    dir.join(format!("{safe}.json"))
}

/// Persist a SpringBoard icon layout snapshot for `udid` in `dir`.
pub fn save_icon_cache_in_dir(
    dir: &std::path::Path,
    udid: &str,
    transport: TransportKind,
    icons: &[IconEntry],
) -> std::io::Result<std::path::PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = icon_cache_path_in_dir(dir, udid);
    let snapshot = CachedIconLayout {
        udid: udid.to_owned(),
        captured_at: chrono::Utc::now().to_rfc3339(),
        transport,
        icons: icons.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&snapshot)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&path, bytes)?;
    Ok(path)
}

/// Load a cached SpringBoard icon layout snapshot for `udid` from `dir`, if present.
pub fn load_icon_cache_in_dir(dir: &std::path::Path, udid: &str) -> Option<CachedIconLayout> {
    let path = icon_cache_path_in_dir(dir, udid);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Persist a SpringBoard icon layout snapshot in the default per-UDID cache directory.
pub fn save_icon_cache(
    udid: &str,
    transport: TransportKind,
    icons: &[IconEntry],
) -> std::io::Result<std::path::PathBuf> {
    save_icon_cache_in_dir(&default_icon_cache_dir(), udid, transport, icons)
}

/// Load a cached SpringBoard icon layout snapshot from the default per-UDID cache directory.
pub fn load_icon_cache(udid: &str) -> Option<CachedIconLayout> {
    load_icon_cache_in_dir(&default_icon_cache_dir(), udid)
}

/// Parse SpringBoard `get_icon_state` plist JSON into flat page/slot `IconEntry` rows.
pub fn parse_springboard_icon_state(value: &Value) -> Vec<IconEntry> {
    let Some(pages) = value.as_array() else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for (page_idx, page) in pages.iter().enumerate() {
        let Some(items) = page.as_array() else {
            continue;
        };
        for (slot_idx, item) in items.iter().enumerate() {
            if let Some(entry) = parse_icon_item(item, page_idx, slot_idx) {
                entries.push(entry);
            }
        }
    }
    entries
}

fn non_empty_str<'a>(obj: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn parse_icon_item(item: &Value, page: usize, slot: usize) -> Option<IconEntry> {
    let obj = item.as_object()?;
    let icon_lists = obj.get("iconLists").and_then(Value::as_array);
    let element_type = non_empty_str(obj, "elementType");
    let icon_type = non_empty_str(obj, "iconType");
    let list_type = non_empty_str(obj, "listType");
    let widget_identifier = non_empty_str(obj, "widgetIdentifier");
    let elements = obj.get("elements").and_then(Value::as_array);

    let is_widget = element_type == Some("widget")
        || widget_identifier.is_some()
        || (icon_type == Some("custom") && elements.is_some());

    // On iOS 18+/27+, SpringBoard `get_icon_state("2")` attaches an empty `iconLists: []`
    // to ordinary apps (`iconType: "app"`) and widgets (`elementType: "widget"`).
    // Only treat an entry as a folder when `listType == "folder"` or `iconLists` contains
    // at least one non-empty page array (and it is neither an app nor a widget).
    let has_non_empty_icon_list = icon_lists.is_some_and(|lists| {
        lists
            .iter()
            .any(|l| l.as_array().is_some_and(|arr| !arr.is_empty()))
    });
    let is_folder = !is_widget
        && icon_type != Some("app")
        && (list_type == Some("folder") || has_non_empty_icon_list);

    let explicit_bundle_id = non_empty_str(obj, "bundleIdentifier")
        .or_else(|| non_empty_str(obj, "containerBundleIdentifier"));
    // Avoid using SpringBoard's opaque UUID `displayIdentifier` as `bundle_id` for folders or
    // widget stacks that have no real bundle identifier.
    let bundle_id = if is_folder || (is_widget && elements.is_some()) {
        explicit_bundle_id.map(ToString::to_string)
    } else {
        explicit_bundle_id
            .or_else(|| non_empty_str(obj, "displayIdentifier"))
            .map(ToString::to_string)
    };
    let name = non_empty_str(obj, "displayName")
        .or(widget_identifier)
        .map(ToString::to_string);

    if is_folder {
        let mut children = Vec::new();
        if let Some(lists) = icon_lists {
            for (fp, list) in lists.iter().enumerate() {
                if let Some(arr) = list.as_array() {
                    for (fs, child) in arr.iter().enumerate() {
                        if let Some(c) = parse_icon_item(child, fp, fs) {
                            children.push(c);
                        }
                    }
                }
            }
        }
        return Some(IconEntry {
            page,
            slot,
            kind: "folder".to_string(),
            bundle_id,
            name,
            children,
        });
    }

    if is_widget {
        let mut children = Vec::new();
        if let Some(elements) = elements {
            for (idx, el) in elements.iter().enumerate() {
                if let Some(c) = parse_icon_item(el, 0, idx) {
                    children.push(c);
                }
            }
        }
        return Some(IconEntry {
            page,
            slot,
            kind: "widget".to_string(),
            bundle_id,
            name,
            children,
        });
    }

    let kind = if icon_type == Some("app") || bundle_id.is_some() {
        "app"
    } else {
        "item"
    };

    Some(IconEntry {
        page,
        slot,
        kind: kind.to_string(),
        bundle_id,
        name,
        children: Vec::new(),
    })
}

/// Convert a `plist::Value` into a `serde_json::Value` for uniform JSON responses.
pub fn plist_to_json(val: &plist::Value) -> Value {
    match val {
        plist::Value::Array(arr) => Value::Array(arr.iter().map(plist_to_json).collect()),
        plist::Value::Dictionary(dict) => {
            let mut map = serde_json::Map::new();
            for (k, v) in dict {
                map.insert(k.clone(), plist_to_json(v));
            }
            Value::Object(map)
        }
        plist::Value::Boolean(b) => Value::Bool(*b),
        plist::Value::Data(bytes) => {
            use base64::Engine;
            Value::String(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        plist::Value::Date(d) => Value::String(d.to_xml_format()),
        plist::Value::Real(f) => serde_json::Number::from_f64(*f)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        plist::Value::Integer(i) => {
            if let Some(v) = i.as_signed() {
                Value::Number(v.into())
            } else if let Some(v) = i.as_unsigned() {
                Value::Number(v.into())
            } else {
                Value::Null
            }
        }
        plist::Value::String(s) => Value::String(s.clone()),
        plist::Value::Uid(u) => Value::Number(u.get().into()),
        _ => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_springboard_icon_state_handles_ios27_empty_icon_lists_for_apps_and_widgets() {
        let raw = json!([
            [
                {
                    "displayIdentifier": "com.apple.mobilephone",
                    "displayName": "Phone",
                    "bundleIdentifier": "com.apple.mobilephone"
                },
                {
                    "displayIdentifier": "86112E59-1A0F-474E-A142-8493C66AE1D0",
                    "iconLists": [],
                    "iconType": "app",
                    "bundleIdentifier": "com.example.reader"
                },
                {
                    "widgetIdentifier": "com.apple.CalendarWidget.CalendarUpNextWidget",
                    "iconLists": [],
                    "elementType": "widget",
                    "containerBundleIdentifier": "com.apple.mobilecal",
                    "bundleIdentifier": "com.apple.mobilecal.CalendarWidgetExtension",
                    "displayIdentifier": "D3502134-19D6-4ED9-BC99-A3F5785C5ADC",
                    "iconType": "custom"
                },
                {
                    "iconLists": [[
                        {
                            "displayIdentifier": "com.apple.Health",
                            "displayName": "Health",
                            "bundleIdentifier": "com.apple.Health"
                        }
                    ]],
                    "listType": "folder",
                    "displayName": "Health & Fitness"
                }
            ]
        ]);

        let parsed = parse_springboard_icon_state(&raw);
        assert_eq!(parsed.len(), 4);

        assert_eq!(parsed[0].kind, "app");
        assert_eq!(
            parsed[0].bundle_id.as_deref(),
            Some("com.apple.mobilephone")
        );

        assert_eq!(parsed[1].kind, "app");
        assert_eq!(parsed[1].bundle_id.as_deref(), Some("com.example.reader"));
        assert!(parsed[1].children.is_empty());

        assert_eq!(parsed[2].kind, "widget");
        assert_eq!(
            parsed[2].bundle_id.as_deref(),
            Some("com.apple.mobilecal.CalendarWidgetExtension")
        );
        assert_eq!(
            parsed[2].name.as_deref(),
            Some("com.apple.CalendarWidget.CalendarUpNextWidget")
        );

        assert_eq!(parsed[3].kind, "folder");
        assert_eq!(parsed[3].name.as_deref(), Some("Health & Fitness"));
        assert_eq!(parsed[3].children.len(), 1);
        assert_eq!(parsed[3].children[0].kind, "app");
        assert_eq!(
            parsed[3].children[0].bundle_id.as_deref(),
            Some("com.apple.Health")
        );
    }

    #[test]
    fn parse_springboard_icon_state_handles_widget_stacks_nulls_and_empty_folders() {
        let raw = json!([
            [
                // Widget stack with opaque UUID displayIdentifier and empty iconLists
                {
                    "displayIdentifier": "STACK-UUID-1234",
                    "iconType": "custom",
                    "iconLists": [],
                    "elements": [
                        {
                            "elementType": "widget",
                            "bundleIdentifier": null,
                            "containerBundleIdentifier": "com.apple.weather",
                            "displayName": "",
                            "widgetIdentifier": "com.apple.weather.widget"
                        }
                    ]
                },
                // Empty folder explicitly marked listType: "folder"
                {
                    "displayIdentifier": "FOLDER-UUID-5678",
                    "displayName": "Empty Folder",
                    "listType": "folder",
                    "iconLists": []
                },
                // Non-folder entry with null widgetIdentifier and nested empty iconLists: [[]]
                {
                    "bundleIdentifier": "",
                    "containerBundleIdentifier": "com.example.nested",
                    "displayName": null,
                    "widgetIdentifier": null,
                    "iconLists": [[]]
                }
            ]
        ]);

        let parsed = parse_springboard_icon_state(&raw);
        assert_eq!(parsed.len(), 3);

        assert_eq!(parsed[0].kind, "widget");
        assert_eq!(parsed[0].bundle_id, None);
        assert_eq!(parsed[0].children.len(), 1);
        assert_eq!(parsed[0].children[0].kind, "widget");
        assert_eq!(
            parsed[0].children[0].bundle_id.as_deref(),
            Some("com.apple.weather")
        );
        assert_eq!(
            parsed[0].children[0].name.as_deref(),
            Some("com.apple.weather.widget")
        );

        assert_eq!(parsed[1].kind, "folder");
        assert_eq!(parsed[1].bundle_id, None);
        assert_eq!(parsed[1].name.as_deref(), Some("Empty Folder"));
        assert!(parsed[1].children.is_empty());

        assert_eq!(parsed[2].kind, "app");
        assert_eq!(parsed[2].bundle_id.as_deref(), Some("com.example.nested"));
    }

    #[test]
    fn icon_layout_cache_roundtrips_per_udid() {
        let tmp = tempfile::tempdir().unwrap();
        let icons = vec![IconEntry {
            page: 0,
            slot: 0,
            kind: "app".into(),
            bundle_id: Some("com.apple.Preferences".into()),
            name: Some("Settings".into()),
            children: vec![],
        }];
        save_icon_cache_in_dir(tmp.path(), "00008140-TEST", TransportKind::Usb, &icons).unwrap();
        let loaded = load_icon_cache_in_dir(tmp.path(), "00008140-TEST").unwrap();
        assert_eq!(loaded.udid, "00008140-TEST");
        assert_eq!(loaded.transport, TransportKind::Usb);
        assert_eq!(loaded.icons, icons);
        assert!(load_icon_cache_in_dir(tmp.path(), "MISSING-UDID").is_none());
    }
}
