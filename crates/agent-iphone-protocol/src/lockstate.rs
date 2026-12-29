//! Safe lock-state resolution with iOS 27.3 beta `getlockstate` regression handling.
//!
//! On iOS 27.3 beta, `com.apple.coredevice.feature.getlockstate` may fail with
//! `CoreDeviceError (Unimplemented getlockstate action)`.
//!
//! Critical invariant:
//! - NEVER crash when `getlockstate` is unimplemented.
//! - NEVER fall back to Lockdown's `PasswordProtected` (that only indicates whether a
//!   passcode is configured, NOT whether the screen is currently locked!).
//! - Return `locked: None` with a structured diagnostic warning, and optionally refine
//!   with auxiliary AX LockScreen / CoverSheet inspection when available.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ax_tree::AxScreen;
use crate::push_engine::{DarwinPushSnapshot, DisplayAodState};

/// Outcome of querying device lock state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockStateResult {
    /// `Some(true)` = locked, `Some(false)` = unlocked, `None` = unknown/unavailable.
    pub locked: Option<bool>,
    /// Source of the determination (`"getlockstate"`, `"ax_coversheet"`, or `"unavailable"`).
    pub source: String,
    /// Diagnostic warning surfaced when `getlockstate` is unavailable (e.g. iOS 27.3 beta).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Parse a successful `com.apple.coredevice.feature.getlockstate` JSON/plist response.
pub fn parse_lockstate_response(value: &Value) -> LockStateResult {
    if let Some(b) = value
        .get("passcodeLocked")
        .and_then(Value::as_bool)
        .or_else(|| value.get("locked").and_then(Value::as_bool))
    {
        return LockStateResult {
            locked: Some(b),
            source: "getlockstate".to_string(),
            warning: None,
        };
    }
    LockStateResult {
        locked: None,
        source: "unavailable".to_string(),
        warning: Some(
            "CoreDevice getlockstate returned neither `passcodeLocked` nor `locked`; lock state is unknown (PasswordProtected is intentionally not used)."
                .to_string(),
        ),
    }
}

fn summarize_lockstate_error(raw: &str) -> String {
    if let Some(pos) = raw.find("NSDebugDescription") {
        let rest = &raw[pos..];
        if let Some(q1) = rest.find("String(\"") {
            let after = &rest[q1 + 8..];
            if let Some(q2) = after.find("\")") {
                return after[..q2].to_string();
            }
        }
    }
    if raw.len() > 240 {
        let mut end = 240;
        while end > 0 && !raw.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &raw[..end])
    } else {
        raw.to_string()
    }
}

/// Safe fallback when `getlockstate` returns an error (such as iOS 27.3 beta's
/// `Unimplemented getlockstate action`).
///
/// Explicitly does NOT consult `PasswordProtected`. If an optional `AxScreen` is
/// available, checks for CoverSheet / LockScreen indicators; otherwise returns `locked: None`.
pub fn fallback_on_lockstate_error(
    error_message: &str,
    ax_screen: Option<&AxScreen>,
) -> LockStateResult {
    let summary = summarize_lockstate_error(error_message);
    let is_unimplemented = summary.to_ascii_lowercase().contains("unimplemented")
        || summary.to_ascii_lowercase().contains("not implemented")
        || summary.to_ascii_lowercase().contains("getlockstate");

    if let Some(screen) = ax_screen {
        if let Some(ax_locked) = classify_lock_from_ax(screen) {
            return LockStateResult {
                locked: Some(ax_locked),
                source: "ax_coversheet".to_string(),
                warning: Some(format!(
                    "CoreDevice getlockstate unavailable ({summary}); inferred lock state from AX CoverSheet."
                )),
            };
        }
    }

    let warning = if is_unimplemented {
        format!(
            "CoreDevice getlockstate is unimplemented on this iOS build ({summary}). Returning locked=None instead of mis-inferring from PasswordProtected."
        )
    } else {
        format!(
            "CoreDevice getlockstate failed ({summary}). Returning locked=None (PasswordProtected is intentionally ignored)."
        )
    };

    LockStateResult {
        locked: None,
        source: "unavailable".to_string(),
        warning: Some(warning),
    }
}

const LOCK_APP_NAMES: &[&str] = &["잠금 화면", "Lock Screen", "CoverSheet"];

fn is_lock_app_name(name: &str) -> bool {
    let trimmed = name.trim();
    LOCK_APP_NAMES
        .iter()
        .any(|n| n.eq_ignore_ascii_case(trimmed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PidOwner {
    SpringBoard,
    NonSpringBoard,
    Unknown,
}

fn classify_bundle_id(bundle: &str) -> PidOwner {
    let trimmed = bundle.trim();
    if trimmed.is_empty() {
        PidOwner::Unknown
    } else if trimmed.eq_ignore_ascii_case("com.apple.springboard") {
        PidOwner::SpringBoard
    } else {
        PidOwner::NonSpringBoard
    }
}

fn classify_app_name(name: &str) -> PidOwner {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        PidOwner::Unknown
    } else if trimmed.eq_ignore_ascii_case("springboard") || is_lock_app_name(trimmed) {
        PidOwner::SpringBoard
    } else {
        PidOwner::NonSpringBoard
    }
}

fn classify_application_identifier(id: &str) -> PidOwner {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        PidOwner::Unknown
    } else if trimmed.eq_ignore_ascii_case("com.apple.springboard")
        || trimmed.eq_ignore_ascii_case("springboard")
        || is_lock_app_name(trimmed)
    {
        PidOwner::SpringBoard
    } else {
        PidOwner::NonSpringBoard
    }
}

fn merge_pid_owner(map: &mut std::collections::HashMap<i64, PidOwner>, pid: i64, owner: PidOwner) {
    // Ignore non-positive PIDs (e.g. Android uiautomator nodes with `pid == 0`) so a
    // synthetic zero PID cannot collapse distinct surfaces onto one NonSpringBoard bucket.
    if pid <= 0 || owner == PidOwner::Unknown {
        return;
    }
    map.entry(pid)
        .and_modify(|existing| {
            if *existing != PidOwner::NonSpringBoard {
                *existing = owner;
            }
        })
        .or_insert(owner);
}

fn build_pid_owners(screen: &AxScreen) -> std::collections::HashMap<i64, PidOwner> {
    let mut owners = std::collections::HashMap::new();
    for app in &screen.apps {
        let from_bundle = app
            .bundle_id
            .as_deref()
            .map(classify_bundle_id)
            .unwrap_or(PidOwner::Unknown);
        let owner = if from_bundle != PidOwner::Unknown {
            from_bundle
        } else {
            app.name
                .as_deref()
                .map(classify_app_name)
                .unwrap_or(PidOwner::Unknown)
        };
        merge_pid_owner(&mut owners, app.pid, owner);
    }
    for el in &screen.elements {
        if !el.role.eq_ignore_ascii_case("application") {
            continue;
        }
        let from_id = el
            .identifier
            .as_deref()
            .map(classify_application_identifier)
            .unwrap_or(PidOwner::Unknown);
        let owner = if from_id != PidOwner::Unknown {
            from_id
        } else {
            el.label
                .as_deref()
                .map(classify_app_name)
                .unwrap_or(PidOwner::Unknown)
        };
        merge_pid_owner(&mut owners, el.owner_pid(), owner);
        if el.pid != el.owner_pid() {
            merge_pid_owner(&mut owners, el.pid, owner);
        }
    }
    owners
}

fn element_pid_owner(
    el: &crate::ax_tree::AxElement,
    pid_owners: &std::collections::HashMap<i64, PidOwner>,
    by_id: &std::collections::HashMap<&str, &crate::ax_tree::AxElement>,
) -> PidOwner {
    if let Some(&owner) = pid_owners.get(&el.owner_pid())
        && owner != PidOwner::Unknown
    {
        return owner;
    }
    if el.pid != el.owner_pid()
        && let Some(&owner) = pid_owners.get(&el.pid)
        && owner != PidOwner::Unknown
    {
        return owner;
    }
    let mut cur = el.parent.as_deref();
    let mut guard = 0usize;
    while let Some(parent_id) = cur {
        guard += 1;
        if guard > 32 {
            break;
        }
        let Some(&node) = by_id.get(parent_id) else {
            break;
        };
        if let Some(&owner) = pid_owners.get(&node.owner_pid())
            && owner != PidOwner::Unknown
        {
            return owner;
        }
        if node.role.eq_ignore_ascii_case("application") {
            let from_id = node
                .identifier
                .as_deref()
                .map(classify_application_identifier)
                .unwrap_or(PidOwner::Unknown);
            if from_id != PidOwner::Unknown {
                return from_id;
            }
            if let Some(lbl) = node.label.as_deref() {
                let from_lbl = classify_app_name(lbl);
                if from_lbl != PidOwner::Unknown {
                    return from_lbl;
                }
            }
        }
        cur = node.parent.as_deref();
    }
    PidOwner::Unknown
}

fn cc_module_label_key(label: &str) -> Option<&'static str> {
    let trimmed = label.trim();
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "control center" => Some("control_center"),
        "airplane mode" => Some("airplane_mode"),
        "screen mirroring" => Some("screen_mirroring"),
        "orientation lock" | "rotation lock" => Some("orientation_lock"),
        "brightness" => Some("brightness"),
        "screen recording" => Some("screen_recording"),
        _ => match trimmed {
            "제어 센터" => Some("control_center"),
            "에어플레인 모드" => Some("airplane_mode"),
            "화면 미러링" => Some("screen_mirroring"),
            "화면 방향 고정" => Some("orientation_lock"),
            "밝기" => Some("brightness"),
            "화면 기록" => Some("screen_recording"),
            _ => None,
        },
    }
}

fn is_control_center_screen(
    screen: &AxScreen,
    pid_owners: &std::collections::HashMap<i64, PidOwner>,
    by_id: &std::collections::HashMap<&str, &crate::ax_tree::AxElement>,
) -> bool {
    const CC_ID_MARKERS: &[&str] = &[
        "control-center",
        "control_center",
        "controlcenter",
        "ccui",
        "cc-module",
        "cc_module",
    ];

    for app in &screen.apps {
        for candidate in [app.name.as_deref(), app.bundle_id.as_deref()]
            .into_iter()
            .flatten()
        {
            let lower = candidate.trim().to_ascii_lowercase();
            if CC_ID_MARKERS.iter().any(|m| lower.contains(m))
                || lower == "control center"
                || candidate.trim() == "제어 센터"
            {
                return true;
            }
        }
    }

    let mut distinct_modules = std::collections::HashSet::new();
    for el in &screen.elements {
        if element_pid_owner(el, pid_owners, by_id) == PidOwner::NonSpringBoard {
            continue;
        }
        if let Some(id) = el.identifier.as_deref() {
            let lower = id.to_ascii_lowercase();
            if CC_ID_MARKERS.iter().any(|m| lower.contains(m)) {
                return true;
            }
        }
        if let Some(label) = el.label.as_deref()
            && let Some(key) = cc_module_label_key(label)
        {
            distinct_modules.insert(key);
            if distinct_modules.len() >= 2 {
                return true;
            }
        }
    }
    false
}

fn is_explicit_coversheet_identifier(lower: &str) -> bool {
    lower.contains("coversheet")
        || lower.contains("lockscreen")
        || lower.contains("sbuipasscode")
        || lower == "swipe-up-to-unlock"
        || lower == "flashlight-orb-button"
        || lower.starts_with("system-orb-button-")
}

fn is_springboard_passcode_identifier(lower: &str) -> bool {
    lower.contains("passcodelock")
        || lower.contains("passcode-lock")
        || lower.contains("passcode_lock")
        || lower.contains("passcodeentry")
        || lower.contains("passcode-entry")
        || lower.contains("passcode_entry")
        || lower.contains("passcodekeypad")
        || lower.contains("passcode-keypad")
        || lower.contains("passcode_keypad")
        || lower.contains("cs-passcode")
        || lower.contains("cs_passcode")
}

/// Auxiliary LockScreen / CoverSheet detector from an `AxScreen` reading.
///
/// Returns `Some(true)` only when positive LockScreen / CoverSheet identifiers or
/// app names are present on SpringBoard / unnamed lock-screen nodes; returns `None`
/// when ambiguous so unlocked screens (such as Settings `com.apple.Preferences`,
/// Safari webpages, or unlocked Control Center) are not falsely marked locked.
pub fn classify_lock_from_ax(screen: &AxScreen) -> Option<bool> {
    for app in &screen.apps {
        if let Some(name) = app.name.as_deref() {
            if is_lock_app_name(name) {
                return Some(true);
            }
        }
    }
    for el in &screen.elements {
        if el.role.eq_ignore_ascii_case("application")
            && el.label.as_deref().is_some_and(is_lock_app_name)
        {
            return Some(true);
        }
    }

    let pid_owners = build_pid_owners(screen);
    let by_id: std::collections::HashMap<&str, &crate::ax_tree::AxElement> = screen
        .elements
        .iter()
        .map(|el| (el.id.as_str(), el))
        .collect();
    let in_control_center = is_control_center_screen(screen, &pid_owners, &by_id);

    let mut flashlight = false;
    let mut camera = false;
    for el in &screen.elements {
        // Ignore nodes owned by a known non-SpringBoard app (e.g. Safari, Settings)
        // so webpage text or app identifiers never false-positive as LockScreen.
        if element_pid_owner(el, &pid_owners, &by_id) == PidOwner::NonSpringBoard {
            continue;
        }
        if let Some(id) = el.identifier.as_deref() {
            let lower = id.to_ascii_lowercase();
            // Explicit CoverSheet / passcode / lock-screen orb identifiers are never
            // suppressed by Control Center heuristics.
            if is_explicit_coversheet_identifier(&lower)
                || is_springboard_passcode_identifier(&lower)
            {
                return Some(true);
            }
        }
        if let Some(label) = el.label.as_deref() {
            let lower = label.to_ascii_lowercase();
            // Explicit unlock prompts are never suppressed by Control Center heuristics.
            if lower.contains("swipe up to unlock")
                || lower.contains("press home to unlock")
                || label.contains("위로 쓸어올려 열기")
                || label.contains("홈 버튼 눌러서")
            {
                return Some(true);
            }
            // A lock screen offers to show its notifications, and nothing else in
            // iOS presents that affordance.
            if label.eq_ignore_ascii_case("알림 보기") || lower.contains("view notifications") {
                return Some(true);
            }
            // Its flashlight and camera buttons are separate elements; both
            // visible at once means the lock screen unless inside Control Center.
            if label.contains("손전등") || lower.contains("flashlight") {
                flashlight = true;
            }
            if label.contains("카메라") || lower.eq_ignore_ascii_case("camera") {
                camera = true;
            }
        }
    }
    if !in_control_center && flashlight && camera {
        return Some(true);
    }
    None
}

/// Signal observed from a fast Accessibility (`remoteAXService`) probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxProbeSignal {
    /// AX returned a normal non-CoverSheet foreground screen.
    AvailableUnlocked,
    /// AX explicitly detected CoverSheet / LockScreen / Passcode UI.
    CoverSheetDetected,
    /// AX returned an empty tree (common when display is blanked or AOD-locked).
    EmptyTree,
    /// AX probe timed out without returning a tree.
    TimedOut,
    /// AX service was not queried or is unavailable.
    #[default]
    Unavailable,
}

/// Fine-grained effective lock classification combining CoreDevice, Darwin push, AOD,
/// `PasswordProtected`, and AX probe signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectiveLockClassification {
    Unlocked,
    Locked,
    AodLocked,
    Unknown,
}

impl EffectiveLockClassification {
    /// True when callers should fail-fast as locked instead of waiting for a 14s `AX_TIMEOUT`.
    pub const fn should_fail_fast_locked(self) -> bool {
        matches!(self, Self::Locked | Self::AodLocked)
    }

    /// True only when the device is confirmed unlocked and safe to accept HID/UI input.
    pub const fn input_safe(self) -> bool {
        matches!(self, Self::Unlocked)
    }
}

/// Inputs to [`evaluate_effective_lock_state`].
#[derive(Debug, Clone, Default)]
pub struct EffectiveLockInputs {
    /// Direct `getlockstate` result when supported by the iOS build.
    pub getlockstate: Option<bool>,
    /// Lockdown `PasswordProtected` flag (indicates passcode configured — NEVER sufficient alone!).
    pub password_protected: Option<bool>,
    /// Live CoreDevice 699.2 Darwin push snapshot (`lockstate` / `hasBlankedScreen`).
    pub darwin_push: Option<DarwinPushSnapshot>,
    /// Explicit DisplayService / AOD state (`InactiveOn`, `ActiveDimmed`, `Off`, `Active`).
    pub aod_state: DisplayAodState,
    /// Fast AX probe signal.
    pub ax_probe: AxProbeSignal,
}

/// Classify the effective lock state deterministically from all available telemetry.
pub fn classify_effective_lock_state(inputs: &EffectiveLockInputs) -> EffectiveLockClassification {
    // 1. Authoritative CoreDevice `getlockstate` when present.
    if let Some(locked) = inputs.getlockstate {
        if locked {
            let aod = inputs
                .darwin_push
                .as_ref()
                .map(|p| p.aod_state)
                .filter(|s| *s != DisplayAodState::Unknown)
                .unwrap_or(inputs.aod_state);
            return if aod.is_non_interactive() {
                EffectiveLockClassification::AodLocked
            } else {
                EffectiveLockClassification::Locked
            };
        }
        return EffectiveLockClassification::Unlocked;
    }

    // 2. Positive AX CoverSheet detection always means locked.
    if inputs.ax_probe == AxProbeSignal::CoverSheetDetected {
        return EffectiveLockClassification::Locked;
    }

    // 3. Darwin Push Engine (`com.apple.springboard.lockstate`, `keybagd.lock_status`, `hasBlankedScreen`).
    let effective_aod = inputs
        .darwin_push
        .as_ref()
        .map(|p| p.aod_state)
        .filter(|s| *s != DisplayAodState::Unknown)
        .unwrap_or(inputs.aod_state);

    if let Some(push) = &inputs.darwin_push {
        if push.springboard_locked == Some(true) || push.keybag_locked == Some(true) {
            return if effective_aod.is_non_interactive() || push.screen_blanked == Some(true) {
                EffectiveLockClassification::AodLocked
            } else {
                EffectiveLockClassification::Locked
            };
        }
        if push.screen_blanked == Some(true) {
            return EffectiveLockClassification::AodLocked;
        }
        if push.springboard_locked == Some(false) && !effective_aod.is_non_interactive() {
            return EffectiveLockClassification::Unlocked;
        }
    }

    // 4. Non-interactive AOD / blanked screen states (`InactiveOn`, `ActiveDimmed`, `Off`)
    //    ALWAYS fail-fast as `AodLocked`. On iOS 16-27 Always-On Display, stale AX snapshots
    //    can still report `AvailableUnlocked` while the screen is dimmed or inactive, so
    //    non-interactive AOD strictly takes precedence over `AxProbeSignal::AvailableUnlocked`.
    if effective_aod.is_non_interactive() {
        return EffectiveLockClassification::AodLocked;
    }

    // 5. Positive unlocked AX screen confirms unlocked when the display is interactive/unknown.
    if inputs.ax_probe == AxProbeSignal::AvailableUnlocked {
        return EffectiveLockClassification::Unlocked;
    }

    // 6. `PasswordProtected` alone MUST NEVER classify the device as locked!
    EffectiveLockClassification::Unknown
}

/// Centralized lock-state evaluator combining CoreDevice `getlockstate`, Darwin Push Engine,
/// AOD states (`InactiveOn`, `ActiveDimmed`, `Off`), `PasswordProtected`, and `AxProbeSignal`.
///
/// Locked and AOD-locked devices return `locked: Some(true)` so callers fail-fast instead of
/// waiting 14 seconds for `AX_TIMEOUT`.
pub fn evaluate_effective_lock_state(inputs: &EffectiveLockInputs) -> LockStateResult {
    let classification = classify_effective_lock_state(inputs);
    match classification {
        EffectiveLockClassification::Unlocked => {
            let source = if inputs.getlockstate == Some(false) {
                "getlockstate"
            } else if inputs
                .darwin_push
                .as_ref()
                .is_some_and(|p| p.springboard_locked == Some(false))
            {
                "darwin_push"
            } else {
                "ax_probe"
            };
            LockStateResult {
                locked: Some(false),
                source: source.to_owned(),
                warning: None,
            }
        }
        EffectiveLockClassification::Locked => {
            let source = if inputs.getlockstate == Some(true) {
                "getlockstate"
            } else if inputs.ax_probe == AxProbeSignal::CoverSheetDetected {
                "ax_coversheet"
            } else {
                "darwin_push"
            };
            LockStateResult {
                locked: Some(true),
                source: source.to_owned(),
                warning: None,
            }
        }
        EffectiveLockClassification::AodLocked => {
            let aod = inputs
                .darwin_push
                .as_ref()
                .map(|p| p.aod_state)
                .filter(|s| *s != DisplayAodState::Unknown)
                .unwrap_or(inputs.aod_state);
            let pp_note = if inputs.password_protected == Some(true) {
                " (passcode configured)"
            } else {
                ""
            };
            let stale_ax_note = if inputs.ax_probe == AxProbeSignal::AvailableUnlocked {
                "; non-interactive AOD takes precedence over stale AX probe"
            } else {
                ""
            };
            LockStateResult {
                locked: Some(true),
                source: "darwin_push_aod".to_owned(),
                warning: Some(format!(
                    "Device display is in non-interactive AOD/blanked state ({aod:?}){pp_note}{stale_ax_note}; failing fast as Locked to avoid 14s AX_TIMEOUT."
                )),
            }
        }
        EffectiveLockClassification::Unknown => LockStateResult {
            locked: None,
            source: "unavailable".to_owned(),
            warning: Some(
                "Effective lock state is unknown (PasswordProtected is intentionally not used alone to infer locked)."
                    .to_owned(),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax_tree::{build_screen, parse_dump};
    use crate::{AxElement, AxScreen};
    use std::path::PathBuf;

    #[test]
    fn parses_standard_getlockstate_payload() {
        let unlocked = parse_lockstate_response(&serde_json::json!({"passcodeLocked": false}));
        assert_eq!(unlocked.locked, Some(false));
        assert_eq!(unlocked.source, "getlockstate");
        assert!(unlocked.warning.is_none());

        let locked = parse_lockstate_response(&serde_json::json!({"locked": true}));
        assert_eq!(locked.locked, Some(true));
    }

    #[test]
    fn ios27_3_unimplemented_getlockstate_returns_none_never_password_protected() {
        let res = fallback_on_lockstate_error(
            "CoreDeviceError (Unimplemented getlockstate action)",
            None,
        );
        assert_eq!(res.locked, None);
        assert_eq!(res.source, "unavailable");
        assert!(
            res.warning
                .as_deref()
                .unwrap()
                .contains("PasswordProtected")
        );
    }

    #[test]
    fn auxiliary_ax_coversheet_detects_lockscreen_fixture() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests/fixtures");
        let mut init =
            parse_dump(&std::fs::read(dir.join("ax/iphone16pro-lockscreen-initial.bin")).unwrap())
                .unwrap();
        let add = parse_dump(
            &std::fs::read(dir.join("ax/iphone16pro-lockscreen-additional.bin")).unwrap(),
        )
        .unwrap();
        init.absorb(&add);
        let screen = build_screen(&init, false, false);
        let res = fallback_on_lockstate_error(
            "CoreDeviceError (Unimplemented getlockstate action)",
            Some(&screen),
        );
        // Real iPhone 16 Pro lock-screen fixture must strictly classify as locked.
        assert_eq!(res.locked, Some(true));
        assert_eq!(res.source, "ax_coversheet");
        assert!(res.warning.is_some());
    }

    fn ax_element(label: &str) -> AxElement {
        AxElement {
            id: label.to_string(),
            role: "AXButton".into(),
            label: Some(label.to_string()),
            value: None,
            identifier: None,
            hint: None,
            frame: None,
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 0,
            pid: 1,
            app_pid: None,
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    fn ax_screen(labels: &[&str]) -> AxScreen {
        AxScreen {
            width: 1179.0,
            height: 2556.0,
            apps: Vec::new(),
            elements: labels.iter().map(|label| ax_element(label)).collect(),
            element_count: labels.len(),
        }
    }

    #[test]
    fn a_lit_lock_screen_is_recognised_from_its_own_labels() {
        // The labels an iPhone 16 / iOS 27.2.1 reports while sitting on its lock
        // screen with the display awake -- the case no other signal could see.
        let observed = ax_screen(&["손전등", "카메라", "업무", "알림 보기"]);
        assert_eq!(classify_lock_from_ax(&observed), Some(true));

        // English builds.
        assert_eq!(
            classify_lock_from_ax(&ax_screen(&["Flashlight", "Camera"])),
            Some(true)
        );
        assert_eq!(
            classify_lock_from_ax(&ax_screen(&["View Notifications"])),
            Some(true)
        );
    }

    #[test]
    fn an_unlocked_home_screen_is_not_a_lock_screen() {
        let home = ax_screen(&[
            "메시지",
            "텔레그램",
            "카카오톡",
            "Discord",
            "검색",
            "카메라",
        ]);
        assert_eq!(classify_lock_from_ax(&home), None);

        // Either lock-screen button alone is not enough: the home screen has a
        // Camera app of its own.
        assert_eq!(classify_lock_from_ax(&ax_screen(&["손전등"])), None);
        assert_eq!(classify_lock_from_ax(&ax_screen(&["카메라"])), None);
    }

    #[test]
    fn unlocked_settings_with_passcode_id_and_face_id_label_is_not_lock_screen() {
        use crate::ax_tree::AxAppInfo;

        let mut passcode_cell = ax_element("Face ID & Passcode");
        passcode_cell.identifier = Some("PASSCODE".to_string());
        let face_id_label = ax_element("Face ID");
        let mut settings_app_el = ax_element("Settings");
        settings_app_el.role = "application".to_string();
        settings_app_el.identifier = Some("com.apple.Preferences".to_string());

        // Case 1: Full AxScreen with `com.apple.Preferences` in `apps`.
        let settings_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![
                AxAppInfo {
                    name: Some("SpringBoard".to_string()),
                    pid: 55,
                    bundle_id: Some("com.apple.springboard".to_string()),
                },
                AxAppInfo {
                    name: Some("Settings".to_string()),
                    pid: 200,
                    bundle_id: Some("com.apple.Preferences".to_string()),
                },
            ],
            elements: vec![
                settings_app_el.clone(),
                passcode_cell.clone(),
                face_id_label.clone(),
            ],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&settings_screen), None);

        // Case 2: Synthetic AxScreen without `apps` (as built from cached `last_ax_elements`),
        // still carrying the `application` element or bare `PASSCODE` identifier.
        let synthetic_settings = AxScreen {
            width: 0.0,
            height: 0.0,
            apps: Vec::new(),
            elements: vec![settings_app_el, passcode_cell.clone(), face_id_label],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&synthetic_settings), None);

        // Case 3: Bare `PASSCODE` identifier alone (no `apps`, no `application` root) must not
        // false-positive as a CoverSheet passcode prompt.
        let bare_passcode_id = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![passcode_cell],
            element_count: 1,
        };
        assert_eq!(classify_lock_from_ax(&bare_passcode_id), None);
    }

    #[test]
    fn unlocked_control_center_with_flashlight_and_camera_is_not_lock_screen() {
        use crate::ax_tree::AxAppInfo;

        let mut cc_container = ax_element("Control Center");
        cc_container.identifier = Some("control-center-root".to_string());
        let cc_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".to_string()),
                pid: 55,
                bundle_id: Some("com.apple.springboard".to_string()),
            }],
            elements: vec![cc_container, ax_element("Flashlight"), ax_element("Camera")],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&cc_screen), None);

        // Also detect Control Center via `ccui` module identifiers even without the title label.
        let mut ccui_module = ax_element("Brightness");
        ccui_module.identifier = Some("ccui-brightness-module".to_string());
        let ccui_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![ccui_module, ax_element("손전등"), ax_element("카메라")],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&ccui_screen), None);
    }

    #[test]
    fn real_coversheet_and_springboard_passcode_screens_still_classify_locked() {
        use crate::ax_tree::AxAppInfo;

        let mut sbuipasscode = ax_element("Enter Passcode");
        sbuipasscode.identifier = Some("SBUIPasscodeEntryField".to_string());
        let passcode_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".to_string()),
                pid: 55,
                bundle_id: Some("com.apple.springboard".to_string()),
            }],
            elements: vec![sbuipasscode],
            element_count: 1,
        };
        assert_eq!(classify_lock_from_ax(&passcode_screen), Some(true));

        let mut coversheet = ax_element("Lock");
        coversheet.identifier = Some("coversheet-main-view".to_string());
        let cs_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![coversheet],
            element_count: 1,
        };
        assert_eq!(classify_lock_from_ax(&cs_screen), Some(true));

        let mut ls_passcode = ax_element("Passcode");
        ls_passcode.identifier = Some("lockscreen-passcode".to_string());
        let ls_passcode_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![ls_passcode],
            element_count: 1,
        };
        assert_eq!(classify_lock_from_ax(&ls_passcode_screen), Some(true));
    }

    #[test]
    fn control_center_never_suppresses_explicit_lock_signals_and_requires_two_distinct_modules() {
        // 1. coversheet-main-view + "Swipe up to unlock" + "Airplane Mode" -> Some(true)
        let mut cs = ax_element("Lock");
        cs.identifier = Some("coversheet-main-view".to_string());
        let cs_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![
                cs,
                ax_element("Swipe up to unlock"),
                ax_element("Airplane Mode"),
            ],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&cs_screen), Some(true));

        // 2. SBUIPasscodeEntryField + "Airplane Mode" -> Some(true)
        let mut sbui = ax_element("Enter Passcode");
        sbui.identifier = Some("SBUIPasscodeEntryField".to_string());
        let sbui_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![sbui, ax_element("Airplane Mode")],
            element_count: 2,
        };
        assert_eq!(classify_lock_from_ax(&sbui_screen), Some(true));

        // 3. Flashlight + Camera + View Notifications + single "Airplane Mode" -> Some(true)
        let notif_screen = ax_screen(&[
            "Flashlight",
            "Camera",
            "View Notifications",
            "Airplane Mode",
        ]);
        assert_eq!(classify_lock_from_ax(&notif_screen), Some(true));

        // 4. Flashlight + Camera + single "Airplane Mode" (no View Notifications) -> Some(true)
        //    because a single CC module label is not enough to classify as Control Center.
        let single_cc_label = ax_screen(&["Flashlight", "Camera", "Airplane Mode"]);
        assert_eq!(classify_lock_from_ax(&single_cc_label), Some(true));

        // 5. Flashlight + Camera + TWO distinct CC module labels -> suppressed (None).
        let two_cc_labels = ax_screen(&["Flashlight", "Camera", "Airplane Mode", "Brightness"]);
        assert_eq!(classify_lock_from_ax(&two_cc_labels), None);

        // 6. Explicit real lock-screen orb identifiers classify as locked even alongside CC labels.
        let mut orb = ax_element("Flashlight");
        orb.identifier = Some("flashlight-orb-button".to_string());
        let orb_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: Vec::new(),
            elements: vec![orb, ax_element("Airplane Mode"), ax_element("Brightness")],
            element_count: 3,
        };
        assert_eq!(classify_lock_from_ax(&orb_screen), Some(true));
    }

    #[test]
    fn lock_heuristics_scope_by_app_pid_and_handle_empty_bundle_id_and_bare_face_id() {
        use crate::ax_tree::AxAppInfo;

        // 1. Real lock-screen fixture + extra background non-SpringBoard app in `screen.apps` -> Some(true).
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests/fixtures");
        let mut init =
            parse_dump(&std::fs::read(dir.join("ax/iphone16pro-lockscreen-initial.bin")).unwrap())
                .unwrap();
        let add = parse_dump(
            &std::fs::read(dir.join("ax/iphone16pro-lockscreen-additional.bin")).unwrap(),
        )
        .unwrap();
        init.absorb(&add);
        let mut real_screen = build_screen(&init, false, false);
        real_screen.apps.push(AxAppInfo {
            name: Some("Safari".to_string()),
            pid: 99999,
            bundle_id: Some("com.apple.mobilesafari".to_string()),
        });
        assert_eq!(classify_lock_from_ax(&real_screen), Some(true));

        // 2. Safari foreground containing webpage text "How to swipe up to unlock your phone"
        //    or identifier "lockscreen-tips" -> NOT Some(true).
        let mut safari_text = ax_element("How to swipe up to unlock your phone");
        safari_text.pid = 200;
        safari_text.app_pid = Some(200);
        let mut safari_banner = ax_element("Tips");
        safari_banner.identifier = Some("lockscreen-tips".to_string());
        safari_banner.pid = 200;
        safari_banner.app_pid = Some(200);
        let safari_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![
                AxAppInfo {
                    name: Some("SpringBoard".to_string()),
                    pid: 55,
                    bundle_id: Some("com.apple.springboard".to_string()),
                },
                AxAppInfo {
                    name: Some("Safari".to_string()),
                    pid: 200,
                    bundle_id: Some("com.apple.mobilesafari".to_string()),
                },
            ],
            elements: vec![safari_text, safari_banner],
            element_count: 2,
        };
        assert_eq!(classify_lock_from_ax(&safari_screen), None);

        // 3. Empty bundle ID is treated as unknown, NOT SpringBoard, so app name "Safari"
        //    still classifies pid=200 as NonSpringBoard.
        assert_eq!(classify_bundle_id(""), PidOwner::Unknown);
        assert_eq!(classify_bundle_id("   "), PidOwner::Unknown);
        assert_eq!(
            classify_bundle_id("com.apple.springboard"),
            PidOwner::SpringBoard
        );
        let mut safari_empty_bundle_el = ax_element("Swipe up to unlock");
        safari_empty_bundle_el.pid = 200;
        safari_empty_bundle_el.app_pid = Some(200);
        let safari_empty_bundle = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Safari".to_string()),
                pid: 200,
                bundle_id: Some(String::new()),
            }],
            elements: vec![safari_empty_bundle_el],
            element_count: 1,
        };
        assert_eq!(classify_lock_from_ax(&safari_empty_bundle), None);

        // 4. Bare "Face ID" label without corroborating lock-screen context -> None.
        assert_eq!(classify_lock_from_ax(&ax_screen(&["Face ID"])), None);
    }

    #[test]
    fn effective_lock_state_fails_fast_on_aod_and_darwin_push_never_password_protected_alone() {
        // PasswordProtected alone -> Unknown (never falsely locked).
        let pp_only = evaluate_effective_lock_state(&EffectiveLockInputs {
            password_protected: Some(true),
            ..Default::default()
        });
        assert_eq!(pp_only.locked, None);

        // AOD InactiveOn + PasswordProtected -> fail-fast AodLocked.
        let aod_locked = evaluate_effective_lock_state(&EffectiveLockInputs {
            password_protected: Some(true),
            aod_state: DisplayAodState::InactiveOn,
            ax_probe: AxProbeSignal::EmptyTree,
            ..Default::default()
        });
        assert_eq!(aod_locked.locked, Some(true));
        assert_eq!(aod_locked.source, "darwin_push_aod");

        // ActiveDimmed -> fail-fast Locked.
        assert_eq!(
            classify_effective_lock_state(&EffectiveLockInputs {
                aod_state: DisplayAodState::ActiveDimmed,
                ..Default::default()
            }),
            EffectiveLockClassification::AodLocked
        );

        // Darwin push lockstate=true -> fail-fast Locked.
        let push_locked = evaluate_effective_lock_state(&EffectiveLockInputs {
            darwin_push: Some(DarwinPushSnapshot {
                springboard_locked: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert_eq!(push_locked.locked, Some(true));
        assert_eq!(push_locked.source, "darwin_push");

        // Darwin push unlocked + Active display -> Unlocked.
        let push_unlocked = evaluate_effective_lock_state(&EffectiveLockInputs {
            password_protected: Some(true),
            darwin_push: Some(DarwinPushSnapshot {
                springboard_locked: Some(false),
                screen_blanked: Some(false),
                aod_state: DisplayAodState::Active,
                ..Default::default()
            }),
            ..Default::default()
        });
        assert_eq!(push_unlocked.locked, Some(false));
        assert_eq!(push_unlocked.source, "darwin_push");
    }

    #[test]
    fn summarize_lockstate_error_truncates_multibyte_utf8_without_panicking() {
        // Each Korean syllable is 3 UTF-8 bytes; choose a string where byte 240
        // lands inside a multi-byte character.
        let korean = format!("a{}", "잠금상태확인실패 ".repeat(20));
        assert!(korean.len() > 240);
        assert!(!korean.is_char_boundary(240));

        let res = fallback_on_lockstate_error(&korean, None);
        assert_eq!(res.locked, None);
        let warning = res.warning.expect("warning must be present");
        assert!(warning.contains("..."));
    }

    #[test]
    fn non_interactive_aod_never_overridden_by_stale_ax_available_unlocked() {
        for aod in [
            DisplayAodState::ActiveDimmed,
            DisplayAodState::InactiveOn,
            DisplayAodState::Off,
        ] {
            let inputs = EffectiveLockInputs {
                aod_state: aod,
                ax_probe: AxProbeSignal::AvailableUnlocked,
                password_protected: Some(true),
                ..Default::default()
            };
            let cls = classify_effective_lock_state(&inputs);
            assert_eq!(
                cls,
                EffectiveLockClassification::AodLocked,
                "{aod:?} + AvailableUnlocked must stay AodLocked"
            );
            assert!(
                !cls.input_safe(),
                "{aod:?} + AvailableUnlocked must not be input_safe"
            );
            assert!(cls.should_fail_fast_locked());

            let res = evaluate_effective_lock_state(&inputs);
            assert_eq!(res.locked, Some(true));
            assert_eq!(res.source, "darwin_push_aod");
            let warning = res.warning.as_deref().expect("AOD warning must be present");
            assert!(
                warning.contains("non-interactive AOD takes precedence over stale AX probe"),
                "expected stale AX precedence note, got: {warning}"
            );
        }

        // Lit/active display + AvailableUnlocked + PasswordProtected=true MUST remain Unlocked
        // (zero false positives on unlocked devices with passcodes configured).
        let lit_inputs = EffectiveLockInputs {
            aod_state: DisplayAodState::Active,
            ax_probe: AxProbeSignal::AvailableUnlocked,
            password_protected: Some(true),
            ..Default::default()
        };
        let lit_cls = classify_effective_lock_state(&lit_inputs);
        assert_eq!(lit_cls, EffectiveLockClassification::Unlocked);
        assert!(lit_cls.input_safe());
        assert!(!lit_cls.should_fail_fast_locked());

        let lit_res = evaluate_effective_lock_state(&lit_inputs);
        assert_eq!(lit_res.locked, Some(false));
        assert_eq!(lit_res.source, "ax_probe");
        assert!(lit_res.warning.is_none());
    }
}
