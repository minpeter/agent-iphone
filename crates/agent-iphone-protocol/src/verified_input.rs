//! Verified input observation (`InputObservation`), HID cold-start RTP warmup policy,
//! and gesture `geometry_generation` fencing (`PUB-UX-08`, `PUB-UX-09`, `PUB-UX-10`).

use std::collections::BTreeSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use crate::ax_tree::{AxElement, AxRect, AxScreen};
use crate::error::{ProtocolError, ProtocolResult};

/// Canonical UniversalHID virtual keyboard surface name (`mainKeyboard`).
pub const MAIN_KEYBOARD_SURFACE_NAME: &str = "mainKeyboard";

/// SF Symbol identifier used by the iOS 26/27 Edit Menu Paste action.
pub const EDIT_MENU_PASTE_SF_SYMBOL: &str = "document.on.clipboard";

/// Maximum wait for the first video RTP datagram after DisplayService HID auth activation.
pub const DEFAULT_HID_FIRST_RTP_TIMEOUT: Duration = Duration::from_millis(400);

/// Conservative `backboardd` settle duration after the first RTP datagram arrives.
pub const DEFAULT_HID_POST_RTP_SETTLE: Duration = Duration::from_millis(350);

/// Fallback settle duration when no video RTP arrives (e.g. audio-only or slower devices).
pub const SLOW_DEVICE_FALLBACK_SETTLE: Duration = Duration::from_millis(500);

/// Settle delay after attaching `mainKeyboard` before sending `Cmd+V`.
pub const KEYBOARD_ATTACH_SETTLE_DELAY: Duration = Duration::from_millis(320);

/// Recommended post-`Cmd+V` settle delay verified on live iOS 27.2.1+.
pub const RECOMMENDED_PASTE_SETTLE_DELAY: Duration = Duration::from_millis(250);

/// Minimum inter-touch spacing so rapid consecutive taps are not coalesced.
pub const TOUCH_GAP_DELAY: Duration = Duration::from_millis(150);

/// Reliable default touch dwell duration for single taps on iOS 27 Liquid Glass UI.
///
/// Shorter dwells (e.g. `50ms` in upstream `idevice::UniversalHidServiceClient::tap`)
/// can be silently dropped on iOS 27 Glass controls such as Clock's Stopwatch tab and Start button.
pub const DEFAULT_TAP_HOLD: Duration = Duration::from_millis(100);

/// Default single-tap hold duration in seconds (`0.1s` = `100ms`).
pub const DEFAULT_TAP_HOLD_SECS: f64 = 0.1;

/// Default per-tap dwell for double-tap gestures (`60ms`) so neither tap is dropped.
pub const DEFAULT_DOUBLE_TAP_HOLD: Duration = Duration::from_millis(60);

/// Minimum allowed explicit tap hold duration in seconds.
pub const MIN_TAP_HOLD_SECS: f64 = 0.01;

/// Maximum allowed explicit tap/long-press hold duration in seconds.
pub const MAX_TAP_HOLD_SECS: f64 = 15.0;

/// Resolve and clamp an optional tap hold duration (defaults to [`DEFAULT_TAP_HOLD_SECS`]).
pub fn sanitize_tap_hold_secs(hold: Option<f64>) -> f64 {
    match hold {
        Some(v) if v.is_finite() && v > 0.0 => v.clamp(MIN_TAP_HOLD_SECS, MAX_TAP_HOLD_SECS),
        _ => DEFAULT_TAP_HOLD_SECS,
    }
}

/// Minimum settle delay after releasing a touchscreen tap before closing/switching HID.
pub const TOUCH_POST_RELEASE_SETTLE: Duration = Duration::from_millis(50);

/// Settle delay after releasing touch contacts before switching surfaces.
pub const TOUCH_RELEASE_SETTLE_DELAY: Duration = Duration::from_millis(300);

/// Default bounded timeout for post-input AX readback verification (covers Wi-Fi 2-pass AX ~1.6-2.5s).
pub const DEFAULT_INPUT_READBACK_TIMEOUT: Duration = Duration::from_millis(3_500);

/// Cold-start HID warmup & settle policy gating the first synthetic input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HidWarmupPolicy {
    pub first_rtp_timeout: Duration,
    pub post_rtp_settle: Duration,
    pub fallback_settle: Duration,
    pub keyboard_attach_settle: Duration,
    pub touch_gap: Duration,
    pub release_settle: Duration,
}

impl Default for HidWarmupPolicy {
    fn default() -> Self {
        Self {
            first_rtp_timeout: DEFAULT_HID_FIRST_RTP_TIMEOUT,
            post_rtp_settle: DEFAULT_HID_POST_RTP_SETTLE,
            fallback_settle: SLOW_DEVICE_FALLBACK_SETTLE,
            keyboard_attach_settle: KEYBOARD_ATTACH_SETTLE_DELAY,
            touch_gap: TOUCH_GAP_DELAY,
            release_settle: TOUCH_RELEASE_SETTLE_DELAY,
        }
    }
}

impl HidWarmupPolicy {
    pub const fn conservative_older_device() -> Self {
        Self {
            first_rtp_timeout: Duration::from_millis(500),
            post_rtp_settle: Duration::from_millis(450),
            fallback_settle: Duration::from_millis(550),
            keyboard_attach_settle: Duration::from_millis(400),
            touch_gap: Duration::from_millis(180),
            release_settle: Duration::from_millis(350),
        }
    }

    pub const fn instant_for_tests() -> Self {
        Self {
            first_rtp_timeout: Duration::ZERO,
            post_rtp_settle: Duration::ZERO,
            fallback_settle: Duration::ZERO,
            keyboard_attach_settle: Duration::ZERO,
            touch_gap: Duration::ZERO,
            release_settle: Duration::ZERO,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HidWarmupSource {
    FirstRtpPacket,
    FallbackSettleTimer,
    AlreadyWarm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HidWarmupReceipt {
    pub first_rtp_received: bool,
    pub waited_rtp_ms: u64,
    pub settle_applied_ms: u64,
    pub source: HidWarmupSource,
}

/// Awaits the first video RTP packet (bounded by `policy.first_rtp_timeout`) followed by
/// `policy.post_rtp_settle`, or falls back to `policy.fallback_settle` when no RTP arrives.
pub async fn wait_for_hid_warmup(
    first_rtp_rx: Option<oneshot::Receiver<()>>,
    policy: HidWarmupPolicy,
) -> HidWarmupReceipt {
    let rtp_start = tokio::time::Instant::now();
    let first_rtp_received = match first_rtp_rx {
        Some(rx) => {
            let limit = if policy.first_rtp_timeout.is_zero() {
                Duration::from_millis(1)
            } else {
                policy.first_rtp_timeout
            };
            matches!(tokio::time::timeout(limit, rx).await, Ok(Ok(())))
        }
        None => false,
    };
    let waited_rtp_ms = rtp_start.elapsed().as_millis() as u64;
    let (settle, source) = if first_rtp_received {
        (policy.post_rtp_settle, HidWarmupSource::FirstRtpPacket)
    } else {
        (policy.fallback_settle, HidWarmupSource::FallbackSettleTimer)
    };
    if !settle.is_zero() {
        tokio::time::sleep(settle).await;
    }
    HidWarmupReceipt {
        first_rtp_received,
        waited_rtp_ms,
        settle_applied_ms: settle.as_millis() as u64,
        source,
    }
}

/// Tracks display `geometry_generation` and active touch `contact_id`s so orientation/display
/// changes refuse stale moves and cancel every original contact ID cleanly.
#[derive(Debug, Default, Clone)]
pub struct GestureGeometryFence {
    generation: u64,
    active_contacts: BTreeSet<u8>,
}

impl GestureGeometryFence {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn record_touch_down(&mut self, contact_id: u8) {
        self.active_contacts.insert(contact_id);
    }

    pub fn record_touch_up(&mut self, contact_id: u8) {
        self.active_contacts.remove(&contact_id);
    }

    pub fn check_generation(&self, expected_generation: u64) -> ProtocolResult<()> {
        if self.generation != expected_generation {
            return Err(ProtocolError::InvalidArgument(format!(
                "display_changed: geometry generation changed from {expected_generation} to {}",
                self.generation
            )));
        }
        Ok(())
    }

    /// Advances geometry generation and returns all active `contact_id`s that MUST be cancelled.
    pub fn on_geometry_changed(&mut self) -> Vec<u8> {
        self.generation = self.generation.saturating_add(1);
        let to_cancel: Vec<u8> = self.active_contacts.iter().copied().collect();
        self.active_contacts.clear();
        to_cancel
    }

    /// Validate that `expected_generation` is still current and record `contact_id` down.
    pub fn validate_and_track_gesture(
        &mut self,
        expected_generation: u64,
        contact_id: u8,
    ) -> ProtocolResult<()> {
        self.check_generation(expected_generation)?;
        self.record_touch_down(contact_id);
        Ok(())
    }

    /// Returns active touch contact IDs currently tracked by this fence.
    pub fn active_contacts(&self) -> Vec<u8> {
        self.active_contacts.iter().copied().collect()
    }
}

/// Verify that UniversalHID's virtual keyboard surface (`mainKeyboard`) is attached
/// before dispatching `Cmd+V` or key events.
pub fn verify_main_keyboard_attached(attached_surfaces: &[String]) -> ProtocolResult<()> {
    if attached_surfaces
        .iter()
        .any(|s| s == MAIN_KEYBOARD_SURFACE_NAME)
    {
        Ok(())
    } else {
        Err(ProtocolError::InvalidArgument(format!(
            "UniversalHID surface `{MAIN_KEYBOARD_SURFACE_NAME}` is not attached (attached: {attached_surfaces:?}); attach before sending keyboard events",
        )))
    }
}

/// Detected iOS 26/27 "Allow Paste" permission alert dialog on screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PastePopupDetection {
    /// Element handle ID of the "Allow Paste" button to tap.
    pub allow_button_id: String,
    /// Optional center `(x, y)` in screen points for tapping "Allow Paste".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tap_point: Option<(f64, f64)>,
    /// Matched button label.
    pub label: String,
}

/// Detected iOS 26/27 Edit Menu Paste action (including `document.on.clipboard` SF Symbol).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditMenuPasteTarget {
    pub element_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tap_point: Option<(f64, f64)>,
    pub matched_by: String,
}

fn rect_center(rect: Option<AxRect>) -> Option<(f64, f64)> {
    rect.filter(|r| r.w > 0.0 && r.h > 0.0)
        .map(|r| (r.x + r.w / 2.0, r.y + r.h / 2.0))
}

fn is_allow_paste_label(label: &str) -> bool {
    let trimmed = label.trim();
    let lower = trimmed.to_ascii_lowercase();
    lower == "allow paste"
        || lower == "allow"
        || trimmed == "붙여넣기 허용"
        || trimmed == "ペーストを許可"
        || trimmed == "允许粘贴"
}

fn is_paste_popup_context(el: &AxElement) -> bool {
    for text in [
        el.label.as_deref(),
        el.identifier.as_deref(),
        el.value.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let lower = text.to_ascii_lowercase();
        if lower.contains("would like to paste from")
            || lower.contains("don't allow paste")
            || lower.contains("allow paste")
            || text.contains("붙여넣기 허용")
            || text.contains("붙여넣기를 허용")
            || text.contains("ペーストを許可")
        {
            return true;
        }
    }
    false
}

/// Semantic button classification inside a detected iOS modal alert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertButtonKind {
    Cancel,
    Accept,
    Destructive,
    Other,
}

/// One actionable button inside a detected iOS alert dialog.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlertButtonInfo {
    pub id: String,
    pub label: String,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_pt: Option<(f64, f64)>,
    pub kind: AlertButtonKind,
}

/// Structured summary of an active iOS system modal alert or blocking notification banner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveAlertInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub buttons: Vec<AlertButtonInfo>,
    pub is_system_alert: bool,
    pub banner_present: bool,
}

fn classify_alert_button_kind(label: &str) -> AlertButtonKind {
    let trimmed = label.trim();
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "cancel"
            | "close"
            | "dismiss"
            | "not now"
            | "later"
            | "don't allow"
            | "dont allow"
            | "disallow"
            | "no"
            | "no thanks"
            | "skip"
            | "decline"
            | "don't trust"
            | "dont trust"
    ) || matches!(
        trimmed,
        "취소"
            | "닫기"
            | "나중에"
            | "허용 안 함"
            | "허용하지 않음"
            | "신뢰하지 않음"
            | "신뢰 안 함"
            | "지금 안 함"
            | "거부"
            | "아니요"
            | "건너뛰기"
            | "キャンセル"
            | "閉じる"
            | "許可しない"
            | "信頼しない"
            | "あとで"
            | "取消"
            | "不允许"
            | "不信任"
            | "以后"
    ) {
        return AlertButtonKind::Cancel;
    }
    if matches!(
        lower.as_str(),
        "delete" | "erase" | "remove" | "reset" | "uninstall" | "pay" | "purchase" | "buy"
    ) || lower.contains("delete ")
        || lower.contains("erase ")
        || matches!(
            trimmed,
            "삭제" | "지우기" | "제거" | "초기화" | "결제" | "구매"
        )
    {
        return AlertButtonKind::Destructive;
    }
    if matches!(
        lower.as_str(),
        "ok" | "allow"
            | "allow paste"
            | "allow once"
            | "allow while using app"
            | "continue"
            | "done"
            | "got it"
            | "yes"
            | "confirm"
            | "trust"
            | "open"
            | "try again"
            | "try face id again"
            | "use passcode"
    ) || matches!(
        trimmed,
        "확인"
            | "허용"
            | "붙여넣기 허용"
            | "한 번 허용"
            | "앱을 사용하는 동안 허용"
            | "계속"
            | "완료"
            | "예"
            | "신뢰"
            | "열기"
            | "다시 시도"
            | "Face ID 다시 시도"
            | "암호 입력"
            | "許可"
            | "ペーストを許可"
            | "好"
            | "允许"
            | "确定"
    ) {
        return AlertButtonKind::Accept;
    }
    AlertButtonKind::Other
}

fn is_springboard_app(app: &crate::ax_tree::AxAppInfo) -> bool {
    app.bundle_id
        .as_deref()
        .is_some_and(|b| b.eq_ignore_ascii_case("com.apple.springboard"))
        || app
            .name
            .as_deref()
            .is_some_and(|n| n.eq_ignore_ascii_case("SpringBoard"))
}

/// Detect an active iOS modal alert (SpringBoard system dialog or foreground app alert)
/// or an intrusive top notification banner in an [`AxScreen`].
///
/// Returns `None` on normal app screens to avoid false positives.
pub fn detect_active_alert(screen: &AxScreen) -> Option<ActiveAlertInfo> {
    let springboard_pids: std::collections::HashSet<i64> = screen
        .apps
        .iter()
        .filter(|a| is_springboard_app(a))
        .map(|a| a.pid)
        .collect();
    let has_foreground_non_sb_app = screen.apps.iter().any(|a| !is_springboard_app(a));

    let banner_present = screen.elements.iter().any(|el| {
        if !el.on_screen {
            return false;
        }
        let id_is_banner = el.identifier.as_deref().is_some_and(|id| {
            let l = id.to_ascii_lowercase();
            l.contains("notificationshortlook")
                || l.contains("notification_banner")
                || l.contains("ncnotification")
        });
        let top_banner_frame = el
            .frame
            .is_some_and(|f| f.y < 140.0 && f.w > 220.0 && f.h > 44.0);
        id_is_banner
            || (has_foreground_non_sb_app
                && springboard_pids.contains(&el.owner_pid())
                && top_banner_frame
                && el.role == "button"
                && el.label.as_deref().is_some_and(|l| l.chars().count() >= 12))
    });

    // 1. Collect explicit `alert` container elements (and their descendants) if present.
    let alert_container_ids: std::collections::HashSet<&str> = screen
        .elements
        .iter()
        .filter(|el| {
            el.on_screen
                && (el.role.eq_ignore_ascii_case("alert")
                    || el.identifier.as_deref().is_some_and(|id| {
                        let l = id.to_ascii_lowercase();
                        l.contains("uialertcontroller") || l.contains("sbcfusernotification")
                    }))
        })
        .map(|el| el.id.as_str())
        .collect();

    let mut is_system_alert = false;
    let mut alert_elements: Vec<&AxElement> = Vec::new();

    if !alert_container_ids.is_empty() {
        let mut by_id = std::collections::HashMap::new();
        for el in &screen.elements {
            by_id.insert(el.id.as_str(), el);
        }
        for el in &screen.elements {
            if !el.on_screen {
                continue;
            }
            let mut cur = Some(el);
            let mut in_alert = false;
            for _ in 0..16 {
                let Some(node) = cur else { break };
                if alert_container_ids.contains(node.id.as_str()) {
                    in_alert = true;
                    break;
                }
                cur = node
                    .parent
                    .as_deref()
                    .and_then(|pid| by_id.get(pid).copied());
            }
            if in_alert {
                if springboard_pids.contains(&el.owner_pid()) {
                    is_system_alert = true;
                }
                alert_elements.push(el);
            }
        }
    } else if has_foreground_non_sb_app && !springboard_pids.is_empty() {
        // 2. SpringBoard overlay modal while another app is foreground (e.g. iMessage/Paste/TCC alert).
        let sb_overlay: Vec<&AxElement> = screen
            .elements
            .iter()
            .filter(|el| {
                el.on_screen
                    && springboard_pids.contains(&el.owner_pid())
                    && el.role != "application"
                    && el.frame.is_none_or(|f| f.y >= 90.0)
            })
            .collect();
        let has_sb_alert_button = sb_overlay.iter().any(|el| {
            el.enabled
                && el.role == "button"
                && el.label.as_deref().is_some_and(|lbl| {
                    matches!(
                        classify_alert_button_kind(lbl),
                        AlertButtonKind::Cancel | AlertButtonKind::Accept
                    )
                })
        });
        let has_sb_text = sb_overlay.iter().any(|el| {
            matches!(
                el.role.as_str(),
                "static_text" | "text" | "heading" | "other"
            ) && el.label.as_deref().is_some_and(|s| !s.trim().is_empty())
        });
        if has_sb_alert_button && has_sb_text {
            is_system_alert = true;
            alert_elements = sb_overlay;
        }
    } else if !has_foreground_non_sb_app && !springboard_pids.is_empty() {
        // 3. SpringBoard-only system modal (e.g. "Trust This Computer?" / "이 컴퓨터를 신뢰하겠습니까?",
        // Face ID "Face Not Recognized" / "얼굴이 인식되지 않음", CFUserNotification) where iOS
        // reports only `com.apple.springboard` in `screen.apps` and flattens the dialog without
        // an explicit `role == "alert"` container. Guard strictly against Home Screen and Lock Screen.
        let is_lock_screen = crate::lockstate::classify_lock_from_ax(screen) == Some(true);
        let is_home_screen = screen.elements.iter().any(|el| {
            el.identifier.as_deref().is_some_and(|id| {
                let l = id.to_ascii_lowercase();
                l.contains("homescreen")
                    || l.contains("home_screen")
                    || l.contains("dock")
                    || l.contains("iconlist")
                    || l.contains("pagecontrol")
                    || l.contains("spotlight")
            }) || el
                .label
                .as_deref()
                .is_some_and(|lbl| matches!(lbl.trim(), "Dock" | "Spotlight"))
        });
        if !is_lock_screen && !is_home_screen {
            let sb_modal: Vec<&AxElement> = screen
                .elements
                .iter()
                .filter(|el| {
                    el.on_screen
                        && springboard_pids.contains(&el.owner_pid())
                        && el.role != "application"
                        && el.frame.is_none_or(|f| f.y >= 90.0)
                })
                .collect();
            let button_count = sb_modal
                .iter()
                .filter(|el| el.enabled && el.role == "button")
                .count();
            let has_sb_alert_button = sb_modal.iter().any(|el| {
                el.enabled
                    && el.role == "button"
                    && el.label.as_deref().is_some_and(|lbl| {
                        matches!(
                            classify_alert_button_kind(lbl),
                            AlertButtonKind::Cancel | AlertButtonKind::Accept
                        )
                    })
            });
            let has_sb_text = sb_modal.iter().any(|el| {
                matches!(
                    el.role.as_str(),
                    "static_text" | "text" | "heading" | "other"
                ) && el.label.as_deref().is_some_and(|s| !s.trim().is_empty())
            });
            if button_count > 0 && button_count <= 6 && has_sb_alert_button && has_sb_text {
                is_system_alert = true;
                alert_elements = sb_modal;
            }
        }
    }

    let mut buttons: Vec<AlertButtonInfo> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for el in &alert_elements {
        let Some(lbl) = el.label.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        if el.enabled && el.role == "button" {
            if !buttons.iter().any(|b| b.label == lbl) {
                buttons.push(AlertButtonInfo {
                    id: el.id.clone(),
                    label: lbl.to_owned(),
                    role: el.role.clone(),
                    center_pt: rect_center(el.frame),
                    kind: classify_alert_button_kind(lbl),
                });
            }
        } else if matches!(
            el.role.as_str(),
            "static_text" | "text" | "heading" | "alert" | "other"
        ) && !texts.iter().any(|t| t == lbl)
        {
            texts.push(lbl.to_owned());
        }
    }

    if buttons.is_empty() && !banner_present {
        return None;
    }

    let title = texts.first().cloned();
    let message = if texts.len() > 1 {
        Some(texts[1..].join("\n"))
    } else {
        None
    };

    Some(ActiveAlertInfo {
        title,
        message,
        buttons,
        is_system_alert,
        banner_present,
    })
}

/// Detect an iOS 26/27 "Allow Paste" system permission popup in an [`AxScreen`].
pub fn detect_allow_paste_popup(screen: &AxScreen) -> Option<PastePopupDetection> {
    let has_popup_context = screen.elements.iter().any(is_paste_popup_context);
    if !has_popup_context {
        return None;
    }
    for el in &screen.elements {
        if !el.enabled {
            continue;
        }
        let Some(label) = el.label.as_deref() else {
            continue;
        };
        if is_allow_paste_label(label) {
            return Some(PastePopupDetection {
                allow_button_id: el.id.clone(),
                tap_point: rect_center(el.frame),
                label: label.to_owned(),
            });
        }
    }
    None
}

/// Locate the iOS 26/27 Edit Menu Paste button, including SF Symbol (`document.on.clipboard`)
/// fallback when the callout bar renders an icon-only paste button.
pub fn find_edit_menu_paste_target(screen: &AxScreen) -> Option<EditMenuPasteTarget> {
    for el in &screen.elements {
        if !el.enabled {
            continue;
        }
        if let Some(id) = el.identifier.as_deref() {
            let lower = id.to_ascii_lowercase();
            if lower.contains(EDIT_MENU_PASTE_SF_SYMBOL) || lower.contains("doc.on.clipboard") {
                return Some(EditMenuPasteTarget {
                    element_id: el.id.clone(),
                    tap_point: rect_center(el.frame),
                    matched_by: format!("sf_symbol:{id}"),
                });
            }
        }
        if let Some(label) = el.label.as_deref() {
            let trimmed = label.trim();
            let lower = trimmed.to_ascii_lowercase();
            if lower == "paste"
                || trimmed == "붙여넣기"
                || trimmed == "ペースト"
                || trimmed == "粘贴"
                || lower == EDIT_MENU_PASTE_SF_SYMBOL
            {
                return Some(EditMenuPasteTarget {
                    element_id: el.id.clone(),
                    tap_point: rect_center(el.frame),
                    matched_by: format!("label:{trimmed}"),
                });
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputWarningCode {
    ValueUnchanged,
    SameValueReentry,
    ReadbackUnavailable,
    ClipboardRestoreFailed,
    SubmitDeferredOnWarning,
    GeometryChangedDuringGesture,
    PasteNotVerified,
    PastePopupDetected,
    EditMenuFallbackUsed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputWarning {
    pub code: InputWarningCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl InputWarning {
    pub fn new(code: InputWarningCode, message: impl Into<String>, hint: Option<String>) -> Self {
        Self {
            code,
            message: message.into(),
            hint,
        }
    }

    pub const fn blocks_submit(&self) -> bool {
        matches!(
            self.code,
            InputWarningCode::ValueUnchanged
                | InputWarningCode::ReadbackUnavailable
                | InputWarningCode::GeometryChangedDuringGesture
                | InputWarningCode::PasteNotVerified
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputOutcome {
    Confirmed,
    Unverified,
    Unknown,
    Refused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifiedFillOptions {
    pub submit: bool,
    pub defer_submit_on_warning: bool,
    pub paste_settle_delay: Duration,
    pub readback_timeout: Duration,
    pub is_secret: bool,
}

impl Default for VerifiedFillOptions {
    fn default() -> Self {
        Self {
            submit: false,
            defer_submit_on_warning: true,
            paste_settle_delay: RECOMMENDED_PASTE_SETTLE_DELAY,
            readback_timeout: DEFAULT_INPUT_READBACK_TIMEOUT,
            is_secret: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputObservation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    pub value_changed: Option<bool>,
    pub screen_changed: Option<bool>,
    pub submit_requested: bool,
    pub submit_sent: Option<bool>,
    pub clipboard_restored: bool,
    pub clipboard_scrubbed: bool,
    pub inputs_sent: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<InputWarning>,
    pub outcome: InputOutcome,
}

impl InputObservation {
    pub fn has_blocking_warning(&self) -> bool {
        self.warnings.iter().any(InputWarning::blocks_submit)
    }

    pub fn has_warning(&self, code: InputWarningCode) -> bool {
        self.warnings.iter().any(|w| w.code == code)
    }
}

/// Maximum UTF-16 code units sent in a single HID text chunk before splitting.
pub const MAX_HID_UTF16_CHUNK_UNITS: usize = 32;

/// Split `text` into UTF-8 slices whose UTF-16 length does not exceed `max_units`,
/// never splitting a surrogate-pair scalar (`char::len_utf16() == 2`) across a boundary.
pub fn split_utf16_chunks(text: &str, max_units: usize) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut chunk_start = 0usize;
    let mut chunk_units = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        let ch_units = ch.len_utf16();
        if chunk_units > 0 && chunk_units + ch_units > max_units {
            chunks.push(&text[chunk_start..byte_idx]);
            chunk_start = byte_idx;
            chunk_units = ch_units;
        } else {
            chunk_units += ch_units;
        }
    }
    if chunk_start < text.len() {
        chunks.push(&text[chunk_start..]);
    }
    chunks
}

fn is_password_mask_glyph(ch: char) -> bool {
    matches!(ch, '•' | '●' | '*' | '·' | '∙' | '◦')
}

/// Returns `true` when `after` is a uniform password mask (`•●*·∙◦`) — allowing iOS
/// `UITextField` transient last-character reveal — whose character count matches `expected_len`.
fn is_uniform_secure_mask(after: &str, expected_len: usize, expected_last: Option<char>) -> bool {
    if expected_len == 0 {
        return after.is_empty();
    }
    let chars: Vec<char> = after.chars().collect();
    if chars.len() != expected_len {
        return false;
    }
    if chars.len() == 1 {
        return is_password_mask_glyph(chars[0])
            || expected_last.is_some_and(|last| chars[0] == last);
    }
    let mask = chars[0];
    if !is_password_mask_glyph(mask) {
        return false;
    }
    let prefix_uniform = chars[..chars.len() - 1].iter().all(|&c| c == mask);
    if !prefix_uniform {
        return false;
    }
    let last = chars[chars.len() - 1];
    last == mask || expected_last.is_some_and(|expected| last == expected)
}

pub fn normalize_formatted_value(raw: &str) -> String {
    raw.chars()
        .filter(|ch| {
            !ch.is_whitespace() && !matches!(ch, ',' | '₩' | '$' | '€' | '£' | '¥' | '-' | '_')
        })
        .collect()
}

pub fn evaluate_value_change(
    before: Option<&str>,
    after: Option<&str>,
    target: &str,
    is_secure: bool,
) -> (Option<bool>, Option<InputWarning>) {
    if is_secure {
        let Some(after_val) = after else {
            return (None, None);
        };
        let target_len = target.chars().count();
        let target_last = target.chars().last();
        let after_len = after_val.chars().count();
        let exact_mask_match =
            is_uniform_secure_mask(after_val, target_len, target_last) || after_val == target;

        return match before {
            Some(before_val) => {
                let before_len = before_val.chars().count();
                let appended_mask_match = before_len > 0
                    && target_len > 0
                    && is_uniform_secure_mask(after_val, before_len + target_len, target_last);
                if before_len != after_len {
                    if exact_mask_match || appended_mask_match || target.is_empty() {
                        (Some(true), None)
                    } else {
                        (
                            Some(true),
                            Some(InputWarning::new(
                                InputWarningCode::PasteNotVerified,
                                "secure field length changed, but does not match expected masked character count",
                                Some("verify the password field before submitting".to_owned()),
                            )),
                        )
                    }
                } else if before_val == after_val {
                    if !target.is_empty() && after_len != target_len {
                        (
                            Some(false),
                            Some(InputWarning::new(
                                InputWarningCode::ValueUnchanged,
                                "secure field value remained unchanged with mismatched length",
                                Some("verify field focus or secure input behavior".to_owned()),
                            )),
                        )
                    } else {
                        // Same-length masked value (e.g. overwriting 4 dots with 4 dots):
                        // cannot distinguish unchanged from replaced without plaintext.
                        (None, None)
                    }
                } else if exact_mask_match {
                    (Some(true), None)
                } else {
                    (None, None)
                }
            }
            None => {
                if !target.is_empty() && exact_mask_match {
                    (Some(true), None)
                } else if !target.is_empty() && after_val.is_empty() {
                    (
                        Some(false),
                        Some(InputWarning::new(
                            InputWarningCode::PasteNotVerified,
                            "secure field remained empty after input",
                            Some("verify field focus before submitting".to_owned()),
                        )),
                    )
                } else {
                    (None, None)
                }
            }
        };
    }

    let Some(after_val) = after else {
        return (
            None,
            Some(InputWarning::new(
                InputWarningCode::ReadbackUnavailable,
                "post-input element value could not be read back from AX",
                Some("verify the target screen before retrying or submitting".to_owned()),
            )),
        );
    };

    let target_norm = normalize_formatted_value(target);
    let after_norm = normalize_formatted_value(after_val);
    let matches_target = after_val == target
        || (!target_norm.is_empty() && after_norm == target_norm)
        || (!target.is_empty() && after_val.contains(target));

    match before {
        Some(before_val) if before_val == after_val => {
            if matches_target {
                (
                    Some(false),
                    Some(InputWarning::new(
                        InputWarningCode::SameValueReentry,
                        "target field already contained the requested value before input",
                        None,
                    )),
                )
            } else {
                (
                    Some(false),
                    Some(InputWarning::new(
                        InputWarningCode::ValueUnchanged,
                        "target element value did not change after paste",
                        Some(
                            "verify field focus or app paste behavior (do not assume Paste from Other Apps=Deny without checking)"
                                .to_owned(),
                        ),
                    )),
                )
            }
        }
        Some(_) => {
            if matches_target || target.is_empty() {
                (Some(true), None)
            } else {
                (
                    Some(true),
                    Some(InputWarning::new(
                        InputWarningCode::PasteNotVerified,
                        "target element value changed after input, but does not match requested text",
                        Some("inspect the field value before submitting".to_owned()),
                    )),
                )
            }
        }
        None => {
            if matches_target {
                (Some(true), None)
            } else {
                (
                    None,
                    Some(InputWarning::new(
                        InputWarningCode::PasteNotVerified,
                        "pre-input value was unavailable and post-input value did not match requested text",
                        Some("inspect the field value before submitting".to_owned()),
                    )),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn warmup_handles_first_rtp_and_timeout_fallback() {
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            let _ = tx.send(());
        });
        let r = wait_for_hid_warmup(
            Some(rx),
            HidWarmupPolicy {
                first_rtp_timeout: Duration::from_millis(100),
                post_rtp_settle: Duration::from_millis(5),
                ..HidWarmupPolicy::instant_for_tests()
            },
        )
        .await;
        assert!(r.first_rtp_received);
        assert_eq!(r.source, HidWarmupSource::FirstRtpPacket);

        let (_hold, rx2) = oneshot::channel::<()>();
        let r2 = wait_for_hid_warmup(
            Some(rx2),
            HidWarmupPolicy {
                first_rtp_timeout: Duration::from_millis(15),
                fallback_settle: Duration::from_millis(10),
                ..HidWarmupPolicy::instant_for_tests()
            },
        )
        .await;
        assert!(!r2.first_rtp_received);
        assert_eq!(r2.source, HidWarmupSource::FallbackSettleTimer);

        // Audio-only gate passes None so it settles directly without burning first_rtp_timeout.
        let r3 = wait_for_hid_warmup(
            None,
            HidWarmupPolicy {
                first_rtp_timeout: Duration::from_secs(5),
                fallback_settle: Duration::from_millis(10),
                ..HidWarmupPolicy::instant_for_tests()
            },
        )
        .await;
        assert!(!r3.first_rtp_received);
        assert_eq!(r3.source, HidWarmupSource::FallbackSettleTimer);
        assert!(r3.waited_rtp_ms < 50);
        assert_eq!(r3.settle_applied_ms, 10);
    }

    #[test]
    fn value_change_and_geometry_fence_cover_all_edge_cases() {
        assert_eq!(
            evaluate_value_change(Some(""), Some("₩30,000"), "30000", false),
            (Some(true), None)
        );
        let (c_same, w_same) =
            evaluate_value_change(Some("안녕하세요"), Some("안녕하세요"), "안녕하세요", false);
        assert_eq!(c_same, Some(false));
        assert_eq!(w_same.unwrap().code, InputWarningCode::SameValueReentry);

        let (c_denied, w_denied) = evaluate_value_change(Some(""), Some(""), "hello", false);
        assert_eq!(c_denied, Some(false));
        assert!(w_denied.unwrap().blocks_submit());

        let mut fence = GestureGeometryFence::new();
        let g0 = fence.generation();
        fence.record_touch_down(3);
        let cancelled = fence.on_geometry_changed();
        assert_eq!(cancelled, vec![3]);
        assert!(fence.check_generation(g0).is_err());
    }

    #[test]
    fn tap_hold_defaults_and_clamps_cleanly() {
        assert!((sanitize_tap_hold_secs(None) - DEFAULT_TAP_HOLD_SECS).abs() < 1e-9);
        assert!((DEFAULT_TAP_HOLD_SECS - 0.1).abs() < 1e-9);
        assert_eq!(DEFAULT_TAP_HOLD, Duration::from_millis(100));
        assert!((sanitize_tap_hold_secs(Some(0.25)) - 0.25).abs() < 1e-9);
        assert!((sanitize_tap_hold_secs(Some(0.001)) - MIN_TAP_HOLD_SECS).abs() < 1e-9);
        assert!((sanitize_tap_hold_secs(Some(99.0)) - MAX_TAP_HOLD_SECS).abs() < 1e-9);
        assert!((sanitize_tap_hold_secs(Some(-1.0)) - DEFAULT_TAP_HOLD_SECS).abs() < 1e-9);
        assert!((sanitize_tap_hold_secs(Some(f64::NAN)) - DEFAULT_TAP_HOLD_SECS).abs() < 1e-9);
    }

    #[test]
    fn detects_allow_paste_popup_edit_menu_sf_symbol_and_main_keyboard() {
        assert!(verify_main_keyboard_attached(&["mainKeyboard".into()]).is_ok());
        assert!(verify_main_keyboard_attached(&["touchscreen".into()]).is_err());

        let popup_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![
                AxElement {
                    id: "e1".into(),
                    role: "text".into(),
                    label: Some("Notes would like to paste from Safari".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: None,
                    traits: vec![],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 1,
                    pid: 1,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
                AxElement {
                    id: "e2".into(),
                    role: "button".into(),
                    label: Some("Allow Paste".into()),
                    value: None,
                    identifier: None,
                    hint: None,
                    frame: Some(AxRect {
                        x: 100.0,
                        y: 400.0,
                        w: 120.0,
                        h: 44.0,
                    }),
                    traits: vec!["button".into()],
                    enabled: true,
                    selected: false,
                    focused: false,
                    parent: None,
                    depth: 1,
                    pid: 1,
                    app_pid: None,
                    on_screen: true,
                    raw: None,
                    key: None,
                },
            ],
            element_count: 2,
        };
        let popup = detect_allow_paste_popup(&popup_screen).unwrap();
        assert_eq!(popup.allow_button_id, "e2");
        assert_eq!(popup.tap_point, Some((160.0, 422.0)));

        let edit_menu_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![],
            elements: vec![AxElement {
                id: "em1".into(),
                role: "button".into(),
                label: None,
                value: None,
                identifier: Some(EDIT_MENU_PASTE_SF_SYMBOL.into()),
                hint: None,
                frame: Some(AxRect {
                    x: 80.0,
                    y: 200.0,
                    w: 60.0,
                    h: 36.0,
                }),
                traits: vec!["button".into()],
                enabled: true,
                selected: false,
                focused: false,
                parent: None,
                depth: 1,
                pid: 1,
                app_pid: None,
                on_screen: true,
                raw: None,
                key: None,
            }],
            element_count: 1,
        };
        let target = find_edit_menu_paste_target(&edit_menu_screen).unwrap();
        assert_eq!(target.element_id, "em1");
        assert_eq!(target.tap_point, Some((110.0, 218.0)));
        assert!(target.matched_by.starts_with("sf_symbol:"));
    }

    #[test]
    fn evaluate_value_change_flags_failed_or_stale_paste_after_clear() {
        // Field cleared from "old" to "" but paste failed: must warn and block submit.
        let (changed_empty, warn_empty) =
            evaluate_value_change(Some("old"), Some(""), "new", false);
        assert_eq!(changed_empty, Some(true));
        let warn_empty = warn_empty.expect("empty readback after clear must emit warning");
        assert_eq!(warn_empty.code, InputWarningCode::PasteNotVerified);
        assert!(warn_empty.blocks_submit());

        // Stale clipboard value pasted instead of requested target: must warn and block submit.
        let (changed_stale, warn_stale) =
            evaluate_value_change(Some("old"), Some("stale"), "new", false);
        assert_eq!(changed_stale, Some(true));
        let warn_stale = warn_stale.expect("mismatched paste must emit warning");
        assert_eq!(warn_stale.code, InputWarningCode::PasteNotVerified);
        assert!(warn_stale.blocks_submit());

        // Clearing a field intentionally with empty target still confirms cleanly.
        assert_eq!(
            evaluate_value_change(Some("old"), Some(""), "", false),
            (Some(true), None)
        );
    }

    #[test]
    fn secure_field_value_change_checks_mask_glyphs_reveal_and_length() {
        // Exact uniform mask length match (including transient last-char reveal).
        assert_eq!(
            evaluate_value_change(Some(""), Some("••••••"), "secret", true),
            (Some(true), None)
        );
        assert_eq!(
            evaluate_value_change(Some(""), Some("•••••t"), "secret", true),
            (Some(true), None)
        );
        assert_eq!(
            evaluate_value_change(None, Some("******"), "secret", true),
            (Some(true), None)
        );
        // Append to existing masked password without clear_first.
        assert_eq!(
            evaluate_value_change(Some("••"), Some("•••••t"), "cret", true),
            (Some(true), None)
        );
        // Mismatched mask length after clear warns instead of silently succeeding.
        let (changed, warn) = evaluate_value_change(Some("••••"), Some("••"), "secret", true);
        assert_eq!(changed, Some(true));
        assert_eq!(warn.unwrap().code, InputWarningCode::PasteNotVerified);
        // Unchanged empty secure field flags ValueUnchanged.
        let (unchanged, warn_unchanged) = evaluate_value_change(Some(""), Some(""), "secret", true);
        assert_eq!(unchanged, Some(false));
        assert_eq!(
            warn_unchanged.unwrap().code,
            InputWarningCode::ValueUnchanged
        );
        // Same-length overwrite remains conservatively unknown.
        assert_eq!(
            evaluate_value_change(Some("••••"), Some("••••"), "1234", true),
            (None, None)
        );
        // Missing readback stays conservatively unknown.
        assert_eq!(
            evaluate_value_change(Some(""), None, "secret", true),
            (None, None)
        );
    }

    #[test]
    fn split_utf16_chunks_preserves_surrogate_pairs_and_bounds() {
        assert!(split_utf16_chunks("", MAX_HID_UTF16_CHUNK_UNITS).is_empty());

        let emoji_run = "a😀b😀c😀";
        let chunks = split_utf16_chunks(emoji_run, 3);
        assert_eq!(chunks, vec!["a😀", "b😀", "c😀"]);
        assert_eq!(chunks.concat(), emoji_run);
        for chunk in &chunks {
            assert!(chunk.encode_utf16().count() <= 3);
        }

        // Surrogate pair never splits even when remaining budget is 1 UTF-16 unit.
        let mixed = "abc😀def";
        let chunks2 = split_utf16_chunks(mixed, 4);
        assert_eq!(chunks2, vec!["abc", "😀de", "f"]);
        assert_eq!(chunks2.concat(), mixed);
        for chunk in &chunks2 {
            assert!(chunk.encode_utf16().count() <= 4);
        }

        // Long string split at default 32 UTF-16 units.
        let long = "😀".repeat(20); // 40 UTF-16 code units
        let default_chunks = split_utf16_chunks(&long, MAX_HID_UTF16_CHUNK_UNITS);
        assert_eq!(default_chunks.len(), 2);
        assert_eq!(default_chunks[0].encode_utf16().count(), 32);
        assert_eq!(default_chunks[1].encode_utf16().count(), 8);
    }

    #[test]
    fn detect_active_alert_handles_korean_springboard_modal_and_ignores_normal_screens() {
        use crate::ax_tree::{AxAppInfo, AxRect};

        let make_el = |id: &str, role: &str, label: &str, pid: i64, y: f64| AxElement {
            id: id.into(),
            role: role.into(),
            label: Some(label.into()),
            value: None,
            identifier: None,
            hint: None,
            frame: Some(AxRect {
                x: 100.0,
                y,
                w: 180.0,
                h: 44.0,
            }),
            traits: vec![],
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid,
            app_pid: Some(pid),
            on_screen: true,
            raw: None,
            key: None,
        };

        // 1. Korean iOS SpringBoard overlay modal over Freeform (real iPad scenario!)
        let screen = AxScreen {
            width: 1180.0,
            height: 820.0,
            apps: vec![
                AxAppInfo {
                    name: Some("Freeform".into()),
                    pid: 531,
                    bundle_id: Some("com.apple.freeform".into()),
                },
                AxAppInfo {
                    name: Some("SpringBoard".into()),
                    pid: 110,
                    bundle_id: Some("com.apple.springboard".into()),
                },
            ],
            elements: vec![
                make_el(
                    "sb1",
                    "static_text",
                    "iMessage 앱을 활성화할 수 없음",
                    110,
                    400.0,
                ),
                make_el(
                    "sb2",
                    "static_text",
                    "Apple 계정으로 iMessage에 로그인하십시오.",
                    110,
                    440.0,
                ),
                make_el("sb3", "button", "세부사항 보기", 110, 520.0),
                make_el("sb4", "button", "취소", 110, 520.0),
            ],
            element_count: 4,
        };
        let alert = detect_active_alert(&screen).expect("should detect Korean SpringBoard modal");
        assert!(alert.is_system_alert);
        assert_eq!(
            alert.title.as_deref(),
            Some("iMessage 앱을 활성화할 수 없음")
        );
        assert_eq!(alert.buttons.len(), 2);
        assert_eq!(alert.buttons[1].label, "취소");
        assert_eq!(alert.buttons[1].kind, AlertButtonKind::Cancel);

        // 2. Normal foreground app screen (no alert container, no SpringBoard overlay) -> None!
        let normal = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("Settings".into()),
                pid: 42,
                bundle_id: Some("com.apple.Preferences".into()),
            }],
            elements: vec![
                make_el("e1", "heading", "Settings", 42, 80.0),
                make_el("e2", "button", "General", 42, 200.0),
            ],
            element_count: 2,
        };
        assert!(detect_active_alert(&normal).is_none());

        // 3. SpringBoard-only "이 컴퓨터를 신뢰하겠습니까?" modal (no foreground non-SB app).
        let trust_modal = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".into()),
                pid: 37,
                bundle_id: Some("com.apple.springboard".into()),
            }],
            elements: vec![
                make_el("t1", "text", "이 컴퓨터를 신뢰하겠습니까?", 37, 360.0),
                make_el(
                    "t2",
                    "text",
                    "컴퓨터를 신뢰하면 이 기기의 설정 및 데이터에 접근할 수 있습니다.",
                    37,
                    400.0,
                ),
                make_el("t3", "button", "신뢰", 37, 480.0),
                make_el("t4", "button", "신뢰하지 않음", 37, 480.0),
            ],
            element_count: 4,
        };
        let trust_alert =
            detect_active_alert(&trust_modal).expect("should detect SpringBoard-only Trust modal");
        assert!(trust_alert.is_system_alert);
        assert_eq!(
            trust_alert.title.as_deref(),
            Some("이 컴퓨터를 신뢰하겠습니까?")
        );
        assert_eq!(trust_alert.buttons.len(), 2);
        assert_eq!(trust_alert.buttons[0].kind, AlertButtonKind::Accept);
        assert_eq!(trust_alert.buttons[1].kind, AlertButtonKind::Cancel);

        // 4. SpringBoard-only Face ID modal ("얼굴이 인식되지 않음").
        let face_id_modal = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".into()),
                pid: 37,
                bundle_id: Some("com.apple.springboard".into()),
            }],
            elements: vec![
                make_el("f1", "text", "얼굴이 인식되지 않음", 37, 370.0),
                make_el("f2", "button", "다시 시도", 37, 460.0),
                make_el("f3", "button", "취소", 37, 510.0),
            ],
            element_count: 3,
        };
        let face_alert = detect_active_alert(&face_id_modal)
            .expect("should detect SpringBoard-only Face ID modal");
        assert!(face_alert.is_system_alert);
        assert_eq!(face_alert.title.as_deref(), Some("얼굴이 인식되지 않음"));
        assert_eq!(face_alert.buttons[0].kind, AlertButtonKind::Accept);
        assert_eq!(face_alert.buttons[1].kind, AlertButtonKind::Cancel);

        // 5. SpringBoard Home Screen (Dock + app icons) must NOT false-positive as alert.
        let mut dock = make_el("d1", "other", "Dock", 37, 740.0);
        dock.identifier = Some("SBHomeScreenDock".into());
        let home_screen = AxScreen {
            width: 393.0,
            height: 852.0,
            apps: vec![AxAppInfo {
                name: Some("SpringBoard".into()),
                pid: 37,
                bundle_id: Some("com.apple.springboard".into()),
            }],
            elements: vec![
                make_el("h1", "text", "Weather", 37, 150.0),
                make_el("h2", "button", "Settings", 37, 250.0),
                dock,
            ],
            element_count: 3,
        };
        assert!(detect_active_alert(&home_screen).is_none());
    }
}
