//! Screen-bound approval context verification (`B-P0-1`) preventing TOCTOU and
//! overlay/notification tapjacking between approval card issuance and execution.

use agent_iphone_protocol::AxRect;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};

/// Default maximum 64-bit perceptual dHash Hamming distance tolerated between approval
/// issuance and execution (absorbs minor status-bar clock/battery ticks while rejecting
/// screen transitions, dialogs, or notification overlays).
pub const DEFAULT_MAX_DHASH_DISTANCE: u32 = 6;

/// Default maximum target bounding-box coordinate/size drift (in points/pixels) tolerated
/// between approval issuance and execution.
pub const DEFAULT_MAX_BBOX_DRIFT: i32 = 16;

/// Integer bounding box anchoring the approved UI target geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetBbox {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl TargetBbox {
    pub fn from_ax_rect(rect: &AxRect) -> Self {
        Self {
            x: rect.x.round() as i32,
            y: rect.y.round() as i32,
            width: rect.w.round().max(0.0) as i32,
            height: rect.h.round().max(0.0) as i32,
        }
    }

    pub fn from_point(x: f64, y: f64) -> Self {
        Self {
            x: x.round() as i32,
            y: y.round() as i32,
            width: 1,
            height: 1,
        }
    }

    /// Maximum absolute component difference against another bounding box.
    pub fn max_delta(&self, other: &Self) -> i32 {
        (self.x - other.x)
            .abs()
            .max((self.y - other.y).abs())
            .max((self.width - other.width).abs())
            .max((self.height - other.height).abs())
    }
}

/// Canonical action class anchored inside a screen-bound approval context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalActionClass {
    Tap,
    TypeText,
    FillSecret,
    ExternalUrl,
    Destructive,
    PaymentOrSend,
    InstallOrUninstall,
    SystemMutation,
    Other,
}

impl ApprovalActionClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tap => "tap",
            Self::TypeText => "type_text",
            Self::FillSecret => "fill_secret",
            Self::ExternalUrl => "external_url",
            Self::Destructive => "destructive",
            Self::PaymentOrSend => "payment_or_send",
            Self::InstallOrUninstall => "install_or_uninstall",
            Self::SystemMutation => "system_mutation",
            Self::Other => "other",
        }
    }

    pub fn from_action(action: &str, target_label: Option<&str>) -> Self {
        let lower_action = action.trim().to_ascii_lowercase();
        let lower_label = target_label
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();

        if lower_action == "fill_secret" {
            return Self::FillSecret;
        }
        if matches!(lower_action.as_str(), "open_url" | "open-url") {
            return Self::ExternalUrl;
        }
        if matches!(
            lower_action.as_str(),
            "install_app" | "uninstall_app" | "install" | "uninstall"
        ) {
            return Self::InstallOrUninstall;
        }
        if matches!(
            lower_action.as_str(),
            "terminate_app" | "clear_app" | "erase" | "reset" | "delete"
        ) {
            return Self::Destructive;
        }
        if !lower_label.is_empty() {
            if [
                "pay",
                "send",
                "transfer",
                "purchase",
                "buy",
                "checkout",
                "결제",
                "송금",
                "이체",
                "구매",
                "전송",
                "보내기",
            ]
            .iter()
            .any(|kw| lower_label.contains(kw))
            {
                return Self::PaymentOrSend;
            }
            if [
                "delete",
                "remove",
                "erase",
                "reset",
                "삭제",
                "초기화",
                "해지",
            ]
            .iter()
            .any(|kw| lower_label.contains(kw))
            {
                return Self::Destructive;
            }
        }
        if matches!(
            lower_action.as_str(),
            "tap" | "double_tap" | "long_press" | "click" | "press"
        ) {
            return Self::Tap;
        }
        if matches!(
            lower_action.as_str(),
            "type" | "type_text" | "fill" | "clipboard_set" | "paste"
        ) {
            return Self::TypeText;
        }
        if matches!(
            lower_action.as_str(),
            "set_location"
                | "set_appearance"
                | "dnd"
                | "press_button"
                | "press_key"
                | "webview_eval"
        ) {
            return Self::SystemMutation;
        }
        Self::Other
    }
}

/// Compute lowercase hex SHA-256 hash of a normalized target AX label/identifier.
pub fn hash_target_label(label: &str) -> String {
    let normalized = label.trim().to_ascii_lowercase();
    let digest = Sha256::digest(normalized.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute Hamming distance between two 16-hex-char 64-bit dHashes, returning `None` if
/// either string is not a 16-character hexadecimal 64-bit hash.
pub fn dhash_hamming_distance(a: &str, b: &str) -> Option<u32> {
    let a = a.trim();
    let b = b.trim();
    if a.len() != 16 || b.len() != 16 {
        return None;
    }
    let va = u64::from_str_radix(a, 16).ok()?;
    let vb = u64::from_str_radix(b, 16).ok()?;
    Some((va ^ vb).count_ones())
}

/// Normalize an element ref string (`"@e4"` / `" e4 "` -> `"e4"`).
fn normalize_ref(r: &str) -> String {
    r.trim().trim_start_matches('@').to_ascii_lowercase()
}

/// Screen-bound context anchoring an approval card to the exact visual & UI state
/// observed when the approval was requested.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScreenBindingContext {
    /// Live foreground bundle ID / app identifier (e.g. `"com.apple.Preferences"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    /// 64-bit perceptual dHash (16 lowercase hex chars) or SHA-256 screen hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_hash: Option<String>,
    /// Target element reference (e.g. `"e4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ref: Option<String>,
    /// SHA-256 hash of the target element's AX label/identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_label_hash: Option<String>,
    /// Target element or coordinate bounding box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_bbox: Option<TargetBbox>,
    /// Canonical action / risk class for the approved operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_class: Option<ApprovalActionClass>,
    /// Maximum perceptual dHash Hamming distance tolerated before failing closed (default `6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dhash_distance: Option<u32>,
    /// Explicit binding TTL in seconds (in addition to card expiry).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
}

impl ScreenBindingContext {
    pub fn is_empty(&self) -> bool {
        self.app_id.is_none()
            && self.screen_hash.is_none()
            && self.target_ref.is_none()
            && self.target_label_hash.is_none()
            && self.target_bbox.is_none()
            && self.action_class.is_none()
            && self.ttl_secs.is_none()
    }

    /// Feed all populated binding fields deterministically into a SHA-256 hasher.
    pub fn update_hasher(&self, hasher: &mut Sha256) {
        let mut feed_opt = |tag: &[u8], val: Option<&str>| {
            hasher.update(tag);
            match val {
                Some(s) => {
                    hasher.update([1u8]);
                    hasher.update((s.len() as u64).to_be_bytes());
                    hasher.update(s.as_bytes());
                }
                None => {
                    hasher.update([0u8]);
                }
            }
        };
        let app_norm = self
            .app_id
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let hash_norm = self
            .screen_hash
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let ref_norm = self.target_ref.as_deref().map(normalize_ref);
        let label_norm = self
            .target_label_hash
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let bbox_str = self
            .target_bbox
            .map(|b| format!("{},{},{},{}", b.x, b.y, b.width, b.height));
        let ttl_str = self.ttl_secs.map(|t| t.to_string());
        let dist_str = self.max_dhash_distance.map(|d| d.to_string());

        feed_opt(b"app_id\0", app_norm.as_deref());
        feed_opt(b"screen_hash\0", hash_norm.as_deref());
        feed_opt(b"target_ref\0", ref_norm.as_deref());
        feed_opt(b"target_label_hash\0", label_norm.as_deref());
        feed_opt(b"target_bbox\0", bbox_str.as_deref());
        feed_opt(
            b"action_class\0",
            self.action_class.map(ApprovalActionClass::as_str),
        );
        feed_opt(b"max_dhash_distance\0", dist_str.as_deref());
        feed_opt(b"ttl_secs\0", ttl_str.as_deref());
    }

    /// Verify this approval-time screen context against the live screen context immediately
    /// before executing the approved action. Fails closed with `APPROVAL_CONTEXT_DRIFT` if
    /// foreground app, screen hash, action class, target ref, target label, or target bbox drifted.
    pub fn verify_against_live(&self, live: &Self) -> CoreResult<()> {
        if let Some(ref bound_app) = self.app_id {
            let bound_norm = bound_app.trim().to_ascii_lowercase();
            let live_norm = live
                .app_id
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty());
            if live_norm.as_deref() != Some(bound_norm.as_str()) {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Foreground app drifted since approval: expected {bound_app:?}, observed {:?}.",
                        live.app_id
                    ),
                    Some(
                        "Re-observe the live screen and request a fresh approval card for the current app."
                            .into(),
                    ),
                    serde_json::json!({
                        "drift_field": "app_id",
                        "expected_app_id": bound_app,
                        "live_app_id": live.app_id,
                    }),
                ));
            }
        }

        if let Some(bound_class) = self.action_class
            && live.action_class != Some(bound_class)
        {
            return Err(CoreError::with_details(
                "APPROVAL_CONTEXT_DRIFT",
                format!(
                    "Action class drifted since approval: expected {:?}, observed {:?}.",
                    bound_class.as_str(),
                    live.action_class.map(ApprovalActionClass::as_str)
                ),
                Some("Request a fresh approval card matching the live action class.".into()),
                serde_json::json!({
                    "drift_field": "action_class",
                    "expected_action_class": bound_class,
                    "live_action_class": live.action_class,
                }),
            ));
        }

        if let Some(ref bound_hash) = self.screen_hash {
            let Some(ref live_hash) = live.screen_hash else {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    "Live screen hash is unavailable to verify screen-bound approval (fail-closed).",
                    Some("Re-observe the screen before retrying the approved action.".into()),
                    serde_json::json!({
                        "drift_field": "screen_hash",
                        "expected_screen_hash": bound_hash,
                        "live_screen_hash": serde_json::Value::Null,
                    }),
                ));
            };
            let max_dist = self
                .max_dhash_distance
                .unwrap_or(DEFAULT_MAX_DHASH_DISTANCE);
            if let Some(dist) = dhash_hamming_distance(bound_hash, live_hash) {
                if dist > max_dist {
                    return Err(CoreError::with_details(
                        "APPROVAL_CONTEXT_DRIFT",
                        format!(
                            "Screen visual state drifted since approval (dHash Hamming distance {dist} > max {max_dist}); possible overlay/notification tapjacking."
                        ),
                        Some(
                            "Re-observe the live screen and request a fresh approval card.".into(),
                        ),
                        serde_json::json!({
                            "drift_field": "screen_hash",
                            "expected_screen_hash": bound_hash,
                            "live_screen_hash": live_hash,
                            "dhash_distance": dist,
                            "max_dhash_distance": max_dist,
                        }),
                    ));
                }
            } else if !bound_hash.trim().eq_ignore_ascii_case(live_hash.trim()) {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Screen hash drifted since approval: expected {bound_hash:?}, observed {live_hash:?}."
                    ),
                    Some("Re-observe the live screen and request a fresh approval card.".into()),
                    serde_json::json!({
                        "drift_field": "screen_hash",
                        "expected_screen_hash": bound_hash,
                        "live_screen_hash": live_hash,
                    }),
                ));
            }
        }

        if let Some(ref bound_ref) = self.target_ref {
            let expected = normalize_ref(bound_ref);
            let actual = live.target_ref.as_deref().map(normalize_ref);
            if actual.as_deref() != Some(expected.as_str()) {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Target element ref drifted since approval: expected {bound_ref:?}, observed {:?}.",
                        live.target_ref
                    ),
                    Some("Request a fresh approval card for the live target ref.".into()),
                    serde_json::json!({
                        "drift_field": "target_ref",
                        "expected_target_ref": bound_ref,
                        "live_target_ref": live.target_ref,
                    }),
                ));
            }
        }

        if let Some(ref bound_label_hash) = self.target_label_hash {
            let actual = live
                .target_label_hash
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase());
            if actual.as_deref() != Some(bound_label_hash.trim().to_ascii_lowercase().as_str()) {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    "Target element label changed under approval target (possible overlay tapjacking).",
                    Some("Re-observe the live screen and request a fresh approval card.".into()),
                    serde_json::json!({
                        "drift_field": "target_label_hash",
                        "expected_target_label_hash": bound_label_hash,
                        "live_target_label_hash": live.target_label_hash,
                    }),
                ));
            }
        }

        if let Some(bound_bbox) = self.target_bbox {
            let Some(live_bbox) = live.target_bbox else {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    "Target bounding box unavailable on live screen to verify screen-bound approval.",
                    Some("Re-observe the live screen and request a fresh approval card.".into()),
                    serde_json::json!({
                        "drift_field": "target_bbox",
                        "expected_target_bbox": bound_bbox,
                        "live_target_bbox": serde_json::Value::Null,
                    }),
                ));
            };
            let delta = bound_bbox.max_delta(&live_bbox);
            if delta > DEFAULT_MAX_BBOX_DRIFT {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Target bounding box shifted by {delta}px since approval (max allowed {DEFAULT_MAX_BBOX_DRIFT}px)."
                    ),
                    Some("Re-observe the live screen and request a fresh approval card.".into()),
                    serde_json::json!({
                        "drift_field": "target_bbox",
                        "expected_target_bbox": bound_bbox,
                        "live_target_bbox": live_bbox,
                        "bbox_delta": delta,
                        "max_bbox_drift": DEFAULT_MAX_BBOX_DRIFT,
                    }),
                ));
            }
        }

        Ok(())
    }
}

/// Verify both explicit binding TTL (when set) and live screen context atomically.
pub fn verify_screen_binding_with_ttl(
    bound: &ScreenBindingContext,
    live: &ScreenBindingContext,
    created_at_ms: u64,
    now_ms: u64,
) -> CoreResult<()> {
    if let Some(ttl_secs) = bound.ttl_secs {
        let expires_at_ms = created_at_ms.saturating_add(ttl_secs.saturating_mul(1000));
        if now_ms >= expires_at_ms {
            return Err(CoreError::with_details(
                "APPROVAL_EXPIRED",
                format!("Screen-bound approval TTL ({ttl_secs}s) has expired."),
                Some("Request a fresh approval card.".into()),
                serde_json::json!({
                    "ttl_secs": ttl_secs,
                    "created_at_ms": created_at_ms,
                    "expires_at_ms": expires_at_ms,
                    "now_ms": now_ms,
                }),
            ));
        }
    }
    bound.verify_against_live(live)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_context() -> ScreenBindingContext {
        ScreenBindingContext {
            app_id: Some("com.example.wallet".into()),
            screen_hash: Some("0123456789abcdef".into()),
            target_ref: Some("e4".into()),
            target_label_hash: Some(hash_target_label("Confirm Transfer")),
            target_bbox: Some(TargetBbox {
                x: 40,
                y: 620,
                width: 310,
                height: 48,
            }),
            action_class: Some(ApprovalActionClass::PaymentOrSend),
            max_dhash_distance: Some(6),
            ttl_secs: Some(60),
        }
    }

    #[test]
    fn screen_binding_accepts_exact_and_minor_dhash_tick() {
        let bound = sample_context();
        assert!(bound.verify_against_live(&bound).is_ok());

        // Flip 3 bits in dHash (<= 6 tolerance, e.g. status-bar clock tick)
        let mut live = bound.clone();
        let flipped = u64::from_str_radix("0123456789abcdef", 16).unwrap() ^ 0b1011;
        live.screen_hash = Some(format!("{flipped:016x}"));
        live.target_ref = Some("@E4".into());
        live.target_bbox = Some(TargetBbox {
            x: 44,
            y: 622,
            width: 310,
            height: 48,
        });
        assert!(verify_screen_binding_with_ttl(&bound, &live, 1_000, 10_000).is_ok());
    }

    #[test]
    fn screen_binding_rejects_app_drift_overlay_dhash_label_swap_bbox_and_ttl() {
        let bound = sample_context();

        // 1. App switch (foreground app drifted)
        let mut app_drift = bound.clone();
        app_drift.app_id = Some("com.apple.MobileSMS".into());
        let err = bound.verify_against_live(&app_drift).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");
        assert_eq!(err.to_json_envelope()["details"]["drift_field"], "app_id");

        // 2. Visual overlay tapjacking (dHash distance > 6)
        let mut visual_drift = bound.clone();
        visual_drift.screen_hash = Some("fedcba9876543210".into());
        let err = bound.verify_against_live(&visual_drift).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");
        assert_eq!(
            err.to_json_envelope()["details"]["drift_field"],
            "screen_hash"
        );

        // 3. Target label swapped under coordinates
        let mut label_drift = bound.clone();
        label_drift.target_label_hash = Some(hash_target_label("Allow Full Access"));
        let err = bound.verify_against_live(&label_drift).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");
        assert_eq!(
            err.to_json_envelope()["details"]["drift_field"],
            "target_label_hash"
        );

        // 4. Target bbox shifted beyond tolerance
        let mut bbox_drift = bound.clone();
        bbox_drift.target_bbox = Some(TargetBbox {
            x: 40,
            y: 500,
            width: 310,
            height: 48,
        });
        let err = bound.verify_against_live(&bbox_drift).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");
        assert_eq!(
            err.to_json_envelope()["details"]["drift_field"],
            "target_bbox"
        );

        // 5. Action class mismatch
        let mut class_drift = bound.clone();
        class_drift.action_class = Some(ApprovalActionClass::Destructive);
        let err = bound.verify_against_live(&class_drift).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_CONTEXT_DRIFT");
        assert_eq!(
            err.to_json_envelope()["details"]["drift_field"],
            "action_class"
        );

        // 6. TTL expired
        let err = verify_screen_binding_with_ttl(&bound, &bound, 1_000, 62_000).unwrap_err();
        assert_eq!(err.code(), "APPROVAL_EXPIRED");
    }
}
