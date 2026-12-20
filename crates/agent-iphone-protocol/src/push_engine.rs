//! CoreDevice 699.2 Darwin Push Engine for SpringBoard lock/blanked-screen state tracking.
//!
//! Tracks live Darwin notifications (`com.apple.springboard.lockstate`,
//! `com.apple.springboard.hasBlankedScreen`, and `com.apple.mobile.keybagd.lock_status`)
//! so locked or Always-On Display (AOD) devices fail-fast as `Locked` instead of hitting
//! a 14-second `AX_TIMEOUT`.

use std::sync::{Arc, RwLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

/// Canonical Darwin notification for SpringBoard lock state (`0` = unlocked, `1` = locked).
pub const DARWIN_NOTIFY_LOCKSTATE: &str = "com.apple.springboard.lockstate";
/// Canonical Darwin notification for screen blanking (`0` = lit, `1` = blanked/off).
pub const DARWIN_NOTIFY_HAS_BLANKED_SCREEN: &str = "com.apple.springboard.hasBlankedScreen";
/// Canonical Darwin notification for keybag lock status transitions.
pub const DARWIN_NOTIFY_KEYBAG_LOCK_STATUS: &str = "com.apple.mobile.keybagd.lock_status";
/// Canonical Darwin notification emitted when SpringBoard switches the frontmost app.
pub const DARWIN_NOTIFY_FRONTMOST_APP_CHANGED: &str =
    "com.apple.springboard.frontmostApplicationChanged";
/// Canonical Darwin notification emitted when an iOS app finishes installing.
pub const DARWIN_NOTIFY_APP_INSTALLED: &str = "com.apple.mobile.application_installed";
/// Canonical Darwin notification for hardware ringer / silent switch transitions.
pub const DARWIN_NOTIFY_RINGER_STATE: &str = "com.apple.springboard.ringerstate";

/// CoreDevice 699.2 (iOS 27.3+) feature: push stream for display geometry/orientation/backlight updates.
pub const COREDEVICE_FEATURE_DISPLAY_INFO_UPDATES: &str =
    "com.apple.coredevice.feature.displayinfoupdates";
/// CoreDevice 699.2 (iOS 27.3+) feature: push stream for Darwin notification observation.
pub const COREDEVICE_FEATURE_OBSERVE_DARWIN_NOTIFICATION: &str =
    "com.apple.coredevice.feature.observedarwinnotification";
/// CoreDevice 699.2 (iOS 27.3+) feature: push stream for live process list updates.
pub const COREDEVICE_FEATURE_STREAM_PROCESS_LIST: &str =
    "com.apple.coredevice.feature.streamprocesslist";
/// CoreDevice 699.2 (iOS 27.3+) feature: DeveloperDiskImage metadata query.
pub const COREDEVICE_FEATURE_FETCH_DDI_METADATA: &str =
    "com.apple.coredevice.feature.fetchddimetadata";
/// CoreDevice 699.2 (iOS 27.3+) motion/orientation daemon RSD service (`dtmotiond`).
pub const DTMOTIOND_SERVICE: &str = "com.apple.dtmotiond";
/// CoreDevice 699.2 `dtmotiond` feature: programmatic device orientation control.
pub const DTMOTIOND_FEATURE_ORIENTATION_CONTROL: &str =
    "com.apple.coredevice.feature.orientationcontrol";
/// CoreDevice 699.2 `dtmotiond` feature: synthetic shake-gesture simulation.
pub const DTMOTIOND_FEATURE_SIMULATE_SHAKE: &str = "com.apple.coredevice.feature.simulateshake";

/// Advertised CoreDevice 699.2 push/motion capabilities detected from an RSD service catalog.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreDevicePushCapabilities {
    pub display_info_updates: bool,
    pub observe_darwin_notification: bool,
    pub stream_process_list: bool,
    pub fetch_ddi_metadata: bool,
    pub motion_service: bool,
}

impl CoreDevicePushCapabilities {
    /// Inspect an iterator of advertised RSD service/feature identifiers.
    pub fn from_advertised_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut caps = Self::default();
        for name in names {
            match name.trim() {
                COREDEVICE_FEATURE_DISPLAY_INFO_UPDATES => caps.display_info_updates = true,
                COREDEVICE_FEATURE_OBSERVE_DARWIN_NOTIFICATION => {
                    caps.observe_darwin_notification = true;
                }
                COREDEVICE_FEATURE_STREAM_PROCESS_LIST => caps.stream_process_list = true,
                COREDEVICE_FEATURE_FETCH_DDI_METADATA => caps.fetch_ddi_metadata = true,
                DTMOTIOND_SERVICE => caps.motion_service = true,
                _ => {}
            }
        }
        caps
    }
}

/// Always-On Display (AOD) / screen luminance state reported by CoreDevice 699.2 / DisplayService.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayAodState {
    /// Display is fully awake and interactive.
    Active,
    /// Display is showing Always-On Display (inactive but illuminated).
    InactiveOn,
    /// Display is active-dimmed (pre-sleep / AOD transition).
    ActiveDimmed,
    /// Display backlight is completely off / blanked.
    Off,
    /// AOD state is not yet known.
    #[default]
    Unknown,
}

impl DisplayAodState {
    /// Parse a wire/plist string representation of iOS backlight/AOD state.
    pub fn from_wire(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "active" | "on" | "active_on" | "activeon" | "lit" => Self::Active,
            "inactive_on" | "inactiveon" | "aod" | "always_on" | "alwayson" => Self::InactiveOn,
            "active_dimmed" | "activedimmed" | "dimmed" => Self::ActiveDimmed,
            "off" | "blanked" | "inactive_off" | "inactiveoff" => Self::Off,
            _ => Self::Unknown,
        }
    }

    /// True when the screen is off or in an Always-On Display / dimmed non-interactive state.
    pub const fn is_non_interactive(self) -> bool {
        matches!(self, Self::InactiveOn | Self::ActiveDimmed | Self::Off)
    }
}

/// Known Darwin notification names tracked by [`DarwinPushEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DarwinNotificationName {
    SpringBoardLockState,
    SpringBoardHasBlankedScreen,
    KeybagLockStatus,
    FrontmostAppChanged,
    ApplicationInstalled,
    RingerState,
    Custom(String),
}

impl DarwinNotificationName {
    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            DARWIN_NOTIFY_LOCKSTATE => Self::SpringBoardLockState,
            DARWIN_NOTIFY_HAS_BLANKED_SCREEN => Self::SpringBoardHasBlankedScreen,
            DARWIN_NOTIFY_KEYBAG_LOCK_STATUS => Self::KeybagLockStatus,
            DARWIN_NOTIFY_FRONTMOST_APP_CHANGED => Self::FrontmostAppChanged,
            DARWIN_NOTIFY_APP_INSTALLED => Self::ApplicationInstalled,
            DARWIN_NOTIFY_RINGER_STATE => Self::RingerState,
            other => Self::Custom(other.to_owned()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::SpringBoardLockState => DARWIN_NOTIFY_LOCKSTATE,
            Self::SpringBoardHasBlankedScreen => DARWIN_NOTIFY_HAS_BLANKED_SCREEN,
            Self::KeybagLockStatus => DARWIN_NOTIFY_KEYBAG_LOCK_STATUS,
            Self::FrontmostAppChanged => DARWIN_NOTIFY_FRONTMOST_APP_CHANGED,
            Self::ApplicationInstalled => DARWIN_NOTIFY_APP_INSTALLED,
            Self::RingerState => DARWIN_NOTIFY_RINGER_STATE,
            Self::Custom(s) => s.as_str(),
        }
    }
}

/// One Darwin push notification event received from the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DarwinPushEvent {
    pub notification: DarwinNotificationName,
    /// Optional 64-bit notify_get_state value (`0` / `1` for lockstate & hasBlankedScreen).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_value: Option<u64>,
    /// Optional explicit AOD state when delivered alongside backlight telemetry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aod_state: Option<DisplayAodState>,
    /// Monotonic sequence number assigned by [`DarwinPushEngine`].
    pub seq: u64,
}

/// Immutable point-in-time snapshot of [`DarwinPushEngine`] state.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DarwinPushSnapshot {
    /// `Some(true)` if `com.apple.springboard.lockstate` reported locked (`state != 0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub springboard_locked: Option<bool>,
    /// `Some(true)` if `com.apple.springboard.hasBlankedScreen` reported blanked (`state != 0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_blanked: Option<bool>,
    /// `Some(true)` if `com.apple.mobile.keybagd.lock_status` reported locked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keybag_locked: Option<bool>,
    /// `Some(true)` when `com.apple.springboard.ringerstate` reports silent/muted (`state == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ringer_muted: Option<bool>,
    /// Count of `com.apple.springboard.frontmostApplicationChanged` events observed.
    #[serde(default)]
    pub frontmost_app_changes: u64,
    /// Count of `com.apple.mobile.application_installed` events observed.
    #[serde(default)]
    pub app_install_events: u64,
    /// Current AOD / screen luminance state.
    pub aod_state: DisplayAodState,
    /// `true` when a name-only lock/blank/keybag Darwin notification arrived without a `State`
    /// integer, invalidating previously cached lock/blank booleans until re-probed.
    #[serde(default)]
    pub lock_state_dirty: bool,
    /// `true` when any stateful Darwin notification arrived without a `State` integer and has
    /// not yet been refreshed by a stateful notification or live probe.
    #[serde(default)]
    pub state_unknown: bool,
    /// Monotonic epoch (`event_count` seq) of the most recent lock/blank/keybag notification
    /// (whether stateful or name-only). `0` if none observed yet.
    #[serde(default)]
    pub last_lock_change_epoch: u64,
    /// Total number of Darwin notifications observed.
    pub event_count: u64,
}

impl DarwinPushSnapshot {
    /// True if any positive Darwin lock or blanked-screen signal indicates the device is locked
    /// or non-interactive.
    pub const fn indicates_locked_or_blanked(&self) -> bool {
        matches!(self.springboard_locked, Some(true))
            || matches!(self.keybag_locked, Some(true))
            || matches!(self.screen_blanked, Some(true))
            || self.aod_state.is_non_interactive()
    }

    /// True when cached lock/blank state was invalidated by a name-only Darwin notification and
    /// callers must re-probe live device state rather than trusting stale cached values.
    pub const fn needs_lock_reprobe(&self) -> bool {
        self.lock_state_dirty
    }

    /// Return a known lock-state boolean from fresh (non-dirty) Darwin push telemetry, if any.
    pub const fn known_lock_state(&self) -> Option<bool> {
        if self.lock_state_dirty {
            return None;
        }
        if self.indicates_locked_or_blanked() {
            Some(true)
        } else if matches!(self.springboard_locked, Some(false))
            || matches!(self.keybag_locked, Some(false))
        {
            Some(false)
        } else {
            None
        }
    }
}

#[derive(Debug, Default)]
struct DirtySignals {
    lockstate: bool,
    blanked_screen: bool,
    keybag: bool,
    ringer: bool,
}

impl DirtySignals {
    const fn any_lock_dirty(&self) -> bool {
        self.lockstate || self.blanked_screen || self.keybag
    }

    const fn any_dirty(&self) -> bool {
        self.any_lock_dirty() || self.ringer
    }
}

#[derive(Debug)]
struct EngineInner {
    snapshot: DarwinPushSnapshot,
    dirty: DirtySignals,
    lock_probe_generation: u64,
    backlight_probe_generation: u64,
    last_updated: Option<Instant>,
}

impl EngineInner {
    fn sync_dirty_flags(&mut self) {
        self.snapshot.lock_state_dirty = self.dirty.any_lock_dirty();
        self.snapshot.state_unknown = self.dirty.any_dirty();
    }

    fn bump_lock_generation(&mut self) -> u64 {
        self.lock_probe_generation = self.lock_probe_generation.saturating_add(1);
        self.lock_probe_generation
    }

    fn bump_backlight_generation(&mut self) -> u64 {
        self.backlight_probe_generation = self.backlight_probe_generation.saturating_add(1);
        self.backlight_probe_generation
    }
}

/// Thread-safe CoreDevice 699.2 Darwin notification listener & state tracker.
#[derive(Debug, Clone)]
pub struct DarwinPushEngine {
    inner: Arc<RwLock<EngineInner>>,
    tx: broadcast::Sender<DarwinPushEvent>,
}

impl Default for DarwinPushEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DarwinPushEngine {
    /// Create a new push engine with a 64-event broadcast ring.
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(64);
        Self {
            inner: Arc::new(RwLock::new(EngineInner {
                snapshot: DarwinPushSnapshot::default(),
                dirty: DirtySignals::default(),
                lock_probe_generation: 0,
                backlight_probe_generation: 0,
                last_updated: None,
            })),
            tx,
        }
    }

    /// Canonical Darwin notifications to register with the device's notification proxy.
    pub const fn subscribed_notifications() -> &'static [&'static str] {
        &[
            DARWIN_NOTIFY_LOCKSTATE,
            DARWIN_NOTIFY_HAS_BLANKED_SCREEN,
            DARWIN_NOTIFY_KEYBAG_LOCK_STATUS,
            DARWIN_NOTIFY_FRONTMOST_APP_CHANGED,
            DARWIN_NOTIFY_APP_INSTALLED,
            DARWIN_NOTIFY_RINGER_STATE,
        ]
    }

    /// Subscribe to live [`DarwinPushEvent`] updates.
    pub fn subscribe(&self) -> broadcast::Receiver<DarwinPushEvent> {
        self.tx.subscribe()
    }

    /// Return the latest [`DarwinPushSnapshot`].
    pub async fn snapshot(&self) -> DarwinPushSnapshot {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot
            .clone()
    }

    /// Return the instant of the last observed notification, if any.
    pub async fn last_updated(&self) -> Option<Instant> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_updated
    }

    /// Return the monotonic sequence epoch of the most recent lock/blank/keybag notification.
    pub async fn last_lock_change_epoch(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot
            .last_lock_change_epoch
    }

    /// Return the monotonic generation counter incremented on lock/keybag notifications or stream
    /// exit (NOT on screen-blanking events), so a blanking event never drops an in-flight lock probe.
    pub async fn current_lock_generation(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .lock_probe_generation
    }

    /// Return the monotonic generation counter incremented on screen-blanking notifications or
    /// stream exit (NOT on lock/keybag events), so a lock event never drops an in-flight backlight probe.
    pub async fn current_backlight_generation(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .backlight_probe_generation
    }

    /// True when a name-only lock/blank/keybag notification arrived without a `State` integer
    /// and cached lock state has not yet been refreshed by a live probe.
    pub async fn is_lock_state_dirty(&self) -> bool {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot
            .lock_state_dirty
    }

    /// Ingest a raw Darwin notification name + optional `notify_get_state` integer value.
    ///
    /// When `NotificationProxyClient` emits a name-only lock, blanked-screen, keybag, or ringer
    /// notification (`state_value == None`), the corresponding cached boolean is invalidated
    /// (`None`) and `lock_state_dirty` / `state_unknown` are set so callers never trust stale
    /// cached lock state.
    pub async fn ingest_notification(
        &self,
        name: &str,
        state_value: Option<u64>,
    ) -> DarwinPushEvent {
        let notif = DarwinNotificationName::parse(name);
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot.event_count = guard.snapshot.event_count.saturating_add(1);
        let seq = guard.snapshot.event_count;
        guard.last_updated = Some(Instant::now());

        let mut derived_aod = None;
        match &notif {
            DarwinNotificationName::SpringBoardLockState => {
                guard.snapshot.last_lock_change_epoch = seq;
                guard.bump_lock_generation();
                if let Some(v) = state_value {
                    guard.snapshot.springboard_locked = Some(v != 0);
                    guard.dirty.lockstate = false;
                } else {
                    guard.snapshot.springboard_locked = None;
                    guard.dirty.lockstate = true;
                }
            }
            DarwinNotificationName::SpringBoardHasBlankedScreen => {
                guard.snapshot.last_lock_change_epoch = seq;
                guard.bump_backlight_generation();
                if let Some(v) = state_value {
                    let blanked = v != 0;
                    guard.snapshot.screen_blanked = Some(blanked);
                    guard.dirty.blanked_screen = false;
                    if blanked {
                        guard.snapshot.aod_state = DisplayAodState::Off;
                        derived_aod = Some(DisplayAodState::Off);
                    } else if guard.snapshot.aod_state == DisplayAodState::Off {
                        guard.snapshot.aod_state = DisplayAodState::Active;
                        derived_aod = Some(DisplayAodState::Active);
                    }
                } else {
                    guard.snapshot.screen_blanked = None;
                    guard.snapshot.aod_state = DisplayAodState::Unknown;
                    guard.dirty.blanked_screen = true;
                }
            }
            DarwinNotificationName::KeybagLockStatus => {
                guard.snapshot.last_lock_change_epoch = seq;
                guard.bump_lock_generation();
                if let Some(v) = state_value {
                    guard.snapshot.keybag_locked = Some(v != 0);
                    guard.dirty.keybag = false;
                } else {
                    guard.snapshot.keybag_locked = None;
                    guard.dirty.keybag = true;
                }
            }
            DarwinNotificationName::FrontmostAppChanged => {
                guard.snapshot.frontmost_app_changes =
                    guard.snapshot.frontmost_app_changes.saturating_add(1);
            }
            DarwinNotificationName::ApplicationInstalled => {
                guard.snapshot.app_install_events =
                    guard.snapshot.app_install_events.saturating_add(1);
            }
            DarwinNotificationName::RingerState => {
                if let Some(v) = state_value {
                    // iOS ringerstate: 0 = silent/muted, 1 = ring/unmuted
                    guard.snapshot.ringer_muted = Some(v == 0);
                    guard.dirty.ringer = false;
                } else {
                    guard.snapshot.ringer_muted = None;
                    guard.dirty.ringer = true;
                }
            }
            DarwinNotificationName::Custom(_) => {}
        }
        guard.sync_dirty_flags();

        let event = DarwinPushEvent {
            notification: notif,
            state_value,
            aod_state: derived_aod,
            seq,
        };
        let _ = self.tx.send(event.clone());
        event
    }

    /// Record the result of an authoritative live CoreDevice `getlockstate` probe, clearing ONLY
    /// the SpringBoard `lockstate` dirty flag (never clearing `keybag` dirtiness since
    /// `getlockstate` does not independently measure `com.apple.mobile.keybagd.lock_status`).
    pub async fn record_live_lock_probe(&self, locked: bool) -> DarwinPushEvent {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::apply_live_lock_probe(&mut guard, locked, &self.tx)
    }

    /// Generation-guarded variant of [`Self::record_live_lock_probe`]: commits the probe reading
    /// ONLY if `lock_probe_generation` still equals `expected_generation`, preventing an in-flight
    /// coalesced probe from committing stale state after a newer lock notification or stream exit
    /// (while allowing unrelated screen-blanking events without dropping the lock probe).
    pub async fn record_live_lock_probe_if_current(
        &self,
        locked: bool,
        expected_generation: u64,
    ) -> Option<DarwinPushEvent> {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.lock_probe_generation != expected_generation {
            return None;
        }
        Some(Self::apply_live_lock_probe(&mut guard, locked, &self.tx))
    }

    fn apply_live_lock_probe(
        guard: &mut EngineInner,
        locked: bool,
        tx: &broadcast::Sender<DarwinPushEvent>,
    ) -> DarwinPushEvent {
        guard.snapshot.event_count = guard.snapshot.event_count.saturating_add(1);
        let seq = guard.snapshot.event_count;
        guard.last_updated = Some(Instant::now());
        guard.snapshot.springboard_locked = Some(locked);
        guard.snapshot.last_lock_change_epoch = seq;
        // Only clear `lockstate` dirtiness; leave `keybag` and `blanked_screen` untouched
        // unless those specific signals were measured.
        guard.dirty.lockstate = false;
        guard.sync_dirty_flags();

        let event = DarwinPushEvent {
            notification: DarwinNotificationName::SpringBoardLockState,
            state_value: Some(u64::from(locked)),
            aod_state: None,
            seq,
        };
        let _ = tx.send(event.clone());
        event
    }

    /// Update the tracked Always-On Display (AOD) state explicitly (e.g. from DisplayService
    /// or CoreDevice 699.2 backlight telemetry).
    ///
    /// Clears `blanked_screen` dirtiness ONLY when `aod_state` directly determines
    /// `screen_blanked` (`Off` -> `Some(true)`, `Active` -> `Some(false)`).
    pub async fn update_aod_state(&self, aod_state: DisplayAodState) -> DarwinPushEvent {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::apply_aod_state(&mut guard, aod_state, &self.tx)
    }

    /// Generation-guarded variant of [`Self::update_aod_state`]: commits the backlight reading
    /// ONLY if `backlight_probe_generation` still equals `expected_generation`.
    pub async fn update_aod_state_if_current(
        &self,
        aod_state: DisplayAodState,
        expected_generation: u64,
    ) -> Option<DarwinPushEvent> {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.backlight_probe_generation != expected_generation {
            return None;
        }
        Some(Self::apply_aod_state(&mut guard, aod_state, &self.tx))
    }

    fn apply_aod_state(
        guard: &mut EngineInner,
        aod_state: DisplayAodState,
        tx: &broadcast::Sender<DarwinPushEvent>,
    ) -> DarwinPushEvent {
        guard.snapshot.event_count = guard.snapshot.event_count.saturating_add(1);
        let seq = guard.snapshot.event_count;
        guard.last_updated = Some(Instant::now());
        guard.snapshot.aod_state = aod_state;
        if aod_state == DisplayAodState::Off {
            guard.snapshot.screen_blanked = Some(true);
            guard.dirty.blanked_screen = false;
        } else if aod_state == DisplayAodState::Active {
            guard.snapshot.screen_blanked = Some(false);
            guard.dirty.blanked_screen = false;
        }
        guard.sync_dirty_flags();
        let event = DarwinPushEvent {
            notification: DarwinNotificationName::Custom("aod.state".to_owned()),
            state_value: None,
            aod_state: Some(aod_state),
            seq,
        };
        let _ = tx.send(event.clone());
        event
    }

    /// Synchronously invalidate all cached push-derived state when the underlying Darwin
    /// notification stream exits, disconnects, or is explicitly stopped, bumping both
    /// `lock_probe_generation` and `backlight_probe_generation` so no in-flight probe can commit.
    pub fn invalidate_on_stream_exit_sync(&self) {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot.event_count = guard.snapshot.event_count.saturating_add(1);
        let seq = guard.snapshot.event_count;
        guard.last_updated = Some(Instant::now());
        guard.snapshot.springboard_locked = None;
        guard.snapshot.screen_blanked = None;
        guard.snapshot.keybag_locked = None;
        guard.snapshot.ringer_muted = None;
        guard.snapshot.aod_state = DisplayAodState::Unknown;
        guard.snapshot.last_lock_change_epoch = seq;
        guard.dirty.lockstate = true;
        guard.dirty.blanked_screen = true;
        guard.dirty.keybag = true;
        guard.dirty.ringer = true;
        guard.bump_lock_generation();
        guard.bump_backlight_generation();
        guard.sync_dirty_flags();
    }

    /// Invalidate all cached push-derived state when the underlying Darwin notification stream
    /// exits or disconnects, bumping both probe generations so no in-flight coalesced probe
    /// cannot commit stale telemetry after disconnect.
    pub async fn invalidate_on_stream_exit(&self) {
        self.invalidate_on_stream_exit_sync();
    }

    /// Ingest a plist/JSON dictionary payload emitted by a notification proxy or CoreDevice
    /// push stream (expects `Name` / `name` and optional `State` / `state` / `value`).
    pub async fn ingest_payload(&self, payload: &serde_json::Value) -> Option<DarwinPushEvent> {
        let name = payload
            .get("Name")
            .or_else(|| payload.get("name"))
            .and_then(serde_json::Value::as_str)?;
        let state_value = payload
            .get("State")
            .or_else(|| payload.get("state"))
            .or_else(|| payload.get("value"))
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_bool().map(u64::from))
                    .or_else(|| v.as_i64().and_then(|n| u64::try_from(n).ok()))
            });
        Some(self.ingest_notification(name, state_value).await)
    }

    /// Reset all tracked state (e.g., on disconnect/reconnect).
    pub async fn reset(&self) {
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.snapshot = DarwinPushSnapshot::default();
        guard.dirty = DirtySignals::default();
        guard.bump_lock_generation();
        guard.bump_backlight_generation();
        guard.last_updated = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn tracks_lockstate_blanked_screen_and_aod_transitions() {
        let engine = DarwinPushEngine::new();
        let mut rx = engine.subscribe();

        let ev1 = engine
            .ingest_notification(DARWIN_NOTIFY_LOCKSTATE, Some(1))
            .await;
        assert_eq!(ev1.seq, 1);
        assert_eq!(rx.recv().await.unwrap(), ev1);

        let snap = engine.snapshot().await;
        assert_eq!(snap.springboard_locked, Some(true));
        assert!(snap.indicates_locked_or_blanked());

        engine
            .ingest_notification(DARWIN_NOTIFY_HAS_BLANKED_SCREEN, Some(1))
            .await;
        let snap2 = engine.snapshot().await;
        assert_eq!(snap2.screen_blanked, Some(true));
        assert_eq!(snap2.aod_state, DisplayAodState::Off);

        engine.update_aod_state(DisplayAodState::InactiveOn).await;
        let snap3 = engine.snapshot().await;
        assert_eq!(snap3.aod_state, DisplayAodState::InactiveOn);
        assert!(snap3.indicates_locked_or_blanked());

        engine
            .ingest_payload(&serde_json::json!({
                "Name": DARWIN_NOTIFY_LOCKSTATE,
                "State": 0
            }))
            .await
            .unwrap();
        engine.update_aod_state(DisplayAodState::Active).await;
        let snap4 = engine.snapshot().await;
        assert_eq!(snap4.springboard_locked, Some(false));
        assert_eq!(snap4.screen_blanked, Some(false));
        assert!(!snap4.indicates_locked_or_blanked());
    }

    #[test]
    fn parses_aod_wire_states() {
        assert_eq!(
            DisplayAodState::from_wire("InactiveOn"),
            DisplayAodState::InactiveOn
        );
        assert_eq!(
            DisplayAodState::from_wire("active_dimmed"),
            DisplayAodState::ActiveDimmed
        );
        assert_eq!(DisplayAodState::from_wire("off"), DisplayAodState::Off);
        assert_eq!(
            DisplayAodState::from_wire("active"),
            DisplayAodState::Active
        );
        assert_eq!(
            DisplayAodState::from_wire("mystery"),
            DisplayAodState::Unknown
        );
    }

    #[tokio::test]
    async fn tracks_frontmost_app_install_and_ringer_notifications() {
        let subscribed = DarwinPushEngine::subscribed_notifications();
        assert!(subscribed.contains(&DARWIN_NOTIFY_FRONTMOST_APP_CHANGED));
        assert!(subscribed.contains(&DARWIN_NOTIFY_APP_INSTALLED));
        assert!(subscribed.contains(&DARWIN_NOTIFY_RINGER_STATE));

        assert_eq!(
            DarwinNotificationName::parse(DARWIN_NOTIFY_FRONTMOST_APP_CHANGED),
            DarwinNotificationName::FrontmostAppChanged
        );
        assert_eq!(
            DarwinNotificationName::FrontmostAppChanged.as_str(),
            DARWIN_NOTIFY_FRONTMOST_APP_CHANGED
        );
        assert_eq!(
            DarwinNotificationName::parse(DARWIN_NOTIFY_APP_INSTALLED),
            DarwinNotificationName::ApplicationInstalled
        );
        assert_eq!(
            DarwinNotificationName::parse(DARWIN_NOTIFY_RINGER_STATE),
            DarwinNotificationName::RingerState
        );

        let engine = DarwinPushEngine::new();
        let mut rx = engine.subscribe();

        let ev_app = engine
            .ingest_notification(DARWIN_NOTIFY_FRONTMOST_APP_CHANGED, None)
            .await;
        assert_eq!(
            ev_app.notification,
            DarwinNotificationName::FrontmostAppChanged
        );
        assert_eq!(rx.recv().await.unwrap(), ev_app);

        let ev_inst = engine
            .ingest_notification(DARWIN_NOTIFY_APP_INSTALLED, None)
            .await;
        assert_eq!(
            ev_inst.notification,
            DarwinNotificationName::ApplicationInstalled
        );
        assert_eq!(rx.recv().await.unwrap(), ev_inst);

        let ev_ring = engine
            .ingest_notification(DARWIN_NOTIFY_RINGER_STATE, Some(0))
            .await;
        assert_eq!(ev_ring.notification, DarwinNotificationName::RingerState);
        assert_eq!(rx.recv().await.unwrap(), ev_ring);

        let snap = engine.snapshot().await;
        assert_eq!(snap.frontmost_app_changes, 1);
        assert_eq!(snap.app_install_events, 1);
        assert_eq!(snap.ringer_muted, Some(true));
        assert_eq!(snap.event_count, 3);
    }

    #[tokio::test]
    async fn name_only_notifications_invalidate_stale_cache_and_mark_dirty() {
        let engine = DarwinPushEngine::new();

        // Seed known unlocked / lit / unmuted state.
        engine
            .ingest_notification(DARWIN_NOTIFY_LOCKSTATE, Some(0))
            .await;
        engine
            .ingest_notification(DARWIN_NOTIFY_HAS_BLANKED_SCREEN, Some(0))
            .await;
        engine
            .ingest_notification(DARWIN_NOTIFY_KEYBAG_LOCK_STATUS, Some(0))
            .await;
        engine
            .ingest_notification(DARWIN_NOTIFY_RINGER_STATE, Some(1))
            .await;
        let seeded = engine.snapshot().await;
        assert_eq!(seeded.springboard_locked, Some(false));
        assert_eq!(seeded.screen_blanked, Some(false));
        assert_eq!(seeded.keybag_locked, Some(false));
        assert_eq!(seeded.ringer_muted, Some(false));
        assert!(!seeded.lock_state_dirty);
        assert!(!seeded.state_unknown);
        let epoch_before = seeded.last_lock_change_epoch;
        assert!(epoch_before > 0);

        // NotificationProxyClient emits name-only lockstate without `State` integer!
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_LOCKSTATE }))
            .await
            .unwrap();
        let after_lock = engine.snapshot().await;
        assert_eq!(
            after_lock.springboard_locked, None,
            "stale springboard_locked must be invalidated on name-only notification"
        );
        assert!(after_lock.lock_state_dirty);
        assert!(after_lock.needs_lock_reprobe());
        assert!(after_lock.state_unknown);
        assert!(after_lock.last_lock_change_epoch > epoch_before);
        assert!(engine.is_lock_state_dirty().await);

        // Name-only hasBlankedScreen invalidates screen_blanked and aod_state.
        engine.update_aod_state(DisplayAodState::Active).await;
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_HAS_BLANKED_SCREEN }))
            .await
            .unwrap();
        let after_blank = engine.snapshot().await;
        assert_eq!(after_blank.screen_blanked, None);
        assert_eq!(after_blank.aod_state, DisplayAodState::Unknown);
        assert!(after_blank.lock_state_dirty);
        assert!(after_blank.last_lock_change_epoch > after_lock.last_lock_change_epoch);

        // Name-only keybag lock status invalidates keybag_locked.
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_KEYBAG_LOCK_STATUS }))
            .await
            .unwrap();
        let after_keybag = engine.snapshot().await;
        assert_eq!(after_keybag.keybag_locked, None);
        assert!(after_keybag.lock_state_dirty);

        // Live lock probe clears ONLY springboard lockstate dirtiness — NOT keybag or blanked_screen!
        engine.record_live_lock_probe(true).await;
        assert!(
            engine.is_lock_state_dirty().await,
            "blanked_screen and keybag must remain dirty after SpringBoard-only lock probe"
        );
        // InactiveOn does not determine screen_blanked, so blanked_screen remains dirty.
        engine.update_aod_state(DisplayAodState::InactiveOn).await;
        assert!(engine.is_lock_state_dirty().await);
        // Off directly determines screen_blanked = Some(true), clearing blanked_screen dirtiness.
        engine.update_aod_state(DisplayAodState::Off).await;
        assert!(
            engine.is_lock_state_dirty().await,
            "keybag must still remain dirty until keybag status itself is measured"
        );
        // Stateful keybag notification clears keybag dirtiness.
        engine
            .ingest_notification(DARWIN_NOTIFY_KEYBAG_LOCK_STATUS, Some(1))
            .await;
        let resolved = engine.snapshot().await;
        assert_eq!(resolved.springboard_locked, Some(true));
        assert_eq!(resolved.screen_blanked, Some(true));
        assert_eq!(resolved.keybag_locked, Some(true));
        assert!(!resolved.lock_state_dirty);
        assert!(!resolved.state_unknown);
        assert!(resolved.indicates_locked_or_blanked());

        // Name-only ringerstate invalidates ringer_muted & sets state_unknown without setting lock_state_dirty.
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_RINGER_STATE }))
            .await
            .unwrap();
        let after_ringer = engine.snapshot().await;
        assert_eq!(after_ringer.ringer_muted, None);
        assert!(!after_ringer.lock_state_dirty);
        assert!(after_ringer.state_unknown);

        engine.reset().await;
        let reset_snap = engine.snapshot().await;
        assert!(!reset_snap.lock_state_dirty);
        assert!(!reset_snap.state_unknown);
        assert_eq!(reset_snap.last_lock_change_epoch, 0);
    }

    #[tokio::test]
    async fn generation_guard_drops_stale_probes_and_stream_exit_invalidates_cached_state() {
        let engine = DarwinPushEngine::new();

        // Name-only lockstate starts a coalesced lock probe at lock_gen1.
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_LOCKSTATE }))
            .await
            .unwrap();
        let lock_gen1 = engine.current_lock_generation().await;
        let bl_gen0 = engine.current_backlight_generation().await;

        // A screen-blanking notification arrives while the lock probe is in flight:
        // it MUST bump ONLY backlight_probe_generation, NOT lock_probe_generation!
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_HAS_BLANKED_SCREEN }))
            .await
            .unwrap();
        assert_eq!(
            engine.current_lock_generation().await,
            lock_gen1,
            "blanking event must NOT drop an in-flight lock probe via shared generation"
        );
        let bl_gen1 = engine.current_backlight_generation().await;
        assert!(bl_gen1 > bl_gen0);

        // The in-flight lock probe at lock_gen1 commits cleanly despite the blanking event!
        assert!(
            engine
                .record_live_lock_probe_if_current(false, lock_gen1)
                .await
                .is_some()
        );
        assert_eq!(engine.snapshot().await.springboard_locked, Some(false));

        // Now a SECOND lockstate event bumps lock_gen to lock_gen2, and a stale lock_gen1 probe IS dropped.
        engine
            .ingest_payload(&serde_json::json!({ "Name": DARWIN_NOTIFY_LOCKSTATE }))
            .await
            .unwrap();
        let lock_gen2 = engine.current_lock_generation().await;
        assert!(lock_gen2 > lock_gen1);
        assert!(
            engine
                .record_live_lock_probe_if_current(false, lock_gen1)
                .await
                .is_none(),
            "stale lock probe from lock_gen1 must be discarded after newer lock event"
        );
        // Meanwhile, the in-flight backlight probe at bl_gen1 is STILL valid across the lock event!
        assert!(
            engine
                .update_aod_state_if_current(DisplayAodState::Active, bl_gen1)
                .await
                .is_some()
        );

        // Stale backlight probe from bl_gen0 is rejected.
        assert!(
            engine
                .update_aod_state_if_current(DisplayAodState::Off, bl_gen0)
                .await
                .is_none()
        );

        // Current lock_gen2 probe commits cleanly.
        assert!(
            engine
                .record_live_lock_probe_if_current(false, lock_gen2)
                .await
                .is_some()
        );
        let committed = engine.snapshot().await;
        assert_eq!(committed.springboard_locked, Some(false));
        assert_eq!(committed.screen_blanked, Some(false));
        assert!(!committed.lock_state_dirty);

        // Stream exit (and synchronous explicit stop) invalidates ALL cached booleans and bumps
        // BOTH generations so neither lock_gen2 nor bl_gen1 probes can commit afterward.
        engine.invalidate_on_stream_exit_sync();
        let after_exit = engine.snapshot().await;
        assert_eq!(after_exit.springboard_locked, None);
        assert_eq!(after_exit.screen_blanked, None);
        assert_eq!(after_exit.keybag_locked, None);
        assert_eq!(after_exit.ringer_muted, None);
        assert_eq!(after_exit.aod_state, DisplayAodState::Unknown);
        assert!(after_exit.lock_state_dirty);
        assert!(after_exit.state_unknown);
        assert!(engine.current_lock_generation().await > lock_gen2);
        assert!(engine.current_backlight_generation().await > bl_gen1);
        assert!(
            engine
                .record_live_lock_probe_if_current(false, lock_gen2)
                .await
                .is_none()
        );
        assert!(
            engine
                .update_aod_state_if_current(DisplayAodState::Active, bl_gen1)
                .await
                .is_none()
        );
    }
}
