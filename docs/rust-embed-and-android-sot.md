# Embedding `agent-iphone-core` as Common SoT & Unifying with `agent-android` / `PhoneUseBench v1`

This guide explains how external Rust hosts embed `agent-iphone-core` directly—with **zero Python sidecar**—and how the platform-neutral `PhoneBackend` trait & JSON contracts support 1:1 unification with `agent-android` and `PhoneUseBench v1`.

---

## 1. Embedding in External Rust Hosts (`Cargo.toml`)

Add `agent-iphone-core` (and optionally `agent-iphone-mcp` if your host exposes MCP directly). Note that `agent-iphone` crates are licensed under **`AGPL-3.0-only` (`LICENSE`)** (with essential `HyunSeob/iphone-cli`-derived modules remaining under `MIT`) — proprietary/closed-source embedding or hosted SaaS without `AGPL-3.0-only` source disclosure requires a separate commercial license:

```toml
[dependencies]
agent-iphone-core = { git = "https://github.com/minpeter/agent-iphone", branch = "main" }
# Optional: disable embedded QuickJS if your host does not need `phone_script`:
# agent-iphone-core = { git = "...", default-features = false }
```

### Minimal Async Embed Example

```rust
use std::sync::Arc;
use agent_iphone_core::{
    ConnectionConfig, ObserveOptions, PhoneAction, PhoneClient,
};

pub async fn run_host_step() -> agent_iphone_core::CoreResult<()> {
    let client = Arc::new(PhoneClient::ios(
        ConnectionConfig {
            udid: None,            // auto-selects USB -> tunneld -> saved Wi-Fi
            transport: None,       // or Some("usb".into()) / Some("wifi".into())
            wifi_host: None,       // or Some("192.168.0.14".into())
            wifi_port: None,
            tunneld_addr: None,
            timeout_secs: None,
            ..Default::default()
        },
        /* allow_control */ true,
        /* dry_run */ false,
    ));

    // 1. Inspect device status (iOS 27.3 safe: `locked` is `Option<bool>`)
    let status = client.status().await?;
    println!("connected device: {status}");

    // 2. Acquire cooperative control lock (starts non-intrusive 12s keep-awake)
    client
        .control_lock("acquire", Some("host-worker-1"), Some("my-rust-host"), Some("UI step"), Some(120), false)
        .await?;

    // 3. Observe with Cobalt #3A5CFF SoM + Apple Vision / Tesseract OCR
    let obs = client
        .observe(&ObserveOptions {
            som: true,
            include_image: true,
            session_key: Some("host-worker-1".into()),
            ..Default::default()
        })
        .await?;

    // 4. Act with stale-screen protection (`observation_id`)
    client
        .act(&PhoneAction {
            action: Some("tap".into()),
            selector: Some(serde_json::json!("General")),
            observation_id: Some(obs.observation_id),
            session_key: Some("host-worker-1".into()),
            ..Default::default()
        })
        .await?;

    // 5. Release lock (immediately restores software keyboard & Camera; keeps screen awake)
    client
        .control_lock("release", Some("host-worker-1"), None, None, None, false)
        .await?;
    Ok(())
}
```

---

## 2. Platform-Neutral Boundary for `agent-android` & `PhoneUseBench v1`

All iOS-specific wire logic (`usbmuxd`, `CoreDeviceProxy`, `RemotePairing`, `RSD`, `DTX`, `IndigoHID`, `UniversalHID`, `PasteboardService`, `SpringBoardServices`, `AFC`, `MobileImageMounter`, `getlockstate` iOS 27.3 fallback) is isolated inside `crates/agent-iphone-protocol`.

Above that boundary, `agent-iphone-core` operates strictly on platform-neutral abstractions:

| Contract Layer | Shared Type / API | iOS Implementation (`agent-iphone-protocol`) | Future Android Implementation (`agent-android-protocol`) |
|---|---|---|---|
| Device Backend | `PhoneBackend` trait (`platform() -> "ios" \| "android"`) | `IosCoreDeviceBackend` | `AndroidAdbBackend` (ADB + UIAutomator2 / scrcpy) |
| Status & Geometry | `PhysicalDeviceInfo` (`locked: Option<bool>`, `Orientation`) | CoreDevice `deviceinfo` + iOS 27.3 safe `lockstate` | `adb shell dumpsys window/power/display` |
| Observation & SoM | `PhoneObservation`, `@e1..@eN`, Cobalt `#3A5CFF` SoM, inline JPEG | `ScreenCaptureService` + Apple Vision / Tesseract / ONNX | `screencap` / scrcpy + same `agent-iphone-vision` |
| Coordinate Space | `CoordinateSpace::{Pixel, Point, Normalized, Hid}` | Normalized `0..65535` → `UniversalHidServiceClient` | Normalized `0..65535` → ADB `input` / scrcpy control socket |
| Accessibility Tree | `AxScreen`, `AxElement`, `Selector` (`label~= role= within= index=`) | `remoteAXService` DTX (`NSKeyedArchiver`) | `uiautomator dump` XML / AccessibilityService JSON |
| Text Entry | `type_text(text, method, clear, submit)` | `PasteboardService` + `Cmd+V` (IME-safe Korean) / ASCII HID | ADB Keyboard IME / clipboard paste |
| Auth Handoff | `wait_auth` (releases virtual HID, waits non-status-bar settle) | Stops DisplayService/HID gate + visual diff settle | Releases virtual input + visual diff / keyguard unlock |
| Code Mode | Embedded QuickJS (`rquickjs`) `phone.*` global + `args` | Identical JS API (`phone.status/observe/read/find/tap/type/swipe/batch`) | Identical JS API — benchmarks in `PhoneUseBench v1` run unchanged! |
| Safety & Locks | `ControlPolicy`, `ControlLock`, `ActionOutcome` JSON envelope | Read-only default, user-configurable allowlist/denylist rules, risky keyword gate, `fs2` lease | Shared 100% verbatim |

See the runnable contract test in [`crates/agent-iphone-core/tests/sot_android_embed.rs`](../crates/agent-iphone-core/tests/sot_android_embed.rs) verifying a synthetic `android` backend executing `observe`, `batch` (`{{arg}}` templates), `Selector`, `ControlPolicy`, and QuickJS Code Mode identically to iOS.
