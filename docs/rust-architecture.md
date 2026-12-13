# `agent-iphone` Rust Architecture (6-Crate AGPL-3.0 Cargo Workspace)

> **Status**: Implemented & verified on physical iOS 27+ hardware.
> **License**: **`AGPL-3.0-only`** (`LICENSE`, with commercial dual licensing available); the `HyunSeob/iphone-cli`-derived files (`crates/agent-iphone-protocol/src/{ax_archive.rs,ax_tree.rs,mp4.rs,remote_ax.rs}`, `crates/agent-iphone-core/src/selector.rs`, and `tests/fixtures/iphone_cli/*`) remain under the **MIT License** (`LICENSE-MIT`, `THIRD_PARTY_NOTICES`).

---

## 1. Strategic Goals

1. **Zero Python / `uv` / venv runtime dependency**: single static-friendly native binaries (`agent-iphone` + `agent-iphone-mcp`) with compile-time contract validation (`serde` + `schemars`).
2. **Native macOS Apple `Vision` OCR**: hardware-accelerated `VNRecognizeTextRequest` (`ko-KR` + `en-US` in tens of ms) via `objc2-vision` (`#[cfg(target_os = "macos")]`), with cross-platform Tesseract and optional ONNX (`ort`) fallback on Linux/Windows.
3. **Clean Platform-Neutral Core (`agent-iphone-core`)**: all iOS wire protocol specifics live strictly under `agent-iphone-protocol`, while `PhoneBackend`, `PhoneAction`, `PhoneObservation`, `ActionOutcome`, `Selector`, `ControlPolicy`, `ControlLock`, `wait_auth`, `batch`, and `rquickjs` Code Mode (`phone.*`) expose a platform-neutral contract ready for 1:1 unification with future `agent-android` / `PhoneUseBench v1`.
4. **iOS 27.3 Beta `getlockstate` Resilience**: handles `CoreDeviceError (Unimplemented getlockstate action)` gracefully by returning `locked: Option<bool> = None` + structured diagnostic warning + optional auxiliary AX CoverSheet/LockScreen detection — **never** mis-inferring `locked = true` from Lockdown's `PasswordProtected`.

---

## 2. 6-Crate Workspace Dependency Graph

```mermaid
flowchart TD
    CLI["agent-iphone-cli<br/>(bins: agent-iphone, agent-iphone-mcp)<br/>[AGPL-3.0-only]"]
    MCP["agent-iphone-mcp<br/>(phone_* JSON-RPC 2.0 stdio/HTTP tools)<br/>[AGPL-3.0-only]"]
    CORE["agent-iphone-core<br/>(SoT: PhoneClient, PhoneBackend trait, ControlLock, Policy, Selector*, QuickJS, IPC)<br/>[AGPL-3.0-only AND MIT*]"]
    PROTO["agent-iphone-protocol<br/>(idevice USB/Wi-Fi/tunneld, CoreDevice, HID, MP4 muxer*, RemoteAX*, Syslog, lockstate)<br/>[AGPL-3.0-only AND MIT*]"]
    MUX["agent-iphone-mux<br/>(Pure-Rust in-process USB muxer over nusb)<br/>[AGPL-3.0-only]"]
    VISION["agent-iphone-vision<br/>(OcrEngine trait, macOS Apple Vision, Tesseract, optional ONNX, Cobalt SoM, Diff, Guards)<br/>[AGPL-3.0-only]"]

    CLI --> MCP
    CLI --> CORE
    MCP --> CORE
    CORE --> PROTO
    CORE --> VISION
    PROTO --> MUX
```

### Crate Responsibilities

| Crate | License | Path | Key Modules & External Contracts |
|---|---|---|---|
| `agent-iphone-mux` | `AGPL-3.0-only` | `crates/agent-iphone-mux` | Pure-Rust (`#![forbid(unsafe_code)]`) in-process Apple USB multiplexor over `nusb` + `tokio`, speaking the usbmuxd-compatible client socket protocol so Linux hosts do not require a system `usbmuxd` daemon. |
| `agent-iphone-protocol` | `AGPL-3.0-only AND MIT` | `crates/agent-iphone-protocol` | `session` (USB `usbmuxd` + `CoreDeviceProxy` + userspace TCP tunnel, no-root Wi-Fi `RemotePairing` + native TLS-PSK CDTunnel, `tunneld`), `types` (`PhysicalDeviceInfo`, `DeviceClass`, `TransportKind`, `Orientation`), `lockstate` (iOS 27.3 safe `getlockstate`), `ax_archive` + `ax_tree` + `remote_ax` (MIT; DTX `remoteAXService`), `mp4` (MIT; pure-Rust zero-ffmpeg HEVC Annex-B → ISO-BMFF MP4 muxer with `hvcC` & `co64`), `hid_keys` (IndigoHID/UniversalHID + `0x0C/0x00` keep-awake + Pasteboard `Cmd+V` Korean/Unicode), `pairing` (loads both `idevice` & `pymobiledevice3` `remote_<UDID>.plist`), `syslog` (bounded ring buffer + `seq` cursor). |
| `agent-iphone-vision` | `AGPL-3.0-only` | `crates/agent-iphone-vision` | `ocr` (`OcrEngine` trait, Tesseract TSV + multi-scale merge, `@e1..@eN` targeting), `macos_vision` (`#[cfg(target_os = "macos")]` Apple `VNRecognizeTextRequest`), `onnx_vision` (optional `onnx` feature with `ort` + NMS + text/icon fusion), `som` (pure-Rust Cobalt `#3A5CFF` `0001..00NN` Set-of-Mark renderer, pixel grid, compact inline JPEG/PNG), `coordinates` (`pixel`/`point`/`normalized`/`hid` + orientation transforms), `diff` (`wait_stable` / `wait_auth` non-status-bar visual diff), `guards` (top push banner & incoming call detectors). |
| `agent-iphone-core` | `AGPL-3.0-only AND MIT` | `crates/agent-iphone-core` | **Common SoT crate for Rust host embedders**. `backend` (platform-neutral `PhoneBackend` trait, `IosCoreDeviceBackend`, `MockPhoneBackend`), `service` (`PhoneClient`, `PhoneObservation`, `PhoneAction`, `batch`, `wait`, `wait_auth`, `dnd`, `doctor`, `diagnose`, `connect`), `selector` (MIT; AX selector text/object parser & `resolve_one`), `policy` (read-only default, pause/resume, composable allowlist/denylist rules, risky label gate, rate limit, redacted audit log), `control_lock` (cross-platform `fs2` atomic lease + keep-awake/HID sleep decoupling), `scripting` (embedded QuickJS `rquickjs` Code Mode), `ipc` (Unix socket / Windows Named Pipe JSON-RPC 2.0 daemon). |
| `agent-iphone-mcp` | `AGPL-3.0-only` | `crates/agent-iphone-mcp` | Reusable MCP JSON-RPC 2.0 stdio/HTTP server exposing the `phone_*` tool suite with compile-time `serde` + `schemars` schemas, inline JPEG/PNG `image` content blocks, `observation_id` stale-screen guard, and `session_key` passthrough. |
| `agent-iphone-cli` | `AGPL-3.0-only` | `crates/agent-iphone-cli` | Single-binary drop-in CLI (`agent-iphone`, including `mcp` and `daemon` subcommands) + dedicated `agent-iphone-mcp` binary entrypoint. |

---

## 3. Lifecycle & Safety Invariants

1. **Keep-Awake vs. Control Lock vs. Virtual HID Sleep**:
   - `control_lock(acquire)` engages a non-intrusive 12-second IndigoHID consumer pulse (`page=0x0C, code=0x00`) that resets iOS Auto-Lock without registering a virtual keyboard.
   - `control_lock(release, end_keep_awake=false)` frees the exclusive lease and immediately stops DisplayService / virtual HID so the iOS on-screen software keyboard and Camera restore right away, while keeping the screen awake for follow-up turns.
   - `control_lock(release, end_keep_awake=true)` stops the keep-awake loop so normal iOS Auto-Lock resumes.
2. **iOS 27.3 Beta Safe Lock State**:
   - `getlockstate` errors never crash `status()` and never fall back to `PasswordProtected`.
   - `PhysicalDeviceInfo.locked` is `Option<bool>` (`None` with diagnostic warning when unavailable; optional AX CoverSheet/LockScreen check can promote to `Some(true)`).
3. **Zero Re-Pairing Migration from Python**:
   - `pairing::load_rp_pairing_bytes` natively accepts both `idevice`'s `RpPairingFile` (`identifier`, `alt_irk`) and existing `pymobiledevice3` `~/.local/share/pymobiledevice3/remote_<UDID>.plist` (`remote_unlock_host_key`, `peer_alt_irk`).
4. **Upstream Dependency Hygiene**:
   - Uses crates.io `idevice = "0.1.68"` (MIT) with full `core_device::{app_service, display_stream, file_service, hid, orientation_service, pasteboard_service, screencaptureservices}`, `remote_pairing`, `tunnel_tcp_stack`, `dvt`, `afc`, `springboardservices`, `mobile_image_mounter`, `cryptexd`, and `os_trace_relay` support.
