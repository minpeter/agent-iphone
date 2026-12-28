![A silver iPhone shows a stopwatch with its Start button marked 0001 in blue. Beside it, the Linux command agent-iphone tap @e1 targets that button.](docs/assets/banners/port-silver-overlay.png)

# agent-iphone

**CLI, MCP server, and embeddable library for controlling a physical iOS 27+ iPhone or iPad on Linux, macOS, and Windows over USB or no-root Wi-Fi CoreDevice.**

No Xcode. No Apple Developer account. No WebDriverAgent. No jailbreak. No root. No extra hardware. Ships as single native binaries (`agent-iphone` and `agent-iphone-mcp`).

> *Note:* Existing `pymobiledevice3` RemotePairing records (`remote_<UDID>.plist`) work with zero re-pairing.

| Approach | Mac / Xcode | Extra Hardware | Root / sudo | Wireless | Real-Device Guards |
| --- | :---: | :---: | :---: | :---: | :---: |
| WebDriverAgent / Appium | Required | None | Optional | Extra relay / setup | No |
| ESP32 HID bridges | None | ~$7 ESP32 board | None | AirPlay / BLE | No |
| **`agent-iphone`** | **None (Linux, macOS, or Windows)** | **None** | **None (userspace RSD)** | **Built-in Wi-Fi** | **Yes (`wait-auth`, call/banner guards, pause)** |

> **Security & Prompt-Injection Warning**
> While control is enabled, an AI agent can view and operate apps on your iPhone. Text displayed on screen (emails, messages, web pages) can attempt prompt injection.
> - **Hard boundaries**: read-only by default (`--allow-control` required), read-only MCP proxy enforcement, operator-only `resume` (agents cannot un-pause human takeover via MCP), MCP `output_path` confinement, and private `0700`/`0600` runtime files under `$XDG_RUNTIME_DIR/agent-iphone`.
> - **Speed bumps**: `confirm_risky` prompts the agent before risky keywords, but because a model can pass tool arguments itself, treat `confirm_risky` as an accidental-tap speed bump rather than a prompt-injection boundary. See [SECURITY.md](SECURITY.md) for the full threat model.

---

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent (Claude Code / Codex / Cursor / CLI)"]
    MCP["agent-iphone-mcp / agent-iphone CLI"]
    Daemon["Persistent Daemon (0600 Unix Socket / Windows Named Pipe + Keep-Awake)"]
    RSD["No-Root Userspace RSD Tunnel (USB or Wi-Fi)"]
    Phone["Physical iPhone (iOS 27+ CoreDevice)"]

    Agent --> MCP --> Daemon --> RSD --> Phone
    Phone -. "ScreenCapture PNG + DisplayService HID + Pasteboard + AppService" .-> RSD
```

---

## Features

- **No-root USB & Wi-Fi CoreDevice**: Uses `idevice` userspace RSD tunnels (`CoreDeviceProxy` over USB and TLS-PSK `RemotePairing` + `jktcp` over Wi-Fi) with seamless reuse of cached `pymobiledevice3` RemotePairing records.
- **Vision-first + Native Apple Vision / Tesseract / AetherUI ONNX (`@eN` refs)**:
  - `observe` captures PNG screenshots via `ScreenCaptureService`, extracts `@eN` elements via native macOS Apple `Vision` (`VNRecognizeTextRequest`), local Tesseract OCR, or optional ONNX OCR + [`minpeter/aether`](https://huggingface.co/minpeter/aether) UI detection (`aether-nano-v1` + AX-aware 10-role `aether-omega-s-v2`), and computes structured screen diffs.
  - **Deterministic switch `[ON/OFF]` state badges & toolbar icon guards**: detects toggle switch ON/OFF state directly from RGB pixels (pairing each switch with its row label and rendering non-occluding emerald `ON` / slate `OFF` Set-of-Mark badges) and prevents wide symbol-soup OCR lines from swallowing dense icon toolbars.
  - Optional `--grid` pixel coordinate overlay and `point_coords=true` (logical-point 1:1 inline JPEG sizing matching `coord_space="point"`).
  - **Adaptive multi-scale OCR**: native pass plus a 2x sharpened pass merged by IoU (higher confidence wins). Runs automatically only on text-sparse screens (<12 native elements) to keep latency low; the 2x pass recovers small labels the native pass misses.
- **Full Accessibility (AX) tree with frames + selector engine**:
  - `read` / `phone_read` subscribes to `com.apple.accessibility.axAuditDaemon.remoteAXService` over DTX and returns the full on-screen tree with logical-point frames (`{x, y, w, h}`), roles, labels, values, traits, and second-pass identifiers (`--full`) in ~1.2s, with automatic `axauditd` stall recovery and multi-display (`iPhone Duo`) support.
  - `find` / `phone_find` and selector-based actions (`tap`, `act ax_press`) support `label~=`, `/regex/`, `role=`, `id=`, `hint=`, `within=`, `index=`, and boolean state predicates (`enabled=`, `focused=`, `selected=`).
- **Configuration, direct Wi-Fi connect, diagnostics & `--human` output**:
  - `config.toml` (`agent-iphone config show|path|get|set|unset`) persists default `udid`, `platform`, `lang`, and `model_dir` settings (`0600`).
  - `connect connect <IP>` / `connect pair` (`phone_connect`) verifies paired UDID over IPv4/IPv6 (or caches USB RemotePairing) and saves the address (`0600`) for automatic wireless reuse.
  - `diagnose` (`phone_diagnose`) collects a secret-redacted diagnostic report bundle (`0600`) with optional `--html` interactive replay and `--otel-out` OpenTelemetry trace export.
  - `--human` & `--lang ko|en` render clean UTF-8 terminal summaries and localized KO/EN guidance across all CLI commands.
- **Outcome contract, verified typing, captures & QuickJS scripts**:
  - Every device command reports `outcome: "done" | "not_sent" | "unknown"` (CLI exit codes `0` / `1` / `2`, plus `3` policy / `4` wait timeout), halting batches and scripts immediately on `unknown`.
  - Verified pasteboard typing reads back the focused field's value, restores the user's clipboard, and holds `Return` when uncertain.
  - Built-in HEVC MP4 screen recorder (`record` / `phone_record`, no `ffmpeg`), resident `syslog` ring buffer (`phone_syslog`, kept alive by `daemon start --detach`), Control Center Do Not Disturb (`dnd`), declarative flow steps (`read_list`, `assert`, `when` — see [Batch flows](#batch-flows)), and embedded QuickJS (`rquickjs`) Code Mode scripts (`script` / `phone_script`).
- **Home-screen layout**: `icons` / `phone_icons` reads SpringBoard's icon state over USB lockdown or Wi-Fi RSD and returns page/slot/type/bundle/name for apps, widgets (and widget stacks), and folder children (no coordinates).
- **Real-device ergonomics built for AI agents**:
  - `wait-auth` (`phone_wait_auth`): pauses cleanly for Face ID / PIN / 2FA until a real non-status-bar screen change settles.
  - `banner-guard` & `call-guard`: swipes away floating iOS push banners before top-of-screen taps and aborts cleanly on incoming calls.
  - `wait-stable`: waits for loading spinners / splash transitions to settle before returning.
  - IME-safe typing (`PasteboardService` + `Cmd+V` with ASCII HID fallback) — handles Unicode / CJK reliably.
  - `pause` / `resume`: hand control to the human owner without tearing down the session (resume is CLI/operator-only).
- **Low-CPU, battery-friendly persistent daemon**: Keeps one RSD tunnel + keep-awake assertion alive with on-demand HEVC decoding, immediate session teardown on `lock release` / `daemon sleep`, and idle DisplayService stream auto-sleep (`AGENT_IPHONE_IDLE_STREAM_TIMEOUT`). See the [Lifecycle, Keep-Awake & Multi-Device Guide](docs/guides/lifecycle-and-keep-awake.md) for visual timelines and iPhone + iPad `systemd` templates.
- **Both CLI and standalone MCP server (no external MCP SDK dependency)**: Works with Claude Code, Codex, Cursor, Antigravity, OpenCode, or plain shell scripts — plus a bundled [`SKILL.md`](SKILL.md).

---

## Prerequisites

- **Linux** (x86-64 or ARM64), **macOS**, or **Windows**. No `usbmuxd` package, daemon, or service is required on Linux: `agent-iphone` speaks the Apple multiplex protocol to the device itself and exposes its own usbmuxd-compatible socket (see [USB transport](#usb-transport)).
  - **Linux**: install the bundled udev rule once so your user may open the USB node (the kernel default leaves Apple devices `root:root 0664`). This is the only privileged step, and it is not needed again:
    ```bash
    sudo install -m 0644 contrib/90-agent-iphone.rules /usr/lib/udev/rules.d/
    sudo udevadm control --reload-rules
    sudo udevadm trigger --subsystem-match=usb
    ```
  - **macOS**: the built-in `usbmuxd` is used by default (native Apple Vision OCR, no Xcode.app needed).
  - **Windows**: install **Apple Devices** or **iTunes** for USB `127.0.0.1:27015`; Wi-Fi CoreDevice works once paired. The embedded muxer can replace that too (`AGENT_IPHONE_MUX=embedded`, loopback TCP transport), but that path has only been exercised on Linux so far.
- **Physical iPhone or iPad** running **iOS 27+** with **Developer Mode** enabled (`Settings → Privacy & Security → Developer Mode`)
- **Tesseract OCR** *(optional on Linux/Windows; macOS uses native Apple Vision)* for `@eN` text refs (`tesseract` + language packs such as `eng`, `kor`)

---

## USB transport

On Linux `agent-iphone` does not talk to `usbmuxd` — it **is** the muxer. On first device access it starts
an embedded, pure-Rust muxer on `$XDG_RUNTIME_DIR/agent-iphone/usbmuxd.sock`, speaks the Apple
multiplex protocol (version handshake, setup packet, fake-TCP to device ports) directly to the USB
endpoints, and serves a usbmuxd-compatible socket so `idevice`-based code and stock `libusbmuxd` tools
(`idevice_id`, `ideviceinfo`, …) keep working unchanged:

```bash
agent-iphone observe --som          # starts the embedded muxer itself
idevice_id -l                       # still works, pointed at the same socket
USBMUXD_SOCKET_ADDRESS=UNIX:$XDG_RUNTIME_DIR/agent-iphone/usbmuxd.sock ideviceinfo -k DeviceName
```

USB lockdownd pairing records are kept under `~/.config/agent-iphone/pair-records/` at `0600`, so the
first connect shows the normal *Trust This Computer* prompt and later runs reuse the record without
root-owned storage.

| `AGENT_IPHONE_MUX` | Behaviour |
| --- | --- |
| `auto` *(default)* | embedded muxer on Linux, platform `usbmuxd` on macOS/Windows |
| `embedded` | always run the embedded muxer (use this to replace a broken system daemon) |
| `system` | always use the platform `usbmuxd` |

The embedded muxer listens on a unix socket where those exist and on a loopback TCP port otherwise
(Windows), selected by `AGENT_IPHONE_MUX_TRANSPORT=unix|tcp`. Whichever transport is used, the endpoint is
published in `$XDG_RUNTIME_DIR/agent-iphone/` so a second `agent-iphone` process attaches to the running
muxer instead of fighting it for the USB interface.

When a system `usbmuxd` is already holding the device, the embedded muxer detects the busy interface,
tears itself back down, and transparently uses the daemon — no empty device list, no guessing.

`AGENT_IPHONE_USBMUXD_SOCKET` (`UNIX:/path` or `host:port`) overrides both.

---

## Try in 10 Seconds (No iPhone Required)

Install from [crates.io](https://crates.io/crates/agent-iphone), test the CLI immediately with the built-in mock backend, or wire it straight into Claude Code:

```bash
# Install from crates.io
cargo install agent-iphone

# Try in 10 seconds with no iPhone plugged in
agent-iphone --mock observe

# Connect to Claude Code via MCP
claude mcp add agent-iphone -- agent-iphone-mcp --allow-control
```

> Using Android too? Check out [`agent-android`](https://github.com/minpeter/agent-android) (`cargo install agent-android`).

---

## Quick Start (Real iPhone)

### 1. Install

Install prebuilt binaries via [`cargo-binstall`](https://github.com/cargo-bins/cargo-binstall) or compile from [crates.io](https://crates.io/crates/agent-iphone):

```bash
cargo binstall agent-iphone   # fast prebuilt binary from GitHub Releases (Linux / macOS / Windows)
cargo install agent-iphone    # or build from source via crates.io
```

On **Linux / macOS**, you can also use the standalone installer:

```bash
curl -fsSL https://raw.githubusercontent.com/minpeter/agent-iphone/main/scripts/install.sh | sh
```

On **Windows (PowerShell)**, download the `windows-x86_64.zip` (or `windows-arm64.zip`) and `SHA256SUMS` from [GitHub Releases](https://github.com/minpeter/agent-iphone/releases/latest) and verify the checksum:

```powershell
# Verify downloaded archive against SHA256SUMS, then extract with built-in tar.exe
(Get-FileHash .\agent-iphone-vX.Y.Z-windows-x86_64.zip -Algorithm SHA256).Hash
tar -xf .\agent-iphone-vX.Y.Z-windows-x86_64.zip
```

Or build directly from source:

```bash
git clone https://github.com/minpeter/agent-iphone.git
cd agent-iphone
cargo install --path crates/agent-iphone-cli --locked
```

See [docs/rust-architecture.md](docs/rust-architecture.md) and [docs/rust-embed-and-android-sot.md](docs/rust-embed-and-android-sot.md) to embed `agent-iphone-core` directly as a Rust library.

### 2. Verify Connection & Save Direct Wi-Fi Endpoint

Plug your iPhone in via USB (or reuse an existing RemotePairing record over Wi-Fi) and verify:

```bash
agent-iphone doctor --device
agent-iphone connect connect 192.0.2.14   # verify paired UDID & persist 0600 address
agent-iphone devices
```

### 3. Use via CLI

> **Dual Control Gate (`--allow-control` on both daemon and CLI):**
> Both the persistent daemon and every mutating CLI invocation default to read-only. Start the daemon with `--allow-control` **and** pass `--allow-control` on mutating commands — or set `AGENT_IPHONE_ALLOW_CONTROL=1` (`$env:AGENT_IPHONE_ALLOW_CONTROL="1"` in PowerShell) once in your shell to satisfy both.

```bash
# Start persistent background daemon (also ships with contrib/agent-iphone.service & agent-iphone@.service)
agent-iphone --allow-control daemon start            # foreground
agent-iphone --allow-control daemon start --detach   # background daemon (Unix socket / Windows Named Pipe)

# Observe, read AX tree, & act (read-only commands need no --allow-control)
agent-iphone observe --som
agent-iphone read --app-only
agent-iphone --allow-control tap @e3 --observe-after
agent-iphone --allow-control tap --x 200 --y 420 --coord-space point --observe-after
agent-iphone --allow-control type "hello 안녕"
agent-iphone --allow-control launch com.apple.Preferences
agent-iphone --allow-control home
agent-iphone wait-auth --until-unlocked --timeout 120
```

In **PowerShell (Windows)**, export once for the session so you do not have to repeat `--allow-control`:

```powershell
$env:AGENT_IPHONE_ALLOW_CONTROL = "1"
agent-iphone daemon start --detach
agent-iphone observe --som
agent-iphone home
```

Example `agent-iphone observe` JSON output:

```json
{
  "ok": true,
  "observation_id": "obs_1_a1b2c3d4",
  "screenshot_path": "/run/user/1000/agent-iphone/frame_20261203T120000_000000Z.png",
  "geometry": {
    "width": 1179,
    "height": 2556,
    "point_width": 393,
    "point_height": 852,
    "scale": 3.0,
    "orientation": "portrait"
  },
  "elements": [
    { "ref": "@e1", "label": "Settings", "role": "text", "bounds": { "x": 48, "y": 180, "width": 210, "height": 54 } }
  ]
}
```

### 4. Use via MCP (Claude Code / Cursor / Codex / Antigravity)

**Claude Code:**
```bash
claude mcp add agent-iphone -- agent-iphone-mcp --allow-control
```

**Cursor / Antigravity / Codex JSON:**
```json
{
  "mcpServers": {
    "agent-iphone": {
      "command": "agent-iphone-mcp",
      "args": ["--allow-control"]
    }
  }
}
```

When `agent-iphone daemon` is running, both the CLI and `agent-iphone-mcp` automatically proxy through its private local IPC endpoint (`$XDG_RUNTIME_DIR/agent-iphone/daemon.sock` on Unix, `\\.\pipe\agent-iphone-<user>` on Windows) for sub-second calls with zero tunnel churn. Both ends enforce read-only mode independently: an MCP server or CLI command invoked **without** `--allow-control` stays read-only even when proxying to a control-enabled daemon, and a daemon started **without** `--allow-control` rejects mutations even if the client passes `--allow-control`.

---

## Sharing an iPhone between sessions

Acquire control before the first observation in a parallel workflow. Other sessions can run `agent-iphone lock status` or call `phone_control_lock` with `{"operation":"status"}` to see the owner, reason, and expiry without contacting the phone.

```bash
# Set once per shell or job. Give each independent worker its own key.
export AGENT_IPHONE_SESSION="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
agent-iphone --allow-control lock acquire --owner stopwatch-test --reason "Checking the Start button" --ttl 300
# Or wait event-driven (FIFO handoff, zero manual polling) until free and acquire atomically:
agent-iphone --allow-control lock wait --auto-acquire --owner stopwatch-test --reason "Checking the Start button" --timeout 300
# Or wait without screenshots until lock free + unlocked + unpaused (+ optional --gone-bundle-id / --gone-app):
agent-iphone --allow-control wait-ready --auto-acquire --owner stopwatch-test --reason "Checking the Start button" --timeout 600
agent-iphone observe --som
# Run the device actions for this job.
agent-iphone lock release
```

The owner can repeat `acquire` to renew. The default lease lasts five minutes, with a maximum of one hour per renewal. Acquiring the lock engages non-intrusive 12s IndigoHID screen keep-awake without opening `DisplayService`. Proactively releasing the lock (`lock release`) frees ownership and immediately sleeps `DisplayService`/virtual HID (restoring the iOS software keyboard and Camera) while keeping screen keep-awake active for follow-up turns; pass `--end-keep-awake` (MCP `end_keep_awake=true`) or run `agent-iphone daemon sleep` when the user explicitly ends the session so normal iOS Auto-Lock resumes without pausing future sessions. A competing session receives `CONTROL_LOCKED` with the public label and reason. An acquisition during an in-flight operation can return `CONTROL_BUSY`. Captures and accessibility walks share the lock because they update tap references. A human operator can always use `agent-iphone stop` (legacy alias `pause`) from a local interactive shell without a session key or thread ID. Session-scoped pause requests respect the lock.

Each MCP stdio process gets its own private key automatically. When a host multiplexes several workers on one MCP connection, pass a distinct private `session_key` in each worker's tool arguments on every call. Use `phone_control_lock` with `{"operation":"acquire","owner":"stopwatch-test","reason":"Checking the Start button"}`, then `{"operation":"release"}`. For HTTP MCP, configure a distinct private `X-Agent-iPhone-Session` header per client alongside the existing bearer token. The CLI also recognizes Codex and T3 thread IDs when `AGENT_IPHONE_SESSION` is unset.

The lock coordinates updated clients sharing the same user's runtime directory on one Linux host, including direct connections. It covers the runtime's physical devices together. Mock devices use a separate lock. Crashed sessions expire automatically and an in-flight batch finishes before control changes hands.

## Configuration (Environment Variables)

| Variable | Description |
| --- | --- |
| `AGENT_IPHONE_ALLOW_CONTROL=1` | Enable mutating HID/app actions (read-only by default) |
| `AGENT_IPHONE_MUX` | USB mux backend: `auto` (embedded on Linux, platform `usbmuxd` on macOS/Windows), `embedded`, or `system` |
| `AGENT_IPHONE_USBMUXD_SOCKET` | Force a mux socket (`UNIX:/path` or `host:port`), overriding `AGENT_IPHONE_MUX` |
| `AGENT_IPHONE_MUX_TRANSPORT` | Embedded muxer transport: `unix` (default where available) or `tcp` (default on Windows) |
| `AGENT_IPHONE_PAIR_RECORDS_DIR` | Override the USB lockdownd pairing record directory (default `~/.config/agent-iphone/pair-records`) |
| `AGENT_IPHONE_WIFI_HOST` | iPhone LAN IP/hostname for no-root Wi-Fi RSD tunnel (e.g. `192.0.2.14`) |
| `AGENT_IPHONE_WIFI_PORT` | RemotePairing Wi-Fi port (default `49152`) |
| `AGENT_IPHONE_UDID` | Target device UDID (auto-detected when a single device/pairing exists) |
| `AGENT_IPHONE_RUNTIME_DIR` | Override private runtime directory (default `$XDG_RUNTIME_DIR/agent-iphone` or `~/.cache/agent-iphone`) |
| `AGENT_IPHONE_SOCKET` | Override daemon IPC endpoint (Unix socket path or Windows Named Pipe `\\.\pipe\...`) |
| `AGENT_IPHONE_HTTP_TOKEN` | Bearer token for experimental localhost HTTP `/mcp` (auto-generated into `0600` `http.token` if omitted) |
| `AGENT_IPHONE_IDLE_STREAM_TIMEOUT` | Seconds of inactivity before putting `DisplayService`/virtual HID to sleep so Camera and software keyboard recover automatically even after an unclean exit (does not stop screen keep-awake; default `45`; `0` disables) |
| `AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT` | Optional seconds of inactivity before automatically stopping machine-wide IndigoHID screen keep-awake (default `0` = stays awake until explicit `daemon sleep` / `lock release --end-keep-awake`) |
| `AGENT_IPHONE_CONFIG` | Path to `config.toml` (default `$XDG_CONFIG_HOME/agent-iphone/config.toml` or `~/.config/agent-iphone/config.toml`) |
| `AGENT_IPHONE_LANG` | Override language (`ko` or `en`) for `--human` output and error hints (default: OS locale) |
| `AGENT_IPHONE_AETHER_CONF` | Override AetherUI ONNX confidence threshold (defaults: `0.60` for `aether-nano-v1`, `0.48` for `aether-omega-s-v2`) |

---

## CLI & MCP Reference

| CLI Command | MCP Tool | Description |
| --- | --- | --- |
| `agent-iphone setup [--device] [--add-mcp <client>]` | — | Guided onboarding: host/OCR/Aether check, model download, device probe & optional MCP setup |
| `agent-iphone doctor [--device] [--reset-stream] [--install-ddi]` | `phone_doctor` | Diagnose host/USB/Wi-Fi/OCR/AetherUI & device readiness or clear error 9022 |
| `agent-iphone connect [list\|connect <IP>\|remove\|pair\|tailnet_plan]` | `phone_connect` | Verify paired Wi-Fi IP/UDID (IPv4/IPv6%scope), cache USB RemotePairing, or manage saved endpoints (`0600`) |
| `agent-iphone diagnose [--output <file>] [--html <path>] [--otel-out <path>]` | `phone_diagnose` | Collect a redacted diagnostic bundle (`0600`) plus optional HTML replay & OTel trace |
| `agent-iphone config [show\|path\|get\|set\|unset]` | — | Inspect or edit persistent defaults in `~/.config/agent-iphone/config.toml` (`0600`) |
| `agent-iphone add-mcp [--client all\|claude\|cursor\|codex\|antigravity] [--compact]` | — | Register `agent-iphone-mcp` in IDE/agent MCP config JSON atomically |
| `agent-iphone devices [--mdns]` | `phone_devices` | List USB, tunneld, and configured Wi-Fi devices |
| `agent-iphone status [--human]` | `phone_status` | Device info, iOS version, geometry, displays, lock & stream state |
| `agent-iphone apps [--query <q>]` | `phone_apps` | List installed apps (`bundle_id`, `name`, `version`) |
| `agent-iphone read [--full] [--all] [--app] [--raw]` | `phone_read` | Read full AX tree over `remoteAXService` with logical-point frames |
| `agent-iphone find <selector> [--limit N]` | `phone_find` | Match AX-tree elements by selector (`label~=`, `/regex/`, `role=`, `id=`, `hint=`, `enabled=`, `focused=`, `selected=`, `within=`) |
| `agent-iphone ax [--max-elements N]` | `phone_ax` | Walk foreground accessibility elements |
| `agent-iphone icons` | `phone_icons` | Home-screen page/slot layout (apps, widgets, folders) via SpringBoard — USB lockdown or Wi-Fi RSD, read-only |
| `agent-iphone push <local> <remote> [--domain D] [--identifier ID] [--transport coredevice\|afc]` | `phone_push` | Upload a file into a CoreDevice file-service domain (default `temporary`) or `/var/mobile/Media` over USB/Wi-Fi RSD AFC (needs `--allow-control`) |
| `agent-iphone pull <remote> <local> [--overwrite] [--transport coredevice\|afc]` | `phone_pull` | Download a file from a file-service domain or `/var/mobile/Media` over USB/Wi-Fi RSD AFC (read-only; local file written `0600`) |
| `agent-iphone observe [--som] [--grid] [--elements-mode auto\|ax\|hybrid\|vision\|ocr\|none]` / `screenshot` | `phone_observe` | Screenshot + AetherUI/OCR/SoM `@eN` refs + switch `[ON/OFF]` badges + diff + `--wait-stable` |
| `agent-iphone canvas [observe\|act\|status]` / `observe --canvas --devices ...` | `phone_canvas` | Multi-device auto-tiling composite observation & failure-isolated batch actions |
| `agent-iphone act` / `tap` / `swipe` / `launch` / `type` / `key` / `button` / `home` / `open-url` / `app` | `phone_act` | Selector/ref/coord tap (`--hold`), directional/coord swipe, `act scroll` / `act pinch` / `act ax_press` / `act slider`, verified `type`, keys, buttons, app lifecycle |
| `agent-iphone batch <file-or-json> [--args-json JSON] [--continue-on-error] [--list-elements-at-end]` | `phone_batch` | Multi-step action/sleep/observe or declarative flow steps (`read_list`, `assert`, `when`) in one session — see [Batch flows](#batch-flows) |
| `agent-iphone script [--code JS\|--name NAME\|--show NAME]` / `scripts` | `phone_script` | Run inline or saved QuickJS automation scripts with sandboxed host calls |
| `agent-iphone record start\|stop\|status\|clip [--output FILE] [--max-seconds S]` | `phone_record` | Native HEVC MP4 screen recording without `ffmpeg` |
| `agent-iphone syslog start\|read\|stop\|status [--grep REGEX] [--max N]` | `phone_syslog` | Resident phone log ring buffer with `seq` cursor and filters |
| `agent-iphone dnd [status]` | `phone_dnd` | Inspect Do Not Disturb / Focus status |
| `agent-iphone ddi [status\|mount]` | — | Inspect or personalize & auto-mount Cryptex Developer Disk Images |
| `agent-iphone lock status\|acquire\|wait\|release` | `phone_control_lock` | Inspect, acquire, event-driven wait (`--auto-acquire`, FIFO), or release exclusive control lock |
| `agent-iphone wait` | `phone_wait` | Wait for text, gone text, or screen change (multi-predicate AND) |
| `agent-iphone wait-auth` | `phone_wait_auth` | Wait for Face ID / PIN / manual auth completion and screen settle |
| `agent-iphone fill-secret --handle <URI>` | `phone_fill_secret` | Zero-touch secret injection via opaque handle (`env://`, `vault://`, `keychain://`) over HID only |
| `agent-iphone unlock --passcode <handle>` | — *(CLI-only)* | Unlock a Home button (Touch ID) iPhone with an operator-held numeric passcode from an opaque secret handle (`env://VAR`, `keychain://...`); a rejected passcode is never retried |
| `agent-iphone wait-ready` *(alias: `watch-ready`)* | `phone_wait_ready` | Wait without screenshots for lock free + unlocked + unpaused + foreground departure from specified apps (optional `--auto-acquire`) |
| `agent-iphone stop` / `resume` | `phone_pause` *(releases HID only; `stop`/`resume` are CLI-only)* | Manually stop/resume AI control for human takeover (`resume` clears all legacy locks) |
| `agent-iphone serve-mirror [--bind 127.0.0.1:8765] [--allow-remote-approval]` | — | Loopback Web Live Mirror with One-Click Take Over, Privacy Curtain & optional Passkey approvals |
| `agent-iphone models [status\|download\|download-aether\|install-aether\|verify\|clear]` | — | Inspect, SHA-256-verify, download (`--variant dual\|nano\|s\|pro\|omega-s\|omega-pro`), install, or clear ONNX OCR + `minpeter/aether` UI detector models |
| `agent-iphone daemon start\|status\|sleep\|stop [--detach]` | — | Persistent tunnel, keep-awake, and cross-platform IPC daemon |

---

## Batch flows

`batch` (CLI) and `phone_batch` (MCP) accept a JSON array of steps. Every step is either a
`PhoneAction` (`tap`, `type`, `launch`, …) or one of the declarative flow steps below, and all
steps run in one device session. `{{arg}}` values come from `args` / `--args-json`; `{{name.path}}`
values come from variables captured earlier in the same flow.

| Step | Purpose | Key fields |
| --- | --- | --- |
| `sleep` | Pause the flow | `seconds` / `duration` (default `0.5`, clamped `0..=60`) |
| `observe` | Full screenshot + OCR/SoM observation | any `observe` option (`elements_mode`, `som`, `include_image`, …) |
| `read_list` | AX snapshot as an ordered `@eN` list (read-only) | `role`, `label`, `exact`, `app_only`, `include_offscreen`, `full`, `limit`, `max_age_ms`, `store` |
| `assert` | Fail the step with `ASSERT_FAILED` unless a condition holds | `label`, `text`, `identifier`, `role`, `ref`, `gone_label`, `gone_text`, `count_gte`, `exact`, `timeout`, `interval` |
| `when` | Run `then` when the condition holds, else `else` | `condition` (same predicate fields) or inline predicate, `then`, `else`, `timeout` |

`read_list` hands out refs in accessibility-tree order, which is **not** the same numbering as an
`observe --som` capture. Within the same flow a later `tap` / `press` step may use
`{"ref": "@e3"}`: the ref is resolved against that AX snapshot (label → identifier → point
coordinates) instead of being treated as an observation ref.

```bash
agent-iphone --allow-control batch '[
  {"action": "read_list", "store": "rows"},
  {"action": "assert", "label": "Wi-Fi", "timeout": 5},
  {"action": "when", "condition": {"label": "Wi-Fi"},
   "then": [{"action": "tap", "label": "Wi-Fi"}, {"action": "read_list", "store": "inner"}],
   "else": [{"action": "home"}]},
  {"action": "assert", "text": "{{inner.elements.0.label}}"}
]'
```

Behavior notes:

- `stop_on_error`: MCP defaults to `true`; the CLI stops at the first failing step unless
  `--continue-on-error` is passed. A failing `assert` halts the rest of the flow by default.
- Failure envelopes name the step: `{"step": 2, "error": {"error": "ASSERT_FAILED", "details": {...}}}`,
  and the batch payload reports `ok: false` with `steps_executed` equal to the number of steps that ran.
- `when` nesting is capped at `FLOW_MAX_DEPTH` (8) and reports `FLOW_DEPTH_EXCEEDED`; use `script`
  for loops.
- Flow steps are read-only, so `read_list` / `assert` / `when` need no `--allow-control` — only the
  mutating actions inside a branch do.

---

## FAQ & Troubleshooting

**Why does `agent-iphone` require iOS 27+?**
Apple's CoreDevice remote `DisplayService` (screen capture/stream auth gate) and `UniversalHIDService` (touchscreen & keyboard injection over RSD) were introduced in iOS 27. Older iOS versions return CoreDevice error `9021` or lack these services.

| Symptom | Fix |
| --- | --- |
| CoreDevice error `9022` (media in use) | Close Camera / Voice Memos on the iPhone, or run `agent-iphone doctor --reset-stream` |
| iPhone Camera / Voice Memos blocked during HID session | Active HID input holds `DisplayService` (lazily opened only on `act`, auto-released after 45s idle; `snapshot`/`observe` never locks Camera). Run `agent-iphone lock release` or `agent-iphone daemon sleep` (or `agent-iphone daemon stop`) to release immediately without latching a manual stop |
| `DEVICE_NOT_FOUND` on Linux with the iPhone plugged in | Run `agent-iphone doctor` and read `checks.mux`. With `backend: embedded` the muxer is running and the device node is likely unreadable by your user — install `contrib/90-agent-iphone.rules` and re-plug. To fall back to a running system daemon instead, set `AGENT_IPHONE_MUX=system` |
| Pairing prompt never appears | Pair once over USB while the phone is unlocked; records land in `~/.config/agent-iphone/pair-records/`. `agent-iphone connect pair` caches the no-root Wi-Fi RemotePairing record |
| No cached RemotePairing record for Wi-Fi | Plug in over USB once and run `agent-iphone connect pair` |
| Developer Disk Image not mounted | Run `agent-iphone doctor --device` to inspect the 4-stage DDI preflight code (`DDI_NOT_MOUNTED` / `DDI_TOO_OLD`) and run `agent-iphone ddi mount` while unlocked over USB |
| `@eN` elements empty | Install `tesseract` + language data (e.g. `tesseract-ocr-eng`), or pass `--grid` / `point_coords=true` |

**Real-device field notes (learned the hard way)**

- **Coordinates are always device pixels.** `phone_observe` returns 1179x2556-style pixel geometry and OCR `bounds` in the same space; `point_coords=true` only changes the *inline preview* to 393x852 points. Do not feed the preview's point coordinates back into `phone_act` — multiply by the display scale (3x on iPhone 16 Pro) or use `coord_space="point"` explicitly.
- **The on-screen keyboard may not appear while the HID stream is alive.** iOS treats the CoreDevice `UniversalHIDService` session as a hardware keyboard, so text fields can be focused with no software keyboard. Call `phone_pause` over MCP, `agent-iphone lock release`, or `agent-iphone wait-auth` (or wait out the 45s idle-stream timeout) to immediately detach the virtual HID keyboard and restore the iOS software keyboard without stopping the daemon or latching a persistent manual stop. (Use human-only `agent-iphone stop` / `agent-iphone resume` only when you intentionally want to halt all AI mutations until manual local resume.)
- **Alerts can go stale.** A system alert (password sheet, share sheet) held open across backgrounding/app relaunch can render dimmed and ignore taps. Terminate and relaunch the owning app instead of retrying taps.
- **Photos search does not index image text.** `Emergency Kit` style text inside screenshots is not findable via Photos search on iOS 27; use the "Recently Saved" album (`모음 > 최근 저장된 항목`) or the library grid.
- **`push` host paths are confined.** The local path must live inside the agent-iphone runtime directory (`~/.cache/agent-iphone` by default); anything else is rejected with `PATH_NOT_ALLOWED` rather than uploading arbitrary host files. Copy the file into the runtime directory first (or set the runtime dir explicitly).
- **App-container file access is restricted.** `phone_push`/`phone_pull` work out of the box with `--domain temporary` (`/private/var/tmp/com.apple.CoreDevice`). App/group container domains return `ContainerLookupErrorDomain` (code `2` unknown bundle, `7` group) unless the device reports the app as a developer app. `agent-iphone apps` now exposes `isDeveloperApp` → `developer_app` and `isContainerAccessible` → `container_accessible`; only `container_accessible: true` (development-signed, host-installed) apps can be read with `--domain appDataContainer --identifier <bundle>`.
- **AFC (`--transport afc`) works over USB lockdown or Wi-Fi RSD.** It maps to `/var/mobile/Media` (DCIM, Books, Downloads) and streams large files via USB lockdown when paired or via `com.apple.afc.shim.remote` over a RemotePairing RSD tunnel.
- **Hardware screenshot combo is not reliable over Indigo HID.** Sending `volume_up` + `lock` as two Indigo button events does not trigger the iOS screenshot (and can risk a lock press if timing is off). Use host-side `agent-iphone observe` instead; a device-side screenshot action is not implemented.
- **Home-screen layout works over USB lockdown or Wi-Fi RSD.** `agent-iphone icons` uses `com.apple.springboardservices` over USB lockdown or `com.apple.springboardservices.shim.remote` over a Wi-Fi RSD session. The state is ordered by page/slot and includes apps, widgets (and widget stacks), and folder children, without coordinates; use `observe` for tap targets.
- **Two DTX accessibility services exist — `remoteAXService` exposes native frames, `remoteserver` does not.** Earlier versions only talked to `com.apple.accessibility.axAuditDaemon.remoteserver.shim.remote`, where attribute queries for `Frame`/`AXFrame` return nil. `agent-iphone read` (`phone_read`) now subscribes to `com.apple.accessibility.axAuditDaemon.remoteAXService` (`clientNeedsAccessibility:` + `processDataFromHost:`), which delivers a full screen tree dump with exact logical-point frames, roles, values, traits, and second-pass identifiers over USB or Wi-Fi RSD in ~1.2s. `agent-iphone act ax_press` (`phone_act(action="ax_press", ...)`) resolves matching AX elements by selector, label, or identifier from `remoteAXService` and dispatches verified HID taps.

---

## Tested Devices & Distros

| Device | iOS Version | Linux Distro & Arch | Transport | Status |
| --- | --- | --- | --- | --- |
| iPhone 16 Pro (`iPhone17,3`) | iOS 27.2.1 | Arch Linux (x86-64) | USB & No-Root Wi-Fi | Verified |

*Tested on another iPhone model or Linux distro? Open a [Device Report](.github/ISSUE_TEMPLATE/device-report.yml) or PR to add a row!*

---

## Development & Tests

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --bin agent-iphone --bin agent-iphone-mcp
```

CI builds and tests the 6-crate workspace across Linux x86_64 (Tesseract + QuickJS), macOS arm64 (native Apple Vision OCR + QuickJS), and Windows x86_64 (Named Pipe IPC + QuickJS). Code Mode TypeScript declarations are bundled in [`docs/phone.d.ts`](docs/phone.d.ts).

---

## Acknowledgements & Prior Art

- [`jkcoxson/idevice`](https://github.com/jkcoxson/idevice) (MIT) — Pure-Rust CoreDevice RemoteXPC, userspace RSD tunnels, DisplayService, HID, Pasteboard, AppService, AFC, Syslog, and DDI protocol implementation powering this workspace.
- [`HyunSeob/iphone-cli`](https://github.com/HyunSeob/iphone-cli) (MIT) — Ported/adapted MIT-licensed implementations for `remoteAXService` tree dumps (`ax_archive.rs`, `ax_tree.rs`, `remote_ax.rs`), selector matching (`selector.rs`), pure-Rust HEVC MP4 muxing (`mp4.rs`), and parity fixtures (`tests/fixtures/iphone_cli/*`) — all of which remain under the MIT License (see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES)); also architectural/CLI UX inspiration for independently implemented `done`/`not_sent`/`unknown` outcome semantics, verified pasteboard typing & clipboard restore, two-finger pinch/rotate, resident syslog capture, Control Center DND, device doctor checks, and QuickJS scripting.
- [`govijr/agent-phone`](https://github.com/govijr/agent-phone) — Inspiration for the `phone_observe` / `phone_act` / `@eN` element-ref and stale-screen guard interface.
- [`callstack/agent-device`](https://github.com/callstackincubator/agent-device) — Inspiration for CLI verb ergonomics, `SKILL.md`, and structured recovery hints.
- Note on pairing compatibility: `agent-iphone` can read existing `pymobiledevice3` RemotePairing `.plist` files (`remote_<UDID>.plist`) so users do not have to re-pair over USB.

## Trademarks

Apple, iPhone, iPad, iOS, macOS, and Xcode are trademarks of Apple Inc., registered in the U.S. and other countries. `agent-iphone` is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Apple Inc.

## License

`agent-iphone` is dual-licensed under the **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)** and a **Commercial License**, with essential `HyunSeob/iphone-cli`-derived components remaining under the **MIT License**:

| Scope | License | Summary |
| --- | --- | --- |
| All workspace crates (`agent-iphone-mux`, `agent-iphone-protocol`, `agent-iphone-vision`, `agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone-cli`) | **[AGPL-3.0-only](LICENSE)** | Strong copyleft open source. Derivative works and network/hosted/SaaS services interacting with users over a network must disclose complete corresponding source code under `AGPL-3.0-only`, or obtain a separate commercial license. |
| `crates/agent-iphone-protocol/src/{ax_archive.rs,ax_tree.rs,mp4.rs,remote_ax.rs}`, `crates/agent-iphone-core/src/selector.rs`, `tests/fixtures/iphone_cli/*` | **[MIT](LICENSE-MIT)** | All [`HyunSeob/iphone-cli`](https://github.com/HyunSeob/iphone-cli)-derived modules and parity test fixtures remain under the MIT License (`Copyright (c) 2026 HyunSeob`; see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES)). |

For commercial licensing inquiries (to embed or operate `agent-iphone` in proprietary products or hosted services without AGPL-3.0 source disclosure), open a discussion or contact `Woonggi Min (minpeter)` via [GitHub](https://github.com/minpeter). See [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES) for full third-party attributions.

> **Contributions:** Contributions to MIT-licensed files are accepted under the MIT License. By submitting a pull request to `AGPL-3.0-only`-licensed code, you grant `Woonggi Min (minpeter)` a perpetual, worldwide, irrevocable license to distribute your contribution under both `AGPL-3.0-only` and commercial licenses.
