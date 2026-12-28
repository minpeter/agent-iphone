# Lifecycle, Keep-Awake & Multi-Device Guide

This guide walks through the full operational lifecycle of `agent-iphone` — from **first unlock and USB-to-Wi-Fi onboarding**, through **non-intrusive keep-awake and human handoff**, to **clean session teardown** and **running iPhone + iPad daemons side by side**.

---

## 1. End-to-End Flow (First Unlock → Persistent Wireless Operation)

```mermaid
flowchart TD
    Start["0. Device Locked (Lock Screen)"] --> Unlock1["1. First Unlock (Human: Face ID or Passcode)"]

    subgraph Onboarding["Phase A. One-Time USB Onboarding"]
        Unlock1 --> Trust["2. Connect USB and Tap Trust (usbmuxd pairing saved)"]
        Trust --> DevMode["3. Enable Developer Mode (Settings -> Privacy & Security -> Restart)"]
        DevMode --> DDI["4. Mount DDI and Pair Wi-Fi (ddi mount / connect pair)"]
        DDI --> Unplug["5. Unplug USB (No-Root Wi-Fi RSD Ready)"]
    end

    subgraph Daemon["Phase B. Daemon Startup and Session Entry"]
        Unplug --> StartDaemon["6. Start Persistent Daemon (agent-iphone --allow-control daemon start)"]
        StartDaemon --> IdleInit["7. DaemonIdle (PowerAssertion 120s ON / IndigoHID OFF)"]
        IdleInit --> Acquire["8. lock acquire (or first Active RPC: read / observe / wait-auth)"]
        Acquire --> CheckLock{"Device locked?"}
        CheckLock -->|"Yes"| WaitUnlock["8a. Ask User to Unlock + wait-auth --until-unlocked"]
        WaitUnlock --> Engaged["9. Keep-Awake Active (IndigoHID 0x0C/0x00 every 12s)"]
        CheckLock -->|"No"| Engaged
    end

    subgraph Operation["Phase C. Multi-Turn Work, Proactive Lock Release, and Explicit End"]
        Engaged --> ReadLoop["10A. Read-Only (read / find / observe: Camera and Keyboard untouched)"]
        Engaged --> ActLoop["10B. Input (act / batch / script: DisplayService + Virtual HID ON)"]
        ActLoop --> PauseAuth["11. Human Handoff (wait-auth or MCP phone_pause: Keyboard and Face ID restored, 12s keep-awake stays ON)"]
        PauseAuth -->|"Auth settled (or CLI resume if human ran stop)"| Engaged
        ReadLoop --> TaskDone["12. Task Finished (Agent Proactive): Stop record/syslog/dnd -> lock release"]
        ActLoop --> TaskDone
        TaskDone --> BetweenTurns["13. Between Turns: Lock Free, Keyboard/Camera Restored, Keep-Awake STILL ON"]
        BetweenTurns -->|"Next user turn (no re-unlock!)"| Acquire
        BetweenTurns -->|"User explicitly says End Session"| ExplicitEnd["14. Explicit End: lock release --end-keep-awake or daemon sleep"]
        ExplicitEnd --> Slept["15. Session Ended (session_engaged=false, paused unchanged)"]
        Slept --> AutoLock["16. Normal iOS Auto-Lock Turns Screen OFF (PowerAssertion keeps RSD tunnel warm)"]
        AutoLock -->|"New session later"| Acquire
    end
```

---

## 2. Session Timeline (User ↔ Agent ↔ Daemon ↔ Device)

```mermaid
sequenceDiagram
    participant U as Human
    participant A as AI Agent
    participant D as agent-iphone Daemon
    participant P as iPhone / iPad

    Note over D,P: T+0s DaemonIdle (PowerAssertion 120s ON / IndigoHID OFF / Screen Locked)

    U->>A: T+0s Request device task
    A->>D: T+1s lock acquire (owner, reason, ttl)
    D-->>A: Lock granted (session_engaged=true, stream_sleeping=true)
    Note over D,P: IndigoHID 12s keep-awake starts without opening DisplayService or Virtual HID

    A->>D: T+2s status
    D-->>A: locked = true
    A->>U: T+2s Please unlock the device
    A->>D: wait-auth --until-unlocked
    U->>P: T+8s Unlock with Face ID / Passcode
    P-->>D: locked = false
    D-->>A: Device unlocked

    loop Every 12s while session_engaged=true
        D->>P: IndigoHID Consumer Control (0x0C/0x00) resets GlobalBacklightIdleTimer
    end

    A->>D: T+10s read / find / observe
    D->>P: remoteAXService / ScreenCaptureService (Camera and Software Keyboard remain free)

    A->>D: T+12s act / batch (touch or typing)
    D->>P: Lazy-open DisplayService + UniversalHIDService
    Note over P: Software keyboard hidden and Camera gate held while HID stream is active

    opt Face ID / PIN / 2FA prompt during task
        A->>D: T+25s wait-auth
        D->>P: sleep_stream() -> Software Keyboard and Face ID restored (12s keep-awake continues)
        U->>P: T+32s Complete authentication
        D-->>A: Post-auth screen settled -> resume task
    end

    A->>D: T+45s Task 1 done -> stop started record / syslog / dnd
    A->>D: T+46s Proactive lock release (end_keep_awake=false)
    D->>P: T+46s sleep_stream() -> Software Keyboard and Camera restored IMMEDIATELY
    Note over D,P: Lock is free for other agents, while IndigoHID 12s keep-awake STAYS ON for follow-up turns
    A-->>U: T+47s Report Task 1 complete

    U->>A: T+80s Follow-up Task 2 (device is still unlocked!)
    A->>D: T+81s lock acquire -> read / act -> proactive lock release
    A-->>U: T+95s Report Task 2 complete

    U->>A: T+110s User explicitly says: End session
    A->>D: T+111s lock release --end-keep-awake (or daemon sleep)
    D->>P: T+111s _session_engaged=false + sleep_stream() (paused stays false)
    Note over P: IndigoHID 12s stops immediately -> normal iOS Auto-Lock (e.g. 30s) turns screen OFF at T+141s
    Note over D,P: PowerAssertion 120s keeps RSD tunnel warm for the next session
```

---

## 3. Daemon State Machine & Hardware Side-Effects

```mermaid
stateDiagram-v2
    [*] --> Locked: Device boot or iOS Auto-Lock
    Locked --> DaemonIdle: Human unlocks + daemon start
    DaemonIdle --> AwakeReadOnly: lock acquire or Active RPC (read / observe / resume)
    AwakeReadOnly --> AwakeControl: Input RPC (act / batch / tap / type)
    AwakeControl --> PausedOrWaitAuth: pause or wait-auth
    AwakeReadOnly --> PausedOrWaitAuth: pause or wait-auth
    PausedOrWaitAuth --> AwakeReadOnly: CLI resume or wait-auth settled
    AwakeControl --> AwakeReadOnly: proactive lock release or idle_stream_timeout (45s) — restores keyboard/Camera, keeps keep-awake ON
    AwakeReadOnly --> DaemonIdle: explicit end (--end-keep-awake / daemon sleep) or optional idle_keep_awake_timeout
    AwakeControl --> DaemonIdle: explicit end (--end-keep-awake / daemon sleep) or optional idle_keep_awake_timeout
    DaemonIdle --> Locked: iOS Auto-Lock timer expires
    Locked --> AwakeReadOnly: wait-auth --until-unlocked completes
```

| State | Screen Keep-Awake (IndigoHID 12s) | Tunnel Keep-Alive (PowerAssertion 120s) | `DisplayService` / Camera Gate | Virtual HID Keyboard (Hides iOS Keyboard) | How You Enter It |
| --- | :---: | :---: | :---: | :---: | --- |
| **Locked** | OFF (already locked) | ON (if daemon running) | OFF | OFF | Boot or iOS Auto-Lock after idle/release |
| **DaemonIdle** | **OFF** (`session_engaged: false`) | ON | **OFF** | **OFF** | Fresh `daemon start`, explicit `lock release --end-keep-awake` / `daemon sleep`, or optional `idle >= IDLE_KEEP_AWAKE_TIMEOUT` |
| **AwakeReadOnly** | **ON** (12s backlight reset) | ON | **OFF** | **OFF** | `lock acquire`, `read`, `find`, `observe`, `resume`, `wait-auth --until-unlocked`, or proactive `lock release` between turns |
| **AwakeControl** | **ON** (12s backlight reset) | ON | **ON** | **ON** | First `act`, `batch`, `tap`, `type`, `scroll`, `pinch` |
| **PausedOrWaitAuth** | **ON** (12s backlight reset) | ON | **OFF** | **OFF** | `pause` or `wait-auth` (restores Face ID + software keyboard while preventing dim/lock) |

### Why two separate keep-awake mechanisms exist on iOS 27

1. **`PowerAssertionService` (every 120s)**: holds `AMDPowerAssertionTypeWirelessSync` and `PreventUserIdleSystemSleep` so the Wi-Fi/USB RSD tunnel stays alive. iOS 27 rejects display power assertions over CoreDevice (`InvalidRequest`), so `PowerAssertionService` alone cannot stop the screen from auto-locking.
2. **`IndigoHIDService` (`0x0C/0x00`, every 12s)**: sends a non-intrusive Consumer Control Unassigned pulse that resets `com.apple.springboard.GlobalBacklightIdleTimer` directly in `backboardd`/`SpringBoard` — **without** opening `DisplayService`, **without** attaching a virtual HID keyboard, and **without** injecting `UIEvent` presses into foreground apps.
   - As a result, you do **not** need to set iOS `Settings → Display & Brightness → Auto-Lock → Never`! Keeping normal Auto-Lock (e.g. `30s` or `1m`) protects battery whenever the daemon is idle or disconnected, while `agent-iphone` keeps the screen awake for the exact duration of each active session.

---

## 4. Two Independent Idle Timers (`IDLE_STREAM` vs `IDLE_KEEP_AWAKE`)

Stream/HID recovery and machine-wide screen keep-awake are intentionally decoupled so a crashed client cannot leave your iOS keyboard or Camera stuck, while multi-turn / cross-session handoffs never unexpectedly auto-lock:

| Variable | Default | What It Controls | Typical Setting |
| --- | :---: | --- | --- |
| `AGENT_IPHONE_IDLE_STREAM_TIMEOUT` | `45` (seconds) | Auto-sleeps `DisplayService` + virtual HID keyboard after inactivity if a session exits without calling `lock release`. **Does not stop IndigoHID screen keep-awake.** | Keep at `45` (or `0` to disable stream auto-sleep) |
| `AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT` | `0` (disabled) | Optional battery safety net that stops machine-wide IndigoHID screen keep-awake (`session_engaged: false`) after extended inactivity. When `0`, keep-awake ends **only** on explicit `lock release --end-keep-awake` or `agent-iphone daemon sleep`. | `0` for explicit-end-only multi-session workflows, or e.g. `1800`–`3600` as an unattended safety net |

> **Inspect live state at any time**: `agent-iphone daemon status` reports `keep_awake`, `session_engaged`, `idle_stream_timeout_s`, `idle_keep_awake_timeout_s`, `stream_sleeping`, `hid_active`, `paused`, `idle_seconds`, `control_lock`, and `heartbeat_ok`.

---

## 5. One-Time USB Onboarding Checklist (iPhone & iPad)

Run once per physical iOS/iPadOS 27+ device:

1. **Connect over USB**, unlock the device, and tap **Trust This Computer**.
2. **Enable Developer Mode**: `Settings → Privacy & Security → Developer Mode → ON → Restart` and enter the device passcode after reboot.
3. **Verify host + 4-stage DDI preflight**:
   ```bash
   agent-iphone doctor --device
   agent-iphone ddi mount
   ```
   *(Inspects pairing, Developer Mode, mounted DDI build compatibility `DDI_TOO_OLD`/`DDI_NOT_MOUNTED`, OCR/AetherUI readiness, and live RSD service inventory.)*
4. **Save promptless Wi-Fi RemotePairing record**:
   ```bash
   agent-iphone connect pair
   ```
   This saves `~/.local/share/pymobiledevice3/remote_<UDID>.plist`.
5. **Confirm wireless readiness** (unplug USB, find the device's LAN IP in `Settings → Wi-Fi`, and test):
   ```bash
   agent-iphone --udid <UDID> --transport wifi --wifi-host <DEVICE_IP> doctor --device
   ```

---

## 6. Multi-Device Persistent Setup (iPhone + iPad via `systemd --user`)

You can run independent persistent daemons for an iPhone and an iPad on the same Linux host by giving each instance its own `AGENT_IPHONE_RUNTIME_DIR`, `AGENT_IPHONE_SOCKET`, `AGENT_IPHONE_UDID`, and `AGENT_IPHONE_WIFI_HOST`.

### 1) Install the templated user unit

```bash
mkdir -p ~/.config/systemd/user ~/.config/agent-iphone
cp contrib/agent-iphone@.service ~/.config/systemd/user/agent-iphone@.service
```

### 2) Create one env file per device

`~/.config/agent-iphone/iphone.env`:
```ini
AGENT_IPHONE_UDID=00008140-0000000000000001
AGENT_IPHONE_WIFI_HOST=192.0.2.14
AGENT_IPHONE_IDLE_STREAM_TIMEOUT=45
# Optional: auto-stop machine-wide keep-awake after inactivity (0 = explicit end only)
AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT=0
```

`~/.config/agent-iphone/ipad.env`:
```ini
AGENT_IPHONE_UDID=00008101-0000000000000002
AGENT_IPHONE_WIFI_HOST=192.0.2.9
AGENT_IPHONE_IDLE_STREAM_TIMEOUT=45
AGENT_IPHONE_IDLE_KEEP_AWAKE_TIMEOUT=0
```

### 3) Enable and start both daemons

```bash
systemctl --user daemon-reload
systemctl --user enable --now agent-iphone@iphone.service agent-iphone@ipad.service
```

### 4) Target a specific device from CLI or MCP

**CLI**:
```bash
# Check both daemons
AGENT_IPHONE_SOCKET="$XDG_RUNTIME_DIR/agent-iphone-iphone/daemon.sock" agent-iphone daemon status
AGENT_IPHONE_SOCKET="$XDG_RUNTIME_DIR/agent-iphone-ipad/daemon.sock"   agent-iphone daemon status

# End a session cleanly on iPad
AGENT_IPHONE_SOCKET="$XDG_RUNTIME_DIR/agent-iphone-ipad/daemon.sock"   agent-iphone daemon sleep
```

**MCP** (register separate servers pointing at each device's socket & runtime dir):
```json
{
  "mcpServers": {
    "agent-iphone": {
      "command": "agent-iphone-mcp",
      "args": ["--allow-control"],
      "env": {
        "AGENT_IPHONE_RUNTIME_DIR": "/run/user/1000/agent-iphone-iphone",
        "AGENT_IPHONE_SOCKET": "/run/user/1000/agent-iphone-iphone/daemon.sock"
      }
    },
    "agent-ipad": {
      "command": "agent-iphone-mcp",
      "args": ["--allow-control"],
      "env": {
        "AGENT_IPHONE_RUNTIME_DIR": "/run/user/1000/agent-iphone-ipad",
        "AGENT_IPHONE_SOCKET": "/run/user/1000/agent-iphone-ipad/daemon.sock"
      }
    }
  }
}
```

### iPad Field Notes

- **Landscape touch coordinates**: On iPadOS in landscape orientation, raw pixel taps can be rotated 90° relative to the portrait touch digitizer axis. Prefer portrait orientation or AX selector actions (`read` / `act tap --selector ...`) when driving an iPad.
- **No `Auto-Lock → Never` required**: Both iPhone and iPad support the 12s `IndigoHIDService` keep-awake heartbeat, so leaving iOS/iPadOS Auto-Lock at `30s`–`2m` works cleanly with `lock acquire` → work → `lock release`.

---

## 7. Quick Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `CONTROL_DISABLED` even after starting the daemon (or passing `--allow-control` once) | Control is enforced independently at both the daemon and each mutating CLI/MCP invocation (check `details.gate`: `daemon_only`, `client_only`, `both`, or `client_no_daemon`) | Start the daemon with `--allow-control` (`agent-iphone daemon stop && agent-iphone --allow-control daemon start --detach`) **and** pass `--allow-control` on mutating commands (or set `AGENT_IPHONE_ALLOW_CONTROL=1` / `$env:AGENT_IPHONE_ALLOW_CONTROL="1"` once for both) |
| Software keyboard missing / Camera blocked after an agent finishes | Agent did not release lock or ran ad-hoc commands without `lock` | Call `agent-iphone lock release` (restores keyboard/Camera immediately while keeping screen awake) or `agent-iphone daemon sleep` |
| Screen stays on after you explicitly finished with the device | Only proactive `lock release` ran (which preserves keep-awake for follow-up turns) | Run `agent-iphone daemon sleep` or `agent-iphone lock release --end-keep-awake` (MCP: `phone_control_lock(operation="release", end_keep_awake=True)`) |
| `PAUSED_BY_HUMAN` on next task | `agent-iphone stop` (or legacy CLI alias `agent-iphone pause`) was used instead of `lock release` / `daemon sleep` (note: MCP `phone_pause` only releases virtual HID and does not latch `PAUSED_BY_HUMAN`) | Operator runs `agent-iphone resume` from terminal; use `lock release` or `daemon sleep` for normal task completion |
| `CONTROL_LOCKED` | Another session holds the device lock | Run `agent-iphone lock status` to see owner/reason/expiry, or wait automatically with `agent-iphone --allow-control lock wait --auto-acquire --reason "..."` / `agent-iphone --allow-control wait-ready --auto-acquire --reason "..."` (MCP: `phone_control_lock(operation="wait", auto_acquire=True, ...)` or `phone_wait_ready(auto_acquire=True, ...)`) |
| Device locked (`locked: true`) | Screen locked before session started or after idle sleep | Ask human to unlock and wait via `agent-iphone wait-auth --until-unlocked` |
| CoreDevice error `9022` (media in use) | Camera/Voice Memos active or stale `DisplayService` stream | Close Camera/Voice Memos on device or run `agent-iphone doctor --reset-stream` |
