# Changelog

## 0.5.3 - 2026-12-29

### Sibling-Audit Protocol, WDA, Lock-State & Log-Parser Hardening

- **iOS Lock-Screen & Control Center Classification (`lockstate.rs`, `#61`)**:
  - Scoped heuristic lock-screen signals by `app_pid` (ignoring non-SpringBoard apps such as Settings and Safari while keeping SpringBoard/lock-screen surfaces active even when background apps are listed, and ignoring non-positive Android `pid == 0` placeholders).
  - Kept Control Center suppression scoped strictly to the ambiguous `flashlight && camera` pair (never overriding explicit CoverSheet/passcode/orb identifiers or unlock prompts), tightened Control Center detection to require an explicit CC identifier or at least two distinct module labels, added real iPhone 16 Pro lock-screen orb identifiers (`flashlight-orb-button`, `system-orb-button-*`), and stopped treating empty bundle IDs as SpringBoard.
- **WDA Session Recovery, Single-Flight Creation & Fail-Closed `clear=true` (`backend.rs`, `#61`)**:
  - Hardened `WdaHttpBackend` stale-session retry to match only structured HTTP `404` + W3C `invalid session id` (or exact legacy `404` `Session does not exist` with no `value.error`), eliminating duplicate dispatch on HTTP `500` or `404 unknown command`.
  - Serialized concurrent WDA session creation (`session_create_lock` + compare-and-replace `recreate_session_if_stale`) and bounded `/wda/locked` health probes to `connect_timeout` (5s).
  - Implemented fail-closed `clear=true` via `/element/active` + `POST /element/{id}/clear` before `/wda/keys`, returning `WDA_CLEAR_FAILED` (with `outcome: "unknown"` on post-dispatch transport/timeout errors) instead of silently appending/submitting, and re-fetching `/element/active` if the session expires between lookup and clear.
- **Android ADB Trust/Window, `simctl` Compact Logs, Pasteboard Budget & Live Activity Dedup (`driver.rs`, `session.rs`, `live_activity.rs`, `#61`)**:
  - Anchored `dumpsys trust` `(current)` parsing across wrapped continuation lines, preferred `KeyguardStateMonitor.mIsShowing` over cached `KeyguardServiceDelegate.showing`, ran `AndroidAdbDriver::status()` probes concurrently with `tokio::join!`, and added `dumpsys window` fallback when `dumpsys window policy` has no lock state.
  - Tightened `simctl` compact log header parsing to accept optional timezone suffixes and process names containing spaces while keeping timestamped continuation lines attached to the prior entry.
  - Added stale pasteboard connection recovery with bounded reconnect headroom (`(remaining / 2).min(2s)`) so HID ASCII fallback is never starved, preserved multi-line Live Activity subtitles with title-containment deduplication, and aligned `kill-switch` CLI/docs wording (`--trip` disabled; operator-only `--reset` active).

## 0.5.2 - 2026-12-28

### Zero-Touch Secret Injection on OS Auth Surfaces & Case-Insensitive Binding Scope Matching

- **Remove Hardcoded OS Authentication Surface Blocklist (`#59`)**:
  - Removed hardcoded `ALWAYS_BLOCKED_IOS_AUTH_BUNDLES` (`com.apple.springboard`, `com.apple.authkitui`, `com.apple.localauthentication`, `com.apple.credentialproviderextension`) and the `BLOCKED_SENSITIVE_APP` refusal path from `agent-iphone-core` (`secrets.rs`, `eval_harness.rs`, `flows.rs`, `service.rs`) and `agent-iphone-cli` (`main.rs`).
  - `fill_secret` / `phone_fill_secret` now succeeds on iOS system authentication sheets (such as Apple account unlock password prompts under `com.apple.springboard`) when no operator `secret_bindings.toml` restricts them, while preserving full secret hygiene (`ZeroizingSecret`, `EphemeralSecretScrubber`, HID-only injection, and zero plaintext in logs/MCP outputs) and opt-in operator `secret_bindings.toml` scope checks (`SECRET_SCOPE_DENIED` / `SECRET_FIELD_NOT_SECURE`).
  - Fixed case-insensitive handle URI matching in `OperatorSecretBindings::resolve_scope` so mixed-case handles (e.g. `op://Credentials/.../password`) match configured operator binding patterns reliably.
  - Added static guardrails in `scripts/check-layers.py` and `AGENTS.md` to prevent reintroducing hardcoded sensitive-app or OS-auth blocklists.

## 0.5.1 - 2026-12-28

### Safety & Protocol Hardening, Vision Tile/Fusion/Ref Upgrades, Detached Daemon Isolation & Draft-First Releases

- **AOD Lock Gate, Unknown-Outcome Wire Contract, Fleet Router & MCP `structuredContent` (`#54`)**:
  - Prevented stale `AxProbeSignal::AvailableUnlocked` snapshots from overriding non-interactive Always-On Display states (`InactiveOn`, `ActiveDimmed`, `Off`) to `Unlocked`, added `EffectiveLockClassification::input_safe()`, and hardened `ensure_input_unlocked_with_preflight` to fail closed on cached lock/AOD telemetry across mutating actions while preserving unlocked `PasswordProtected=true` usability.
  - Preserved `"outcome": "unknown"`, `"retryable": false`, `"side_effect": "uncertain"`, and observe-first hints across `ProtocolError::Timeout`, `IPC_TIMEOUT`, `ACTION_OUTCOME_UNKNOWN`, and post-dispatch `act`/`fill_secret` failures instead of advising blind retry.
  - Fixed `DeviceFleetRouter` split-brain by binding the configured initial UDID so implicit (`None`) and explicit (`Some(udid)`) calls share one `PhoneClient` and session taint state, and added MCP `structuredContent` JSON objects alongside compact single-line `content[0].text`.
  - Pinned `idevice = "=0.1.68"` to guard fresh lockfile resolution against `0.1.69` trait breaks and added `[profile.release]` (`lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`).
- **Protocol DoS Bounds, Scroll-Safe Motion Meter, 2-Tier Syslog, IPC/USB Recovery & QuickJS Limits (`#55`)**:
  - Added cumulative decoded byte budgets (`DEFAULT_MAX_DECODED_BYTES = 16 MiB`), `DecodeLimits`, and `TruncationReport` (`max_depth_hits`, `cycle_hits`) to `ax_archive.rs`, blocking DAG `NSData` fanout OOMs before cloning.
  - Froze `MotionMeter` floor-baseline updates while `frame_is_moving` (with a bounded low-variance static-scene re-anchor guard) so continuous 60Hz scrolling never drifts the floor into false `Settled` transitions.
  - Upgraded `SyslogRingBuffer` to a 2-tier priority ring reserving 25% of capacity/bytes for `error`/`fault`/`critical`/`fatal` entries merged by monotonic `seq` on `read()`.
  - Added Unix IPC live-socket connect probing (`DAEMON_ALREADY_RUNNING`) and `(dev, ino)`-checked shutdown unlink alongside 32 MiB bounded `read_bounded_ipc_line` client reads on both Unix and Windows.
  - Added bulk IN/OUT `TransferError::Stall` recovery (`clear_halt().await` + bounded retry) and `EngineTaskGuard` / `WeakSender` task cleanup in `agent-iphone-mux`.
  - Enforced `rt.set_max_stack_size(1 MiB)` across one-shot and persistent QuickJS REPL VMs, captured core JSON/Object builtins in the shim IIFE, and forced an uncatchable interrupt on `__taint_abort`.
- **1024px Vision Tile Pareto, Leaf-Priority `IoA_ocr` Fusion, Scroll-`dy` Refs, Non-Occluding SoM & Landmark AX DSL (`#56`)**:
  - Lowered `DEFAULT_BUDGET_MAX_DIM` from `1280` to `1024`, fitting `1179×2556` iPhone Pro captures into `472×1024` (`2` OpenAI 512px tiles = 425 tokens vs `6` tiles = 1,105 tokens, `-61.5%` tokens).
  - Enabled `DEFAULT_FUSION_CONTAINMENT_THRESHOLD = 0.75` by default in `FusionOptions` with leaf-priority scoring, multi-line reading-order OCR deduplication/joining, and exact sweep-line `estimate_ax_canvas_coverage()`.
  - Added median+MAD vertical `scroll_dy` compensation and same-row sibling context tiebreaking in `stabilize_element_refs` to prevent cross-row `@eN` swaps on repeated buttons while scrolling.
  - Added small-target non-occluding external anchor search in `draw_som_markup_v2_rgba` and landmark-protected truncation (`Focused > Modal > EditableInput > Chrome > Cta` + ancestor headers) in `ax_dsl.rs`.
- **Windows & Cross-Platform Detached Daemon Isolation (`#57`, fixes `#52`)**:
  - Replaced raw `std::process::Command` in Windows `daemon start --detach` with `windows-spawn` (`PROC_THREAD_ATTRIBUTE_HANDLE_LIST` limiting handle inheritance strictly to `NUL` + optional `daemon.log`, combined with `NO_WINDOW | NEW_PROCESS_GROUP | BREAKAWAY_FROM_JOB` and automatic `ERROR_ACCESS_DENIED (5)` fallback), eliminating Win32-OpenSSH / PowerShell / `cmd /c` pipe hangs and redirected-file sharing locks.
  - Gated `setsid` strictly under `#[cfg(unix)]` with `process_group(0)` + hidden `--detached-child` (`serve_ipc_detached` ignoring `SIGHUP`) fallback on macOS and minimal containers.
  - Hardened Windows Named Pipe binding (`first_pipe_instance(true)` + `reject_remote_clients(true)` on initial bind, `reject_remote_clients(true)` on loop re-arm, deadline-bounded `ERROR_PIPE_BUSY`), added preflight singleton & policy-mismatch (`DAEMON_ALREADY_RUNNING`) detection, 10s readiness deadline with `try_wait()` + `daemon.log` tail diagnostics, silent `daemon stop` `taskkill`/`kill` (`Stdio::null()`, `CREATE_NO_WINDOW`), `CREATE_NO_WINDOW` across background Windows helpers, and Windows `agent-iphone upgrade` (`tar -xf` / `Expand-Archive` + `.old` swap).
- **Resilient Draft-First Release Pipeline & Asset Verification Gate (`#57`)**:
  - Added `scripts/verify-release-assets.sh` verifying all 5 target archives + `SHA256SUMS` + GitHub API SHA-256 digests (`--require-published` hard gate before `crates.io` publish).
  - Upgraded `.github/workflows/release.yml` with per-tag concurrency, target-selective backfill (`targets` / `promote_draft` inputs), `macos-15` primary + `macos-15-intel` arm64 cross-compile fallback, partial-upload preservation, and atomic draft promotion (`--draft=false`) only after 5/5 archives verify.
- **Dual `--allow-control` Boundary Diagnostics, Docs & CI Stabilization (`#53`, `#57`)**:
  - Enriched `CONTROL_DISABLED` with structured `details.gate` (`daemon_only`, `client_only`, `both`, `client_no_daemon`) and localized EN/KO recovery hints; updated `README.md`, `SKILL.md`, and guides for Windows PowerShell/Named Pipe parity and removed phantom env var docs.
  - Guarded platform-specific CI helpers and Tier-0 MCP read lease (`#53`), added `detached_pipe_eof` cross-platform regression tests and `check-layers.py` static guards, and stabilized `canvas_observe_and_act_with_failure_isolation` under parallel workspace test load.

## 0.5.0 - 2026-12-25

### Waves 1–4: Protocol & Safety Hardening, Aside AX-DSL, Vision v2, Interactive Studio, Sticky QuickJS REPL, FIDES-Lite Taint & Trajectory Flywheel

- **Wave 1+2 — Protocol, Safety & Aside AX-DSL (`#47`)**:
  - Added Wi-Fi/RSD transport hardening, `idevice` 0.1.68 service parity, per-device multi-lock & trajectory disk hygiene/redaction, and screen-bound approval context (`security_binding.rs`, dHash tapjacking defense).
  - Added Aside-style compact AX-DSL (`ax_dsl.rs`), auto-diff (`ax_diff.rs`), `quality.rs` AX usability scoring, QuickJS SDK fixes, and compact 5-tool MCP profile (`--profile compact`) with single-line JSON responses.
- **Wave 3 — Distribution, Vision v2, Security Parity, Interactive Studio & SEP-1865 MCP Apps (`#48`)**:
  - Added Homebrew formula, Scoop manifest, `install.sh` / `install.ps1`, and `add-mcp` support across 6 AI coding clients.
  - Added Vision v2 (`glimpse.rs` native-resolution crop-and-zoom, Apache-2.0 `siglip.rs` with strict license gate rejecting `apple-amlr`, Adaptive SoM v2, and `<1ms` pure-Rust `widgets.rs` detectors).
  - Added screenshot PII/NER redaction (`redact.rs`), HMAC-SHA256 sealed `approvals.json`, Streamable HTTP SSE, MCP Elicitation + SEP-1865 `ui://agent-iphone/studio` MCP App, upgraded dark-mode Studio viewer, and PR-gated offline eval CI.
- **Wave 4 — Sticky QuickJS REPL, FIDES-Lite Taint, Trajectory Flywheel, AppGraph & Offline Evals (`#49`)**:
  - Added `StickyReplSession` (16 MiB cap, 10m idle TTL, sync-only `SCRIPT_ASYNC_UNSUPPORTED`, fail-closed wipe on taint/pause/yield/unlock), lazy `appGuide()` micro-guides, `--profile code` (2-tool) and `--profile repl` (1-tool) MCP profiles.
  - Added `LeaseKind::Read` / `Control` split, non-latching cooperative `HumanYieldState` (`HUMAN_YIELDED`, keeping `stop`/`resume` as sole manual halt latch), declarative `capabilities.toml`, and FIDES-Lite `SessionTaintGuard` (`TAINT_BLOCKED`).
  - Added `trajectory compile` / `diff` / zero-CDN HTML `view`, `SemanticLocatorCache` (`.cache.yaml`) + `flow --heal` 3-tier self-healing, pure-Rust flat-JSONL `AppGraph` & `MemoryStore`, and offline `SafetyBench` / `iOSWorld` / `B-MoCA` eval harnesses.

## 0.4.33 - 2026-12-24

### Strict Control-Lock Default (`LockPolicy::Strict`) & Mandatory Lock Reason Guidance

- **Strict Lock Policy by Default (`agent-iphone-cli`, `agent-iphone-mcp`)**:
  - Switched the default `LockPolicy` for raw CLI, daemon IPC forwarding, and MCP server from `LockPolicy::Auto` to `LockPolicy::Strict` (precedence: `--lock-policy` > `AGENT_IPHONE_LOCK_POLICY` > `config.toml` `lock_policy` > `strict`).
  - Interactive observation and mutating calls (`observe`, `screenshot`, `read`, `act`, `tap`, etc.) now fail closed with `CONTROL_LOCK_NOT_HELD` until a session explicitly acquires the exclusive control lock with a descriptive reason (`agent-iphone --allow-control lock acquire --reason "..."` or `phone_control_lock(operation="acquire", reason="...")`), while passive status/diagnostic reads (`devices`, `status`, `daemon status`, `lock status`, `doctor`, `capabilities`, etc.) remain callable without a lock.
- **Actionable Mandatory Reason Validation & Hints (`agent-iphone-core`, `agent-iphone-mcp`)**:
  - Enriched `validate_acquire_params`, `CONTROL_LOCK_NOT_HELD`, `CONTROL_LOCKED`, and MCP tool schemas (`phone_control_lock`, `phone_wait_ready`) with explicit hints explaining that a non-empty `reason` (1–512 chars) is mandatory so competing sessions can see what task holds the device and either report it to the user or wait in FIFO order.

## 0.4.32 - 2026-12-24

### Raw CLI Automatic `LockPolicy::Auto` Admission, Stable Ancestor Session Identity & Persistent `config.toml` Trajectory Capture

- **Automatic Raw CLI Control-Lock & Ancestor Session Identity (`agent-iphone-core`, `agent-iphone-cli`)**:
  - Switched CLI default lock admission from `LockPolicy::Advisory` to `LockPolicy::Auto` (precedence: `--lock-policy` > `AGENT_IPHONE_LOCK_POLICY` > `config.toml` `lock_policy` > `auto`), preventing concurrent agents invoking raw CLI commands from colliding on the same device (`CONTROL_LOCKED`).
  - Added `CliSessionIdentity`, `resolve_cli_session_identity`, `resolve_anchor_process_for_pid` (pure-Rust Linux `/proc` upward walk skipping ephemeral `bash -c`/`sh -lc`/`env`/`timeout` wrappers), and kernel-verified `verify_cli_proc_owner_for_peer` for daemon IPC so consecutive raw CLI calls from the same terminal or AI agent harness (`HERMES_SESSION_ID`, `CLAUDE_SESSION_ID`, `CODEX_THREAD_ID`, `T3_THREAD_ID`, `TMUX_PANE`, etc.) automatically share one sliding `LeaseMode::Auto` lease and one coherent trajectory session without requiring `--session`.
  - Fixed daemon IPC `_process_bound == false` handling so short-lived CLI calls do not bind their lease liveness to the exiting CLI PID (which previously caused premature dead-process lease reclamation and 1-step trajectory fragmentation), and exempted local host/operator commands (`stop`, `pause`, `resume`, `estop`, `config`, `models`, `schema`, etc.) from device lock admission.
- **Persistent `config.toml` Trajectory & Lock Settings Across CLI, Daemon & MCP (`agent-iphone-core`, `agent-iphone-cli`)**:
  - Added persistent `config.toml` keys (`lock_policy`, `trajectory_capture`, `trajectory_dir`, `trajectory_dual_capture`) with `TrajectoryEnableSource::ConfigFile` and `TrajectoryConfig::resolve_with_config` (precedence: `--trajectory-dir` > explicit `AGENT_IPHONE_TRAJECTORY_CAPTURE` env including `"0"`/`"false"` force-disable > `config.toml` > disabled).
  - Wired `config.toml` defaults uniformly into raw CLI, `agent-iphone daemon`, `agent-iphone trajectory` subcommands, and `agent-iphone-mcp`.

## 0.4.31 - 2026-12-24

### Zero-OCR `vision` / `hybrid` Paths (6×–9× Faster), `vision+ocr` Mode & Static-Shape DBNet Acceleration

- **Zero-OCR `vision` (`aether`/`detect`) and AX-backed `hybrid` (`agent-iphone-vision`, `agent-iphone-core`)**:
  - Removed redundant PaddleOCR execution from `ElementsMode::Vision` (runs AetherUI `aether-v6-omega-s` 10-role detector directly when cached, falling back to `aether-v6-fast` or OCR only if no detector model is installed) and from `ElementsMode::Hybrid` whenever native iOS AX already provides labeled elements (`labeled_ax_count >= 3`, combining AX text labels + AetherUI icon boxes).
  - Added `OcrOptions::skip_ocr`, updated `fuse_text_and_icons_with_roles` to preserve wide semantic/button boxes when OCR is skipped, bypassed `ensure_ocr_models_local_only` when detector-only mode is active, and reported `elements_engine: "onnx-aether"` (detector-only) vs `"onnx-ocr"` (OCR-only) vs `"onnx-vision"` (combined).
  - Live physical iPad (`iPad13,1`, `2360×1640`, iOS 27.2.1) E2E latency improved from `5.0–6.6 s` → **`944 ms`** (`vision`, 5.7×–7.0× faster) and `7.3–7.5 s` → **`874 ms`** (`hybrid`, 8.6×–9.1× faster).
- **Explicit `vision+ocr` Mode & Zero-AX Text Fallback (`agent-iphone-vision`, `agent-iphone-core`)**:
  - Added `ElementsMode::VisionOcr` (`vision+ocr` / `vision_ocr` / `vision-ocr`) for explicit combined AetherUI + PaddleOCR extraction, and routed zero-AX `read`, `find`, `scroll --until`, and selector fallbacks to `vision+ocr` so text recall on zero-AX screens is fully preserved.
- **Static-Shape DBNet (`ocr_det.onnx`) Session Specialization (`agent-iphone-vision`)**:
  - Upgraded `run_dbnet_det` to specialize `ocr_det.onnx` per canvas `(nh, nw)` via `cached_ort_session_for_hw`, accelerating `ocr` on live iPad `2360×1640` from `4.1–4.5 s` warm (`12.5 s` cold) → **`2.8 s` warm (`2.98 s` cold)** and `vision+ocr` to **`3.17 s`**.

## 0.4.30 - 2026-12-23

### CoreDevice IndigoHID Normalized Digitizer Touch Path (Fixes Toss & Protected iOS Apps Ignoring Raw `UniversalHID` Touch)

- **IndigoHID Normalized Digitizer Touch Transport (`agent-iphone-protocol`)**:
  - Added CoreDevice IndigoHID (`com.apple.coredevice.hid.indigo`) normalized `[0.0..=1.0]` digitizer injection (`IndigoHidClient::send_digitizer`) as the preferred touch transport in `auto` mode whenever the device advertises `com.apple.coredevice.hid.indigo` over RSD, with automatic non-timeout fallback to `UniversalHidServiceClient::send_touchscreen`.
  - Fixed synthetic touch events being silently dropped by apps that filter raw 58-byte `UniversalHID` `mainTouchscreen` reports (e.g., Toss `5.290.0` / `261218.1.13690` on iOS 27.2.1), without hardcoding any app blocklists or per-app special cases.
  - Wired IndigoHID normalized digitizer dispatch across `hid_tap` / `hid_tap_with_hold` / `hid_long_press`, `hid_double_tap`, `hid_drag` (`swipe` / `scroll`, preserving `plan_drag_trajectory` ease-out curves and `DRAG_RELEASE_SETTLE`), and `hid_pinch` (dual-contact smoothstep), while keeping 90 Hz PencilKit `hid_stroke` / `hid_strokes` on `UniversalHidServiceClient`.
  - Added `AGENT_IPHONE_TOUCH_TRANSPORT=auto|indigo|universal` env override (`TouchTransport`, `parse_touch_transport`, `default_touch_transport`, `resolve_touch_transport_with_indigo_available`, `hid_u16_to_indigo_normalized`), stale Indigo contact auto-lift (`ActiveTouchContacts::IndigoSingle` / `IndigoDual`), and a `100 ms` post-release settle window (`INDIGO_POST_RELEASE_SETTLE`) so one-shot CLI connections do not tear down before `dtuhidd` finishes asynchronous lift dispatch.
  - Verified live on physical iPhone 16 (iOS 27.2.1, Toss `5.290.0`): `tap` (`전체` <-> `홈`) and `swipe up` / `swipe down` all trigger immediate native UI transitions.

## 0.4.29 - 2026-12-23

### AI Agent Accidental Self-Lockout Guard (`stop`/`pause`/`estop`) & Hardened Operator Anti-Self-Approval Parity

- **AI Agent Accidental Self-Lockout Guard (`agent-iphone-core`, `agent-iphone-cli`)**:
  - Guarded `agent-iphone stop`, legacy alias `agent-iphone pause`, triggering `agent-iphone estop` (`--device` / `--reason`), and REPL `estop trigger` against accidental AI-agent self-lockout (`AGENT_STOP_CONFIRMATION_REQUIRED`, exit code `3`).
  - Standalone interactive human operator terminals continue to halt immediately with zero extra flags or blocking prompts (intentionally excluding `active_agent_pids.json` from `stop` detection), while detected AI agents and non-interactive shells must pass BOTH `--dangerously-allow-agent-stop` AND a non-empty `--reason "<why>"` (with refusal hints pointing to `agent-iphone lock release` / `agent-iphone daemon sleep` and full Korean/English `--human` formatting).
  - Implemented strict executable/launcher/interpreter-position ancestor matching (`AGENT_ENV_MARKERS` + `AGENT_ANCESTOR_PATTERNS` across Linux `/proc`, macOS `ps`, and Windows CIM) with NUL-delimited path handling, rewritten `process.title` detection (`argv[0]` only), compact `exe=` summaries without leaking ancestor argv, and zero false positives on benign arguments, paths, or interpreter scripts.
  - Upgraded REPL `estop trigger` parsing to support quote-aware flags, escaped quotes, free-form human punctuation, and literal mid-word apostrophes while preserving structured `CoreError` JSON envelopes.
- **Hardened Operator Anti-Self-Approval Parity (`agent-iphone-core`, `agent-iphone-cli`, `SECURITY.md`)**:
  - Strengthened `verify_current_process_not_agent_descendant*` and IPC peer verification (`verify_ipc_peer_is_operator`) across `resume`, `stop --clear`, `estop --clear`, `approve`, `clear-taint`, `quarantine-clear`, `kill-switch --reset`, `lock release --force`, `passkey`, `approvals`, `serve-mirror`, and `repl` to enforce fail-closed `AGENT_ENV_MARKERS` + OS process-ancestry checks (`SELF_APPROVAL_BLOCKED`) in addition to `active_agent_pids.json`, approval-card creator lineage, and operator-TTY/passkey enforcement.
- **AetherUI v6.0.1 SIMD/LUT Preprocessing & Static-Shape ORT Cache (`agent-iphone-vision`, #41)**:
  - Upgraded pinned AetherUI models to v6.0.1 with `fast_image_resize` SIMD resizing, LUT preprocessing, and static-shape ONNX Runtime session caching; gated Unix-only `X86SimDriver` `simhid` helpers behind `#[cfg(unix)]` for clean Windows CI builds.

## 0.4.28 - 2026-12-23

### iOS 27.2.1 Lock-State/AX/Terminate/Alert Reliability Fixes, AetherUI v6.0.0 Dynamic Stride-32 Vision & `x86sim` Direct `simhid` Strokes

- **iOS 27.2.1 Lock-State, AX Action, App Termination, Alert Detection & Unchanged-UI Diagnostics (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - **Lock-State Fallback (`session.rs`)**: Combined CoreDevice `getdisplayinfo` `backlightState` with a bounded `1.8 s` AX probe (`evaluate_effective_lock_state`) when `getlockstate` is unimplemented on iOS 27.2.1+ and Darwin push has no state yet — fixing false `status` `"UNKNOWN"` (`상태: 확인 불가`) and spurious `DEVICE_LOCK_UNKNOWN` refusals on `home`.
  - **Installed `.app` Path Resolution in `terminate_app` (`session.rs`)**: Resolved exact installed `.app` executable paths via cached `stream_apps` (`normalize_ios_app_path` + `process_exe_matches_bundle`) so apps whose executable name differs from their bundle ID suffix (e.g. `com.vivarepublica.cash` -> `Toss.app`) terminate reliably instead of returning `killed_pids: 0`.
  - **Unkeyed iOS 27 AX Action Replies & Strict Action Error Reporting (`remote_ax.rs`, `backend.rs`, `journal.rs`)**: Accepted unkeyed iOS 27 `AxAnswer` boolean replies on `perform_action` / `set_attribute` (eliminating `8 s` stalls), and returned explicit `AX_ACTION_TIMEOUT` / non-tainting `AX_ACTION_REJECTED` (`ActionEffect::NotSent`) instead of falsely reporting `ok: true`.
  - **SpringBoard-Only System Modal Alert Detection (`verified_input.rs`)**: Added Branch 3 detection for SpringBoard-only system modals (e.g. `"이 컴퓨터를 신뢰하겠습니까?"`, Face ID `"얼굴이 인식되지 않음"`) with Home Screen / Lock Screen guards and expanded ko/en/ja/zh trust/retry/passcode button classification.
  - **Orphaned Display Stream Cleanup (`display_stream.rs`)**: Pruned dead-PID display stream markers even when CoreDevice returns `9009` (stream already absent) or `orphan_ssrcs` is empty.
  - **Post-Action UI Change Detection (`service.rs`)**: Recorded pre/post AX signatures when `observe_after: true` on `tap`/`double_tap`/`long_press`/`swipe`/`drag`/`ax_action`, emitting `screen_changed` and a `ui_unchanged_warning` explaining app-level synthetic HID filtering (`UIApplication.sendEvent:`) when the UI does not change.
- **AetherUI v6.0.0 Native Dynamic Aspect-Ratio ONNX & Dark-Mode Gamma Ramp (`agent-iphone-vision`)**:
  - Upgraded pinned models to `minpeter/aether@3f1cc7a804ab9bb46f9dfc197387aee6f8af1005` (`aether-v6-nano`, `aether-v6-fast`, `aether-v6-m`, `aether-v6-s`, `aether-v6-omega-s`, plus Pro variants) with default operating confidence `0.45`.
  - Added stride-32 minimal-pad dynamic canvas sizing (`compute_dynamic_canvas`, `resolve_onnx_input_hw_for_image`, `AGENT_IPHONE_AETHER_MAX_SIDE`) preserving aspect ratio for dynamic ONNX models while keeping static models verbatim.
  - Added smooth dark-mode gamma ramp preprocessing (`compute_dark_mode_gamma`, `luma <= 70 -> 0.60`, `luma >= 100 -> 1.00`).
- **12-Device `x86sim` QA Trajectory & Rendering Optimizations (`agent-iphone-core`, `agent-iphone-vision`)**:
  - Added direct `simhid` Unix-socket polyline streaming (`with_simhid_socket`, `resample_hid_polyline`, `send_simhid_strokes` with `>= 18 ms` spacing to avoid SimulatorKit 60 Hz move dedup) for `stroke`/`strokes`, with automatic subprocess fallback.
  - Added single cold-start retry on POSIX exit 60 (`ETIMEDOUT`) in `X86SimDriver::open_url` and backend-aware `observe_ax_probe_timeout` tuning.
  - Hardened trajectory redaction (`is_non_sensitive_hash_or_id_key`) so non-sensitive hash/ID fields aren't over-redacted, and refined `detect_drm_blank_screen` to count only onscreen labeled elements (`count_onscreen_labeled_elements`).

## 0.4.27 - 2026-12-23

### AetherUI Real-Device Self-Augmentation Trajectory v1 Extension, `x86sim` Secret Scrubbing & Canvas Routing, and Read-Only Script Clamping

- **AetherUI Self-Augmentation Trajectory v1 Extension (`agent-iphone-vision`, `agent-iphone-core`)**:
  - **Clean Raw Screenshot & `render_flags`**: Emits a dedicated `kind: "screenshot_clean"` artifact (post-OTP redaction, pre-SoM/grid/wireframe/crop overlays) whenever any visual overlay or crop is applied, referencing the primary `screenshot` without duplication when unrendered.
  - **Pre-Fusion `vision_raw` & Low-Conf Tail (`conf >= 0.15`)**: Preserves `detector_model`, `detector_sha256_prefix`, `conf_threshold`, `raw_tail_conf`, `input_canvas`, `ocr_backend`, top-150 `aether_boxes` (with top-2 multi-class `role_probs`), and PII-scrubbed `ocr_boxes`.
  - **Display Normalization, Appearance, & Device/Form-Factor Slicing**: Records `foreground_app`, `display` (`pixel_*`, `point_*`, `scale_factor`, `orientation`), `appearance` (`dark`/`light`/`unknown`), `luma_mean` in `observe_elements.json`, and `device_kind`, `form_factor`, `device_model`, `os_version`, `locale` in `manifest.json` `environment`.
  - **AX Sync Quality, Redacted BBoxes, Overlays & Action Feedback**: Preserves raw `ax_screen`, `ax_sync` (`screen_moving`, `ax_screenshot_skew_ms`, `reused_prev_ax`, `frame_dhash`), coordinate-only `redacted_bboxes_px`, `active_alert` / `keyboard_visible` / `keyboard_bounds`, and `action_feedback` on `act` steps (`pre_observation_id`, `post_observation_id`, `resolved_point_px`, `resolved_bbox_px`, `resolved_source`, `resolved_role`, `screen_changed`, `screen_dhash_distance`, `foreground_changed`, `post_ax_changed`).
  - **Opt-In Async Dual Capture (`AGENT_IPHONE_TRAJECTORY_DUAL_CAPTURE=1`, default OFF)**: Runs a detached background ONNX AetherUI pass writing `0600` `vision_raw_async` sidecar JSON when `observe()` skips Vision.
- **`x86sim` Security, Scale, Canvas & Read-Only Script Fixes (`agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone-cli`)**:
  - Scrubbed typed input from both `x86sim type` command arguments (`<redacted>`) and echoed subprocess `stderr`/`stdout` in `X86SimDriver` and `fill_secret` error paths.
  - Added `CanvasPlatform::X86Sim` and wired `"x86sim"` fleet routing across `phone_canvas` MCP and CLI.
  - Fixed `X86SimDriver::status()` display `scale` calculation (`((pw / pt_w) * 10.0).round() / 10.0`).
  - Allowed read-only `phone_script` / `phone_eval` execution in `agent-iphone-mcp` while strictly clamping internal mutating calls with monotonic `allow_control: false`.

## 0.4.26 - 2026-12-23

### Native `x86sim` Raw Launcher Auto-Resolution, Zero-Stall `act()` Preflight, Lossless Host-PNG `observe()`, Bounded Subprocess Timeouts & Error-Path Timing Preservation

- **Native `x86sim` Raw Launcher Auto-Resolution & Environment Injection (`agent-iphone-core`)**:
  - Added `ResolvedX86Sim` and `resolve_x86sim_launcher()` (respecting explicit `AGENT_IPHONE_X86SIM_BIN` override) to automatically prefer the unpacked native Rust launcher (`$X86SIM_ROOT/cli/x86sim` / `~/.local/share/x86sim/cli/x86sim`) over the AppImage wrapper (`~/.local/bin/x86sim`), eliminating `~450–1,200 ms` per-invocation AppImage startup overhead (`5×–16×` faster CLI dispatch).
  - Extended `SubprocessRunner` with backward-compatible `run_with_env` / `run_with_stdin_and_env` so `X86SimDriver` injects `X86SIM_ROOT`, `X86SIM_SCRATCH`, and `<app>/bin` on `PATH` when invoking the raw launcher directly.
- **Zero-Stall `resolve_device_udid()` & Single Unified `act()`/`fill_secret()` Preflight AX (`agent-iphone-core`)**:
  - Checked `self.backend.known_udid()` first in `resolve_device_udid()`, eliminating a recurring `500 ms` `status()` timeout on every `act()` for backends with configured `--udid` (`x86sim`, simulator, ADB).
  - Unified `resolve_foreground_context_with_budget()` + `ensure_input_unlocked_with_preflight(..., preflight_attempted)` in `act_inner()` and `fill_secret()` so mutating calls never stall on a `400 ms` AX timeout followed immediately by a redundant `800 ms` lock-check AX timeout, and instrumented explicit `timing_ms.preflight_ax`.
- **Zero-Round-Trip Lossless PNG `observe()` for Host-PNG Backends (`agent-iphone-core`)**:
  - Added `PhoneBackend::prefers_native_jpeg_screenshot()` (`true` for physical iOS hardware JPEG and mock backends; `false` for `x86sim`, `ios_simulator`, and `android`) so `observe()` no longer forces host-PNG drivers to decode PNG -> encode JPEG on the Tokio worker thread only for `observe_inner` to immediately decode the JPEG back to RGB.
  - Extended zero-decode 24-byte PNG IHDR `parse_png_dimensions` to `IosSimulatorDriver::screenshot(false)` and `AndroidAdbDriver::screenshot(false)`.
- **Bounded `X86SimDriver` Subprocess Timeouts, 5 s `status()` Cache, & Error-Path `timing_ms` (`agent-iphone-core`)**:
  - Added a bounded default command timeout (`20 s`, configurable via `AGENT_IPHONE_X86SIM_CMD_TIMEOUT_SECS`) across all `X86SimDriver` commands (preserving the dedicated `30 s` `launch_app` timeout) with `kill_on_drop(true)` cleanup, plus a `5 s` TTL cache on `X86SimDriver::status()`.
  - Staged `timing_ms.hid` / `timing_ms.launch_activation` before returning `Err(...)` across `act_inner()` action arms so failed steps (`NO_FOCUSED_FIELD`, `TIMEOUT`, etc.) preserve full stage timing attribution in `trajectory.jsonl`.

## 0.4.25 - 2026-12-23

### Multi-Device Per-UDID Runtime Isolation, Non-Tainting `x86sim` Typing, Complete HID Instrumentation & Blank-Frame AX Fast-Fail

- **Per-UDID Runtime Dir Isolation in CLI & MCP (`agent-iphone-core`, `agent-iphone-cli`)**:
  - Added `PhoneClient::with_isolated_device_runtime(udid)` (backed by `PhoneClient::for_fleet_device` + `device_runtime_dir_for`) and wired it into both `agent-iphone` CLI (`build_platform_client`) and `agent-iphone-mcp`.
  - Parallel `--udid <device>` processes (`x86sim`, `simulator`, `android`, `ios`) now isolate `control_lock.json`, `session_taint.json`, and device artifacts under `<base_runtime_dir>/devices/<sanitized_udid>` while keeping `base_runtime_dir` and global E-stop/pause safety controls intact — eliminating cross-device `CONTROL_LOCKED` / `CONTROL_BUSY` collisions without requiring `AGENT_IPHONE_RUNTIME_DIR` workarounds.
- **Deterministic Non-Tainting `NO_FOCUSED_FIELD` for `x86sim type` (`agent-iphone-core`)**:
  - Mapped `x86sim type` `"no focused text field"` failures to `CoreError` code `"NO_FOCUSED_FIELD"` and added `"NO_FOCUSED_FIELD"` to `classify_error_effect`'s `ActionEffect::NotSent` list, preventing deterministic pre-input refusals from poisoning `session_taint.json` with `SESSION_TAINTED`.
- **Complete `timing_ms.hid` Instrumentation Across All HID Actions (`agent-iphone-core`)**:
  - Instrumented `stage_step_timing("hid", ...)` around `swipe`, `drag`, `scroll` (including `until` loops), `stroke`, `strokes`, `svg_path`, `pinch`, `type_text`, `fill`, `home`, `press_button`, `press_key`, and `ax_press` so trajectory profiling accurately attributes backend HID latency instead of reporting it as unaccounted `act_unacc`.
- **Zero-Decode `X86SimDriver::screenshot()` & Bounded `launch_app` Timeout (`agent-iphone-core`)**:
  - Added a 24-byte PNG IHDR header parser (`parse_png_dimensions`) so `X86SimDriver::screenshot(false)` updates `screen_pixels` without running a redundant full `image::load_from_memory` PNG decode on every `observe()`.
  - Wrapped `X86SimDriver::launch_app` in a bounded timeout (`30 s` default, configurable via `AGENT_IPHONE_X86SIM_LAUNCH_TIMEOUT_SECS`) that kills hung `x86sim launch` child processes (`kill_on_drop(true)`) and returns a clean `TIMEOUT` error instead of hanging 130+ s.
- **Repeated Blank-Screen (`dhash == 0`) AX Grace Probe (`agent-iphone-core`)**:
  - Tracked `last_blank_frame` on `ClientState` when a full-screen blank frame yields no AX elements, so pixel-identical repeated blank frames within `15 s` use a cancel-safe `250 ms` `probe_ax_fast_normalized` grace probe instead of stalling `2,500 ms` on every repeat `observe(auto)` while preserving the full `2,500 ms` window on first blank frames and DRM wireframe screens.

## 0.4.24 - 2026-12-23

### Multi-Process Trajectory Finalization Idempotency, Zero-Redecode `observe()`, & Preflight AX Deduplication

- **Idempotent Multi-Process `TrajectoryCollector` Finalization (`agent-iphone-core`)**:
  - Guarded `finalize_active_session` under `.trajectory.lock` so `refresh_manifest_from_disk_locked` returns `false` whenever `disk.status != "active"`, preventing idle sibling `agent-iphone-mcp` processes from appending duplicate `control_lock_end (preempted)` rows or clobbering a cleanly released session's `manifest.json` (`end_reason`, `step_count`).
  - Added `remove_active_pointer_if_matching` so a late-finalizing process never deletes a newer session's `.active_sessions` pointer.
- **Fast `observe()` Render, Inline Budget Offload, & Zero-Redecode dHash (`agent-iphone-core`)**:
  - Replaced default PNG compression in `observe()` with `PngEncoder::new_with_quality(..., CompressionType::Fast, FilterType::Sub)` (`encode_fast_png`) for normalized 8-bit screenshots.
  - Moved `enforce_image_budget` into the Phase 3 `spawn_blocking` render task (no longer blocking the Tokio async worker thread) and staged explicit `inline_encode` and `disk_stage` phase timings in `trajectory.jsonl`.
  - Added strided in-memory `compute_dhash64_rgb(&RgbImage)` and `stage_artifact_with_dhash` so trajectory staging reuses the already-computed 64-bit perceptual dHash without re-decoding PNG bytes.
- **Eliminated Duplicate `act()` AX Preflight & Unchanged-Frame AX Stall (`agent-iphone-core`)**:
  - Passed `(live_ax_ok, &cached_ax_elements)` from `resolve_foreground_context_detailed()` directly into `ensure_input_unlocked_with_preflight()`, eliminating the redundant second `probe_ax_fast` call per `act()`, reusing fresh `< 5 s` observation AX when live preflight misses, and lowering the fallback lock probe timeout to `800 ms` (safely below `AX_CIRCUIT_BREAKER_MIN_BUDGET = 1500 ms`).
  - Cached the scrubbed full-screen `last_ax_screen` + `last_frame_dhash` on `observe(auto)` so pixel-identical frames (`dhash_distance == 0`, e.g. no-op taps where iOS emits no AX push) use a cancel-safe `250 ms` grace probe and fall back to the cached AX tree instead of stalling `~1.2 s`.

## 0.4.23 - 2026-12-23

### Transient AX Spike Soft-Cooldown & Consecutive-Timeout Breaker Escalation

- **Session-Aware AX Circuit Breaker (`agent-iphone-protocol`)**:
  - Tracked `ever_succeeded` inside a dedicated `AxCircuitBreakerState` on `ProtocolSession` (`ax_backoff_cooldown_for_session`).
  - Once `remoteAXService` has succeeded at least once on a session (`ever_succeeded == true`), a single full-budget timeout (e.g. a transient Wi-Fi jitter or SpringBoard/app sheet-animation spike exceeding `2500 ms`) now arms only a brief `3 s` soft cooldown (`AX_TRANSIENT_SOFT_COOLDOWN`) to short-circuit immediate back-to-back preflight probes, requiring **2 consecutive** full-budget timeouts before escalating to the `60 s -> 5 m -> 15 m` long backoff.
  - Preserved immediate `60 s -> 5 m -> 15 m` backoff on AX-unresponsive iOS builds where AX has never succeeded (`ever_succeeded == false`), and allowed `reset_transient_ax_cooldown` (on `launch_app` / Home button) to clear the first `60 s` app-specific timeout while retaining multi-minute backoff on `>= 300 s` streaks.

## 0.4.22 - 2026-12-22

### AetherUI v5 Upgrade, Wi-Fi AX Fast-Path Resilience & Passive 4-Thread ORT Tuning

- **AetherUI v5 Default Model Upgrade (`minpeter/aether` `@b14d82f8`)**:
  - Upgraded the default dual-slot detector setup (`setup aether --download --variant dual`) to **`aether-v5-fast.onnx`** (640px, 21.0 MiB, 107.5 ms on 4T CPU) + **`aether-v5-omega-s.onnx`** (768px, 38.5 MiB, 210.5 ms on 4T CPU, 10-role Macro-F1 `29.1% -> 58.1%`, Role Acc `50.0% -> 69.1%`), and added `fast` / `m` (`aether-v5-m.onnx`) plus updated `nano` (`aether-v5-nano.onnx`, 58.4 ms) and `s` (`aether-v5-s.onnx`) variants to the new Apache-2.0 commit SHA.
  - Updated calibrated default confidence thresholds to `DEFAULT_AETHER_UI_CONF = 0.50` and `DEFAULT_AETHER_UI_OMEGA_CONF = 0.50`.
- **Wi-Fi CoreDevice AX Fast-Path Circuit-Breaker Fix (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Guarded `read_ax_screen_probe` with `AX_CIRCUIT_BREAKER_MIN_BUDGET = 1500ms` (`should_trip_ax_circuit_breaker`) so short best-effort foreground preflight probes (400ms–600ms) no longer tear down the cancel-safe `ax_conn` or arm the 60s–900s `ax_unhealthy_until` cooldown over healthy Wi-Fi tunnels (~1.2–1.5s AX RTT).
  - Bumped `resolve_foreground_context_detailed` AX cache reuse window from `500ms` to `3s` and `observe()` `probe_ax_fast_normalized` timeout from `1800ms` to `2500ms`, preventing spurious fallback from `ax_fast` to slow `vision_ocr`.
- **ONNX Runtime CPU Threading & Passive Spinning Tuning (`agent-iphone-vision`)**:
  - Capped default `resolve_onnx_intra_threads()` to `4` threads (matching Aether v5 / PP-OCRv5 L2/L3 cache-optimal CPU scaling) and disabled busy spin-wait (`with_intra_op_spinning(false)` + `with_inter_op_spinning(false)`) to eliminate cross-session thread-pool contention.

## 0.4.21 - 2026-12-22

### Trajectory Diagnostics v2, Sliding Lease Sync & Vision Role Accuracy

- **Sliding `LeaseMode::Auto` Renewal Sync with Trajectory Collector**:
  - `ControlLock::admit_or_auto_acquire` now returns the renewed `TrajectoryLockSnapshot` on `AdmitOutcome::AlreadyHeld { renewed: true, .. }`, calling `TrajectoryCollector::on_lock_renewed` (plus forward expiry sync in `sync_state_locked`) so long sliding `Auto` sessions never terminate with a spurious mid-session `lease_expired`.
- **Self-Contained Offline Trajectory Telemetry (`trajectory.jsonl` & `manifest.json`)**:
  - Added per-step `timing_ms` phase breakdowns (`screencapture`, `decode_and_ax`, `vision_ocr`, `render`, `hid`, `launch_activation`, `observe_delay`, `observe_after`).
  - Added inline `resolved_target` (`kind`, `ref`, `label`, `role`, `x`/`y`, `bounds`, `hid`), `pre_observation_id`, continuous `foreground_app` propagation across `observe`/`act`, and automatic 64-bit perceptual dHash `screen_changed` + `screen_dhash_distance` so offline audits can detect no-op taps and semantic failures without PNG decoding or chat transcripts.
  - Eliminated duplicate inline `elements` arrays in `trajectory.jsonl` whenever an `ax_tree`/`elements` artifact is staged (replaced with an `elements_artifact` pointer).
  - Hoisted repeated static MCP `_meta` entries into `manifest.environment.session_mcp_meta`, emitting only first-seen, changed, or per-call keys (`progressToken`, `request_id`, `traceparent`) on each step.
- **Retroactive PII Step Redaction & Session Taint Annotations**:
  - Added `TrajectoryAnnotations.{tainted, taint_reason, redacted_steps}`, `agent-iphone trajectory annotate --taint <bool> --taint-reason <reason>`, and `agent-iphone trajectory redact-step --seq <N> --reason <reason>` (`redact_trajectory_step`) to permanently delete step artifact files and scrub the JSONL response while keeping manifest summary counters accurate.
- **Vision & Lock-Screen Diagnostic Improvements**:
  - Added geometric cluster filtering for `aether-ui-omega` `keyboard_key` detections (`>= 4` key-sized peers in the lower keyboard band), reclassifying isolated false-positive headers, account-switcher rows, and icons to `list_row`, `icon_button`, or `button` while preserving real soft keyboards and spacebars.
  - Added actionable `blank_screen` / locked-device hints on `observe` and slow `launch_app` (`>= 5s` + `blank_screen` -> `possible_lock_screen: true`).

## 0.4.20 - 2026-12-22

### Adaptive Multi-Agent Control Lock & Lock-Scoped Trajectory Capture

- **Adaptive Sliding `control_lock` Architecture (`LockPolicy::{Auto, Strict, Advisory}`, `LeaseMode::{Explicit, Auto}`)**:
  - Added configurable `--lock-policy auto|strict|advisory` / `AGENT_IPHONE_LOCK_POLICY` (default `auto` for MCP servers and daemon, `advisory` for one-shot CLI) with monotonic strictness clamping (`Advisory < Auto < Strict`) so looser callers can never downgrade a stricter daemon/server.
  - On a free device under `auto`, the first interactive read (`observe`, `read`, `ax`, `find`, `wait`, `webview`/`traffic` probes) or mutating action (`act`, `batch`, `script`, `canvas`, etc.) automatically acquires a short sliding per-session lease (`25s` read / `60s` control, `30m` max lifetime ceiling), blocking competing sessions immediately with `CONTROL_LOCKED` and an event-driven FIFO `wait(auto_acquire=true)` hint while capturing Step #1 natively in trajectory sessions.
  - `fill_secret` / `phone_act(fill_secret)` uses `LockOpClass::Secret` and never cold-auto-acquires; explicit `acquire` upgrades `Auto -> Explicit` in-place while preserving `control_epoch` and `owner_hash:epoch-{control_epoch}` approval bindings.
  - Added Linux `/proc/<pid>/stat` dead-process reclamation (`owner_exited`) backed strictly by kernel `SO_PEERCRED` peer PIDs, MCP stdin EOF/signal teardown, Streamable HTTP per-`Mcp-Session-Id` lock isolation with automatic release on `DELETE /mcp` and LRU/idle eviction, read-only client safety (`_allow_auto_acquire` fail-closed on IPC), and atomic preflight rollback (including discarding 0-step trajectory directories and stopping `keep_awake`).
- **Strictly Opt-In Lock-Scoped Trajectory & Artifact Capture (`#28`)**:
  - Added `--trajectory-dir` / `AGENT_IPHONE_TRAJECTORY_DIR` lock-scoped recording of steps, screenshots, AX snapshots, and agent transcript attachments with automatic sensitive-field redaction and HTML replay/inspection tooling (`agent-iphone trajectory status|list|annotate|attach-transcript`).

## 0.4.19 - 2026-12-21

### Practical Everyday iPhone Automation

- **Bidirectional iPhone Clipboard (`clipboard get` / `clipboard set` + PNG/JPEG image pasteboard)**:
  - Exposed read-only clipboard inspection (`agent-iphone clipboard get`, MCP `phone_describe(op="clipboard")`, `phone_act(action="clipboard_get")`) and controlled clipboard writes (`agent-iphone clipboard set "text"` / `--image <png|jpg>`, `phone_act(action="clipboard_set")`) backed by CoreDevice `PasteboardPool` (`localOnly: true` Universal Clipboard isolation + read-back verification), `simctl pbcopy/pbpaste`, and `x86sim pbcopy/pbpaste`.
- **Human-Friendly App Display-Name Resolution for `launch` & `terminate`**:
  - `launch_app` and `terminate_app` now accept human display names (e.g., `"Settings"`, `"카카오톡"`, `"Freeform"`, `"Nocturne"`) in addition to reverse-DNS bundle IDs, resolving via `list_apps` (exact → prefix → substring match) with structured `AMBIGUOUS_APP_NAME` candidates and `APP_NOT_FOUND` errors (classified as pre-dispatch `NotSent` so lookups never taint the session).
- **System Alert, Permission Dialog & Banner Detection + Safe Handling (`active_alert` / `handle_alert`)**:
  - `read()` and `observe()` now surface `active_alert` whenever an iOS SpringBoard modal, permission prompt, or notification banner is present.
  - Added `agent-iphone alert status|dismiss|accept|tap <label>`, MCP `phone_describe(op="alert")`, and `phone_act(action="handle_alert")` with a safe `cancel` default and `RISKY_ACTION_BLOCKED` protection on destructive buttons unless `--confirm-risky` is explicitly supplied.
- **QuickJS Code Mode (`phone.*`) Automation Parity**:
  - Added synchronous `phone.fill`, `phone.wait`, `phone.doubleTap`, `phone.longPress`, `phone.pinch`, `phone.scrollUntil`, `phone.openUrl`, `phone.open`, `phone.terminate`, `phone.apps`, `phone.clipboardGet`, `phone.clipboardSet`, `phone.alertStatus`, `phone.handleAlert`, `phone.axAction`, and `phone.liveActivities`.
- **Native Accessibility Direct Actions (`ax-action`)**:
  - Wired `ProtocolSession::ax_perform_action` end-to-end through `PhoneBackend`, `PhoneClient::act(action="ax_action")`, QuickJS `phone.axAction(...)`, MCP `phone_act`, and CLI `agent-iphone ax-action <selector> [activate|increment|decrement|scroll_to_visible|show_menu|magic_tap]` with target risk-label gating.
- **Operational UX & Virtual iOS (`X86SimDriver`) Support**:
  - Enriched `CONTROL_LOCKED` errors with `remaining_s` and an actionable `agent-iphone lock wait --auto-acquire` hint, added `control-lock` CLI alias for `lock`, and added cold-start live frame geometry/orientation auto-sync in `ensure_geometry()`.
  - Added `TargetPlatform::X86Sim` / `X86SimDriver` (`--platform x86sim` / `iosmux`) for native Linux virtual iOS testing.

## 0.4.18 - 2026-12-21

### Drawing Precision

- **Micro-stroke active tail-anchor & post-resample 60 Hz frame pacing (`agent-iphone-protocol`)**:
  - Updated `prepare_stroke_trajectory()` so compact multi-corner micro-strokes (`is_micro_stroke`) use 1 corner-dwell frame instead of 2 and enforce a post-resample `12 ms/step` (~83 Hz max) pacing floor, preventing PencilKit's 60 Hz touch digitizer from coalescing the final segments of sharp tiny open curves (such as `ω` mouths and traced fine line-art details) into a single VSync burst before finger lift.
  - Updated `send_stroke_frames()` to emit a 2-frame (`~32 ms`) active stationary tail-anchor (`CONTACT(lx, ly)` × 2) at the exact final coordinate on `micro_latch` strokes before `TOUCHSCREEN_STATE_RELEASE`, letting PencilKit's smoothing/prediction window flush all the way to the exact endpoint with zero right-end tail clipping (`0 ms` impact on large strokes).
  - Updated `estimate_stroke_batch_frames()` and `stroke_batch_timeout_extra()` to include the 2 tail-anchor frames and added unit test coverage (`micro_stroke_tail_anchor_and_post_resample_pacing_prevent_omega_clipping`).

## 0.4.17 - 2026-12-21

### Drawing & Pen-Swap Performance

- **Unified inline HID drawing timeline (`tap` + `dot` + `sleep_ms` + `points` inside `action="strokes"` / `hid_strokes`)**:
  - Extended `StrokeSegment` (`agent-iphone-protocol`) and `StrokeSpec` (`agent-iphone-core`) so multi-tool / multi-color drawing workflows can interleave fast inline palette taps (`{ tap: [x, y], hold_ms?, after_ms? }`), explicit animation pauses (`{ sleep_ms }`), solid filled dots (`{ dot: [x, y], radius?, duration?, after_ms? }`), and polylines (`{ points, duration?, steps?, after_ms? }`) inside a single persistent UniversalHID session (up to `1024` steps per batch).
  - Eliminates per-swap IPC, HID-gate, `TOUCH_POST_RELEASE_SETTLE`, and AX-invalidation overhead — slashing tool/preset swap latency by ~2.5x while allowing explicit `after_ms` modal-dismiss settle windows (e.g. `360 ms` for iPadOS Color Picker dismissal) so the opening stroke after a custom color pick is never swallowed.
- **Native solid filled dot primitive (`StrokeSpec::Dot`) & near-closed micro-loop seam tolerance**:
  - Added `{ dot: [x, y], radius? }` generating a sealed concentric micro-spiral (`first == last`) that triggers both the active `1 px` contact-latch pulse train and seam seal — rendering solid round dots (e.g. character eyes & punctuation) on PencilKit instead of hollow `c`-shaped arcs.
  - Relaxed `micro_loop_seam_extension()` closure tolerance to `<= 80` HID units so rounded/rotated closed micro-loops seal cleanly.

## 0.4.16 - 2026-12-21

### Drawing Precision

- **Active 1 px contact-latch pulse train & closed micro-loop seam seal (`agent-iphone-protocol`)**:
  - Added `is_micro_stroke()` detecting compact multi-vertex strokes (`>= 3` vertices, bounding box `< 2200` 16-bit HID units — roughly `<= 75 px` on iPad / `<= 40 px` on iPhone) while leaving 2-point straight lines and large shapes untouched on the fast path.
  - Updated `send_stroke_frames()` to emit a 4-frame (`~64 ms`) active on-path `~1 px` contact-latch pulse train at `P0` for micro-strokes so iOS `IOHIDEventSystem` + `PKDrawingGestureRecognizer` (inside `UIScrollView`-backed canvases like Apple Freeform) commit `touchesBegan` before motion begins — eliminating finger touch-slop clipping on opening bars (`S`, `F`, `C`, `6`, `0`, `O`).
  - Added `micro_loop_seam_extension()` to seamlessly overlap the opening edge (up to `450` HID units) on closed micro-loops (`first == last`), sealing `10–25 px` `'0'`/`'O'` glyphs 100% reliably even over Wi-Fi / Tailscale HID links.

## 0.4.15 - 2026-12-21

### Drawing Precision

- **Micro-stroke touch-down anchor & 60 Hz Nyquist cadence floor (`agent-iphone-protocol`)**:
  - Added an initial touch-down contact anchor (`10ms` for simple straight segments, `16ms` / ~1 iOS 60 Hz frame for multi-vertex curves & closed loops) in `send_stroke_frames()` before starting the stroke motion clock, so UIKit / PencilKit latches `touchesBegan` at the exact start coordinate without swallowing opening strokes into touch-slop.
  - Added `effective_stroke_duration()` enforcing a `60 Hz` Nyquist duration floor (`60ms` for 3-vertex angles, up to `120ms` for 8+ vertex closed loops) while keeping 2-point straight lines fast down to `40ms` — closing `10–20px` micro-typography loops (`0`, `O`, `C`, `6`, `S`) cleanly without manual duration tuning.

## 0.4.14 - 2026-12-21

### Drawing Precision

- **Tangent-anchored sharp polygon edge sampling (`agent-iphone-protocol`)**:
  - Raised the piecewise-straight polygon per-edge allocation in `default_stroke_samples()` from `2..=5` to `4..=8` samples per edge (`((len / 3500.0).ceil() + 2).clamp(4, 8)`) and added a `>= 4` sample floor for non-trivial straight edges (`> 400` HID units) in `resample_stroke_path_with_corners()`.
  - Guarantees at least two interior tangent-anchoring points along every straight polygon side entering/exiting a sharp corner, preventing PencilKit's spline smoother from bowing or rounding angular shapes (squares, lightning bolts, stars) while keeping 2-point straight lines/rays at compact `3..=6` frames with zero slowdown.

## 0.4.13 - 2026-12-21

### Performance & Reliability

- **Geometry-aware default stroke sampling (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Added `default_stroke_samples()` so 2-point/collinear straight segments automatically use compact `3..=6` HID samples and piecewise-straight sharp polygons use compact per-edge samples (instead of inflating to `duration * 90`), cutting HID wire traffic 3×–5× on straight lines, grids, rays, text strokes, and SVG `L/H/V` subpaths while keeping smooth curves (`circles`, Beziers, arcs) at full `90 Hz` fluidity.
  - Lowered `svg_path` per-subpath duration floor from `80ms` to `40ms` (matching `hid_strokes`), scaled rapid-stroke tail settle (`<= 80ms`) from `16ms` to `10ms`, and added `total_frames` telemetry to `strokes` and `svg_path` responses.
- **Dynamic frame-aware stroke timeout budgeting (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Added `estimate_stroke_batch_frames()` and `stroke_batch_timeout_extra()` so both `ProtocolSession::hid_stroke` / `hid_strokes` and `IosCoreDeviceBackend::stroke` / `strokes` allocate per-frame transport headroom (`35ms/frame`, capped at `240s`), preventing premature mid-batch timeouts over high-RTT Wi-Fi / Tailscale links.
- **Instant on-demand `PLI+FIR` keyframe refresh for live HEVC stream screenshots & mirror joins (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Added `request_keyframe()` (backed by `tokio::sync::Notify` wakeups with `100ms` cooldown) on `HidAuthGate`, `ActiveRecording`, and `ProtocolSession::request_hevc_keyframe()`.
  - `subscribe_video()` now triggers an immediate on-demand RTCP `PLI+FIR` IDR request, and `capture_live_stream_screenshot()` (`--via-stream` / `method="stream"`) waits up to `450ms` for the brand-new post-action IDR frame (only falling back to the cached IDR on static screens), eliminating up-to-3-second stale-keyframe captures while staying ~200–300ms fast.

## 0.4.12 - 2026-12-21

### Features & Performance

- **Batched multi-stroke `strokes` + Pure-Rust SVG Path Flattener `svg_path` (`agent-iphone-protocol`, `agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`)**:
  - Added `ProtocolSession::hid_strokes()` transmitting up to 512 strokes over a single persistent `UniversalHID` stream with one HID gate preflight, configurable inter-stroke `gap_ms` (default 20ms), sharp-corner dwell preservation, strict no-auto-retry after first contact, and one post-batch AX invalidation — eliminating per-stroke IPC/lock/gate overhead for complex drawings.
  - Added a zero-dependency pure-Rust W3C SVG path `d` flattener (`agent_iphone_protocol::svg_path`) supporting `M/m`, `L/l`, `H/h`, `V/v`, `C/c`, `S/s`, `Q/q`, `T/t`, `A/a` (full W3C F.6.5 elliptical arc conversion), and `Z/z` with aspect-preserving `fit_box` (`x`, `y`, `width`, `height`) or `scale` + offset transforms.
  - Exposed `action="strokes"` (`draw_paths`/`polylines`), `action="svg_path"` (`draw_svg`), QuickJS `phone.strokes(strokes, opts)` and `phone.svgPath(d, opts)`, MCP `phone_act` schema fields, and `agent-iphone stroke --svg-path "..." --x ... --y ... --width ... --height ...`.
- **Periodic 3-second IDR Keyframe (`PLI+FIR`) refresh (`agent-iphone-protocol`)**:
  - Updated `ScreenRecorder` and `DisplayStreamHandle` to periodically issue RTCP `PLI+FIR` keyframe requests every 3 seconds during active HEVC streaming/recording, giving recorded MP4s frequent seekable keyframes (~15–20 per 40s instead of 1) and keeping cached in-memory keyframes fresh.
- **Vision/OCR fallback for `read` (`agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`)**:
  - Added `PhoneClient::read_with_fallback(..., fallback)` (`"vision"`, `"auto"`, or `"ocr"`) across CLI (`agent-iphone read --fallback vision`), daemon IPC, MCP `phone_read`, and QuickJS `phone.read({ fallback: "vision" })` so Metal/Canvas apps where RemoteAX is unavailable (e.g. Apple Freeform) return structured Vision/OCR elements in the same schema (`source: "vision_fallback"`) instead of failing with `AX_UNAVAILABLE`.
- **Fast Live HEVC Stream Screenshot (`--via-stream` / `method="stream"`) (`agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`)**:
  - Added `method="stream"` (`live_hevc_stream`) in `PhoneClient::observe()` and `--via-stream` on `agent-iphone screenshot` to decode the latest frame directly from an active `DisplayStreamHandle` / `ScreenRecorder` HEVC stream via host `ffmpeg` with automatic orientation transpose (~50ms vs 2.5–5s PNG transfer over Wi-Fi), seamlessly falling back to `ScreenCaptureService` when no stream is active or `ffmpeg` is absent.

## 0.4.11 - 2026-12-21

### Improvements & Ergonomics

- **Sharp-corner preservation for `hid_stroke` (`agent-iphone-protocol`)**:
  - Added `resample_stroke_path_with_corners()` (wired into `ProtocolSession::hid_stroke()` with `2` corner dwell frames) so interior vertices with turning angles `> 40°` (polygons, stars, geometric handwriting) land on their exact `(u16, u16)` coordinates with a brief velocity arrest for crisp PencilKit corners while smooth curves (`<= 40°`, e.g. circles, sine waves, Lissajous, swooshes) retain pure fluid arc-length resampling.
- **Auto-oriented landscape MP4 `tkhd` rotation (`agent-iphone-core`)**:
  - Updated `PhoneClient::record("start", ...)` to automatically resolve ISO BMFF `tkhd` clockwise rotation (`landscape_left -> 270`, `landscape_right -> 90`, `portrait_upside_down -> 180`, `portrait -> 0`) from live device geometry whenever `--rotation` is omitted, and include `"rotation"` in the start payload so landscape iPad recordings play upright automatically.
- **Transient AX cooldown reset on app switch (`agent-iphone-protocol`)**:
  - Automatically clear a single-strike transient AX timeout cooldown (`ax_consecutive_timeouts == 1`, such as leaving an infinite Metal/PencilKit canvas like Apple Freeform) on successful `launch_app` or Home button press while preserving exponential backoff (`>= 2` consecutive timeouts) on genuinely AX-unresponsive builds.
- **CLI `script -f / --file <PATH>` (`agent-iphone`)**:
  - Added `-f` / `--file <PATH>` to `agent-iphone script` across both local and warm-daemon dispatch so multi-line QuickJS automation/drawing scripts can be executed directly from disk.

## 0.4.10 - 2026-12-21

### Features

- **Continuous multi-point freehand `stroke` gesture (`agent-iphone-protocol`, `agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`)**:
  - Added arc-length-uniform polyline resampling (`resample_stroke_path`) and `ProtocolSession::hid_stroke()` transmitting a single continuous `TOUCHSCREEN_STATE_CONTACT` stream with deadline-anchored ~90 Hz pacing and zero mid-stroke lifts (ideal for Apple Freeform / PencilKit curves, circles, shapes, and handwriting).
  - Wired `action="stroke"` (with `draw_path`/`polyline` aliases and `StrokePoint` accepting `[x, y]` or `{"x", "y"}`) into `PhoneBackend::stroke`, `IosCoreDeviceBackend` (with `ensure_hid_gate_ready()` preflight), `MockBackend`, `PhoneClient::act` (with full landscape/portrait `to_oriented_hid_point` rotation), MCP `phone_act` schemas (`ActParams`/`CompactActParams`), QuickJS `phone.stroke(points, opts)`, and the first-class CLI subcommand `agent-iphone stroke --points '...'` across both local and daemon dispatch.

## 0.4.9 - 2026-12-21

### Fixes & Ergonomics

- **Orientation-consistent landscape `status` / `ensure_geometry` dimensions & canonical `device_class` (`agent-iphone-protocol`, `agent-iphone`)**:
  - Updated `parse_display_info_fields()` so landscape CoreDevice `display_info` payloads (e.g. iPad Air 4 hardware panel `[1640, 2360]` with `currentDeviceOrientation: "landscapeLeft"`) report oriented `screen_width: 2360, screen_height: 1640, point_width: 1180, point_height: 820` matching `observe` pixel space instead of inverted portrait dimensions, preventing `ensure_geometry()` from caching transposed coordinates before the first `observe`.
  - Fixed `DeviceClass` JSON serialization so `IPhone`/`IPad` emit `"iphone"`/`"ipad"` instead of `"i_phone"`/`"i_pad"` (while keeping `"i_phone"`/`"i_pad"` serde deserialization aliases for backward compatibility).
- **Sparse centered landscape AX 90° rotation (`agent-iphone-protocol`)**:
  - Extended portrait-in-landscape detection in `ax_tree::build_screen()` and `AxScreen::normalize_orientation_frames()` with a conservative rotated-text-strip heuristic (`tall_labeled >= 2 && wide_labeled == 0` inside portrait width) so sparse centered landscape screens (such as iPad Lock Screen where all centered elements stay below `y + h <= 820`) also rotate into pixel-exact landscape coordinates while remaining strictly idempotent.
- **Warm-daemon `screenshot --fast` dispatch & `script -e` / positional expression shorthand (`agent-iphone`)**:
  - Routed `agent-iphone screenshot --fast` / `--budget-ms` through the warm running daemon instead of bypassing IPC and opening a cold Wi-Fi tunnel, preserving `fast_mode`, `elapsed_ms`, `budget_ms`, and `within_budget` reporting.
  - Added `-e` / `--eval` aliases and optional positional expression support on `agent-iphone script` (e.g. `agent-iphone script -e "phone.status()"` or `agent-iphone script "phone.status().ok"`).

## 0.4.8 - 2026-12-21

### Features, Speedups & Fixes

- **Landscape iPad/iPhone AX frame clipping & coordinate rotation (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Detected hardware-portrait child `AXFrame`s emitted inside landscape `application` roots (`width > height`, e.g. iPadOS 27 `1180×820`) in `ax_tree::build_screen()` so the right third of landscape screens is no longer silently dropped as off-screen.
  - Added `AxScreen::normalize_orientation_frames()` and wired it across `read`, `ax`, `find`, `observe`, `tap`, `type`, `scroll --until`, `wait`, and `settle_paste_permission`, rotating portrait child frames into interface landscape space (`landscape_left` / `landscape_right`) for pixel-exact `@eN` overlays and AX taps.
- **Text-only OCR fast path, zero-alloc gamma lift, zero-decode PNG IHDR & real `.jpg` output (`agent-iphone-vision`, `agent-iphone-core`)**:
  - Added `OcrOptions::skip_icon_detector` and routed `ElementsMode::Ocr`, `wait --text`, and text-only `find`/`tap`/`scroll --until` fallbacks directly through local `&RgbImage` OCR (`onnx-ocr`) without re-decoding PNGs or running the 33 MB `aether_ui_omega_detect.onnx` icon detector; routed pure `wait --changed` directly through `ElementsMode::None`.
  - Moved dark-mode gamma lifting into the post-resize NCHW normalization loop across DBNet, AetherUI/D-FINE, and OmniParser (eliminating two 11.6 MB full-res RGB passes per frame).
  - Added a 26-byte PNG IHDR fast path for `observe --elements-mode none` / `screenshot` (skipping full PNG pixel decode when no overlays or inline encoding are needed), and encoded genuine JPEG bytes (`0xFF 0xD8`) when `--output *.jpg` / `*.jpeg` is requested.
- **CLI & QuickJS ergonomics (`agent-iphone`, `agent-iphone-core`)**:
  - Fixed `agent-iphone --human status` to report `iPad (<product_type>) (iPadOS ...)` on iPads instead of hardcoded `iPhone`.
  - Added `--seconds` alias on `record` (matching `record --help`) and `--limit` alias on `syslog`.
  - Added `phone.scroll(direction, opts)` and options forwarding on `phone.home(opts)`, `phone.launch(bundle_id, opts)`, and `phone.key(key, opts)` in QuickJS scripts.

## 0.4.7 - 2026-12-21

### Features & Fixes

- **Idle HID gate preflight & automatic Wi-Fi tunnel recovery (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Added `ProtocolSession::warm_hid_gate()` propagating fatal tunnel/socket errors (`device socket io failed`, `BrokenPipe`, `Timeout`) BEFORE any HID touch frame is transmitted (`NoEffect`), paired with `IosCoreDeviceBackend::ensure_hid_gate_ready()` single-reconnect recovery across `tap`, `tap_with_hold`, `double_tap`, `long_press`, `drag`, and `pinch`. Eliminates the ~22 s `device socket io failed` failure on the first gesture after `idle_stream` teardown without ever auto-retrying after touch transmission.
- **Exponential AX negative-cache backoff & fast re-probe (`agent-iphone-protocol`)**:
  - Added consecutive timeout tracking (`ax_consecutive_timeouts`) with exponential cooldown (`60s -> 5m -> 15m`) and capped re-probe timeout (`2.5s`, no double self-heal retry) in `read_ax_screen()` and `read_ax_screen_fast()`, eliminating recurring ~10–12 s stalls every 60 s on AX-unresponsive iOS/iPadOS 27.2.1 builds.
- **First-class `agent-iphone scroll` CLI subcommand & Vision fallback for `scroll --until` (`agent-iphone`, `agent-iphone-core`)**:
  - Added `agent-iphone scroll <down|up|left|right>` (supporting `--duration`, `--steps`, `--until`, `--max-steps`, `--observe-after`, `--allow-while-locked`) across both local and daemon dispatch paths.
  - Added automatic Vision/OCR fallback inside `act(action="scroll", until=...)` when `remoteAXService` is unavailable.
- **`record --duration` CLI alias (`agent-iphone`)**:
  - Added `--duration` alias for `--max-seconds` on `agent-iphone record start` / `clip`.

## 0.4.6 - 2026-12-21

### Features & Fixes

- **AX-unresponsive fast-fail & automatic Vision/OCR fallback (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Made `ProtocolSession::read_ax_screen()` and `read_ax_screen_fast()` honor the `ax_unhealthy_until` cooldown (60 s) and tighten per-attempt timeouts instead of stalling ~25 s on iOS/iPadOS 27.2.1 builds where `remoteAXService` is unresponsive.
  - Added automatic Vision/OCR fallback (`observe --elements-mode vision`) to `PhoneClient::find()` and `tap` / `double_tap` / `long_press` selector/label target resolution when `remoteAXService` times out or is in cooldown, rotating matched pixel centers through `to_oriented_hid_point` so landscape iPad text-label taps land accurately without manual `@eN` or coordinates.
  - Upgraded `read()`, `ax_walk()`, and `doctor --device` (`probe_ax_fast` bounded to 3 s) to fail fast with an actionable `AX_UNAVAILABLE` hint instead of hanging 25 s.
- **Expose configured/active Wi-Fi & Tailscale targets in `devices` and `doctor` (`agent-iphone-core`)**:
  - Cached `PhysicalDeviceInfo` on `IosCoreDeviceBackend::status()` and surfaced configured/env `tailnet_ip` / `wifi_host` (enriched with saved Wi-Fi endpoints and live metadata, deduplicated against `tunneld`) in `list_devices()` and `list_devices_with_mdns()` so `agent-iphone devices` and `agent-iphone doctor` list active Wi-Fi/Tailscale targets alongside USB devices.
- **Opt-in `--reuse-observation` for rapid consecutive `@eN` taps (`agent-iphone-core`, `agent-iphone`)**:
  - Added `PhoneAction.reuse_observation` and `agent-iphone tap --reuse-observation` to preserve the cached observation across consecutive taps on static layouts (e.g. calculators, keypads) while keeping strict single-use `STALE_OBSERVATION` validation whenever `observation_id` is explicitly provided.
- **Runtime & packaging hygiene (`agent-iphone-vision`, `Cargo.lock`)**:
  - Disabled ONNX Runtime telemetry during `ort::init_from` initialization and updated yanked `owned_ttf_parser` in `Cargo.lock`.

## 0.4.5 - 2026-12-21

### Fixes & Performance

- **Eliminate ~830 ms CLI startup overhead on headless Linux (`agent-iphone-core`)**:
  - Stopped synchronously spawning `secret-tool lookup` + `secret-tool store` (750 ms timeout) inside `ApprovalBroker::ensure_seal_key_for_parent()` when `<runtime_dir>/.approvals.hmac.key` already exists on disk (preserving OS Keychain recovery and initial mirroring on first creation).
- **Fix Wi-Fi `crashes` 200-file fetch blowup & AFC timeout (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Pushed `process`, `limit`, and `include_retired` filtering directly into `PhoneBackend::crashes_filtered()` / `IosCoreDeviceBackend` so `crashes --limit 5` pulls only 5 `.ips` files over Wi-Fi `CrashReportCopyMobileClient` instead of inflating `fetch_limit` to 200 and timing out at 30 s.
  - Added an internal deadline buffer and 6 s per-file pull timeout in `ProtocolSession::list_crashes_universal()` so slow `.ips` reads never cancel the outer call or evict a healthy Wi-Fi tunnel, and prevented explicit Wi-Fi targets from falling back to misleading USB-only `no USB device matching UDID` errors.
- **Preserve landscape geometry across `status()` & trim tap latency (`agent-iphone-core`, `agent-iphone-protocol`)**:
  - Stopped `PhoneClient::status()` from overwriting an already-known landscape `last_geometry` (learned from `observe()`) with hardware panel portrait dimensions from `device_info()`.
  - Raised `AX_UNHEALTHY_COOLDOWN` from 20 s to 60 s on AX-unresponsive builds and set `include_image: false` on internal fallback re-observations for `@eN` target resolution.

## 0.4.4 - 2026-12-21

### Fixes & Performance

- **Multi-device read-only `script` daemon routing & monotonic `allow_control` clamping (`agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`)**:
  - Routed read-only `script` / `phone_script` requests through the targeted daemon (`AGENT_IPHONE_SOCKET`) with monotonic `allow_control` clamping (`daemon_allow_control && req_allow_control`) instead of falling back to local USB auto-discovery (preventing multi-device setups from hitting a different local USB device).
- **Landscape iPad / iPhone HID coordinate rotation (`agent-iphone-core`, `agent-iphone-protocol`)**:
  - Preserved exact canonical orientations (`landscape_left`, `landscape_right`, `portrait_upside_down`, `portrait`) across `ensure_geometry()` and `observe()`.
  - Switched all HID touch/gesture/slider/pilot coordinate conversions (`tap`, `double_tap`, `long_press`, `drag`, `scroll`, `swipe`, `pinch`, banner dismiss, `unlock`, and coordinate risky-label hit-testing) to `to_oriented_hid_point` / `hit_test_elements_at_hid_oriented` so landscape iPad taps and gestures land accurately on physical digitizer coordinates.
- **Wi-Fi XPC client reuse & `observe` tunnel preservation (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Fixed `ProtocolSession::sync_supervisor_invalidation()` so a supervisor invalidation only runs once per generation bump instead of clearing all cached XPC clients on every subsequent RPC, and skipped USB-only `HeartbeatClient` over Wi-Fi RemotePairing where `heartbeat.shim.remote` immediately drops on iOS/iPadOS 27.2.1.
  - Replaced external `tokio::time::timeout` cancellation of `read_ax` in `observe()` (`auto` mode) and `RowAnchorRef` resolution with bounded `probe_ax_fast` so AX-unresponsive builds never evict the healthy Wi-Fi CDTunnel.
  - Raised daemon client IPC timeout for `observe`, `crashes`, and `qa` to `75 s` to stay above the `55 s` Wi-Fi screenshot backend timeout.
- **iPad landscape Vision/OCR polish (`agent-iphone-vision`)**:
  - Filtered the top `2.8%` iPadOS landscape status bar strip in `fuse_text_and_icons_with_roles` and expanded horizontal DBNet unclip margin on narrow single-glyph detections (improving single-digit recognition such as `'1'`).

## 0.4.3 - 2026-12-21

### Fixes & Performance

- **Eliminate ~35 s AX-unresponsive stalls on `launch_app` / `act` over Wi-Fi (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Replaced external 400 ms `tokio::time::timeout` cancellation of `read_ax` in `resolve_foreground_context_detailed()` (which dropped `SessionSlotGuard` and evicted the entire Wi-Fi CDTunnel on every `act()`) with an internal bounded `PhoneBackend::probe_ax_fast` / `ProtocolSession::read_ax_screen_probe` returning `ProtocolError::AxTimeout` so the healthy tunnel stays warm.
  - Bounded `ensure_input_unlocked()` and foreground-settle AX probes via `probe_ax_fast`, added a 20 s negative AX cooldown (`AX_UNHEALTHY_COOLDOWN`) after stalled probes, cached unimplemented `getlockstate` (`CoreDevice.ActionError` code 2 on iOS 27.2.1), cached `probe_backlight()` (5 s TTL), and wired fresh `DarwinPushSnapshot::known_lock_state()` fallback into `device_info()`.
- **Fix Camera / FaceTime / Magnifier Wi-Fi screenshot captures (`agent-iphone-protocol`, `agent-iphone-core`)**:
  - Raised minimum Wi-Fi screenshot timeouts (`45 s` protocol / `55 s` backend) so 16-bit Display-P3 camera viewfinder PNGs (~16 MB) complete cleanly over Tailscale/Wi-Fi.
  - Stopped wasting a reconnect retrying `"jpeg"` when iOS 27.2.1 rejects `ScreenshotImageFormat` (`NSCocoaErrorDomain` 4864), falling straight back to PNG without dropping the capture client.
  - Added bounded backoff retries (`300 ms` / `700 ms` with `display_uid` reset at protocol layer + one clean session reconnect retry at backend layer) for transient `device socket io failed` errors during Metal / `AVCaptureSession` transitions.
- **CLI `--allow-while-locked` for `home` and `launch` (`agent-iphone`)**:
  - Added `--allow-while-locked` to `agent-iphone home` and `agent-iphone launch` (both local `--no-daemon` and daemon RPC paths) and updated the `DEVICE_LOCK_UNKNOWN` hint to document the flag.

## 0.4.2 - 2026-12-20

### Performance

- **CoreDevice XPC client reuse & fast `AudioOnly` HID warmup (`agent-iphone-protocol`)**:
  - Reuses persistent XPC clients (`hid`, `indigo`, `app_service`, `device_info`) across commands with epoch-coupled invalidation on error, sleep, and supervisor heartbeat termination.
  - Wakes the default `AudioOnly` HID auth gate immediately on the first received audio RTP packet (keeping `UIScreen.main.isCaptured == false`), uses a 24 kHz AAC-ELD audio clock, 1024 Hz RCTL cadence, 5 s keyframe stall watchdog, and selective SSRC stream stop.
  - Offloaded blocking MP4/PNG/IPA/DDI/audio/MITM/pairing I/O and crypto onto `tokio::task::spawn_blocking` / `tokio::fs` with 64 KiB `BufWriter` MP4 output, and filters/sorts/truncates crash logs before AFC `get_file_info` to eliminate N+1 stat roundtrips.
- **Fast RemoteAX & embedded USB mux (`agent-iphone-protocol`, `agent-iphone-mux`)**:
  - Tuned RemoteAX quiescence debounce (100 ms), initial wait (20 ms), and multi-chunk assembly, added `ProcessBundleCache` `bundle_id` enrichment, and attributed `WKWebView`/child-process elements with `app_pid`.
  - Added zero-copy mux frame slicing, USB bulk ZLP framing, Apple T2 (`0x1905`) PID support, and usbmuxd device-change watch streaming.
- **Single-decode `observe()` & `ort 2.0.0-rc.15` GPU EPs (`agent-iphone-vision`, `agent-iphone-core`)**:
  - Decodes captured PNG screenshots once per `observe()` call (including 16-bit Display P3 PNG downscaling) and shares the decoded image across OTP redaction, OCR, AetherUI ONNX, and SoM rendering.
  - Upgraded `ort` to `2.0.0-rc.15` with soft-fallback GPU execution providers (`CoreML -> CUDA -> DirectML -> WebGPU -> CPU`), per-model session locks, `ort_runtime_available()` gating, and removed the legacy `MobileCLIP2-S0` path.
- **Compact MCP envelopes (`agent-iphone-mcp`)**:
  - Switched `tools/call` success and error JSON payloads to compact single-line `serde_json::to_string` (~20–35% lower token usage) and updated tool catalog docs (`30 Full / 5 Compact`).

### Compatibility, Reliability & Security

- **iOS 27.3 / CoreDevice 699.2 & connection supervision (`agent-iphone-protocol`)**:
  - Added optional CoreDevice 699.2 DDI metadata, shake simulation, and orientation helpers with clean fallback on older iOS builds, wired active display `(displayId, uniqueId)` into capture/HID paths, and integrated `ConnectionSupervisor` + `LiveHeartbeatMonitor`.
  - Guarded USB RemotePairing against overwriting cached pairing records except on `PairVerifyFailed`, added concurrent port `49152` + mDNS preflight, USB `WebInspector` blank-dict flush framing, and multi-interface IPv4 mDNS multicast joins.
- **Input, OCR, QuickJS & lock hardening (`agent-iphone-protocol`, `agent-iphone-vision`, `agent-iphone-core`)**:
  - Improved `app_only` filtering (`app_pid`), excluded iOS 26/27 EN+KR scroll-bar indicators from occlusion checks, added read-only `openApp` foreground settle + `Home` escape, biased `FillText` focus taps away from inline child controls, added secure password-mask readback verification + surrogate-safe `<=32` UTF-16 chunking, and upgraded macOS Apple Vision OCR to `topCandidates(3)` with CJK/digit tie-breaking.
  - Upgraded `rquickjs` to `0.15.0` and added Promise/thenable + `rt.is_job_pending()` rejection (`SCRIPT_ASYNC_UNSUPPORTED`) so accidental `async`/`await` scripts fail fast instead of returning silent `ok: true`.
  - Switched `ControlLock` lease expiry and `wait()` deadlines to monotonic `Instant` with replug-safe epoch floors, removed the direct `idevice` dependency leak from `agent-iphone-core` (via `fetch_usb_crash_reports_afc`), pruned unused `idevice` features, and dropped the unused `ndarray` dependency.

## 0.4.1 - 2026-12-17

### Fixes & Operator UX

- **Remove automatic and overlapping manual lock latches**:
  - Added `agent-iphone stop [--reason ...] [--clear]` as the single explicit manual halt command, with `agent-iphone resume` (and `stop --clear`) clearing `pause_state.json` plus any legacy `kill_switch.json`, `estop.json` (global and per-device), `session_taint.json`, and `hid-quarantine/*.quarantine.json` markers in one command.
  - Stopped `HardwareKillSwitch` and `HIDInputQuarantine` from blocking `act`, `fill_secret`, `unlock`, `mitm`, and `pilot`, and removed automatic `HIDInputQuarantine` latching on multi-device canvas timeouts (`canvas.rs`).
  - Made MCP/RPC `phone_pause` release virtual HID/DisplayService so the user can type without latching a persistent `PAUSED_BY_HUMAN` lock, rejected MCP/RPC `estop` triggers (`OPERATOR_ONLY`), and disabled RPC/CLI `kill-switch --trip` latching.
  - Updated `DEVICE_LOCKED` / session-taint handling (from #8) and fixed the `tests/tear/safety_canvas.tear.ts` MBT model to match auto-clearing taint on fresh `observe`.

## 0.4.0 - 2026-12-14

### Features

- **AetherUI ONNX UI detector & AX-aware dual-slot routing (`minpeter/aether`, Apache-2.0)**:
  - Integrated commit- and SHA-256-pinned [`minpeter/aether`](https://huggingface.co/minpeter/aether) ONNX UI detection across all 5 variants (`aether-nano-v1`, `aether-s-v1`, `aether-pro-v2`, `aether-omega-s-v2`, `aether-omega-pro-v1`), defaulting to the dual-slot pair (`aether-nano-v1.onnx` primary + 10-role semantic `aether-omega-s-v2.onnx` secondary).
  - Automatically routes between the fast primary detector on AX-rich screens and the lazily loaded 10-role semantic Omega detector on sparse/zero-AX screens (canvas/WebView/game UIs), with toolbar-peer confidence rescue and safe fallback when only the Omega slot is cached.
  - Added typed CLI subcommands `agent-iphone models {status|download|download-aether|install-aether|verify|clear}` with `--variant` (`dual|nano|s|pro|omega-s|omega-pro`), unified `--base-url` / `AGENT_IPHONE_MODEL_BASE_URL`, per-slot SHA-256 verification status, and enriched `doctor` vision readiness hints.
- **Deterministic toggle-switch `[ON/OFF]` state tagging & SoM color badges**:
  - Added sub-millisecond RGB pixel switch state classification (`classify_switch_state_rgb`, `annotate_switch_states`) using track chroma and white-thumb horizontal balance across Light and Dark modes, guarding against solid-colored button false positives and left-column toggle misses.
  - Annotates toggle switches with `role = "switch"`, `value = Some("on" | "off")`, and paired same-row text labels, while preserving AX `value` across Vision+AX fusion.
  - Updated Set-of-Mark rendering (`draw_som_markup`) with `OnceLock` cached CJK/Korean font fallback (zero `.notdef` tofu), orientation-invariant scaling, and non-occluding emerald (`ON`) / slate (`OFF`) switch gutter badges.
- **CLI operator UX (`--human`, `--lang en|ko`, `config`, `setup`, `batch` files)**:
  - Added global `--human` readable terminal formatter and `--lang en|ko` (`AGENT_IPHONE_LANG`) localization across `observe`, `models`, `doctor`, `canvas`, `status`, `devices`, and errors while keeping JSON as the default contract.
  - Added `agent-iphone config {show|path|init|get|set|unset}` (`0600` TOML config) and `agent-iphone setup`, plus file / `@file` / `-` (stdin) support in `batch`.
- **PP-OCRv4 recognition & DBNet vision pipeline overhaul**:
  - Switched `run_ppocr_rec_batch` right-padding to canonical `0.0` mid-gray zero-padding, added bounded width-ratio batch bucketing (`partition_rec_batches`), auto-softmax CTC confidence calibration, multi-space normalization (`normalize_ocr_whitespace`), 1–2 char decorative dot noise filtering, and Pareto-optimal `1088px` DBNet resizing for tall Retina displays (`>=2000px`).
  - Added role-aware `dedup_ui_boxes_with_roles`, disclosure-chevron collapse protection, Dynamic Island status-bar filtering (`0.075` ignore band), OLED dark-mode blank-screen guard, directional area-bounded `fuse_ax_and_ocr`, and expanded OTP visual redaction (wide-spaced/split/fullwidth/alphanumeric/CJK codes).

### Security & Reliability Hardening

- **Core safety & session isolation (`agent-iphone-core`)**:
  - Extended lock-screen input guards to `slider` and `fill_secret`, blocked clipboard/pasteboard secret injection in `fill_secret`, honored `dry_run` + HID quarantine in `unlock_with_passcode`, and enforced `0600` + UDID/LAN-IP/email redaction on `diagnose()` and `audit.jsonl`.
  - Closed fail-open and race gaps across `ControlLock` (TOCTOU lease release & corrupt lease/epoch), `HardwareKillSwitch`, `HIDInputQuarantine`, `active_agent_pids.json` (`fs2` RMW locking), `VlmPilot` (`allow_while_locked` stripping & cross-verb duplicate commit guard), `CanvasOrchestrator` (mid-flight timeout taint/quarantine & fail-closed E-STOP), `FlowRunner` (`open_url` dispatch, no process-env exfiltration, hard safety halts never swallowed by `optional: true`), QuickJS `scripting` (AX handle tap, pinned `session_key`), `Selector` (case-insensitive roles & recursion cap), and `ipc`/`driver` (4 MiB bounded JSON-RPC frames, `kill_on_drop`, Android clipboard restoration).
- **MCP server & HTTP/OAuth hardening (`agent-iphone-mcp`)**:
  - Blocked `allow_while_locked` smuggling, closed local read-only gaps (`phone_record`, `phone_connect`, `phone_doctor(reset_stream)`, `phone_control_lock`), enforced strict `.png`/`.mp4` no-symlink runtime confinement, unified OAuth scopes and PKCE/DCR/form-encoded token validation, hardened HTTP header/body/session limits and constant-time auth comparison, tightened JSON-RPC 2.0 & `schema_compat` handling, updated v0.4.0 Aether/switch tool schemas, and isolated `whisper.cpp` audio temp files with `0600` permissions and `kill_on_drop`.
- **CLI, Replay, Mirror & Installer (`agent-iphone-cli`, `scripts/`)**:
  - Enforced the `0/1/2/3/4` exit-code contract across all subcommands, closed daemon dispatch parity gaps (`fill-secret`, `crashes`, `ddi`, `diagnose --html/--otel-out`), fixed `observe --canvas` fleet construction and `resume --udid` routing, hardened `serve-mirror` (mandatory `--allow-remote-approval` for non-loopback binds, header/body/read timeouts, `--token-env`), enforced anti-self-approval across `base_runtime_dir` and `repl estop clear`, hardened `replay_report` (`0600` atomic no-symlink writes, UUIDv4 OTel `traceId`, real span durations), and fixed `add-mcp`, `install.sh` (Rosetta 2, CRLF checksums, atomic install), `bench_suite.py`, `check-layers.py` (Rust 2024 `#[unsafe(...)]` & raw/char literal lexer), and `ci-headless-smoke.sh`.
- **USB Mux & iOS Protocol (`agent-iphone-mux`, `agent-iphone-protocol`)**:
  - Hardened V2 `FrameDecoder` resynchronization on corrupt frames and split tail headers, fixed fake-TCP `FIN|ACK`/backpressure/window/port-wrap handling, evicted dead `MuxEngine` instances with live `Listen` attach/detach events and hardened `PairRecordStore` (`0600` atomic writes + strict UDID validation).
  - Fixed `NSKeyedArchiver` `NSDictionary` encoding in `build_translator_request`, eliminated `Notify::notify_waiters()` lost-wakeup races in `remote_ax`, refreshed HEVC `ParameterSets` on rotation in `display_stream`, added DDI path-traversal protection + highest-patch selection, correlated cross-packet mDNS `A`/`AAAA` records with OOM caps and `TTL=0` goodbye handling, fixed `lockstate` UTF-8 slicing and Touch ID detection, and improved `EndpointCache`, `parse_key_combo` (`+`), and `SliderController` deadzone convergence.
- **Documentation & Verification**:
  - Synchronized `README.md`, `SKILL.md`, `llms.txt`, and `docs/` with the pure-Rust v0.4.0 CLI and AetherUI commands and added automated Clap doc-command verification tests.

## 0.3.1 - 2026-12-14

### Features

- **Multi-device `--canvas` (`agent-canvas/v1`)**: Added cross-platform auto-tiling composite observation, namespaced element refs (`ios:<udid>:eN`, `android:<serial>:eN`, short aliases like `iphone:e5`), concurrent failure-isolated batch actions, and `lucy-vd/canvas-event/v1` spatial canvas events across `agent-iphone-core`, MCP (`phone_canvas`, 30-tool catalog), and CLI (`agent-iphone observe --canvas`, `agent-iphone canvas {observe|act|status}`).
- **Deterministic simulation & property testing (`anomalyco/tear`)**: Added Rust JSON-lines state-machine harnesses (`tear_state_harness`, `tear_mux_harness`) and MBT/PBT suites (`tests/tear/`) verifying `ControlLock`, E-Stop, `TaintTracker`, `HIDInputQuarantine`, `request_id` idempotency, USB `FrameDecoder` resync, and `--canvas`.
- **Clean-room Linux headless CI smoke**: Added `scripts/ci-headless-smoke.sh`, `.github/workflows/headless-sim-smoke.yml`, and `docs/headless-macless-ci.md` (strictly excluding Apple-SLA/GPL-encumbered simulators).

### Bug Fixes

- **`agent-iphone-mux` (`FrameDecoder::next_packet`)**: Fixed V2 frame resynchronization (`drop_corrupt_prefix`) so a corrupt USB prefix no longer clears and drops trailing valid V2 packets in the same bulk read (caught by `tests/tear/mux_resync.tear.ts`).
- **`agent-iphone-core` (`ControlPolicy::set_pause_state_path`)**: Reset stale in-memory `paused` state when switching from a default runtime dir to an isolated per-device runtime dir without a `pause_state.json`, while preserving fail-closed behavior on corrupt files.
- **`agent-iphone-cli`**: Boxed `run_canvas_subcommand` / `run_observe_canvas` futures and streamlined CLI parser test stack allocations to keep debug-mode test threads within the default 2 MiB stack.

## 0.3.0 - 2026-12-13

### Highlights

- **Pure-Rust 6-crate workspace** (`agent-iphone-mux`, `agent-iphone-protocol`, `agent-iphone-vision`, `agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`) shipping standalone native `agent-iphone` and `agent-iphone-mcp` binaries across Linux (`x86_64`/`arm64`), macOS (`arm64`), and Windows (`x86_64`/`arm64`) with zero Python runtime dependency.
- **Licensing & Third-Party Notices (#4)**: Workspace licensed under `AGPL-3.0-only` (commercial dual licensing available), with all `HyunSeob/iphone-cli`-derived modules (`ax_archive.rs`, `ax_tree.rs`, `mp4.rs`, `remote_ax.rs`, `selector.rs`) and fixtures remaining under the MIT License and bundled with `LICENSE` / `LICENSE-MIT` / `THIRD_PARTY_NOTICES` across all 6 crates and release archives.

### Minor Changes

- `batch` / `phone_batch` now support declarative flow steps, matching what the README always claimed:
  - `read_list` returns an ordered AX element list with `@eN` refs (`role`, `label`, `exact`,
    `app_only`, `include_offscreen`, `full`, `limit`, `max_age_ms`) and can `store` the result as a
    template variable (`{{rows.elements.2.value}}`) for later steps.
  - `assert` fails the step with `ASSERT_FAILED` (including a `details.condition` / `details.state`
    echo) unless `label` / `text` / `identifier` / `role` / `ref` / `count_gte` holds, with optional
    `timeout` polling.
  - `when` evaluates the same predicate and runs `then` or `else` nested steps, capped at
    `FLOW_MAX_DEPTH` (8) with `FLOW_DEPTH_EXCEEDED` beyond that.
  - `@eN` refs from `read_list` resolve for later `tap` / `press` steps in the same flow (label →
    identifier → point coordinates), so no fresh `observe` is needed between read and act.
  - CLI gains `--args-json`, `--continue-on-error`, and `--list-elements-at-end`; MCP gains
    `list_elements_at_end` and documents the step forms in the `phone_batch` schema.
- `agent-iphone daemon start --detach` forks a session-scoped daemon, waits for the socket to answer,
  and returns — so `syslog`, keep-awake, and control-lock state survive across CLI invocations
  without a separate systemd unit.
- The mock backend ships two deterministic crash reports, so `crashes` / `phone_crashes` /
  `repl crashes` are exercisable offline instead of always returning `CRASH_REPORTS_UNAVAILABLE`.
- README/SKILL/llms.txt now document the flow steps that actually exist, `daemon start --detach`, and
  the `PATH_NOT_ALLOWED` confinement for `push` host paths.

- Embed a pure-Rust usbmux over USB (`agent-iphone-mux`), so Linux no longer needs the `usbmuxd`
  package, daemon, or service:
  - `agent-iphone` starts an embedded muxer on `$XDG_RUNTIME_DIR/agent-iphone/usbmuxd.sock` on first
    device access and speaks the Apple multiplex protocol (version handshake, setup, fake-TCP) to the
    USB endpoints directly. macOS and Windows keep using their platform muxer by default.
  - A usbmuxd-compatible socket is served alongside it (`ListDevices`, `Listen`, `ReadBUID`,
    `ReadSystemBUID`, `ReadPairRecord`, `SavePairRecord`, `DeletePairRecord`, `Connect` with raw tunnel
    handoff), so stock `libusbmuxd` tools work against `USBMUXD_SOCKET_ADDRESS=UNIX:<socket>`.
  - USB lockdownd pairing records move to `~/.config/agent-iphone/pair-records/` at `0600`, replacing
    root-owned `/var/lib/lockdown`.
  - New `AGENT_IPHONE_MUX` (`auto` / `embedded` / `system`) and `AGENT_IPHONE_USBMUXD_SOCKET`
    (`UNIX:/path` or `host:port`) controls, and `agent-iphone doctor` now reports the active backend
    under `checks.mux`.
  - `contrib/90-agent-iphone.rules` grants the seat user access to Apple USB nodes via
    `TAG+="uaccess"`; without it the kernel default leaves them `root:root 0664`.
  - A second process attaches to the muxer already running for the same user instead of competing for
    the USB interface, and the embedded muxer steps aside for a system `usbmuxd` that holds the device
    rather than reporting an empty device list.
  - The muxer can listen on loopback TCP (`AGENT_IPHONE_MUX_TRANSPORT=tcp`) as well as a unix socket,
    which is the transport a Windows host would use.
- `agent-iphone unlock --passcode <handle>` unlocks a Home button (Touch ID) iPhone with an
  operator-held numeric passcode:
  - It wakes the display with a long Home press, clicks Home on the lit lock screen to raise the
    Touch ID sheet, opens the keypad with its passcode button, and taps the digits at centres read
    once from the keypad, because a tree read between taps can come back partial while the entry
    dots animate.
  - The passcode comes from an opaque secret handle (`env://`, `keychain://`, ...), never from argv.
    A rejected passcode returns `PASSCODE_REJECTED` and is never retried; success needs two readings
    in a row without lock UI.
  - CLI-only and in-process like `fill-secret`. It honours the kill switch, quarantine, taint, pause
    and `--allow-control`, and refuses under `--require-human-approval`.

### Patch Changes

- `agent-iphone-mux` builds on macOS again: `nusb::DeviceInfo::busnum()` exists only on Linux, so the
  bus number now comes from `bus_id()` (two hex digits) elsewhere.
- `home` presses for 150 ms instead of 60 ms. A Home button (Touch ID) model ignores Home presses of
  120 ms or less, locked or unlocked, so `home` / `button home` did nothing on an iPhone SE (2nd gen,
  iOS 27.2.1); 150 ms registers as a click there.

## 0.2.0

### Minor Changes

- 28a7f9f: Add Windows host support and prebuilt `win_amd64` wheels (CPython 3.11–3.14):
  
  - Port session `ControlLock` to Win32 `LockFileEx` / `UnlockFileEx` with shared/exclusive non-blocking semantics and atomic retry on Windows.
  - Support authenticated loopback TCP IPC for the persistent daemon and `DaemonClient` on Windows alongside Unix domain sockets on Linux/macOS, plus Windows detached daemon spawn flags.
  - Add `%LOCALAPPDATA%\agent-iphone\runtime` runtime path resolution, Windows `doctor`/`setup` checks for Apple Mobile Device Service (`127.0.0.1:27015`), Windows Tesseract path detection, and Windows font fallbacks.
  - Expand CI, release checks (`vision.*.pyd`), and PyPI release matrix from 12 to 16 wheel targets (`linux x86_64`, `linux aarch64`, `macos arm64`, `windows amd64` × CPython 3.11–3.14).

### Patch Changes

- 200e24a: Fix USB setup on macOS when connecting a single iPhone without passing `--udid`.

## 0.1.10

### Patch Changes

- Add macOS host support and prebuilt Apple Silicon (`macosx_arm64`) wheels across CPython 3.11–3.14 alongside the Linux wheel matrix.
- d14277a: Settle pasteboard and batch post-action captures before taking screenshots, document session control locks in `SKILL.md` and `PYPI.md`, and keep control-lock daemon test socket paths within the macOS `AF_UNIX` limit.
- 462e9b4: Prepare PyPI releases through a reviewable version and changelog pull request.

## [0.1.9] - 2026-12-05

### Added
- CLI and MCP sessions can acquire, inspect, renew, and release a shared iPhone control lock. Other sessions can see the owner, reason, and expiry while a task holds the device.

## [0.1.8] - 2026-12-05

### Added
- **AX visual-highlight frame recovery & `ax_press` control** (`agent-iphone ax --include-frames`, `phone_ax(include_frames=true)`, `agent-iphone act --action ax_press`, `phone_act(action="ax_press")`): recovers pixel bounding boxes via Accessibility Inspector's `set_show_visuals(True)` frame diff and taps matched elements (including reshuffled secure keypads and capture-blocked screens) in one session.
- **Virtual HID keyboard release on pause / `wait_auth` / idle sleep**: `CoreDeviceBackend.release_hid()` and `sleep_stream()` detach `UniversalHIDService` without stopping the daemon or RSD tunnel so the iOS software keyboard immediately reappears for human typing and lazily re-acquires on the next action. `daemon status` / `ping` now reports `hid_active`, and `pause` reports `hid_released`.

### Fixed
- **Non-intrusive iOS 27 display keep-awake (`IndigoHIDService`)**: replaced the `UniversalHIDService` + `DisplayService` Shift heartbeat with `IndigoHIDService` Consumer Control Unassigned (`0x0C / 0x00`) every 12s while a session is engaged. Resets SpringBoard's `GlobalBacklightIdleTimer` during `pause`, `wait_auth`, `observe`, and post-`resume` gaps without opening `DisplayService` (Camera/Face ID remain unlocked), without registering a virtual keyboard (iOS software keyboard stays visible), and without sending `UIEvent` presses to foreground apps; stops automatically once `idle_stream_timeout_s` expires.

## [0.1.7] - 2026-12-05

### Changed
- **Wheel-only Linux packaging with compiled native `agent_iphone.vision`**: compiles `src/agent_iphone/vision.py` via Cython into `agent_iphone/vision.*.so` for CPython 3.11–3.14 on `x86_64` and `aarch64` (`manylinux`), blocks `sdist` builds in `setup.py`, adds `PYPI.md`, and validates wheel-only release contents with `scripts/check_wheels.py` across the 8-target Linux CI matrix.

## [0.1.6] - 2026-12-04

### Added
- **Neural vision + Set-of-Mark (`--som`)**: adds optional `agent-iphone[vision]` backend (RapidOCR + OmniParser ONNX icon detection) and `#3A5CFF` Cobalt Set-of-Mark bounding-box badges (`--som`, `som=true`) for `@e1..@eN` targeting, plus README Port Silver banner.
- **Keep-awake daemon heartbeat**: initial periodic keep-awake loop in the daemon to reduce screen idle lockouts during active sessions.

## [0.1.5] - 2026-12-04

### Added
- **AX ↔ OCR coordinate matching**: `phone_ax` now matches accessibility labels against the latest `phone_observe` elements and attaches `ref`, `bounds`, and `center` to matched items (plus a `matched` count and the source `observation_id`). This gives role-annotated elements tap coordinates without XCUITest.

### Documented
- Native AX frames are not exposed: attribute queries for `Frame`/`AXFrame`/`Rect`/`Position`/`Size` return nil, and `deviceFetchElementAtNormalizedDeviceCoordinate:` needs an archived `NSValue` `CGPoint` that `bpylist2` cannot emit with its fixed class map.

## [0.1.4] - 2026-12-04

### Added
- **Home-screen layout** (`agent-iphone icons` / `phone_icons`): reads SpringBoard's icon state over a paired USB lockdown and returns page/slot/type/bundle/name for apps, widgets (with container bundle ids), and folder children. Verified on iOS 27.2.1 over USB; names missing from the state are resolved from `phone_apps`.

## [0.1.3] - 2026-12-04

### Added
- **Accessibility element walk** (`agent-iphone ax` / `phone_ax`): drives the Accessibility Inspector's `axAuditDaemon` over DTX (no XCUITest/WDA) and returns real `label`/`role` pairs for the foreground app, e.g. `대화, 버튼`. Works over the no-root Wi-Fi RSD tunnel; frames are not exposed by the API, so it complements rather than replaces OCR coordinates.

## [0.1.2] - 2026-12-04

### Added
- **Adaptive multi-scale OCR**: a 2x sharpened second pass merged with the native pass by IoU (higher confidence wins, low-confidence noise filtered). `"auto"` runs it only when the native pass finds fewer than 12 elements, so dense screens keep ~2s latency while sparse screens recover small labels (e.g. lock-screen clock/date: `5°36` → `08:36`).

### Documented
- iOS 27 RSD exposes accessibility (`axAuditDaemon`) and SpringBoard shim services, but they reject plist RPC and appear to be DTX/XPC; an AX-tree adapter remains future work.

## [0.1.1] - 2026-12-04

### Added
- **AFC transport for `push`/`pull`** (`--transport afc`, `phone_push`/`phone_pull`): direct `/var/mobile/Media` access (DCIM, Books, Downloads) over a paired USB lockdown session, with 512 MiB guard, `..`/root rejection, and `0600` local writes.
- `phone_apps` now reports `developer_app` and `container_accessible` (from CoreDevice `isDeveloperApp` / `isContainerAccessible`) so callers can tell which apps accept `--domain appDataContainer`.
- README field notes: container-access gate, AFC pairing requirement, and the Indigo hardware-screenshot-combo limitation.

## [0.1.0] - Initial Public Release

### Added
- **Linux-native CoreDevice bridge** (`agent-iphone` CLI + `agent-iphone-mcp` stdio/HTTP MCP server) for physical iOS 27+ iPhones over USB or no-root Wi-Fi (`pymobiledevice3` RemotePairing + CoreDevice), with zero macOS, Xcode, WebDriverAgent, jailbreak, or root requirement.
- **Vision + OCR `@e1..@eN` interface**: lossless `ScreenCaptureService` PNG capture with bounded HEVC `DisplayService` fallback, local Tesseract OCR element extraction with dark-mode auto-inversion, structured observation diffs, stale-screen protection (`observation_id`), and `point_coords=true` 1:1 iOS logical-point inline JPEG sizing.
- **Real-device reliability & HID input**: touch (`tap`, `double_tap`, `long_press`, `swipe`, `drag`), IME-safe Korean/Unicode text entry (`Pasteboard` + `Cmd+V` with HID scancode fallback), compound `fill`, hardware buttons/keys, `wait_stable` spinner settling, `wait-auth` Face ID/PIN settlement detection, `banner_guard` top push-notification dismissal, and `call_guard` incoming-call abort.
- **Persistent background daemon**: single CoreDevice session shared across CLI and multiple MCP clients, keep-awake `PowerAssertion` heartbeat, lazy `DisplayService` wake (daemon boot and `ScreenCaptureService` observations never lock iPhone Camera) with 45s default idle stream auto-sleep (`AGENT_IPHONE_IDLE_STREAM_TIMEOUT`), and read-only-only auto-retry on transient tunnel drops (mutating `act`/`batch` never auto-replay).
- **Security hardening**:
  - Read-only by default (`--allow-control` / `AGENT_IPHONE_ALLOW_CONTROL=1`), enforced independently on MCP proxy clients.
  - Operator-only `resume` (`phone_resume` excluded and rejected over MCP with `OPERATOR_ONLY`).
  - Operator strict financial-app block (`AGENT_IPHONE_STRICT_BLOCK=1`) for `launch_app` / `terminate_app` bundle IDs.
  - Private per-user `0700` runtime directory (`$XDG_RUNTIME_DIR/agent-iphone`) with `0600` files, symlink refusal, and MCP `output_path` confinement.
  - Optional HTTP `/mcp` & `/health` server restricted to loopback by default, requiring Bearer token authentication (auto-generated into `0600` `http.token` when omitted), `Host`/`Origin` validation, and a 4 MiB body cap.
- **File transfer primitives**: `agent-iphone push` / `pull` and `phone_push` / `phone_pull` over the CoreDevice file service — `temporary` scratch domain by default, app/group container domains when the host owns the app, 512 MiB transfer guard, path-escape rejection, and `0600` local writes.
- **Onboarding & packaging**: `agent-iphone setup`, `agent-iphone doctor`, `--mock` offline tryout, `scripts/setup.sh` (Arch/Ubuntu/Debian/Fedora), `SKILL.md`, `SECURITY.md`, and `contrib/agent-iphone.service` user systemd template.
