# Security Policy

## Threat Model & Safety Boundaries

`agent-iphone` gives an AI agent the ability to see your iPhone screen and send hardware HID input (touch, keyboard, buttons, app launch/termination). Treat this with the same care as giving an agent direct access to your unlocked phone.

### Hard Operator-Enforced Boundaries

1. **Read-only by default**: Mutating HID/app actions are blocked (`CONTROL_DISABLED`) unless the operator explicitly starts the CLI, daemon, or MCP server with `--allow-control` or `AGENT_IPHONE_ALLOW_CONTROL=1`.
2. **Client-side MCP read-only enforcement**: An MCP server registered without `--allow-control` refuses `phone_act` and `phone_batch` locally even when proxying to a daemon started with control enabled.
3. **Human-only `resume` & manual `stop`**: `agent-iphone stop` (alias `pause`) latches a persistent halt; MCP `phone_pause` releases virtual HID without latching a lock, and MCP `estop` triggers are rejected (`OPERATOR_ONLY`). Resuming (`agent-iphone resume` or `agent-iphone stop --clear`) requires a local interactive terminal (or passkey) and enforces fail-closed anti-self-approval checks (`AGENT_ENV_MARKERS`, OS process-ancestry matching via Linux `/proc`, macOS `ps`, and Windows CIM, plus `active_agent_pids.json` — or `--operator-uid` for OS-user isolation) before clearing all legacy latches in one command.
4. **Private runtime files & MCP path containment**: Unix sockets (`0600`), screenshots, `last_observation.json`, `audit.jsonl`, and auto-generated HTTP tokens live in a per-user `0700` directory (`$XDG_RUNTIME_DIR/agent-iphone`, fallback `~/.cache/agent-iphone`) with symlink and UID ownership checks. MCP `output_path` / `observe_output_path` arguments are restricted to `.png` files inside this runtime directory so MCP callers cannot overwrite arbitrary host files.
5. **Hardened HTTP `/mcp`**: Disabled by default. When enabled, binds only to loopback unless `--allow-remote-http` + explicit Bearer token are both provided, always requires a Bearer token (auto-generated into a `0600` file on localhost if omitted), validates `Host`/`Origin` against DNS rebinding and browser CSRF, and caps request size to 4 MiB.

### Confirmation Speed-Bumps (Not Adversarial Boundaries)

- **CLI agent-stop guard (`AGENT_STOP_CONFIRMATION_REQUIRED`)**: To prevent AI agents from accidentally locking themselves out until a human runs `agent-iphone resume`, `stop` / `pause` / `estop` (trigger) detects AI agent env markers, non-interactive shells, and agent/IDE process ancestors (including agent-branded IDE integrated terminals such as Antigravity or Windsurf) and refuses unless both `--dangerously-allow-agent-stop` and a non-empty `--reason` are passed. Standalone local human terminals pass with zero extra flags. Treat this as an accidental-lockout **speed bump**, while `resume` (`OPERATOR_ONLY`, guarded by fail-closed `AGENT_ENV_MARKERS`, OS process-ancestry matching, `active_agent_pids.json`, and operator-TTY/passkey checks — or `--operator-uid` for OS-user isolation) remains the recovery gate.
- **`confirm_risky` & risky-keyword checks**: By default, matching a risky UI label (e.g. "Pay Now", "Transfer", "Delete Account") requires `confirm_risky=true`. Because the model can set tool arguments itself, treat `confirm_risky` as an accidental-click **speed bump**, not a prompt-injection boundary. Operators who want custom per-app or per-action restrictions can configure `PolicyRuleSet` allow/deny rules or `--require-human-approval`.
- **Untrusted screen content**: Emails, messages, notifications, and web pages displayed on the iPhone can contain prompt-injection payloads. Treat on-screen text as untrusted data rather than instructions.

## Dependency Advisories

`cargo audit` runs clean apart from crablike "unmaintained" warnings. Two entries in
`.cargo/audit.toml` are ignored, each because the advisory is compiled in but not reachable
(or not reachable in the builds we ship). Delete the ignore as soon as the upstream dependency
allows a real bump — the rationale lives here so the next reader does not have to re-derive it.

| Advisory | Crate | Why the bump is blocked | Why it is tolerated |
| --- | --- | --- | --- |
| [GHSA-c38w-74pg-36hr](https://github.com/RustCrypto/RSA/security/advisories/GHSA-c38w-74pg-36hr) / CVE-2023-49092 — Marvin Attack (moderate) | `rsa` 0.9.x via `idevice`'s `pair` + `remote_pairing` features | Fixed in `rsa` 0.10.0, a semver-major bump; `idevice` 0.1.68 pins `^0.9`. The features are mandatory for Wi-Fi RemotePairing and pair records, so the crate cannot be dropped. | The attack needs an RSA **decryption oracle**. `idevice` only generates keypairs, signs the pairing CA/device certificates, and parses public keys; every pairing `decrypt()` call is ChaCha20-Poly1305, not RSA. |
| RUSTSEC-2026-0620 — AVX-512 scalar-multiplication bug | `curve25519-dalek` 4.1.3 via `idevice` → `ed25519-dalek` 2.x | Fixed in `>= 5.1.0`, a semver-major bump; `ed25519-dalek` 2.x pins `^4`. | For 4.0.0–4.1.3 the buggy backend requires **compiling with nightly** (runtime AVX-512 backend selection); this project ships stable builds only (local and CI), so the VM is never selected. `serial`, `fiat`, and AVX2 backends are unaffected. |

The remaining `cargo audit` warnings are informational: `chrono` and `ttf-parser` are marked
unmaintained with no fix available. Neither is on a trust boundary here (timestamps and font
parsing of our own fixtures).

## Reporting a Vulnerability

If you discover a security vulnerability in `agent-iphone`, please report it privately via GitHub Security Advisories on the repository rather than opening a public issue. Include reproduction steps and affected versions.
