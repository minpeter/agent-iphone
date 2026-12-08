![A silver iPhone shows a stopwatch with its Start button marked 0001 in blue. Beside it, the Linux command agent-iphone tap @e1 targets that button.](docs/assets/banners/port-silver-overlay.png)

# agent-iphone

**CLI & MCP server for controlling a physical iOS 27+ iPhone or iPad from Linux, macOS, or Windows over USB or no-root Wi-Fi CoreDevice.**

No Mac. No Xcode. No Apple Developer account. No WebDriverAgent. No jailbreak. No root. No extra hardware.

---

### Highlights

- **USB & No-Root Wi-Fi CoreDevice Control** — Userspace CoreDevice RSD tunnel over USB or Wi-Fi with persistent keep-awake daemon, `ScreenCaptureService`, CoreDevice HID touch/keyboard, and IME-safe Unicode/Korean pasteboard input.
- **Set-of-Mark UI Perception (`--som`)** — Local OCR/Vision pipeline + DTX Accessibility (`remoteAXService`) spatial binding that turns text, Liquid Glass controls, and textless icons into `0001..00NN` (`@e1..@eN`) targets — letting fast, low-cost models operate complex mobile UIs without coordinate guessing.
- **Safe on Real Personal Devices** — Read-only by default, `wait-auth` handoff for Face ID / PIN / 2FA, incoming-call & push-banner guards, financial action gates, and instant human takeover (`pause` / `resume`).
- **CLI + MCP Out of the Box** — Works directly with Claude Code, Codex, Cursor, Antigravity, or plain shell scripts.

### Quick Start

```bash
# Install from crates.io
cargo install agent-iphone

# Try in 10 seconds with no iPhone plugged in
agent-iphone --mock observe

# Observe & act on a connected iPhone
agent-iphone observe --som
agent-iphone --allow-control tap @e4 --observe-after --som

# Connect to Claude Code via MCP
claude mcp add agent-iphone -- agent-iphone-mcp --allow-control
```

---

> **Status:** Live on [crates.io](https://crates.io/crates/agent-iphone) (`cargo install agent-iphone`).  
> Public source release dropping soon — **Star / Watch** this repo for updates. Also check out [`agent-android`](https://github.com/minpeter/agent-android).
