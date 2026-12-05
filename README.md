![A silver iPhone shows a stopwatch with its Start button marked 0001 in blue. Beside it, the Linux command agent-iphone tap @e1 targets that button.](docs/assets/banners/port-silver-overlay.png)

# agent-iphone

**Linux-native CLI & MCP server for controlling a physical iPhone over USB or no-root Wi-Fi CoreDevice.**

No Mac. No Xcode. No Apple Developer account. No WebDriverAgent. No jailbreak. No root. No extra hardware.

---

### What's Coming

- **Pure Linux, Wireless Physical iPhone Control** — Userspace CoreDevice RSD tunnel over USB or Wi-Fi with persistent keep-awake daemon, `ScreenCaptureService`, CoreDevice HID touch/keyboard, and IME-safe Unicode/Korean pasteboard input.
- **Set-of-Mark UI Perception (`--som`)** — Local in-memory ONNX pipeline (`RapidOCR` + `OmniParser`) + DTX Accessibility spatial binding that turns text, Liquid Glass capsules, and textless icons into `0001..00NN` (`@e1..@eN`) targets — letting fast, low-cost models operate complex mobile UIs without coordinate guessing.
- **Safe on Real Personal Devices** — Read-only by default, `wait-auth` handoff for Face ID / 2FA, incoming-call & push-banner guards, financial action gates, and instant human takeover (`pause` / `resume`).
- **CLI + MCP Out of the Box** — Works directly with Claude Code, Codex, Cursor, Antigravity, or plain shell scripts.

```bash
# Coming soon
uvx agent-iphone observe --som
agent-iphone tap 0004 --observe-after --som
```

---

> **Status:** Currently in private dogfooding on Linux + physical iPhones.  
> Source release & PyPI package dropping soon — **Star / Watch** this repo for updates.
