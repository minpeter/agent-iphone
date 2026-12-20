# AGENTS.md — `agent-iphone`

Instructions for coding agents working in this repository.

## Architecture & Hard Invariants

- **6-crate strict DAG** (`agent-iphone-mux` -> `agent-iphone-protocol` -> `agent-iphone-vision` -> `agent-iphone-core` -> `agent-iphone-mcp` -> `agent-iphone` CLI). Verify every change with `python3 scripts/check-layers.py`.
- **`crates.io` publishable at all times**: Zero `git =` dependencies and zero bundled ML weights. Always keep `agent-iphone-core` free of direct `idevice` dependencies.
- **Single human halt latch**: Keep `agent-iphone stop` / `agent-iphone resume` (`OPERATOR_ONLY`) as the sole manual halt mechanism. Never re-introduce automatic `HardwareKillSwitch` or `HIDInputQuarantine` latches.
- **HID & capture invariants**: Keep `AudioOnly` as the default HID gate (`UIScreen.main.isCaptured == false`). Never auto-retry on `outcome: "unknown"`, and do not hardcode default financial-app blocklists (opt-in via env/config only).
- **Unsafe budget**: Do not add new `unsafe` code outside the existing allowlisted FFI files (`check-layers.py` enforces this).
- **MCP payload contract**: Keep `agent-iphone-mcp` `tools/call` responses compact single-line JSON (`serde_json::to_string`, zero newlines).

## Local Verification Gates

Run these locally before committing or releasing:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
RUST_MIN_STACK=8388608 cargo test --workspace
python3 scripts/check-layers.py
cargo package --workspace --list --allow-dirty
```

## Full Release Checklist (Always Run as a Complete Set)

When asked to release a new version `vX.Y.Z`, execute **every step below as one complete set** (do not stop halfway after a PR merge or tag):

1. **Version Bump**:
   - Update `X.Y.Z` in root `Cargo.toml` (`[workspace.package].version` and all 5 `[workspace.dependencies]` member entries), `Cargo.lock`, `server.json` (both `"version"` fields), and prepend `## X.Y.Z - YYYY-MM-DD` release notes in `CHANGELOG.md`.
2. **Local Verification & Dry-Run Packaging**:
   - Run all local verification gates above (plus `cargo publish --dry-run --workspace` when modifying crate manifests/packaging).
3. **Merge to `main`**:
   - Open or update the PR, squash-merge into `main`, and `git fetch origin main --tags`.
4. **Git Tag & GitHub Release**:
   - Create and push an annotated tag on the merged `origin/main` commit:
     ```bash
     git tag -a vX.Y.Z origin/main -m "Release agent-iphone vX.Y.Z"
     git push origin vX.Y.Z
     ```
   - Create the GitHub Release immediately with curated release notes from `CHANGELOG.md`:
     ```bash
     gh release create vX.Y.Z --repo minpeter/agent-iphone --title "agent-iphone vX.Y.Z" --notes-file <notes.md>
     ```
   - Pushing `v*` triggers `.github/workflows/release.yml`, which builds all 5 targets (`darwin-arm64`, `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `windows-arm64`) + `SHA256SUMS` and attaches them to the release (`gh release upload --clobber`).
5. **`crates.io` Workspace Publish** *(Mandatory part of every release)*:
   - Publish all 6 workspace crates in topological order (`agent-iphone-mux`, `agent-iphone-vision`, `agent-iphone-protocol`, `agent-iphone-core`, `agent-iphone-mcp`, `agent-iphone`) from a clean tree:
     ```bash
     cargo publish --workspace --dry-run
     cargo publish --workspace --no-verify
     ```
   - If `~/.cargo/credentials.toml` returns `403 Forbidden`, refresh credentials with a token scoped to `agent-iphone*` (and `agent-android*`) with `publish-new` + `publish-update` permissions (`chmod 0600 ~/.cargo/credentials.toml`) — never print or commit tokens.
6. **Local Host Binary Update & Smoke Verification** *(when releasing from a host running daemons)*:
   - Build and atomically install release binaries into `~/.local/bin/`:
     ```bash
     cargo build --release --bins
     install -m 0755 target/release/agent-iphone ~/.local/bin/agent-iphone.new
     install -m 0755 target/release/agent-iphone-mcp ~/.local/bin/agent-iphone-mcp.new
     mv -f ~/.local/bin/agent-iphone.new ~/.local/bin/agent-iphone
     mv -f ~/.local/bin/agent-iphone-mcp.new ~/.local/bin/agent-iphone-mcp
     ```
   - Restart active `agent-iphone@*.service` user daemons, verify `agent-iphone --version` and `daemon status`, and run a read-only smoke test against an attached device if available.
