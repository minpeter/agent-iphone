# AGENTS.md — `agent-iphone`

Instructions for coding agents working in this repository.

## Architecture & Hard Invariants

- **6-crate strict DAG** (`agent-iphone-mux` -> `agent-iphone-protocol` -> `agent-iphone-vision` -> `agent-iphone-core` -> `agent-iphone-mcp` -> `agent-iphone` CLI). Verify every change with `python3 scripts/check-layers.py`.
- **`crates.io` publishable at all times**: Zero `git =` dependencies and zero bundled ML weights. Always keep `agent-iphone-core` free of direct `idevice` dependencies.
- **Single human halt latch**: Keep `agent-iphone stop` / `agent-iphone resume` (`OPERATOR_ONLY`) as the sole manual halt mechanism. Never re-introduce automatic `HardwareKillSwitch` or `HIDInputQuarantine` latches.
- **HID & capture invariants**: Keep `AudioOnly` as the default HID gate (`UIScreen.main.isCaptured == false`). Never auto-retry on `outcome: "unknown"`.
- **No hardcoded app/surface blocklists**: Never hardcode default financial-app or OS authentication surface blocklists (e.g. refusing `com.apple.springboard`, `com.apple.authkitui`, `com.apple.localauthentication`, or `com.apple.credentialproviderextension` in `fill_secret`, or emitting a hardcoded sensitive-app refusal error). Keep per-app restrictions strictly opt-in via operator config (`secret_bindings.toml` / `capabilities.toml` / env), while preserving real secret hygiene (`ZeroizingSecret`, `EphemeralSecretScrubber`, zero plaintext in logs/MCP outputs). `check-layers.py` enforces this statically.
- **Unsafe budget**: Do not add new `unsafe` code outside the existing allowlisted FFI files (`check-layers.py` enforces this).
- **Detached daemon & subprocess hygiene**: Isolate Windows `daemon start --detach` stdio via `windows-spawn` (`PROC_THREAD_ATTRIBUTE_HANDLE_LIST` + `NO_WINDOW | NEW_PROCESS_GROUP | BREAKAWAY_FROM_JOB` with `ERROR_ACCESS_DENIED` fallback); gate `setsid` strictly under `#[cfg(unix)]` with `process_group(0)` + `SIGHUP`-ignore fallback; never combine `DETACHED_PROCESS` with `CREATE_NO_WINDOW`; keep `daemon stop` helpers silent (`Stdio::null()`) and background Windows helpers using `CREATE_NO_WINDOW` (`check-layers.py` and `detached_pipe_eof` enforce this).
- **Dual control-gate & doc parity**: Daemon and CLI/MCP enforce `--allow-control` (`AGENT_IPHONE_ALLOW_CONTROL=1`) independently; preserve structured `CONTROL_DISABLED` `details.gate` diagnostics and never document unimplemented environment variables.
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
4. **Git Tag & Draft-First GitHub Release (Zero Empty Releases)**:
   - Create and push an annotated tag on the merged `origin/main` commit:
     ```bash
     git tag -a vX.Y.Z origin/main -m "Release agent-iphone vX.Y.Z"
     git push origin vX.Y.Z
     ```
   - Create the GitHub Release as a **draft** (`--draft --verify-tag`) with curated notes from `CHANGELOG.md` (never publish an empty `Latest` release before binaries exist):
     ```bash
     gh release create vX.Y.Z --repo minpeter/agent-iphone --draft --verify-tag --title "agent-iphone vX.Y.Z" --notes-file <notes.md>
     ```
   - Pushing `v*` triggers `.github/workflows/release.yml`, which builds all 5 targets (`darwin-arm64` native `macos-15` with `macos-15-intel` cross-compile fallback, `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `windows-arm64`) + `SHA256SUMS`, preserves partial uploads, verifies digests, and atomically promotes `--draft=false` only when 5/5 archives + `SHA256SUMS` pass.
   - **Hard Release Gate**: Before marking the release done or publishing to `crates.io`, confirm all 5 archives + `SHA256SUMS` are live and published:
     ```bash
     sh scripts/verify-release-assets.sh vX.Y.Z --repo minpeter/agent-iphone --require-published
     ```
     If any target failed or was starved, backfill only the missing target(s) without rebuilding the rest:
     ```bash
     gh workflow run release.yml --repo minpeter/agent-iphone --ref main -f tag=vX.Y.Z -f targets=<missing_csv>
     ```
5. **`crates.io` Workspace Publish** *(Mandatory part of every release — run ONLY after Step 4 `verify-release-assets.sh --require-published` passes so `cargo-binstall` never resolves a version without release binaries)*:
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
