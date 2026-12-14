# Deterministic Simulation & Property Testing with `anomalyco/tear`

This repository integrates [`anomalyco/tear`](https://github.com/anomalyco/tear) (MIT) to run **model-based deterministic simulation tests (MBT)** and **property-based tests (PBT)** directly against our real Rust state machines — never shadow-mocked in JS.

## Architecture

1. **Real Rust State-Machine Harnesses** (zero new Cargo dependencies, `#![forbid(unsafe_code)]`):
   - [`crates/agent-iphone-core/examples/tear_state_harness.rs`](../crates/agent-iphone-core/examples/tear_state_harness.rs): exercises live `ControlLock`, `TaintTracker`, `ExecutionJournal`, `HIDInputQuarantine`, `IdempotencyRingCache`, `PhoneClient::act` (`request_id`), `CanvasOrchestrator`, `CanvasRef`, and layout projection inside isolated per-trial `TempDir` sandboxes.
   - [`crates/agent-iphone-mux/examples/tear_mux_harness.rs`](../crates/agent-iphone-mux/examples/tear_mux_harness.rs): exercises live `agent_iphone_mux::FrameDecoder` across V1/V2 handshakes, arbitrary USB bulk fragmentation, back-to-back packets, alt magic (`0xfaceface`), and malformed-prefix resynchronization.
2. **Tear MBT & PBT Suites (`tests/tear/`)**:
   - `control_lock.tear.ts`: concurrent (`concurrency: 2`) control-lock mutual exclusion, epoch monotonicity, stale-epoch rejection (`STALE_CONTROL_EPOCH`), and E-STOP round-trip (`--plant-bug` enables `lock-double-acquire`).
   - `safety_canvas.tear.ts`: concurrent (`concurrency: 2`) session taint lifecycle (`Unknown` → tainted → fresh observe → clear), corrupt disk fail-closed, cross-process HID quarantine persistence & device isolation, `request_id` idempotency (`dispatched_delta == 0`), and multi-device `--canvas` observe/act (`--plant-bug` enables `taint-skip-observe`).
   - `mux_resync.tear.ts`: USB mux fragmentation, back-to-back frames, and resynchronization after malformed prefix bytes.
   - `canvas_mux_pbt.test.ts`: `@anomaly/tear/pbt/bun` property tests verifying `CanvasRef` wireless `host:port` / canonical round-trips, traversal rejection, zero-overlap layout & tile-clamped coordinate projection, and `FrameDecoder` chunk-boundary invariance.

## Quickstart

```bash
# 1. Build real Rust harnesses
cargo build -p agent-iphone-core --example tear_state_harness
cargo build -p agent-iphone-mux --example tear_mux_harness

# 2. Install @anomaly/tear (MIT) in tests/tear/
cd tests/tear && bun install

# 3. Run PBT + MBT suites
bun test canvas_mux_pbt.test.ts
bunx tear test control_lock.tear.ts --runs 200 --schedule pct
bunx tear test safety_canvas.tear.ts --runs 200 --schedule pct
bunx tear test mux_resync.tear.ts --runs 200

# 4. Prove bug detection via planted bug + deterministic replay
bunx tear test control_lock.tear.ts --plant-bug --runs 50
# Copy printed `tpbt1_...` token:
# bunx tear test control_lock.tear.ts --plant-bug --replay <TOKEN> --twice
```
