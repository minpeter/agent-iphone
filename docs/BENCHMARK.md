# `agent-iphone` Regression Benchmark Harness

`scripts/bench_suite.py` is a zero-dependency Python 3 harness for measuring end-to-end **CLI** (`agent-iphone`) and **MCP JSON-RPC 2.0 stdio** (`agent-iphone-mcp`) latency, enforcing p95 latency budgets, and detecting performance regressions against a saved baseline.

---

## 1. Modes

| Mode | Purpose | Requires Physical iPhone? | Measured Operations |
|---|---|---:|---|
| `--mode mock` | Deterministic CI / local smoke & startup latency checks | No | `cli.version`, `cli.doctor`, `mcp.initialize`, `mcp.tools_list` (or synthetic probes via `--synthetic` when binaries are not built) |
| `--mode live` | Reproducible real-device regression benchmarking | Yes | `cli.devices`, `cli.status`, `cli.observe`, `cli.ax`, `cli.apps`, `mcp.tools_list`, `mcp.phone_status`, `mcp.phone_observe`, `mcp.phone_ax` |

---

## 2. Quickstart

### Build release binaries first

```bash
cargo build --release --locked -p agent-iphone --bins
```

### Mock mode (CI / offline)

```bash
python3 scripts/bench_suite.py \
  --mode mock \
  --iterations 10 \
  --warmup 2 \
  --json-out bench-mock.json \
  --md-out bench-mock.md
```

To test the harness without compiled Rust binaries (e.g. in a lightweight script-check CI job):

```bash
python3 scripts/bench_suite.py --mode mock --iterations 5 --warmup 1 --synthetic
```

### Live physical iPhone mode

```bash
python3 scripts/bench_suite.py \
  --mode live \
  --udid <YOUR_IPHONE_UDID> \
  --iterations 10 \
  --warmup 2 \
  --json-out bench-live.json \
  --md-out bench-live.md
```

### Regression comparison against a baseline

```bash
python3 scripts/bench_suite.py \
  --mode live \
  --udid <YOUR_IPHONE_UDID> \
  --baseline bench-baseline.json \
  --max-regression-pct 15 \
  --json-out bench-current.json \
  --md-out bench-current.md
```

---

## 3. Thresholds & Configuration

| Flag | Default | Description |
|---|---|---|
| `--mode` | `mock` | `mock` or `live` |
| `--suite` | `all` | `cli`, `mcp`, or `all` |
| `--iterations` | `5` | Measured runs per benchmark case |
| `--warmup` | `1` | Unmeasured warmup runs per case |
| `--timeout` | `30.0` | Per-invocation timeout (seconds) |
| `--thresholds <FILE>` | Built-in defaults | JSON map of `case_name -> max_p95_ms` |
| `--max-p95-ms <MS>` | None | Global p95 ceiling applied to all cases |
| `--baseline <FILE>` | None | Previous JSON report for p95 regression delta comparison |
| `--max-regression-pct` | `20.0` | Maximum allowed p95 regression `%` vs `--baseline` |
| `--json-out <FILE>` | None | Write full structured JSON report |
| `--md-out <FILE>` | None | Write Markdown summary table |

Example custom `thresholds.json`:

```json
{
  "cli.status": 1500.0,
  "cli.observe": 2500.0,
  "mcp.phone_observe": 2200.0,
  "mcp.phone_ax": 1800.0
}
```

---

## 4. Interpreting Results & Exit Codes

### Metrics

- **`p50` (median)**: Typical single-call latency.
- **`p95`**: Tail latency used for threshold gating and baseline regression checks.
- **`p99` / `max`**: Worst-case spikes (e.g. cold tunnel setup, OCR GC, or iOS AX tree stalls).
- **`Delta vs Base`**: Percentage change in `p95` relative to `--baseline` (`+10.0%` means 10% slower; `-10.0%` means 10% faster).

### Exit Codes

- `0`: Every benchmark case succeeded and passed both absolute p95 limits and `--max-regression-pct`.
- `1`: One or more benchmark cases failed execution, exceeded its p95 limit, or regressed beyond `--max-regression-pct`.
- `2`: Invalid CLI arguments.

---

## 5. Reproducibility Guidelines (Physical iPhone)

To minimize variance across live-device runs:

1. **Keep transport constant**: Benchmark USB and Wi-Fi separately; never compare a Wi-Fi run against a USB baseline.
2. **Stabilize screen state**: Keep the iPhone unlocked on a static screen (e.g. Home Screen or Settings) with Do Not Disturb enabled (`agent-iphone dnd on`).
3. **Warm up first**: Always keep `--warmup >= 1` so initial CoreDevice RSD tunnel negotiation does not skew measured samples.
4. **Use release binaries**: Always benchmark `target/release/agent-iphone` and `target/release/agent-iphone-mcp`, never debug builds.
5. **Watch thermals**: Avoid running benchmarks immediately after heavy screen recording or charging spikes.
