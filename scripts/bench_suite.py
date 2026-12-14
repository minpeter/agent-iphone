#!/usr/bin/env python3
"""Reproducible CLI & MCP latency regression benchmark harness for agent-iphone.

Supports two execution modes:
  - mock: Deterministic CI/offline benchmark mode. Exercises local `agent-iphone`
    CLI (`--version`, `doctor`) and `agent-iphone-mcp` JSON-RPC 2.0 stdio
    (`initialize`, `tools/list`) when binaries exist, or calibrated synthetic
    probes when `--synthetic` is passed.
  - live: Real physical iPhone benchmark mode against a connected device (`--udid`),
    measuring CLI (`status`, `devices`, `observe`, `ax`, `apps`) and MCP JSON-RPC
    2.0 stdio (`initialize`, `tools/list`, `phone_status`, `phone_observe`,
    `phone_ax`) end-to-end latencies.

Outputs structured JSON (`--json-out`) and a Markdown summary table (`--md-out`
or stdout), and enforces configurable absolute p95 and baseline regression
thresholds (exiting non-zero on regression or failure).
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import platform
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


DEFAULT_THRESHOLDS_MS: dict[str, float] = {
    "cli.version": 150.0,
    "cli.doctor": 500.0,
    "cli.devices": 1500.0,
    "cli.status": 2000.0,
    "cli.observe": 3500.0,
    "cli.ax": 2500.0,
    "cli.apps": 2500.0,
    "mcp.initialize": 250.0,
    "mcp.tools_list": 250.0,
    "mcp.phone_status": 2000.0,
    "mcp.phone_observe": 3500.0,
    "mcp.phone_ax": 2500.0,
}


@dataclass
class BenchCaseResult:
    name: str
    suite: str
    mode: str
    iterations: int
    warmup: int
    ok: bool
    errors: list[str] = field(default_factory=list)
    samples_ms: list[float] = field(default_factory=list)
    min_ms: float = 0.0
    p50_ms: float = 0.0
    mean_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    max_ms: float = 0.0
    stddev_ms: float = 0.0
    threshold_p95_ms: float | None = None
    baseline_p95_ms: float | None = None
    regression_pct: float | None = None
    threshold_passed: bool = True
    failure_reasons: list[str] = field(default_factory=list)


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def git_head_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def resolve_binary(explicit: str | None, name: str, repo_root: Path) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        repo_root / "target" / "release" / exe,
        repo_root / "target" / "debug" / exe,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def run_cli_cmd(cli_bin: Path, args: list[str], timeout_s: float) -> None:
    proc = subprocess.run(
        [str(cli_bin), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[:3]
        raise RuntimeError(
            f"CLI exit {proc.returncode} for `{' '.join(args)}`: {' | '.join(detail)}"
        )


class McpStdioSession:
    """Minimal line-delimited JSON-RPC 2.0 client over stdio for `agent-iphone-mcp`.

    Uses background reader threads for stdout (fed into a queue with strict timeout
    handling) and stderr (continuously drained into a bounded ring buffer) so
    `--timeout` is always honored and verbose child logging can never deadlock the
    stderr pipe.
    """

    def __init__(self, mcp_bin: Path, extra_args: list[str] | None = None) -> None:
        self._proc = subprocess.Popen(
            [str(mcp_bin), *(extra_args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 1
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_lock = threading.Lock()
        self._stdout_thread = threading.Thread(
            target=self._pump_stdout, name="mcp-stdout-reader", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name="mcp-stderr-reader", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _pump_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                with self._stderr_lock:
                    self._stderr_lines.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def stderr_tail(self, max_chars: int = 300) -> str:
        with self._stderr_lock:
            joined = "\n".join(self._stderr_lines)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def request(self, method: str, params: dict[str, Any] | None = None, timeout_s: float = 30.0) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for MCP response to {method} after {timeout_s:.2f}s"
                )
            try:
                line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Timed out waiting for MCP response to {method} after {timeout_s:.2f}s"
                ) from exc
            if line is None:
                stderr_tail = self.stderr_tail(300)
                raise RuntimeError(f"MCP server closed stdout unexpectedly: {stderr_tail}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") == req_id:
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"MCP JSON-RPC error for {method}: {msg['error']}")
                return msg

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc.stdin is not None
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.terminate()
            self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:
                pass
        finally:
            self._stdout_thread.join(timeout=1.0)
            self._stderr_thread.join(timeout=1.0)
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def synthetic_probe(delay_ms: float) -> Callable[[], None]:
    def _run() -> None:
        time.sleep(delay_ms / 1000.0)

    return _run


def run_case(
    name: str,
    suite: str,
    mode: str,
    fn: Callable[[], None],
    iterations: int,
    warmup: int,
    threshold_p95_ms: float | None,
    baseline_p95_ms: float | None,
    max_regression_pct: float | None,
) -> BenchCaseResult:
    errors: list[str] = []
    samples_ms: list[float] = []

    for _ in range(warmup):
        try:
            fn()
        except Exception as exc:
            errors.append(f"warmup: {exc}")
            break

    if not errors:
        for i in range(iterations):
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as exc:
                errors.append(f"iter {i + 1}: {exc}")
                break
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            samples_ms.append(round(elapsed_ms, 3))

    res = BenchCaseResult(
        name=name,
        suite=suite,
        mode=mode,
        iterations=iterations,
        warmup=warmup,
        ok=len(errors) == 0 and len(samples_ms) == iterations,
        errors=errors,
        samples_ms=samples_ms,
        threshold_p95_ms=threshold_p95_ms,
        baseline_p95_ms=baseline_p95_ms,
    )

    if samples_ms:
        s = sorted(samples_ms)
        res.min_ms = round(s[0], 3)
        res.p50_ms = round(percentile(s, 50), 3)
        res.mean_ms = round(statistics.fmean(s), 3)
        res.p95_ms = round(percentile(s, 95), 3)
        res.p99_ms = round(percentile(s, 99), 3)
        res.max_ms = round(s[-1], 3)
        res.stddev_ms = round(statistics.pstdev(s), 3) if len(s) > 1 else 0.0

    if not res.ok:
        res.threshold_passed = False
        res.failure_reasons.append(f"execution error: {'; '.join(errors)}")
    else:
        if threshold_p95_ms is not None and res.p95_ms > threshold_p95_ms:
            res.threshold_passed = False
            res.failure_reasons.append(
                f"p95 {res.p95_ms:.2f}ms > threshold {threshold_p95_ms:.2f}ms"
            )
        if baseline_p95_ms is not None and baseline_p95_ms > 0:
            delta_pct = ((res.p95_ms - baseline_p95_ms) / baseline_p95_ms) * 100.0
            res.regression_pct = round(delta_pct, 2)
            if max_regression_pct is not None and delta_pct > max_regression_pct:
                res.threshold_passed = False
                res.failure_reasons.append(
                    f"regression +{delta_pct:.1f}% > max allowed +{max_regression_pct:.1f}% "
                    f"(baseline p95={baseline_p95_ms:.2f}ms)"
                )

    return res


def load_thresholds(path: Path | None, global_max_p95: float | None) -> dict[str, float]:
    thresholds = dict(DEFAULT_THRESHOLDS_MS)
    if path is not None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("--thresholds JSON must be an object mapping case_name -> max_p95_ms")
        for k, v in raw.items():
            thresholds[str(k)] = float(v)
    if global_max_p95 is not None:
        for k in list(thresholds.keys()):
            thresholds[k] = min(thresholds[k], global_max_p95)
    return thresholds


def load_baseline(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for item in raw.get("results", []):
        name = item.get("name")
        p95 = item.get("p95_ms")
        if isinstance(name, str) and isinstance(p95, (int, float)):
            out[name] = float(p95)
    return out


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        f"## agent-iphone Benchmark Report (`{meta['mode']}` mode)",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Git SHA**: `{meta['git_sha']}`",
        f"- **Host**: `{meta['host_os']} {meta['host_arch']}` (Python `{meta['python_version']}`)",
        f"- **Iterations**: `{meta['iterations']}` (warmup: `{meta['warmup']}`)",
        f"- **Overall**: **{'PASS' if report['ok'] else 'FAIL'}**",
        "",
        "| Benchmark | Suite | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Limit (ms) | Delta vs Base | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in report["results"]:
        limit = f"{r['threshold_p95_ms']:.1f}" if r["threshold_p95_ms"] is not None else "-"
        delta = (
            f"{r['regression_pct']:+.1f}%"
            if r["regression_pct"] is not None
            else "-"
        )
        status = "PASS" if (r["ok"] and r["threshold_passed"]) else "FAIL"
        lines.append(
            f"| `{r['name']}` | `{r['suite']}` | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['p99_ms']:.2f} | {r['max_ms']:.2f} | {limit} | {delta} | {status} |"
        )

    failures = [r for r in report["results"] if not (r["ok"] and r["threshold_passed"])]
    if failures:
        lines.append("")
        lines.append("### Failures / Regressions")
        for f in failures:
            lines.append(f"- `{f['name']}`: {'; '.join(f['failure_reasons'])}")

    lines.append("")
    return "\n".join(lines)


def build_cases(
    args: argparse.Namespace,
    cli_bin: Path | None,
    mcp_bin: Path | None,
    tmp_dir: Path,
) -> tuple[list[tuple[str, str, Callable[[], None]]], list[McpStdioSession]]:
    cases: list[tuple[str, str, Callable[[], None]]] = []
    sessions: list[McpStdioSession] = []

    use_cli = args.suite in ("cli", "all")
    use_mcp = args.suite in ("mcp", "all")

    if args.mode == "mock":
        if args.synthetic or (cli_bin is None and mcp_bin is None):
            if use_cli:
                cases.append(("cli.version", "cli", synthetic_probe(1.5)))
                cases.append(("cli.doctor", "cli", synthetic_probe(4.0)))
            if use_mcp:
                cases.append(("mcp.initialize", "mcp", synthetic_probe(2.0)))
                cases.append(("mcp.tools_list", "mcp", synthetic_probe(2.5)))
            return cases, sessions

        if use_cli and cli_bin is not None:
            cases.append(
                ("cli.version", "cli", lambda b=cli_bin: run_cli_cmd(b, ["--version"], args.timeout))
            )
            cases.append(
                (
                    "cli.doctor",
                    "cli",
                    lambda b=cli_bin: run_cli_cmd(
                        b, ["--mock", "--no-daemon", "doctor"], args.timeout
                    ),
                )
            )

        if use_mcp and mcp_bin is not None:
            def bench_mcp_init(b: Path = mcp_bin) -> None:
                sess = McpStdioSession(b, ["--mock", "--no-daemon"])
                try:
                    sess.request(
                        "initialize",
                        {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "bench_suite", "version": "1.0.0"},
                        },
                        timeout_s=args.timeout,
                    )
                    sess.notify("notifications/initialized")
                finally:
                    sess.close()

            cases.append(("mcp.initialize", "mcp", bench_mcp_init))

            live_sess = McpStdioSession(mcp_bin, ["--mock", "--no-daemon"])
            sessions.append(live_sess)
            live_sess.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "bench_suite", "version": "1.0.0"},
                },
                timeout_s=args.timeout,
            )
            live_sess.notify("notifications/initialized")
            cases.append(
                ("mcp.tools_list", "mcp", lambda s=live_sess: s.request("tools/list", {}, args.timeout))
            )
        return cases, sessions

    # Live physical iPhone mode
    if use_cli:
        if cli_bin is None:
            raise RuntimeError("`agent-iphone` binary not found; build with `cargo build --release -p agent-iphone` or pass --cli-bin.")
        udid_args = ["--udid", args.udid] if args.udid else []
        observe_png = str(tmp_dir / "bench_observe.png")
        cases.extend(
            [
                ("cli.devices", "cli", lambda b=cli_bin: run_cli_cmd(b, ["devices"], args.timeout)),
                ("cli.status", "cli", lambda b=cli_bin, u=udid_args: run_cli_cmd(b, [*u, "status"], args.timeout)),
                (
                    "cli.observe",
                    "cli",
                    lambda b=cli_bin, u=udid_args, out=observe_png: run_cli_cmd(
                        b, [*u, "observe", "--output", out], args.timeout
                    ),
                ),
                ("cli.ax", "cli", lambda b=cli_bin, u=udid_args: run_cli_cmd(b, [*u, "ax"], args.timeout)),
                ("cli.apps", "cli", lambda b=cli_bin, u=udid_args: run_cli_cmd(b, [*u, "apps"], args.timeout)),
            ]
        )

    if use_mcp:
        if mcp_bin is None:
            raise RuntimeError("`agent-iphone-mcp` binary not found; build with `cargo build --release -p agent-iphone --bins` or pass --mcp-bin.")
        sess = McpStdioSession(mcp_bin)
        sessions.append(sess)
        sess.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "bench_suite", "version": "1.0.0"},
            },
            timeout_s=args.timeout,
        )
        sess.notify("notifications/initialized")

        tool_base_args: dict[str, Any] = {"udid": args.udid} if args.udid else {}
        cases.extend(
            [
                ("mcp.tools_list", "mcp", lambda s=sess: s.request("tools/list", {}, args.timeout)),
                (
                    "mcp.phone_status",
                    "mcp",
                    lambda s=sess, a=dict(tool_base_args): s.request(
                        "tools/call", {"name": "phone_status", "arguments": a}, args.timeout
                    ),
                ),
                (
                    "mcp.phone_observe",
                    "mcp",
                    lambda s=sess, a=dict(tool_base_args): s.request(
                        "tools/call", {"name": "phone_observe", "arguments": a}, args.timeout
                    ),
                ),
                (
                    "mcp.phone_ax",
                    "mcp",
                    lambda s=sess, a=dict(tool_base_args): s.request(
                        "tools/call", {"name": "phone_ax", "arguments": a}, args.timeout
                    ),
                ),
            ]
        )

    return cases, sessions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible CLI & MCP latency benchmark harness for agent-iphone."
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Execution mode: `mock` (offline/CI) or `live` (real physical iPhone)",
    )
    parser.add_argument(
        "--suite",
        choices=("cli", "mcp", "all"),
        default="all",
        help="Benchmark subset to run [default: all]",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Measured iterations per benchmark case [default: 5]",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup iterations per benchmark case [default: 1]",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-call timeout in seconds [default: 30.0]",
    )
    parser.add_argument(
        "--udid",
        type=str,
        default=None,
        help="Target iPhone UDID (live mode)",
    )
    parser.add_argument(
        "--cli-bin",
        type=str,
        default=None,
        help="Explicit path to `agent-iphone` binary",
    )
    parser.add_argument(
        "--mcp-bin",
        type=str,
        default=None,
        help="Explicit path to `agent-iphone-mcp` binary",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic probes in mock mode even if binaries are present",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="JSON file mapping benchmark name -> max allowed p95 latency (ms)",
    )
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="Global ceiling for p95 latency in ms across all cases",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Previous JSON benchmark report for regression delta comparison",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=20.0,
        help="Maximum allowed p95 regression percentage vs --baseline [default: 20.0]",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON report to this path",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Write Markdown summary report to this path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.iterations < 1:
        print("ERROR: --iterations must be >= 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("ERROR: --warmup must be >= 0", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    cli_bin = resolve_binary(args.cli_bin, "agent-iphone", repo_root)
    mcp_bin = resolve_binary(args.mcp_bin, "agent-iphone-mcp", repo_root)
    thresholds = load_thresholds(args.thresholds, args.max_p95_ms)
    baseline = load_baseline(args.baseline)

    results: list[BenchCaseResult] = []
    sessions: list[McpStdioSession] = []

    with tempfile.TemporaryDirectory(prefix="agent-iphone-bench-") as tmp:
        tmp_dir = Path(tmp)
        try:
            cases, sessions = build_cases(args, cli_bin, mcp_bin, tmp_dir)
            for name, suite, fn in cases:
                res = run_case(
                    name=name,
                    suite=suite,
                    mode=args.mode,
                    fn=fn,
                    iterations=args.iterations,
                    warmup=args.warmup,
                    threshold_p95_ms=thresholds.get(name, args.max_p95_ms),
                    baseline_p95_ms=baseline.get(name),
                    max_regression_pct=args.max_regression_pct if baseline else None,
                )
                results.append(res)
        finally:
            for sess in sessions:
                sess.close()

    overall_ok = bool(results) and all(r.ok and r.threshold_passed for r in results)
    report: dict[str, Any] = {
        "ok": overall_ok,
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "git_sha": git_head_sha(repo_root),
            "host_os": platform.system(),
            "host_arch": platform.machine(),
            "python_version": platform.python_version(),
            "mode": args.mode,
            "suite": args.suite,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "synthetic": args.synthetic,
            "cli_bin": str(cli_bin) if cli_bin else None,
            "mcp_bin": str(mcp_bin) if mcp_bin else None,
            "udid": args.udid,
        },
        "results": [asdict(r) for r in results],
    }

    md = render_markdown(report)
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
