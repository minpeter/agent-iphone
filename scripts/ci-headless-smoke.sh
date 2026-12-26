#!/usr/bin/env bash
set -euo pipefail

# Local Tier-0 headless Linux CI smoke script for agent-iphone.
# Runs completely offline & clean-room (zero physical devices, zero Apple binaries).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BUILD=0
TEAR_RUNS="${TEAR_RUNS:-100}"

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$REPO_ROOT"

echo "[1/5] Architecture DAG & clean-room audit..."
python3 scripts/check-layers.py

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "[2/5] Building agent-iphone CLI, MCP & Tear harnesses..."
  cargo build -p agent-iphone --bins
  cargo build -p agent-iphone-core --example tear_state_harness
  cargo build -p agent-iphone-mux --example tear_mux_harness
else
  echo "[2/5] Skipping cargo build (--skip-build)."
fi

TMP_RT="$(mktemp -d)"
trap 'rm -rf "$TMP_RT"' EXIT
export AGENT_IPHONE_RUNTIME_DIR="$TMP_RT"

BIN="$REPO_ROOT/target/debug/agent-iphone"
MCP_BIN="$REPO_ROOT/target/debug/agent-iphone-mcp"

echo "[3/5] Running headless multi-device --canvas CLI smoke..."
"$BIN" --mock --no-daemon observe --canvas \
  --devices "iphone=ios:00008140-SMOKE1,ipad=ios:00008140-SMOKE2" \
  --layout horizontal \
  --emit-events > "$TMP_RT/canvas-obs.json"

python3 - "$TMP_RT/canvas-obs.json" <<'PY'
import json, os, sys
data = json.load(open(sys.argv[1]))
assert data["schema"] == "agent-canvas/v1", data
assert data["ok"] is True and data["all_ok"] is True, data
assert data["succeeded_count"] == 2, data
assert len(data["tiles"]) == 2, data
assert data["element_count"] > 0, data
assert os.path.isfile(data["screenshot_path"]), data["screenshot_path"]
assert data["lucy_vd_events"][0]["schema"] == "lucy-vd/canvas-event/v1", data
print(f"  OK: canvas observe ({data['succeeded_count']} tiles, {data['element_count']} unified elements)")
PY

# Verify read-only default fails closed on canvas act with exit code 3 (policy refusal)
rc=0
"$BIN" --mock --no-daemon canvas act \
  --devices "iphone=ios:00008140-SMOKE1" \
  --actions '[{"action":"home","target":"iphone"}]' > "$TMP_RT/canvas-ro.json" || rc=$?
if [ "$rc" -ne 3 ]; then
  echo "FAIL: expected exit code 3 (CONTROL_DISABLED policy refusal), got $rc" >&2
  cat "$TMP_RT/canvas-ro.json" >&2 || true
  exit 1
fi

python3 - "$TMP_RT/canvas-ro.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is False, data
assert data["outcome"] == "not_sent", data
assert data["results"][0]["error_code"] == "CONTROL_DISABLED", data
print("  OK: canvas act read-only fail-closed verified (CONTROL_DISABLED)")
PY

# Verify --allow-control concurrent multi-device act
"$BIN" --mock --no-daemon --allow-control canvas act \
  --devices "iphone=ios:00008140-SMOKE1,ipad=ios:00008140-SMOKE2" \
  --actions '[{"action":"home","target":"iphone"},{"action":"home","target":"ipad"}]' \
  --emit-events > "$TMP_RT/canvas-rw.json"

python3 - "$TMP_RT/canvas-rw.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is True and data["outcome"] == "done", data
assert data["succeeded"] == 2 and data["failed"] == 0, data
assert len(data["lucy_vd_events"]) == 2, data
print("  OK: canvas act --allow-control verified (2/2 succeeded)")
PY

echo "[4/5] Running headless MCP stdio JSON-RPC 2.0 smoke (phone_canvas)..."
python3 - "$MCP_BIN" "$TMP_RT" <<'PY'
import collections, json, os, queue, subprocess, sys, threading
mcp_bin, tmp_rt = sys.argv[1], sys.argv[2]
env = os.environ.copy()
env["AGENT_IPHONE_RUNTIME_DIR"] = tmp_rt
p = subprocess.Popen(
    [mcp_bin, "--mock", "--no-daemon"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    env=env,
)
out_q: "queue.Queue[str | None]" = queue.Queue()
err_tail: "collections.deque[str]" = collections.deque(maxlen=200)
def pump_out():
    try:
        for line in p.stdout:
            out_q.put(line)
    finally:
        out_q.put(None)
def pump_err():
    for line in p.stderr:
        err_tail.append(line.rstrip("\r\n"))
t_out = threading.Thread(target=pump_out, daemon=True)
t_err = threading.Thread(target=pump_err, daemon=True)
t_out.start()
t_err.start()
def send(msg):
    p.stdin.write(json.dumps(msg) + "\n")
    p.stdin.flush()
def recv(timeout_s=10.0):
    try:
        line = out_q.get(timeout=timeout_s)
    except queue.Empty:
        p.kill()
        raise TimeoutError(f"MCP smoke timed out after {timeout_s}s; stderr: {' | '.join(err_tail)}")
    if line is None:
        raise RuntimeError(f"MCP server closed stdout unexpectedly; stderr: {' | '.join(err_tail)}")
    return json.loads(line)
try:
    send({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "ci-smoke", "version": "1.0"},
        },
    })
    init_resp = recv()
    assert init_resp.get("id") == 1 and "result" in init_resp, init_resp
    send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
    # 1. Under default lock_policy=strict, unheld phone_canvas(op="observe") must fail closed.
    send({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "phone_canvas",
            "arguments": {
                "op": "observe",
                "devices": ["iphone=ios:00008140-SMOKE1", "ipad=ios:00008140-SMOKE2"],
                "include_image": False,
            },
        },
    })
    unheld_resp = recv()["result"]
    assert unheld_resp["isError"] is True, unheld_resp
    unheld_body = json.loads(unheld_resp["content"][0]["text"])
    assert unheld_body.get("error") == "CONTROL_LOCK_NOT_HELD", unheld_body

    # 2. Acquire a shared read lease (permitted in read-only mode without --allow-control).
    send({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "phone_control_lock",
            "arguments": {
                "operation": "acquire",
                "kind": "read",
                "reason": "ci headless canvas smoke",
            },
        },
    })
    lock_resp = recv()["result"]
    assert lock_resp["isError"] is False, lock_resp
    lock_body = json.loads(lock_resp["content"][0]["text"])
    assert lock_body.get("ok") is True and len(lock_body.get("read_leases", [])) == 1, lock_body

    # 3. With the shared read lease held, phone_canvas(op="observe") succeeds across both devices.
    send({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "phone_canvas",
            "arguments": {
                "op": "observe",
                "devices": ["iphone=ios:00008140-SMOKE1", "ipad=ios:00008140-SMOKE2"],
                "include_image": False,
            },
        },
    })
    call_resp = recv()["result"]
    assert call_resp["isError"] is False, call_resp
    body = json.loads(call_resp["content"][0]["text"])
    assert body["schema"] == "agent-canvas/v1" and body["succeeded_count"] == 2, body

    # 4. Release the shared read lease cleanly.
    send({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "phone_control_lock",
            "arguments": {
                "operation": "release",
                "kind": "read",
            },
        },
    })
    rel_resp = recv()["result"]
    assert rel_resp["isError"] is False, rel_resp
    rel_body = json.loads(rel_resp["content"][0]["text"])
    assert rel_body.get("ok") is True, rel_body
    p.stdin.close()
    rc = p.wait(timeout=10)
    assert rc == 0, f"MCP server exited with {rc}; stderr: {' | '.join(err_tail)}"
finally:
    if p.poll() is None:
        p.kill()
        p.wait(timeout=5)
    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)
print("  OK: MCP phone_canvas observe verified over stdio JSON-RPC 2.0")
PY

echo "[5/5] Running anomalyco/tear deterministic PBT & MBT suites (runs=$TEAR_RUNS)..."
if command -v bun >/dev/null 2>&1; then
  (
    cd "$REPO_ROOT/tests/tear"
    if [ ! -d node_modules ]; then
      bun install --frozen-lockfile
    fi
    bun test canvas_mux_pbt.test.ts
    bunx tear test control_lock.tear.ts --runs "$TEAR_RUNS" --schedule pct
    bunx tear test safety_canvas.tear.ts --runs "$TEAR_RUNS" --schedule pct
    bunx tear test mux_resync.tear.ts --runs "$TEAR_RUNS"
  )
else
  echo "  WARN: bun not found on PATH; skipping tear TS runner" >&2
  exit 1
fi

echo "PASS: agent-iphone headless Tier-0 CI smoke complete."
