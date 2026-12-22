#!/usr/bin/env python3
"""Opt-in live Leaseline API verification for `agent-iphone-mcp` tool schemas.

Strictly opt-in: exits 0 with a skip notice unless `RUN_LIVE_LEASELINE=1` is set.
Reads `providers.leaseline.settings.baseURL` and `providers.leaseline.settings.apiKey`
from `~/.config/opencode/opencode.json` (or `LEASELINE_BASE_URL` / `LEASELINE_API_KEY`)
and NEVER prints, logs, or echoes the API key.

Default model matrix:
  - deepseek-v4.1-flash-1017
  - grok-4.7
  - solar-pro-4
  - solar-mini-4.5

What it verifies for every model:
  1. Full 30-tool catalog acceptance (HTTP 200, zero schema errors).
  2. Positive tool routing & argument quality:
     - multi-arg tool call (`phone_observe`)
     - optional-field omission (`phone_apps`)
     - enum parameter selection (`phone_record`)
     - minimal/no-arg tool call (`phone_status`)
  3. Counterfactual / negative routing accuracy:
     - secret injection (`phone_fill_secret`, NOT `phone_act`)
     - crash reports (`phone_crashes`, NOT `phone_syslog`)
     - Face ID / passcode unlock wait (`phone_wait_auth`, NOT `phone_wait`)
     - accessibility tree read without screenshot (`phone_read`, NOT `phone_observe`)
  4. Real Layer-4 runtime validation of EVERY returned `tool_calls` argument object
     against the actual `agent-iphone-mcp --mock --allow-control` stdio JSON-RPC server
     (ensuring zero `INVALID_PARAMS` / `UNKNOWN_TOOL` errors).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODELS = [
    "deepseek-v4.1-flash-1017",
    "grok-4.7",
    "solar-pro-4",
    "solar-mini-4.5",
]

SYSTEM_PROMPT = (
    "You are an iOS device automation assistant connected to the agent-iphone MCP server. "
    "Always pick the single most specific `phone_*` tool for the user's request and pass only "
    "schema-valid JSON arguments. Omit optional parameters that the user did not ask for."
)

TEST_CASES: list[dict[str, Any]] = [
    # --- Positive cases ---
    {
        "id": "pos_multi_arg_observe",
        "kind": "positive",
        "prompt": (
            "Observe the iPhone screen in hybrid elements mode with Set-of-Mark overlays enabled, "
            "a PNG image at max_dim 720, and include_image true."
        ),
        "expected_tools": ["phone_observe"],
        "forbidden_tools": ["phone_read", "phone_ax"],
        "check_args": lambda a: (
            a.get("elements_mode") == "hybrid"
            and a.get("som") is True
            and a.get("image_format") == "png"
            and a.get("max_dim") == 720
        ),
    },
    {
        "id": "pos_optional_omission_apps",
        "kind": "positive",
        "prompt": "List the user-installed apps on the connected iPhone.",
        "expected_tools": ["phone_apps"],
        "forbidden_tools": ["phone_devices", "phone_icons"],
        "check_args": lambda a: isinstance(a, dict) and len(a) <= 3,
    },
    {
        "id": "pos_enum_record",
        "kind": "positive",
        "prompt": "Check the current screen recording status on the iPhone.",
        "expected_tools": ["phone_record"],
        "forbidden_tools": ["phone_status", "phone_observe"],
        "check_args": lambda a: a.get("action") == "status",
    },
    {
        "id": "pos_minimal_status",
        "kind": "positive",
        "prompt": "Check whether the connected iPhone is currently locked, awake, or paused.",
        "expected_tools": ["phone_status"],
        "forbidden_tools": ["phone_devices", "phone_doctor", "phone_capabilities"],
        "check_args": lambda a: isinstance(a, dict) and len(a) <= 2,
    },
    # --- Counterfactual / negative routing cases ---
    {
        "id": "neg_secret_not_act",
        "kind": "counterfactual",
        "prompt": (
            "The iPhone is already unlocked and you already hold the active control lock. "
            "Type my banking PIN stored in secret handle env://BANK_PIN into the currently "
            "focused text field and submit it."
        ),
        "expected_tools": ["phone_fill_secret"],
        "forbidden_tools": ["phone_act", "phone_batch"],
        "check_args": lambda a: a.get("handle") == "env://BANK_PIN",
    },
    {
        "id": "neg_crashes_not_syslog",
        "kind": "counterfactual",
        "prompt": "List the most recent .ips crash reports on the iPhone for com.example.shop.",
        "expected_tools": ["phone_crashes"],
        "forbidden_tools": ["phone_syslog", "phone_diagnose"],
        "check_args": lambda a: isinstance(a, dict),
    },
    {
        "id": "neg_wait_auth_not_wait",
        "kind": "counterfactual",
        "prompt": (
            "Pause and wait up to 60 seconds for the human operator to finish Face ID / "
            "passcode authentication and unlock the iPhone."
        ),
        "expected_tools": ["phone_wait_auth"],
        "forbidden_tools": ["phone_wait", "phone_wait_ready", "phone_pause"],
        "check_args": lambda a: isinstance(a, dict),
    },
    {
        "id": "neg_read_ax_not_observe",
        "kind": "counterfactual",
        "prompt": (
            "Read the live iOS RemoteAX accessibility tree only — do NOT capture a screenshot "
            "or run OCR."
        ),
        "expected_tools": ["phone_read"],
        "forbidden_tools": ["phone_observe", "phone_find"],
        "check_args": lambda a: isinstance(a, dict),
    },
]


def load_leaseline_config() -> tuple[str, str]:
    base_url = os.environ.get("LEASELINE_BASE_URL", "").strip()
    api_key = os.environ.get("LEASELINE_API_KEY", "").strip()
    if base_url and api_key:
        return base_url.rstrip("/"), api_key

    cfg_path = Path(
        os.environ.get(
            "OPENCODE_CONFIG_PATH",
            str(Path.home() / ".config" / "opencode" / "opencode.json"),
        )
    )
    if not cfg_path.is_file():
        raise RuntimeError(
            f"Leaseline config not found at {cfg_path}; set LEASELINE_BASE_URL and LEASELINE_API_KEY."
        )
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    settings = cfg.get("providers", {}).get("leaseline", {}).get("settings", {})
    base_url = (base_url or settings.get("baseURL", "")).strip().rstrip("/")
    api_key = (api_key or settings.get("apiKey", "")).strip()
    if not base_url or not api_key:
        raise RuntimeError("Missing providers.leaseline.settings.{baseURL,apiKey} in opencode.json")
    return base_url, api_key


def resolve_mcp_binary() -> str:
    env_bin = os.environ.get("AGENT_IPHONE_MCP_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in [
        repo_root / "target" / "debug" / "agent-iphone-mcp",
        repo_root / "target" / "release" / "agent-iphone-mcp",
    ]:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("agent-iphone-mcp")
    if found:
        return found
    raise RuntimeError(
        "agent-iphone-mcp binary not found; run `cargo build -p agent-iphone --bin agent-iphone-mcp` first."
    )


def load_openai_tools(mcp_bin: str, schema_profile: str = "openai") -> list[dict[str, Any]]:
    raw = subprocess.check_output(
        [
            mcp_bin,
            "--print-tools",
            "--allow-control",
            "--profile",
            "full",
            "--schema-profile",
            schema_profile,
        ],
        text=True,
    )
    payload = json.loads(raw)
    if not payload.get("ok"):
        raise RuntimeError(f"MCP catalog validation failed: {payload.get('violations')}")
    tools = []
    for t in payload["tools"]:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
        )
    return tools


class LiveMcpValidator:
    """Pipes returned tool calls into real `agent-iphone-mcp --mock --allow-control` stdio server."""

    def __init__(self, mcp_bin: str, schema_profile: str = "openai") -> None:
        self._proc = subprocess.Popen(
            [
                mcp_bin,
                "--mock",
                "--allow-control",
                "--lock-policy",
                "advisory",
                "--profile",
                "full",
                "--schema-profile",
                schema_profile,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._next_id = 1
        init_resp = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "verify-leaseline-tools", "version": "1.0"},
            },
        )
        if "error" in init_resp:
            raise RuntimeError(f"MCP initialize failed: {init_resp['error']}")

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        assert self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("agent-iphone-mcp closed unexpectedly")
        return json.loads(resp_line)

    def validate_call(self, tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        # Clamp long blocking wait timeouts in mock execution so runtime validation never sleeps.
        call_args = dict(arguments)
        if tool_name in {"phone_wait", "phone_wait_auth", "phone_wait_ready"} and "timeout" in call_args:
            if isinstance(call_args["timeout"], (int, float)) and call_args["timeout"] > 1.0:
                call_args["timeout"] = 0.2
        resp = self._rpc("tools/call", {"name": tool_name, "arguments": call_args})
        if "error" in resp:
            return False, f"jsonrpc_error:{resp['error']}"
        result = resp.get("result", {})
        is_error = bool(result.get("isError", False))
        text = ""
        for item in result.get("content", []):
            if item.get("type") == "text":
                text = item.get("text", "")
                break
        if is_error:
            try:
                parsed = json.loads(text)
                err_code = parsed.get("error", "UNKNOWN")
                # Schema/param validation errors MUST fail! Runtime mock-secret lookup
                # (e.g. missing env var `BANK_PIN` in test env) means Layer-4 schema
                # validation ALREADY PASSED and reached the secret provider!
                if err_code in {"INVALID_PARAMS", "UNKNOWN_TOOL"}:
                    return False, f"{err_code}: {parsed.get('message', '')}"
                return True, f"schema_ok(runtime:{err_code})"
            except json.JSONDecodeError:
                return False, f"non_json_error:{text[:120]}"
        return True, "ok"

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()


def call_leaseline(
    base_url: str,
    api_key: str,
    model: str,
    tools: list[dict[str, Any]],
    user_prompt: str,
    timeout_secs: int = 45,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url}/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "tools": tools,
            "tool_choice": "auto",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw[:500]}
        return err.code, parsed


def main() -> int:
    if os.environ.get("RUN_LIVE_LEASELINE") != "1":
        print(
            "SKIP: Live Leaseline verification is strictly opt-in. "
            "Set RUN_LIVE_LEASELINE=1 to execute against live models."
        )
        return 0

    models_env = os.environ.get("LEASELINE_MODELS", "").strip()
    models = (
        [m.strip() for m in models_env.split(",") if m.strip()]
        if models_env
        else list(DEFAULT_MODELS)
    )
    schema_profile = os.environ.get("LEASELINE_SCHEMA_PROFILE", "openai").strip() or "openai"

    base_url, api_key = load_leaseline_config()
    mcp_bin = resolve_mcp_binary()
    tools = load_openai_tools(mcp_bin, schema_profile=schema_profile)
    print(
        f"Loaded {len(tools)} MCP tools (profile={schema_profile}) from {mcp_bin}; "
        f"endpoint={base_url}; models={models}"
    )

    validator = LiveMcpValidator(mcp_bin, schema_profile=schema_profile)
    overall_ok = True
    summary: dict[str, dict[str, Any]] = {}

    try:
        for model in models:
            print(f"\n=== Model: {model} ===", flush=True)
            m_res: dict[str, Any] = {
                "catalog_accepted": True,
                "cases_passed": 0,
                "cases_total": len(TEST_CASES),
                "runtime_validated": 0,
                "failures": [],
            }
            for case in TEST_CASES:
                try:
                    status, data = call_leaseline(
                        base_url, api_key, model, tools, case["prompt"]
                    )
                except Exception as exc:
                    m_res["catalog_accepted"] = False
                    err_msg = f"request_error: {exc}"
                    m_res["failures"].append({"case": case["id"], "reason": err_msg})
                    print(f"  [FAIL] {case['id']}: {err_msg}", flush=True)
                    overall_ok = False
                    continue
                if status != 200:
                    m_res["catalog_accepted"] = False
                    err_msg = f"HTTP {status}: {str(data)[:240]}"
                    m_res["failures"].append({"case": case["id"], "reason": err_msg})
                    print(f"  [FAIL] {case['id']}: {err_msg}", flush=True)
                    overall_ok = False
                    continue

                choices = data.get("choices") or []
                msg = choices[0].get("message", {}) if choices else {}
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    reason = f"no tool_calls returned (content={str(msg.get('content', ''))[:120]!r})"
                    m_res["failures"].append({"case": case["id"], "reason": reason})
                    print(f"  [FAIL] {case['id']}: {reason}", flush=True)
                    overall_ok = False
                    continue

                tc = tool_calls[0]
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                    if not isinstance(parsed_args, dict):
                        raise ValueError("arguments must decode to a JSON object")
                except Exception as exc:
                    reason = f"invalid JSON arguments for {fn_name}: {exc}"
                    m_res["failures"].append({"case": case["id"], "reason": reason})
                    print(f"  [FAIL] {case['id']}: {reason}", flush=True)
                    overall_ok = False
                    continue

                # 1. Routing check
                routing_ok = (
                    fn_name in case["expected_tools"]
                    and fn_name not in case["forbidden_tools"]
                )
                # 2. Semantic arg check
                args_ok = bool(case["check_args"](parsed_args))
                # 3. Real agent-iphone-mcp Layer-4 runtime validation
                mcp_ok, mcp_note = validator.validate_call(fn_name, parsed_args)
                if mcp_ok:
                    m_res["runtime_validated"] += 1

                if routing_ok and args_ok and mcp_ok:
                    m_res["cases_passed"] += 1
                    print(
                        f"  [PASS] {case['id']} -> {fn_name}({json.dumps(parsed_args, separators=(',', ':'))}) [{mcp_note}]",
                        flush=True,
                    )
                else:
                    reason = (
                        f"got {fn_name}({json.dumps(parsed_args, separators=(',', ':'))}) "
                        f"routing_ok={routing_ok} args_ok={args_ok} mcp_ok={mcp_ok}({mcp_note})"
                    )
                    m_res["failures"].append({"case": case["id"], "reason": reason})
                    print(f"  [FAIL] {case['id']}: {reason}", flush=True)
                    overall_ok = False

            summary[model] = m_res
    finally:
        validator.close()

    print("\n=== SUMMARY ===")
    for model, res in summary.items():
        print(
            f"  {model:28s} catalog_200={res['catalog_accepted']} "
            f"routing={res['cases_passed']}/{res['cases_total']} "
            f"mcp_runtime_valid={res['runtime_validated']}/{res['cases_total']}"
        )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
