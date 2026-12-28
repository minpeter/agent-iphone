#!/usr/bin/env python3
"""Architecture layer-boundary CI gate & unsafe block auditor for agent-iphone.

Enforces the strict 6-layer workspace DAG:
  Layer 0: agent-iphone-mux       (crates/agent-iphone-mux)
  Layer 1: agent-iphone-protocol  (crates/agent-iphone-protocol)
  Layer 2: agent-iphone-vision    (crates/agent-iphone-vision)
  Layer 3: agent-iphone-core      (crates/agent-iphone-core)
  Layer 4: agent-iphone-mcp       (crates/agent-iphone-mcp)
  Layer 5: agent-iphone           (crates/agent-iphone-cli)

Rules enforced:
  1. Every crate under crates/*/Cargo.toml must belong to the 6-layer model.
  2. Internal workspace dependencies must point strictly downward (dep_layer < crate_layer).
  3. Zero upward, lateral, self, or cyclic dependencies across dependencies,
     dev-dependencies, build-dependencies, and target-specific dependency tables.
  4. All `unsafe` tokens in crates/**/*.rs are audited against an explicit FFI allowlist.
  5. Zero-shelfware module wiring gate: every `pub mod <m>;` in any library crate's
     `src/lib.rs` must have >= 1 non-test production `.rs` consumer outside itself and `*/src/lib.rs`.
  6. Semantic anti-stub gate: production Rust code (outside `#[cfg(test)]`) must not
     re-introduce known DDI/Keychain/Passkey/SecretProvider stubs.
  7. Subprocess & release workflow invariants: no unguarded `setsid` outside `#[cfg(unix)]`,
     no `DETACHED_PROCESS | CREATE_NO_WINDOW` combinations, pinned macOS runners,
     draft-first release promotion, macOS fallback handling runner cancellation, and
     `scripts/verify-release-assets.sh` wired in `.github/workflows/release.yml`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Python 3.11+ (with stdlib tomllib) is required to run scripts/check-layers.py"
    ) from exc


# Strict 6-layer DAG ranking: mux -> protocol -> vision -> core -> mcp -> cli
# A crate at rank R may ONLY depend on internal crates with rank < R.
LAYER_RANK: dict[str, int] = {
    "agent-iphone-mux": 0,
    "agent-iphone-protocol": 1,
    "agent-iphone-vision": 2,
    "agent-iphone-core": 3,
    "agent-iphone-mcp": 4,
    "agent-iphone": 5,
}

LAYER_LABEL: dict[int, str] = {
    0: "L0:mux",
    1: "L1:protocol",
    2: "L2:vision",
    3: "L3:core",
    4: "L4:mcp",
    5: "L5:cli",
}

# Explicit allowlist for unavoidable FFI `unsafe` usage.
# Keys are POSIX paths relative to the repository root.
UNSAFE_ALLOWLIST: dict[str, dict[str, Any]] = {
    "crates/agent-iphone-vision/src/macos_vision.rs": {
        "max_occurrences": 8,
        "reason": "macOS Apple Vision Objective-C FFI via objc2-vision",
    },
    "crates/agent-iphone-core/src/macos_sim_ffi.rs": {
        "max_occurrences": 28,
        "reason": "macOS CoreFoundation / ApplicationServices AXUIElement & CoreGraphics CGEvent C FFI for Simulator",
    },
}

UNSAFE_TOKEN_RE = re.compile(
    r"\bunsafe\b(?=\s*(?:\{|\(|fn\b|impl\b|trait\b|extern\b))"
)

PUB_MOD_DECL_RE = re.compile(r"(?m)^\s*pub\s+mod\s+([A-Za-z0-9_]+)\s*;")
TOP_LEVEL_PUB_ITEM_RE = re.compile(
    r"(?m)^pub\s+(?:async\s+)?(?:const\s+)?(?:fn|struct|enum|trait|type|static)\s+([A-Za-z0-9_]+)\b"
)
CFG_TEST_MOD_RE = re.compile(
    r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:pub\s+)?mod\s+[A-Za-z0-9_]+\s*\{"
)
CFG_TEST_USE_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*use\s+[^;]+;")

PRODUCTION_STUB_RULES: list[dict[str, Any]] = [
    {
        "id": "cli_cryptex_mounter_stub",
        "description": "HonestCliCryptexMounter or unimplemented cryptexd/mobile_image_mounter stub",
        "pattern": re.compile(
            r"\bHonestCliCryptexMounter\b|direct live cryptexd/mobile_image_mounter mounting is not implemented"
        ),
    },
    {
        "id": "local_ddi_fetcher_stub",
        "description": "LocalDdiFetcher or unconfigured remote DDI download stub",
        "pattern": re.compile(
            r"\bLocalDdiFetcher\b|Remote DDI download is not configured"
        ),
    },
    {
        "id": "keychain_not_available_stub",
        "description": "Unconditional KEYCHAIN_NOT_AVAILABLE stub return",
        "pattern": re.compile(r'"KEYCHAIN_NOT_AVAILABLE"'),
    },
    {
        "id": "approval_broker_fail_closed_verifier_stub",
        "description": "ApprovalBroker::new wired to FailClosedEs256Verifier stub",
        "pattern": re.compile(
            r"verifier\s*:\s*Arc\s*::\s*new\s*\(\s*FailClosedEs256Verifier\s*\)"
        ),
    },
    {
        "id": "phone_client_env_only_secret_provider_stub",
        "description": "PhoneClient::new wired to EnvSecretProvider::default() stub instead of CompositeSecretProvider",
        "pattern": re.compile(
            r"secret_provider\s*:\s*Arc\s*::\s*new\s*\(\s*EnvSecretProvider\s*::\s*default\s*\(\s*\)\s*\)"
        ),
    },
    {
        "id": "no_simctl_input_unsupported_stub",
        "description": "iOS Simulator input must use real JXA/WDA bridge, not SIMCTL_INPUT_UNSUPPORTED stub",
        "pattern": re.compile(r'"SIMCTL_INPUT_UNSUPPORTED"'),
    },
    {
        "id": "no_adb_pinch_unsupported_stub",
        "description": "AndroidAdbDriver pinch must use real two-pointer gesture script",
        "pattern": re.compile(r'"ADB_PINCH_UNSUPPORTED"'),
    },
    {
        "id": "no_404_vision_models_v1_url",
        "description": "ONNX models must use live commit-pinned SHA-256 URLs, not 404 placeholder",
        "pattern": re.compile(r"releases/download/vision-models-v1"),
    },
    {
        "id": "no_hardcoded_sensitive_app_blocklist",
        "description": "Hardcoded OS-auth/sensitive-app blocklists in fill_secret are forbidden",
        "pattern": re.compile(
            r"\bALWAYS_BLOCKED_" + r"IOS_AUTH_BUNDLES\b|\"BLOCKED_" + r"SENSITIVE_APP\""
        ),
    },
]


_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_CHAR_LITERAL_RE = re.compile(
    r"""'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]{1,6}\}|[^\n])|[^'\\\n])'"""
)


def _match_raw_string_start(source: str, pos: int) -> tuple[int, int] | None:
    """If a Rust raw string (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`) starts at `pos`,
    return `(prefix_len, hash_count)` where `prefix_len` includes the opening quote."""
    n = len(source)
    if pos > 0 and _IDENT_CHAR_RE.match(source[pos - 1]):
        return None
    j = pos
    if source[j] in ("b", "c"):
        if j + 1 >= n or source[j + 1] != "r":
            return None
        j += 2
    elif source[j] == "r":
        j += 1
    else:
        return None
    hashes = 0
    while j < n and source[j] == "#":
        hashes += 1
        j += 1
    if j < n and source[j] == '"':
        return (j - pos + 1, hashes)
    return None


def _match_char_literal(source: str, pos: int) -> int | None:
    """If a Rust char or byte-char literal (`'a'`, `'\"'`, `b'\\''`, etc.) starts at `pos`,
    return its total length. Lifetimes like `'a` or `'static` return `None`."""
    n = len(source)
    if source[pos] == "b":
        if pos > 0 and _IDENT_CHAR_RE.match(source[pos - 1]):
            return None
        if pos + 1 >= n or source[pos + 1] != "'":
            return None
        m = _CHAR_LITERAL_RE.match(source, pos + 1)
        return (m.end() - pos) if m is not None else None
    if source[pos] == "'":
        m = _CHAR_LITERAL_RE.match(source, pos)
        return (m.end() - pos) if m is not None else None
    return None


def _blank_preserving_newlines(segment: str) -> str:
    return "".join("\n" if c == "\n" else " " for c in segment)


def _strip_rust_source(source: str, *, keep_strings: bool) -> str:
    """Strip Rust `//` and nested `/* */` comments (and optionally string/char literals)
    while accurately lexing char/byte literals (`'"'`, `b'"'`, `'\\''`) and raw strings
    (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`) and preserving exact line count."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        # Line comment: // ...
        if ch == "/" and nxt == "/":
            start = i
            while i < n and source[i] != "\n":
                i += 1
            out.append(" " * (i - start))
            continue

        # Nested block comment: /* ... */
        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        # Raw string / raw byte string / raw C-string: r#"..."#, br#"..."#, cr#"..."#
        raw_start = _match_raw_string_start(source, i)
        if raw_start is not None:
            prefix_len, hashes = raw_start
            end_marker = '"' + ("#" * hashes)
            end_idx = source.find(end_marker, i + prefix_len)
            end_pos = (end_idx + len(end_marker)) if end_idx != -1 else n
            segment = source[i:end_pos]
            out.append(segment if keep_strings else _blank_preserving_newlines(segment))
            i = end_pos
            continue

        # Char or byte-char literal (distinguished from lifetimes `'a` / `'static`)
        char_len = _match_char_literal(source, i)
        if char_len is not None:
            segment = source[i : i + char_len]
            out.append(segment if keep_strings else _blank_preserving_newlines(segment))
            i += char_len
            continue

        # Normal, byte, or C-string literal: "...", b"...", c"..."
        if ch == '"' or (
            ch in ("b", "c")
            and nxt == '"'
            and (i == 0 or not _IDENT_CHAR_RE.match(source[i - 1]))
        ):
            start = i
            i += 2 if ch in ("b", "c") else 1
            while i < n:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                elif source[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            segment = source[start:i]
            out.append(segment if keep_strings else _blank_preserving_newlines(segment))
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def strip_rust_comments_keep_strings(source: str) -> str:
    """Strip Rust // and nested /* */ comments while preserving string/char literals and line count."""
    return _strip_rust_source(source, keep_strings=True)


def strip_non_test_production_rust_with_strings(raw_text: str) -> str:
    """Strip comments, remove `#[cfg(test)] use ...;`, and truncate at `#[cfg(test)] mod ... {` while keeping string literals."""
    cleaned = strip_rust_comments_keep_strings(raw_text)
    cleaned = CFG_TEST_USE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), cleaned)
    match = CFG_TEST_MOD_RE.search(cleaned)
    if match is not None:
        return cleaned[: match.start()]
    return cleaned


def audit_no_production_stubs(repo_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Fail if known DDI/Keychain/Passkey/SecretProvider stubs reappear in non-test production Rust."""
    crates_dir = repo_root / "crates"
    findings: list[dict[str, Any]] = []
    violations: list[str] = []

    for rs_path in sorted(crates_dir.glob("*/src/**/*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        raw_text = rs_path.read_text(encoding="utf-8")
        raw_lines = raw_text.splitlines()
        prod_text = strip_non_test_production_rust_with_strings(raw_text)

        for rule in PRODUCTION_STUB_RULES:
            for match in rule["pattern"].finditer(prod_text):
                lineno = prod_text.count("\n", 0, match.start()) + 1
                snippet = raw_lines[lineno - 1].strip() if lineno - 1 < len(raw_lines) else ""
                findings.append(
                    {
                        "rule": rule["id"],
                        "description": rule["description"],
                        "file": rel,
                        "line": lineno,
                        "match": match.group(0),
                        "snippet": snippet,
                    }
                )
                violations.append(
                    f"Production stub regression [{rule['id']}] in {rel}:{lineno}: "
                    f"{rule['description']} ({snippet})"
                )

    return findings, violations


SETSID_SPAWN_RE = re.compile(
    r'(?:Command::new|OsString::from|spawn)\s*\(\s*(?:OsString::from\s*\(\s*)?"(?:[^"]*/)?setsid"'
)
DETACHED_FLAG_RE = re.compile(
    r"\b(?:DETACHED_PROCESS|CreationFlags::DETACHED)\b|0x0*8\b"
)
NO_WINDOW_FLAG_RE = re.compile(
    r"\b(?:CREATE_NO_WINDOW|CreationFlags::NO_WINDOW)\b|0x0*800_?0000\b"
)
UNIX_CFG_RE = re.compile(r"#\s*\[\s*cfg\s*\([^)]*\bunix\b")


def audit_process_and_workflow_guards(repo_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Enforce detached-process hygiene and resilient release workflow invariants."""
    checks: list[dict[str, Any]] = []
    violations: list[str] = []

    crates_dir = repo_root / "crates"
    for rs_path in sorted(crates_dir.glob("*/src/**/*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        raw_text = rs_path.read_text(encoding="utf-8")
        prod_text = strip_non_test_production_rust_with_strings(raw_text)
        prod_lines = prod_text.splitlines()

        for m in SETSID_SPAWN_RE.finditer(prod_text):
            lineno = prod_text.count("\n", 0, m.start()) + 1
            window_start = max(0, lineno - 25)
            window_text = "\n".join(prod_lines[window_start:lineno])
            if not UNIX_CFG_RE.search(window_text):
                violations.append(
                    f"Unguarded `setsid` invocation in {rel}:{lineno}: must be gated under #[cfg(unix)] "
                    f"with a non-setsid fallback."
                )

        for idx, line in enumerate(prod_lines, start=1):
            if "|" in line and DETACHED_FLAG_RE.search(line) and NO_WINDOW_FLAG_RE.search(line):
                violations.append(
                    f"Forbidden Windows creation flag mix in {rel}:{idx}: never OR DETACHED_PROCESS "
                    f"with CREATE_NO_WINDOW (Windows ignores CREATE_NO_WINDOW)."
                )

    checks.append({"id": "rust_subprocess_hygiene", "checked": True})

    workflows_dir = repo_root / ".github" / "workflows"
    for wf_name in ("release.yml", "rust-ci.yml"):
        wf_path = workflows_dir / wf_name
        if not wf_path.is_file():
            continue
        wf_text = wf_path.read_text(encoding="utf-8")
        if re.search(r"['\"]macos-latest['\"]|runs-on:\s*macos-latest\b", wf_text):
            violations.append(
                f"Unpinned `macos-latest` runner in .github/workflows/{wf_name}: pin an explicit macOS runner (e.g. `macos-15`)."
            )

    release_wf = workflows_dir / "release.yml"
    if release_wf.is_file():
        rel_text = release_wf.read_text(encoding="utf-8")
        if "concurrency:" not in rel_text or "cancel-in-progress: false" not in rel_text:
            violations.append(
                "Release workflow (.github/workflows/release.yml) must declare per-tag `concurrency` with `cancel-in-progress: false`."
            )
        if "build-darwin-fallback:" not in rel_text:
            violations.append(
                "Release workflow (.github/workflows/release.yml) must include a `build-darwin-fallback` job for macOS runner starvation."
            )
        else:
            fallback_section = rel_text.split("build-darwin-fallback:", 1)[1].split("publish:", 1)[0]
            if (
                "!cancelled()" not in fallback_section
                or "needs.build-darwin-primary.result == 'cancelled'" not in fallback_section
            ):
                violations.append(
                    "Release workflow `build-darwin-fallback` `if:` must include `!cancelled()` and `needs.build-darwin-primary.result == 'cancelled'`."
                )
        if "--draft" not in rel_text or "--draft=false" not in rel_text:
            violations.append(
                "Release workflow (.github/workflows/release.yml) must use draft-first creation (`--draft`) and atomic promotion (`--draft=false`)."
            )
        if "scripts/verify-release-assets.sh" not in rel_text:
            violations.append(
                "Release workflow (.github/workflows/release.yml) must invoke `scripts/verify-release-assets.sh` before promoting drafts."
            )
        checks.append({"id": "release_workflow_invariants", "checked": True})

    verify_script = repo_root / "scripts" / "verify-release-assets.sh"
    if not verify_script.is_file():
        violations.append("Missing required release verification gate script: scripts/verify-release-assets.sh")
    checks.append({"id": "verify_release_assets_script", "checked": verify_script.is_file()})

    return checks, violations


def strip_non_test_production_rust(raw_text: str) -> str:
    """Strip comments/strings, remove `#[cfg(test)] use ...;`, and truncate at `#[cfg(test)] mod ... {`."""
    cleaned = "\n".join(strip_rust_comments_and_strings(raw_text))
    cleaned = CFG_TEST_USE_RE.sub("", cleaned)
    match = CFG_TEST_MOD_RE.search(cleaned)
    if match is not None:
        return cleaned[: match.start()]
    return cleaned


def audit_module_wiring(repo_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify every `pub mod <m>;` in library crates has >= 1 non-test production consumer."""
    crates_dir = repo_root / "crates"
    prod_sources: dict[str, str] = {}

    for rs_path in sorted(crates_dir.glob("*/src/**/*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        if rel.endswith("/src/lib.rs"):
            continue
        raw_text = rs_path.read_text(encoding="utf-8")
        prod_sources[rel] = strip_non_test_production_rust(raw_text)

    wiring_report: list[dict[str, Any]] = []
    violations: list[str] = []

    for cargo_path in sorted(crates_dir.glob("*/Cargo.toml")):
        crate_dir = cargo_path.parent
        lib_rs = crate_dir / "src" / "lib.rs"
        if not lib_rs.is_file():
            continue
        cargo_data = load_toml(cargo_path)
        crate_name = cargo_data.get("package", {}).get("name", crate_dir.name)
        lib_prod = strip_non_test_production_rust(lib_rs.read_text(encoding="utf-8"))

        for mod_match in PUB_MOD_DECL_RE.finditer(lib_prod):
            mod_name = mod_match.group(1)
            single_file = crate_dir / "src" / f"{mod_name}.rs"
            dir_mod = crate_dir / "src" / mod_name / "mod.rs"
            mod_files: list[Path] = []
            if single_file.is_file():
                mod_files = [single_file]
                primary_rel = single_file.relative_to(repo_root).as_posix()
            elif dir_mod.is_file():
                mod_files = sorted((crate_dir / "src" / mod_name).rglob("*.rs"))
                primary_rel = dir_mod.relative_to(repo_root).as_posix()
            else:
                continue

            own_rels = {p.relative_to(repo_root).as_posix() for p in mod_files}
            symbols: set[str] = set()
            for mf in mod_files:
                mf_rel = mf.relative_to(repo_root).as_posix()
                mf_prod = prod_sources.get(mf_rel) or strip_non_test_production_rust(
                    mf.read_text(encoding="utf-8")
                )
                for sym_m in TOP_LEVEL_PUB_ITEM_RE.finditer(mf_prod):
                    symbols.add(sym_m.group(1))

            patterns: list[str] = [rf"\b{re.escape(mod_name)}\s*::"]
            if symbols:
                escaped_syms = "|".join(re.escape(s) for s in sorted(symbols))
                patterns.append(rf"\b(?:{escaped_syms})\b")
            consumer_re = re.compile("|".join(patterns))

            consumers: list[str] = []
            for cand_rel, cand_src in prod_sources.items():
                if cand_rel in own_rels:
                    continue
                if consumer_re.search(cand_src):
                    consumers.append(cand_rel)

            wiring_report.append(
                {
                    "crate": crate_name,
                    "module": mod_name,
                    "file": primary_rel,
                    "symbol_count": len(symbols),
                    "consumer_count": len(consumers),
                    "consumers": consumers,
                }
            )
            if not consumers:
                violations.append(
                    f"Zero-consumer shelfware module detected: `{crate_name}::{mod_name}` "
                    f"({primary_rel}) has 0 non-test production consumers outside src/lib.rs"
                )

    return wiring_report, violations


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def extract_dep_names(cargo_data: dict[str, Any]) -> list[tuple[str, str]]:
    """Return list of (section_name, dependency_package_name) from Cargo.toml."""
    found: list[tuple[str, str]] = []

    def collect(section: str, table: Any) -> None:
        if not isinstance(table, dict):
            return
        for dep_key, dep_spec in table.items():
            pkg_name = dep_key
            if isinstance(dep_spec, dict) and isinstance(dep_spec.get("package"), str):
                pkg_name = dep_spec["package"]
            found.append((section, pkg_name))

    for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
        collect(sec, cargo_data.get(sec))

    targets = cargo_data.get("target")
    if isinstance(targets, dict):
        for cfg_expr, target_tbl in targets.items():
            if not isinstance(target_tbl, dict):
                continue
            for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
                collect(f"target.{cfg_expr}.{sec}", target_tbl.get(sec))

    return found


def detect_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return any dependency cycles found via DFS."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {node: WHITE for node in graph}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        color[node] = GRAY
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in color:
                continue
            if color[nxt] == GRAY:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif color[nxt] == WHITE:
                dfs(nxt)
        stack.pop()
        color[node] = BLACK

    for node in sorted(graph):
        if color[node] == WHITE:
            dfs(node)

    return cycles


def strip_rust_comments_and_strings(source: str) -> list[str]:
    """Strip Rust // comments, nested /* */ comments, string literals (including raw
    strings), and char/byte literals while preserving line count so reported line
    numbers stay exact."""
    return _strip_rust_source(source, keep_strings=False).splitlines()


def audit_unsafe(repo_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Audit all `unsafe` blocks/items across crates/**/*.rs."""
    findings: list[dict[str, Any]] = []
    violations: list[str] = []
    crates_dir = repo_root / "crates"

    per_file_counts: dict[str, int] = {}

    for rs_path in sorted(crates_dir.rglob("*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        raw_text = rs_path.read_text(encoding="utf-8")
        raw_lines = raw_text.splitlines()
        cleaned_lines = strip_rust_comments_and_strings(raw_text)

        for lineno, cleaned in enumerate(cleaned_lines, start=1):
            matches = list(UNSAFE_TOKEN_RE.finditer(cleaned))
            if not matches:
                continue
            per_file_counts[rel] = per_file_counts.get(rel, 0) + len(matches)
            allow_entry = UNSAFE_ALLOWLIST.get(rel)
            allowed = allow_entry is not None
            snippet = raw_lines[lineno - 1].strip() if lineno - 1 < len(raw_lines) else ""
            findings.append(
                {
                    "file": rel,
                    "line": lineno,
                    "count": len(matches),
                    "allowed": allowed,
                    "reason": allow_entry["reason"] if allow_entry else None,
                    "snippet": snippet,
                }
            )
            if not allowed:
                violations.append(
                    f"Disallowed `unsafe` in {rel}:{lineno}: {snippet}"
                )

    for rel, count in sorted(per_file_counts.items()):
        allow_entry = UNSAFE_ALLOWLIST.get(rel)
        if allow_entry is not None and count > allow_entry["max_occurrences"]:
            violations.append(
                f"Allowlisted file {rel} has {count} `unsafe` occurrences "
                f"(exceeds max_occurrences={allow_entry['max_occurrences']})"
            )

    return findings, violations


def check_layers(repo_root: Path) -> dict[str, Any]:
    crates_dir = repo_root / "crates"
    cargo_files = sorted(crates_dir.glob("*/Cargo.toml"))
    if not cargo_files:
        raise RuntimeError(f"No crates/*/Cargo.toml found under {repo_root}")

    violations: list[str] = []
    crate_nodes: dict[str, dict[str, Any]] = {}
    graph: dict[str, set[str]] = {}

    # First pass: load all workspace crates
    for cargo_path in cargo_files:
        data = load_toml(cargo_path)
        pkg = data.get("package", {})
        name = pkg.get("name")
        if not isinstance(name, str):
            violations.append(f"Missing [package].name in {cargo_path}")
            continue
        rel_dir = cargo_path.parent.relative_to(repo_root).as_posix()
        rank = LAYER_RANK.get(name)
        if rank is None:
            violations.append(
                f"Unregistered workspace crate `{name}` ({rel_dir}) is not assigned to the 6-layer DAG"
            )
        crate_nodes[name] = {
            "name": name,
            "path": rel_dir,
            "layer": rank,
            "layer_label": LAYER_LABEL.get(rank, "UNKNOWN") if rank is not None else "UNKNOWN",
            "deps_raw": extract_dep_names(data),
            "internal_deps": [],
        }
        graph[name] = set()

    # Check that all expected 6 layers exist
    for expected_crate in LAYER_RANK:
        if expected_crate not in crate_nodes:
            violations.append(f"Expected layer crate `{expected_crate}` is missing from crates/")

    workspace_names = set(crate_nodes.keys())

    # Second pass: validate internal dependencies
    for crate_name, info in sorted(crate_nodes.items()):
        src_rank = info["layer"]
        internal_seen: set[str] = set()
        for section, dep_name in info["deps_raw"]:
            if dep_name not in workspace_names:
                continue
            internal_seen.add(dep_name)
            graph[crate_name].add(dep_name)

            dst_rank = crate_nodes[dep_name]["layer"]
            if src_rank is None or dst_rank is None:
                continue
            if dep_name == crate_name:
                violations.append(
                    f"Self-dependency forbidden: `{crate_name}` -> `{dep_name}` ({section})"
                )
            elif dst_rank >= src_rank:
                violations.append(
                    f"Layer boundary violation ({section}): `{crate_name}` "
                    f"({LAYER_LABEL[src_rank]}) MUST NOT depend on `{dep_name}` "
                    f"({LAYER_LABEL[dst_rank]}); dependencies must flow strictly downward "
                    f"(mux -> protocol -> vision -> core -> mcp -> cli)"
                )
        info["internal_deps"] = sorted(internal_seen)
        del info["deps_raw"]

    # Third pass: explicit cycle check
    cycles = detect_cycles(graph)
    for cycle in cycles:
        violations.append(f"Dependency cycle detected: {' -> '.join(cycle)}")

    # Fourth pass: unsafe audit
    unsafe_findings, unsafe_violations = audit_unsafe(repo_root)
    violations.extend(unsafe_violations)

    # Fifth pass: zero-shelfware module wiring audit
    module_wiring, wiring_violations = audit_module_wiring(repo_root)
    violations.extend(wiring_violations)

    # Sixth pass: semantic anti-stub audit
    stub_findings, stub_violations = audit_no_production_stubs(repo_root)
    violations.extend(stub_violations)

    # Seventh pass: subprocess & release workflow invariants
    guard_checks, guard_violations = audit_process_and_workflow_guards(repo_root)
    violations.extend(guard_violations)

    return {
        "ok": len(violations) == 0,
        "layers": [
            crate_nodes[k]
            for k in sorted(
                crate_nodes,
                key=lambda c: (
                    crate_nodes[c]["layer"] if crate_nodes[c]["layer"] is not None else 999,
                    c,
                ),
            )
        ],
        "unsafe_findings": unsafe_findings,
        "unsafe_allowlist": UNSAFE_ALLOWLIST,
        "module_wiring": module_wiring,
        "stub_rules_checked": len(PRODUCTION_STUB_RULES),
        "stub_findings": stub_findings,
        "guard_checks": guard_checks,
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce 6-layer Rust crate DAG and audit unsafe blocks."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout",
    )
    args = parser.parse_args(argv)

    report = check_layers(args.repo_root.resolve())

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== agent-iphone Architecture Layer Gate ===")
        for node in report["layers"]:
            deps = ", ".join(node["internal_deps"]) if node["internal_deps"] else "(none)"
            print(f"  [{node['layer_label']:<11}] {node['name']:<24} -> {deps}")

        print("\n=== Unsafe Audit ===")
        if not report["unsafe_findings"]:
            print("  No `unsafe` tokens found in crates/**/*.rs")
        else:
            for item in report["unsafe_findings"]:
                status = "ALLOW" if item["allowed"] else "FAIL "
                reason = f" ({item['reason']})" if item["reason"] else ""
                print(
                    f"  [{status}] {item['file']}:{item['line']} "
                    f"(x{item['count']}){reason}: {item['snippet']}"
                )

        wired_total = len(report["module_wiring"])
        wired_ok = sum(1 for m in report["module_wiring"] if m["consumer_count"] > 0)
        print(f"\n=== Module Wiring Audit ({wired_ok}/{wired_total} modules wired) ===")
        for item in report["module_wiring"]:
            if item["consumer_count"] == 0:
                print(
                    f"  [FAIL ] {item['crate']}::{item['module']} ({item['file']}) -> 0 production consumers"
                )

        stub_findings = report["stub_findings"]
        stub_rules_checked = report["stub_rules_checked"]
        print(
            f"\n=== Semantic Anti-Stub Audit "
            f"({stub_rules_checked} rules checked, {len(stub_findings)} finding(s)) ==="
        )
        if not stub_findings:
            print(
                f"  [PASS ] 0 production stub regressions across {stub_rules_checked} semantic anti-stub rules"
            )
        else:
            for item in stub_findings:
                print(
                    f"  [FAIL ] [{item['rule']}] {item['file']}:{item['line']}: "
                    f"{item['description']} ({item['snippet']})"
                )

        if report["violations"]:
            print("\n=== VIOLATIONS ===", file=sys.stderr)
            for v in report["violations"]:
                print(f"  - {v}", file=sys.stderr)
            print(
                f"\nFAILED: {len(report['violations'])} architecture/unsafe/wiring/anti-stub violation(s).",
                file=sys.stderr,
            )
        else:
            print(
                f"\nPASSED: 6-layer DAG verified (0 upward/cyclic deps), "
                f"{len(report['unsafe_findings'])} allowlisted FFI unsafe site(s), "
                f"{wired_ok}/{wired_total} library modules wired into production, "
                f"semantic anti-stub audit PASSED ({stub_rules_checked} rules, 0 regressions)."
            )

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
