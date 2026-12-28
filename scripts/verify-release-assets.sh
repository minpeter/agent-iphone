#!/usr/bin/env sh
# Verify that a GitHub Release has all 5 expected target archives plus SHA256SUMS,
# non-empty uploaded assets, valid SHA-256 checksum entries, and (when available)
# byte-identical agreement with GitHub Release API asset digests.
#
# Usage:
#   scripts/verify-release-assets.sh <tag> [--repo <owner/repo>] [--release-id <id>] [--require-published]
#
# Works on both draft and published releases (uses `gh release view` / release ID,
# never `GET /repos/:owner/:repo/releases/tags/:tag` which 404s on drafts).

set -eu

usage() {
  cat >&2 <<'EOF'
Usage: scripts/verify-release-assets.sh <tag> [--repo <owner/repo>] [--release-id <id>] [--require-published]
EOF
}

if [ "$#" -lt 1 ]; then
  usage
  exit 2
fi

TAG="$1"
shift

REPO="${GITHUB_REPOSITORY:-minpeter/agent-iphone}"
RELEASE_ID=""
REQUIRE_PUBLISHED="0"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --repo)
      shift
      if [ "$#" -eq 0 ]; then
        echo "ERROR: --repo requires a value" >&2
        exit 2
      fi
      REPO="$1"
      ;;
    --release-id)
      shift
      if [ "$#" -eq 0 ]; then
        echo "ERROR: --release-id requires a value" >&2
        exit 2
      fi
      RELEASE_ID="$1"
      ;;
    --require-published)
      REQUIRE_PUBLISHED="1"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
  shift
done

if ! command -v gh >/dev/null 2>&1; then
  echo "ERROR: 'gh' CLI is required to verify GitHub release assets." >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: 'python3' is required to parse release metadata and checksums." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

META_JSON="${TMP_DIR}/release.json"
SUMS_FILE="${TMP_DIR}/SHA256SUMS"

if [ -n "$RELEASE_ID" ]; then
  gh api "repos/${REPO}/releases/${RELEASE_ID}" >"$META_JSON"
else
  # Resolve databaseId via `gh release view` (works for both drafts and published releases),
  # with a REST releases-list fallback (which also includes drafts) for older `gh` builds,
  # then fetch full REST metadata so asset `state` and `digest` fields are always present.
  VIEW_ID="$(gh release view "$TAG" --repo "$REPO" --json databaseId --jq '.databaseId' 2>/dev/null || true)"
  if [ -z "$VIEW_ID" ]; then
    VIEW_ID="$(gh api --paginate "repos/${REPO}/releases?per_page=100" | python3 - "$TAG" <<'PY'
import json, sys
tag = sys.argv[1]
raw = sys.stdin.read()
dec = json.JSONDecoder()
pos = 0
n = len(raw)
while pos < n:
    while pos < n and raw[pos].isspace():
        pos += 1
    if pos >= n:
        break
    page, pos = dec.raw_decode(raw, pos)
    if isinstance(page, list):
        for rel in page:
            if isinstance(rel, dict) and rel.get("tag_name") == tag:
                print(rel.get("id", ""))
                sys.exit(0)
PY
)"
  fi
  if [ -z "$VIEW_ID" ]; then
    echo "ERROR: Release ${TAG} not found in ${REPO}." >&2
    exit 1
  fi
  gh api "repos/${REPO}/releases/${VIEW_ID}" >"$META_JSON"
fi

# Locate SHA256SUMS asset ID from release metadata so downloading works on draft releases too.
SUMS_ASSET_ID="$(python3 - "$META_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
for a in data.get("assets", []):
    if a.get("name") == "SHA256SUMS":
        print(a.get("id", ""))
        break
PY
)"

if [ -n "$SUMS_ASSET_ID" ]; then
  gh api \
    -H "Accept: application/octet-stream" \
    "repos/${REPO}/releases/assets/${SUMS_ASSET_ID}" >"$SUMS_FILE"
else
  : >"$SUMS_FILE"
fi

python3 - "$TAG" "$REPO" "$REQUIRE_PUBLISHED" "$META_JSON" "$SUMS_FILE" <<'PY'
import json
import re
import sys

tag, repo, require_published_raw, meta_path, sums_path = sys.argv[1:6]
require_published = require_published_raw == "1"

with open(meta_path, encoding="utf-8") as fh:
    rel = json.load(fh)

is_draft = bool(rel.get("draft", rel.get("isDraft", False)))
rel_tag = rel.get("tag_name") or rel.get("tagName") or ""
rel_id = rel.get("id") or rel.get("databaseId")

expected_archives = [
    f"agent-iphone-{tag}-darwin-arm64.tar.gz",
    f"agent-iphone-{tag}-linux-x86_64.tar.gz",
    f"agent-iphone-{tag}-linux-arm64.tar.gz",
    f"agent-iphone-{tag}-windows-x86_64.zip",
    f"agent-iphone-{tag}-windows-arm64.zip",
]
expected_all = expected_archives + ["SHA256SUMS"]

assets = {a.get("name"): a for a in rel.get("assets", []) if isinstance(a, dict)}
errors = []

if rel_tag and rel_tag != tag:
    errors.append(f"Release tag mismatch: expected {tag!r}, got {rel_tag!r}")

if require_published and is_draft:
    errors.append(f"Release {tag} (id={rel_id}) is still a DRAFT, but --require-published was set.")

for name in expected_all:
    asset = assets.get(name)
    if asset is None:
        errors.append(f"Missing release asset: {name}")
        continue
    size = int(asset.get("size") or 0)
    state = asset.get("state")
    if size <= 0:
        errors.append(f"Release asset {name} is empty (size={size})")
    if state is not None and state != "uploaded":
        errors.append(f"Release asset {name} has non-uploaded state={state!r}")

sums_entries = {}
if "SHA256SUMS" in assets:
    with open(sums_path, encoding="utf-8", errors="replace") as fh:
        raw_sums = fh.read()
    line_re = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
    for lineno, raw_line in enumerate(raw_sums.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        m = line_re.match(line)
        if not m:
            errors.append(f"Malformed SHA256SUMS line {lineno}: {raw_line!r}")
            continue
        digest, fname = m.group(1).lower(), m.group(2)
        if fname in sums_entries:
            errors.append(f"Duplicate SHA256SUMS entry for {fname}")
        sums_entries[fname] = digest

    unexpected_sums = sorted(set(sums_entries) - set(expected_archives))
    for extra in unexpected_sums:
        errors.append(f"SHA256SUMS contains unexpected entry: {extra}")

    for archive in expected_archives:
        expected_digest = sums_entries.get(archive)
        if not expected_digest:
            errors.append(f"SHA256SUMS missing entry for {archive}")
            continue
        asset = assets.get(archive)
        if asset is not None:
            api_digest = asset.get("digest") or ""
            if api_digest.startswith("sha256:"):
                actual_api_hex = api_digest[len("sha256:"):].strip().lower()
                if actual_api_hex != expected_digest:
                    errors.append(
                        f"Digest mismatch for {archive}: SHA256SUMS has {expected_digest}, "
                        f"GitHub API digest has {actual_api_hex}"
                    )

state_label = "DRAFT" if is_draft else "PUBLISHED"
print(f"Release {repo} {tag} (id={rel_id}, status={state_label}): {len(assets)} asset(s)")
for name in expected_all:
    a = assets.get(name)
    if a is None:
        print(f"  [MISSING] {name}")
    else:
        size = int(a.get("size") or 0)
        st = a.get("state", "unknown")
        dig = a.get("digest") or "-"
        print(f"  [OK     ] {name} ({size} bytes, state={st}, digest={dig})")

if errors:
    print("\nVERIFICATION FAILED:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print(f"\nPASSED: All {len(expected_archives)} target archives + SHA256SUMS verified for {tag}.")
PY
