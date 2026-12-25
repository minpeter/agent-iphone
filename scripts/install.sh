#!/usr/bin/env sh
# POSIX auto-provisioner for agent-iphone & agent-iphone-mcp.
# Detects host OS/arch, downloads the matching release archive + SHA256SUMS,
# verifies the SHA-256 digest fail-closed, and installs both binaries.
set -eu

REPO="${AGENT_IPHONE_REPO:-minpeter/agent-iphone}"
VERSION="${AGENT_IPHONE_VERSION:-latest}"
INSTALL_DIR="${AGENT_IPHONE_INSTALL_DIR:-${HOME}/.local/bin}"
DRY_RUN=0
WITH_AETHER=0

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Downloads and installs prebuilt `agent-iphone` and `agent-iphone-mcp` binaries
from GitHub Releases with fail-closed SHA256SUMS verification.

Options:
  --version <TAG>       Release tag to install (e.g. v0.4.0) or "latest" [default: latest]
  --install-dir <DIR>   Destination directory for binaries [default: ~/.local/bin]
  --repo <OWNER/REPO>   GitHub repository [default: minpeter/agent-iphone]
  --with-aether         Also download local AetherUI vision weights after install
  --dry-run             Resolve target and print download URLs without installing
  -h, --help            Show this help

Environment variables:
  AGENT_IPHONE_VERSION      Default for --version
  AGENT_IPHONE_INSTALL_DIR  Default for --install-dir
  AGENT_IPHONE_REPO         Default for --repo
EOF
}

log() {
  printf '[agent-iphone-install] %s\n' "$*"
}

err() {
  printf '[agent-iphone-install] ERROR: %s\n' "$*" >&2
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { err "--version requires an argument"; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --install-dir)
      [ "$#" -ge 2 ] || { err "--install-dir requires an argument"; exit 2; }
      INSTALL_DIR="$2"
      shift 2
      ;;
    --repo)
      [ "$#" -ge 2 ] || { err "--repo requires an argument"; exit 2; }
      REPO="$2"
      shift 2
      ;;
    --with-aether)
      WITH_AETHER=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      err "Unknown option: $1"
      usage >&2
      exit 2
      ;;
  esac
done

detect_target() {
  raw_os="$(uname -s 2>/dev/null || printf 'unknown')"
  raw_arch="$(uname -m 2>/dev/null || printf 'unknown')"

  case "${raw_os}" in
    Darwin)
      os="darwin"
      ext="tar.gz"
      bin_ext=""
      ;;
    Linux)
      os="linux"
      ext="tar.gz"
      bin_ext=""
      ;;
    MINGW*|MSYS*|CYGWIN*)
      os="windows"
      ext="zip"
      bin_ext=".exe"
      ;;
    *)
      err "Unsupported operating system: ${raw_os}"
      exit 1
      ;;
  esac

  case "${raw_arch}" in
    x86_64|amd64)
      arch="x86_64"
      ;;
    arm64|aarch64)
      arch="arm64"
      ;;
    *)
      err "Unsupported CPU architecture: ${raw_arch}"
      exit 1
      ;;
  esac

  # Detect macOS Apple Silicon running under Rosetta 2 (x86_64 shell).
  if [ "${os}" = "darwin" ] && [ "${arch}" = "x86_64" ]; then
    if command -v sysctl >/dev/null 2>&1 \
      && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || printf '0')" = "1" ]; then
      arch="arm64"
    fi
  fi

  TARGET="${os}-${arch}"
  ARCHIVE_EXT="${ext}"
  BIN_EXT="${bin_ext}"

  case "${TARGET}" in
    darwin-arm64|linux-x86_64|linux-arm64|windows-x86_64|windows-arm64)
      ;;
    *)
      err "No prebuilt release target for ${TARGET} (supported: darwin-arm64, linux-x86_64, linux-arm64, windows-x86_64, windows-arm64)."
      exit 1
      ;;
  esac
}

http_get() {
  url="$1"
  dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 --connect-timeout 15 -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only --secure-protocol=TLSv1_2 --tries=3 --timeout=15 -qO "${dest}" "${url}"
  else
    err "Neither curl nor wget is installed; cannot download release artifacts."
    exit 1
  fi
}

http_get_stdout() {
  url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 --connect-timeout 15 "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only --secure-protocol=TLSv1_2 --tries=3 --timeout=15 -qO- "${url}"
  else
    err "Neither curl nor wget is installed; cannot query GitHub Releases."
    exit 1
  fi
}

compute_sha256() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{print $1}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "${file}" | awk '{print $NF}'
  else
    err "No SHA-256 tool found (need sha256sum, shasum, or openssl). Refusing to install unverified binaries."
    exit 1
  fi
}

resolve_version() {
  if [ "${VERSION}" != "latest" ]; then
    case "${VERSION}" in
      v*) TAG="${VERSION}" ;;
      *)  TAG="v${VERSION}" ;;
    esac
    return 0
  fi

  api_url="https://api.github.com/repos/${REPO}/releases/latest"
  log "Resolving latest release tag from ${api_url}..."
  release_json="$(http_get_stdout "${api_url}")"
  TAG="$(printf '%s\n' "${release_json}" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "${TAG}" ]; then
    err "Failed to resolve latest release tag from ${api_url}. Pass --version vX.Y.Z explicitly."
    exit 1
  fi
}

verify_checksum_fail_closed() {
  archive_name="$1"
  archive_path="$2"
  sums_path="$3"

  if [ ! -s "${sums_path}" ]; then
    err "SHA256SUMS file is missing or empty. Aborting installation."
    exit 1
  fi

  expected="$(awk -v target="${archive_name}" '
    {
      sub(/\r$/, "")
      fname = $2
      sub(/^\*/, "", fname)
      sub(/^\.\//, "", fname)
      if (fname == target) {
        print tolower($1)
        exit 0
      }
    }
  ' "${sums_path}")"

  if [ -z "${expected}" ]; then
    err "Archive ${archive_name} not found in SHA256SUMS. Aborting installation."
    exit 1
  fi

  case "${expected}" in
    *[!0-9a-f]*)
      err "Malformed SHA-256 digest in SHA256SUMS for ${archive_name}: ${expected}"
      exit 1
      ;;
  esac

  if [ "${#expected}" -ne 64 ]; then
    err "Invalid SHA-256 digest length in SHA256SUMS for ${archive_name}: ${expected}"
    exit 1
  fi

  actual="$(compute_sha256 "${archive_path}" | tr '[:upper:]' '[:lower:]')"
  if [ "${actual}" != "${expected}" ]; then
    err "SHA-256 verification FAILED for ${archive_name}!"
    err "  Expected: ${expected}"
    err "  Actual:   ${actual}"
    exit 1
  fi

  log "SHA-256 verified OK (${actual})"
}

detect_target
resolve_version

ARCHIVE_BASENAME="agent-iphone-${TAG}-${TARGET}"
ARCHIVE_NAME="${ARCHIVE_BASENAME}.${ARCHIVE_EXT}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE_NAME}"
SUMS_URL="${BASE_URL}/SHA256SUMS"

log "Target:      ${TARGET}"
log "Release tag: ${TAG}"
log "Archive URL: ${ARCHIVE_URL}"
log "Checksums:   ${SUMS_URL}"
log "Install dir: ${INSTALL_DIR}"

if [ "${DRY_RUN}" -eq 1 ]; then
  log "Dry run complete; no files downloaded or installed."
  exit 0
fi

TMP_BASE="${TMPDIR:-/tmp}"
TMP_DIR="$(mktemp -d "${TMP_BASE%/}/agent-iphone-install.XXXXXX")"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT INT TERM

ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE_NAME}"
SUMS_PATH="${TMP_DIR}/SHA256SUMS"
EXTRACT_DIR="${TMP_DIR}/extract"
mkdir -p "${EXTRACT_DIR}"

log "Downloading ${ARCHIVE_NAME}..."
http_get "${ARCHIVE_URL}" "${ARCHIVE_PATH}"

log "Downloading SHA256SUMS..."
http_get "${SUMS_URL}" "${SUMS_PATH}"

verify_checksum_fail_closed "${ARCHIVE_NAME}" "${ARCHIVE_PATH}" "${SUMS_PATH}"

log "Extracting ${ARCHIVE_NAME}..."
if [ "${ARCHIVE_EXT}" = "tar.gz" ]; then
  tar -xzf "${ARCHIVE_PATH}" -C "${EXTRACT_DIR}"
else
  if command -v unzip >/dev/null 2>&1; then
    unzip -q "${ARCHIVE_PATH}" -d "${EXTRACT_DIR}"
  else
    err "unzip is required to extract ${ARCHIVE_NAME}."
    exit 1
  fi
fi

SRC_DIR="${EXTRACT_DIR}/${ARCHIVE_BASENAME}"
if [ ! -d "${SRC_DIR}" ]; then
  SRC_DIR="${EXTRACT_DIR}"
fi

mkdir -p "${INSTALL_DIR}"

for bin in "agent-iphone${BIN_EXT}" "agent-iphone-mcp${BIN_EXT}"; do
  src_bin="${SRC_DIR}/${bin}"
  dst_bin="${INSTALL_DIR}/${bin}"
  if [ ! -f "${src_bin}" ]; then
    err "Expected binary ${bin} missing from archive ${ARCHIVE_NAME}."
    exit 1
  fi
  tmp_bin="${INSTALL_DIR}/.${bin}.tmp.$$"
  if command -v install >/dev/null 2>&1; then
    install -m 0755 "${src_bin}" "${tmp_bin}"
  else
    cp "${src_bin}" "${tmp_bin}"
    chmod 0755 "${tmp_bin}"
  fi
  mv -f "${tmp_bin}" "${dst_bin}"
  log "Installed ${dst_bin}"
done

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*)
    ;;
  *)
    log "NOTE: ${INSTALL_DIR} is not currently in your PATH."
    log "Add it to your shell profile: export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

if [ -x "${INSTALL_DIR}/agent-iphone${BIN_EXT}" ]; then
  "${INSTALL_DIR}/agent-iphone${BIN_EXT}" --version || true
  if [ "${WITH_AETHER}" -eq 1 ]; then
    log "Downloading local AetherUI vision weights..."
    "${INSTALL_DIR}/agent-iphone${BIN_EXT}" models download-aether
  else
    log "Optional: download local AetherUI vision weights with: agent-iphone models download-aether"
  fi
fi

log "Installation complete."
