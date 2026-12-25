#!/usr/bin/env node
"use strict";

/**
 * Thin zero-dependency npm launcher for `agent-iphone` and `agent-iphone-mcp`.
 *
 * Resolution order:
 *   1. Explicit override via `AGENT_IPHONE_BIN` (or `AGENT_IPHONE_MCP_BIN`).
 *   2. Cached verified native binary in `~/.cache/agent-iphone/npm/v<version>/<target>/`.
 *   3. Prebuilt native binary downloaded from GitHub Releases and verified fail-closed
 *      against `SHA256SUMS` before extraction and execution.
 */

const crypto = require("node:crypto");
const fs = require("node:fs");
const https = require("node:https");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const PKG = require("../package.json");
const REPO = process.env.AGENT_IPHONE_REPO || "minpeter/agent-iphone";
const VERSION = process.env.AGENT_IPHONE_VERSION || `v${PKG.version}`;

function resolveBinaryName() {
  const invoked = path.basename(process.argv[1] || "agent-iphone").toLowerCase();
  if (invoked.includes("agent-iphone-mcp")) {
    return "agent-iphone-mcp";
  }
  return "agent-iphone";
}

function resolveTarget() {
  const platform = process.platform;
  const arch = process.arch;
  if (platform === "darwin" && arch === "arm64") {
    return { id: "darwin-arm64", ext: "tar.gz", binExt: "" };
  }
  if (platform === "linux" && arch === "x64") {
    return { id: "linux-x86_64", ext: "tar.gz", binExt: "" };
  }
  if (platform === "linux" && arch === "arm64") {
    return { id: "linux-arm64", ext: "tar.gz", binExt: "" };
  }
  if (platform === "win32" && arch === "x64") {
    return { id: "windows-x86_64", ext: "zip", binExt: ".exe" };
  }
  if (platform === "win32" && arch === "arm64") {
    return { id: "windows-arm64", ext: "zip", binExt: ".exe" };
  }
  throw new Error(
    `Unsupported platform/arch ${platform}/${arch}. Supported prebuilt targets: darwin-arm64, linux-x86_64, linux-arm64, windows-x86_64, windows-arm64.`
  );
}

function downloadBuffer(url, redirects = 5) {
  return new Promise((resolve, reject) => {
    if (!url.startsWith("https://")) {
      reject(new Error(`Refusing non-HTTPS download URL: ${url}`));
      return;
    }
    const req = https.get(
      url,
      { headers: { "User-Agent": `agent-iphone-npm/${PKG.version}` } },
      (res) => {
        if (
          res.statusCode &&
          [301, 302, 303, 307, 308].includes(res.statusCode) &&
          res.headers.location
        ) {
          res.resume();
          if (redirects <= 0) {
            reject(new Error(`Too many HTTP redirects while downloading ${url}`));
            return;
          }
          const next = new URL(res.headers.location, url).toString();
          resolve(downloadBuffer(next, redirects - 1));
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`HTTP ${res.statusCode} downloading ${url}`));
          return;
        }
        const chunks = [];
        res.on("data", (chunk) => chunks.push(chunk));
        res.on("end", () => resolve(Buffer.concat(chunks)));
      }
    );
    req.on("error", reject);
  });
}

function parseExpectedSha256(sumsText, archiveName) {
  for (const rawLine of sumsText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const match = line.match(/^([0-9a-fA-F]{64})\s+\*?\.?\/?(.+)$/);
    if (match && match[2].trim() === archiveName) {
      return match[1].toLowerCase();
    }
  }
  return null;
}

async function ensureCachedBinary(binName) {
  const envKey = binName === "agent-iphone-mcp" ? "AGENT_IPHONE_MCP_BIN" : "AGENT_IPHONE_BIN";
  if (process.env[envKey] && fs.existsSync(process.env[envKey])) {
    return process.env[envKey];
  }

  const target = resolveTarget();
  const tag = VERSION.startsWith("v") ? VERSION : `v${VERSION}`;
  const cacheRoot =
    process.env.XDG_CACHE_HOME ||
    path.join(os.homedir(), process.platform === "darwin" ? "Library/Caches" : ".cache");
  const targetDir = path.join(cacheRoot, "agent-iphone", "npm", tag, target.id);
  const binPath = path.join(targetDir, `${binName}${target.binExt}`);
  if (fs.existsSync(binPath)) {
    return binPath;
  }

  const archiveBase = `agent-iphone-${tag}-${target.id}`;
  const archiveName = `${archiveBase}.${target.ext}`;
  const baseUrl = `https://github.com/${REPO}/releases/download/${tag}`;

  process.stderr.write(
    `[agent-iphone] Downloading ${archiveName} from ${REPO} (${tag}) with SHA-256 verification...\n`
  );
  const [archiveBuf, sumsBuf] = await Promise.all([
    downloadBuffer(`${baseUrl}/${archiveName}`),
    downloadBuffer(`${baseUrl}/SHA256SUMS`),
  ]);

  const expected = parseExpectedSha256(sumsBuf.toString("utf8"), archiveName);
  if (!expected) {
    throw new Error(`Archive ${archiveName} not listed in SHA256SUMS; refusing unverified install.`);
  }
  const actual = crypto.createHash("sha256").update(archiveBuf).digest("hex");
  if (actual !== expected) {
    throw new Error(
      `SHA-256 mismatch for ${archiveName}: expected ${expected}, got ${actual}`
    );
  }

  fs.mkdirSync(targetDir, { recursive: true, mode: 0o700 });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agent-iphone-npm-"));
  try {
    const archivePath = path.join(tmpDir, archiveName);
    fs.writeFileSync(archivePath, archiveBuf);
    const extractRes =
      target.ext === "tar.gz"
        ? spawnSync("tar", ["-xzf", archivePath, "-C", tmpDir], { stdio: "inherit" })
        : spawnSync(
            process.platform === "win32" ? "powershell" : "unzip",
            process.platform === "win32"
              ? [
                  "-NoProfile",
                  "-Command",
                  `Expand-Archive -Path '${archivePath}' -DestinationPath '${tmpDir}' -Force`,
                ]
              : ["-q", archivePath, "-d", tmpDir],
            { stdio: "inherit" }
          );
    if (extractRes.status !== 0) {
      throw new Error(`Failed to extract ${archiveName} (exit ${extractRes.status})`);
    }
    const extractedDir = fs.existsSync(path.join(tmpDir, archiveBase))
      ? path.join(tmpDir, archiveBase)
      : tmpDir;
    for (const name of ["agent-iphone", "agent-iphone-mcp"]) {
      const src = path.join(extractedDir, `${name}${target.binExt}`);
      const dst = path.join(targetDir, `${name}${target.binExt}`);
      if (fs.existsSync(src)) {
        const tmpDst = `${dst}.tmp.${process.pid}`;
        fs.copyFileSync(src, tmpDst);
        if (process.platform !== "win32") {
          fs.chmodSync(tmpDst, 0o755);
        }
        fs.renameSync(tmpDst, dst);
      }
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  if (!fs.existsSync(binPath)) {
    throw new Error(`Expected binary ${binPath} was not present in ${archiveName}.`);
  }
  return binPath;
}

async function main() {
  const binName = resolveBinaryName();
  const binPath = await ensureCachedBinary(binName);
  const res = spawnSync(binPath, process.argv.slice(2), { stdio: "inherit" });
  if (res.error) {
    throw res.error;
  }
  process.exit(res.status === null ? 1 : res.status);
}

main().catch((err) => {
  process.stderr.write(`[agent-iphone] ERROR: ${err.message || err}\n`);
  process.exit(1);
});
