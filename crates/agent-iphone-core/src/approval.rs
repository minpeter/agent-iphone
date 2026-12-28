//! Gateway-enforced `Args-Digest` single-use human approval broker and
//! WebAuthn ES256 Passkey verification scaffold (`#1a`).
//!
//! Design properties:
//! - Every [`ApprovalCard`] is cryptographically bound to
//!   `(session_id, device_id, lease_id, tool, sha256_canonical_args)`.
//! - Default TTL is 60 seconds; expired pending cards fail closed to [`ApprovalDecisionKind::Deny`].
//! - [`ApprovalBroker::decide`] is an isolated operator/gateway entry point and must NEVER
//!   be exposed to agent tool handlers.
//! - Decisions are single-use (`consume_decision` / `enforce_approval` reject replays).
//! - Optional WebAuthn ES256 Passkey ceremony (`PasskeyChallenge` / `PasskeyAssertion`) validates
//!   `rpIdHash`, UP/UV flags, monotonic `sign_count`, `clientDataJSON`, single-use challenge
//!   consumption, and delegates signature verification to [`Es256SignatureVerifier`].

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write as _};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
#[cfg(not(test))]
use std::time::Instant;

use aws_lc_rs::hmac;
use aws_lc_rs::signature::{
    ECDSA_P256_SHA256_ASN1, ECDSA_P256_SHA256_FIXED, ParsedPublicKey, UnparsedPublicKey,
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::error::{CoreError, CoreResult};
use crate::lifecycle::now_epoch_ms;
use crate::push_approval::PushApprovalNotifier;
use crate::security_binding::{ScreenBindingContext, verify_screen_binding_with_ttl};

/// Environment variable pointing an agent process at an out-of-process, read/request-only
/// approval broker socket (Unix domain socket path or `tcp://127.0.0.1:<port>`).
pub const APPROVAL_SOCKET_ENV: &str = "AGENT_IPHONE_APPROVAL_SOCKET";

tokio::task_local! {
    /// Task-local monotonic `--require-passkey` enforcement propagated across daemon IPC
    /// so an MCP client launched with `--require-passkey` cannot be downgraded by a shared
    /// daemon that was started without `--require-passkey` (`B2`/`M2`).
    pub(crate) static FORCE_REQUIRE_PASSKEY: bool;
}

/// Returns `true` when the current async task has monotonic passkey enforcement enabled.
pub(crate) fn task_force_require_passkey() -> bool {
    FORCE_REQUIRE_PASSKEY.try_with(|v| *v).unwrap_or(false)
}

/// Default TTL for human approval cards (60 seconds, auto fail-closed `Deny`).
pub const DEFAULT_APPROVAL_TTL_SECS: u64 = 60;

/// Maximum independent TTL (in seconds) for a single-use, card-scoped one-tap approval grant (10 minutes).
pub const MAX_CARD_APPROVE_GRANT_TTL_SECS: u64 = 600;

/// Default TTL for WebAuthn passkey challenges (60 seconds).
pub const DEFAULT_PASSKEY_CHALLENGE_TTL_SECS: u64 = 60;

/// Default TTL for host-issued one-time remote passkey enrollment invites (300 seconds).
pub const DEFAULT_PASSKEY_ENROLLMENT_INVITE_TTL_SECS: u64 = 300;
/// Minimum allowed TTL for remote passkey enrollment invites (30 seconds).
pub const MIN_PASSKEY_ENROLLMENT_INVITE_TTL_SECS: u64 = 30;
/// Maximum allowed TTL for remote passkey enrollment invites (900 seconds).
pub const MAX_PASSKEY_ENROLLMENT_INVITE_TTL_SECS: u64 = 900;

/// Filename inside `<runtime_dir>` persisting cross-process approval cards (`0600`).
pub const APPROVALS_FILENAME: &str = "approvals.json";

/// Fallback `0600` HMAC-SHA256 seal key file inside `<runtime_dir>` when OS Keychain is unavailable.
const APPROVAL_HMAC_KEY_FILENAME: &str = ".approvals.hmac.key";
/// OS Keychain service name used to store the `approvals.json` HMAC-SHA256 seal key.
#[cfg(not(test))]
const APPROVAL_KEYCHAIN_SERVICE: &str = "agent-iphone.approval-seal";
/// Signed `approvals.json` envelope format version.
const SIGNED_BROKER_STATE_VERSION: u32 = 1;

/// WebAuthn authenticatorData User Present (UP) flag bit.
const WEBAUTHN_FLAG_UP: u8 = 0x01;
/// WebAuthn authenticatorData User Verified (UV) flag bit.
const WEBAUTHN_FLAG_UV: u8 = 0x04;

/// Recursively canonicalize a JSON [`Value`] by sorting all object keys lexicographically.
fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> =
                map.iter().map(|(k, v)| (k, canonicalize_json(v))).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Produce deterministic compact canonical JSON bytes (lexicographically sorted keys).
pub fn canonical_json_bytes(value: &Value) -> Vec<u8> {
    let canonical = canonicalize_json(value);
    serde_json::to_vec(&canonical).unwrap_or_default()
}

/// Lowercase hex encoding helper without extra crate dependencies.
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Hex decoding helper without extra crate dependencies.
fn hex_decode(hex: &str) -> Option<Vec<u8>> {
    let trimmed = hex.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = match pair[0] {
            b'0'..=b'9' => pair[0] - b'0',
            b'a'..=b'f' => pair[0] - b'a' + 10,
            b'A'..=b'F' => pair[0] - b'A' + 10,
            _ => return None,
        };
        let lo = match pair[1] {
            b'0'..=b'9' => pair[1] - b'0',
            b'a'..=b'f' => pair[1] - b'a' + 10,
            b'A'..=b'F' => pair[1] - b'A' + 10,
            _ => return None,
        };
        out.push((hi << 4) | lo);
    }
    Some(out)
}

/// Constant-time byte-slice equality helper for digest/token comparisons.
fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(not(test))]
fn run_cmd_with_timeout(
    cmd: &mut std::process::Command,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> Option<std::process::Output> {
    use std::io::Write;
    use std::process::Stdio;

    cmd.stdin(if stdin_bytes.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    if let Some(input) = stdin_bytes {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(input);
        }
    }
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(not(test))]
fn try_keychain_load_seal_key(account: &str) -> Option<Zeroizing<[u8; 32]>> {
    if std::env::var_os("AGENT_IPHONE_DISABLE_KEYCHAIN_SEAL").is_some() {
        return None;
    }
    let timeout = Duration::from_millis(750);
    #[cfg(target_os = "macos")]
    let output = {
        let mut cmd = std::process::Command::new("security");
        cmd.args([
            "find-generic-password",
            "-s",
            APPROVAL_KEYCHAIN_SERVICE,
            "-a",
            account,
            "-w",
        ]);
        run_cmd_with_timeout(&mut cmd, None, timeout)
    };
    #[cfg(target_os = "linux")]
    let output = {
        if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            None
        } else {
            let mut cmd = std::process::Command::new("secret-tool");
            cmd.args([
                "lookup",
                "service",
                APPROVAL_KEYCHAIN_SERVICE,
                "account",
                account,
            ]);
            run_cmd_with_timeout(&mut cmd, None, timeout)
        }
    };
    #[cfg(target_os = "windows")]
    let output = {
        let script = format!(
            "$ErrorActionPreference='Stop'; \
             [void][Windows.Security.Credentials.PasswordVault,Windows.Security.Credentials,ContentType=WindowsRuntime]; \
             $v = New-Object Windows.Security.Credentials.PasswordVault; \
             $c = $v.Retrieve('{APPROVAL_KEYCHAIN_SERVICE}', '{account}'); \
             $c.RetrievePassword(); \
             Write-Output $c.Password"
        );
        use std::os::windows::process::CommandExt as _;
        let mut cmd = std::process::Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        run_cmd_with_timeout(&mut cmd, None, timeout)
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let output: Option<std::process::Output> = {
        let _ = (account, timeout);
        None
    };

    let out = output?;
    if !out.status.success() {
        return None;
    }
    let raw_hex = String::from_utf8_lossy(&out.stdout);
    let decoded = hex_decode(&raw_hex)?;
    if decoded.len() != 32 {
        return None;
    }
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&decoded);
    Some(key)
}

/// Build the interactive stdin command for macOS `security -i` so the secret HMAC key
/// is NEVER exposed on `argv` (`ps aux`).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn build_macos_security_stdin_command(
    service: &str,
    account: &str,
    hex_key: &str,
) -> Zeroizing<String> {
    let safe_service: String = service
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .collect();
    let safe_account: String = account
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .collect();
    let safe_hex: String = hex_key.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    Zeroizing::new(format!(
        "add-generic-password -U -s {safe_service} -a {safe_account} -w {safe_hex}\n"
    ))
}

#[cfg(not(test))]
fn try_keychain_store_seal_key(account: &str, key: &[u8; 32]) -> bool {
    if std::env::var_os("AGENT_IPHONE_DISABLE_KEYCHAIN_SEAL").is_some() {
        return false;
    }
    let timeout = Duration::from_millis(750);
    let hex_key = Zeroizing::new(hex_encode(key));
    #[cfg(target_os = "macos")]
    let output = {
        // N3: Pipe the secret via `security -i` stdin (NEVER pass `-w <hex>` on argv where `ps aux` exposes it).
        let mut cmd = std::process::Command::new("security");
        cmd.arg("-i");
        let stdin_cmd = build_macos_security_stdin_command(
            APPROVAL_KEYCHAIN_SERVICE,
            account,
            hex_key.as_str(),
        );
        run_cmd_with_timeout(&mut cmd, Some(stdin_cmd.as_bytes()), timeout)
    };
    #[cfg(target_os = "linux")]
    let output = {
        if std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_none() {
            None
        } else {
            let mut cmd = std::process::Command::new("secret-tool");
            cmd.args([
                "store",
                "--label=agent-iphone approval seal",
                "service",
                APPROVAL_KEYCHAIN_SERVICE,
                "account",
                account,
            ]);
            run_cmd_with_timeout(&mut cmd, Some(hex_key.as_bytes()), timeout)
        }
    };
    #[cfg(target_os = "windows")]
    let output = {
        let script = format!(
            "$ErrorActionPreference='Stop'; \
             $secret = [Console]::In.ReadToEnd().Trim(); \
             [void][Windows.Security.Credentials.PasswordVault,Windows.Security.Credentials,ContentType=WindowsRuntime]; \
             $v = New-Object Windows.Security.Credentials.PasswordVault; \
             $c = New-Object Windows.Security.Credentials.PasswordCredential('{APPROVAL_KEYCHAIN_SERVICE}', '{account}', $secret); \
             $v.Add($c)"
        );
        use std::os::windows::process::CommandExt as _;
        let mut cmd = std::process::Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        run_cmd_with_timeout(&mut cmd, Some(hex_key.as_bytes()), timeout)
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let output: Option<std::process::Output> = {
        let _ = (account, hex_key, timeout);
        None
    };

    output.is_some_and(|o| o.status.success())
}

/// Compute lowercase hex SHA-256 digest of canonicalized JSON tool arguments.
pub fn sha256_canonical_args(args: &Value) -> String {
    let bytes = canonical_json_bytes(args);
    let digest = Sha256::digest(&bytes);
    hex_encode(&digest)
}

/// Operator decision on a pending [`ApprovalCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecisionKind {
    AllowOnce,
    AllowTask,
    AllowAlways,
    Deny,
    TakeOver,
}

impl ApprovalDecisionKind {
    pub const fn is_allow(self) -> bool {
        matches!(self, Self::AllowOnce | Self::AllowTask | Self::AllowAlways)
    }
}

/// Cryptographic binding tuple tying an approval card to the exact execution context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalBinding {
    pub session_id: String,
    pub device_id: String,
    pub lease_id: String,
    pub tool: String,
    pub args_sha256: String,
    /// Optional screen-bound context (`B-P0-1`) anchoring app_id, screen_hash, target ref/bbox,
    /// action class, and TTL against TOCTOU/tapjacking. Omitted when `None` so pre-upgrade
    /// v1 HMAC-signed `approvals.json` stores preserve exact canonical bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_context: Option<ScreenBindingContext>,
}

impl ApprovalBinding {
    pub fn new(
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            device_id: device_id.into(),
            lease_id: lease_id.into(),
            tool: tool.into(),
            args_sha256: sha256_canonical_args(args),
            screen_context: None,
        }
    }

    /// Attach a screen-bound context (`B-P0-1`) to this approval binding.
    /// Empty contexts are normalized to `None`.
    pub fn with_screen_context(mut self, ctx: ScreenBindingContext) -> Self {
        self.screen_context = if ctx.is_empty() { None } else { Some(ctx) };
        self
    }

    /// Compare base execution-context fields (`session_id`, `device_id`, `lease_id`, `tool`,
    /// `args_sha256`), excluding `screen_context` which is verified with bounded dHash/bbox tolerance.
    pub fn matches_base(&self, other: &Self) -> bool {
        self.session_id == other.session_id
            && self.device_id == other.device_id
            && self.lease_id == other.lease_id
            && self.tool == other.tool
            && self.args_sha256 == other.args_sha256
    }

    /// Compute the SHA-256 hex digest over the full binding tuple.
    ///
    /// Preserves exact `agent-iphone.approval.v1` digest bytes when `screen_context` is `None`,
    /// and binds all screen-context fields under `agent-iphone.approval.v2` when present.
    pub fn compute_digest(&self) -> String {
        let mut hasher = Sha256::new();
        if self.screen_context.is_some() {
            hasher.update(b"agent-iphone.approval.v2\0");
        } else {
            hasher.update(b"agent-iphone.approval.v1\0");
        }
        for field in [
            self.session_id.as_str(),
            self.device_id.as_str(),
            self.lease_id.as_str(),
            self.tool.as_str(),
            self.args_sha256.as_str(),
        ] {
            let len = (field.len() as u64).to_be_bytes();
            hasher.update(len);
            hasher.update(field.as_bytes());
        }
        if let Some(ref ctx) = self.screen_context {
            ctx.update_hasher(&mut hasher);
        }
        hex_encode(&hasher.finalize())
    }
}

/// Lifecycle state of an [`ApprovalCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalCardStatus {
    Pending,
    Decided,
    Consumed,
    Expired,
}

/// Human approval card presented out-of-band by the gateway/operator UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalCard {
    pub card_id: String,
    pub binding: ApprovalBinding,
    pub binding_digest: String,
    pub summary: String,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub status: ApprovalCardStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<ApprovalDecisionKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_at_ms: Option<u64>,
    pub requires_passkey: bool,
    /// `true` iff this card's decision was cryptographically verified with a WebAuthn ES256 passkey assertion.
    /// Omitted when `false` so pre-upgrade HMAC-signed `approvals.json` stores retain identical canonical bytes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub passkey_verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passkey_challenge_id: Option<String>,
    /// PID of the process that requested this approval card (persisted inside the card so
    /// deleting `active_agent_pids.json` cannot defeat self-approval lineage checks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creator_pid: Option<u32>,
    /// Non-terminal ancestor PIDs (agent harness / shell wrappers) recorded when the card was created.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creator_ancestors: Vec<u32>,
}

impl ApprovalCard {
    pub const fn is_expired_at(&self, now_ms: u64) -> bool {
        now_ms >= self.expires_at_ms
    }
}

/// Result returned when consuming an [`ApprovalCard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalOutcome {
    pub card_id: String,
    pub decision: ApprovalDecisionKind,
    pub binding_digest: String,
    pub consumed: bool,
    pub auto_denied_expired: bool,
    #[serde(default)]
    pub passkey_verified: bool,
}

/// Standard 26-byte ASN.1 SubjectPublicKeyInfo (SPKI) DER prefix for an uncompressed
/// NIST P-256 (`prime256v1` / `secp256r1`) EC public key (`OID 1.2.840.10045.2.1`,
/// `OID 1.2.840.10045.3.1.7`, `BIT STRING` len 66, 0 unused bits).
const P256_SPKI_DER_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a,
    0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// Validate a WebAuthn `clientDataJSON` `"origin"` string against an expected `rp_id`.
///
/// Requires a valid `https://` or `http://` origin (permitting `http://` ONLY for loopback
/// `localhost`, `127.0.0.1`, or `[::1]`) whose hostname matches `expected_rp_id` (case-insensitive).
pub fn validate_webauthn_origin(origin: &str, expected_rp_id: &str) -> CoreResult<()> {
    let trimmed = origin.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        return Err(CoreError::coded(
            "PASSKEY_ORIGIN_MISMATCH",
            format!(
                "Invalid WebAuthn clientData.origin {origin:?}: expected http:// or https:// origin."
            ),
        ));
    };
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
        || rest.chars().any(char::is_whitespace)
    {
        return Err(CoreError::coded(
            "PASSKEY_ORIGIN_MISMATCH",
            format!("Malformed WebAuthn clientData.origin {origin:?}."),
        ));
    }
    let host = if let Some(ipv6_rest) = rest.strip_prefix('[') {
        let Some((addr, after)) = ipv6_rest.split_once(']') else {
            return Err(CoreError::coded(
                "PASSKEY_ORIGIN_MISMATCH",
                format!("Malformed IPv6 WebAuthn clientData.origin {origin:?}."),
            ));
        };
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else {
                return Err(CoreError::coded(
                    "PASSKEY_ORIGIN_MISMATCH",
                    format!("Malformed port in WebAuthn clientData.origin {origin:?}."),
                ));
            };
            if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                return Err(CoreError::coded(
                    "PASSKEY_ORIGIN_MISMATCH",
                    format!("Invalid port in WebAuthn clientData.origin {origin:?}."),
                ));
            }
        }
        addr.to_ascii_lowercase()
    } else {
        let (h, port_opt) = match rest.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (rest, None),
        };
        if let Some(port) = port_opt
            && (port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()))
        {
            return Err(CoreError::coded(
                "PASSKEY_ORIGIN_MISMATCH",
                format!("Invalid port in WebAuthn clientData.origin {origin:?}."),
            ));
        }
        h.to_ascii_lowercase()
    };
    if host.is_empty() {
        return Err(CoreError::coded(
            "PASSKEY_ORIGIN_MISMATCH",
            format!("Missing host in WebAuthn clientData.origin {origin:?}."),
        ));
    }
    let is_loopback = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1");
    if scheme == "http" && !is_loopback {
        return Err(CoreError::coded(
            "PASSKEY_ORIGIN_MISMATCH",
            format!(
                "Insecure http:// WebAuthn clientData.origin {origin:?} is only permitted for loopback hosts."
            ),
        ));
    }
    let expected_norm = expected_rp_id
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if host != expected_norm {
        return Err(CoreError::coded(
            "PASSKEY_ORIGIN_MISMATCH",
            format!(
                "WebAuthn clientData.origin host {host:?} does not match expected rp_id {expected_norm:?}."
            ),
        ));
    }
    Ok(())
}

/// Alias for a persisted WebAuthn ES256 passkey credential.
pub type RegisteredPasskey = PasskeyCredential;

/// Parse raw P-256 public key bytes into `(X[32], Y[32])` coordinates.
///
/// Accepts:
/// 1. Uncompressed 65-byte SEC1 (`0x04 || X[32] || Y[32]`)
/// 2. Standard 91-byte P-256 SPKI DER (returned by browser `AuthenticatorAttestationResponse.getPublicKey()`)
/// 3. COSE_Key CBOR map (`kty=2 (EC2), alg=-7 (ES256), crv=1 (P-256), -2=X[32], -3=Y[32]`)
pub fn parse_p256_public_key_bytes(raw: &[u8]) -> CoreResult<([u8; 32], [u8; 32])> {
    let (x, y) = if raw.len() == 65 && raw[0] == 0x04 {
        let mut x = [0u8; 32];
        let mut y = [0u8; 32];
        x.copy_from_slice(&raw[1..33]);
        y.copy_from_slice(&raw[33..65]);
        (x, y)
    } else if raw.len() == 91 && raw.starts_with(&P256_SPKI_DER_PREFIX) && raw[26] == 0x04 {
        let mut x = [0u8; 32];
        let mut y = [0u8; 32];
        x.copy_from_slice(&raw[27..59]);
        y.copy_from_slice(&raw[59..91]);
        (x, y)
    } else {
        parse_cose_es256_p256_key(raw)?
    };

    if x.iter().all(|&b| b == 0) || y.iter().all(|&b| b == 0) {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "Passkey P-256 public key X and Y coordinates must both be non-zero.",
        ));
    }
    // Validate full NIST P-256 curve membership (0 <= x, y < p, point on curve, not infinity)
    // before accepting or consuming any enrollment challenge/invite (`N4`).
    let mut sec1 = [0u8; 65];
    sec1[0] = 0x04;
    sec1[1..33].copy_from_slice(&x);
    sec1[33..65].copy_from_slice(&y);
    ParsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, sec1).map_err(|_| {
        CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "Passkey public key point is not on the NIST P-256 curve.",
        )
    })?;
    Ok((x, y))
}

struct CborCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CborCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> CoreResult<u8> {
        let b = *self.data.get(self.pos).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "Unexpected end of COSE_Key CBOR data.",
            )
        })?;
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, len: usize) -> CoreResult<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "CBOR length overflow in COSE_Key.",
            )
        })?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "Unexpected end of COSE_Key CBOR slice.",
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_head(&mut self) -> CoreResult<(u8, u64)> {
        let initial = self.read_u8()?;
        let major = initial >> 5;
        let ai = initial & 0x1f;
        let val = match ai {
            0..=23 => u64::from(ai),
            24 => u64::from(self.read_u8()?),
            25 => {
                let s = self.read_slice(2)?;
                u64::from(u16::from_be_bytes([s[0], s[1]]))
            }
            26 => {
                let s = self.read_slice(4)?;
                u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
            }
            27 => {
                let s = self.read_slice(8)?;
                u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }
            _ => {
                return Err(CoreError::coded(
                    "INVALID_PASSKEY_PUBLIC_KEY",
                    format!("Unsupported CBOR additional info {ai} in COSE_Key."),
                ));
            }
        };
        Ok((major, val))
    }

    fn read_int(&mut self) -> CoreResult<i64> {
        let (major, val) = self.read_head()?;
        match major {
            0 => i64::try_from(val).map_err(|_| {
                CoreError::coded(
                    "INVALID_PASSKEY_PUBLIC_KEY",
                    "CBOR unsigned integer out of range in COSE_Key.",
                )
            }),
            1 => {
                let signed = i128::from(val);
                i64::try_from(-1i128 - signed).map_err(|_| {
                    CoreError::coded(
                        "INVALID_PASSKEY_PUBLIC_KEY",
                        "CBOR negative integer out of range in COSE_Key.",
                    )
                })
            }
            _ => Err(CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                format!("Expected CBOR integer in COSE_Key, got major type {major}."),
            )),
        }
    }

    fn read_bytes(&mut self) -> CoreResult<&'a [u8]> {
        let (major, len) = self.read_head()?;
        if major != 2 {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                format!("Expected CBOR byte string in COSE_Key, got major type {major}."),
            ));
        }
        let len_usize = usize::try_from(len).map_err(|_| {
            CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "CBOR byte string length exceeds platform usize.",
            )
        })?;
        self.read_slice(len_usize)
    }

    fn skip_value(&mut self, depth: usize) -> CoreResult<()> {
        if depth > 8 {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "CBOR nesting depth exceeded in COSE_Key.",
            ));
        }
        let (major, val) = self.read_head()?;
        match major {
            0 | 1 | 7 => Ok(()),
            2 | 3 => {
                let len = usize::try_from(val).map_err(|_| {
                    CoreError::coded("INVALID_PASSKEY_PUBLIC_KEY", "CBOR string length overflow.")
                })?;
                let _ = self.read_slice(len)?;
                Ok(())
            }
            4 => {
                for _ in 0..val.min(1024) {
                    self.skip_value(depth + 1)?;
                }
                if val > 1024 {
                    return Err(CoreError::coded(
                        "INVALID_PASSKEY_PUBLIC_KEY",
                        "CBOR array too large in COSE_Key.",
                    ));
                }
                Ok(())
            }
            5 => {
                for _ in 0..val.min(1024) {
                    self.skip_value(depth + 1)?;
                    self.skip_value(depth + 1)?;
                }
                if val > 1024 {
                    return Err(CoreError::coded(
                        "INVALID_PASSKEY_PUBLIC_KEY",
                        "CBOR map too large in COSE_Key.",
                    ));
                }
                Ok(())
            }
            6 => self.skip_value(depth + 1),
            _ => Err(CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                format!("Unknown CBOR major type {major} in COSE_Key."),
            )),
        }
    }
}

fn parse_cose_es256_p256_key(raw: &[u8]) -> CoreResult<([u8; 32], [u8; 32])> {
    if raw.is_empty() {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "Passkey public key bytes are empty (expected SEC1 65B, SPKI DER 91B, or COSE_Key CBOR).",
        ));
    }
    let mut cur = CborCursor::new(raw);
    let (major, map_len) = cur.read_head()?;
    if major != 5 || map_len == 0 || map_len > 64 {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "Expected 65-byte SEC1, 91-byte P-256 SPKI DER, or valid COSE_Key CBOR map.",
        ));
    }

    let mut kty: Option<i64> = None;
    let mut alg: Option<i64> = None;
    let mut crv: Option<i64> = None;
    let mut x: Option<[u8; 32]> = None;
    let mut y: Option<[u8; 32]> = None;

    for _ in 0..map_len {
        let peek = cur.data.get(cur.pos).copied().ok_or_else(|| {
            CoreError::coded("INVALID_PASSKEY_PUBLIC_KEY", "Truncated COSE_Key CBOR map.")
        })?;
        let key_major = peek >> 5;
        if key_major != 0 && key_major != 1 {
            cur.skip_value(0)?;
            cur.skip_value(0)?;
            continue;
        }
        let label = cur.read_int()?;
        match label {
            1 => kty = Some(cur.read_int()?),
            3 => alg = Some(cur.read_int()?),
            -1 => crv = Some(cur.read_int()?),
            -2 => {
                let bytes = cur.read_bytes()?;
                if bytes.len() != 32 {
                    return Err(CoreError::coded(
                        "INVALID_PASSKEY_PUBLIC_KEY",
                        format!(
                            "COSE_Key X coordinate must be 32 bytes, got {}.",
                            bytes.len()
                        ),
                    ));
                }
                let mut arr = [0u8; 32];
                arr.copy_from_slice(bytes);
                x = Some(arr);
            }
            -3 => {
                let bytes = cur.read_bytes()?;
                if bytes.len() != 32 {
                    return Err(CoreError::coded(
                        "INVALID_PASSKEY_PUBLIC_KEY",
                        format!(
                            "COSE_Key Y coordinate must be 32 bytes, got {}.",
                            bytes.len()
                        ),
                    ));
                }
                let mut arr = [0u8; 32];
                arr.copy_from_slice(bytes);
                y = Some(arr);
            }
            _ => cur.skip_value(0)?,
        }
    }

    if cur.pos != raw.len() {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "Trailing bytes after COSE_Key CBOR map.",
        ));
    }
    if kty != Some(2) {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            format!("COSE_Key kty must be 2 (EC2), got {kty:?}."),
        ));
    }
    if let Some(a) = alg
        && a != -7
    {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            format!("COSE_Key alg must be -7 (ES256), got {a}."),
        ));
    }
    if crv != Some(1) {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            format!("COSE_Key crv must be 1 (P-256), got {crv:?}."),
        ));
    }
    let (Some(x), Some(y)) = (x, y) else {
        return Err(CoreError::coded(
            "INVALID_PASSKEY_PUBLIC_KEY",
            "COSE_Key missing required -2 (X) or -3 (Y) P-256 coordinates.",
        ));
    };
    Ok((x, y))
}

fn decode_b64url_flexible(encoded: &str) -> Result<Vec<u8>, base64::DecodeError> {
    let trimmed = encoded.trim().trim_end_matches('=');
    base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(trimmed)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(trimmed))
}

/// Registered WebAuthn ES256 (P-256 / COSE alg `-7`) passkey credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PasskeyCredential {
    pub credential_id: String,
    pub rp_id: String,
    pub public_key_x: [u8; 32],
    pub public_key_y: [u8; 32],
    pub sign_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl PasskeyCredential {
    /// Construct from an uncompressed SEC1 P-256 public key (`0x04 || X[32] || Y[32]`).
    pub fn from_uncompressed_sec1(
        credential_id: impl Into<String>,
        rp_id: impl Into<String>,
        sec1_bytes: &[u8],
        label: Option<String>,
    ) -> CoreResult<Self> {
        if sec1_bytes.len() != 65 || sec1_bytes[0] != 0x04 {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                "Expected 65-byte uncompressed SEC1 P-256 public key (0x04 || X || Y).",
            ));
        }
        let (x, y) = parse_p256_public_key_bytes(sec1_bytes)?;
        Ok(Self {
            credential_id: credential_id.into(),
            rp_id: rp_id.into(),
            public_key_x: x,
            public_key_y: y,
            sign_count: 0,
            label,
        })
    }

    /// Construct from SEC1 (65B), P-256 SPKI DER (91B), or COSE_Key CBOR bytes.
    pub fn from_public_key_bytes(
        credential_id: impl Into<String>,
        rp_id: impl Into<String>,
        raw_key_bytes: &[u8],
        label: Option<String>,
    ) -> CoreResult<Self> {
        let (x, y) = parse_p256_public_key_bytes(raw_key_bytes)?;
        Ok(Self {
            credential_id: credential_id.into(),
            rp_id: rp_id.into(),
            public_key_x: x,
            public_key_y: y,
            sign_count: 0,
            label,
        })
    }
}

/// Single-use WebAuthn authentication challenge issued for passkey-gated approvals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PasskeyChallenge {
    pub challenge_id: String,
    pub challenge_b64url: String,
    pub rp_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card_id: Option<String>,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub consumed: bool,
}

/// WebAuthn ES256 assertion submitted by the operator authenticator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PasskeyAssertion {
    pub challenge_id: String,
    pub credential_id: String,
    /// Base64url-encoded WebAuthn `authenticatorData` (`rpIdHash[32] || flags[1] || signCount[4] || ...`).
    pub authenticator_data_b64url: String,
    /// Base64url-encoded UTF-8 `clientDataJSON`.
    pub client_data_json_b64url: String,
    /// Base64url-encoded ES256 signature (ASN.1 DER or raw 64-byte `r || s`).
    pub signature_b64url: String,
}

/// Receipt returned on successful passkey assertion verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PasskeyVerificationReceipt {
    pub challenge_id: String,
    pub credential_id: String,
    pub rp_id: String,
    pub user_present: bool,
    pub user_verified: bool,
    pub sign_count: u32,
    pub signed_payload_sha256: String,
}

/// Pluggable cryptographic ES256 (ECDSA P-256 + SHA-256) signature verifier boundary.
///
/// The broker performs full WebAuthn ceremony checks (`rpIdHash`, UP/UV flags, monotonic
/// `sign_count`, `clientDataJSON`, single-use challenge consumption) and calls this trait
/// to verify the ECDSA-P256-SHA256 signature over `authenticatorData || SHA256(clientDataJSON)`.
pub trait Es256SignatureVerifier: Send + Sync + std::fmt::Debug {
    fn verify_es256(
        &self,
        pubkey_x: &[u8; 32],
        pubkey_y: &[u8; 32],
        signed_payload: &[u8],
        signature: &[u8],
    ) -> CoreResult<()>;
}

/// Real FIPS-grade cryptographic WebAuthn ES256 (ECDSA P-256 + SHA-256) signature verifier
/// backed by `aws-lc-rs`.
#[derive(Debug, Default)]
pub struct AwsLcEs256Verifier;

impl Es256SignatureVerifier for AwsLcEs256Verifier {
    fn verify_es256(
        &self,
        pubkey_x: &[u8; 32],
        pubkey_y: &[u8; 32],
        signed_payload: &[u8],
        signature: &[u8],
    ) -> CoreResult<()> {
        if signed_payload.is_empty()
            || signature.is_empty()
            || pubkey_x.iter().all(|&b| b == 0)
            || pubkey_y.iter().all(|&b| b == 0)
        {
            return Err(CoreError::coded(
                "PASSKEY_SIGNATURE_INVALID",
                "WebAuthn ES256 cryptographic signature verification failed",
            ));
        }
        let mut sec1 = [0u8; 65];
        sec1[0] = 0x04;
        sec1[1..33].copy_from_slice(pubkey_x);
        sec1[33..65].copy_from_slice(pubkey_y);

        let algorithm = if signature.len() == 64 {
            &ECDSA_P256_SHA256_FIXED
        } else {
            &ECDSA_P256_SHA256_ASN1
        };

        UnparsedPublicKey::new(algorithm, &sec1)
            .verify(signed_payload, signature)
            .map_err(|_| {
                CoreError::coded(
                    "PASSKEY_SIGNATURE_INVALID",
                    "WebAuthn ES256 cryptographic signature verification failed",
                )
            })
    }
}

/// Fail-closed WebAuthn ES256 verifier useful for explicitly disabling passkey acceptance
/// or testing unconfigured verifier rejection via [`ApprovalBroker::with_passkey_verifier`].
#[derive(Debug, Default)]
pub struct FailClosedEs256Verifier;

impl Es256SignatureVerifier for FailClosedEs256Verifier {
    fn verify_es256(
        &self,
        _pubkey_x: &[u8; 32],
        _pubkey_y: &[u8; 32],
        _signed_payload: &[u8],
        _signature: &[u8],
    ) -> CoreResult<()> {
        Err(CoreError::coded(
            "PASSKEY_VERIFIER_UNCONFIGURED",
            "Cryptographic ES256 verifier not configured; refusing unverified passkey assertion",
        ))
    }
}

/// Test-only structural WebAuthn ES256 signature verifier scaffold (NEVER compiled in production).
///
/// Validates P-256 key non-degeneracy and strict ASN.1 DER (`0x30 <len> 0x02 <r> 0x02 <s>`)
/// or raw 64-byte (`r || s`) ECDSA signature framing with non-zero `r` and `s` components.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct StructuralEs256Verifier;

#[cfg(test)]
impl StructuralEs256Verifier {
    fn validate_der_ecdsa_sig(sig: &[u8]) -> bool {
        // Minimal ASN.1 DER SEQUENCE { INTEGER r, INTEGER s }
        if sig.len() < 8 || sig[0] != 0x30 {
            return false;
        }
        let seq_len = sig[1] as usize;
        if seq_len + 2 != sig.len() {
            return false;
        }
        let mut idx = 2;
        for _ in 0..2 {
            if idx + 2 > sig.len() || sig[idx] != 0x02 {
                return false;
            }
            let int_len = sig[idx + 1] as usize;
            idx += 2;
            if int_len == 0 || int_len > 33 || idx + int_len > sig.len() {
                return false;
            }
            let int_bytes = &sig[idx..idx + int_len];
            // Must be positive (non-zero)
            if int_bytes.iter().all(|&b| b == 0) {
                return false;
            }
            idx += int_len;
        }
        idx == sig.len()
    }

    fn validate_raw_rs_sig(sig: &[u8]) -> bool {
        if sig.len() != 64 {
            return false;
        }
        let r = &sig[..32];
        let s = &sig[32..];
        !r.iter().all(|&b| b == 0) && !s.iter().all(|&b| b == 0)
    }
}

#[cfg(test)]
impl Es256SignatureVerifier for StructuralEs256Verifier {
    fn verify_es256(
        &self,
        pubkey_x: &[u8; 32],
        pubkey_y: &[u8; 32],
        signed_payload: &[u8],
        signature: &[u8],
    ) -> CoreResult<()> {
        if signed_payload.is_empty() {
            return Err(CoreError::coded(
                "PASSKEY_VERIFICATION_FAILED",
                "WebAuthn signed payload is empty.",
            ));
        }
        if pubkey_x.iter().all(|&b| b == 0) && pubkey_y.iter().all(|&b| b == 0) {
            return Err(CoreError::coded(
                "PASSKEY_VERIFICATION_FAILED",
                "Invalid all-zero ES256 public key.",
            ));
        }
        if Self::validate_der_ecdsa_sig(signature) || Self::validate_raw_rs_sig(signature) {
            Ok(())
        } else {
            Err(CoreError::coded(
                "PASSKEY_VERIFICATION_FAILED",
                "Invalid ES256 signature encoding (expected ASN.1 DER or 64-byte raw r||s).",
            ))
        }
    }
}

/// Host-issued single-use remote passkey enrollment invite stored on disk as SHA-256 digest only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PasskeyEnrollmentInvite {
    pub invite_id: String,
    pub token_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rp_id: Option<String>,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_challenge_id: Option<String>,
    pub consumed: bool,
}

/// One-time remote passkey enrollment invite returned to the local operator upon issuance.
/// The raw `enrollment_token` is NEVER persisted to disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssuedPasskeyEnrollmentInvite {
    pub invite_id: String,
    pub enrollment_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rp_id: Option<String>,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CardApproveGrantRecord {
    card_id: String,
    issued_at_ms: u64,
    expires_at_ms: u64,
    consumed: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct BrokerState {
    #[serde(default)]
    cards: BTreeMap<String, ApprovalCard>,
    /// `(session_id, device_id, tool)` grants created by `AllowTask`.
    #[serde(default)]
    task_grants: BTreeSet<(String, String, String)>,
    /// `(device_id, tool)` grants created by `AllowAlways`.
    #[serde(default)]
    always_grants: BTreeSet<(String, String)>,
    /// Subset of `task_grants` created by a WebAuthn passkey-verified decision (`B2/M2`).
    /// Omitted when empty to preserve backward-compatible HMAC canonicalization.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    passkey_verified_task_grants: BTreeSet<(String, String, String)>,
    /// Subset of `always_grants` created by a WebAuthn passkey-verified decision (`B2/M2`).
    /// Omitted when empty to preserve backward-compatible HMAC canonicalization.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    passkey_verified_always_grants: BTreeSet<(String, String)>,
    #[serde(default)]
    credentials: BTreeMap<String, PasskeyCredential>,
    #[serde(default)]
    challenges: BTreeMap<String, PasskeyChallenge>,
    #[serde(default)]
    registration_challenges: BTreeMap<String, PasskeyChallenge>,
    #[serde(default)]
    enrollment_invites: BTreeMap<String, PasskeyEnrollmentInvite>,
    /// Single-use, card-scoped one-tap push approval grants (`sha256(grant) -> record`).
    /// Omitted when empty to preserve backward-compatible HMAC canonicalization.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    card_approve_grants: BTreeMap<String, CardApproveGrantRecord>,
}

/// Extract a top-level JSON object field value as compact JSON (stripping insignificant whitespace
/// outside string literals while preserving exact key order and literal encodings) and rejecting
/// duplicate top-level keys (fail-closed against JSON key-smuggling around HMAC verification).
fn extract_compact_top_level_field(raw: &str, target_key: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let skip_ws = |idx: &mut usize| {
        while *idx < len && matches!(bytes[*idx], b' ' | b'\t' | b'\r' | b'\n') {
            *idx += 1;
        }
    };

    let scan_string_end = |start: usize| -> Option<usize> {
        if start >= len || bytes[start] != b'"' {
            return None;
        }
        let mut pos = start + 1;
        let mut escaped = false;
        while pos < len {
            let b = bytes[pos];
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                return Some(pos + 1);
            }
            pos += 1;
        }
        None
    };

    skip_ws(&mut i);
    if i >= len || bytes[i] != b'{' {
        return None;
    }
    i += 1;

    let mut seen_keys = BTreeSet::new();
    let mut found: Option<String> = None;

    skip_ws(&mut i);
    if i < len && bytes[i] == b'}' {
        i += 1;
        skip_ws(&mut i);
        return if i == len { found } else { None };
    }

    loop {
        skip_ws(&mut i);
        let key_end = scan_string_end(i)?;
        let decoded_key: String = serde_json::from_str(&raw[i..key_end]).ok()?;
        if !seen_keys.insert(decoded_key.clone()) {
            return None;
        }
        i = key_end;
        skip_ws(&mut i);
        if i >= len || bytes[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);

        let capture = decoded_key == target_key;
        let mut compacted = String::new();
        let mut depth: usize = 0;
        let value_start = i;
        loop {
            if i >= len {
                if depth == 0 && i > value_start {
                    break;
                }
                return None;
            }
            let b = bytes[i];
            match b {
                b'"' => {
                    let s_end = scan_string_end(i)?;
                    if capture {
                        compacted.push_str(&raw[i..s_end]);
                    }
                    i = s_end;
                    if depth == 0 {
                        break;
                    }
                }
                b'{' | b'[' => {
                    depth += 1;
                    if capture {
                        compacted.push(b as char);
                    }
                    i += 1;
                }
                b'}' | b']' => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    if capture {
                        compacted.push(b as char);
                    }
                    i += 1;
                    if depth == 0 {
                        break;
                    }
                }
                b',' if depth == 0 => {
                    break;
                }
                b' ' | b'\t' | b'\r' | b'\n' => {
                    if depth == 0 && i > value_start {
                        break;
                    }
                    i += 1;
                }
                _ => {
                    if !b.is_ascii() {
                        return None;
                    }
                    if capture {
                        compacted.push(b as char);
                    }
                    i += 1;
                }
            }
        }
        if i == value_start {
            return None;
        }
        if capture {
            found = Some(compacted);
        }

        skip_ws(&mut i);
        if i >= len {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            i += 1;
            break;
        }
        return None;
    }

    skip_ws(&mut i);
    if i != len {
        return None;
    }
    found
}

#[derive(Debug, Deserialize)]
struct SignedBrokerState {
    version: u32,
    #[serde(rename = "state")]
    _state: serde::de::IgnoredAny,
    hmac_sha256: String,
}

#[derive(Serialize)]
struct SignedBrokerStateRef<'a> {
    version: u32,
    state: &'a BrokerState,
    hmac_sha256: String,
}

/// Returns `true` when `raw_val` is a legacy pre-HMAC unsigned `BrokerState` JSON object
/// (top-level `"cards"` or `"credentials"` map without a signed `"hmac_sha256"` / `"state"` envelope).
fn is_legacy_unsigned_broker_state(raw_val: &Value) -> bool {
    let Some(obj) = raw_val.as_object() else {
        return false;
    };
    if obj.contains_key("hmac_sha256") || obj.contains_key("state") {
        return false;
    }
    let has_cards = obj.get("cards").is_some_and(Value::is_object);
    let has_credentials = obj.get("credentials").is_some_and(Value::is_object);
    has_cards || has_credentials
}

/// Thread-safe, optionally `0600` disk-persisted gateway-enforced human approval broker.
pub struct ApprovalBroker {
    default_ttl_secs: u64,
    rp_id: String,
    require_user_verification: bool,
    require_passkey_when_enrolled: bool,
    always_require_passkey: AtomicBool,
    verifier: Arc<dyn Es256SignatureVerifier>,
    disk_path: Option<PathBuf>,
    external_socket: Option<PathBuf>,
    push_notifier: StdMutex<Option<Arc<PushApprovalNotifier>>>,
    seal_key: StdMutex<Option<Zeroizing<[u8; 32]>>>,
    state: StdMutex<BrokerState>,
}

impl std::fmt::Debug for ApprovalBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApprovalBroker")
            .field("default_ttl_secs", &self.default_ttl_secs)
            .field("rp_id", &self.rp_id)
            .field("require_user_verification", &self.require_user_verification)
            .field(
                "require_passkey_when_enrolled",
                &self.require_passkey_when_enrolled,
            )
            .field(
                "always_require_passkey",
                &self.always_require_passkey.load(Ordering::Relaxed),
            )
            .field("disk_path", &self.disk_path)
            .field("external_socket", &self.external_socket)
            .field(
                "push_notifier_configured",
                &self
                    .push_notifier
                    .lock()
                    .map(|g| g.is_some())
                    .unwrap_or(false),
            )
            .field(
                "seal_key_loaded",
                &self.seal_key.lock().map(|g| g.is_some()).unwrap_or(false),
            )
            .finish()
    }
}

impl Default for ApprovalBroker {
    fn default() -> Self {
        Self::new("agent-iphone.local")
    }
}

impl ApprovalBroker {
    pub fn new(rp_id: impl Into<String>) -> Self {
        Self {
            default_ttl_secs: DEFAULT_APPROVAL_TTL_SECS,
            rp_id: rp_id.into(),
            require_user_verification: false,
            require_passkey_when_enrolled: true,
            always_require_passkey: AtomicBool::new(false),
            verifier: Arc::new(AwsLcEs256Verifier),
            disk_path: None,
            external_socket: None,
            push_notifier: StdMutex::new(None),
            seal_key: StdMutex::new(None),
            state: StdMutex::new(BrokerState::default()),
        }
    }

    /// Construct a disk-backed approval broker rooted in `<runtime_dir>/approvals.json`.
    pub fn with_runtime_dir(runtime_dir: impl AsRef<Path>) -> Self {
        Self::default().with_disk_path(runtime_dir.as_ref().join(APPROVALS_FILENAME))
    }

    /// Resolve `AGENT_IPHONE_APPROVAL_SOCKET` from the process environment if configured.
    pub fn external_socket_from_env() -> Option<PathBuf> {
        std::env::var(APPROVAL_SOCKET_ENV)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    }

    /// Route agent-side read/request calls through an out-of-process separate-UID approval broker
    /// socket (`ExternalApprovalBrokerServer`) instead of reading/writing `approvals.json` directly.
    pub fn with_external_socket(mut self, endpoint: PathBuf) -> Self {
        self.external_socket = Some(endpoint);
        // Physically detach local agent-writable approvals.json when routing through a
        // separate-UID external broker socket (`B2`).
        self.disk_path = None;
        self
    }

    pub fn external_socket(&self) -> Option<&Path> {
        self.external_socket.as_deref()
    }

    /// Configure whether enrolling at least one WebAuthn passkey automatically enforces
    /// `requires_passkey = true` on all new approval cards (default: `true`).
    pub fn with_require_passkey_when_enrolled(mut self, enabled: bool) -> Self {
        self.require_passkey_when_enrolled = enabled;
        self
    }

    pub fn require_passkey_when_enrolled(&self) -> bool {
        self.require_passkey_when_enrolled
    }

    /// Unconditionally enforce `requires_passkey = true` on all new approval cards (default: `false`).
    pub fn with_always_require_passkey(self, enabled: bool) -> Self {
        self.always_require_passkey
            .store(enabled, Ordering::Relaxed);
        self
    }

    /// Dynamically toggle unconditional passkey enforcement at runtime.
    pub fn set_always_require_passkey(&self, enabled: bool) {
        self.always_require_passkey
            .store(enabled, Ordering::Relaxed);
    }

    pub fn always_require_passkey(&self) -> bool {
        self.always_require_passkey.load(Ordering::Relaxed)
    }

    /// Returns `true` when new approval cards will enforce WebAuthn passkey verification
    /// (`always_require_passkey` OR (`require_passkey_when_enrolled` && enrolled passkeys exist)).
    pub fn is_passkey_enforced(&self) -> bool {
        if self.always_require_passkey.load(Ordering::Relaxed) {
            return true;
        }
        self.require_passkey_when_enrolled && !self.list_passkeys().is_empty()
    }

    /// Attach a lock-screen push notification bridge dispatched when new pending cards are created.
    pub fn with_push_notifier(self, notifier: Arc<PushApprovalNotifier>) -> Self {
        *self.push_notifier.lock().unwrap_or_else(|e| e.into_inner()) = Some(notifier);
        self
    }

    /// Dynamically attach or clear the lock-screen push notification bridge.
    pub fn set_push_notifier(&self, notifier: Option<Arc<PushApprovalNotifier>>) {
        *self.push_notifier.lock().unwrap_or_else(|e| e.into_inner()) = notifier;
    }

    /// Mint a short-lived, single-use, card-scoped approval grant bound strictly to `card_id`
    /// (expiring with the card's TTL) for one-tap push notification links (`#grant=<urlenc>`).
    ///
    /// Only the SHA-256 digest of the grant is persisted in the HMAC-sealed broker store;
    /// the raw 32-byte CSPRNG URL-safe base64 token is returned only to the caller.
    pub fn mint_card_approve_grant(&self, card_id: &str) -> CoreResult<String> {
        let now_ms = now_epoch_ms();
        let card_id = card_id.trim();
        if card_id.is_empty() {
            return Err(CoreError::coded(
                "APPROVAL_CARD_NOT_FOUND",
                "Approval card_id must be non-empty.",
            ));
        }

        let mut raw_token = Zeroizing::new([0u8; 32]);
        aws_lc_rs::rand::fill(&mut raw_token[..]).map_err(|_| {
            CoreError::coded(
                "CSPRNG_FAILED",
                "Failed to generate cryptographic one-time card approval grant.",
            )
        })?;
        let grant = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&raw_token[..]);
        let grant_sha256 = hex_encode(&Sha256::digest(grant.as_bytes()));

        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let Some(card) = st.cards.get(card_id).cloned() else {
            return Err(CoreError::coded(
                "APPROVAL_CARD_NOT_FOUND",
                format!("Approval card {card_id:?} not found."),
            ));
        };
        if card.status != ApprovalCardStatus::Pending {
            return Err(CoreError::coded(
                "APPROVAL_CARD_NOT_PENDING",
                format!("Approval card {card_id:?} is no longer pending."),
            ));
        }
        if now_ms >= card.expires_at_ms {
            return Err(CoreError::coded(
                "APPROVAL_CARD_EXPIRED",
                format!("Approval card {card_id:?} has expired."),
            ));
        }

        let max_grant_expiry_ms =
            now_ms.saturating_add(MAX_CARD_APPROVE_GRANT_TTL_SECS.saturating_mul(1000));
        let grant_expires_at_ms = card.expires_at_ms.min(max_grant_expiry_ms);

        st.card_approve_grants
            .retain(|_, rec| !rec.consumed && now_ms < rec.expires_at_ms);
        st.card_approve_grants.insert(
            grant_sha256,
            CardApproveGrantRecord {
                card_id: card.card_id,
                issued_at_ms: now_ms,
                expires_at_ms: grant_expires_at_ms,
                consumed: false,
            },
        );
        self.persist_to_disk_locked(&st)?;
        Ok(grant)
    }

    /// Atomically validate and consume a single-use card-scoped approval grant, returning
    /// the bound `card_id` or failing closed with `APPROVE_GRANT_INVALID` / `APPROVE_GRANT_EXPIRED`.
    pub fn exchange_card_approve_grant(
        &self,
        grant: &str,
        expected_card_id: Option<&str>,
    ) -> CoreResult<String> {
        let now_ms = now_epoch_ms();
        let trimmed = grant.trim();
        if trimmed.is_empty() {
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "One-time approval grant must be non-empty.",
            ));
        }
        let grant_sha256 = hex_encode(&Sha256::digest(trimmed.as_bytes()));

        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;

        let Some(rec) = st.card_approve_grants.get(&grant_sha256).cloned() else {
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "One-time approval grant is invalid or already consumed.",
            ));
        };
        if rec.consumed {
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "One-time approval grant has already been consumed.",
            ));
        }
        if let Some(exp) = expected_card_id.map(str::trim).filter(|s| !s.is_empty())
            && rec.card_id != exp
        {
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "One-time approval grant is bound to a different approval card.",
            ));
        }
        if now_ms >= rec.expires_at_ms {
            st.card_approve_grants.remove(&grant_sha256);
            let _ = self.persist_to_disk_locked(&st);
            return Err(CoreError::coded(
                "APPROVE_GRANT_EXPIRED",
                "One-time approval grant has expired.",
            ));
        }
        let Some(card) = st.cards.get(&rec.card_id) else {
            st.card_approve_grants.remove(&grant_sha256);
            let _ = self.persist_to_disk_locked(&st);
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "Bound approval card no longer exists.",
            ));
        };
        if card.status != ApprovalCardStatus::Pending {
            st.card_approve_grants.remove(&grant_sha256);
            let _ = self.persist_to_disk_locked(&st);
            return Err(CoreError::coded(
                "APPROVE_GRANT_INVALID",
                "Bound approval card is no longer pending.",
            ));
        }
        if now_ms >= card.expires_at_ms {
            st.card_approve_grants.remove(&grant_sha256);
            let _ = self.persist_to_disk_locked(&st);
            return Err(CoreError::coded(
                "APPROVE_GRANT_EXPIRED",
                "Bound approval card has expired.",
            ));
        }

        // Single-use atomic consumption persisted to the HMAC-sealed store.
        st.card_approve_grants.remove(&grant_sha256);
        st.card_approve_grants
            .retain(|_, r| !r.consumed && now_ms < r.expires_at_ms);
        self.persist_to_disk_locked(&st)?;
        Ok(rec.card_id)
    }

    fn dispatch_push_for_new_card(&self, card: &ApprovalCard) {
        let notifier = self
            .push_notifier
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(n) = notifier {
            let grant = if n.config().approve_public_url.is_some() {
                match self.mint_card_approve_grant(&card.card_id) {
                    Ok(g) => Some(g),
                    Err(err) => {
                        tracing::warn!(
                            card_id = %card.card_id,
                            error = %err,
                            "Failed to mint one-time card approval grant for push notification"
                        );
                        None
                    }
                }
            } else {
                None
            };
            n.notify_card_with_grant_best_effort(card, grant);
        }
    }

    /// Pin an explicit 32-byte HMAC-SHA256 seal key (for deterministic tests or external key management).
    pub fn with_hmac_key(self, key: [u8; 32]) -> Self {
        *self.seal_key.lock().unwrap_or_else(|e| e.into_inner()) = Some(Zeroizing::new(key));
        if let Some(ref path) = self.disk_path
            && path.exists()
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.reload_from_disk_locked(&mut st);
        }
        self
    }

    /// Default Relying Party ID configured on this approval broker.
    pub fn rp_id(&self) -> &str {
        &self.rp_id
    }

    /// Persist and synchronize approval cards & decisions across processes (`MCP`, `daemon`,
    /// `serve-mirror`, and `agent-iphone approve` CLI) via an atomic `0600` HMAC-SHA256 signed JSON file.
    pub fn with_disk_path(mut self, path: PathBuf) -> Self {
        let should_load = path.exists();
        self.disk_path = Some(path);
        if should_load {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.reload_from_disk_locked(&mut st);
        }
        self
    }

    fn ensure_seal_key_for_parent(&self, parent: &Path) -> CoreResult<Zeroizing<[u8; 32]>> {
        let mut guard = self.seal_key.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref pinned) = *guard {
            return Ok(pinned.clone());
        }

        let key_path = parent.join(APPROVAL_HMAC_KEY_FILENAME);

        // N3: If `<parent>/.approvals.hmac.key` already exists on disk, ALWAYS read and use those
        // exact 32 bytes directly so GUI terminals and headless SSH sessions sharing the same
        // runtime_dir NEVER split-brain on HMAC keys and never pay synchronous OS Keychain /
        // `secret-tool` round-trip latency on every CLI process startup.
        if key_path.exists() {
            let bytes = std::fs::read(&key_path).map_err(|e| {
                CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!(
                        "Failed to read approval HMAC key {}: {e}",
                        key_path.display()
                    ),
                )
            })?;
            if bytes.len() != 32 {
                return Err(CoreError::coded(
                    "APPROVAL_STORE_CORRUPT",
                    format!(
                        "Approval HMAC seal key {} has invalid length ({} bytes; expected 32).",
                        key_path.display(),
                        bytes.len()
                    ),
                ));
            }
            let mut key = Zeroizing::new([0u8; 32]);
            key.copy_from_slice(&bytes);
            *guard = Some(key.clone());
            return Ok(key);
        }

        #[cfg(not(test))]
        let account = {
            let canonical_dir =
                std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            let digest = hex_encode(&Sha256::digest(canonical_dir.to_string_lossy().as_bytes()));
            digest[..16].to_string()
        };

        // Only consult OS Keychain when `.approvals.hmac.key` does not exist yet on disk,
        // recovering an existing Keychain key or generating a fresh CSPRNG key and persisting
        // it to `0600` `.approvals.hmac.key` so all sessions converge on the exact same key.
        let mut recovered_from_keychain = false;
        let candidate_key = {
            #[cfg(not(test))]
            let maybe_kc = try_keychain_load_seal_key(&account);
            #[cfg(test)]
            let maybe_kc: Option<Zeroizing<[u8; 32]>> = None;

            if let Some(kc_key) = maybe_kc {
                recovered_from_keychain = true;
                kc_key
            } else {
                let mut fresh = Zeroizing::new([0u8; 32]);
                aws_lc_rs::rand::fill(&mut fresh[..]).map_err(|_| {
                    CoreError::coded(
                        "APPROVAL_PERSIST_FAILED",
                        "Failed to generate cryptographic HMAC-SHA256 seal key.",
                    )
                })?;
                fresh
            }
        };

        std::fs::create_dir_all(parent).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to create approval runtime dir {}: {e}",
                    parent.display()
                ),
            )
        })?;

        let create_result = {
            let mut opts = std::fs::OpenOptions::new();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            opts.open(&key_path).and_then(|mut f| {
                f.write_all(&candidate_key[..])?;
                f.sync_all()
            })
        };

        match create_result {
            Ok(()) => {
                #[cfg(not(test))]
                if !recovered_from_keychain {
                    let _ = try_keychain_store_seal_key(&account, &candidate_key);
                }
                let _ = recovered_from_keychain;
                *guard = Some(candidate_key.clone());
                Ok(candidate_key)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let bytes = std::fs::read(&key_path).map_err(|read_err| {
                    CoreError::coded(
                        "APPROVAL_PERSIST_FAILED",
                        format!(
                            "Failed to read existing approval HMAC key {}: {read_err}",
                            key_path.display()
                        ),
                    )
                })?;
                if bytes.len() != 32 {
                    return Err(CoreError::coded(
                        "APPROVAL_STORE_CORRUPT",
                        format!(
                            "Approval HMAC seal key {} has invalid length ({} bytes; expected 32).",
                            key_path.display(),
                            bytes.len()
                        ),
                    ));
                }
                let mut existing = Zeroizing::new([0u8; 32]);
                existing.copy_from_slice(&bytes);
                #[cfg(not(test))]
                if try_keychain_load_seal_key(&account).as_deref() != Some(&*existing) {
                    let _ = try_keychain_store_seal_key(&account, &existing);
                }
                *guard = Some(existing.clone());
                Ok(existing)
            }
            Err(e) => Err(CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to create approval HMAC key {}: {e}",
                    key_path.display()
                ),
            )),
        }
    }

    fn acquire_disk_gate(&self) -> CoreResult<Option<std::fs::File>> {
        let Some(ref path) = self.disk_path else {
            return Ok(None);
        };
        let Some(parent) = path.parent() else {
            return Ok(None);
        };
        std::fs::create_dir_all(parent).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to create approval runtime dir {}: {e}",
                    parent.display()
                ),
            )
        })?;
        let gate_path = parent.join(".approvals.gate");
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let gate_file = opts.open(&gate_path).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to open approval lock file {}: {e}",
                    gate_path.display()
                ),
            )
        })?;
        fs2::FileExt::lock_exclusive(&gate_file).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to lock approval lock file {}: {e}",
                    gate_path.display()
                ),
            )
        })?;
        Ok(Some(gate_file))
    }

    fn reload_from_disk_locked(&self, st: &mut BrokerState) -> CoreResult<()> {
        let Some(ref path) = self.disk_path else {
            return Ok(());
        };
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!("Failed to read approvals file {}: {e}", path.display()),
                ));
            }
        };
        let raw_val: Value = serde_json::from_slice(&bytes).map_err(|e| {
            CoreError::coded(
                "APPROVAL_STORE_CORRUPT",
                format!("Failed to parse approvals.json: {e}"),
            )
        })?;
        let hmac_field = raw_val
            .get("hmac_sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if hmac_field.is_none() {
            if is_legacy_unsigned_broker_state(&raw_val) {
                return Err(CoreError::coded(
                    "APPROVAL_STORE_LEGACY_UNSIGNED",
                    "Legacy unsigned approvals.json detected; run `agent-iphone approvals migrate` or `agent-iphone approvals reset` from an interactive operator terminal.",
                ));
            }
            return Err(CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            ));
        }
        let signed: SignedBrokerState = serde_json::from_value(raw_val).map_err(|e| {
            CoreError::coded(
                "APPROVAL_STORE_CORRUPT",
                format!("Malformed signed approvals.json envelope: {e}"),
            )
        })?;
        if signed.version != SIGNED_BROKER_STATE_VERSION {
            return Err(CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            ));
        }
        let Some(tag_bytes) = hex_decode(&signed.hmac_sha256).filter(|b| b.len() == 32) else {
            return Err(CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            ));
        };
        let Some(parent) = path.parent() else {
            return Err(CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                "approvals.json path has no parent directory.",
            ));
        };
        // Authenticate the exact compacted raw `"state"` bytes from disk (rejecting duplicate
        // top-level keys) BEFORE deserializing `BrokerState` directly from those verified bytes.
        // This preserves HMAC compatibility across schema evolutions (pre-c135020, c135020 with
        // explicit `"passkey_verified":false`, current, and future fields) without re-serialization drift.
        let Some(compact_raw_state) = std::str::from_utf8(&bytes)
            .ok()
            .and_then(|raw| extract_compact_top_level_field(raw, "state"))
        else {
            return Err(CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            ));
        };
        let seal_key = self.ensure_seal_key_for_parent(parent)?;
        let verify_key = hmac::Key::new(hmac::HMAC_SHA256, &seal_key[..]);
        hmac::verify(&verify_key, compact_raw_state.as_bytes(), &tag_bytes).map_err(|_| {
            CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            )
        })?;
        let verified_state: BrokerState =
            serde_json::from_str(&compact_raw_state).map_err(|e| {
                CoreError::coded(
                    "APPROVAL_STORE_CORRUPT",
                    format!("Malformed authenticated approvals.json state: {e}"),
                )
            })?;
        *st = verified_state;
        Ok(())
    }

    fn persist_to_disk_locked(&self, st: &BrokerState) -> CoreResult<()> {
        let Some(ref path) = self.disk_path else {
            return Ok(());
        };
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        std::fs::create_dir_all(parent).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!(
                    "Failed to create approval runtime dir {}: {e}",
                    parent.display()
                ),
            )
        })?;
        let seal_key = self.ensure_seal_key_for_parent(parent)?;
        let canonical = serde_json::to_vec(st).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!("Failed to serialize approvals.json state: {e}"),
            )
        })?;
        let sign_key = hmac::Key::new(hmac::HMAC_SHA256, &seal_key[..]);
        let tag = hmac::sign(&sign_key, &canonical);
        let envelope = SignedBrokerStateRef {
            version: SIGNED_BROKER_STATE_VERSION,
            state: st,
            hmac_sha256: hex_encode(tag.as_ref()),
        };
        let bytes = serde_json::to_vec_pretty(&envelope).map_err(|e| {
            CoreError::coded(
                "APPROVAL_PERSIST_FAILED",
                format!("Failed to serialize signed approvals.json: {e}"),
            )
        })?;
        let tmp = parent.join(format!(
            ".{APPROVALS_FILENAME}.tmp.{}.{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            let write_res = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&tmp)
                .and_then(|mut f| {
                    f.write_all(&bytes)?;
                    f.sync_all()
                });
            if let Err(e) = write_res {
                let _ = std::fs::remove_file(&tmp);
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!(
                        "Failed to write temporary approvals file {}: {e}",
                        tmp.display()
                    ),
                ));
            }
            if let Err(e) = std::fs::rename(&tmp, path) {
                let _ = std::fs::remove_file(&tmp);
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!(
                        "Failed to atomically rename approvals file {}: {e}",
                        path.display()
                    ),
                ));
            }
        }
        #[cfg(not(unix))]
        {
            if let Err(e) = std::fs::write(&tmp, &bytes) {
                let _ = std::fs::remove_file(&tmp);
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!(
                        "Failed to write temporary approvals file {}: {e}",
                        tmp.display()
                    ),
                ));
            }
            if let Err(e) = std::fs::rename(&tmp, path) {
                let _ = std::fs::remove_file(&tmp);
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!(
                        "Failed to atomically rename approvals file {}: {e}",
                        path.display()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Clear in-memory approval state and write a freshly HMAC-SHA256 sealed empty `approvals.json`.
    ///
    /// Operator-only recovery action when resetting a tampered, corrupt, or legacy store.
    pub fn reset_store(&self) -> CoreResult<()> {
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *st = BrokerState::default();
        self.persist_to_disk_locked(&st)?;
        Ok(())
    }

    /// Migrate a legacy pre-HMAC unsigned `approvals.json` into an HMAC-SHA256 sealed store.
    ///
    /// For safety, strips ALL pre-existing `Decided` cards, decisions, task/always grants,
    /// challenges, and invites while preserving registered WebAuthn `credentials`, then seals
    /// the migrated state with HMAC-SHA256 and returns the preserved passkey count.
    pub fn migrate_legacy_unsigned_store(&self) -> CoreResult<usize> {
        let Some(ref path) = self.disk_path else {
            return Err(CoreError::coded(
                "APPROVAL_MIGRATE_FAILED",
                "Cannot migrate legacy approval store: ApprovalBroker has no disk_path configured.",
            ));
        };
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                *st = BrokerState::default();
                self.persist_to_disk_locked(&st)?;
                return Ok(0);
            }
            Err(e) => {
                return Err(CoreError::coded(
                    "APPROVAL_PERSIST_FAILED",
                    format!("Failed to read approvals file {}: {e}", path.display()),
                ));
            }
        };
        let raw_val: Value = serde_json::from_slice(&bytes).map_err(|e| {
            CoreError::coded(
                "APPROVAL_STORE_CORRUPT",
                format!("Failed to parse approvals.json: {e}"),
            )
        })?;
        let has_hmac = raw_val
            .get("hmac_sha256")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        if has_hmac {
            // Already HMAC-signed: verify authenticity and return passkey count idempotently.
            self.reload_from_disk_locked(&mut st)?;
            return Ok(st.credentials.len());
        }
        if !is_legacy_unsigned_broker_state(&raw_val) {
            return Err(CoreError::coded(
                "APPROVAL_STORE_TAMPERED",
                "approvals.json failed HMAC-SHA256 integrity verification",
            ));
        }
        let mut legacy: BrokerState = serde_json::from_value(raw_val).map_err(|e| {
            CoreError::coded(
                "APPROVAL_STORE_CORRUPT",
                format!("Malformed legacy unsigned approvals.json: {e}"),
            )
        })?;
        // Strip all pre-existing Decided grants/cards and ephemeral challenges for safety.
        legacy.cards.retain(|_, card| {
            card.status != ApprovalCardStatus::Decided && card.decision.is_none()
        });
        legacy.task_grants.clear();
        legacy.always_grants.clear();
        legacy.passkey_verified_task_grants.clear();
        legacy.passkey_verified_always_grants.clear();
        legacy.challenges.clear();
        legacy.registration_challenges.clear();
        legacy.enrollment_invites.clear();
        legacy.card_approve_grants.clear();

        let preserved_passkeys = legacy.credentials.len();
        *st = legacy;
        self.persist_to_disk_locked(&st)?;
        Ok(preserved_passkeys)
    }

    pub fn with_default_ttl_secs(mut self, ttl_secs: u64) -> Self {
        self.default_ttl_secs = ttl_secs.max(1);
        self
    }

    pub fn with_require_user_verification(mut self, require_uv: bool) -> Self {
        self.require_user_verification = require_uv;
        self
    }

    pub fn with_passkey_verifier(mut self, verifier: Arc<dyn Es256SignatureVerifier>) -> Self {
        self.verifier = verifier;
        self
    }

    /// Register a WebAuthn ES256 passkey credential for operator verification.
    pub fn register_passkey(&self, credential: PasskeyCredential) {
        if self.external_socket.is_some() {
            return;
        }
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return;
        }
        st.credentials
            .insert(credential.credential_id.clone(), credential);
        let _ = self.persist_to_disk_locked(&st);
    }

    /// Decode a base64url-encoded SEC1 (65B), P-256 SPKI DER (91B), or COSE_Key CBOR public key
    /// and register it under this broker's default `rp_id`, persisting to `approvals.json`.
    pub fn register_passkey_encoded(
        &self,
        credential_id: String,
        label: Option<String>,
        public_key_b64url: &str,
    ) -> CoreResult<RegisteredPasskey> {
        self.register_passkey_encoded_for_rp(
            credential_id,
            self.rp_id.clone(),
            label,
            public_key_b64url,
        )
    }

    /// Decode a base64url-encoded SEC1 / SPKI DER / COSE_Key P-256 public key and register it
    /// under an explicit `rp_id` (for loopback `localhost` or remote LAN/Tailscale hostnames).
    pub fn register_passkey_encoded_for_rp(
        &self,
        credential_id: String,
        rp_id: impl Into<String>,
        label: Option<String>,
        public_key_b64url: &str,
    ) -> CoreResult<RegisteredPasskey> {
        if self.external_socket.is_some() {
            return Err(CoreError::coded(
                "EXTERNAL_BROKER_OPERATOR_FORBIDDEN",
                "Passkey registration is forbidden on an external-socket agent client; run it on the operator broker host.",
            ));
        }
        let cred_id = credential_id.trim().to_string();
        if cred_id.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_CREDENTIAL",
                "Passkey credential_id must be non-empty.",
            ));
        }
        let rp = rp_id.into();
        let rp_trimmed = rp.trim().to_string();
        if rp_trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_RP_ID",
                "Passkey rp_id must be non-empty.",
            ));
        }
        let raw_bytes = decode_b64url_flexible(public_key_b64url).map_err(|e| {
            CoreError::coded(
                "INVALID_PASSKEY_PUBLIC_KEY",
                format!("Failed to decode passkey public key base64url: {e}"),
            )
        })?;
        let cred =
            PasskeyCredential::from_public_key_bytes(cred_id, rp_trimmed, &raw_bytes, label)?;
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        st.credentials
            .insert(cred.credential_id.clone(), cred.clone());
        self.persist_to_disk_locked(&st)?;
        Ok(cred)
    }

    /// List all registered WebAuthn passkeys (reloading from `approvals.json` when disk-backed).
    pub fn list_passkeys(&self) -> Vec<RegisteredPasskey> {
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return Vec::new();
        }
        let mut list: Vec<RegisteredPasskey> = st.credentials.values().cloned().collect();
        list.sort_by(|a, b| a.credential_id.cmp(&b.credential_id));
        list
    }

    /// Revoke a registered WebAuthn passkey by `credential_id`. Returns `true` if removed.
    pub fn revoke_passkey(&self, credential_id: &str) -> CoreResult<bool> {
        if self.external_socket.is_some() {
            return Err(CoreError::coded(
                "EXTERNAL_BROKER_OPERATOR_FORBIDDEN",
                "Passkey revocation is forbidden on an external-socket agent client; run it on the operator broker host.",
            ));
        }
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let removed = st.credentials.remove(credential_id).is_some();
        if removed {
            self.persist_to_disk_locked(&st)?;
        }
        Ok(removed)
    }

    /// Look up an issued WebAuthn passkey challenge by ID.
    pub fn get_passkey_challenge(&self, challenge_id: &str) -> Option<PasskeyChallenge> {
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return None;
        }
        st.challenges.get(challenge_id).cloned()
    }

    /// Issue a host-authorized, single-use enrollment invite for remote phone passkey registration.
    ///
    /// Only the SHA-256 hex digest of `enrollment_token` is persisted in `approvals.json`.
    pub fn issue_passkey_enrollment_invite(
        &self,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
    ) -> CoreResult<IssuedPasskeyEnrollmentInvite> {
        self.issue_passkey_enrollment_invite_at(rp_id, ttl_secs, now_epoch_ms())
    }

    pub fn issue_passkey_enrollment_invite_at(
        &self,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
        now_ms: u64,
    ) -> CoreResult<IssuedPasskeyEnrollmentInvite> {
        let mut raw_token = Zeroizing::new([0u8; 32]);
        aws_lc_rs::rand::fill(&mut raw_token[..]).map_err(|_| {
            CoreError::coded(
                "CSPRNG_FAILED",
                "Failed to generate cryptographic remote passkey enrollment token.",
            )
        })?;
        let enrollment_token =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&raw_token[..]);
        let token_sha256 = hex_encode(&Sha256::digest(enrollment_token.as_bytes()));
        let invite_id = uuid::Uuid::new_v4().to_string();
        let ttl = ttl_secs
            .unwrap_or(DEFAULT_PASSKEY_ENROLLMENT_INVITE_TTL_SECS)
            .clamp(
                MIN_PASSKEY_ENROLLMENT_INVITE_TTL_SECS,
                MAX_PASSKEY_ENROLLMENT_INVITE_TTL_SECS,
            );
        let norm_rp = rp_id
            .map(|r| r.trim().to_ascii_lowercase())
            .filter(|r| !r.is_empty());
        let expires_at_ms = now_ms.saturating_add(ttl.saturating_mul(1000));

        let invite = PasskeyEnrollmentInvite {
            invite_id: invite_id.clone(),
            token_sha256,
            rp_id: norm_rp.clone(),
            issued_at_ms: now_ms,
            expires_at_ms,
            bound_challenge_id: None,
            consumed: false,
        };

        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        st.enrollment_invites.insert(invite_id.clone(), invite);
        self.persist_to_disk_locked(&st)?;

        Ok(IssuedPasskeyEnrollmentInvite {
            invite_id,
            enrollment_token,
            rp_id: norm_rp,
            issued_at_ms: now_ms,
            expires_at_ms,
        })
    }

    fn find_invite_id_by_token(
        invites: &BTreeMap<String, PasskeyEnrollmentInvite>,
        enrollment_token: &str,
    ) -> Option<String> {
        let trimmed = enrollment_token.trim();
        if trimmed.is_empty() {
            return None;
        }
        let want_sha = hex_encode(&Sha256::digest(trimmed.as_bytes()));
        let mut matched_id: Option<String> = None;
        for (id, inv) in invites {
            if constant_time_eq_bytes(inv.token_sha256.as_bytes(), want_sha.as_bytes()) {
                matched_id = Some(id.clone());
            }
        }
        matched_id
    }

    /// Validate a host-issued one-time enrollment token for a remote WebAuthn registration ceremony
    /// and bind a single-use `PasskeyChallenge` to both `request_rp_id` and this invite.
    pub fn authorize_remote_registration_options(
        &self,
        enrollment_token: &str,
        request_rp_id: &str,
    ) -> CoreResult<PasskeyChallenge> {
        self.authorize_remote_registration_options_at(
            enrollment_token,
            request_rp_id,
            now_epoch_ms(),
        )
    }

    pub fn authorize_remote_registration_options_at(
        &self,
        enrollment_token: &str,
        request_rp_id: &str,
        now_ms: u64,
    ) -> CoreResult<PasskeyChallenge> {
        let norm_rp = request_rp_id.trim().to_ascii_lowercase();
        if norm_rp.is_empty() {
            return Err(CoreError::coded(
                "INVALID_PASSKEY_RP_ID",
                "Remote passkey registration request_rp_id must be non-empty.",
            ));
        }
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;

        let Some(invite_id) =
            Self::find_invite_id_by_token(&st.enrollment_invites, enrollment_token)
        else {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            ));
        };
        let invite = st.enrollment_invites.get_mut(&invite_id).ok_or_else(|| {
            CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            )
        })?;
        if invite.consumed {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_CONSUMED",
                "Passkey enrollment invite has already been consumed.",
            ));
        }
        if now_ms >= invite.expires_at_ms {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_EXPIRED",
                "Passkey enrollment invite has expired.",
            ));
        }
        if invite.bound_challenge_id.is_some() {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_ALREADY_USED",
                "Passkey enrollment invite has already been bound to a registration challenge.",
            ));
        }
        if let Some(ref pinned_rp) = invite.rp_id
            && !pinned_rp.eq_ignore_ascii_case(&norm_rp)
        {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                format!(
                    "Enrollment invite is pinned to rp_id {pinned_rp:?}, but remote request targeted {norm_rp:?}."
                ),
            ));
        }

        let mut challenge_bytes = [0u8; 32];
        aws_lc_rs::rand::fill(&mut challenge_bytes).map_err(|_| {
            CoreError::coded(
                "CSPRNG_FAILED",
                "Failed to generate cryptographic WebAuthn registration challenge.",
            )
        })?;
        let challenge_b64url =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(challenge_bytes);
        let challenge_id = uuid::Uuid::new_v4().to_string();
        let challenge_expires = now_ms
            .saturating_add(DEFAULT_PASSKEY_CHALLENGE_TTL_SECS * 1000)
            .min(invite.expires_at_ms);
        let challenge = PasskeyChallenge {
            challenge_id: challenge_id.clone(),
            challenge_b64url,
            rp_id: norm_rp,
            card_id: None,
            issued_at_ms: now_ms,
            expires_at_ms: challenge_expires.max(now_ms + 1),
            consumed: false,
        };
        invite.bound_challenge_id = Some(challenge_id.clone());
        st.registration_challenges
            .insert(challenge_id, challenge.clone());
        self.persist_to_disk_locked(&st)?;
        Ok(challenge)
    }

    /// Non-mutating verification that `enrollment_token` matches an unconsumed, unexpired invite
    /// bound to `challenge_id` and compatible with `request_rp_id`.
    pub fn check_remote_registration_invite(
        &self,
        enrollment_token: &str,
        challenge_id: &str,
        request_rp_id: &str,
    ) -> CoreResult<()> {
        self.check_remote_registration_invite_at(
            enrollment_token,
            challenge_id,
            request_rp_id,
            now_epoch_ms(),
        )
    }

    pub fn check_remote_registration_invite_at(
        &self,
        enrollment_token: &str,
        challenge_id: &str,
        request_rp_id: &str,
        now_ms: u64,
    ) -> CoreResult<()> {
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let Some(invite_id) =
            Self::find_invite_id_by_token(&st.enrollment_invites, enrollment_token)
        else {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            ));
        };
        let invite = st.enrollment_invites.get(&invite_id).ok_or_else(|| {
            CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            )
        })?;
        if invite.consumed {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_CONSUMED",
                "Passkey enrollment invite has already been consumed.",
            ));
        }
        if now_ms >= invite.expires_at_ms {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_EXPIRED",
                "Passkey enrollment invite has expired.",
            ));
        }
        if invite.bound_challenge_id.as_deref() != Some(challenge_id.trim()) {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Passkey enrollment invite does not match the submitted registration challenge_id.",
            ));
        }
        let norm_rp = request_rp_id.trim().to_ascii_lowercase();
        if let Some(ref pinned_rp) = invite.rp_id
            && !pinned_rp.eq_ignore_ascii_case(&norm_rp)
        {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                format!(
                    "Enrollment invite is pinned to rp_id {pinned_rp:?}, but remote registration targeted {norm_rp:?}."
                ),
            ));
        }
        Ok(())
    }

    /// Verify and atomically mark a remote passkey enrollment invite as consumed.
    pub fn consume_remote_registration_invite(
        &self,
        enrollment_token: &str,
        challenge_id: &str,
        request_rp_id: &str,
    ) -> CoreResult<()> {
        self.consume_remote_registration_invite_at(
            enrollment_token,
            challenge_id,
            request_rp_id,
            now_epoch_ms(),
        )
    }

    pub fn consume_remote_registration_invite_at(
        &self,
        enrollment_token: &str,
        challenge_id: &str,
        request_rp_id: &str,
        now_ms: u64,
    ) -> CoreResult<()> {
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let Some(invite_id) =
            Self::find_invite_id_by_token(&st.enrollment_invites, enrollment_token)
        else {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            ));
        };
        let invite = st.enrollment_invites.get_mut(&invite_id).ok_or_else(|| {
            CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Invalid or unrecognized passkey enrollment invite token.",
            )
        })?;
        if invite.consumed {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_CONSUMED",
                "Passkey enrollment invite has already been consumed.",
            ));
        }
        if now_ms >= invite.expires_at_ms {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_EXPIRED",
                "Passkey enrollment invite has expired.",
            ));
        }
        if invite.bound_challenge_id.as_deref() != Some(challenge_id.trim()) {
            return Err(CoreError::coded(
                "PASSKEY_ENROLLMENT_INVITE_INVALID",
                "Passkey enrollment invite does not match the submitted registration challenge_id.",
            ));
        }
        let norm_rp = request_rp_id.trim().to_ascii_lowercase();
        if let Some(ref pinned_rp) = invite.rp_id
            && !pinned_rp.eq_ignore_ascii_case(&norm_rp)
        {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                format!(
                    "Enrollment invite is pinned to rp_id {pinned_rp:?}, but remote registration targeted {norm_rp:?}."
                ),
            ));
        }
        invite.consumed = true;
        self.persist_to_disk_locked(&st)?;
        Ok(())
    }

    /// Issue a single-use WebAuthn passkey **registration** challenge (`webauthn.create`)
    /// bound to an explicit `rp_id` (falling back to this broker's default `rp_id`).
    pub fn issue_passkey_registration_challenge(
        &self,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
    ) -> PasskeyChallenge {
        self.issue_passkey_registration_challenge_at(rp_id, ttl_secs, now_epoch_ms())
    }

    pub fn issue_passkey_registration_challenge_at(
        &self,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
        now_ms: u64,
    ) -> PasskeyChallenge {
        let mut challenge_bytes = [0u8; 32];
        let u1 = uuid::Uuid::new_v4();
        let u2 = uuid::Uuid::new_v4();
        challenge_bytes[..16].copy_from_slice(u1.as_bytes());
        challenge_bytes[16..].copy_from_slice(u2.as_bytes());
        let challenge_b64url =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(challenge_bytes);
        let challenge_id = uuid::Uuid::new_v4().to_string();
        let ttl = ttl_secs
            .unwrap_or(DEFAULT_PASSKEY_CHALLENGE_TTL_SECS)
            .max(1);
        let effective_rp_id = rp_id
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| self.rp_id.clone());
        let challenge = PasskeyChallenge {
            challenge_id: challenge_id.clone(),
            challenge_b64url,
            rp_id: effective_rp_id,
            card_id: None,
            issued_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl * 1000),
            consumed: false,
        };
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_ok() {
            st.registration_challenges
                .insert(challenge_id, challenge.clone());
            let _ = self.persist_to_disk_locked(&st);
        }
        challenge
    }

    /// Verify and consume a single-use WebAuthn registration challenge (`webauthn.create`)
    /// before enrolling a new passkey public key.
    pub fn verify_and_consume_registration_challenge(
        &self,
        challenge_id: &str,
        expected_rp_id: &str,
        client_data_json_b64url: &str,
    ) -> CoreResult<PasskeyChallenge> {
        self.verify_and_consume_registration_challenge_at(
            challenge_id,
            expected_rp_id,
            client_data_json_b64url,
            now_epoch_ms(),
        )
    }

    pub fn verify_and_consume_registration_challenge_at(
        &self,
        challenge_id: &str,
        expected_rp_id: &str,
        client_data_json_b64url: &str,
        now_ms: u64,
    ) -> CoreResult<PasskeyChallenge> {
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let challenge = st
            .registration_challenges
            .get(challenge_id)
            .cloned()
            .ok_or_else(|| {
                CoreError::coded(
                    "PASSKEY_CHALLENGE_UNKNOWN",
                    format!("Unknown passkey registration challenge_id {challenge_id:?}."),
                )
            })?;
        if challenge.consumed {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_REPLAYED",
                "Passkey registration challenge has already been consumed.",
            ));
        }
        if now_ms >= challenge.expires_at_ms {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_EXPIRED",
                "Passkey registration challenge has expired.",
            ));
        }
        if !challenge.rp_id.eq_ignore_ascii_case(expected_rp_id.trim()) {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                format!(
                    "Registration challenge rp_id {:?} does not match requested rp_id {:?}.",
                    challenge.rp_id, expected_rp_id
                ),
            ));
        }

        let client_data_bytes = decode_b64url_flexible(client_data_json_b64url).map_err(|e| {
            CoreError::coded(
                "PASSKEY_INVALID_CLIENT_DATA",
                format!("Failed to decode registration clientDataJSON base64url: {e}"),
            )
        })?;
        let client_data: Value = serde_json::from_slice(&client_data_bytes).map_err(|e| {
            CoreError::coded(
                "PASSKEY_INVALID_CLIENT_DATA",
                format!("Failed to parse registration clientDataJSON: {e}"),
            )
        })?;
        let cd_type = client_data
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if cd_type != "webauthn.create" {
            return Err(CoreError::coded(
                "PASSKEY_INVALID_CLIENT_DATA",
                format!(
                    "Unexpected WebAuthn clientData.type {cd_type:?} (expected webauthn.create)."
                ),
            ));
        }
        let cd_challenge = client_data
            .get("challenge")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if cd_challenge != challenge.challenge_b64url {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_MISMATCH",
                "WebAuthn registration clientData.challenge does not match issued challenge.",
            ));
        }
        if client_data
            .get("crossOrigin")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(CoreError::coded(
                "PASSKEY_CROSS_ORIGIN_REJECTED",
                "WebAuthn cross-origin registration is forbidden.",
            ));
        }
        let cd_origin = client_data
            .get("origin")
            .and_then(Value::as_str)
            .unwrap_or_default();
        validate_webauthn_origin(cd_origin, &challenge.rp_id)?;

        if let Some(stored) = st.registration_challenges.get_mut(challenge_id) {
            stored.consumed = true;
        }
        self.persist_to_disk_locked(&st)?;
        Ok(challenge)
    }

    /// Issue a single-use WebAuthn passkey challenge using this broker's default `rp_id`.
    pub fn issue_passkey_challenge(
        &self,
        card_id: Option<String>,
        ttl_secs: Option<u64>,
    ) -> PasskeyChallenge {
        self.issue_passkey_challenge_for_rp_at(card_id, None, ttl_secs, now_epoch_ms())
    }

    pub fn issue_passkey_challenge_at(
        &self,
        card_id: Option<String>,
        ttl_secs: Option<u64>,
        now_ms: u64,
    ) -> PasskeyChallenge {
        self.issue_passkey_challenge_for_rp_at(card_id, None, ttl_secs, now_ms)
    }

    /// Issue a single-use WebAuthn passkey challenge bound to an explicit `rp_id` (falling back
    /// to this broker's default `rp_id` if `None` or blank). If `card_id` refers to a pending
    /// [`ApprovalCard`], binds the card's `passkey_challenge_id` to this challenge.
    pub fn issue_passkey_challenge_for_rp(
        &self,
        card_id: Option<String>,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
    ) -> PasskeyChallenge {
        self.issue_passkey_challenge_for_rp_at(card_id, rp_id, ttl_secs, now_epoch_ms())
    }

    fn issue_passkey_challenge_locked(
        &self,
        st: &mut BrokerState,
        card_id: Option<String>,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
        now_ms: u64,
    ) -> PasskeyChallenge {
        let mut challenge_bytes = [0u8; 32];
        let u1 = uuid::Uuid::new_v4();
        let u2 = uuid::Uuid::new_v4();
        challenge_bytes[..16].copy_from_slice(u1.as_bytes());
        challenge_bytes[16..].copy_from_slice(u2.as_bytes());
        let challenge_b64url =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(challenge_bytes);
        let challenge_id = uuid::Uuid::new_v4().to_string();
        let ttl = ttl_secs
            .unwrap_or(DEFAULT_PASSKEY_CHALLENGE_TTL_SECS)
            .max(1);
        let effective_rp_id = rp_id
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| self.rp_id.clone());
        let challenge = PasskeyChallenge {
            challenge_id: challenge_id.clone(),
            challenge_b64url,
            rp_id: effective_rp_id,
            card_id: card_id.clone(),
            issued_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl * 1000),
            consumed: false,
        };
        st.challenges
            .insert(challenge_id.clone(), challenge.clone());
        if let Some(ref cid) = card_id
            && let Some(card) = st.cards.get_mut(cid)
            && card.status == ApprovalCardStatus::Pending
        {
            card.passkey_challenge_id = Some(challenge_id);
        }
        challenge
    }

    pub fn issue_passkey_challenge_for_rp_at(
        &self,
        card_id: Option<String>,
        rp_id: Option<String>,
        ttl_secs: Option<u64>,
        now_ms: u64,
    ) -> PasskeyChallenge {
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let reload_ok = self.reload_from_disk_locked(&mut st).is_ok();
        let challenge =
            self.issue_passkey_challenge_locked(&mut st, card_id, rp_id, ttl_secs, now_ms);
        if reload_ok {
            let _ = self.persist_to_disk_locked(&st);
        }
        challenge
    }

    /// Verify a WebAuthn ES256 [`PasskeyAssertion`] and consume its single-use challenge.
    pub fn verify_passkey_assertion(
        &self,
        assertion: &PasskeyAssertion,
    ) -> CoreResult<PasskeyVerificationReceipt> {
        self.verify_passkey_assertion_at(assertion, now_epoch_ms())
    }

    pub fn verify_passkey_assertion_at(
        &self,
        assertion: &PasskeyAssertion,
        now_ms: u64,
    ) -> CoreResult<PasskeyVerificationReceipt> {
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let challenge = st
            .challenges
            .get(&assertion.challenge_id)
            .cloned()
            .ok_or_else(|| {
                CoreError::coded(
                    "PASSKEY_CHALLENGE_UNKNOWN",
                    format!("Unknown passkey challenge_id {:?}.", assertion.challenge_id),
                )
            })?;
        if challenge.consumed {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_REPLAYED",
                "Passkey challenge has already been consumed.",
            ));
        }
        if now_ms >= challenge.expires_at_ms {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_EXPIRED",
                "Passkey challenge has expired.",
            ));
        }

        let cred = st
            .credentials
            .get(&assertion.credential_id)
            .cloned()
            .ok_or_else(|| {
                CoreError::coded(
                    "PASSKEY_CREDENTIAL_UNKNOWN",
                    format!(
                        "Unknown passkey credential_id {:?}.",
                        assertion.credential_id
                    ),
                )
            })?;
        if cred.rp_id != challenge.rp_id {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                format!(
                    "Credential rp_id {:?} does not match challenge rp_id {:?}.",
                    cred.rp_id, challenge.rp_id
                ),
            ));
        }

        // 1. Decode & validate clientDataJSON
        let client_data_bytes = decode_b64url_flexible(&assertion.client_data_json_b64url)
            .map_err(|e| {
                CoreError::coded(
                    "PASSKEY_INVALID_CLIENT_DATA",
                    format!("Failed to decode clientDataJSON base64url: {e}"),
                )
            })?;
        let client_data: Value = serde_json::from_slice(&client_data_bytes).map_err(|e| {
            CoreError::coded(
                "PASSKEY_INVALID_CLIENT_DATA",
                format!("Failed to parse clientDataJSON: {e}"),
            )
        })?;
        let cd_type = client_data
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if cd_type != "webauthn.get" {
            return Err(CoreError::coded(
                "PASSKEY_INVALID_CLIENT_DATA",
                format!("Unexpected WebAuthn clientData.type {cd_type:?} (expected webauthn.get)."),
            ));
        }
        let cd_challenge = client_data
            .get("challenge")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if cd_challenge != challenge.challenge_b64url {
            return Err(CoreError::coded(
                "PASSKEY_CHALLENGE_MISMATCH",
                "WebAuthn clientData.challenge does not match issued challenge.",
            ));
        }
        if client_data
            .get("crossOrigin")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(CoreError::coded(
                "PASSKEY_CROSS_ORIGIN_REJECTED",
                "WebAuthn cross-origin passkey assertions are forbidden.",
            ));
        }
        let cd_origin = client_data
            .get("origin")
            .and_then(Value::as_str)
            .unwrap_or_default();
        validate_webauthn_origin(cd_origin, &challenge.rp_id)?;

        // 2. Decode & validate authenticatorData
        let auth_data =
            decode_b64url_flexible(&assertion.authenticator_data_b64url).map_err(|e| {
                CoreError::coded(
                    "PASSKEY_INVALID_AUTH_DATA",
                    format!("Failed to decode authenticatorData base64url: {e}"),
                )
            })?;
        if auth_data.len() < 37 {
            return Err(CoreError::coded(
                "PASSKEY_INVALID_AUTH_DATA",
                format!(
                    "WebAuthn authenticatorData too short ({} bytes, minimum 37).",
                    auth_data.len()
                ),
            ));
        }
        let expected_rp_hash = Sha256::digest(challenge.rp_id.as_bytes());
        if auth_data[..32] != expected_rp_hash[..] {
            return Err(CoreError::coded(
                "PASSKEY_RP_ID_MISMATCH",
                "authenticatorData rpIdHash does not match expected relying party ID.",
            ));
        }
        let flags = auth_data[32];
        let user_present = (flags & WEBAUTHN_FLAG_UP) != 0;
        let user_verified = (flags & WEBAUTHN_FLAG_UV) != 0;
        if !user_present {
            return Err(CoreError::coded(
                "PASSKEY_USER_NOT_PRESENT",
                "WebAuthn authenticatorData User Present (UP) flag is not set.",
            ));
        }
        if self.require_user_verification && !user_verified {
            return Err(CoreError::coded(
                "PASSKEY_USER_NOT_VERIFIED",
                "WebAuthn authenticatorData User Verified (UV) flag is required but not set.",
            ));
        }
        let sign_count =
            u32::from_be_bytes([auth_data[33], auth_data[34], auth_data[35], auth_data[36]]);
        if (sign_count > 0 || cred.sign_count > 0) && sign_count <= cred.sign_count {
            return Err(CoreError::coded(
                "PASSKEY_SIGN_COUNT_ROLLBACK",
                format!(
                    "Authenticator sign_count did not advance ({sign_count} <= {}); possible cloned credential.",
                    cred.sign_count
                ),
            ));
        }

        // 3. Construct signed payload = authenticatorData || SHA256(clientDataJSON)
        let client_data_hash = Sha256::digest(&client_data_bytes);
        let mut signed_payload = Vec::with_capacity(auth_data.len() + 32);
        signed_payload.extend_from_slice(&auth_data);
        signed_payload.extend_from_slice(&client_data_hash);

        let signature = decode_b64url_flexible(&assertion.signature_b64url).map_err(|e| {
            CoreError::coded(
                "PASSKEY_INVALID_SIGNATURE",
                format!("Failed to decode passkey signature base64url: {e}"),
            )
        })?;

        self.verifier.verify_es256(
            &cred.public_key_x,
            &cred.public_key_y,
            &signed_payload,
            &signature,
        )?;

        // 4. Consume challenge and advance credential sign_count
        if let Some(stored_ch) = st.challenges.get_mut(&assertion.challenge_id) {
            stored_ch.consumed = true;
        }
        if let Some(stored_cred) = st.credentials.get_mut(&assertion.credential_id) {
            stored_cred.sign_count = sign_count;
        }
        self.persist_to_disk_locked(&st)?;

        let signed_payload_sha256 = hex_encode(&Sha256::digest(&signed_payload));
        Ok(PasskeyVerificationReceipt {
            challenge_id: challenge.challenge_id,
            credential_id: cred.credential_id,
            rp_id: cred.rp_id,
            user_present,
            user_verified,
            sign_count,
            signed_payload_sha256,
        })
    }

    /// Check whether an active `AllowAlways` or `AllowTask` grant already covers this call,
    /// enforcing strict WebAuthn passkey provenance whenever `--require-passkey` or task-local
    /// `FORCE_REQUIRE_PASSKEY` is active (`B2`/`M2`).
    pub fn check_preapproved(
        &self,
        session_id: &str,
        device_id: &str,
        tool: &str,
    ) -> Option<ApprovalDecisionKind> {
        self.check_preapproved_with_provenance(session_id, device_id, tool, false)
            .map(|(decision, _)| decision)
    }

    /// Check standing grants returning `(decision, passkey_verified)`.
    /// When strict passkey enforcement is active (`caller_require_passkey || always_require_passkey || task_force_require_passkey()`),
    /// only grants backed by a WebAuthn ES256 passkey-verified decision are honored.
    pub(crate) fn check_preapproved_with_provenance(
        &self,
        session_id: &str,
        device_id: &str,
        tool: &str,
        caller_require_passkey: bool,
    ) -> Option<(ApprovalDecisionKind, bool)> {
        let strict_passkey_now = caller_require_passkey
            || self.always_require_passkey.load(Ordering::Relaxed)
            || task_force_require_passkey();
        if let Some(ref sock) = self.external_socket {
            let client = ExternalApprovalBrokerClient::new(sock.clone());
            if let Ok(resp) = client.check_or_request(
                session_id,
                device_id,
                "precheck",
                tool,
                &Value::Object(Map::new()),
                "preapproval check",
                None,
                strict_passkey_now,
                true,
            ) && resp.get("preapproved").and_then(Value::as_bool) == Some(true)
                && let Some(dec) = resp
                    .get("decision")
                    .and_then(|v| serde_json::from_value::<ApprovalDecisionKind>(v.clone()).ok())
            {
                let verified = resp
                    .get("passkey_verified")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if strict_passkey_now && !verified {
                    return None;
                }
                return Some((dec, verified));
            }
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return None;
        }
        let always_key = (device_id.to_string(), tool.to_string());
        if st.passkey_verified_always_grants.contains(&always_key) {
            return Some((ApprovalDecisionKind::AllowAlways, true));
        }
        let task_key = (
            session_id.to_string(),
            device_id.to_string(),
            tool.to_string(),
        );
        if st.passkey_verified_task_grants.contains(&task_key) {
            return Some((ApprovalDecisionKind::AllowTask, true));
        }
        let effective_strict = strict_passkey_now
            || (self.require_passkey_when_enrolled && !st.credentials.is_empty());
        if effective_strict {
            return None;
        }
        if st.always_grants.contains(&always_key) {
            return Some((ApprovalDecisionKind::AllowAlways, false));
        }
        if st.task_grants.contains(&task_key) {
            return Some((ApprovalDecisionKind::AllowTask, false));
        }
        None
    }

    fn effective_requires_passkey_locked(&self, requested: bool, st: &BrokerState) -> bool {
        requested
            || self.always_require_passkey.load(Ordering::Relaxed)
            || task_force_require_passkey()
            || (self.require_passkey_when_enrolled && !st.credentials.is_empty())
    }

    /// Find an existing non-expired pending card with the identical `binding_digest`, or create
    /// one — surfacing `APPROVAL_STORE_TAMPERED` / `APPROVAL_STORE_CORRUPT` /
    /// `APPROVAL_STORE_LEGACY_UNSIGNED` instead of silently returning an unsaved card ID (`N2`).
    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request_approval_checked(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
    ) -> CoreResult<ApprovalCard> {
        self.find_or_request_approval_checked_at(
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            summary,
            ttl_secs,
            requires_passkey,
            now_epoch_ms(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request_approval_checked_at(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
        now_ms: u64,
    ) -> CoreResult<ApprovalCard> {
        self.find_or_request_approval_checked_with_screen_context_at(
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            summary,
            ttl_secs,
            requires_passkey,
            None,
            now_ms,
        )
    }

    /// Fallible variant of [`Self::find_or_request_approval_checked`] that cryptographically binds
    /// a [`ScreenBindingContext`] (`app_id`, `screen_hash`, target ref/bbox, action class, TTL)
    /// into the approval card against TOCTOU / overlay tapjacking (`B-P0-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request_approval_checked_with_screen_context(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
        screen_context: Option<ScreenBindingContext>,
    ) -> CoreResult<ApprovalCard> {
        self.find_or_request_approval_checked_with_screen_context_at(
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            summary,
            ttl_secs,
            requires_passkey,
            screen_context,
            now_epoch_ms(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request_approval_checked_with_screen_context_at(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
        screen_context: Option<ScreenBindingContext>,
        now_ms: u64,
    ) -> CoreResult<ApprovalCard> {
        let session_s = session_id.into();
        let device_s = device_id.into();
        let lease_s = lease_id.into();
        let tool_s = tool.into();
        let summary_s = summary.into();

        if let Some(ref sock) = self.external_socket {
            let effective_passkey = requires_passkey
                || self.always_require_passkey.load(Ordering::Relaxed)
                || task_force_require_passkey();
            let client = ExternalApprovalBrokerClient::new(sock.clone());
            return client.find_or_request(
                &session_s,
                &device_s,
                &lease_s,
                &tool_s,
                args,
                &summary_s,
                ttl_secs,
                effective_passkey,
            );
        }

        let mut binding = ApprovalBinding::new(
            session_s.clone(),
            device_s.clone(),
            lease_s.clone(),
            tool_s.clone(),
            args,
        );
        if let Some(ctx) = screen_context {
            binding = binding.with_screen_context(ctx);
        }
        let want_digest = binding.compute_digest();

        let (card, created_new) = {
            let _gate = self.acquire_disk_gate()?;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.reload_from_disk_locked(&mut st)?;
            let effective_passkey = self.effective_requires_passkey_locked(requires_passkey, &st);
            let existing_id = st
                .cards
                .values()
                .find(|c| {
                    c.status == ApprovalCardStatus::Pending
                        && !c.is_expired_at(now_ms)
                        && c.binding_digest == want_digest
                })
                .map(|c| c.card_id.clone());
            if let Some(card_id) = existing_id {
                let needs_upgrade = st.cards.get(&card_id).is_some_and(|c| {
                    effective_passkey && (!c.requires_passkey || c.passkey_challenge_id.is_none())
                });
                if needs_upgrade {
                    let remaining_secs = st
                        .cards
                        .get(&card_id)
                        .map(|c| c.expires_at_ms.saturating_sub(now_ms).div_ceil(1000).max(1))
                        .unwrap_or(self.default_ttl_secs.max(1));
                    let ch = self.issue_passkey_challenge_locked(
                        &mut st,
                        Some(card_id.clone()),
                        None,
                        Some(remaining_secs),
                        now_ms,
                    );
                    if let Some(card) = st.cards.get_mut(&card_id) {
                        card.requires_passkey = true;
                        card.passkey_challenge_id = Some(ch.challenge_id);
                    }
                    self.persist_to_disk_locked(&st)?;
                }
                let upgraded = st.cards.get(&card_id).cloned().ok_or_else(|| {
                    CoreError::coded("APPROVAL_NOT_FOUND", "Pending approval card vanished.")
                })?;
                (upgraded, false)
            } else {
                let card_id = uuid::Uuid::new_v4().to_string();
                let ttl = ttl_secs.unwrap_or(self.default_ttl_secs).max(1);
                let passkey_challenge_id = if effective_passkey {
                    Some(
                        self.issue_passkey_challenge_locked(
                            &mut st,
                            Some(card_id.clone()),
                            None,
                            Some(ttl),
                            now_ms,
                        )
                        .challenge_id,
                    )
                } else {
                    None
                };
                let creator_pid = Some(std::process::id());
                let creator_ancestors =
                    crate::anti_self_approval::collect_creator_agent_ancestors(std::process::id());
                let new_card = ApprovalCard {
                    card_id: card_id.clone(),
                    binding,
                    binding_digest: want_digest,
                    summary: summary_s,
                    created_at_ms: now_ms,
                    expires_at_ms: now_ms.saturating_add(ttl * 1000),
                    status: ApprovalCardStatus::Pending,
                    decision: None,
                    decided_by: None,
                    decided_at_ms: None,
                    requires_passkey: effective_passkey,
                    passkey_verified: false,
                    passkey_challenge_id,
                    creator_pid,
                    creator_ancestors,
                };
                st.cards.insert(card_id, new_card.clone());
                self.persist_to_disk_locked(&st)?;
                (new_card, true)
            }
        };

        if created_new {
            self.dispatch_push_for_new_card(&card);
        }
        Ok(card)
    }

    /// Find an existing non-expired pending card with the identical `binding_digest`, or create one.
    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request_approval(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
    ) -> ApprovalCard {
        let now_ms = now_epoch_ms();
        let session_s = session_id.into();
        let device_s = device_id.into();
        let lease_s = lease_id.into();
        let tool_s = tool.into();
        let summary_s = summary.into();
        match self.find_or_request_approval_checked_at(
            session_s.clone(),
            device_s.clone(),
            lease_s.clone(),
            tool_s.clone(),
            args,
            summary_s.clone(),
            ttl_secs,
            requires_passkey,
            now_ms,
        ) {
            Ok(card) => card,
            Err(_) => {
                // Preserve infallible compatibility signature; callers needing store error surfacing
                // must call `find_or_request_approval_checked`.
                let binding = ApprovalBinding::new(session_s, device_s, lease_s, tool_s, args);
                let binding_digest = binding.compute_digest();
                let ttl = ttl_secs.unwrap_or(self.default_ttl_secs).max(1);
                let effective_passkey =
                    requires_passkey || self.always_require_passkey.load(Ordering::Relaxed);
                ApprovalCard {
                    card_id: uuid::Uuid::new_v4().to_string(),
                    binding,
                    binding_digest,
                    summary: summary_s,
                    created_at_ms: now_ms,
                    expires_at_ms: now_ms.saturating_add(ttl * 1000),
                    status: ApprovalCardStatus::Pending,
                    decision: None,
                    decided_by: None,
                    decided_at_ms: None,
                    requires_passkey: effective_passkey,
                    passkey_verified: false,
                    passkey_challenge_id: None,
                    creator_pid: Some(std::process::id()),
                    creator_ancestors: crate::anti_self_approval::collect_creator_agent_ancestors(
                        std::process::id(),
                    ),
                }
            }
        }
    }

    /// Create a new cryptographically bound [`ApprovalCard`] with default 60s TTL.
    #[allow(clippy::too_many_arguments)]
    pub fn request_approval(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
    ) -> ApprovalCard {
        self.request_approval_at(
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            summary,
            ttl_secs,
            requires_passkey,
            now_epoch_ms(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request_approval_at(
        &self,
        session_id: impl Into<String>,
        device_id: impl Into<String>,
        lease_id: impl Into<String>,
        tool: impl Into<String>,
        args: &Value,
        summary: impl Into<String>,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
        now_ms: u64,
    ) -> ApprovalCard {
        let binding = ApprovalBinding::new(session_id, device_id, lease_id, tool, args);
        let binding_digest = binding.compute_digest();
        let card_id = uuid::Uuid::new_v4().to_string();
        let ttl = ttl_secs.unwrap_or(self.default_ttl_secs).max(1);
        let creator_pid = Some(std::process::id());
        let creator_ancestors =
            crate::anti_self_approval::collect_creator_agent_ancestors(std::process::id());
        let (card, persisted) = {
            let _gate = self.acquire_disk_gate().ok();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let reload_ok = self.reload_from_disk_locked(&mut st).is_ok();
            let effective_passkey = self.effective_requires_passkey_locked(requires_passkey, &st);
            let passkey_challenge_id = if effective_passkey {
                Some(
                    self.issue_passkey_challenge_locked(
                        &mut st,
                        Some(card_id.clone()),
                        None,
                        Some(ttl),
                        now_ms,
                    )
                    .challenge_id,
                )
            } else {
                None
            };
            let card = ApprovalCard {
                card_id: card_id.clone(),
                binding,
                binding_digest,
                summary: summary.into(),
                created_at_ms: now_ms,
                expires_at_ms: now_ms.saturating_add(ttl * 1000),
                status: ApprovalCardStatus::Pending,
                decision: None,
                decided_by: None,
                decided_at_ms: None,
                requires_passkey: effective_passkey,
                passkey_verified: false,
                passkey_challenge_id,
                creator_pid,
                creator_ancestors,
            };
            if reload_ok {
                st.cards.insert(card_id, card.clone());
                let ok = self.persist_to_disk_locked(&st).is_ok();
                (card, ok)
            } else {
                (card, false)
            }
        };
        if persisted {
            self.dispatch_push_for_new_card(&card);
        }
        card
    }

    /// Test-only helper allowing in-process integration tests to simulate an approval card
    /// created by a separate agent process.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn set_card_creator_for_test(
        &self,
        card_id: &str,
        creator_pid: Option<u32>,
        creator_ancestors: Vec<u32>,
    ) {
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return;
        }
        if let Some(card) = st.cards.get_mut(card_id) {
            card.creator_pid = creator_pid;
            card.creator_ancestors = creator_ancestors;
            let _ = self.persist_to_disk_locked(&st);
        }
    }

    /// Isolated operator-side decision entry point.
    ///
    /// Security boundary: this method MUST only be invoked by the human gateway/UI/CLI
    /// after verifying anti-self-approval guards and MUST NEVER be exposed to agent tools.
    pub fn decide(
        &self,
        card_id: &str,
        decision: ApprovalDecisionKind,
        decided_by: impl Into<String>,
        passkey_assertion: Option<&PasskeyAssertion>,
    ) -> CoreResult<ApprovalCard> {
        self.decide_at(
            card_id,
            decision,
            decided_by,
            passkey_assertion,
            now_epoch_ms(),
        )
    }

    pub fn decide_at(
        &self,
        card_id: &str,
        decision: ApprovalDecisionKind,
        decided_by: impl Into<String>,
        passkey_assertion: Option<&PasskeyAssertion>,
        now_ms: u64,
    ) -> CoreResult<ApprovalCard> {
        if self.external_socket.is_some() {
            return Err(CoreError::coded(
                "EXTERNAL_BROKER_OPERATOR_FORBIDDEN",
                "Cannot decide approval cards on a detached agent-socket broker; unset AGENT_IPHONE_APPROVAL_BROKER_SOCKET or run on the operator broker host.",
            ));
        }
        // Pre-check passkey requirement before mutating card state
        let required_challenge_id = {
            let _gate = self.acquire_disk_gate()?;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.reload_from_disk_locked(&mut st)?;
            let card = st.cards.get_mut(card_id).ok_or_else(|| {
                CoreError::coded(
                    "APPROVAL_NOT_FOUND",
                    format!("Approval card {card_id:?} does not exist."),
                )
            })?;
            if card.status == ApprovalCardStatus::Pending && card.is_expired_at(now_ms) {
                card.status = ApprovalCardStatus::Expired;
                card.decision = Some(ApprovalDecisionKind::Deny);
                card.decided_by = Some("ttl_auto_deny".into());
                card.decided_at_ms = Some(now_ms);
                self.persist_to_disk_locked(&st)?;
                return Err(CoreError::coded(
                    "APPROVAL_EXPIRED",
                    format!("Approval card {card_id:?} expired and auto-denied (fail-closed)."),
                ));
            }
            if card.status != ApprovalCardStatus::Pending {
                return Err(CoreError::coded(
                    "APPROVAL_ALREADY_DECIDED",
                    format!(
                        "Approval card {card_id:?} is already in terminal/decided state {:?}.",
                        card.status
                    ),
                ));
            }
            if card.requires_passkey && decision.is_allow() {
                let ch_id = card.passkey_challenge_id.clone().ok_or_else(|| {
                    CoreError::coded(
                        "PASSKEY_REQUIRED",
                        format!(
                            "Approval card {card_id:?} requires WebAuthn ES256 passkey verification, but no valid challenge is bound (fail-closed)."
                        ),
                    )
                })?;
                Some(ch_id)
            } else {
                None
            }
        };

        let mut passkey_verified = false;
        let mut verified_challenge_id: Option<String> = None;
        if let Some(expected_challenge_id) = required_challenge_id {
            let assertion = passkey_assertion.ok_or_else(|| {
                CoreError::coded(
                    "PASSKEY_REQUIRED",
                    format!(
                        "Approval card {card_id:?} requires WebAuthn ES256 passkey verification."
                    ),
                )
            })?;
            if assertion.challenge_id != expected_challenge_id {
                return Err(CoreError::coded(
                    "PASSKEY_CHALLENGE_MISMATCH",
                    "Passkey assertion challenge_id does not match approval card challenge.",
                ));
            }
            self.verify_passkey_assertion_at(assertion, now_ms)?;
            passkey_verified = true;
            verified_challenge_id = Some(assertion.challenge_id.clone());
        } else if let Some(assertion) = passkey_assertion {
            // Even when `card.requires_passkey == false` (e.g., remote approval or optional
            // passkey-verified approval), ALWAYS cryptographically verify any submitted assertion
            // and enforce card binding if the challenge was issued for a specific card.
            if let Some(ch) = self.get_passkey_challenge(&assertion.challenge_id)
                && let Some(bound_card_id) = ch.card_id
                && bound_card_id != card_id
            {
                return Err(CoreError::coded(
                    "PASSKEY_CHALLENGE_MISMATCH",
                    "Passkey assertion challenge_id is bound to a different approval card.",
                ));
            }
            self.verify_passkey_assertion_at(assertion, now_ms)?;
            passkey_verified = true;
            verified_challenge_id = Some(assertion.challenge_id.clone());
        }

        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let card = st.cards.get_mut(card_id).ok_or_else(|| {
            CoreError::coded(
                "APPROVAL_NOT_FOUND",
                format!("Approval card {card_id:?} does not exist."),
            )
        })?;
        if card.status != ApprovalCardStatus::Pending {
            return Err(CoreError::coded(
                "APPROVAL_ALREADY_DECIDED",
                format!("Approval card {card_id:?} is no longer pending."),
            ));
        }
        if card.is_expired_at(now_ms) {
            card.status = ApprovalCardStatus::Expired;
            card.decision = Some(ApprovalDecisionKind::Deny);
            card.decided_by = Some("ttl_auto_deny".into());
            card.decided_at_ms = Some(now_ms);
            self.persist_to_disk_locked(&st)?;
            return Err(CoreError::coded(
                "APPROVAL_EXPIRED",
                format!("Approval card {card_id:?} expired and auto-denied (fail-closed)."),
            ));
        }
        // Re-check passkey requirement AND active challenge binding inside the commit lock scope
        // so a concurrent in-place passkey upgrade between pre-check and commit cannot bypass
        // card-bound WebAuthn verification.
        if card.requires_passkey && decision.is_allow() {
            let challenge_matches = card
                .passkey_challenge_id
                .as_deref()
                .is_some_and(|want| verified_challenge_id.as_deref() == Some(want));
            if !passkey_verified || !challenge_matches {
                return Err(CoreError::coded(
                    "PASSKEY_REQUIRED",
                    format!(
                        "Approval card {card_id:?} requires WebAuthn ES256 passkey verification bound to its active challenge before commit (fail-closed)."
                    ),
                ));
            }
        }

        card.status = ApprovalCardStatus::Decided;
        card.decision = Some(decision);
        card.decided_by = Some(decided_by.into());
        card.decided_at_ms = Some(now_ms);
        card.passkey_verified = passkey_verified;

        let updated = card.clone();
        match decision {
            ApprovalDecisionKind::AllowTask => {
                let grant = (
                    updated.binding.session_id.clone(),
                    updated.binding.device_id.clone(),
                    updated.binding.tool.clone(),
                );
                st.task_grants.insert(grant.clone());
                if passkey_verified {
                    st.passkey_verified_task_grants.insert(grant);
                }
            }
            ApprovalDecisionKind::AllowAlways => {
                let grant = (
                    updated.binding.device_id.clone(),
                    updated.binding.tool.clone(),
                );
                st.always_grants.insert(grant.clone());
                if passkey_verified {
                    st.passkey_verified_always_grants.insert(grant);
                }
            }
            _ => {}
        }
        self.persist_to_disk_locked(&st)?;
        Ok(updated)
    }

    /// Single-use consumption verifying the full cryptographic binding
    /// `(session_id, device_id, lease_id, tool, sha256_canonical_args)`.
    ///
    /// Expired pending cards automatically transition to `Expired` with `Deny`.
    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
    ) -> CoreResult<ApprovalOutcome> {
        self.consume_decision_at(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_epoch_ms(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision_at(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
    ) -> CoreResult<ApprovalOutcome> {
        self.consume_decision_at_with_policy(
            card_id, session_id, device_id, lease_id, tool, args, now_ms, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision_at_with_policy(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
        caller_require_passkey: bool,
    ) -> CoreResult<ApprovalOutcome> {
        self.consume_decision_at_with_policy_and_screen(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_ms,
            caller_require_passkey,
            None,
        )
    }

    /// Atomically verify base binding, digest integrity, TTL, passkey policy, AND screen-bound
    /// context (`B-P0-1`) under the broker's disk+mutex lock before consuming the single-use card.
    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision_at_with_policy_and_screen(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
        caller_require_passkey: bool,
        live_screen: Option<&ScreenBindingContext>,
    ) -> CoreResult<ApprovalOutcome> {
        let strict_passkey_now = caller_require_passkey
            || self.always_require_passkey.load(Ordering::Relaxed)
            || task_force_require_passkey();
        if let Some(ref sock) = self.external_socket {
            let outcome = ExternalApprovalBrokerClient::new(sock.clone())
                .consume_decision_with_policy(
                    card_id,
                    session_id,
                    device_id,
                    lease_id,
                    tool,
                    args,
                    strict_passkey_now,
                )?;
            if outcome.decision.is_allow() && strict_passkey_now && !outcome.passkey_verified {
                return Err(CoreError::with_details(
                    "PASSKEY_VERIFICATION_REQUIRED",
                    format!(
                        "Approval card {card_id:?} was decided without WebAuthn passkey verification, which is required by current policy."
                    ),
                    Some("Request a fresh passkey-required approval card and approve it with a registered Face ID / Touch ID Passkey.".into()),
                    serde_json::json!({ "card_id": card_id }),
                ));
            }
            return Ok(outcome);
        }
        let expected_binding = ApprovalBinding::new(session_id, device_id, lease_id, tool, args);
        let expected_digest = expected_binding.compute_digest();

        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let effective_strict_passkey = strict_passkey_now
            || (self.require_passkey_when_enrolled && !st.credentials.is_empty());
        let card = st.cards.get_mut(card_id).ok_or_else(|| {
            CoreError::coded(
                "APPROVAL_NOT_FOUND",
                format!("Approval card {card_id:?} does not exist."),
            )
        })?;

        let binding_ok = if card.binding.screen_context.is_some() {
            card.binding.matches_base(&expected_binding)
                && card.binding_digest == card.binding.compute_digest()
        } else {
            card.binding_digest == expected_digest && card.binding == expected_binding
        };
        if !binding_ok {
            return Err(CoreError::with_details(
                "APPROVAL_BINDING_MISMATCH",
                "Approval card cryptographic binding does not match execution context/args.",
                Some(
                    "Request a fresh approval card for the exact tool arguments and lease.".into(),
                ),
                serde_json::json!({
                    "card_id": card_id,
                    "expected_digest": expected_digest,
                    "card_digest": card.binding_digest,
                }),
            ));
        }

        if card.status == ApprovalCardStatus::Consumed {
            return Err(CoreError::coded(
                "APPROVAL_ALREADY_CONSUMED",
                format!("Approval card {card_id:?} has already been consumed (single-use)."),
            ));
        }

        if card.status == ApprovalCardStatus::Pending {
            if card.is_expired_at(now_ms) {
                card.status = ApprovalCardStatus::Expired;
                card.decision = Some(ApprovalDecisionKind::Deny);
                card.decided_by = Some("ttl_auto_deny".into());
                card.decided_at_ms = Some(now_ms);
                let out = ApprovalOutcome {
                    card_id: card.card_id.clone(),
                    decision: ApprovalDecisionKind::Deny,
                    binding_digest: card.binding_digest.clone(),
                    consumed: true,
                    auto_denied_expired: true,
                    passkey_verified: false,
                };
                self.persist_to_disk_locked(&st)?;
                return Ok(out);
            }
            return Err(CoreError::coded(
                "APPROVAL_PENDING",
                format!("Approval card {card_id:?} is still awaiting human decision."),
            ));
        }

        if card.status == ApprovalCardStatus::Expired {
            return Ok(ApprovalOutcome {
                card_id: card.card_id.clone(),
                decision: ApprovalDecisionKind::Deny,
                binding_digest: card.binding_digest.clone(),
                consumed: true,
                auto_denied_expired: true,
                passkey_verified: false,
            });
        }

        // Decided -> check expiry if decided allow was never consumed before TTL
        let decision = card.decision.unwrap_or(ApprovalDecisionKind::Deny);
        if decision.is_allow() && card.is_expired_at(now_ms) {
            card.status = ApprovalCardStatus::Expired;
            card.decision = Some(ApprovalDecisionKind::Deny);
            let out = ApprovalOutcome {
                card_id: card.card_id.clone(),
                decision: ApprovalDecisionKind::Deny,
                binding_digest: card.binding_digest.clone(),
                consumed: true,
                auto_denied_expired: true,
                passkey_verified: false,
            };
            self.persist_to_disk_locked(&st)?;
            return Ok(out);
        }

        // B2/M2: Never allow a card that was NOT cryptographically verified with a WebAuthn
        // passkey assertion to satisfy a caller/broker enforcing passkeys (`--require-passkey`,
        // task-local daemon IPC propagation, external broker RPC `require_passkey`, or enrolled passkey).
        if decision.is_allow() && effective_strict_passkey && !card.passkey_verified {
            return Err(CoreError::with_details(
                "PASSKEY_VERIFICATION_REQUIRED",
                format!(
                    "Approval card {card_id:?} was decided without WebAuthn passkey verification, which is required by current policy."
                ),
                Some("Request a fresh passkey-required approval card and approve it with a registered Face ID / Touch ID Passkey.".into()),
                serde_json::json!({ "card_id": card_id }),
            ));
        }

        // B-P0-1: Atomically verify live screen context against bound screen context BEFORE
        // consuming the approval card and executing the approved action (anti-TOCTOU/tapjacking).
        if decision.is_allow()
            && let Some(ref bound_ctx) = card.binding.screen_context
        {
            let Some(live_ctx) = live_screen else {
                return Err(CoreError::with_details(
                    "APPROVAL_CONTEXT_DRIFT",
                    format!(
                        "Screen-bound approval card {card_id:?} requires live screen context for verification (fail-closed)."
                    ),
                    Some("Re-observe the screen and retry with a live screen snapshot.".into()),
                    serde_json::json!({ "card_id": card_id, "drift_field": "screen_context_missing" }),
                ));
            };
            verify_screen_binding_with_ttl(bound_ctx, live_ctx, card.created_at_ms, now_ms)?;
        }

        card.status = ApprovalCardStatus::Consumed;
        let out = ApprovalOutcome {
            card_id: card.card_id.clone(),
            decision,
            binding_digest: card.binding_digest.clone(),
            consumed: true,
            auto_denied_expired: false,
            passkey_verified: card.passkey_verified,
        };
        self.persist_to_disk_locked(&st)?;
        Ok(out)
    }

    /// Enforce single-use approval with live screen-context verification (`B-P0-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval_with_screen_context(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        live_screen: Option<&ScreenBindingContext>,
    ) -> CoreResult<ApprovalOutcome> {
        self.enforce_approval_at_with_policy_and_screen(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_epoch_ms(),
            false,
            live_screen,
        )
    }

    /// Enforce single-use approval: consumes the card and returns `Err` unless the human
    /// explicitly approved (`AllowOnce`, `AllowTask`, or `AllowAlways`).
    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
    ) -> CoreResult<ApprovalOutcome> {
        self.enforce_approval_at_with_policy(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_epoch_ms(),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval_at(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
    ) -> CoreResult<ApprovalOutcome> {
        self.enforce_approval_at_with_policy(
            card_id, session_id, device_id, lease_id, tool, args, now_ms, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval_at_with_policy(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
        caller_require_passkey: bool,
    ) -> CoreResult<ApprovalOutcome> {
        self.enforce_approval_at_with_policy_and_screen(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_ms,
            caller_require_passkey,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval_at_with_policy_and_screen(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        now_ms: u64,
        caller_require_passkey: bool,
        live_screen: Option<&ScreenBindingContext>,
    ) -> CoreResult<ApprovalOutcome> {
        let strict_passkey_now = caller_require_passkey
            || self.always_require_passkey.load(Ordering::Relaxed)
            || task_force_require_passkey();
        if let Some(ref sock) = self.external_socket {
            let outcome = ExternalApprovalBrokerClient::new(sock.clone())
                .enforce_approval_with_policy(
                    card_id,
                    session_id,
                    device_id,
                    lease_id,
                    tool,
                    args,
                    strict_passkey_now,
                )?;
            if outcome.decision.is_allow() && strict_passkey_now && !outcome.passkey_verified {
                return Err(CoreError::with_details(
                    "PASSKEY_VERIFICATION_REQUIRED",
                    format!(
                        "Approval card {card_id:?} was decided without WebAuthn passkey verification, which is required by current policy."
                    ),
                    Some("Request a fresh passkey-required approval card and approve it with a registered Face ID / Touch ID Passkey.".into()),
                    serde_json::json!({ "card_id": card_id }),
                ));
            }
            return Ok(outcome);
        }
        let outcome = self.consume_decision_at_with_policy_and_screen(
            card_id,
            session_id,
            device_id,
            lease_id,
            tool,
            args,
            now_ms,
            caller_require_passkey,
            live_screen,
        )?;
        match outcome.decision {
            ApprovalDecisionKind::AllowOnce
            | ApprovalDecisionKind::AllowTask
            | ApprovalDecisionKind::AllowAlways => Ok(outcome),
            ApprovalDecisionKind::Deny => {
                let code = if outcome.auto_denied_expired {
                    "APPROVAL_EXPIRED"
                } else {
                    "APPROVAL_DENIED"
                };
                Err(CoreError::with_details(
                    code,
                    if outcome.auto_denied_expired {
                        format!("Approval card {card_id:?} expired and failed closed (Deny).")
                    } else {
                        format!("Human operator denied approval card {card_id:?}.")
                    },
                    None,
                    serde_json::json!({ "outcome": outcome }),
                ))
            }
            ApprovalDecisionKind::TakeOver => Err(CoreError::with_details(
                "APPROVAL_TAKEOVER",
                format!("Human operator selected TakeOver on approval card {card_id:?}."),
                Some("Pause automation and wait for human handback + fresh observe.".into()),
                serde_json::json!({ "outcome": outcome }),
            )),
        }
    }

    /// List all currently pending (non-expired) approval cards, surfacing store integrity errors.
    pub fn list_pending_checked(&self) -> CoreResult<Vec<ApprovalCard>> {
        self.list_pending_checked_at(now_epoch_ms())
    }

    pub fn list_pending_checked_at(&self, now_ms: u64) -> CoreResult<Vec<ApprovalCard>> {
        if let Some(ref sock) = self.external_socket {
            return ExternalApprovalBrokerClient::new(sock.clone()).list_cards();
        }
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let mut dirty = false;
        let mut pending = Vec::new();
        for card in st.cards.values_mut() {
            if card.status == ApprovalCardStatus::Pending {
                if card.is_expired_at(now_ms) {
                    card.status = ApprovalCardStatus::Expired;
                    card.decision = Some(ApprovalDecisionKind::Deny);
                    card.decided_by = Some("ttl_auto_deny".into());
                    card.decided_at_ms = Some(now_ms);
                    dirty = true;
                } else {
                    pending.push(card.clone());
                }
            }
        }
        if dirty {
            self.persist_to_disk_locked(&st)?;
        }
        pending.sort_by_key(|c| c.created_at_ms);
        Ok(pending)
    }

    /// List all currently pending (non-expired) approval cards, sweeping expired ones to `Deny`.
    pub fn list_pending(&self) -> Vec<ApprovalCard> {
        self.list_pending_at(now_epoch_ms())
    }

    pub fn list_pending_at(&self, now_ms: u64) -> Vec<ApprovalCard> {
        self.list_pending_checked_at(now_ms).unwrap_or_default()
    }

    /// Inspect a card by ID, surfacing store integrity errors.
    pub fn get_card_checked(&self, card_id: &str) -> CoreResult<Option<ApprovalCard>> {
        self.get_card_checked_at(card_id, now_epoch_ms())
    }

    pub fn get_card_checked_at(
        &self,
        card_id: &str,
        now_ms: u64,
    ) -> CoreResult<Option<ApprovalCard>> {
        if let Some(ref sock) = self.external_socket {
            return ExternalApprovalBrokerClient::new(sock.clone()).get_card(card_id);
        }
        let _gate = self.acquire_disk_gate()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.reload_from_disk_locked(&mut st)?;
        let Some(card) = st.cards.get_mut(card_id) else {
            return Ok(None);
        };
        let mut dirty = false;
        if card.status == ApprovalCardStatus::Pending && card.is_expired_at(now_ms) {
            card.status = ApprovalCardStatus::Expired;
            card.decision = Some(ApprovalDecisionKind::Deny);
            card.decided_by = Some("ttl_auto_deny".into());
            card.decided_at_ms = Some(now_ms);
            dirty = true;
        }
        let cloned = card.clone();
        if dirty {
            self.persist_to_disk_locked(&st)?;
        }
        Ok(Some(cloned))
    }

    /// Inspect a card by ID (sweeping expiry if needed).
    pub fn get_card(&self, card_id: &str) -> Option<ApprovalCard> {
        self.get_card_at(card_id, now_epoch_ms())
    }

    pub fn get_card_at(&self, card_id: &str, now_ms: u64) -> Option<ApprovalCard> {
        self.get_card_checked_at(card_id, now_ms).ok().flatten()
    }

    /// Revoke `AllowTask` grants (for a session or all) and optionally `AllowAlways` grants.
    pub fn revoke_grants(&self, session_id: Option<&str>, include_always: bool) {
        let _gate = self.acquire_disk_gate().ok();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.reload_from_disk_locked(&mut st).is_err() {
            return;
        }
        if let Some(sid) = session_id {
            st.task_grants.retain(|(s, _, _)| s != sid);
            st.passkey_verified_task_grants.retain(|(s, _, _)| s != sid);
        } else {
            st.task_grants.clear();
            st.passkey_verified_task_grants.clear();
        }
        if include_always {
            st.always_grants.clear();
            st.passkey_verified_always_grants.clear();
        }
        let _ = self.persist_to_disk_locked(&st);
    }
}

// ---------------------------------------------------------------------------
// Out-of-process separate-UID Agent-Facing Approval Broker Socket (`C5.7`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BrokerSocketRequest {
    #[serde(default = "default_rpc_id")]
    id: u64,
    method: String,
    #[serde(default)]
    params: Value,
}

fn default_rpc_id() -> u64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BrokerSocketResponse {
    id: u64,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BrokerTransportEndpoint {
    #[cfg(unix)]
    Unix(PathBuf),
    LoopbackTcp(SocketAddr),
}

fn parse_broker_endpoint(endpoint: &Path) -> CoreResult<BrokerTransportEndpoint> {
    let raw = endpoint.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded(
            "INVALID_BROKER_ENDPOINT",
            "Approval broker socket endpoint must be non-empty.",
        ));
    }
    if let Some(addr_str) = trimmed.strip_prefix("tcp://") {
        let addr: SocketAddr = addr_str.parse().map_err(|e| {
            CoreError::coded(
                "INVALID_BROKER_ENDPOINT",
                format!("Invalid TCP approval broker address {addr_str:?}: {e}"),
            )
        })?;
        if !addr.ip().is_loopback() {
            return Err(CoreError::coded(
                "INVALID_BROKER_ENDPOINT",
                format!(
                    "Refusing non-loopback approval broker TCP endpoint {addr}; only 127.0.0.1 / ::1 is allowed."
                ),
            ));
        }
        return Ok(BrokerTransportEndpoint::LoopbackTcp(addr));
    }
    if let Ok(addr) = trimmed.parse::<SocketAddr>() {
        if !addr.ip().is_loopback() {
            return Err(CoreError::coded(
                "INVALID_BROKER_ENDPOINT",
                format!(
                    "Refusing non-loopback approval broker TCP endpoint {addr}; only 127.0.0.1 / ::1 is allowed."
                ),
            ));
        }
        return Ok(BrokerTransportEndpoint::LoopbackTcp(addr));
    }
    #[cfg(unix)]
    {
        Ok(BrokerTransportEndpoint::Unix(PathBuf::from(trimmed)))
    }
    #[cfg(not(unix))]
    {
        Err(CoreError::coded(
            "INVALID_BROKER_ENDPOINT",
            format!(
                "Non-Unix platforms require a loopback TCP approval broker endpoint (tcp://127.0.0.1:<port>), got {trimmed:?}."
            ),
        ))
    }
}

/// Dispatch a single read/request-only RPC against `broker`.
///
/// Security invariant (`C5.7`): ONLY `"check_or_request"`, `"find_or_request"`, `"get_card"`,
/// and `"list_cards"` are permitted. Operator-privileged mutations (`"decide"`,
/// `"register_passkey"`, `"revoke_passkey"`, `"reset_store"`, `"migrate"`, or anything else)
/// are physically refused with `BROKER_METHOD_FORBIDDEN_ON_AGENT_SOCKET`.
fn dispatch_agent_broker_rpc(
    broker: &ApprovalBroker,
    method: &str,
    params: &Value,
) -> CoreResult<Value> {
    match method {
        "check_or_request" => {
            let session_id = params
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let device_id = params
                .get("device_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let lease_id = params
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let tool = params
                .get("tool")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "check_or_request requires 'tool'")
                })?;
            let args = params
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let summary = params
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or(tool);
            let ttl_secs = params.get("ttl_secs").and_then(Value::as_u64);
            let requires_passkey = params
                .get("requires_passkey")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let check_only = params
                .get("check_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if let Some((decision, passkey_verified)) =
                broker.check_preapproved_with_provenance(session_id, device_id, tool, requires_passkey)
            {
                return Ok(serde_json::json!({
                    "preapproved": true,
                    "decision": decision,
                    "passkey_verified": passkey_verified,
                }));
            }
            if check_only {
                return Ok(serde_json::json!({
                    "preapproved": false,
                }));
            }
            if let Some(card_id) = params
                .get("approval_card_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let outcome = broker.enforce_approval_at_with_policy(
                    card_id,
                    session_id,
                    device_id,
                    lease_id,
                    tool,
                    &args,
                    now_epoch_ms(),
                    requires_passkey,
                )?;
                return Ok(serde_json::json!({
                    "preapproved": false,
                    "approved": true,
                    "outcome": outcome,
                }));
            }
            let card = broker.find_or_request_approval_checked(
                session_id,
                device_id,
                lease_id,
                tool,
                &args,
                summary,
                ttl_secs,
                requires_passkey,
            )?;
            Ok(serde_json::json!({
                "preapproved": false,
                "approved": false,
                "card": card,
            }))
        }
        "find_or_request" => {
            let session_id = params
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let device_id = params
                .get("device_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let lease_id = params
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let tool = params
                .get("tool")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "find_or_request requires 'tool'")
                })?;
            let args = params
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let summary = params
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or(tool);
            let ttl_secs = params.get("ttl_secs").and_then(Value::as_u64);
            let requires_passkey = params
                .get("requires_passkey")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let card = broker.find_or_request_approval_checked(
                session_id,
                device_id,
                lease_id,
                tool,
                &args,
                summary,
                ttl_secs,
                requires_passkey,
            )?;
            Ok(serde_json::to_value(card)?)
        }
        "get_card" => {
            let card_id = params
                .get("card_id")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "get_card requires 'card_id'")
                })?;
            let card = broker.get_card_checked(card_id)?;
            Ok(serde_json::to_value(card)?)
        }
        "list_cards" => {
            let cards = broker.list_pending_checked()?;
            Ok(serde_json::to_value(cards)?)
        }
        "consume_decision" => {
            let card_id = params
                .get("card_id")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "consume_decision requires 'card_id'")
                })?;
            let session_id = params
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let device_id = params
                .get("device_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let lease_id = params
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let tool = params
                .get("tool")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "consume_decision requires 'tool'")
                })?;
            let args = params
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let require_passkey = params
                .get("require_passkey")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let outcome = broker.consume_decision_at_with_policy(
                card_id,
                session_id,
                device_id,
                lease_id,
                tool,
                &args,
                now_epoch_ms(),
                require_passkey,
            )?;
            Ok(serde_json::to_value(outcome)?)
        }
        "enforce_approval" => {
            let card_id = params
                .get("card_id")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "enforce_approval requires 'card_id'")
                })?;
            let session_id = params
                .get("session_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let device_id = params
                .get("device_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let lease_id = params
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("none");
            let tool = params
                .get("tool")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CoreError::coded("INVALID_PARAMS", "enforce_approval requires 'tool'")
                })?;
            let args = params
                .get("args")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let require_passkey = params
                .get("require_passkey")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let outcome = broker.enforce_approval_at_with_policy(
                card_id,
                session_id,
                device_id,
                lease_id,
                tool,
                &args,
                now_epoch_ms(),
                require_passkey,
            )?;
            Ok(serde_json::to_value(outcome)?)
        }
        forbidden => Err(CoreError::with_details(
            "BROKER_METHOD_FORBIDDEN_ON_AGENT_SOCKET",
            format!(
                "Method {forbidden:?} is physically forbidden on the agent-facing approval broker socket (allowed: check_or_request, find_or_request, consume_decision, enforce_approval, get_card, list_cards)."
            ),
            Some("Run operator-privileged approval mutations under the operator UID directly or via the WebAuthn operator UI.".into()),
            serde_json::json!({ "method": forbidden }),
        )),
    }
}

/// Hard cap on a single newline-delimited JSON-RPC frame accepted by [`ExternalApprovalBrokerServer`].
const MAX_BROKER_RPC_LINE_BYTES: u64 = 64 * 1024;
/// Maximum concurrent client handler threads spawned by [`ExternalApprovalBrokerServer`].
const MAX_CONCURRENT_BROKER_CONNECTIONS: usize = 16;
/// Hard wall-clock deadline for receiving a complete RPC line from a client socket.
const MAX_BROKER_RPC_READ_DEADLINE: Duration = Duration::from_secs(5);

struct BrokerConnGuard(Arc<AtomicUsize>);

impl Drop for BrokerConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

trait BrokerSocketStream: std::io::Read + std::io::Write {
    fn set_read_timeout_opt(&self, dur: Option<Duration>) -> std::io::Result<()>;
}

impl BrokerSocketStream for TcpStream {
    fn set_read_timeout_opt(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(dur)
    }
}

#[cfg(unix)]
impl BrokerSocketStream for std::os::unix::net::UnixStream {
    fn set_read_timeout_opt(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(dur)
    }
}

fn handle_broker_socket_stream<S: BrokerSocketStream>(mut stream: S, broker: &ApprovalBroker) {
    let deadline = std::time::Instant::now() + MAX_BROKER_RPC_READ_DEADLINE;
    let mut line_bytes = Vec::with_capacity(512);
    let mut buf = [0u8; 1024];
    loop {
        let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
            return;
        };
        if remaining.is_zero() {
            return;
        }
        if stream.set_read_timeout_opt(Some(remaining)).is_err() {
            return;
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(nl_pos) = buf[..n].iter().position(|&b| b == b'\n') {
                    line_bytes.extend_from_slice(&buf[..=nl_pos]);
                    break;
                }
                line_bytes.extend_from_slice(&buf[..n]);
                if line_bytes.len() as u64 > MAX_BROKER_RPC_LINE_BYTES {
                    break;
                }
            }
            Err(_) => return,
        }
    }
    if line_bytes.is_empty() || std::time::Instant::now() > deadline {
        return;
    }
    let resp = if line_bytes.len() as u64 > MAX_BROKER_RPC_LINE_BYTES {
        BrokerSocketResponse {
            id: 0,
            ok: false,
            result: None,
            error: Some("BROKER_REQUEST_TOO_LARGE".to_string()),
            message: Some(format!(
                "Broker socket request exceeded {MAX_BROKER_RPC_LINE_BYTES} byte limit."
            )),
        }
    } else {
        match std::str::from_utf8(&line_bytes)
            .ok()
            .and_then(|s| serde_json::from_str::<BrokerSocketRequest>(s).ok())
        {
            Some(req) => match dispatch_agent_broker_rpc(broker, &req.method, &req.params) {
                Ok(val) => BrokerSocketResponse {
                    id: req.id,
                    ok: true,
                    result: Some(val),
                    error: None,
                    message: None,
                },
                Err(err) => BrokerSocketResponse {
                    id: req.id,
                    ok: false,
                    result: None,
                    error: Some(err.code().to_string()),
                    message: Some(err.to_string()),
                },
            },
            None => BrokerSocketResponse {
                id: 0,
                ok: false,
                result: None,
                error: Some("INVALID_JSON_RPC".to_string()),
                message: Some("Malformed broker socket request JSON.".to_string()),
            },
        }
    };
    if let Ok(mut out) = serde_json::to_string(&resp) {
        out.push('\n');
        let _ = stream.write_all(out.as_bytes());
        let _ = stream.flush();
    }
}

/// Running handle for a background [`ExternalApprovalBrokerServer`].
pub struct ExternalApprovalBrokerHandle {
    endpoint: PathBuf,
    shutdown: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
    #[cfg(unix)]
    cleanup_uds: Option<(PathBuf, u64, u64)>,
    #[cfg(not(unix))]
    cleanup_uds: Option<PathBuf>,
}

impl ExternalApprovalBrokerHandle {
    /// Bound endpoint path (`<unix_socket_path>` or `tcp://127.0.0.1:<port>`).
    pub fn endpoint(&self) -> &Path {
        &self.endpoint
    }

    /// Signal the server thread to stop and wait for clean exit.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        if let Some((ref uds, bound_dev, bound_ino)) = self.cleanup_uds {
            use std::os::unix::fs::MetadataExt;
            // Only unlink the socket path if its (dev, ino) still matches the socket we
            // bound so shutting down an older listener never unlinks a replacement listener!
            if let Ok(meta) = std::fs::symlink_metadata(uds)
                && meta.dev() == bound_dev
                && meta.ino() == bound_ino
            {
                let _ = std::fs::remove_file(uds);
            }
        }
        #[cfg(not(unix))]
        if let Some(ref uds) = self.cleanup_uds {
            let _ = std::fs::remove_file(uds);
        }
    }
}

impl Drop for ExternalApprovalBrokerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Default POSIX permissions for the out-of-process Unix domain approval broker socket (`0600`).
pub const DEFAULT_BROKER_SOCKET_MODE: u32 = 0o600;

/// Separate-UID, read/request-only out-of-process Approval Broker server (`C5.7`).
///
/// Operators run this server under a dedicated OS UID that owns `0600` `approvals.json`
/// and `.approvals.hmac.key`; untrusted agent processes connect over the socket and can
/// ONLY call `"check_or_request"`, `"find_or_request"`, `"get_card"`, and `"list_cards"`.
///
/// By default the Unix domain socket is created with mode `0600` (owner-only). Operators
/// running cross-UID same-group deployments can opt into `0660` via [`Self::with_socket_mode`]
/// and restrict connecting peer UIDs via kernel `SO_PEERCRED`/`LOCAL_PEERCRED` using
/// [`Self::with_allowed_peer_uids`].
#[derive(Debug, Clone)]
pub struct ExternalApprovalBrokerServer {
    broker: Arc<ApprovalBroker>,
    endpoint: PathBuf,
    socket_mode: u32,
    allowed_peer_uids: Option<BTreeSet<u32>>,
}

impl ExternalApprovalBrokerServer {
    pub fn new(broker: Arc<ApprovalBroker>, endpoint: PathBuf) -> Self {
        Self {
            broker,
            endpoint,
            socket_mode: DEFAULT_BROKER_SOCKET_MODE,
            allowed_peer_uids: None,
        }
    }

    /// Set the POSIX permission mode applied to the Unix domain socket on bind
    /// (default: `0o600`; opt-in `0o660` for dedicated same-group multi-UID deployments).
    pub fn with_socket_mode(mut self, mode: u32) -> Self {
        self.socket_mode = mode & 0o777;
        self
    }

    /// Restrict Unix domain socket connections to the specified OS peer UIDs, enforced via
    /// unforgeable kernel credentials (`SO_PEERCRED` / `LOCAL_PEERCRED`). Fails closed if
    /// peer credentials cannot be read or the connecting UID is not in `uids`.
    pub fn with_allowed_peer_uids(mut self, uids: BTreeSet<u32>) -> Self {
        self.allowed_peer_uids = Some(uids);
        self
    }

    pub fn endpoint(&self) -> &Path {
        &self.endpoint
    }

    pub fn socket_mode(&self) -> u32 {
        self.socket_mode
    }

    pub fn allowed_peer_uids(&self) -> Option<&BTreeSet<u32>> {
        self.allowed_peer_uids.as_ref()
    }

    #[cfg(unix)]
    fn resolve_effective_unix_allowed_uids(
        configured: Option<BTreeSet<u32>>,
    ) -> CoreResult<BTreeSet<u32>> {
        if let Some(uids) = configured {
            return Ok(uids);
        }
        let current_euid = crate::anti_self_approval::read_current_effective_uid().ok_or_else(
            || {
                CoreError::coded(
                    "BROKER_PEER_UID_UNAVAILABLE",
                    "Cannot determine current effective UID to enforce Unix socket peer-credential allowlist; pass explicit `with_allowed_peer_uids(...)`.",
                )
            },
        )?;
        Ok(BTreeSet::from([current_euid]))
    }

    /// Bind and spawn the server on a background OS thread (supports Unix domain socket
    /// on Unix and loopback `127.0.0.1` TCP on all platforms).
    pub fn spawn(self) -> CoreResult<ExternalApprovalBrokerHandle> {
        let parsed = parse_broker_endpoint(&self.endpoint)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let broker = Arc::clone(&self.broker);
        let socket_mode = self.socket_mode;
        let allowed_peer_uids = self.allowed_peer_uids;

        match parsed {
            #[cfg(unix)]
            BrokerTransportEndpoint::Unix(sock_path) => {
                // Enforce SO_PEERCRED / LOCAL_PEERCRED unconditionally on Unix:
                // when `allowed_peer_uids` is `None`, default to `[current_euid]` so
                // `--socket-mode 0660` never fails open to the whole group AND any
                // bind()->chmod() race connection from another UID is rejected fail-closed.
                let effective_allowed_uids =
                    Self::resolve_effective_unix_allowed_uids(allowed_peer_uids)?;
                if let Some(parent) = sock_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                if sock_path.exists() {
                    let _ = std::fs::remove_file(&sock_path);
                }
                let listener = std::os::unix::net::UnixListener::bind(&sock_path)?;
                let (bound_dev, bound_ino) = {
                    use std::os::unix::fs::{MetadataExt, PermissionsExt};
                    std::fs::set_permissions(
                        &sock_path,
                        std::fs::Permissions::from_mode(socket_mode),
                    )?;
                    let meta = std::fs::symlink_metadata(&sock_path)?;
                    (meta.dev(), meta.ino())
                };
                listener.set_nonblocking(true)?;
                let peer_cred_rt = tokio::runtime::Builder::new_current_thread()
                    .enable_io()
                    .build()?;
                let cleanup = (sock_path.clone(), bound_dev, bound_ino);
                let ep = sock_path.clone();
                let active_conns = Arc::new(AtomicUsize::new(0));
                let join = std::thread::Builder::new()
                    .name("agent-iphone-approval-broker-uds".into())
                    .spawn(move || {
                        while !shutdown_bg.load(Ordering::SeqCst) {
                            match listener.accept() {
                                Ok((stream, _)) => {
                                    let cred_check: std::io::Result<(
                                        std::os::unix::net::UnixStream,
                                        u32,
                                    )> = (|| {
                                        stream.set_nonblocking(true)?;
                                        let _enter = peer_cred_rt.enter();
                                        let tok = tokio::net::UnixStream::from_std(stream)?;
                                        let uid = tok.peer_cred()?.uid();
                                        let std_stream = tok.into_std()?;
                                        Ok((std_stream, uid))
                                    })();
                                    let stream = match cred_check {
                                        Ok((std_stream, peer_uid))
                                            if effective_allowed_uids.contains(&peer_uid) =>
                                        {
                                            std_stream
                                        }
                                        Ok((mut std_stream, peer_uid)) => {
                                            tracing::warn!(
                                                peer_uid,
                                                "Rejected unauthorized Unix socket peer UID on ExternalApprovalBrokerServer"
                                            );
                                            let _ = std_stream.set_nonblocking(false);
                                            let _ = std_stream.set_write_timeout(Some(
                                                Duration::from_secs(1),
                                            ));
                                            let resp = BrokerSocketResponse {
                                                id: 0,
                                                ok: false,
                                                result: None,
                                                error: Some(
                                                    "BROKER_PEER_UID_FORBIDDEN".to_string(),
                                                ),
                                                message: Some(format!(
                                                    "Peer UID {peer_uid} is not permitted to access this approval broker socket."
                                                )),
                                            };
                                            if let Ok(mut out) = serde_json::to_string(&resp) {
                                                out.push('\n');
                                                let _ = std_stream.write_all(out.as_bytes());
                                                let _ = std_stream.flush();
                                            }
                                            continue;
                                        }
                                        Err(err) => {
                                            // Fail closed if SO_PEERCRED / LOCAL_PEERCRED cannot be read.
                                            tracing::warn!(
                                                error = %err,
                                                "Rejected Unix socket connection: failed to read kernel peer credentials"
                                            );
                                            continue;
                                        }
                                    };
                                    let _ = stream.set_nonblocking(false);
                                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                                    if active_conns.fetch_add(1, Ordering::SeqCst)
                                        < MAX_CONCURRENT_BROKER_CONNECTIONS
                                    {
                                        let broker_c = Arc::clone(&broker);
                                        let guard = BrokerConnGuard(Arc::clone(&active_conns));
                                        let _ = std::thread::Builder::new()
                                            .name("agent-iphone-broker-uds-conn".into())
                                            .spawn(move || {
                                                let _guard = guard;
                                                handle_broker_socket_stream(stream, &broker_c);
                                            });
                                    } else {
                                        active_conns.fetch_sub(1, Ordering::SeqCst);
                                    }
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                    std::thread::sleep(Duration::from_millis(10));
                                }
                                Err(_) => break,
                            }
                        }
                    })?;
                Ok(ExternalApprovalBrokerHandle {
                    endpoint: ep,
                    shutdown,
                    join: Some(join),
                    cleanup_uds: Some(cleanup),
                })
            }
            BrokerTransportEndpoint::LoopbackTcp(addr) => {
                if allowed_peer_uids.is_some() || socket_mode != DEFAULT_BROKER_SOCKET_MODE {
                    return Err(CoreError::coded(
                        "BROKER_TCP_PEER_UID_UNSUPPORTED",
                        "Loopback TCP approval broker endpoints do not support Unix socket permissions or kernel peer-UID allowlists; use a Unix domain socket path instead.",
                    ));
                }
                let listener = TcpListener::bind(addr)?;
                let bound_addr = listener.local_addr()?;
                let loopback = SocketAddr::new(
                    match bound_addr.ip() {
                        IpAddr::V4(_) => IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
                        IpAddr::V6(_) => IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
                    },
                    bound_addr.port(),
                );
                listener.set_nonblocking(true)?;
                let ep = PathBuf::from(format!("tcp://{loopback}"));
                let active_conns = Arc::new(AtomicUsize::new(0));
                let join = std::thread::Builder::new()
                    .name("agent-iphone-approval-broker-tcp".into())
                    .spawn(move || {
                        while !shutdown_bg.load(Ordering::SeqCst) {
                            match listener.accept() {
                                Ok((stream, _)) => {
                                    let _ = stream.set_nonblocking(false);
                                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                                    if active_conns.fetch_add(1, Ordering::SeqCst)
                                        < MAX_CONCURRENT_BROKER_CONNECTIONS
                                    {
                                        let broker_c = Arc::clone(&broker);
                                        let guard = BrokerConnGuard(Arc::clone(&active_conns));
                                        let _ = std::thread::Builder::new()
                                            .name("agent-iphone-broker-tcp-conn".into())
                                            .spawn(move || {
                                                let _guard = guard;
                                                handle_broker_socket_stream(stream, &broker_c);
                                            });
                                    } else {
                                        active_conns.fetch_sub(1, Ordering::SeqCst);
                                    }
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                    std::thread::sleep(Duration::from_millis(10));
                                }
                                Err(_) => break,
                            }
                        }
                    })?;
                Ok(ExternalApprovalBrokerHandle {
                    endpoint: ep,
                    shutdown,
                    join: Some(join),
                    cleanup_uds: None,
                })
            }
        }
    }
}

/// Client speaking newline-delimited JSON RPCs to an [`ExternalApprovalBrokerServer`].
#[derive(Debug, Clone)]
pub struct ExternalApprovalBrokerClient {
    endpoint: PathBuf,
    timeout: Duration,
}

impl ExternalApprovalBrokerClient {
    pub fn new(endpoint: PathBuf) -> Self {
        Self {
            endpoint,
            timeout: Duration::from_secs(5),
        }
    }

    pub fn from_env() -> Option<Self> {
        ApprovalBroker::external_socket_from_env().map(Self::new)
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(200));
        self
    }

    /// Send a raw RPC request (used by typed helpers and security negative tests).
    pub fn call_raw(&self, method: &str, params: Value) -> CoreResult<Value> {
        let req = BrokerSocketRequest {
            id: 1,
            method: method.to_string(),
            params,
        };
        let mut wire = serde_json::to_string(&req)?;
        wire.push('\n');

        let parsed = parse_broker_endpoint(&self.endpoint)?;
        let resp_line = match parsed {
            #[cfg(unix)]
            BrokerTransportEndpoint::Unix(ref sock_path) => {
                let mut stream = std::os::unix::net::UnixStream::connect(sock_path)?;
                stream.set_read_timeout(Some(self.timeout))?;
                stream.set_write_timeout(Some(self.timeout))?;
                stream.write_all(wire.as_bytes())?;
                stream.flush()?;
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line)?;
                line
            }
            BrokerTransportEndpoint::LoopbackTcp(addr) => {
                let mut stream = TcpStream::connect_timeout(&addr, self.timeout)?;
                stream.set_read_timeout(Some(self.timeout))?;
                stream.set_write_timeout(Some(self.timeout))?;
                stream.write_all(wire.as_bytes())?;
                stream.flush()?;
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line)?;
                line
            }
        };

        if resp_line.trim().is_empty() {
            return Err(CoreError::coded(
                "BROKER_SOCKET_CLOSED",
                "External approval broker closed connection without returning a response.",
            ));
        }
        let resp: BrokerSocketResponse = serde_json::from_str(&resp_line)?;
        if resp.ok {
            Ok(resp.result.unwrap_or(Value::Null))
        } else {
            Err(CoreError::coded(
                resp.error.unwrap_or_else(|| "BROKER_RPC_ERROR".to_string()),
                resp.message
                    .unwrap_or_else(|| "External approval broker rejected request".to_string()),
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn check_or_request(
        &self,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        summary: &str,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
        check_only: bool,
    ) -> CoreResult<Value> {
        self.call_raw(
            "check_or_request",
            serde_json::json!({
                "session_id": session_id,
                "device_id": device_id,
                "lease_id": lease_id,
                "tool": tool,
                "args": args,
                "summary": summary,
                "ttl_secs": ttl_secs,
                "requires_passkey": requires_passkey,
                "check_only": check_only,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn find_or_request(
        &self,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        summary: &str,
        ttl_secs: Option<u64>,
        requires_passkey: bool,
    ) -> CoreResult<ApprovalCard> {
        let val = self.call_raw(
            "find_or_request",
            serde_json::json!({
                "session_id": session_id,
                "device_id": device_id,
                "lease_id": lease_id,
                "tool": tool,
                "args": args,
                "summary": summary,
                "ttl_secs": ttl_secs,
                "requires_passkey": requires_passkey,
            }),
        )?;
        Ok(serde_json::from_value(val)?)
    }

    pub fn get_card(&self, card_id: &str) -> CoreResult<Option<ApprovalCard>> {
        let val = self.call_raw("get_card", serde_json::json!({ "card_id": card_id }))?;
        if val.is_null() {
            Ok(None)
        } else {
            Ok(Some(serde_json::from_value(val)?))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
    ) -> CoreResult<ApprovalOutcome> {
        self.consume_decision_with_policy(
            card_id, session_id, device_id, lease_id, tool, args, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn consume_decision_with_policy(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        require_passkey: bool,
    ) -> CoreResult<ApprovalOutcome> {
        let val = self.call_raw(
            "consume_decision",
            serde_json::json!({
                "card_id": card_id,
                "session_id": session_id,
                "device_id": device_id,
                "lease_id": lease_id,
                "tool": tool,
                "args": args,
                "require_passkey": require_passkey,
            }),
        )?;
        Ok(serde_json::from_value(val)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
    ) -> CoreResult<ApprovalOutcome> {
        self.enforce_approval_with_policy(
            card_id, session_id, device_id, lease_id, tool, args, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enforce_approval_with_policy(
        &self,
        card_id: &str,
        session_id: &str,
        device_id: &str,
        lease_id: &str,
        tool: &str,
        args: &Value,
        require_passkey: bool,
    ) -> CoreResult<ApprovalOutcome> {
        let val = self.call_raw(
            "enforce_approval",
            serde_json::json!({
                "card_id": card_id,
                "session_id": session_id,
                "device_id": device_id,
                "lease_id": lease_id,
                "tool": tool,
                "args": args,
                "require_passkey": require_passkey,
            }),
        )?;
        Ok(serde_json::from_value(val)?)
    }

    pub fn list_cards(&self) -> CoreResult<Vec<ApprovalCard>> {
        let val = self.call_raw("list_cards", serde_json::json!({}))?;
        Ok(serde_json::from_value(val)?)
    }
}

/// Real `aws-lc-rs` ECDSA P-256 WebAuthn software authenticator signer for end-to-end
/// verification and integration testing across workspace crates.
#[doc(hidden)]
pub struct Es256WebAuthnSigner {
    key_pair: aws_lc_rs::signature::EcdsaKeyPair,
    rng: aws_lc_rs::rand::SystemRandom,
}

#[doc(hidden)]
impl Es256WebAuthnSigner {
    pub fn generate() -> CoreResult<Self> {
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{ECDSA_P256_SHA256_ASN1_SIGNING, EcdsaKeyPair};
        let rng = SystemRandom::new();
        let pkcs8 =
            EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).map_err(|_| {
                CoreError::coded("PASSKEY_KEYGEN_FAILED", "Failed to generate P-256 keypair")
            })?;
        let key_pair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref())
            .map_err(|_| {
                CoreError::coded(
                    "PASSKEY_KEYGEN_FAILED",
                    "Failed to load P-256 PKCS8 keypair",
                )
            })?;
        Ok(Self { key_pair, rng })
    }

    /// Return the base64url-encoded 91-byte P-256 SPKI DER public key (identical to browser `getPublicKey()`).
    pub fn public_key_spki_b64url(&self) -> String {
        use aws_lc_rs::signature::KeyPair;
        let sec1 = self.key_pair.public_key().as_ref();
        let mut spki = Vec::with_capacity(P256_SPKI_DER_PREFIX.len() + sec1.len());
        spki.extend_from_slice(&P256_SPKI_DER_PREFIX);
        spki.extend_from_slice(sec1);
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(spki)
    }

    /// Sign a WebAuthn assertion over `authenticatorData || SHA256(clientDataJSON)` using real ECDSA P-256.
    pub fn sign_assertion(
        &self,
        rp_id: &str,
        challenge_id: &str,
        challenge_b64url: &str,
        credential_id: &str,
        sign_count: u32,
    ) -> CoreResult<PasskeyAssertion> {
        let mut auth_data = Vec::with_capacity(37);
        auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
        auth_data.push(WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV);
        auth_data.extend_from_slice(&sign_count.to_be_bytes());

        let client_data = serde_json::json!({
            "type": "webauthn.get",
            "challenge": challenge_b64url,
            "origin": format!("https://{rp_id}"),
        });
        let client_data_bytes = serde_json::to_vec(&client_data)?;
        let client_data_hash = Sha256::digest(&client_data_bytes);

        let mut signed_payload = Vec::with_capacity(auth_data.len() + 32);
        signed_payload.extend_from_slice(&auth_data);
        signed_payload.extend_from_slice(&client_data_hash);

        let sig = self
            .key_pair
            .sign(&self.rng, &signed_payload)
            .map_err(|_| CoreError::coded("PASSKEY_SIGN_FAILED", "ECDSA P-256 signing failed"))?;
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        Ok(PasskeyAssertion {
            challenge_id: challenge_id.to_string(),
            credential_id: credential_id.to_string(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(&client_data_bytes),
            signature_b64url: b64.encode(sig.as_ref()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_sec1_key() -> Vec<u8> {
        use aws_lc_rs::signature::KeyPair as _;
        Es256WebAuthnSigner::generate()
            .expect("generate valid NIST P-256 test key")
            .key_pair
            .public_key()
            .as_ref()
            .to_vec()
    }

    fn build_assertion(
        rp_id: &str,
        challenge: &PasskeyChallenge,
        credential_id: &str,
        flags: u8,
        sign_count: u32,
        sig_bytes: &[u8],
    ) -> PasskeyAssertion {
        let mut auth_data = Vec::with_capacity(37);
        auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
        auth_data.push(flags);
        auth_data.extend_from_slice(&sign_count.to_be_bytes());

        let client_data = json!({
            "type": "webauthn.get",
            "challenge": challenge.challenge_b64url,
            "origin": format!("https://{rp_id}"),
        });
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        PasskeyAssertion {
            challenge_id: challenge.challenge_id.clone(),
            credential_id: credential_id.to_string(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(serde_json::to_vec(&client_data).unwrap()),
            signature_b64url: b64.encode(sig_bytes),
        }
    }

    #[test]
    fn canonical_args_digest_is_key_order_invariant() {
        let a = json!({"b": 2, "a": {"y": true, "x": [1, 2]}});
        let b = json!({"a": {"x": [1, 2], "y": true}, "b": 2});
        assert_eq!(sha256_canonical_args(&a), sha256_canonical_args(&b));
        let c = json!({"a": {"x": [2, 1], "y": true}, "b": 2});
        assert_ne!(sha256_canonical_args(&a), sha256_canonical_args(&c));
    }

    #[test]
    fn single_use_approval_and_binding_mismatch_protection() {
        let broker = ApprovalBroker::new("agent-iphone.local");
        let args = json!({"x": 120, "y": 340, "label": "Pay Now"});
        let t0 = 1_700_000_000_000;
        let card = broker.request_approval_at(
            "sess-1",
            "udid-1",
            "lease-1",
            "tap",
            &args,
            "Approve tap on Pay Now",
            None,
            false,
            t0,
        );
        assert_eq!(card.expires_at_ms - card.created_at_ms, 60_000);

        let decided = broker
            .decide_at(
                &card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "alice",
                None,
                t0 + 5_000,
            )
            .unwrap();
        assert_eq!(decided.status, ApprovalCardStatus::Decided);

        // Tampered args must be rejected
        let tampered_args = json!({"x": 999, "y": 340, "label": "Pay Now"});
        let err = broker
            .enforce_approval_at(
                &card.card_id,
                "sess-1",
                "udid-1",
                "lease-1",
                "tap",
                &tampered_args,
                t0 + 6_000,
            )
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_BINDING_MISMATCH");

        // Exact args succeed once
        let outcome = broker
            .enforce_approval_at(
                &card.card_id,
                "sess-1",
                "udid-1",
                "lease-1",
                "tap",
                &args,
                t0 + 6_000,
            )
            .unwrap();
        assert_eq!(outcome.decision, ApprovalDecisionKind::AllowOnce);
        assert!(outcome.consumed);

        // Replay must fail
        let replay = broker
            .enforce_approval_at(
                &card.card_id,
                "sess-1",
                "udid-1",
                "lease-1",
                "tap",
                &args,
                t0 + 7_000,
            )
            .unwrap_err();
        assert_eq!(replay.code(), "APPROVAL_ALREADY_CONSUMED");
    }

    #[test]
    fn expired_card_auto_fails_closed_to_deny() {
        let broker = ApprovalBroker::new("agent-iphone.local");
        let args = json!({"label": "Delete Account"});
        let t0 = 1_700_000_000_000;
        let card = broker.request_approval_at(
            "sess-1",
            "udid-1",
            "lease-1",
            "tap",
            &args,
            "Delete Account",
            Some(60),
            false,
            t0,
        );

        // At t0 + 60_000ms, decide must fail with APPROVAL_EXPIRED
        let err = broker
            .decide_at(
                &card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "alice",
                None,
                t0 + 60_000,
            )
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_EXPIRED");

        let refreshed = broker.get_card_at(&card.card_id, t0 + 60_001).unwrap();
        assert_eq!(refreshed.status, ApprovalCardStatus::Expired);
        assert_eq!(refreshed.decision, Some(ApprovalDecisionKind::Deny));

        // enforce_approval also fails closed
        let enforce_err = broker
            .enforce_approval_at(
                &card.card_id,
                "sess-1",
                "udid-1",
                "lease-1",
                "tap",
                &args,
                t0 + 60_001,
            )
            .unwrap_err();
        assert_eq!(enforce_err.code(), "APPROVAL_EXPIRED");
    }

    #[test]
    fn allow_task_allow_always_and_takeover_decisions() {
        let broker = ApprovalBroker::new("agent-iphone.local");
        let t0 = 1_700_000_000_000;
        let args = json!({"text": "hello"});

        let c1 = broker.request_approval_at(
            "sess-A",
            "dev-1",
            "lease-1",
            "type_text",
            &args,
            "type",
            None,
            false,
            t0,
        );
        broker
            .decide_at(
                &c1.card_id,
                ApprovalDecisionKind::AllowTask,
                "op",
                None,
                t0 + 100,
            )
            .unwrap();
        assert_eq!(
            broker.check_preapproved("sess-A", "dev-1", "type_text"),
            Some(ApprovalDecisionKind::AllowTask)
        );
        assert_eq!(
            broker.check_preapproved("sess-B", "dev-1", "type_text"),
            None
        );

        let c2 = broker.request_approval_at(
            "sess-B", "dev-1", "lease-2", "tap", &args, "tap", None, false, t0,
        );
        broker
            .decide_at(
                &c2.card_id,
                ApprovalDecisionKind::AllowAlways,
                "op",
                None,
                t0 + 100,
            )
            .unwrap();
        assert_eq!(
            broker.check_preapproved("sess-C", "dev-1", "tap"),
            Some(ApprovalDecisionKind::AllowAlways)
        );

        let c3 = broker.request_approval_at(
            "sess-A", "dev-1", "lease-3", "tap", &args, "takeover", None, false, t0,
        );
        broker
            .decide_at(
                &c3.card_id,
                ApprovalDecisionKind::TakeOver,
                "op",
                None,
                t0 + 100,
            )
            .unwrap();
        let err = broker
            .enforce_approval_at(
                &c3.card_id,
                "sess-A",
                "dev-1",
                "lease-3",
                "tap",
                &args,
                t0 + 200,
            )
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_TAKEOVER");
    }

    #[test]
    fn explicit_fail_closed_verifier_rejects_and_default_uses_aws_lc_es256() {
        let fail_closed_broker = ApprovalBroker::new("agent-iphone.local")
            .with_passkey_verifier(Arc::new(FailClosedEs256Verifier));
        let cred = PasskeyCredential::from_uncompressed_sec1(
            "cred-fail-closed",
            "agent-iphone.local",
            &sample_sec1_key(),
            Some("Test Passkey".into()),
        )
        .unwrap();
        fail_closed_broker.register_passkey(cred.clone());

        let t0 = 1_700_000_000_000;
        let ch = fail_closed_broker.issue_passkey_challenge_at(None, Some(60), t0);
        let raw_sig = [0xabu8; 64];
        let assertion = build_assertion(
            "agent-iphone.local",
            &ch,
            "cred-fail-closed",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            &raw_sig,
        );
        let err = fail_closed_broker
            .verify_passkey_assertion_at(&assertion, t0 + 100)
            .unwrap_err();
        assert_eq!(err.code(), "PASSKEY_VERIFIER_UNCONFIGURED");
        assert!(
            err.to_string()
                .contains("Cryptographic ES256 verifier not configured")
        );

        // Default ApprovalBroker::new uses real AwsLcEs256Verifier and rejects forged signatures.
        let default_broker = ApprovalBroker::new("agent-iphone.local");
        default_broker.register_passkey(cred);
        let ch_default = default_broker.issue_passkey_challenge_at(None, Some(60), t0);
        let forged = build_assertion(
            "agent-iphone.local",
            &ch_default,
            "cred-fail-closed",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            &raw_sig,
        );
        let err_default = default_broker
            .verify_passkey_assertion_at(&forged, t0 + 100)
            .unwrap_err();
        assert_eq!(err_default.code(), "PASSKEY_SIGNATURE_INVALID");
    }

    #[allow(clippy::too_many_arguments)]
    fn sign_webauthn_assertion(
        key_pair: &aws_lc_rs::signature::EcdsaKeyPair,
        rng: &aws_lc_rs::rand::SystemRandom,
        rp_id: &str,
        challenge: &PasskeyChallenge,
        credential_id: &str,
        flags: u8,
        sign_count: u32,
        extra_client_field: Option<(&str, &str)>,
    ) -> (PasskeyAssertion, Vec<u8>, Vec<u8>) {
        let mut auth_data = Vec::with_capacity(37);
        auth_data.extend_from_slice(&Sha256::digest(rp_id.as_bytes()));
        auth_data.push(flags);
        auth_data.extend_from_slice(&sign_count.to_be_bytes());

        let mut client_data = json!({
            "type": "webauthn.get",
            "challenge": challenge.challenge_b64url,
            "origin": format!("https://{rp_id}"),
        });
        if let Some((k, v)) = extra_client_field
            && let Some(obj) = client_data.as_object_mut()
        {
            obj.insert(k.to_string(), Value::String(v.to_string()));
        }
        let client_data_bytes = serde_json::to_vec(&client_data).unwrap();
        let client_data_hash = Sha256::digest(&client_data_bytes);

        let mut signed_payload = Vec::with_capacity(auth_data.len() + 32);
        signed_payload.extend_from_slice(&auth_data);
        signed_payload.extend_from_slice(&client_data_hash);

        let sig = key_pair.sign(rng, &signed_payload).unwrap();
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let assertion = PasskeyAssertion {
            challenge_id: challenge.challenge_id.clone(),
            credential_id: credential_id.to_string(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(&client_data_bytes),
            signature_b64url: b64.encode(sig.as_ref()),
        };
        (assertion, auth_data, client_data_bytes)
    }

    fn build_cose_p256_cbor(x: &[u8; 32], y: &[u8; 32]) -> Vec<u8> {
        let mut out = vec![
            0xa5, // map(5)
            0x01, // 1 (kty)
            0x02, // 2 (EC2)
            0x03, // 3 (alg)
            0x26, // -7 (ES256): major 1, val 6 => -1 - 6 = -7
            0x20, // -1 (crv): major 1, val 0 => -1
            0x01, // 1 (P-256)
            0x21, // -2 (x)
            0x58, // bstr, 1-byte len
            32,
        ];
        out.extend_from_slice(x);
        out.extend_from_slice(&[
            0x22, // -3 (y)
            0x58, // bstr, 1-byte len
            32,
        ]);
        out.extend_from_slice(y);
        out
    }

    #[test]
    fn real_aws_lc_es256_der_and_fixed_round_trip_and_tamper_rejection() {
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{
            ECDSA_P256_SHA256_ASN1_SIGNING, ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair,
        };

        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).unwrap();
        let asn1_kp =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref()).unwrap();
        let fixed_kp =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref()).unwrap();
        let sec1 = asn1_kp.public_key().as_ref();
        assert_eq!(sec1.len(), 65);
        assert_eq!(sec1[0], 0x04);

        // Verify parse_p256_public_key_bytes across SEC1 (65B), SPKI DER (91B), and COSE_Key CBOR
        let (x_sec1, y_sec1) = parse_p256_public_key_bytes(sec1).unwrap();
        let mut spki = Vec::with_capacity(91);
        spki.extend_from_slice(&P256_SPKI_DER_PREFIX);
        spki.extend_from_slice(sec1);
        let (x_spki, y_spki) = parse_p256_public_key_bytes(&spki).unwrap();
        assert_eq!((x_sec1, y_sec1), (x_spki, y_spki));

        let cose = build_cose_p256_cbor(&x_sec1, &y_sec1);
        let (x_cose, y_cose) = parse_p256_public_key_bytes(&cose).unwrap();
        assert_eq!((x_sec1, y_sec1), (x_cose, y_cose));

        // Reject all-zero x or y
        let mut zero_x = [0u8; 65];
        zero_x[0] = 0x04;
        zero_x[33..65].copy_from_slice(&y_sec1);
        assert_eq!(
            parse_p256_public_key_bytes(&zero_x).unwrap_err().code(),
            "INVALID_PASSKEY_PUBLIC_KEY"
        );

        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let tmp = tempfile::tempdir().unwrap();
        let disk_path = tmp.path().join(APPROVALS_FILENAME);
        let broker = ApprovalBroker::new("localhost")
            .with_disk_path(disk_path.clone())
            .with_require_user_verification(true);

        // Register via SPKI base64url and verify persistence across reloads
        let reg = broker
            .register_passkey_encoded(
                "cred-real-1".into(),
                Some("Touch ID".into()),
                &b64.encode(&spki),
            )
            .unwrap();
        assert_eq!(reg.credential_id, "cred-real-1");
        assert_eq!(reg.rp_id, "localhost");

        let reloaded = ApprovalBroker::new("localhost")
            .with_disk_path(disk_path)
            .with_require_user_verification(true);
        let list = reloaded.list_passkeys();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].credential_id, "cred-real-1");

        let t0 = 1_700_000_000_000;
        let ch1 = reloaded.issue_passkey_challenge_at(None, Some(60), t0);

        // 1. Tampered clientDataJSON fails signature verification
        let (mut bad_cd, _, _) = sign_webauthn_assertion(
            &asn1_kp,
            &rng,
            "localhost",
            &ch1,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            None,
        );
        let tampered_cd = json!({
            "type": "webauthn.get",
            "challenge": ch1.challenge_b64url,
            "origin": "https://localhost",
            "tampered": true,
        });
        bad_cd.client_data_json_b64url = b64.encode(serde_json::to_vec(&tampered_cd).unwrap());
        assert_eq!(
            reloaded
                .verify_passkey_assertion_at(&bad_cd, t0 + 10)
                .unwrap_err()
                .code(),
            "PASSKEY_SIGNATURE_INVALID"
        );

        // 2. Tampered authenticatorData (flipped sign_count byte) fails signature verification
        let (mut bad_ad, mut raw_ad, _) = sign_webauthn_assertion(
            &asn1_kp,
            &rng,
            "localhost",
            &ch1,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            None,
        );
        raw_ad[36] ^= 0x02;
        bad_ad.authenticator_data_b64url = b64.encode(&raw_ad);
        assert_eq!(
            reloaded
                .verify_passkey_assertion_at(&bad_ad, t0 + 15)
                .unwrap_err()
                .code(),
            "PASSKEY_SIGNATURE_INVALID"
        );

        // 3. Tampered signature byte fails signature verification
        let (mut bad_sig, _, _) = sign_webauthn_assertion(
            &asn1_kp,
            &rng,
            "localhost",
            &ch1,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            None,
        );
        let mut sig_bytes = b64.decode(&bad_sig.signature_b64url).unwrap();
        let last = sig_bytes.len() - 1;
        sig_bytes[last] ^= 0xff;
        bad_sig.signature_b64url = b64.encode(&sig_bytes);
        assert_eq!(
            reloaded
                .verify_passkey_assertion_at(&bad_sig, t0 + 20)
                .unwrap_err()
                .code(),
            "PASSKEY_SIGNATURE_INVALID"
        );

        // 4. Valid ASN.1 DER signature succeeds and advances sign_count to 1
        let (valid_der, _, _) = sign_webauthn_assertion(
            &asn1_kp,
            &rng,
            "localhost",
            &ch1,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            None,
        );
        let receipt1 = reloaded
            .verify_passkey_assertion_at(&valid_der, t0 + 30)
            .unwrap();
        assert_eq!(receipt1.sign_count, 1);
        assert!(receipt1.user_verified);

        // 5. Non-monotonic sign_count (<= 1) fails
        let ch2 = reloaded.issue_passkey_challenge_at(None, Some(60), t0 + 40);
        let (stale_cnt, _, _) = sign_webauthn_assertion(
            &fixed_kp,
            &rng,
            "localhost",
            &ch2,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            None,
        );
        assert_eq!(
            reloaded
                .verify_passkey_assertion_at(&stale_cnt, t0 + 50)
                .unwrap_err()
                .code(),
            "PASSKEY_SIGN_COUNT_ROLLBACK"
        );

        // 6. Valid raw 64-byte fixed (r || s) signature with incremented sign_count succeeds
        let (valid_fixed, _, _) = sign_webauthn_assertion(
            &fixed_kp,
            &rng,
            "localhost",
            &ch2,
            "cred-real-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            2,
            Some(("note", "fixed-64")),
        );
        assert_eq!(b64.decode(&valid_fixed.signature_b64url).unwrap().len(), 64);
        let receipt2 = reloaded
            .verify_passkey_assertion_at(&valid_fixed, t0 + 60)
            .unwrap();
        assert_eq!(receipt2.sign_count, 2);

        // 7. Revoke passkey removes it persistently
        assert!(reloaded.revoke_passkey("cred-real-1").unwrap());
        assert!(!reloaded.revoke_passkey("cred-real-1").unwrap());
        assert!(reloaded.list_passkeys().is_empty());
    }

    #[test]
    fn passkey_es256_verification_and_passkey_gated_approval() {
        let broker = ApprovalBroker::new("agent-iphone.local")
            .with_require_user_verification(true)
            .with_passkey_verifier(Arc::new(StructuralEs256Verifier));
        let cred = PasskeyCredential::from_uncompressed_sec1(
            "cred-1",
            "agent-iphone.local",
            &sample_sec1_key(),
            Some("MacBook Touch ID".into()),
        )
        .unwrap();
        broker.register_passkey(cred);

        let t0 = 1_700_000_000_000;
        let args = json!({"amount": 50000});
        let card = broker.request_approval_at(
            "sess-1",
            "dev-1",
            "lease-1",
            "tap",
            &args,
            "High-risk transfer",
            Some(60),
            true,
            t0,
        );
        let challenge_id = card.passkey_challenge_id.clone().unwrap();

        // Missing passkey assertion must fail
        let missing = broker
            .decide_at(
                &card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "op",
                None,
                t0 + 100,
            )
            .unwrap_err();
        assert_eq!(missing.code(), "PASSKEY_REQUIRED");

        // Fetch challenge and build valid raw 64-byte r||s ES256 assertion with UP+UV flags
        let challenge = {
            let st = broker.state.lock().unwrap();
            st.challenges.get(&challenge_id).cloned().unwrap()
        };
        let raw_sig = [0xabu8; 64];
        let assertion = build_assertion(
            "agent-iphone.local",
            &challenge,
            "cred-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            &raw_sig,
        );

        let decided = broker
            .decide_at(
                &card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "op",
                Some(&assertion),
                t0 + 200,
            )
            .unwrap();
        assert_eq!(decided.status, ApprovalCardStatus::Decided);

        // Replaying the same assertion must fail
        let replay_err = broker
            .verify_passkey_assertion_at(&assertion, t0 + 300)
            .unwrap_err();
        assert_eq!(replay_err.code(), "PASSKEY_CHALLENGE_REPLAYED");

        // Sign count rollback (<= 1) must fail
        let ch2 = broker.issue_passkey_challenge_at(None, Some(60), t0 + 400);
        let rollback = build_assertion(
            "agent-iphone.local",
            &ch2,
            "cred-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            1,
            &raw_sig,
        );
        let rb_err = broker
            .verify_passkey_assertion_at(&rollback, t0 + 500)
            .unwrap_err();
        assert_eq!(rb_err.code(), "PASSKEY_SIGN_COUNT_ROLLBACK");

        // Valid DER signature with incremented sign_count succeeds
        let der_sig = [
            0x30, 0x06, // SEQUENCE len 6
            0x02, 0x01, 0x05, // INTEGER r = 5
            0x02, 0x01, 0x07, // INTEGER s = 7
        ];
        let valid_der = build_assertion(
            "agent-iphone.local",
            &ch2,
            "cred-1",
            WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV,
            2,
            &der_sig,
        );
        let receipt = broker
            .verify_passkey_assertion_at(&valid_der, t0 + 500)
            .unwrap();
        assert!(receipt.user_present);
        assert!(receipt.user_verified);
        assert_eq!(receipt.sign_count, 2);
    }

    #[test]
    fn r2_fix2_passkey_origin_and_cross_origin_and_registration_challenge_validation() {
        let broker = ApprovalBroker::new("macbook.tailnet.ts.net")
            .with_require_user_verification(true)
            .with_passkey_verifier(Arc::new(StructuralEs256Verifier));
        let cred = PasskeyCredential::from_uncompressed_sec1(
            "cred-origin-test",
            "macbook.tailnet.ts.net",
            &sample_sec1_key(),
            None,
        )
        .unwrap();
        broker.register_passkey(cred);

        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let t0 = 1_700_000_000_000;
        let ch = broker.issue_passkey_challenge_at(None, Some(60), t0);
        let raw_sig = [0xabu8; 64];
        let mut auth_data = Vec::with_capacity(37);
        auth_data.extend_from_slice(&Sha256::digest(b"macbook.tailnet.ts.net"));
        auth_data.push(WEBAUTHN_FLAG_UP | WEBAUTHN_FLAG_UV);
        auth_data.extend_from_slice(&1u32.to_be_bytes());

        // 1. Mismatched origin host -> PASSKEY_ORIGIN_MISMATCH
        let bad_origin = PasskeyAssertion {
            challenge_id: ch.challenge_id.clone(),
            credential_id: "cred-origin-test".into(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(
                serde_json::to_vec(&json!({
                    "type": "webauthn.get",
                    "challenge": ch.challenge_b64url,
                    "origin": "https://evil.example.com",
                }))
                .unwrap(),
            ),
            signature_b64url: b64.encode(raw_sig),
        };
        assert_eq!(
            broker
                .verify_passkey_assertion_at(&bad_origin, t0 + 10)
                .unwrap_err()
                .code(),
            "PASSKEY_ORIGIN_MISMATCH"
        );

        // 2. Non-loopback insecure http:// origin -> PASSKEY_ORIGIN_MISMATCH
        let http_remote = PasskeyAssertion {
            challenge_id: ch.challenge_id.clone(),
            credential_id: "cred-origin-test".into(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(
                serde_json::to_vec(&json!({
                    "type": "webauthn.get",
                    "challenge": ch.challenge_b64url,
                    "origin": "http://macbook.tailnet.ts.net:8765",
                }))
                .unwrap(),
            ),
            signature_b64url: b64.encode(raw_sig),
        };
        assert_eq!(
            broker
                .verify_passkey_assertion_at(&http_remote, t0 + 20)
                .unwrap_err()
                .code(),
            "PASSKEY_ORIGIN_MISMATCH"
        );

        // 3. crossOrigin: true -> PASSKEY_CROSS_ORIGIN_REJECTED
        let cross_origin = PasskeyAssertion {
            challenge_id: ch.challenge_id.clone(),
            credential_id: "cred-origin-test".into(),
            authenticator_data_b64url: b64.encode(&auth_data),
            client_data_json_b64url: b64.encode(
                serde_json::to_vec(&json!({
                    "type": "webauthn.get",
                    "challenge": ch.challenge_b64url,
                    "origin": "https://macbook.tailnet.ts.net:8765",
                    "crossOrigin": true,
                }))
                .unwrap(),
            ),
            signature_b64url: b64.encode(raw_sig),
        };
        assert_eq!(
            broker
                .verify_passkey_assertion_at(&cross_origin, t0 + 30)
                .unwrap_err()
                .code(),
            "PASSKEY_CROSS_ORIGIN_REJECTED"
        );

        // 4. Loopback http://localhost:8765 and http://[::1]:8765 are permitted
        assert!(validate_webauthn_origin("http://localhost:8765", "localhost").is_ok());
        assert!(validate_webauthn_origin("http://127.0.0.1:8765", "127.0.0.1").is_ok());
        assert!(validate_webauthn_origin("http://[::1]:8765", "::1").is_ok());
        assert!(
            validate_webauthn_origin(
                "https://macbook.tailnet.ts.net:8765",
                "macbook.tailnet.ts.net"
            )
            .is_ok()
        );

        // 5. Registration challenge enforces webauthn.create, origin, and single-use consumption
        let reg_ch =
            broker.issue_passkey_registration_challenge_at(Some("localhost".into()), Some(60), t0);
        let wrong_type = b64.encode(
            serde_json::to_vec(&json!({
                "type": "webauthn.get",
                "challenge": reg_ch.challenge_b64url,
                "origin": "http://localhost:8765",
            }))
            .unwrap(),
        );
        assert_eq!(
            broker
                .verify_and_consume_registration_challenge_at(
                    &reg_ch.challenge_id,
                    "localhost",
                    &wrong_type,
                    t0 + 10,
                )
                .unwrap_err()
                .code(),
            "PASSKEY_INVALID_CLIENT_DATA"
        );
        let valid_reg_cd = b64.encode(
            serde_json::to_vec(&json!({
                "type": "webauthn.create",
                "challenge": reg_ch.challenge_b64url,
                "origin": "http://localhost:8765",
                "crossOrigin": false,
            }))
            .unwrap(),
        );
        broker
            .verify_and_consume_registration_challenge_at(
                &reg_ch.challenge_id,
                "localhost",
                &valid_reg_cd,
                t0 + 20,
            )
            .unwrap();
        assert_eq!(
            broker
                .verify_and_consume_registration_challenge_at(
                    &reg_ch.challenge_id,
                    "localhost",
                    &valid_reg_cd,
                    t0 + 30,
                )
                .unwrap_err()
                .code(),
            "PASSKEY_CHALLENGE_REPLAYED"
        );
    }

    #[test]
    fn r1_approvals_json_hmac_tamper_and_corrupt_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let broker = ApprovalBroker::with_runtime_dir(tmp.path());
        let args = json!({"action": "tap", "label": "Confirm Wire"});
        let card = broker.request_approval(
            "sess-r1",
            "udid-r1",
            "lease-r1",
            "tap",
            &args,
            "Confirm Wire",
            None,
            false,
        );

        let approvals_path = tmp.path().join(APPROVALS_FILENAME);
        let key_path = tmp.path().join(APPROVAL_HMAC_KEY_FILENAME);
        assert!(approvals_path.exists());
        assert!(key_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, ".approvals.hmac.key must be 0600");
        }

        // Cross-process reload succeeds with valid HMAC.
        let sibling = ApprovalBroker::with_runtime_dir(tmp.path());
        assert_eq!(sibling.list_pending().len(), 1);

        // 1. Tamper with approvals.json on disk (flip Pending -> Decided/AllowOnce).
        let raw_text = std::fs::read_to_string(&approvals_path).unwrap();
        let mut doc: Value = serde_json::from_str(&raw_text).unwrap();
        assert!(doc["hmac_sha256"].as_str().is_some_and(|h| h.len() == 64));
        doc["state"]["cards"][&card.card_id]["status"] = json!("decided");
        doc["state"]["cards"][&card.card_id]["decision"] = json!("allow_once");
        std::fs::write(&approvals_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();

        // Both consume_decision/enforce_approval AND decide MUST fail closed with APPROVAL_STORE_TAMPERED!
        let err_enforce = broker
            .enforce_approval(
                &card.card_id,
                "sess-r1",
                "udid-r1",
                "lease-r1",
                "tap",
                &args,
            )
            .unwrap_err();
        assert_eq!(err_enforce.code(), "APPROVAL_STORE_TAMPERED");

        let err_decide = broker
            .decide(
                &card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "attacker",
                None,
            )
            .unwrap_err();
        assert_eq!(err_decide.code(), "APPROVAL_STORE_TAMPERED");

        // Infallible helpers MUST NOT overwrite tampered file or leak grants.
        assert!(broker.list_pending().is_empty());
        assert!(
            broker
                .check_preapproved("sess-r1", "udid-r1", "tap")
                .is_none()
        );
        let err_still_tampered = broker
            .decide(&card.card_id, ApprovalDecisionKind::Deny, "op", None)
            .unwrap_err();
        assert_eq!(err_still_tampered.code(), "APPROVAL_STORE_TAMPERED");

        // 2. Stripping hmac_sha256 MUST fail closed with APPROVAL_STORE_TAMPERED.
        doc.as_object_mut().unwrap().remove("hmac_sha256");
        std::fs::write(&approvals_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
        assert_eq!(
            broker
                .decide(&card.card_id, ApprovalDecisionKind::AllowOnce, "op", None)
                .unwrap_err()
                .code(),
            "APPROVAL_STORE_TAMPERED"
        );

        // 3. Replacing .approvals.hmac.key on disk and re-signing with attacker key STILL fails
        //    against the running broker whose seal_key is pinned in memory!
        let attacker_key = [0xAAu8; 32];
        std::fs::write(&key_path, attacker_key).unwrap();
        let attacker_broker =
            ApprovalBroker::with_runtime_dir(tmp.path()).with_hmac_key(attacker_key);
        // Reset file so attacker_broker writes a fresh file signed under attacker_key
        std::fs::remove_file(&approvals_path).unwrap();
        let forged = attacker_broker.request_approval(
            "sess-r1", "udid-r1", "lease-r1", "tap", &args, "Forged", None, false,
        );
        attacker_broker
            .decide(
                &forged.card_id,
                ApprovalDecisionKind::AllowOnce,
                "attacker",
                None,
            )
            .unwrap();
        assert_eq!(
            broker
                .enforce_approval(
                    &forged.card_id,
                    "sess-r1",
                    "udid-r1",
                    "lease-r1",
                    "tap",
                    &args
                )
                .unwrap_err()
                .code(),
            "APPROVAL_STORE_TAMPERED"
        );

        // 4. Malformed JSON `{broken` MUST fail closed with APPROVAL_STORE_CORRUPT.
        std::fs::write(&approvals_path, b"{broken").unwrap();
        assert_eq!(
            broker
                .decide(&card.card_id, ApprovalDecisionKind::AllowOnce, "op", None)
                .unwrap_err()
                .code(),
            "APPROVAL_STORE_CORRUPT"
        );
        assert_eq!(
            broker
                .consume_decision(
                    &card.card_id,
                    "sess-r1",
                    "udid-r1",
                    "lease-r1",
                    "tap",
                    &args
                )
                .unwrap_err()
                .code(),
            "APPROVAL_STORE_CORRUPT"
        );
    }

    #[test]
    fn b2_remote_enrollment_invite_lifecycle_digest_only_and_single_use() {
        let tmp = tempfile::tempdir().unwrap();
        let broker = ApprovalBroker::with_runtime_dir(tmp.path());
        let t0 = 1_700_000_000_000;

        // TTL clamping (below min -> 30s, above max -> 900s)
        let short = broker
            .issue_passkey_enrollment_invite_at(Some("iphone.tailnet.ts.net".into()), Some(5), t0)
            .unwrap();
        assert_eq!(short.expires_at_ms - short.issued_at_ms, 30_000);
        let long = broker
            .issue_passkey_enrollment_invite_at(None, Some(9999), t0)
            .unwrap();
        assert_eq!(long.expires_at_ms - long.issued_at_ms, 900_000);

        // Raw enrollment_token MUST NEVER appear on disk in approvals.json!
        let disk_raw = std::fs::read_to_string(tmp.path().join(APPROVALS_FILENAME)).unwrap();
        assert!(!disk_raw.contains(&short.enrollment_token));
        assert!(!disk_raw.contains(&long.enrollment_token));

        // Wrong token rejected
        assert_eq!(
            broker
                .authorize_remote_registration_options_at(
                    "bogus-token",
                    "iphone.tailnet.ts.net",
                    t0 + 1000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_INVALID"
        );

        // Wrong rp_id against pinned invite rejected
        assert_eq!(
            broker
                .authorize_remote_registration_options_at(
                    &short.enrollment_token,
                    "other.tailnet.ts.net",
                    t0 + 1000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_RP_ID_MISMATCH"
        );

        // Expired invite rejected
        assert_eq!(
            broker
                .authorize_remote_registration_options_at(
                    &short.enrollment_token,
                    "iphone.tailnet.ts.net",
                    t0 + 30_001
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_EXPIRED"
        );

        // Valid invite authorizes options once, then blocks second options request (already bound)
        let ch = broker
            .authorize_remote_registration_options_at(
                &short.enrollment_token,
                "iphone.tailnet.ts.net",
                t0 + 1000,
            )
            .unwrap();
        assert_eq!(ch.rp_id, "iphone.tailnet.ts.net");
        assert_eq!(
            broker
                .authorize_remote_registration_options_at(
                    &short.enrollment_token,
                    "iphone.tailnet.ts.net",
                    t0 + 2000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_ALREADY_USED"
        );

        // Wrong challenge_id rejected on consume
        assert_eq!(
            broker
                .consume_remote_registration_invite_at(
                    &short.enrollment_token,
                    "wrong-challenge",
                    "iphone.tailnet.ts.net",
                    t0 + 3000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_INVALID"
        );

        // Consume succeeds once, then replay fails with PASSKEY_ENROLLMENT_INVITE_CONSUMED
        broker
            .consume_remote_registration_invite_at(
                &short.enrollment_token,
                &ch.challenge_id,
                "iphone.tailnet.ts.net",
                t0 + 3000,
            )
            .unwrap();
        assert_eq!(
            broker
                .consume_remote_registration_invite_at(
                    &short.enrollment_token,
                    &ch.challenge_id,
                    "iphone.tailnet.ts.net",
                    t0 + 4000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_CONSUMED"
        );
        assert_eq!(
            broker
                .authorize_remote_registration_options_at(
                    &short.enrollment_token,
                    "iphone.tailnet.ts.net",
                    t0 + 4000
                )
                .unwrap_err()
                .code(),
            "PASSKEY_ENROLLMENT_INVITE_CONSUMED"
        );
    }

    #[test]
    fn n3_disk_key_takes_precedence_and_macos_security_uses_stdin() {
        let tmp = tempfile::tempdir().unwrap();
        let key_path = tmp.path().join(APPROVAL_HMAC_KEY_FILENAME);
        let disk_key = [0x42u8; 32];
        std::fs::write(&key_path, disk_key).unwrap();

        // Two separate brokers pointing at the same runtime_dir MUST converge on the exact disk key.
        let b1 = ApprovalBroker::with_runtime_dir(tmp.path());
        let b2 = ApprovalBroker::with_runtime_dir(tmp.path());
        let args = json!({"label": "Transfer"});
        let card = b1
            .find_or_request_approval_checked(
                "sess-n3", "dev-1", "lease-1", "tap", &args, "Transfer", None, false,
            )
            .unwrap();
        assert_eq!(
            b2.get_card_checked(&card.card_id).unwrap().unwrap().card_id,
            card.card_id
        );

        // macOS stdin command formats safely for `security -i` without argv exposure.
        let stdin_cmd = build_macos_security_stdin_command(
            "agent-iphone.approval-seal",
            "0123456789abcdef",
            &hex_encode(&disk_key),
        );
        assert!(stdin_cmd.starts_with(
            "add-generic-password -U -s agent-iphone.approval-seal -a 0123456789abcdef -w "
        ));
        assert!(stdin_cmd.ends_with('\n'));
    }

    #[test]
    fn n2_legacy_unsigned_detection_migration_reset_and_checked_request() {
        let tmp = tempfile::tempdir().unwrap();
        let approvals_path = tmp.path().join(APPROVALS_FILENAME);

        // Craft a legacy pre-HMAC unsigned BrokerState containing:
        // - 1 registered passkey credential (MUST be preserved)
        // - 1 pre-existing Decided AllowOnce card (MUST be stripped for safety)
        // - 1 task_grant & 1 always_grant (MUST be stripped for safety)
        let signer = Es256WebAuthnSigner::generate().unwrap();
        let spki = decode_b64url_flexible(&signer.public_key_spki_b64url()).unwrap();
        let cred = PasskeyCredential::from_public_key_bytes(
            "cred-legacy-1",
            "agent-iphone.local",
            &spki,
            Some("Legacy Touch ID".into()),
        )
        .unwrap();
        let mut legacy_state = BrokerState::default();
        legacy_state
            .credentials
            .insert(cred.credential_id.clone(), cred);
        let binding = ApprovalBinding::new("s", "d", "l", "tap", &json!({"x": 1}));
        let digest = binding.compute_digest();
        legacy_state.cards.insert(
            "forged-legacy-decided".into(),
            ApprovalCard {
                card_id: "forged-legacy-decided".into(),
                binding,
                binding_digest: digest,
                summary: "Pre-decided".into(),
                created_at_ms: 1_700_000_000_000,
                expires_at_ms: 1_900_000_000_000,
                status: ApprovalCardStatus::Decided,
                decision: Some(ApprovalDecisionKind::AllowOnce),
                decided_by: Some("attacker".into()),
                decided_at_ms: Some(1_700_000_000_100),
                requires_passkey: false,
                passkey_verified: false,
                passkey_challenge_id: None,
                creator_pid: None,
                creator_ancestors: Vec::new(),
            },
        );
        legacy_state
            .task_grants
            .insert(("s".into(), "d".into(), "tap".into()));
        legacy_state
            .always_grants
            .insert(("d".into(), "tap".into()));
        std::fs::write(
            &approvals_path,
            serde_json::to_vec_pretty(&legacy_state).unwrap(),
        )
        .unwrap();

        let broker = ApprovalBroker::with_runtime_dir(tmp.path());

        // find_or_request_approval_checked MUST surface APPROVAL_STORE_LEGACY_UNSIGNED!
        let err = broker
            .find_or_request_approval_checked(
                "s",
                "d",
                "l",
                "tap",
                &json!({"x": 2}),
                "tap",
                None,
                false,
            )
            .unwrap_err();
        assert_eq!(err.code(), "APPROVAL_STORE_LEGACY_UNSIGNED");

        // migrate_legacy_unsigned_store preserves passkeys, strips Decided grants, and seals with HMAC!
        let preserved = broker.migrate_legacy_unsigned_store().unwrap();
        assert_eq!(preserved, 1);
        assert_eq!(broker.list_passkeys().len(), 1);
        assert!(
            broker
                .get_card_checked("forged-legacy-decided")
                .unwrap()
                .is_none()
        );
        assert!(broker.check_preapproved("s", "d", "tap").is_none());

        // File on disk is now HMAC-sealed.
        let disk_val: Value =
            serde_json::from_slice(&std::fs::read(&approvals_path).unwrap()).unwrap();
        assert!(
            disk_val["hmac_sha256"]
                .as_str()
                .is_some_and(|h| h.len() == 64)
        );

        // Corrupting the file causes find_or_request_approval_checked to fail visibly.
        std::fs::write(&approvals_path, b"{not-json").unwrap();
        assert_eq!(
            broker
                .find_or_request_approval_checked(
                    "s",
                    "d",
                    "l",
                    "tap",
                    &json!({"x": 3}),
                    "tap",
                    None,
                    false,
                )
                .unwrap_err()
                .code(),
            "APPROVAL_STORE_CORRUPT"
        );

        // reset_store clears everything and writes a freshly HMAC-sealed empty store.
        broker.reset_store().unwrap();
        assert!(broker.list_passkeys().is_empty());
        assert!(broker.list_pending_checked().unwrap().is_empty());
        let fresh = broker
            .find_or_request_approval_checked(
                "s",
                "d",
                "l",
                "tap",
                &json!({"x": 4}),
                "tap",
                None,
                false,
            )
            .unwrap();
        assert_eq!(fresh.status, ApprovalCardStatus::Pending);
    }

    #[test]
    fn c57_mandatory_passkey_when_enrolled_and_always_require_toggle() {
        let tmp = tempfile::tempdir().unwrap();
        let broker = ApprovalBroker::with_runtime_dir(tmp.path());
        let args = json!({"label": "Send Wire"});

        // Without enrolled passkeys and always_require_passkey=false -> requires_passkey stays false.
        let c0 = broker
            .find_or_request_approval_checked(
                "sess-1",
                "dev-1",
                "lease-1",
                "tap",
                &args,
                "Send Wire",
                None,
                false,
            )
            .unwrap();
        assert!(!c0.requires_passkey);

        // Enabling always_require_passkey enforces requires_passkey=true even before enrollment!
        broker.set_always_require_passkey(true);
        let c_always = broker
            .find_or_request_approval_checked(
                "sess-2",
                "dev-1",
                "lease-2",
                "tap",
                &args,
                "Send Wire",
                None,
                false,
            )
            .unwrap();
        assert!(c_always.requires_passkey);
        assert!(c_always.passkey_challenge_id.is_some());

        // Turn off always_require_passkey, then enroll a hardware passkey -> automatic enforcement!
        broker.set_always_require_passkey(false);
        let signer = Es256WebAuthnSigner::generate().unwrap();
        broker
            .register_passkey_encoded(
                "cred-hw-1".into(),
                Some("YubiKey".into()),
                &signer.public_key_spki_b64url(),
            )
            .unwrap();
        assert!(broker.is_passkey_enforced());

        let c_enrolled = broker
            .find_or_request_approval_checked(
                "sess-3",
                "dev-1",
                "lease-3",
                "tap",
                &args,
                "Send Wire",
                None,
                false,
            )
            .unwrap();
        assert!(
            c_enrolled.requires_passkey,
            "enrolled passkey must automatically force requires_passkey=true"
        );
        let ch_id = c_enrolled
            .passkey_challenge_id
            .clone()
            .expect("passkey challenge must be auto-issued");

        // Deciding without a passkey assertion MUST fail with PASSKEY_REQUIRED!
        assert_eq!(
            broker
                .decide(
                    &c_enrolled.card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "pty-spoof",
                    None
                )
                .unwrap_err()
                .code(),
            "PASSKEY_REQUIRED"
        );

        // Deciding with a valid real ES256 hardware signature succeeds!
        let ch = broker.get_passkey_challenge(&ch_id).unwrap();
        let assertion = signer
            .sign_assertion(
                broker.rp_id(),
                &ch.challenge_id,
                &ch.challenge_b64url,
                "cred-hw-1",
                1,
            )
            .unwrap();
        let decided = broker
            .decide(
                &c_enrolled.card_id,
                ApprovalDecisionKind::AllowOnce,
                "human-passkey",
                Some(&assertion),
            )
            .unwrap();
        assert_eq!(decided.status, ApprovalCardStatus::Decided);
    }

    #[test]
    fn c57_external_broker_socket_uds_and_tcp_forbids_operator_methods() {
        let tmp = tempfile::tempdir().unwrap();
        let operator_broker = Arc::new(ApprovalBroker::with_runtime_dir(tmp.path()));

        // Reject non-loopback TCP endpoint.
        assert_eq!(
            parse_broker_endpoint(Path::new("tcp://192.168.1.5:9000"))
                .unwrap_err()
                .code(),
            "INVALID_BROKER_ENDPOINT"
        );

        // Test loopback TCP transport (cross-platform) + UDS transport (Unix).
        #[cfg(unix)]
        let endpoints: Vec<PathBuf> = vec![
            PathBuf::from("tcp://127.0.0.1:0"),
            tmp.path().join("approval-agent.sock"),
        ];
        #[cfg(not(unix))]
        let endpoints: Vec<PathBuf> = vec![PathBuf::from("tcp://127.0.0.1:0")];

        for ep in endpoints {
            let server = ExternalApprovalBrokerServer::new(Arc::clone(&operator_broker), ep);
            let handle = server.spawn().unwrap();
            let bound = handle.endpoint().to_path_buf();
            let client = ExternalApprovalBrokerClient::new(bound.clone());

            // 1. Allowed agent methods succeed: find_or_request, get_card, list_cards, check_or_request.
            let args = json!({"action": "tap", "label": "Confirm"});
            let card = client
                .find_or_request(
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                    "Confirm action",
                    Some(60),
                    false,
                )
                .unwrap();
            assert_eq!(card.status, ApprovalCardStatus::Pending);

            let fetched = client.get_card(&card.card_id).unwrap().unwrap();
            assert_eq!(fetched.card_id, card.card_id);

            let listed = client.list_cards().unwrap();
            assert!(listed.iter().any(|c| c.card_id == card.card_id));

            let check = client
                .check_or_request(
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                    "Confirm action",
                    Some(60),
                    false,
                    false,
                )
                .unwrap();
            assert_eq!(check["preapproved"], false);
            assert_eq!(check["card"]["card_id"], card.card_id);

            // 2. ApprovalBroker::with_external_socket routes agent calls transparently,
            //    detaches local disk_path, propagates require_passkey, and enforces AllowOnce
            //    through the external broker socket (`B2`).
            let forged_local_dir = tmp.path().join("agent-forged-local");
            let forged_local_broker = ApprovalBroker::with_runtime_dir(&forged_local_dir);
            let forged_card = forged_local_broker
                .find_or_request_approval_checked(
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                    "Forged local card",
                    Some(60),
                    false,
                )
                .unwrap();
            forged_local_broker
                .decide(
                    &forged_card.card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "forged-agent",
                    None,
                )
                .unwrap();

            let agent_broker = ApprovalBroker::with_runtime_dir(&forged_local_dir)
                .with_external_socket(bound.clone());
            let same_card = agent_broker
                .find_or_request_approval_checked(
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                    "Confirm action",
                    Some(60),
                    false,
                )
                .unwrap();
            assert_eq!(same_card.card_id, card.card_id);

            // Forged local card MUST NOT be accepted when external broker socket is active.
            let forged_err = agent_broker
                .enforce_approval(
                    &forged_card.card_id,
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                )
                .unwrap_err();
            assert_eq!(forged_err.code(), "APPROVAL_NOT_FOUND");

            // Pending broker card fails with APPROVAL_PENDING before operator decides.
            let pending_err = agent_broker
                .enforce_approval(
                    &card.card_id,
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                )
                .unwrap_err();
            assert_eq!(pending_err.code(), "APPROVAL_PENDING");

            // Operator approves AllowOnce on the operator-UID broker -> agent enforce_approval succeeds ONCE!
            operator_broker
                .decide(
                    &card.card_id,
                    ApprovalDecisionKind::AllowOnce,
                    "operator-uid",
                    None,
                )
                .unwrap();
            let enforced = agent_broker
                .enforce_approval(
                    &card.card_id,
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                )
                .unwrap();
            assert_eq!(enforced.card_id, card.card_id);
            assert_eq!(enforced.decision, ApprovalDecisionKind::AllowOnce);
            assert!(enforced.consumed);

            // Replaying the consumed AllowOnce card MUST fail with APPROVAL_ALREADY_CONSUMED.
            let replay_err = agent_broker
                .enforce_approval(
                    &card.card_id,
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &args,
                )
                .unwrap_err();
            assert_eq!(replay_err.code(), "APPROVAL_ALREADY_CONSUMED");

            // Client-side --require-passkey flag propagates to the external broker on new cards.
            let pk_args = json!({"action": "tap", "label": "WireTransfer"});
            let pk_agent = ApprovalBroker::default()
                .with_external_socket(bound)
                .with_always_require_passkey(true);
            let pk_card = pk_agent
                .find_or_request_approval_checked(
                    "sess-sock",
                    "dev-sock",
                    "lease-sock",
                    "tap",
                    &pk_args,
                    "Wire transfer",
                    Some(60),
                    false,
                )
                .unwrap();
            assert!(
                pk_card.requires_passkey,
                "always_require_passkey must propagate across external broker socket"
            );

            // Off-curve P-256 point MUST be rejected by parse_p256_public_key_bytes (`N4`).
            let mut off_curve = [0u8; 65];
            off_curve[0] = 0x04;
            off_curve[1..33].fill(0x11);
            off_curve[33..65].fill(0x22);
            assert_eq!(
                parse_p256_public_key_bytes(&off_curve).unwrap_err().code(),
                "INVALID_PASSKEY_PUBLIC_KEY"
            );

            // 3. Operator-privileged methods MUST be physically refused on the agent socket!
            for forbidden in [
                "decide",
                "register_passkey",
                "revoke_passkey",
                "reset_store",
                "migrate",
                "unknown_rpc",
            ] {
                let err = client
                    .call_raw(forbidden, json!({"card_id": card.card_id}))
                    .unwrap_err();
                assert_eq!(
                    err.code(),
                    "BROKER_METHOD_FORBIDDEN_ON_AGENT_SOCKET",
                    "method {forbidden:?} must be refused on agent socket"
                );
            }

            handle.shutdown();
        }
    }

    #[test]
    fn push_notifier_dispatches_only_on_new_card_not_duplicates() {
        use crate::push_approval::{
            PushApprovalConfig, PushApprovalNotifier, PushHttpRequest, PushHttpResponse,
            PushHttpTransport,
        };
        use std::sync::mpsc;

        #[derive(Debug)]
        struct ChannelTransport {
            tx: StdMutex<mpsc::Sender<PushHttpRequest>>,
        }
        impl PushHttpTransport for ChannelTransport {
            fn post(&self, req: &PushHttpRequest) -> CoreResult<PushHttpResponse> {
                let _ = self.tx.lock().unwrap().send(req.clone());
                Ok(PushHttpResponse {
                    status: 200,
                    body: "ok".into(),
                })
            }
        }

        let (tx, rx) = mpsc::channel();
        let transport = Arc::new(ChannelTransport {
            tx: StdMutex::new(tx),
        });
        let notifier = Arc::new(PushApprovalNotifier::with_transport(
            PushApprovalConfig::ntfy("https://ntfy.sh/test-topic"),
            transport,
        ));
        let tmp = tempfile::tempdir().unwrap();
        let broker = ApprovalBroker::with_runtime_dir(tmp.path()).with_push_notifier(notifier);
        let args = json!({"label": "Pay $50"});

        let c1 = broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args,
                "Pay $50",
                Some(60),
                false,
            )
            .unwrap();
        let pushed = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected push for new card");
        assert!(String::from_utf8_lossy(&pushed.body).contains(&c1.card_id));

        // Duplicate lookup for the same pending card MUST NOT dispatch a second push!
        let c2 = broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args,
                "Pay $50",
                Some(60),
                false,
            )
            .unwrap();
        assert_eq!(c1.card_id, c2.card_id);
        assert!(
            rx.recv_timeout(Duration::from_millis(120)).is_err(),
            "duplicate find_or_request must not emit duplicate push notifications"
        );
    }

    #[tokio::test]
    async fn r6_pending_card_upgrades_to_passkey_and_external_client_forbids_operator_methods() {
        let tmp = tempfile::tempdir().unwrap();
        let broker = ApprovalBroker::with_runtime_dir(tmp.path());
        let args = json!({"action": "tap", "label": "Confirm"});

        // 1. Create pending card without passkey requirement.
        let c1 = broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "phone_act",
                &args,
                "Confirm",
                Some(60),
                false,
            )
            .unwrap();
        assert!(!c1.requires_passkey);
        assert!(c1.passkey_challenge_id.is_none());

        // 2. Re-requesting the identical binding under task-local `FORCE_REQUIRE_PASSKEY` MUST
        //    upgrade the existing pending card in-place to `requires_passkey = true` + challenge!
        let c2 = FORCE_REQUIRE_PASSKEY
            .scope(true, async {
                broker.find_or_request_approval_checked(
                    "s1",
                    "d1",
                    "l1",
                    "phone_act",
                    &args,
                    "Confirm",
                    Some(60),
                    false,
                )
            })
            .await
            .unwrap();
        assert_eq!(c1.card_id, c2.card_id);
        assert!(
            c2.requires_passkey,
            "existing pending card must upgrade to requires_passkey=true"
        );
        assert!(c2.passkey_challenge_id.is_some());

        // Deciding the upgraded card without a passkey assertion MUST fail closed!
        let decide_err = broker
            .decide(&c2.card_id, ApprovalDecisionKind::AllowOnce, "human", None)
            .unwrap_err();
        assert_eq!(decide_err.code(), "PASSKEY_REQUIRED");

        // 3. A card decided WITHOUT passkey cannot satisfy a caller/broker enforcing passkey!
        let args2 = json!({"action": "tap", "label": "Submit"});
        let c3 = broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "phone_act",
                &args2,
                "Submit",
                Some(60),
                false,
            )
            .unwrap();
        broker
            .decide(&c3.card_id, ApprovalDecisionKind::AllowOnce, "human", None)
            .unwrap();
        let strict_err = FORCE_REQUIRE_PASSKEY
            .scope(true, async {
                broker.enforce_approval(&c3.card_id, "s1", "d1", "l1", "phone_act", &args2)
            })
            .await
            .unwrap_err();
        assert_eq!(strict_err.code(), "PASSKEY_VERIFICATION_REQUIRED");

        // 4. External-socket agent client MUST fail closed on operator methods (`decide`, passkey mutations).
        let ext =
            ApprovalBroker::new("localhost").with_external_socket(tmp.path().join("broker.sock"));
        let err = ext
            .decide(&c1.card_id, ApprovalDecisionKind::AllowOnce, "agent", None)
            .unwrap_err();
        assert_eq!(err.code(), "EXTERNAL_BROKER_OPERATOR_FORBIDDEN");
        let err = ext.revoke_passkey("cred-1").unwrap_err();
        assert_eq!(err.code(), "EXTERNAL_BROKER_OPERATOR_FORBIDDEN");
    }

    #[test]
    fn r7_external_broker_enforces_strict_passkey_and_decide_records_passkey_verified() {
        let tmp = tempfile::tempdir().unwrap();
        let server_broker = Arc::new(
            ApprovalBroker::new("localhost").with_disk_path(tmp.path().join("approvals.json")),
        );
        let server = ExternalApprovalBrokerServer::new(
            Arc::clone(&server_broker),
            PathBuf::from("tcp://127.0.0.1:0"),
        )
        .spawn()
        .unwrap();

        // 1. Permissive operator broker issues and decides a card WITHOUT a passkey.
        let args = json!({"action": "tap", "label": "Confirm"});
        let non_pk_card = server_broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args,
                "Confirm",
                Some(60),
                false,
            )
            .unwrap();
        let decided = server_broker
            .decide(
                &non_pk_card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "human",
                None,
            )
            .unwrap();
        assert!(!decided.passkey_verified);

        // 2. Strict detached agent client (`always_require_passkey = true`) calling enforce_approval
        //    over the external socket MUST fail closed with PASSKEY_VERIFICATION_REQUIRED!
        let strict_ext = ApprovalBroker::new("localhost")
            .with_external_socket(server.endpoint().to_path_buf())
            .with_always_require_passkey(true);
        let err = strict_ext
            .enforce_approval(&non_pk_card.card_id, "s1", "d1", "l1", "tap", &args)
            .unwrap_err();
        assert_eq!(err.code(), "PASSKEY_VERIFICATION_REQUIRED");

        // 3. Real ES256 WebAuthn passkey approval sets `passkey_verified = true` and succeeds via external socket!
        let signer = Es256WebAuthnSigner::generate().unwrap();
        let spki = decode_b64url_flexible(&signer.public_key_spki_b64url()).unwrap();
        let cred = PasskeyCredential::from_public_key_bytes(
            "cred-r7",
            "localhost",
            &spki,
            Some("R7 Touch ID".into()),
        )
        .unwrap();
        server_broker.register_passkey(cred);
        let args_pk = json!({"action": "tap", "label": "Wire Transfer"});
        let pk_card = strict_ext
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args_pk,
                "Wire",
                Some(60),
                false,
            )
            .unwrap();
        assert!(pk_card.requires_passkey);
        let ch_id = pk_card.passkey_challenge_id.as_deref().unwrap();
        let ch = server_broker.get_passkey_challenge(ch_id).unwrap();
        let assertion = signer
            .sign_assertion(
                "localhost",
                &ch.challenge_id,
                &ch.challenge_b64url,
                "cred-r7",
                1,
            )
            .unwrap();
        let decided_pk = server_broker
            .decide(
                &pk_card.card_id,
                ApprovalDecisionKind::AllowOnce,
                "human",
                Some(&assertion),
            )
            .unwrap();
        assert!(decided_pk.passkey_verified);

        let outcome = strict_ext
            .enforce_approval(&pk_card.card_id, "s1", "d1", "l1", "tap", &args_pk)
            .unwrap();
        assert!(outcome.passkey_verified);
        assert_eq!(outcome.decision, ApprovalDecisionKind::AllowOnce);

        server.shutdown();
    }

    #[tokio::test]
    async fn r8_standing_grants_require_passkey_provenance_and_preupgrade_hmac_store_loads() {
        let tmp = tempfile::tempdir().unwrap();
        let store_path = tmp.path().join("approvals.json");

        // 1. Cross-version HMAC-signed store compatibility: explicitly test BOTH
        //    (a) a pre-c135020 signed store (card JSON omitting `passkey_verified` and state omitting
        //        `passkey_verified_*_grants`), AND
        //    (b) a c135020 signed store (card JSON with explicit `"passkey_verified":false`), AND
        //    (c) duplicate top-level `"state"` key smuggling & 1-byte tamper failing closed!
        let seed_broker = ApprovalBroker::new("localhost").with_disk_path(store_path.clone());
        let args = json!({"action": "tap", "label": "Confirm"});
        let seed_card = seed_broker
            .find_or_request_approval_checked(
                "s-legacy",
                "d1",
                "l1",
                "tap",
                &args,
                "Confirm",
                Some(300),
                false,
            )
            .unwrap();
        let raw_json = std::fs::read_to_string(&store_path).unwrap();
        assert!(
            !raw_json.contains("\"passkey_verified\""),
            "default passkey_verified=false must be omitted in current serializer: {raw_json}"
        );
        // (a) Reload pre-c135020 / omitted-field store cleanly.
        let reloaded_pre = ApprovalBroker::new("localhost").with_disk_path(store_path.clone());
        assert!(
            reloaded_pre
                .list_pending_checked()
                .unwrap()
                .iter()
                .any(|c| c.card_id == seed_card.card_id)
        );
        // (b) Construct a genuine c135020 pretty-printed store whose card has explicit
        //     `"passkey_verified": false` and sign its compact state bytes with the store's HMAC key!
        let seal_key = std::fs::read(tmp.path().join(APPROVAL_HMAC_KEY_FILENAME)).unwrap();
        assert_eq!(seal_key.len(), 32);
        let sign_key = hmac::Key::new(hmac::HMAC_SHA256, &seal_key);
        let compact_c135020_state = extract_compact_top_level_field(&raw_json, "state")
            .unwrap()
            .replace(
                "\"requires_passkey\":false",
                "\"requires_passkey\":false,\"passkey_verified\":false",
            );
        assert!(compact_c135020_state.contains("\"passkey_verified\":false"));
        let c135020_tag =
            hex_encode(hmac::sign(&sign_key, compact_c135020_state.as_bytes()).as_ref());
        // Pretty-print outside string literals (mimicking `serde_json::to_vec_pretty`) so colons
        // inside string literals (e.g. `"sha256:..."`) remain byte-identical.
        let mut pretty_c135020_state = String::with_capacity(compact_c135020_state.len() + 64);
        let mut in_str = false;
        let mut esc = false;
        for ch in compact_c135020_state.chars() {
            if in_str {
                pretty_c135020_state.push(ch);
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else {
                match ch {
                    '"' => {
                        in_str = true;
                        pretty_c135020_state.push(ch);
                    }
                    '{' => pretty_c135020_state.push_str("{\n  "),
                    ',' => pretty_c135020_state.push_str(",\n  "),
                    ':' => pretty_c135020_state.push_str(": "),
                    _ => pretty_c135020_state.push(ch),
                }
            }
        }
        let c135020_file = format!(
            "{{\n  \"version\": 1,\n  \"state\": {pretty_c135020_state},\n  \"hmac_sha256\": \"{c135020_tag}\"\n}}"
        );
        std::fs::write(&store_path, &c135020_file).unwrap();
        let reloaded_c135020 = ApprovalBroker::new("localhost").with_disk_path(store_path.clone());
        assert!(
            reloaded_c135020
                .list_pending_checked()
                .unwrap()
                .iter()
                .any(|c| c.card_id == seed_card.card_id),
            "c135020 store with explicit passkey_verified=false MUST authenticate and load cleanly"
        );
        // (c) Duplicate top-level `"state"` key smuggling MUST fail closed with APPROVAL_STORE_TAMPERED!
        let smuggled = format!(
            "{{\n  \"version\": 1,\n  \"state\": {pretty_c135020_state},\n  \"state\": {{\"cards\":{{}}}},\n  \"hmac_sha256\": \"{c135020_tag}\"\n}}"
        );
        std::fs::write(&store_path, &smuggled).unwrap();
        let smuggled_broker = ApprovalBroker::new("localhost").with_disk_path(store_path.clone());
        assert_eq!(
            smuggled_broker.list_pending_checked().unwrap_err().code(),
            "APPROVAL_STORE_TAMPERED"
        );
        // Restore valid c135020 file and verify 1-byte tamper still fails closed.
        std::fs::write(
            &store_path,
            c135020_file.replace("\"Confirm\"", "\"Confirm!\""),
        )
        .unwrap();
        let tampered_broker = ApprovalBroker::new("localhost").with_disk_path(store_path.clone());
        assert_eq!(
            tampered_broker.list_pending_checked().unwrap_err().code(),
            "APPROVAL_STORE_TAMPERED"
        );

        // 2. Non-passkey `AllowTask` and `AllowAlways` standing grants MUST NOT satisfy strict
        //    passkey policy locally OR over the external broker socket.
        let server_broker = Arc::new(
            ApprovalBroker::new("localhost").with_disk_path(tmp.path().join("broker.json")),
        );
        let server = ExternalApprovalBrokerServer::new(
            Arc::clone(&server_broker),
            PathBuf::from("tcp://127.0.0.1:0"),
        )
        .spawn()
        .unwrap();

        let task_card = server_broker
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args,
                "Confirm",
                Some(300),
                false,
            )
            .unwrap();
        server_broker
            .decide(
                &task_card.card_id,
                ApprovalDecisionKind::AllowTask,
                "human",
                None,
            )
            .unwrap();

        let always_card = server_broker
            .find_or_request_approval_checked(
                "s2",
                "d1",
                "l1",
                "fill_secret",
                &args,
                "Secret",
                Some(300),
                false,
            )
            .unwrap();
        server_broker
            .decide(
                &always_card.card_id,
                ApprovalDecisionKind::AllowAlways,
                "human",
                None,
            )
            .unwrap();

        // Permissive caller sees both standing grants.
        assert_eq!(
            server_broker.check_preapproved("s1", "d1", "tap"),
            Some(ApprovalDecisionKind::AllowTask)
        );
        assert_eq!(
            server_broker.check_preapproved("s-other", "d1", "fill_secret"),
            Some(ApprovalDecisionKind::AllowAlways)
        );

        // Local strict caller (`FORCE_REQUIRE_PASSKEY`) MUST reject both non-passkey standing grants!
        let local_strict_task = FORCE_REQUIRE_PASSKEY
            .scope(true, async {
                server_broker.check_preapproved("s1", "d1", "tap")
            })
            .await;
        assert_eq!(
            local_strict_task, None,
            "non-passkey AllowTask must not satisfy strict passkey"
        );
        let local_strict_always = FORCE_REQUIRE_PASSKEY
            .scope(true, async {
                server_broker.check_preapproved("s-other", "d1", "fill_secret")
            })
            .await;
        assert_eq!(
            local_strict_always, None,
            "non-passkey AllowAlways must not satisfy strict passkey"
        );

        // External strict agent client MUST also reject both non-passkey standing grants!
        let strict_ext = ApprovalBroker::new("localhost")
            .with_external_socket(server.endpoint().to_path_buf())
            .with_always_require_passkey(true);
        assert_eq!(
            strict_ext.check_preapproved("s1", "d1", "tap"),
            None,
            "external strict broker must reject non-passkey AllowTask"
        );
        assert_eq!(
            strict_ext.check_preapproved("s-other", "d1", "fill_secret"),
            None,
            "external strict broker must reject non-passkey AllowAlways"
        );

        // 3. A genuinely passkey-verified `AllowTask` / `AllowAlways` grant MUST satisfy strict callers!
        let signer = Es256WebAuthnSigner::generate().unwrap();
        let spki = decode_b64url_flexible(&signer.public_key_spki_b64url()).unwrap();
        let cred = PasskeyCredential::from_public_key_bytes(
            "cred-r8",
            "localhost",
            &spki,
            Some("R8 Touch ID".into()),
        )
        .unwrap();
        server_broker.register_passkey(cred);

        let pk_task_card = strict_ext
            .find_or_request_approval_checked(
                "s-pk",
                "d1",
                "l1",
                "tap",
                &args,
                "PK Task",
                Some(300),
                false,
            )
            .unwrap();
        let ch = server_broker
            .get_passkey_challenge(pk_task_card.passkey_challenge_id.as_deref().unwrap())
            .unwrap();
        let assertion = signer
            .sign_assertion(
                "localhost",
                &ch.challenge_id,
                &ch.challenge_b64url,
                "cred-r8",
                1,
            )
            .unwrap();
        let decided_pk = server_broker
            .decide(
                &pk_task_card.card_id,
                ApprovalDecisionKind::AllowTask,
                "human",
                Some(&assertion),
            )
            .unwrap();
        assert!(decided_pk.passkey_verified);

        assert_eq!(
            strict_ext.check_preapproved("s-pk", "d1", "tap"),
            Some(ApprovalDecisionKind::AllowTask),
            "passkey-verified AllowTask must satisfy strict external caller"
        );

        // Once a passkey is enrolled (`require_passkey_when_enrolled` default true), even a
        // permissive local caller MUST reject prior non-passkey AllowAlways grants!
        assert_eq!(
            server_broker.check_preapproved("s-other", "d1", "fill_secret"),
            None,
            "enrolling a passkey must invalidate legacy non-passkey AllowAlways standing grants"
        );

        // A passkey-verified `AllowAlways` grant MUST satisfy strict external callers across sessions!
        let pk_always_card = strict_ext
            .find_or_request_approval_checked(
                "s-pk2",
                "d1",
                "l1",
                "fill_secret",
                &args,
                "PK Always",
                Some(300),
                false,
            )
            .unwrap();
        let ch2 = server_broker
            .get_passkey_challenge(pk_always_card.passkey_challenge_id.as_deref().unwrap())
            .unwrap();
        let assertion2 = signer
            .sign_assertion(
                "localhost",
                &ch2.challenge_id,
                &ch2.challenge_b64url,
                "cred-r8",
                2,
            )
            .unwrap();
        let decided_pk2 = server_broker
            .decide(
                &pk_always_card.card_id,
                ApprovalDecisionKind::AllowAlways,
                "human",
                Some(&assertion2),
            )
            .unwrap();
        assert!(decided_pk2.passkey_verified);
        assert_eq!(
            strict_ext.check_preapproved("s-any-session", "d1", "fill_secret"),
            Some(ApprovalDecisionKind::AllowAlways),
            "passkey-verified AllowAlways must satisfy strict external caller across sessions"
        );

        server.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn c57_external_broker_defaults_to_0600_supports_socket_mode_and_enforces_peer_uids() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let broker = Arc::new(ApprovalBroker::default());

        // 1. Default socket mode MUST be 0600 (owner-only).
        let sock_default = dir.path().join("broker_default.sock");
        let server_default =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_default.clone());
        assert_eq!(server_default.socket_mode(), 0o600);
        let handle_default = server_default.spawn().unwrap();
        let mode_default = std::fs::metadata(&sock_default)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode_default, 0o600,
            "default approval broker Unix socket must be 0600"
        );
        handle_default.shutdown();

        // 2. Explicit with_socket_mode(0o660) + allowed_peer_uids allows current UID.
        let my_uid = crate::anti_self_approval::read_current_effective_uid()
            .expect("effective UID must be readable on Unix");
        let sock_allowed = dir.path().join("broker_allowed.sock");
        let server_allowed =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_allowed.clone())
                .with_socket_mode(0o660)
                .with_allowed_peer_uids(BTreeSet::from([my_uid]));
        assert_eq!(server_allowed.socket_mode(), 0o660);
        let handle_allowed = server_allowed.spawn().unwrap();
        let mode_660 = std::fs::metadata(&sock_allowed)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode_660, 0o660);
        let client_allowed = ExternalApprovalBrokerClient::new(sock_allowed);
        let listed = client_allowed.call_raw("list_cards", serde_json::json!({}));
        assert!(listed.is_ok(), "allowed UID must succeed: {listed:?}");
        handle_allowed.shutdown();

        // 3. Disallowed UID MUST fail closed with BROKER_PEER_UID_FORBIDDEN.
        let other_uid = my_uid.wrapping_add(1);
        let sock_denied = dir.path().join("broker_denied.sock");
        let handle_denied =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_denied.clone())
                .with_allowed_peer_uids(BTreeSet::from([other_uid]))
                .spawn()
                .unwrap();
        let client_denied = ExternalApprovalBrokerClient::new(sock_denied);
        let err = client_denied
            .call_raw("list_cards", serde_json::json!({}))
            .expect_err("disallowed peer UID must be rejected fail-closed");
        assert_eq!(err.code(), "BROKER_PEER_UID_FORBIDDEN");
        handle_denied.shutdown();

        // 4. Empty allowed_peer_uids set also fails closed.
        let sock_empty = dir.path().join("broker_empty.sock");
        let handle_empty =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_empty.clone())
                .with_allowed_peer_uids(BTreeSet::new())
                .spawn()
                .unwrap();
        let client_empty = ExternalApprovalBrokerClient::new(sock_empty);
        let err_empty = client_empty
            .call_raw("list_cards", serde_json::json!({}))
            .expect_err("empty allowed_peer_uids set must fail closed");
        assert_eq!(err_empty.code(), "BROKER_PEER_UID_FORBIDDEN");
        handle_empty.shutdown();

        // 5. Unconditional SO_PEERCRED default: when allowed_peer_uids is None (even with
        //    socket_mode 0660), effective Unix allowlist defaults strictly to [current_euid],
        //    preventing group-wide fail-open and bind()->chmod() TOCTOU bypasses.
        let effective_default =
            ExternalApprovalBrokerServer::resolve_effective_unix_allowed_uids(None).unwrap();
        assert_eq!(effective_default, BTreeSet::from([my_uid]));
        let sock_660_default_uid = dir.path().join("broker_660_default_uid.sock");
        let handle_660 =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_660_default_uid.clone())
                .with_socket_mode(0o660)
                .spawn()
                .unwrap();
        let client_660 = ExternalApprovalBrokerClient::new(sock_660_default_uid);
        assert!(
            client_660
                .call_raw("list_cards", serde_json::json!({}))
                .is_ok(),
            "owner EUID must still be allowed under default unconditional SO_PEERCRED"
        );
        handle_660.shutdown();

        // 6. Loopback TCP endpoint MUST reject allowed_peer_uids or non-default socket_mode
        //    before binding (BROKER_TCP_PEER_UID_UNSUPPORTED).
        let tcp_err_uid = ExternalApprovalBrokerServer::new(
            Arc::clone(&broker),
            PathBuf::from("tcp://127.0.0.1:0"),
        )
        .with_allowed_peer_uids(BTreeSet::from([my_uid]))
        .spawn()
        .err()
        .expect("TCP endpoint with allowed_peer_uids must fail before bind");
        assert_eq!(tcp_err_uid.code(), "BROKER_TCP_PEER_UID_UNSUPPORTED");

        let tcp_err_mode = ExternalApprovalBrokerServer::new(
            Arc::clone(&broker),
            PathBuf::from("tcp://127.0.0.1:0"),
        )
        .with_socket_mode(0o660)
        .spawn()
        .err()
        .expect("TCP endpoint with non-default socket_mode must fail before bind");
        assert_eq!(tcp_err_mode.code(), "BROKER_TCP_PEER_UID_UNSUPPORTED");

        // 7. Unix shutdown MUST NOT unlink a replacement listener's socket (inode check).
        let sock_replace = dir.path().join("broker_replace.sock");
        let handle_old =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_replace.clone())
                .spawn()
                .unwrap();
        // Simulate a replacement listener taking over the same path with a new inode.
        let handle_new =
            ExternalApprovalBrokerServer::new(Arc::clone(&broker), sock_replace.clone())
                .spawn()
                .unwrap();
        handle_old.shutdown();
        assert!(
            sock_replace.exists(),
            "shutting down old handle must NOT unlink replacement listener's socket"
        );
        let client_new = ExternalApprovalBrokerClient::new(sock_replace.clone());
        assert!(
            client_new
                .call_raw("list_cards", serde_json::json!({}))
                .is_ok()
        );
        handle_new.shutdown();
        assert!(
            !sock_replace.exists(),
            "shutting down owning handle must unlink its own socket"
        );
    }

    #[test]
    fn gpt_p1_scoped_one_time_card_approve_grant_mint_push_and_single_use_exchange() {
        use crate::push_approval::{
            PushApprovalConfig, PushApprovalNotifier, PushHttpRequest, PushHttpResponse,
            PushHttpTransport,
        };
        use std::sync::mpsc;

        #[derive(Debug)]
        struct ChannelTransport {
            tx: StdMutex<mpsc::Sender<PushHttpRequest>>,
        }
        impl PushHttpTransport for ChannelTransport {
            fn post(&self, req: &PushHttpRequest) -> CoreResult<PushHttpResponse> {
                let _ = self.tx.lock().unwrap().send(req.clone());
                Ok(PushHttpResponse {
                    status: 200,
                    body: "ok".into(),
                })
            }
        }

        let (tx, rx) = mpsc::channel();
        let transport = Arc::new(ChannelTransport {
            tx: StdMutex::new(tx),
        });
        let notifier = Arc::new(PushApprovalNotifier::with_transport(
            PushApprovalConfig::ntfy("https://ntfy.sh/test-topic")
                .with_approve_public_url("https://mac.tailnet.ts.net:8765")
                .with_approve_mirror_token("reusable-mirror-token-must-not-leak"),
            transport,
        ));
        let tmp = tempfile::tempdir().unwrap();
        let broker_a = ApprovalBroker::with_runtime_dir(tmp.path()).with_push_notifier(notifier);
        let broker_b = ApprovalBroker::with_runtime_dir(tmp.path());
        let args = json!({"label": "Confirm Wire"});

        let card = broker_a
            .find_or_request_approval_checked(
                "s1",
                "d1",
                "l1",
                "tap",
                &args,
                "Confirm Wire",
                Some(60),
                false,
            )
            .unwrap();

        let pushed = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected push notification");
        let click_url = pushed
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("Click"))
            .map(|(_, v)| v.as_str())
            .expect("ntfy Click header must be set");
        assert!(
            !click_url.contains("reusable-mirror-token-must-not-leak"),
            "push URL must NEVER contain reusable mirror token: {click_url}"
        );
        let prefix = format!(
            "https://mac.tailnet.ts.net:8765/approve?card_id={}#grant=",
            card.card_id
        );
        let grant = click_url
            .strip_prefix(&prefix)
            .expect("Click URL must carry #grant=<token> fragment");
        assert!(grant.len() >= 32);

        // Wrong expected_card_id must fail closed without consuming the grant.
        let wrong_card = broker_b
            .exchange_card_approve_grant(grant, Some("other-card"))
            .unwrap_err();
        assert_eq!(wrong_card.code(), "APPROVE_GRANT_INVALID");

        // Cross-process broker instance B exchanges the grant for the exact bound card_id.
        let exchanged_card_id = broker_b
            .exchange_card_approve_grant(grant, Some(&card.card_id))
            .unwrap();
        assert_eq!(exchanged_card_id, card.card_id);

        // Replay of the consumed single-use grant MUST fail closed!
        let replay = broker_b
            .exchange_card_approve_grant(grant, Some(&card.card_id))
            .unwrap_err();
        assert_eq!(replay.code(), "APPROVE_GRANT_INVALID");

        // Direct mint_card_approve_grant + unknown grant rejection.
        let grant2 = broker_a.mint_card_approve_grant(&card.card_id).unwrap();
        assert_eq!(
            broker_b.exchange_card_approve_grant(&grant2, None).unwrap(),
            card.card_id
        );
        assert_eq!(
            broker_b
                .exchange_card_approve_grant("nonexistent-grant", None)
                .unwrap_err()
                .code(),
            "APPROVE_GRANT_INVALID"
        );

        // Card with a long TTL (e.g. 3600s) MUST still have its one-tap grant capped at 600s.
        let long_card = broker_a
            .find_or_request_approval_checked(
                "s-long",
                "d1",
                "l1",
                "tap",
                &json!({"label": "Long TTL"}),
                "Long TTL",
                Some(3600),
                false,
            )
            .unwrap();
        let before_mint = now_epoch_ms();
        let long_grant = broker_a
            .mint_card_approve_grant(&long_card.card_id)
            .unwrap();
        let after_mint = now_epoch_ms();
        let long_grant_hash = hex_encode(&Sha256::digest(long_grant.as_bytes()));
        let rec_expiry = broker_a
            .state
            .lock()
            .unwrap()
            .card_approve_grants
            .get(&long_grant_hash)
            .unwrap()
            .expires_at_ms;
        assert!(
            rec_expiry <= after_mint + MAX_CARD_APPROVE_GRANT_TTL_SECS * 1000,
            "grant expiry {rec_expiry} must be capped at {MAX_CARD_APPROVE_GRANT_TTL_SECS}s independently of card TTL"
        );
        assert!(rec_expiry >= before_mint + (MAX_CARD_APPROVE_GRANT_TTL_SECS - 1) * 1000);
        assert!(rec_expiry < long_card.expires_at_ms);
    }
}
