//! Zero-touch secret injection (`SecretHandle`, `ZeroizingSecret`, `SecretProvider`).
//!
//! Ensures credentials, OTP codes, and API tokens can be filled into mobile UI
//! fields without ever appearing in LLM prompts, tool arguments, or audit logs.

use std::collections::{HashMap, HashSet};
use std::fmt;
#[cfg(unix)]
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agent_iphone_protocol::AxElement;
use agent_iphone_vision::{Bounds, UiElement};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zeroize::Zeroize;

use crate::error::{CoreError, CoreResult};

/// Environment variable specifying an optional vault CLI binary for `vault://` handles.
pub const VAULT_BIN_ENV: &str = "AGENT_IPHONE_VAULT_BIN";
/// Environment variable pointing to an operator-owned secret binding policy file (TOML or JSON).
pub const SECRET_BINDINGS_ENV: &str = "AGENT_IPHONE_SECRET_BINDINGS";
/// Default filename for operator-owned handle-to-bundle secret bindings inside `<config_dir>`.
pub const SECRET_BINDINGS_FILENAME: &str = "secret_bindings.toml";
/// Default TTL for post-`fill_secret` ephemeral value scrubbing (300 seconds).
pub const DEFAULT_EPHEMERAL_SCRUB_TTL: Duration = Duration::from_secs(300);
/// Replacement marker used when scrubbing recently filled ephemeral secrets from outputs/logs.
pub const EPHEMERAL_SCRUB_PLACEHOLDER: &str = "<redacted:ephemeral_secret>";
/// Maximum bytes read from an `fd://<N>` ephemeral secret handle (64 KiB).
#[cfg(any(unix, test))]
const MAX_FD_SECRET_BYTES: usize = 64 * 1024;
/// Maximum active entries tracked simultaneously by [`EphemeralSecretScrubber`].
const MAX_EPHEMERAL_SCRUB_ENTRIES: usize = 32;
/// Minimum character length for sliding-window partial-echo scrubbing (avoids false positives).
const EPHEMERAL_SLIDING_WINDOW_MIN_CHARS: usize = 6;
/// Minimum secret length before generating sliding windows in addition to the exact value.
const EPHEMERAL_SLIDING_WINDOW_TRIGGER_CHARS: usize = 8;

/// Opaque reference to a secret managed by a [`SecretProvider`].
///
/// Safe to pass through LLM tool calls, JSON RPC payloads, and audit logs
/// because it never contains the secret plaintext.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SecretHandle {
    /// Provider scheme or namespace (e.g. `"env"`, `"keychain"`, `"vault"`, `"memory"`).
    pub provider: String,
    /// Provider-specific key / item path (e.g. `"APP_LOGIN_PASSWORD"` or `"op://Vault/Item/password"`).
    pub key: String,
    /// Optional human-readable description for audit trails (never the secret value).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl SecretHandle {
    pub fn new(provider: impl Into<String>, key: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            key: key.into(),
            label: None,
        }
    }

    pub fn env(var_name: impl Into<String>) -> Self {
        Self::new("env", var_name)
    }

    pub fn keychain(service_and_account: impl Into<String>) -> Self {
        Self::new("keychain", service_and_account)
    }

    pub fn vault(reference: impl Into<String>) -> Self {
        Self::new("vault", reference)
    }

    pub fn op(reference: impl Into<String>) -> Self {
        let r = reference.into();
        let trimmed = r.strip_prefix("op://").unwrap_or(&r).to_string();
        Self::new("op", trimmed)
    }

    pub fn bw(item_id: impl Into<String>) -> Self {
        Self::new("bw", item_id)
    }

    pub fn bw_totp(item_id: impl Into<String>) -> Self {
        Self::new("bw-totp", item_id)
    }

    pub fn memory(key: impl Into<String>) -> Self {
        Self::new("mem", key)
    }

    pub fn fd(fd_num: u32) -> Self {
        Self::new("fd", fd_num.to_string())
    }

    /// Canonical normalized URI representation (`"<provider>://<key>"`).
    pub fn canonical_uri(&self) -> String {
        format!(
            "{}://{}",
            self.provider.trim().to_ascii_lowercase(),
            self.key.trim()
        )
    }

    /// Alias for [`SecretHandle::parse_uri`].
    pub fn parse(uri: &str) -> CoreResult<Self> {
        Self::parse_uri(uri)
    }

    /// Parse a compact URI form like `"env://MY_PASS"`, `"keychain://svc/acct"`,
    /// `"op://Vault/Item/field"`, `"bw://item_id"`, `"bw://totp/item_id"`,
    /// `"bw-totp://item_id"`, `"vault://op/item"`, or `"mem://pin"`.
    pub fn parse_uri(uri: &str) -> CoreResult<Self> {
        let trimmed = uri.trim();
        let (provider, key) = trimmed.split_once("://").ok_or_else(|| {
            CoreError::coded(
                "INVALID_SECRET_HANDLE",
                format!("Secret handle must be in '<provider>://<key>' format, got {trimmed:?}"),
            )
        })?;
        let provider = provider.trim().to_ascii_lowercase();
        let key = key.trim();
        if provider.is_empty() || key.is_empty() {
            return Err(CoreError::coded(
                "INVALID_SECRET_HANDLE",
                "Secret handle provider and key must both be non-empty.",
            ));
        }
        Ok(Self::new(provider, key))
    }

    pub fn redacted_tag(&self) -> String {
        let prov = self.provider.trim().to_ascii_lowercase();
        let key_lower = self.key.trim().to_ascii_lowercase();
        if matches!(prov.as_str(), "op" | "bw" | "bw-totp" | "vault")
            || key_lower.starts_with("op://")
            || key_lower.starts_with("bw://")
            || key_lower.starts_with("bw-totp://")
            || key_lower.starts_with("vault://")
        {
            return "[REDACTED:VAULT_URI]".to_string();
        }
        format!("<secret:{}://{}>", self.provider, self.key)
    }
}

/// Owned secret bytes that are explicitly overwritten with zeroes on [`Drop`]
/// using `black_box` + a compiler fence so the optimizer cannot elide scrubbing.
pub struct ZeroizingSecret {
    buf: Vec<u8>,
}

impl ZeroizingSecret {
    pub fn new(secret: impl Into<Vec<u8>>) -> Self {
        Self { buf: secret.into() }
    }

    pub fn from_string(secret: String) -> Self {
        Self {
            buf: secret.into_bytes(),
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub fn as_str(&self) -> CoreResult<&str> {
        std::str::from_utf8(&self.buf).map_err(|_| {
            CoreError::coded("INVALID_SECRET_UTF8", "Resolved secret is not valid UTF-8")
        })
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Explicitly scrub the underlying buffer immediately using `zeroize`.
    pub fn zeroize(&mut self) {
        self.buf.zeroize();
        self.buf.clear();
    }
}

impl Drop for ZeroizingSecret {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl fmt::Debug for ZeroizingSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ZeroizingSecret(<redacted len={}>)", self.buf.len())
    }
}

impl fmt::Display for ZeroizingSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<redacted len={}>", self.buf.len())
    }
}

/// Request payload for zero-touch secret filling (`fill_secret`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillSecretRequest {
    pub handle: SecretHandle,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub submit: bool,
    #[serde(default)]
    pub type_method: Option<String>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub approval_card_id: Option<String>,
    #[serde(default)]
    pub require_human_approval: bool,
}

/// Async provider interface for resolving [`SecretHandle`] values into [`ZeroizingSecret`].
#[async_trait]
pub trait SecretProvider: Send + Sync {
    /// Provider name (e.g. `"env"`, `"vault"`, `"keychain"`, `"composite"`).
    fn name(&self) -> &'static str;

    /// Resolve the secret handle to a zeroizing plaintext buffer.
    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret>;
}

/// Resolves `env://<VAR>` handles from process environment variables,
/// optionally restricting lookups to an explicit allowlist of variable prefixes.
#[derive(Debug, Clone, Default)]
pub struct EnvSecretProvider {
    pub allowed_prefixes: Vec<String>,
}

impl EnvSecretProvider {
    pub fn new(allowed_prefixes: Vec<String>) -> Self {
        Self { allowed_prefixes }
    }
}

#[async_trait]
impl SecretProvider for EnvSecretProvider {
    fn name(&self) -> &'static str {
        "env"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        if handle.provider != "env" {
            return Err(CoreError::coded(
                "SECRET_PROVIDER_MISMATCH",
                format!(
                    "EnvSecretProvider cannot resolve provider {:?}",
                    handle.provider
                ),
            ));
        }
        if !self.allowed_prefixes.is_empty()
            && !self
                .allowed_prefixes
                .iter()
                .any(|p| handle.key.starts_with(p))
        {
            return Err(CoreError::coded(
                "SECRET_ACCESS_DENIED",
                format!(
                    "Environment variable {:?} is not permitted by allowed_prefixes.",
                    handle.key
                ),
            ));
        }
        let val = std::env::var(&handle.key).map_err(|_| {
            CoreError::coded(
                "SECRET_NOT_FOUND",
                format!("Environment secret {:?} is not set.", handle.key),
            )
        })?;
        Ok(ZeroizingSecret::from_string(val))
    }
}

/// Subprocess specification executed by OS Keychain and CLI Vault secret providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretCommandSpec {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// Default timeout for OS Keychain and CLI Vault subprocess invocations.
pub const DEFAULT_SECRET_COMMAND_TIMEOUT: Duration = Duration::from_secs(15);

/// Output returned by [`SecretCommandRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretCommandOutput {
    pub success: bool,
    pub status_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl Drop for SecretCommandOutput {
    fn drop(&mut self) {
        self.stdout.zeroize();
    }
}

/// Injectable subprocess runner for deterministic cross-OS unit testing and production execution.
#[async_trait]
pub trait SecretCommandRunner: Send + Sync + fmt::Debug {
    async fn run(&self, spec: &SecretCommandSpec) -> Result<SecretCommandOutput, std::io::Error>;
}

/// Production subprocess runner backed by `tokio::process::Command`.
#[derive(Debug, Default, Clone)]
pub struct TokioSecretCommandRunner;

#[async_trait]
impl SecretCommandRunner for TokioSecretCommandRunner {
    async fn run(&self, spec: &SecretCommandSpec) -> Result<SecretCommandOutput, std::io::Error> {
        let mut cmd = tokio::process::Command::new(&spec.program);
        cmd.kill_on_drop(true)
            .args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        let out = tokio::time::timeout(DEFAULT_SECRET_COMMAND_TIMEOUT, cmd.output())
            .await
            .map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!(
                        "Secret command {:?} timed out after {}s",
                        spec.program,
                        DEFAULT_SECRET_COMMAND_TIMEOUT.as_secs()
                    ),
                )
            })??;
        Ok(SecretCommandOutput {
            success: out.status.success(),
            status_code: out.status.code(),
            stdout: out.stdout,
            stderr: out.stderr,
        })
    }
}

fn validate_secret_cli_arg(field: &str, value: &str) -> CoreResult<()> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(CoreError::coded(
            "INVALID_SECRET_HANDLE",
            format!("Secret {field} must be non-empty."),
        ));
    }
    if trimmed.starts_with('-') {
        return Err(CoreError::coded(
            "INVALID_SECRET_HANDLE",
            format!("Secret {field} must not start with '-' (flag injection rejected)."),
        ));
    }
    if value.chars().any(|c| c.is_ascii_control()) {
        return Err(CoreError::coded(
            "INVALID_SECRET_HANDLE",
            format!("Secret {field} must not contain ASCII control characters."),
        ));
    }
    Ok(())
}

fn trim_trailing_newlines(mut raw: Vec<u8>) -> ZeroizingSecret {
    while matches!(raw.last(), Some(b'\n' | b'\r')) {
        raw.pop();
    }
    ZeroizingSecret::new(raw)
}

/// CLI Vault adapter supporting 1Password (`op://`), Bitwarden (`bw://`, `bw://totp/`, `bw-totp://`),
/// HashiCorp Vault / custom CLI (`vault://`).
#[derive(Debug, Clone)]
pub struct CliVaultSecretProvider {
    pub binary: Option<String>,
    pub args_prefix: Vec<String>,
    pub auto_detect_vault: bool,
    runner: Arc<dyn SecretCommandRunner>,
}

impl Default for CliVaultSecretProvider {
    fn default() -> Self {
        Self {
            binary: None,
            args_prefix: vec!["read".to_string()],
            auto_detect_vault: false,
            runner: Arc::new(TokioSecretCommandRunner),
        }
    }
}

impl CliVaultSecretProvider {
    pub fn configured(binary: impl Into<String>, args_prefix: Vec<String>) -> Self {
        Self {
            binary: Some(binary.into()),
            args_prefix,
            auto_detect_vault: false,
            runner: Arc::new(TokioSecretCommandRunner),
        }
    }

    /// Construct a production-ready vault provider that resolves `op://`, `bw://`, `bw-totp://`,
    /// and auto-routes `vault://` handles (honoring `AGENT_IPHONE_VAULT_BIN` when set).
    pub fn auto_detect() -> Self {
        Self {
            binary: None,
            args_prefix: vec!["read".to_string()],
            auto_detect_vault: true,
            runner: Arc::new(TokioSecretCommandRunner),
        }
    }

    pub fn with_runner(mut self, runner: Arc<dyn SecretCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Build the exact CLI command specification for a vault/password-manager [`SecretHandle`].
    pub fn build_command(&self, handle: &SecretHandle) -> CoreResult<SecretCommandSpec> {
        match handle.provider.as_str() {
            "op" => {
                validate_secret_cli_arg("key", &handle.key)?;
                let reference = if let Some(rest) = handle.key.strip_prefix("op://") {
                    validate_secret_cli_arg("key", rest)?;
                    handle.key.clone()
                } else {
                    format!("op://{}", handle.key)
                };
                Ok(SecretCommandSpec {
                    program: "op".to_string(),
                    args: vec!["read".to_string(), reference],
                    env: Vec::new(),
                })
            }
            "bw" => {
                validate_secret_cli_arg("key", &handle.key)?;
                if let Some(item_id) = handle.key.strip_prefix("totp/") {
                    let id = item_id.trim();
                    validate_secret_cli_arg("item_id", id)?;
                    Ok(SecretCommandSpec {
                        program: "bw".to_string(),
                        args: vec!["get".to_string(), "totp".to_string(), id.to_string()],
                        env: Vec::new(),
                    })
                } else {
                    Ok(SecretCommandSpec {
                        program: "bw".to_string(),
                        args: vec![
                            "get".to_string(),
                            "password".to_string(),
                            handle.key.clone(),
                        ],
                        env: Vec::new(),
                    })
                }
            }
            "bw-totp" => {
                validate_secret_cli_arg("key", &handle.key)?;
                Ok(SecretCommandSpec {
                    program: "bw".to_string(),
                    args: vec!["get".to_string(), "totp".to_string(), handle.key.clone()],
                    env: Vec::new(),
                })
            }
            "vault" => {
                validate_secret_cli_arg("key", &handle.key)?;
                if let Some(ref bin) = self.binary {
                    let mut args = self.args_prefix.clone();
                    args.push(handle.key.clone());
                    return Ok(SecretCommandSpec {
                        program: bin.clone(),
                        args,
                        env: Vec::new(),
                    });
                }
                if let Ok(env_bin) = std::env::var(VAULT_BIN_ENV) {
                    let trimmed = env_bin.trim();
                    if !trimmed.is_empty() {
                        let args = match trimmed {
                            "op" => {
                                let reference = if let Some(rest) = handle.key.strip_prefix("op://")
                                {
                                    validate_secret_cli_arg("key", rest)?;
                                    handle.key.clone()
                                } else {
                                    format!("op://{}", handle.key)
                                };
                                vec!["read".to_string(), reference]
                            }
                            "bw" => {
                                if let Some(id) = handle.key.strip_prefix("totp/") {
                                    let id = id.trim();
                                    validate_secret_cli_arg("item_id", id)?;
                                    vec!["get".to_string(), "totp".to_string(), id.to_string()]
                                } else {
                                    vec![
                                        "get".to_string(),
                                        "password".to_string(),
                                        handle.key.clone(),
                                    ]
                                }
                            }
                            "vault" => vec![
                                "kv".to_string(),
                                "get".to_string(),
                                "-field=value".to_string(),
                                "--".to_string(),
                                handle.key.clone(),
                            ],
                            _ => {
                                let mut a = self.args_prefix.clone();
                                a.push(handle.key.clone());
                                a
                            }
                        };
                        return Ok(SecretCommandSpec {
                            program: trimmed.to_string(),
                            args,
                            env: Vec::new(),
                        });
                    }
                }
                if self.auto_detect_vault {
                    if let Some(rest) = handle.key.strip_prefix("op://") {
                        validate_secret_cli_arg("key", rest)?;
                        return Ok(SecretCommandSpec {
                            program: "op".to_string(),
                            args: vec!["read".to_string(), handle.key.clone()],
                            env: Vec::new(),
                        });
                    }
                    if let Some(rest) = handle.key.strip_prefix("op/") {
                        validate_secret_cli_arg("key", rest)?;
                        return Ok(SecretCommandSpec {
                            program: "op".to_string(),
                            args: vec!["read".to_string(), format!("op://{rest}")],
                            env: Vec::new(),
                        });
                    }
                    if let Some(rest) = handle.key.strip_prefix("bw/totp/") {
                        let id = rest.trim();
                        validate_secret_cli_arg("item_id", id)?;
                        return Ok(SecretCommandSpec {
                            program: "bw".to_string(),
                            args: vec!["get".to_string(), "totp".to_string(), id.to_string()],
                            env: Vec::new(),
                        });
                    }
                    if let Some(rest) = handle.key.strip_prefix("bw/") {
                        let id = rest.trim();
                        validate_secret_cli_arg("item_id", id)?;
                        return Ok(SecretCommandSpec {
                            program: "bw".to_string(),
                            args: vec!["get".to_string(), "password".to_string(), id.to_string()],
                            env: Vec::new(),
                        });
                    }
                    return Ok(SecretCommandSpec {
                        program: "vault".to_string(),
                        args: vec![
                            "kv".to_string(),
                            "get".to_string(),
                            "-field=value".to_string(),
                            "--".to_string(),
                            handle.key.clone(),
                        ],
                        env: Vec::new(),
                    });
                }
                Err(CoreError::with_hint(
                    "SECRET_PROVIDER_UNCONFIGURED",
                    format!(
                        "CLI Vault provider is not configured for handle {}",
                        handle.redacted_tag()
                    ),
                    "Configure CliVaultSecretProvider::configured(\"op\", vec![\"read\".into()]), set AGENT_IPHONE_VAULT_BIN, or use op://, bw://, keychain://, or env://.",
                ))
            }
            other => Err(CoreError::coded(
                "SECRET_PROVIDER_MISMATCH",
                format!("CliVaultSecretProvider cannot resolve provider {other:?}"),
            )),
        }
    }
}

#[async_trait]
impl SecretProvider for CliVaultSecretProvider {
    fn name(&self) -> &'static str {
        "vault"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        let spec = self.build_command(handle)?;
        let mut out = self.runner.run(&spec).await.map_err(|e| {
            let code = match e.kind() {
                std::io::ErrorKind::TimedOut => "SECRET_TIMEOUT",
                std::io::ErrorKind::NotFound => "SECRET_VAULT_UNAVAILABLE",
                _ => "SECRET_VAULT_EXEC_FAILED",
            };
            CoreError::coded(
                code,
                format!("Failed to invoke vault CLI {:?}: {e}", spec.program),
            )
        })?;
        if !out.success {
            return Err(CoreError::coded(
                "SECRET_NOT_FOUND",
                format!(
                    "Vault CLI {:?} exited with status {:?} for {}",
                    spec.program,
                    out.status_code,
                    handle.redacted_tag()
                ),
            ));
        }
        let secret = trim_trailing_newlines(std::mem::take(&mut out.stdout));
        if secret.is_empty() || secret.as_bytes().iter().all(u8::is_ascii_whitespace) {
            return Err(CoreError::coded(
                "SECRET_EMPTY",
                format!(
                    "Vault CLI {:?} returned an empty secret for {}",
                    spec.program,
                    handle.redacted_tag()
                ),
            ));
        }
        Ok(secret)
    }
}

/// Target operating system backend for [`KeychainSecretProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeychainOs {
    MacOs,
    Linux,
    Windows,
}

impl KeychainOs {
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }
}

/// PowerShell script reading Windows PasswordVault using environment variables
/// (`AGENT_IPHONE_KC_SVC`, `AGENT_IPHONE_KC_ACC`) without any string interpolation.
const WINDOWS_KEYCHAIN_PS_SCRIPT: &str = "\
$ErrorActionPreference = 'Stop'; \
$svc = $env:AGENT_IPHONE_KC_SVC; \
$acc = $env:AGENT_IPHONE_KC_ACC; \
if ([string]::IsNullOrEmpty($svc) -or [string]::IsNullOrEmpty($acc)) { exit 2 }; \
try { \
  [void][Windows.Security.Credentials.PasswordVault,Windows.Security.Credentials,ContentType=WindowsRuntime]; \
  $vault = New-Object Windows.Security.Credentials.PasswordVault; \
  $cred = $vault.Retrieve($svc, $acc); \
  $cred.RetrievePassword(); \
  [Console]::Out.Write($cred.Password); \
  exit 0; \
} catch { \
  exit 1; \
}";

/// Cross-OS Keychain secret provider:
/// - macOS: `security find-generic-password -s <service> -a <account> -w`
/// - Linux: `secret-tool lookup service <service> account <account>`
/// - Windows: `powershell -NoProfile -NonInteractive -Command ...` reading PasswordVault
///   via child environment variables `AGENT_IPHONE_KC_SVC` and `AGENT_IPHONE_KC_ACC`.
#[derive(Debug, Clone)]
pub struct KeychainSecretProvider {
    pub service_namespace: String,
    pub enabled: bool,
    target_os: KeychainOs,
    runner: Arc<dyn SecretCommandRunner>,
}

impl Default for KeychainSecretProvider {
    fn default() -> Self {
        Self::enabled_default("agent-iphone")
    }
}

impl KeychainSecretProvider {
    pub fn new(service_namespace: impl Into<String>, enabled: bool) -> Self {
        Self {
            service_namespace: service_namespace.into(),
            enabled,
            target_os: KeychainOs::current(),
            runner: Arc::new(TokioSecretCommandRunner),
        }
    }

    pub fn enabled_default(service_namespace: impl Into<String>) -> Self {
        Self::new(service_namespace, true)
    }

    pub fn with_runner(mut self, runner: Arc<dyn SecretCommandRunner>) -> Self {
        self.runner = runner;
        self
    }

    pub fn with_target_os(mut self, os: KeychainOs) -> Self {
        self.target_os = os;
        self
    }

    /// Parse `handle.key` into `(service, account)`.
    ///
    /// Accepts either `"service/account"` or `"account"` (using `self.service_namespace` or `"agent-iphone"`).
    pub fn parse_service_account(&self, key: &str) -> CoreResult<(String, String)> {
        if key.chars().any(|c| c.is_ascii_control()) {
            return Err(CoreError::coded(
                "INVALID_SECRET_HANDLE",
                "Keychain secret key must not contain ASCII control characters.",
            ));
        }
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return Err(CoreError::coded(
                "INVALID_SECRET_HANDLE",
                "Keychain secret key must be non-empty.",
            ));
        }
        if let Some((svc, acct)) = trimmed.split_once('/') {
            let svc = svc.trim();
            let acct = acct.trim();
            if svc.is_empty() || acct.is_empty() {
                return Err(CoreError::coded(
                    "INVALID_SECRET_HANDLE",
                    "Keychain handle 'keychain://<service>/<account>' requires non-empty service and account.",
                ));
            }
            validate_secret_cli_arg("service", svc)?;
            validate_secret_cli_arg("account", acct)?;
            Ok((svc.to_string(), acct.to_string()))
        } else {
            let default_svc = if self.service_namespace.trim().is_empty() {
                "agent-iphone"
            } else {
                self.service_namespace.trim()
            };
            validate_secret_cli_arg("service", default_svc)?;
            validate_secret_cli_arg("account", trimmed)?;
            Ok((default_svc.to_string(), trimmed.to_string()))
        }
    }

    /// Construct the exact OS command specification for looking up `handle` on `os`.
    pub fn build_command(
        &self,
        os: KeychainOs,
        handle: &SecretHandle,
    ) -> CoreResult<SecretCommandSpec> {
        let (service, account) = self.parse_service_account(&handle.key)?;
        match os {
            KeychainOs::MacOs => Ok(SecretCommandSpec {
                program: "security".to_string(),
                args: vec![
                    "find-generic-password".to_string(),
                    "-s".to_string(),
                    service,
                    "-a".to_string(),
                    account,
                    "-w".to_string(),
                ],
                env: Vec::new(),
            }),
            KeychainOs::Linux => Ok(SecretCommandSpec {
                program: "secret-tool".to_string(),
                args: vec![
                    "lookup".to_string(),
                    "service".to_string(),
                    service,
                    "account".to_string(),
                    account,
                ],
                env: Vec::new(),
            }),
            KeychainOs::Windows => Ok(SecretCommandSpec {
                program: "powershell".to_string(),
                args: vec![
                    "-NoProfile".to_string(),
                    "-NonInteractive".to_string(),
                    "-Command".to_string(),
                    WINDOWS_KEYCHAIN_PS_SCRIPT.to_string(),
                ],
                env: vec![
                    ("AGENT_IPHONE_KC_SVC".to_string(), service),
                    ("AGENT_IPHONE_KC_ACC".to_string(), account),
                ],
            }),
        }
    }
}

#[async_trait]
impl SecretProvider for KeychainSecretProvider {
    fn name(&self) -> &'static str {
        "keychain"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        if handle.provider != "keychain" {
            return Err(CoreError::coded(
                "SECRET_PROVIDER_MISMATCH",
                format!(
                    "KeychainSecretProvider cannot resolve provider {:?}",
                    handle.provider
                ),
            ));
        }
        if !self.enabled {
            return Err(CoreError::with_hint(
                "SECRET_PROVIDER_UNCONFIGURED",
                format!(
                    "OS Keychain secret provider is disabled for handle {}",
                    handle.redacted_tag()
                ),
                "Enable KeychainSecretProvider or resolve secrets via EnvSecretProvider.",
            ));
        }
        let spec = self.build_command(self.target_os, handle)?;
        let mut out = self.runner.run(&spec).await.map_err(|e| {
            let code = if e.kind() == std::io::ErrorKind::TimedOut {
                "SECRET_TIMEOUT"
            } else {
                "KEYCHAIN_BACKEND_UNAVAILABLE"
            };
            CoreError::coded(
                code,
                format!("OS Keychain backend {:?} failed: {e}", spec.program),
            )
        })?;
        if !out.success {
            return Err(CoreError::coded(
                "SECRET_NOT_FOUND",
                format!(
                    "Keychain entry {} not found (backend {:?} exited with status {:?}).",
                    handle.redacted_tag(),
                    spec.program,
                    out.status_code
                ),
            ));
        }
        let secret = trim_trailing_newlines(std::mem::take(&mut out.stdout));
        if secret.is_empty() || secret.as_bytes().iter().all(u8::is_ascii_whitespace) {
            return Err(CoreError::coded(
                "SECRET_EMPTY",
                format!(
                    "Keychain backend {:?} returned an empty secret for {}",
                    spec.program,
                    handle.redacted_tag()
                ),
            ));
        }
        Ok(secret)
    }
}

/// Injectable reader for `fd://<N>` secret handles (zero `unsafe` code; supports cross-OS tests).
pub trait FdSecretReader: Send + Sync + fmt::Debug {
    fn read_fd(&self, fd: u32) -> Result<Vec<u8>, std::io::Error>;
}

/// Safe pure-Rust OS file-descriptor reader using `/dev/fd/<N>` (macOS/Linux) with
/// `/proc/self/fd/<N>` fallback on Linux. Uses zero `unsafe` code and bounds reads to 64 KiB.
#[derive(Debug, Default, Clone)]
pub struct OsFdSecretReader;

impl FdSecretReader for OsFdSecretReader {
    fn read_fd(&self, fd: u32) -> Result<Vec<u8>, std::io::Error> {
        #[cfg(unix)]
        {
            let candidates = [format!("/dev/fd/{fd}"), format!("/proc/self/fd/{fd}")];
            let mut last_err: Option<std::io::Error> = None;
            for path in &candidates {
                match std::fs::OpenOptions::new().read(true).open(path) {
                    Ok(file) => {
                        let mut buf = Vec::new();
                        file.take((MAX_FD_SECRET_BYTES + 1) as u64)
                            .read_to_end(&mut buf)?;
                        if buf.len() > MAX_FD_SECRET_BYTES {
                            buf.zeroize();
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "fd://{fd} secret exceeds maximum {MAX_FD_SECRET_BYTES} bytes"
                                ),
                            ));
                        }
                        return Ok(buf);
                    }
                    Err(e) => {
                        last_err = Some(e);
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("file descriptor {fd} unavailable"),
                )
            }))
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "fd:// secret handles are only supported on Unix platforms",
            ))
        }
    }
}

/// Read-once `fd://<N>` ephemeral secret provider (zero `/proc/<pid>/environ` exposure).
///
/// Rejects standard descriptors (`0`, `1`, `2`) and refuses replay once an FD has been read.
#[derive(Debug, Clone)]
pub struct FdSecretProvider {
    reader: Arc<dyn FdSecretReader>,
    consumed_fds: Arc<Mutex<HashSet<u32>>>,
}

impl Default for FdSecretProvider {
    fn default() -> Self {
        Self {
            reader: Arc::new(OsFdSecretReader),
            consumed_fds: Arc::new(Mutex::new(HashSet::new())),
        }
    }
}

impl FdSecretProvider {
    pub fn with_reader(reader: Arc<dyn FdSecretReader>) -> Self {
        Self {
            reader,
            consumed_fds: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    pub fn parse_fd_number(raw: &str) -> CoreResult<u32> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return Err(CoreError::coded(
                "INVALID_SECRET_HANDLE",
                format!("Invalid fd:// secret handle {raw:?}: expected positive integer >= 3."),
            ));
        }
        let fd: u32 = trimmed.parse().map_err(|_| {
            CoreError::coded(
                "INVALID_SECRET_HANDLE",
                format!("Invalid fd:// secret handle {raw:?}: integer overflow."),
            )
        })?;
        if fd < 3 {
            return Err(CoreError::coded(
                "INVALID_SECRET_HANDLE",
                format!(
                    "Refusing fd://{fd}: standard descriptors 0/1/2 cannot be used as secret handles."
                ),
            ));
        }
        Ok(fd)
    }
}

#[async_trait]
impl SecretProvider for FdSecretProvider {
    fn name(&self) -> &'static str {
        "fd"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        if handle.provider != "fd" {
            return Err(CoreError::coded(
                "SECRET_PROVIDER_MISMATCH",
                format!(
                    "FdSecretProvider cannot resolve provider {:?}",
                    handle.provider
                ),
            ));
        }
        let fd = Self::parse_fd_number(&handle.key)?;
        {
            let mut consumed = self.consumed_fds.lock().unwrap_or_else(|e| e.into_inner());
            if !consumed.insert(fd) {
                return Err(CoreError::coded(
                    "SECRET_FD_ALREADY_CONSUMED",
                    format!(
                        "Ephemeral secret handle fd://{fd} has already been consumed (read-once)."
                    ),
                ));
            }
        }
        let reader = Arc::clone(&self.reader);
        let read_res = tokio::task::spawn_blocking(move || reader.read_fd(fd))
            .await
            .map_err(|e| {
                CoreError::coded("SECRET_FD_READ_FAILED", format!("fd task failed: {e}"))
            })?;
        let raw = match read_res {
            Ok(bytes) => bytes,
            Err(err) => {
                let code = match err.kind() {
                    std::io::ErrorKind::NotFound => "SECRET_NOT_FOUND",
                    std::io::ErrorKind::Unsupported => "SECRET_PROVIDER_UNSUPPORTED",
                    _ => "SECRET_FD_READ_FAILED",
                };
                return Err(CoreError::coded(
                    code,
                    format!("Failed to read ephemeral secret from fd://{fd}: {err}"),
                ));
            }
        };
        let secret = trim_trailing_newlines(raw);
        if secret.is_empty() || secret.as_bytes().iter().all(u8::is_ascii_whitespace) {
            return Err(CoreError::coded(
                "SECRET_EMPTY",
                format!("Ephemeral secret handle fd://{fd} returned empty data."),
            ));
        }
        Ok(secret)
    }
}

/// Returns `true` if `el` represents an iOS secure/password/OTP text input element.
pub fn is_secure_or_otp_ax_element(el: &AxElement) -> bool {
    let role_lower = el.role.trim().to_ascii_lowercase();
    if role_lower.contains("secure")
        || role_lower == "axsecuretextfield"
        || role_lower == "secure_text_field"
        || role_lower == "securetextfield"
    {
        return true;
    }
    if el.traits.iter().any(|t| {
        let tl = t.trim().to_ascii_lowercase();
        tl.contains("secure") || tl.contains("password") || tl.contains("onetimecode")
    }) {
        return true;
    }
    let text_field_like = role_lower.contains("text")
        || role_lower.contains("field")
        || role_lower.contains("input")
        || role_lower.contains("search");
    if text_field_like {
        let meta_match = [
            el.identifier.as_deref(),
            el.label.as_deref(),
            el.hint.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|s| {
            let low = s.to_ascii_lowercase();
            [
                "password",
                "passcode",
                "passwd",
                "onetimecode",
                "one-time-code",
                "otp",
                "2fa",
                "mfa",
                "verification",
                "security code",
                "pin",
                "비밀번호",
                "암호",
                "인증번호",
            ]
            .iter()
            .any(|kw| low.contains(kw))
        });
        if meta_match {
            return true;
        }
    }
    if let Some(ref obj) = el.raw {
        if obj
            .get("secure")
            .or_else(|| obj.get("isSecure"))
            .or_else(|| obj.get("is_secure"))
            .or_else(|| obj.get("password"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            return true;
        }
        if obj
            .get("textContentType")
            .or_else(|| obj.get("text_content_type"))
            .and_then(Value::as_str)
            .is_some_and(|ct| {
                let low = ct.to_ascii_lowercase();
                low.contains("password") || low.contains("onetimecode")
            })
        {
            return true;
        }
    }
    false
}

/// Operator-owned scope constraining which iOS bundle IDs and UI fields may receive a secret (`B-P0-2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretAccessScope {
    /// Allowed iOS bundle IDs (exact match or trailing `.` / `*` prefix, case-insensitive).
    #[serde(default)]
    pub allowed_bundle_ids: Vec<String>,
    /// When `true` and `allowed_bundle_ids` is empty, permits any non-blocked bundle ID.
    #[serde(default)]
    pub allow_any_non_sensitive: bool,
    /// Require the focused/visible target AX element to be a secure/password/OTP field unless
    /// an out-of-band operator approval card explicitly overrides it.
    #[serde(default = "default_true")]
    pub require_secure_field: bool,
    /// Opt-in operator-configured blocked bundle ID prefixes (zero hardcoded financial blocklists).
    #[serde(default)]
    pub blocked_bundle_prefixes: Vec<String>,
}

const fn default_true() -> bool {
    true
}

impl Default for SecretAccessScope {
    fn default() -> Self {
        Self {
            allowed_bundle_ids: Vec::new(),
            allow_any_non_sensitive: false,
            require_secure_field: true,
            blocked_bundle_prefixes: Vec::new(),
        }
    }
}

impl SecretAccessScope {
    fn match_blocked_bundle(&self, fg_lower: &str) -> Option<String> {
        self.blocked_bundle_prefixes
            .iter()
            .map(|p| p.trim().to_ascii_lowercase())
            .find(|p| !p.is_empty() && fg_lower.starts_with(p.as_str()))
    }

    pub fn is_bundle_allowlisted(&self, fg_bundle: &str) -> bool {
        let fg = fg_bundle.trim().to_ascii_lowercase();
        if fg.is_empty() {
            return false;
        }
        self.allowed_bundle_ids.iter().any(|allowed| {
            let pat = allowed.trim().to_ascii_lowercase();
            if pat.is_empty() {
                return false;
            }
            if pat == "*" {
                return true;
            }
            if let Some(prefix) = pat.strip_suffix('*') {
                fg.starts_with(prefix)
            } else if pat.ends_with('.') {
                fg.starts_with(&pat)
            } else {
                fg == pat
            }
        })
    }

    /// Validate that `foreground_bundle` is permitted for secret injection under this scope.
    pub fn validate_bundle(&self, foreground_bundle: Option<&str>) -> CoreResult<()> {
        let fg_raw = foreground_bundle.map(str::trim).unwrap_or("");
        let fg = fg_raw.to_ascii_lowercase();
        if fg.is_empty() {
            return Err(CoreError::with_details(
                "SECRET_SCOPE_DENIED",
                "Cannot inject secret when foreground bundle ID is unknown.",
                Some("Focus the target app and re-observe before calling fill_secret.".into()),
                serde_json::json!({ "foreground_bundle": foreground_bundle }),
            ));
        }
        if let Some(matched) = self.match_blocked_bundle(&fg) {
            return Err(CoreError::with_details(
                "SECRET_SCOPE_DENIED",
                format!(
                    "Secret injection is refused inside operator-blocked bundle {fg_raw:?} (matched {matched:?})."
                ),
                Some(
                    "Update operator secret_bindings.toml blocked_bundle_prefixes to permit this bundle ID."
                        .into(),
                ),
                serde_json::json!({
                    "foreground_bundle": fg_raw,
                    "matched_prefix": matched,
                }),
            ));
        }
        if !self.allowed_bundle_ids.is_empty() {
            if !self.is_bundle_allowlisted(&fg) {
                return Err(CoreError::with_details(
                    "SECRET_SCOPE_DENIED",
                    format!(
                        "Foreground bundle {fg_raw:?} is outside operator-bound SecretAccessScope.allowed_bundle_ids."
                    ),
                    Some(
                        "Update operator secret_bindings.toml to authorize this bundle ID.".into(),
                    ),
                    serde_json::json!({
                        "foreground_bundle": fg_raw,
                        "allowed_bundle_ids": self.allowed_bundle_ids,
                    }),
                ));
            }
            return Ok(());
        }
        if !self.allow_any_non_sensitive {
            return Err(CoreError::with_details(
                "SECRET_SCOPE_DENIED",
                format!(
                    "SecretAccessScope denies {fg_raw:?}: configure allowed_bundle_ids or allow_any_non_sensitive=true."
                ),
                None,
                serde_json::json!({ "foreground_bundle": fg_raw }),
            ));
        }
        Ok(())
    }

    /// Verify the focused (or visible) AX element is a secure/password/OTP field when
    /// `require_secure_field` is enabled and no operator approval card overrides it.
    pub fn validate_secure_field(
        &self,
        ax_elements: &[AxElement],
        human_approved: bool,
    ) -> CoreResult<()> {
        if !self.require_secure_field || human_approved {
            return Ok(());
        }
        let focused: Vec<&AxElement> = ax_elements.iter().filter(|e| e.focused).collect();
        if !focused.is_empty() {
            if focused.iter().any(|e| is_secure_or_otp_ax_element(e)) {
                return Ok(());
            }
            let roles: Vec<&str> = focused.iter().map(|e| e.role.as_str()).collect();
            return Err(CoreError::with_details(
                "SECRET_FIELD_NOT_SECURE",
                format!(
                    "Focused element (roles={roles:?}) is not a secure/password/OTP text field; refusing fill_secret."
                ),
                Some(
                    "Focus an AXSecureTextField/password/OTP field or provide an operator approval card."
                        .into(),
                ),
                serde_json::json!({ "focused_roles": roles }),
            ));
        }
        if ax_elements.iter().any(is_secure_or_otp_ax_element) {
            return Ok(());
        }
        Err(CoreError::with_details(
            "SECRET_FIELD_NOT_SECURE",
            "No secure/password/OTP AX text field detected on screen; refusing fill_secret under SecretAccessScope.",
            Some(
                "Focus an AXSecureTextField/password/OTP field or provide an operator approval card."
                    .into(),
            ),
            serde_json::json!({ "ax_element_count": ax_elements.len() }),
        ))
    }
}

/// Operator-owned handle-to-app secret binding policy (`<config_dir>/secret_bindings.toml` or JSON).
///
/// Always loaded from host operator config (never supplied by untrusted agent tool args) so a
/// prompt-injected agent cannot redirect `op://Vault/Bank/password` into Messages or Notes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OperatorSecretBindings {
    /// Handle pattern (`"op://Vault/Bank/password"`, `"op://Vault/Bank/*"`, or `"*"`) -> scope.
    #[serde(default)]
    pub bindings: HashMap<String, SecretAccessScope>,
    /// Optional fallback scope when no handle pattern matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_scope: Option<SecretAccessScope>,
    /// When `true`, any handle lacking an explicit rule in `bindings` is denied fail-closed.
    #[serde(default)]
    pub fail_closed_unlisted: bool,
}

impl OperatorSecretBindings {
    pub fn is_enforced(&self) -> bool {
        !self.bindings.is_empty() || self.default_scope.is_some() || self.fail_closed_unlisted
    }

    pub fn with_binding(
        mut self,
        handle_pattern: impl Into<String>,
        scope: SecretAccessScope,
    ) -> Self {
        self.bindings.insert(handle_pattern.into(), scope);
        self
    }

    pub fn with_default_scope(mut self, scope: SecretAccessScope) -> Self {
        self.default_scope = Some(scope);
        self
    }

    /// Resolve the most specific [`SecretAccessScope`] matching `handle` (exact URI > longest
    /// wildcard prefix > `"*"` > `default_scope`).
    pub fn resolve_scope(&self, handle: &SecretHandle) -> Option<&SecretAccessScope> {
        let uri = handle.canonical_uri().to_ascii_lowercase();
        let mut best: Option<(usize, &SecretAccessScope)> = None;
        for (pattern, scope) in &self.bindings {
            let pat = pattern.trim().to_ascii_lowercase();
            if pat.is_empty() {
                continue;
            }
            if pat == uri {
                return Some(scope);
            }
            if pat == "*" {
                if best.is_none() {
                    best = Some((0, scope));
                }
            } else if let Some(prefix) = pat.strip_suffix('*')
                && uri.starts_with(prefix)
            {
                let specificity = prefix.len().saturating_add(1);
                if best.is_none_or(|(prev, _)| specificity > prev) {
                    best = Some((specificity, scope));
                }
            }
        }
        best.map(|(_, s)| s).or(self.default_scope.as_ref())
    }

    /// Enforce operator-bound [`SecretAccessScope`] rules when configured.
    ///
    /// When no operator `secret_bindings.toml` is configured, no hardcoded bundle or OS-auth
    /// surface blocklist is enforced so agents can inject secrets into any foreground surface
    /// (including `com.apple.springboard` / `com.apple.authkitui` sheets).
    pub fn validate_injection(
        &self,
        handle: &SecretHandle,
        foreground_bundle: Option<&str>,
        ax_elements: &[AxElement],
        human_approved: bool,
    ) -> CoreResult<()> {
        if !self.is_enforced() {
            return Ok(());
        }

        let Some(scope) = self.resolve_scope(handle) else {
            return Err(CoreError::with_details(
                "SECRET_SCOPE_DENIED",
                format!(
                    "No operator SecretAccessScope binding authorizes handle {} (fail-closed).",
                    handle.redacted_tag()
                ),
                Some("Add a binding entry in operator secret_bindings.toml.".into()),
                serde_json::json!({ "handle": handle.redacted_tag() }),
            ));
        };

        scope.validate_bundle(foreground_bundle)?;
        scope.validate_secure_field(ax_elements, human_approved)?;
        Ok(())
    }

    /// Load operator-owned secret bindings from `AGENT_IPHONE_SECRET_BINDINGS` (if set) or
    /// `<config_dir>/secret_bindings.toml` (if present). Refuses symlinks and world-writable files.
    pub fn load_from_env_or_config(config_dir: Option<&Path>) -> CoreResult<Self> {
        let path_opt: Option<PathBuf> = std::env::var(SECRET_BINDINGS_ENV)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                config_dir
                    .map(|d| d.join(SECRET_BINDINGS_FILENAME))
                    .filter(|p| p.exists() || std::fs::symlink_metadata(p).is_ok())
            });
        let Some(path) = path_opt else {
            return Ok(Self::default());
        };
        Self::load_from_path(&path)
    }

    /// Load operator-owned secret bindings from a JSON or simple TOML file, rejecting symlinks
    /// and world-writable permissions on Unix.
    pub fn load_from_path(path: &Path) -> CoreResult<Self> {
        let meta = std::fs::symlink_metadata(path).map_err(|e| {
            CoreError::coded(
                "SECRET_BINDINGS_INVALID",
                format!(
                    "Failed to stat secret bindings file {}: {e}",
                    path.display()
                ),
            )
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(CoreError::coded(
                "SECRET_BINDINGS_INVALID",
                format!(
                    "Refusing secret bindings path {}: must be a regular non-symlink file.",
                    path.display()
                ),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode();
            if mode & 0o002 != 0 {
                return Err(CoreError::coded(
                    "SECRET_BINDINGS_INVALID",
                    format!(
                        "Refusing world-writable secret bindings file {} (mode {:04o}); chmod 0600.",
                        path.display(),
                        mode & 0o777
                    ),
                ));
            }
        }
        let raw = std::fs::read_to_string(path).map_err(|e| {
            CoreError::coded(
                "SECRET_BINDINGS_INVALID",
                format!(
                    "Failed to read secret bindings file {}: {e}",
                    path.display()
                ),
            )
        })?;
        let trimmed = raw.trim();
        if trimmed.starts_with('{') {
            serde_json::from_str::<Self>(trimmed).map_err(|e| {
                CoreError::coded(
                    "SECRET_BINDINGS_INVALID",
                    format!(
                        "Invalid JSON in secret bindings file {}: {e}",
                        path.display()
                    ),
                )
            })
        } else {
            Self::parse_toml(trimmed)
        }
    }

    /// Zero-dependency parser for operator `secret_bindings.toml` supporting:
    /// - top-level `fail_closed_unlisted = true|false`
    /// - `[default_scope]` section
    /// - `[bindings."<handle-uri>"]` sections with `allowed_bundle_ids = [...]`,
    ///   `blocked_bundle_prefixes = [...]`, `require_secure_field = true|false`,
    ///   `allow_any_non_sensitive = true|false`.
    pub fn parse_toml(input: &str) -> CoreResult<Self> {
        enum Section {
            Root,
            DefaultScope,
            Binding(String),
        }

        let mut out = Self::default();
        let mut section = Section::Root;

        let parse_bool = |raw: &str, key: &str| -> CoreResult<bool> {
            match raw.trim() {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(CoreError::coded(
                    "SECRET_BINDINGS_INVALID",
                    format!("Expected boolean for {key:?}, got {other:?}"),
                )),
            }
        };

        let parse_str_array = |raw: &str, key: &str| -> CoreResult<Vec<String>> {
            serde_json::from_str::<Vec<String>>(raw.trim()).map_err(|e| {
                CoreError::coded(
                    "SECRET_BINDINGS_INVALID",
                    format!("Expected string array for {key:?}: {e}"),
                )
            })
        };

        for (idx, raw_line) in input.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let header = line[1..line.len() - 1].trim();
                if header == "default_scope" {
                    out.default_scope
                        .get_or_insert_with(SecretAccessScope::default);
                    section = Section::DefaultScope;
                } else if let Some(rest) = header.strip_prefix("bindings.") {
                    let pat = rest.trim().trim_matches('"').trim_matches('\'').to_string();
                    if pat.is_empty() {
                        return Err(CoreError::coded(
                            "SECRET_BINDINGS_INVALID",
                            format!("Empty handle binding pattern at line {}", idx + 1),
                        ));
                    }
                    out.bindings.entry(pat.clone()).or_default();
                    section = Section::Binding(pat);
                } else {
                    return Err(CoreError::coded(
                        "SECRET_BINDINGS_INVALID",
                        format!("Unknown section [{header}] at line {}", idx + 1),
                    ));
                }
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(CoreError::coded(
                    "SECRET_BINDINGS_INVALID",
                    format!("Expected key = value at line {}", idx + 1),
                ));
            };
            let key = k.trim();
            let val = v.trim();
            match &section {
                Section::Root => match key {
                    "fail_closed_unlisted" => {
                        out.fail_closed_unlisted = parse_bool(val, key)?;
                    }
                    other => {
                        return Err(CoreError::coded(
                            "SECRET_BINDINGS_INVALID",
                            format!("Unknown root key {other:?} at line {}", idx + 1),
                        ));
                    }
                },
                Section::DefaultScope => {
                    let scope = out
                        .default_scope
                        .get_or_insert_with(SecretAccessScope::default);
                    match key {
                        "allowed_bundle_ids" => {
                            scope.allowed_bundle_ids = parse_str_array(val, key)?;
                        }
                        "blocked_bundle_prefixes" => {
                            scope.blocked_bundle_prefixes = parse_str_array(val, key)?;
                        }
                        "require_secure_field" => {
                            scope.require_secure_field = parse_bool(val, key)?;
                        }
                        "allow_any_non_sensitive" => {
                            scope.allow_any_non_sensitive = parse_bool(val, key)?;
                        }
                        other => {
                            return Err(CoreError::coded(
                                "SECRET_BINDINGS_INVALID",
                                format!("Unknown default_scope key {other:?} at line {}", idx + 1),
                            ));
                        }
                    }
                }
                Section::Binding(pat) => {
                    let scope = out.bindings.entry(pat.clone()).or_default();
                    match key {
                        "allowed_bundle_ids" => {
                            scope.allowed_bundle_ids = parse_str_array(val, key)?;
                        }
                        "blocked_bundle_prefixes" => {
                            scope.blocked_bundle_prefixes = parse_str_array(val, key)?;
                        }
                        "require_secure_field" => {
                            scope.require_secure_field = parse_bool(val, key)?;
                        }
                        "allow_any_non_sensitive" => {
                            scope.allow_any_non_sensitive = parse_bool(val, key)?;
                        }
                        other => {
                            return Err(CoreError::coded(
                                "SECRET_BINDINGS_INVALID",
                                format!("Unknown binding key {other:?} at line {}", idx + 1),
                            ));
                        }
                    }
                }
            }
        }

        Ok(out)
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

struct EphemeralScrubEntry {
    exact: ZeroizingSecret,
    windows: Vec<ZeroizingSecret>,
    expires_at: Instant,
}

impl Drop for EphemeralScrubEntry {
    fn drop(&mut self) {
        self.exact.zeroize();
        for w in &mut self.windows {
            w.zeroize();
        }
    }
}

/// Bounded, daemon-memory-only post-`fill_secret` ephemeral value scrubber (`B-P0-2` / R15 #7).
///
/// Tracks exact recently filled secrets (plus 6-character sliding windows for secrets >= 8 chars)
/// in zeroizing memory for a short TTL (default 300s), scrubbing any accidental echo from follow-up
/// `observe()`, AX trees, OCR elements, syslog lines, and trajectory JSON — never persisted to disk.
pub struct EphemeralSecretScrubber {
    default_ttl: Duration,
    entries: Mutex<Vec<EphemeralScrubEntry>>,
    active_count: AtomicUsize,
}

impl Default for EphemeralSecretScrubber {
    fn default() -> Self {
        Self::new(DEFAULT_EPHEMERAL_SCRUB_TTL)
    }
}

impl fmt::Debug for EphemeralSecretScrubber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "EphemeralSecretScrubber(active_entries={})",
            self.active_count.load(Ordering::Relaxed)
        )
    }
}

impl EphemeralSecretScrubber {
    pub fn new(default_ttl: Duration) -> Self {
        Self {
            default_ttl,
            entries: Mutex::new(Vec::new()),
            active_count: AtomicUsize::new(0),
        }
    }

    /// O(1) lock-free fast check returning `true` when no ephemeral secrets are active.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_count.load(Ordering::Acquire) == 0
    }

    pub fn register(&self, secret: &str) {
        self.register_with_ttl(secret, self.default_ttl);
    }

    pub fn register_with_ttl(&self, secret: &str, ttl: Duration) {
        if secret.len() < 3 || ttl.is_zero() {
            return;
        }
        let now = Instant::now();
        let expires_at = now + ttl;
        let chars: Vec<char> = secret.chars().collect();
        let mut windows = Vec::new();
        if chars.len() >= EPHEMERAL_SLIDING_WINDOW_TRIGGER_CHARS {
            // Bounded non-overlapping + tail 6-char windows to catch partial reveal / split OCR
            // while keeping matching fast and avoiding excessive allocations.
            let win_len = EPHEMERAL_SLIDING_WINDOW_MIN_CHARS;
            let step = (win_len / 2).max(1);
            let mut i = 0usize;
            while i + win_len <= chars.len() && windows.len() < 16 {
                let slice: String = chars[i..i + win_len].iter().collect();
                if slice.trim().len() >= win_len {
                    windows.push(ZeroizingSecret::from_string(slice));
                }
                i += step;
            }
            if chars.len() > win_len && windows.len() < 16 {
                let tail: String = chars[chars.len() - win_len..].iter().collect();
                if tail.trim().len() >= win_len {
                    windows.push(ZeroizingSecret::from_string(tail));
                }
            }
        }
        let entry = EphemeralScrubEntry {
            exact: ZeroizingSecret::from_string(secret.to_string()),
            windows,
            expires_at,
        };
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        if guard.len() >= MAX_EPHEMERAL_SCRUB_ENTRIES {
            guard.remove(0);
        }
        guard.push(entry);
        self.active_count.store(guard.len(), Ordering::Release);
    }

    /// Immediately zeroize and clear all tracked ephemeral secrets (e.g. on session end).
    pub fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
        self.active_count.store(0, Ordering::Release);
    }

    fn contains_match_locked(entries: &[EphemeralScrubEntry], input: &str) -> bool {
        if input.is_empty() {
            return false;
        }
        for entry in entries {
            if let Ok(exact) = entry.exact.as_str()
                && !exact.is_empty()
                && input.contains(exact)
            {
                return true;
            }
            for win in &entry.windows {
                if let Ok(w) = win.as_str()
                    && !w.is_empty()
                    && input.contains(w)
                {
                    return true;
                }
            }
        }
        false
    }

    fn scrub_str_locked(entries: &[EphemeralScrubEntry], input: &str) -> Option<String> {
        if !Self::contains_match_locked(entries, input) {
            return None;
        }
        let mut out = input.to_string();
        for entry in entries {
            if let Ok(exact) = entry.exact.as_str()
                && !exact.is_empty()
                && out.contains(exact)
            {
                out = out.replace(exact, EPHEMERAL_SCRUB_PLACEHOLDER);
            }
        }
        for entry in entries {
            for win in &entry.windows {
                if let Ok(w) = win.as_str()
                    && !w.is_empty()
                    && out.contains(w)
                {
                    out = out.replace(w, EPHEMERAL_SCRUB_PLACEHOLDER);
                }
            }
        }
        Some(out)
    }

    /// Scrub any active ephemeral secret (or partial sliding window) from `input`.
    pub fn scrub_str(&self, input: &str) -> String {
        if self.is_empty() || input.is_empty() {
            return input.to_string();
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        self.active_count.store(guard.len(), Ordering::Release);
        if guard.is_empty() {
            return input.to_string();
        }
        Self::scrub_str_locked(&guard, input).unwrap_or_else(|| input.to_string())
    }

    /// Recursively scrub any active ephemeral secrets from string values inside a JSON payload.
    pub fn scrub_json(&self, val: &mut Value) {
        if self.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        self.active_count.store(guard.len(), Ordering::Release);
        if guard.is_empty() {
            return;
        }
        Self::scrub_json_locked(&guard, val);
    }

    fn scrub_json_locked(entries: &[EphemeralScrubEntry], val: &mut Value) {
        match val {
            Value::String(s) => {
                if let Some(redacted) = Self::scrub_str_locked(entries, s) {
                    *s = redacted;
                }
            }
            Value::Array(items) => {
                for item in items {
                    Self::scrub_json_locked(entries, item);
                }
            }
            Value::Object(map) => {
                for v in map.values_mut() {
                    Self::scrub_json_locked(entries, v);
                }
            }
            _ => {}
        }
    }

    /// Scrub any active ephemeral secret from live AX elements (`label`, `value`, `hint`).
    pub fn scrub_ax_elements(&self, elements: &mut [AxElement]) -> usize {
        if self.is_empty() || elements.is_empty() {
            return 0;
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        self.active_count.store(guard.len(), Ordering::Release);
        if guard.is_empty() {
            return 0;
        }
        let mut scrubbed = 0usize;
        for el in elements {
            for field in [&mut el.label, &mut el.value, &mut el.hint] {
                if let Some(s) = field
                    && let Some(redacted) = Self::scrub_str_locked(&guard, s)
                {
                    *s = redacted;
                    scrubbed += 1;
                }
            }
            if let Some(ref mut raw) = el.raw {
                for v in raw.values_mut() {
                    Self::scrub_json_locked(&guard, v);
                }
            }
        }
        scrubbed
    }

    /// Collect bounding boxes of UI/OCR elements containing an active ephemeral secret
    /// (for painting opaque masks on screenshots) and scrub their `text`/`value` in place.
    pub fn scrub_ui_elements_and_collect_bounds(&self, elements: &mut [UiElement]) -> Vec<Bounds> {
        if self.is_empty() || elements.is_empty() {
            return Vec::new();
        }
        let now = Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.expires_at > now);
        self.active_count.store(guard.len(), Ordering::Release);
        if guard.is_empty() {
            return Vec::new();
        }
        let mut matched_bounds = Vec::new();
        for el in elements {
            let mut hit = false;
            if let Some(redacted) = Self::scrub_str_locked(&guard, &el.label) {
                el.label = redacted;
                hit = true;
            }
            if let Some(ref mut v) = el.value
                && let Some(redacted) = Self::scrub_str_locked(&guard, v)
            {
                *v = redacted;
                hit = true;
            }
            if hit {
                matched_bounds.push(el.bounds);
            }
        }
        matched_bounds
    }
}

/// Unified multi-scheme secret provider routing `env://`, `keychain://`, `op://`,
/// `bw://`, `bw-totp://`, `vault://`, `fd://`, and optional `mem://` / `memory://`.
#[derive(Debug, Clone)]
pub struct CompositeSecretProvider {
    env: EnvSecretProvider,
    keychain: KeychainSecretProvider,
    vault: CliVaultSecretProvider,
    fd: FdSecretProvider,
    memory: Option<Arc<InMemorySecretProvider>>,
}

impl Default for CompositeSecretProvider {
    fn default() -> Self {
        Self::default_production()
    }
}

impl CompositeSecretProvider {
    /// Production default composite secret provider supporting `env://`, cross-OS `keychain://`,
    /// 1Password `op://`, Bitwarden `bw://` / `bw://totp/` / `bw-totp://`, `vault://`, and `fd://`.
    pub fn default_production() -> Self {
        Self {
            env: EnvSecretProvider::default(),
            keychain: KeychainSecretProvider::enabled_default("agent-iphone"),
            vault: CliVaultSecretProvider::auto_detect(),
            fd: FdSecretProvider::default(),
            memory: None,
        }
    }

    pub fn with_env(mut self, env: EnvSecretProvider) -> Self {
        self.env = env;
        self
    }

    pub fn with_keychain(mut self, keychain: KeychainSecretProvider) -> Self {
        self.keychain = keychain;
        self
    }

    pub fn with_vault(mut self, vault: CliVaultSecretProvider) -> Self {
        self.vault = vault;
        self
    }

    pub fn with_fd(mut self, fd: FdSecretProvider) -> Self {
        self.fd = fd;
        self
    }

    pub fn with_memory(mut self, memory: Arc<InMemorySecretProvider>) -> Self {
        self.memory = Some(memory);
        self
    }
}

#[async_trait]
impl SecretProvider for CompositeSecretProvider {
    fn name(&self) -> &'static str {
        "composite"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        match handle.provider.as_str() {
            "env" => self.env.resolve(handle).await,
            "keychain" => self.keychain.resolve(handle).await,
            "op" | "bw" | "bw-totp" | "vault" => self.vault.resolve(handle).await,
            "fd" => self.fd.resolve(handle).await,
            "mem" | "memory" => {
                let Some(ref mem) = self.memory else {
                    return Err(CoreError::coded(
                        "SECRET_PROVIDER_UNCONFIGURED",
                        format!(
                            "In-memory secret provider is not configured for {}",
                            handle.redacted_tag()
                        ),
                    ));
                };
                mem.resolve(handle).await
            }
            other => Err(CoreError::coded(
                "SECRET_PROVIDER_UNSUPPORTED",
                format!("Unsupported secret provider scheme {other:?}."),
            )),
        }
    }
}

/// In-memory secret store intended for unit tests and host-embedded secret injection.
#[derive(Debug, Default)]
pub struct InMemorySecretProvider {
    entries: Mutex<HashMap<String, Vec<u8>>>,
}

impl InMemorySecretProvider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, key: impl Into<String>, secret: impl Into<Vec<u8>>) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.into(), secret.into());
    }
}

impl Drop for InMemorySecretProvider {
    fn drop(&mut self) {
        if let Ok(mut map) = self.entries.lock() {
            for v in map.values_mut() {
                v.zeroize();
                v.clear();
            }
        }
    }
}

#[async_trait]
impl SecretProvider for InMemorySecretProvider {
    fn name(&self) -> &'static str {
        "memory"
    }

    async fn resolve(&self, handle: &SecretHandle) -> CoreResult<ZeroizingSecret> {
        let map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = map.get(&handle.key).cloned().ok_or_else(|| {
            CoreError::coded(
                "SECRET_NOT_FOUND",
                format!("Secret {:?} not found in memory provider.", handle.key),
            )
        })?;
        Ok(ZeroizingSecret::new(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroizing_secret_redacts_debug_display_and_zeroes_memory() {
        let mut s = ZeroizingSecret::from_string("super-secret-password".into());
        assert_eq!(s.as_str().unwrap(), "super-secret-password");
        assert!(!format!("{s:?}").contains("super-secret"));
        assert!(!format!("{s}").contains("super-secret"));
        assert_eq!(s.len(), 21);
        s.zeroize();
        assert!(s.is_empty());
    }

    #[test]
    fn parses_secret_handle_uri() {
        let h = SecretHandle::parse_uri("env://MY_APP_PIN").unwrap();
        assert_eq!(h.provider, "env");
        assert_eq!(h.key, "MY_APP_PIN");
        assert_eq!(h.redacted_tag(), "<secret:env://MY_APP_PIN>");
        assert!(SecretHandle::parse_uri("invalid-no-scheme").is_err());
    }

    #[tokio::test]
    async fn resolves_from_memory_and_env_providers_and_stubs_vault_keychain() {
        let mem = InMemorySecretProvider::new();
        mem.insert("pin", b"9876".to_vec());
        let secret = mem
            .resolve(&SecretHandle::new("memory", "pin"))
            .await
            .unwrap();
        assert_eq!(secret.as_str().unwrap(), "9876");

        let env_provider = EnvSecretProvider::new(vec!["AGENT_IPHONE_TEST_".into()]);
        assert_eq!(
            env_provider
                .resolve(&SecretHandle::env("HOME"))
                .await
                .unwrap_err()
                .code(),
            "SECRET_ACCESS_DENIED"
        );

        let vault = CliVaultSecretProvider::default();
        assert_eq!(
            vault
                .resolve(&SecretHandle::vault("op://Personal/Bank/pin"))
                .await
                .unwrap_err()
                .code(),
            "SECRET_PROVIDER_UNCONFIGURED"
        );

        let kc = KeychainSecretProvider::new("agent-iphone", false);
        assert_eq!(
            kc.resolve(&SecretHandle::keychain("acct"))
                .await
                .unwrap_err()
                .code(),
            "SECRET_PROVIDER_UNCONFIGURED"
        );
    }

    #[derive(Debug)]
    struct MockCommandRunner {
        recorded: Mutex<Vec<SecretCommandSpec>>,
        response: Mutex<Result<SecretCommandOutput, std::io::ErrorKind>>,
    }

    impl MockCommandRunner {
        fn ok(stdout: &[u8]) -> Self {
            Self {
                recorded: Mutex::new(Vec::new()),
                response: Mutex::new(Ok(SecretCommandOutput {
                    success: true,
                    status_code: Some(0),
                    stdout: stdout.to_vec(),
                    stderr: Vec::new(),
                })),
            }
        }

        fn exit_fail(code: i32) -> Self {
            Self {
                recorded: Mutex::new(Vec::new()),
                response: Mutex::new(Ok(SecretCommandOutput {
                    success: false,
                    status_code: Some(code),
                    stdout: Vec::new(),
                    stderr: b"not found".to_vec(),
                })),
            }
        }

        fn missing_binary() -> Self {
            Self {
                recorded: Mutex::new(Vec::new()),
                response: Mutex::new(Err(std::io::ErrorKind::NotFound)),
            }
        }

        fn last_spec(&self) -> SecretCommandSpec {
            self.recorded.lock().unwrap().last().cloned().unwrap()
        }
    }

    #[async_trait]
    impl SecretCommandRunner for MockCommandRunner {
        async fn run(
            &self,
            spec: &SecretCommandSpec,
        ) -> Result<SecretCommandOutput, std::io::Error> {
            self.recorded.lock().unwrap().push(spec.clone());
            match &*self.response.lock().unwrap() {
                Ok(out) => Ok(out.clone()),
                Err(kind) => Err(std::io::Error::new(*kind, "mock io error")),
            }
        }
    }

    #[test]
    fn parses_op_bw_and_totp_secret_handles_preserving_uri_structure() {
        let op = SecretHandle::parse("op://Personal/iCloud/password").unwrap();
        assert_eq!(op.provider, "op");
        assert_eq!(op.key, "Personal/iCloud/password");

        let bw = SecretHandle::parse("bw://item-uuid-123").unwrap();
        assert_eq!(bw.provider, "bw");
        assert_eq!(bw.key, "item-uuid-123");

        let bw_totp_path = SecretHandle::parse("bw://totp/item-uuid-123").unwrap();
        assert_eq!(bw_totp_path.provider, "bw");
        assert_eq!(bw_totp_path.key, "totp/item-uuid-123");

        let bw_totp_scheme = SecretHandle::parse("bw-totp://item-uuid-123").unwrap();
        assert_eq!(bw_totp_scheme.provider, "bw-totp");
        assert_eq!(bw_totp_scheme.key, "item-uuid-123");
    }

    #[tokio::test]
    async fn cross_os_keychain_provider_builds_safe_commands_and_handles_errors() {
        // 1. macOS with explicit service/account
        let mac_runner = Arc::new(MockCommandRunner::ok(b"mac-secret\r\n"));
        let mac_kc = KeychainSecretProvider::enabled_default("agent-iphone")
            .with_target_os(KeychainOs::MacOs)
            .with_runner(mac_runner.clone());
        let sec = mac_kc
            .resolve(&SecretHandle::parse("keychain://corp-vpn/alice").unwrap())
            .await
            .unwrap();
        assert_eq!(sec.as_str().unwrap(), "mac-secret");
        assert!(!format!("{sec:?}").contains("mac-secret"));
        let mac_spec = mac_runner.last_spec();
        assert_eq!(mac_spec.program, "security");
        assert_eq!(
            mac_spec.args,
            vec![
                "find-generic-password",
                "-s",
                "corp-vpn",
                "-a",
                "alice",
                "-w"
            ]
        );

        // 2. Linux with default service_namespace
        let linux_runner = Arc::new(MockCommandRunner::ok(b"linux-secret\n"));
        let linux_kc = KeychainSecretProvider::default()
            .with_target_os(KeychainOs::Linux)
            .with_runner(linux_runner.clone());
        let sec = linux_kc
            .resolve(&SecretHandle::parse("keychain://banking-pin").unwrap())
            .await
            .unwrap();
        assert_eq!(sec.as_str().unwrap(), "linux-secret");
        let linux_spec = linux_runner.last_spec();
        assert_eq!(linux_spec.program, "secret-tool");
        assert_eq!(
            linux_spec.args,
            vec![
                "lookup",
                "service",
                "agent-iphone",
                "account",
                "banking-pin"
            ]
        );

        // 3. Windows passes service & account strictly via child env vars (no interpolation)
        let win_runner = Arc::new(MockCommandRunner::ok(b"win-secret\r\n"));
        let win_kc = KeychainSecretProvider::enabled_default("agent-iphone")
            .with_target_os(KeychainOs::Windows)
            .with_runner(win_runner.clone());
        let hostile_acct = "acct'; Start-Process calc; '";
        let sec = win_kc
            .resolve(&SecretHandle::keychain(format!("svc/{hostile_acct}")))
            .await
            .unwrap();
        assert_eq!(sec.as_str().unwrap(), "win-secret");
        let win_spec = win_runner.last_spec();
        assert_eq!(win_spec.program, "powershell");
        assert!(win_spec.args.iter().all(|a| !a.contains("Start-Process")));
        assert_eq!(
            win_spec.env,
            vec![
                ("AGENT_IPHONE_KC_SVC".to_string(), "svc".to_string()),
                ("AGENT_IPHONE_KC_ACC".to_string(), hostile_acct.to_string()),
            ]
        );

        // 4. Non-zero exit -> SECRET_NOT_FOUND
        let fail_kc = KeychainSecretProvider::default()
            .with_target_os(KeychainOs::Linux)
            .with_runner(Arc::new(MockCommandRunner::exit_fail(1)));
        assert_eq!(
            fail_kc
                .resolve(&SecretHandle::keychain("missing"))
                .await
                .unwrap_err()
                .code(),
            "SECRET_NOT_FOUND"
        );

        // 5. Missing OS keychain binary -> KEYCHAIN_BACKEND_UNAVAILABLE
        let missing_kc = KeychainSecretProvider::default()
            .with_target_os(KeychainOs::Linux)
            .with_runner(Arc::new(MockCommandRunner::missing_binary()));
        assert_eq!(
            missing_kc
                .resolve(&SecretHandle::keychain("missing"))
                .await
                .unwrap_err()
                .code(),
            "KEYCHAIN_BACKEND_UNAVAILABLE"
        );
    }

    #[tokio::test]
    async fn composite_provider_routes_op_bw_totp_keychain_and_memory() {
        let vault_runner = Arc::new(MockCommandRunner::ok(b"654321\n"));
        let kc_runner = Arc::new(MockCommandRunner::ok(b"kc-pass\n"));
        let mem = Arc::new(InMemorySecretProvider::new());
        mem.insert("pin", b"1357".to_vec());

        let composite = CompositeSecretProvider::default_production()
            .with_keychain(
                KeychainSecretProvider::enabled_default("agent-iphone")
                    .with_target_os(KeychainOs::Linux)
                    .with_runner(kc_runner),
            )
            .with_vault(CliVaultSecretProvider::auto_detect().with_runner(vault_runner.clone()))
            .with_memory(mem);

        // op://
        let s_op = composite
            .resolve(&SecretHandle::parse("op://Private/Login/password").unwrap())
            .await
            .unwrap();
        assert_eq!(s_op.as_str().unwrap(), "654321");
        assert_eq!(vault_runner.last_spec().program, "op");
        assert_eq!(
            vault_runner.last_spec().args,
            vec!["read", "op://Private/Login/password"]
        );

        // bw://
        let _ = composite
            .resolve(&SecretHandle::parse("bw://item-abc").unwrap())
            .await
            .unwrap();
        assert_eq!(vault_runner.last_spec().program, "bw");
        assert_eq!(
            vault_runner.last_spec().args,
            vec!["get", "password", "item-abc"]
        );

        // bw://totp/<id>
        let s_totp = composite
            .resolve(&SecretHandle::parse("bw://totp/item-abc").unwrap())
            .await
            .unwrap();
        assert_eq!(s_totp.as_str().unwrap(), "654321");
        assert_eq!(
            vault_runner.last_spec().args,
            vec!["get", "totp", "item-abc"]
        );

        // bw-totp://<id>
        let _ = composite
            .resolve(&SecretHandle::parse("bw-totp://item-xyz").unwrap())
            .await
            .unwrap();
        assert_eq!(
            vault_runner.last_spec().args,
            vec!["get", "totp", "item-xyz"]
        );

        // keychain://
        let s_kc = composite
            .resolve(&SecretHandle::parse("keychain://app/token").unwrap())
            .await
            .unwrap();
        assert_eq!(s_kc.as_str().unwrap(), "kc-pass");
        assert!(!format!("{s_kc}").contains("kc-pass"));

        // mem://
        let s_mem = composite
            .resolve(&SecretHandle::parse("mem://pin").unwrap())
            .await
            .unwrap();
        assert_eq!(s_mem.as_str().unwrap(), "1357");
    }

    #[tokio::test]
    async fn rejects_flag_injection_control_chars_empty_secrets_and_timeouts() {
        let vault = CliVaultSecretProvider::auto_detect();
        for bad in [
            "bw://--session=abc",
            "bw://totp/--raw",
            "bw-totp://--session=abc",
            "op://--account=evil",
            "vault://-field=other",
            "vault://bw/--session=abc",
            "vault://op/--account=evil",
        ] {
            let handle = SecretHandle::parse_uri(bad).unwrap();
            let err = vault.build_command(&handle).unwrap_err();
            assert_eq!(
                err.code(),
                "INVALID_SECRET_HANDLE",
                "expected flag injection rejection for {bad}"
            );
        }

        // Control character injection
        let ctrl_handle = SecretHandle::new("bw", "item\n--raw");
        assert_eq!(
            vault.build_command(&ctrl_handle).unwrap_err().code(),
            "INVALID_SECRET_HANDLE"
        );

        // Keychain flag & control char injection
        let kc = KeychainSecretProvider::default();
        for bad in [
            "keychain://-s/acct",
            "keychain://svc/-a",
            "keychain://-acct",
        ] {
            let handle = SecretHandle::parse_uri(bad).unwrap();
            assert_eq!(
                kc.build_command(KeychainOs::MacOs, &handle)
                    .unwrap_err()
                    .code(),
                "INVALID_SECRET_HANDLE",
                "expected keychain flag injection rejection for {bad}"
            );
        }
        assert_eq!(
            kc.build_command(KeychainOs::Linux, &SecretHandle::keychain("svc/ac\x00ct"))
                .unwrap_err()
                .code(),
            "INVALID_SECRET_HANDLE"
        );

        // Empty trimmed stdout -> SECRET_EMPTY
        let empty_vault = CliVaultSecretProvider::auto_detect()
            .with_runner(Arc::new(MockCommandRunner::ok(b"  \r\n")));
        assert_eq!(
            empty_vault
                .resolve(&SecretHandle::parse("bw://item-1").unwrap())
                .await
                .unwrap_err()
                .code(),
            "SECRET_EMPTY"
        );
        let empty_kc = KeychainSecretProvider::default()
            .with_target_os(KeychainOs::Linux)
            .with_runner(Arc::new(MockCommandRunner::ok(b"\n")));
        assert_eq!(
            empty_kc
                .resolve(&SecretHandle::parse("keychain://svc/acct").unwrap())
                .await
                .unwrap_err()
                .code(),
            "SECRET_EMPTY"
        );

        // TimedOut runner -> SECRET_TIMEOUT
        let timeout_runner = Arc::new(MockCommandRunner {
            recorded: Mutex::new(Vec::new()),
            response: Mutex::new(Err(std::io::ErrorKind::TimedOut)),
        });
        let timeout_vault =
            CliVaultSecretProvider::auto_detect().with_runner(timeout_runner.clone());
        assert_eq!(
            timeout_vault
                .resolve(&SecretHandle::parse("bw://item-1").unwrap())
                .await
                .unwrap_err()
                .code(),
            "SECRET_TIMEOUT"
        );
        let timeout_kc = KeychainSecretProvider::default()
            .with_target_os(KeychainOs::Linux)
            .with_runner(timeout_runner);
        assert_eq!(
            timeout_kc
                .resolve(&SecretHandle::parse("keychain://svc/acct").unwrap())
                .await
                .unwrap_err()
                .code(),
            "SECRET_TIMEOUT"
        );

        // HashiCorp vault command includes `--` separator before key
        let spec = vault
            .build_command(&SecretHandle::parse("vault://kv/apps/token").unwrap())
            .unwrap();
        assert_eq!(spec.program, "vault");
        assert_eq!(
            spec.args,
            vec!["kv", "get", "-field=value", "--", "kv/apps/token"]
        );
    }

    fn make_test_ax_element(role: &str, label: Option<&str>, value: Option<&str>) -> AxElement {
        AxElement {
            id: "test-el".into(),
            role: role.into(),
            label: label.map(ToString::to_string),
            value: value.map(ToString::to_string),
            identifier: None,
            hint: None,
            frame: None,
            traits: Vec::new(),
            enabled: true,
            selected: false,
            focused: false,
            parent: None,
            depth: 1,
            pid: 1001,
            app_pid: Some(1001),
            on_screen: true,
            raw: None,
            key: None,
        }
    }

    #[derive(Debug)]
    struct MockFdReader {
        entries: Mutex<HashMap<u32, Vec<u8>>>,
    }

    impl FdSecretReader for MockFdReader {
        fn read_fd(&self, fd: u32) -> Result<Vec<u8>, std::io::Error> {
            let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let Some(bytes) = guard.get(&fd) else {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("fd://{fd} is not open"),
                ));
            };
            if bytes.len() > MAX_FD_SECRET_BYTES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("fd://{fd} exceeds max bytes"),
                ));
            }
            Ok(bytes.clone())
        }
    }

    #[tokio::test]
    async fn fd_secret_provider_read_once_and_rejects_stdio_oversize_and_missing() {
        let mut map = HashMap::new();
        map.insert(7, b"example-test-placeholder\n".to_vec());
        map.insert(8, vec![b'a'; 70 * 1024]);
        let reader = Arc::new(MockFdReader {
            entries: Mutex::new(map),
        });
        let provider = FdSecretProvider::with_reader(reader);

        // Reject stdio fds 0, 1, 2
        for bad in ["fd://0", "fd://1", "fd://2", "fd://notanumber"] {
            let h = SecretHandle::parse_uri(bad).unwrap();
            assert_eq!(
                provider.resolve(&h).await.unwrap_err().code(),
                "INVALID_SECRET_HANDLE",
                "expected rejection for {bad}"
            );
        }

        // First read succeeds and trims trailing newline; second read fails (read-once)
        let h7 = SecretHandle::fd(7);
        let first = provider.resolve(&h7).await.unwrap();
        assert_eq!(first.as_str().unwrap(), "example-test-placeholder");
        assert_eq!(
            provider.resolve(&h7).await.unwrap_err().code(),
            "SECRET_FD_ALREADY_CONSUMED"
        );

        // Oversized payload rejected
        let h8 = SecretHandle::fd(8);
        assert_eq!(
            provider.resolve(&h8).await.unwrap_err().code(),
            "SECRET_FD_READ_FAILED"
        );

        // Missing fd rejected
        let h9 = SecretHandle::fd(9);
        assert_eq!(
            provider.resolve(&h9).await.unwrap_err().code(),
            "SECRET_NOT_FOUND"
        );
    }

    #[test]
    fn secret_access_scope_and_operator_bindings_toml_and_injection_gates() {
        let toml = r#"
            [default_scope]
            allowed_bundle_ids = ["com.example.default"]
            require_secure_field = true

            [bindings."mem://demo_login"]
            allowed_bundle_ids = ["com.example.app", "com.example.staging.*"]
            require_secure_field = true
        "#;
        let bindings = OperatorSecretBindings::parse_toml(toml).unwrap();
        assert!(bindings.is_enforced());

        let handle = SecretHandle::memory("demo_login");
        let secure_el = make_test_ax_element("XCUIElementTypeSecureTextField", Some("Input"), None);
        let plain_el = make_test_ax_element("XCUIElementTypeTextField", Some("Search"), None);

        // Allowed bundle + secure field -> allowed
        bindings
            .validate_injection(
                &handle,
                Some("com.example.app"),
                std::slice::from_ref(&secure_el),
                false,
            )
            .unwrap();
        // Wildcard bundle + secure field -> allowed
        bindings
            .validate_injection(
                &handle,
                Some("com.example.staging.beta"),
                std::slice::from_ref(&secure_el),
                false,
            )
            .unwrap();
        // Wrong bundle -> SECRET_SCOPE_DENIED even with human_approved=true
        assert_eq!(
            bindings
                .validate_injection(
                    &handle,
                    Some("com.other.evil"),
                    std::slice::from_ref(&secure_el),
                    true,
                )
                .unwrap_err()
                .code(),
            "SECRET_SCOPE_DENIED"
        );
        // Default/unconfigured bindings must allow all OS auth surfaces without hardcoded blocklists.
        let unconfigured = OperatorSecretBindings::default();
        for surface in [
            "com.apple.springboard",
            "com.apple.authkitui",
            "com.apple.localauthentication",
            "com.apple.credentialproviderextension",
        ] {
            unconfigured
                .validate_injection(
                    &handle,
                    Some(surface),
                    std::slice::from_ref(&secure_el),
                    false,
                )
                .unwrap_or_else(|e| panic!("unconfigured bindings must allow {surface}: {e}"));
        }
        // Opt-in operator blocked_bundle_prefixes -> SECRET_SCOPE_DENIED
        let opt_in_blocked =
            OperatorSecretBindings::default().with_default_scope(SecretAccessScope {
                allowed_bundle_ids: Vec::new(),
                allow_any_non_sensitive: true,
                require_secure_field: false,
                blocked_bundle_prefixes: vec!["com.example.restricted".into()],
            });
        assert_eq!(
            opt_in_blocked
                .validate_injection(
                    &handle,
                    Some("com.example.restricted.app"),
                    std::slice::from_ref(&secure_el),
                    true,
                )
                .unwrap_err()
                .code(),
            "SECRET_SCOPE_DENIED"
        );
        // Opt-in allow_any_non_sensitive permits OS auth surfaces when not in operator blocked_bundle_prefixes
        opt_in_blocked
            .validate_injection(
                &handle,
                Some("com.apple.springboard"),
                std::slice::from_ref(&secure_el),
                false,
            )
            .unwrap();
        // Missing secure field -> SECRET_FIELD_NOT_SECURE without human approval
        assert_eq!(
            bindings
                .validate_injection(
                    &handle,
                    Some("com.example.app"),
                    std::slice::from_ref(&plain_el),
                    false,
                )
                .unwrap_err()
                .code(),
            "SECRET_FIELD_NOT_SECURE"
        );
        // Mixed-case handle URIs (e.g. `op://Credentials/Demo/password`) must match bindings case-insensitively.
        let mixed_bindings = OperatorSecretBindings::default().with_binding(
            "op://Credentials/Demo/password",
            SecretAccessScope {
                allowed_bundle_ids: vec!["com.apple.springboard".into()],
                allow_any_non_sensitive: false,
                require_secure_field: true,
                blocked_bundle_prefixes: Vec::new(),
            },
        );
        let mixed_handle = SecretHandle::parse_uri("op://Credentials/Demo/password").unwrap();
        mixed_bindings
            .validate_injection(
                &mixed_handle,
                Some("com.apple.springboard"),
                std::slice::from_ref(&secure_el),
                false,
            )
            .unwrap();
        // Human approval overrides secure-field gate
        bindings
            .validate_injection(&handle, Some("com.example.app"), &[plain_el], true)
            .unwrap();
    }

    #[test]
    fn ephemeral_secret_scrubber_redacts_exact_substrings_json_ax_and_ui_bounds() {
        let scrubber = EphemeralSecretScrubber::new(Duration::from_secs(60));
        scrubber.register("abcd1239wxyz");

        // Exact & 6-char sliding-window substring redaction
        let s1 = scrubber.scrub_str("typed abcd1239wxyz here");
        assert!(!s1.contains("abcd1239wxyz"));
        assert!(s1.contains(EPHEMERAL_SCRUB_PLACEHOLDER));
        let s2 = scrubber.scrub_str("partial window cd1239wx visible");
        assert!(!s2.contains("cd1239wx"));
        assert!(s2.contains(EPHEMERAL_SCRUB_PLACEHOLDER));

        // JSON redaction
        let mut val = serde_json::json!({ "text": "echo abcd1239wxyz", "nested": ["cd1239wx"] });
        scrubber.scrub_json(&mut val);
        assert!(!val.to_string().contains("abcd1239"));
        assert!(!val.to_string().contains("cd1239"));

        // AX element redaction
        let mut ax = vec![make_test_ax_element(
            "TextField",
            Some("Field abcd1239wxyz"),
            Some("abcd1239wxyz"),
        )];
        assert_eq!(scrubber.scrub_ax_elements(&mut ax), 2);
        assert!(!ax[0].value.as_deref().unwrap().contains("abcd1239"));

        // UI element bounds collection
        let mut ui = vec![UiElement::new(
            "e1",
            "abcd1239wxyz",
            Bounds {
                x: 10,
                y: 20,
                width: 100,
                height: 30,
            },
            "textfield",
            Some(1.0),
            "ax",
        )];
        let bounds = scrubber.scrub_ui_elements_and_collect_bounds(&mut ui);
        assert_eq!(bounds.len(), 1);
        assert_eq!(bounds[0].x, 10);
        assert!(!ui[0].label.contains("abcd1239"));

        // Short TTL expiry purges entry
        let short = EphemeralSecretScrubber::new(Duration::from_millis(5));
        short.register("example-test-placeholder");
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(
            short.scrub_str("example-test-placeholder"),
            "example-test-placeholder"
        );
    }

    #[tokio::test]
    async fn vault_secret_handle_redacted_tag_hides_path_structure() {
        for uri in [
            "op://example-vault/item-1/field",
            "bw://item-1",
            "bw://totp/item-1",
            "bw-totp://item-1",
            "vault://kv/apps/item-1",
        ] {
            let handle = SecretHandle::parse_uri(uri).unwrap();
            assert_eq!(
                handle.redacted_tag(),
                "[REDACTED:VAULT_URI]",
                "vault URI {uri} must redact to opaque [REDACTED:VAULT_URI]"
            );
        }

        // Unconfigured vault error must not leak vault/item path segments.
        let unconfigured = CliVaultSecretProvider::default();
        let err = unconfigured
            .resolve(&SecretHandle::vault("op://example-vault/item-1/field"))
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("[REDACTED:VAULT_URI]"), "err={msg}");
        assert!(!msg.contains("example-vault"), "err={msg}");
        assert!(!msg.contains("item-1"), "err={msg}");
    }
}
