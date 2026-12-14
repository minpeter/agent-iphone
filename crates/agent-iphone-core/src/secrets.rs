//! Zero-touch secret injection (`SecretHandle`, `ZeroizingSecret`, `SecretProvider`).
//!
//! Ensures credentials, OTP codes, and API tokens can be filled into mobile UI
//! fields without ever appearing in LLM prompts, tool arguments, or audit logs.

use std::collections::HashMap;
use std::fmt;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::error::{CoreError, CoreResult};

/// Environment variable specifying an optional vault CLI binary for `vault://` handles.
pub const VAULT_BIN_ENV: &str = "AGENT_IPHONE_VAULT_BIN";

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

/// Unified multi-scheme secret provider routing `env://`, `keychain://`, `op://`,
/// `bw://`, `bw-totp://`, `vault://`, and optional `mem://` / `memory://`.
#[derive(Debug, Clone)]
pub struct CompositeSecretProvider {
    env: EnvSecretProvider,
    keychain: KeychainSecretProvider,
    vault: CliVaultSecretProvider,
    memory: Option<Arc<InMemorySecretProvider>>,
}

impl Default for CompositeSecretProvider {
    fn default() -> Self {
        Self::default_production()
    }
}

impl CompositeSecretProvider {
    /// Production default composite secret provider supporting `env://`, cross-OS `keychain://`,
    /// 1Password `op://`, Bitwarden `bw://` / `bw://totp/` / `bw-totp://`, and `vault://`.
    pub fn default_production() -> Self {
        Self {
            env: EnvSecretProvider::default(),
            keychain: KeychainSecretProvider::enabled_default("agent-iphone"),
            vault: CliVaultSecretProvider::auto_detect(),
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
}
