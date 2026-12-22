//! 4-layer `tool-schema-design` compiler, target-profile normalizer, reversible wire decoder,
//! and semantic runtime argument validator (`PUB-UX-17`).
//!
//! Architecture:
//! 1. **Semantic source contract**: full application meaning (object root, honest `required`,
//!    explicit nullability, closed objects unless intentionally open, concrete array `items`).
//! 2. **Target profile**: pinned surface, strictness mode, verification date, and evidence level.
//! 3. **Wire schema compiler**: lowers the semantic source contract for one target profile,
//!    emitting structured [`CompileDiagnostic`] entries (`exact` / `reversible` / `lossy` /
//!    `unsupported`, `enforcement`, `distinction_lost`) with zero silent loss.
//! 4. **Decoder + Runtime validator**: decodes reversible wire encodings (such as OpenAI strict
//!    `null-sentinel-to-missing`) and validates arguments against the semantic source contract
//!    before handler execution.

use std::collections::{BTreeMap, BTreeSet};

use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::schemas::McpToolDefinition;

/// Maximum JSON Schema nesting depth permitted during compilation and validation (C33 DoS guard).
pub const MAX_SCHEMA_DEPTH: usize = 32;
/// Maximum JSON Schema AST node count permitted during compilation and validation (C33 DoS guard).
pub const MAX_SCHEMA_NODES: usize = 4096;
/// `openai/codex` progressive compaction threshold per tool `inputSchema` (C34).
pub const CODEX_COMPACTION_THRESHOLD_BYTES: usize = 5000;
/// Anthropic Messages API raw strict aggregate tool limit (C24).
pub const ANTHROPIC_STRICT_MAX_TOOLS: usize = 20;
/// Anthropic Messages API raw strict aggregate optional-parameter limit (C24).
pub const ANTHROPIC_STRICT_MAX_OPTIONAL_PARAMS: usize = 24;
/// Anthropic Messages API raw strict aggregate union-parameter limit (C24).
pub const ANTHROPIC_STRICT_MAX_UNION_PARAMS: usize = 16;
/// Default full-profile catalog `tools/list` serialized byte ceiling (C35).
pub const DEFAULT_CATALOG_BUDGET_BYTES_FULL: usize = 120_000;
/// Default compact-profile catalog `tools/list` serialized byte ceiling (C35).
pub const DEFAULT_CATALOG_BUDGET_BYTES_COMPACT: usize = 30_000;
/// Default maximum echoed untrusted input length in validation error messages.
pub const MAX_UNTRUSTED_ERROR_ECHO_CHARS: usize = 40;
/// Compiled regex DFA size limit (bytes) for ReDoS-safe pattern checks (C33).
const REGEX_SIZE_LIMIT_BYTES: usize = 256 * 1024;

/// Supported `format` values for OpenAI strict (`openai.responses.function.strict`).
const OPENAI_STRICT_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

/// Supported `format` values for Anthropic raw strict (`anthropic.messages.tool.strict.raw`).
const ANTHROPIC_STRICT_FORMATS: &[&str] = &[
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// Supported `format` values for DeepSeek strict beta (`deepseek.beta.chat.function.strict`).
const DEEPSEEK_STRICT_FORMATS: &[&str] = &["email", "hostname", "ipv4", "ipv6", "uuid"];

/// Target LLM / gateway JSON Schema dialect & strictness surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaProfile {
    #[default]
    StrictMcp,
    Gemini,
    OpenAi,
    OpenAiStrict,
    AnthropicStrict,
    DeepSeekStrict,
    OpenApi,
}

/// Pinned provenance metadata for a [`SchemaProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetProfileMetadata {
    pub target_id: &'static str,
    pub verified_at: &'static str,
    pub evidence: &'static str,
}

impl SchemaProfile {
    pub const ALL: [SchemaProfile; 7] = [
        Self::StrictMcp,
        Self::Gemini,
        Self::OpenAi,
        Self::OpenAiStrict,
        Self::AnthropicStrict,
        Self::DeepSeekStrict,
        Self::OpenApi,
    ];

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "strict_mcp" | "mcp" => Ok(Self::StrictMcp),
            "gemini" => Ok(Self::Gemini),
            "openai" => Ok(Self::OpenAi),
            "openai_strict" | "openai-strict" | "openai.strict" => Ok(Self::OpenAiStrict),
            "anthropic" | "anthropic_strict" | "anthropic-strict" | "claude_strict" => {
                Ok(Self::AnthropicStrict)
            }
            "deepseek" | "deepseek_strict" | "deepseek-strict" => Ok(Self::DeepSeekStrict),
            "openapi" => Ok(Self::OpenApi),
            other => Err(format!(
                "unsupported schema profile '{other}' (expected strict_mcp, gemini, openai, openai_strict, anthropic_strict, deepseek_strict, or openapi)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictMcp => "strict_mcp",
            Self::Gemini => "gemini",
            Self::OpenAi => "openai",
            Self::OpenAiStrict => "openai_strict",
            Self::AnthropicStrict => "anthropic_strict",
            Self::DeepSeekStrict => "deepseek_strict",
            Self::OpenApi => "openapi",
        }
    }

    pub const fn metadata(self) -> TargetProfileMetadata {
        match self {
            Self::StrictMcp => TargetProfileMetadata {
                target_id: "mcp.2026-07-28.inputSchema",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::Gemini => TargetProfileMetadata {
                target_id: "gemini.generateContent.function.parameters",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::OpenAi => TargetProfileMetadata {
                target_id: "openai.chat.function",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::OpenAiStrict => TargetProfileMetadata {
                target_id: "openai.responses.function.strict",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::AnthropicStrict => TargetProfileMetadata {
                target_id: "anthropic.messages.tool.strict.raw",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::DeepSeekStrict => TargetProfileMetadata {
                target_id: "deepseek.beta.chat.function.strict",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
            Self::OpenApi => TargetProfileMetadata {
                target_id: "openapi.3.0.schema",
                verified_at: "2026-12-18",
                evidence: "documented",
            },
        }
    }
}

/// Compiler fidelity grade for a lowered schema or diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fidelity {
    Exact,
    Reversible,
    Lossy,
    Unsupported,
}

impl Fidelity {
    const fn rank(self) -> u8 {
        match self {
            Self::Exact => 0,
            Self::Reversible => 1,
            Self::Lossy => 2,
            Self::Unsupported => 3,
        }
    }

    pub const fn worst(self, other: Self) -> Self {
        if self.rank() >= other.rank() {
            self
        } else {
            other
        }
    }
}

/// Where a schema rule is enforced after compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Enforcement {
    Grammar,
    Runtime,
    Descriptive,
    None,
}

/// Wire argument decoder required before semantic validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecoderKind {
    Identity,
    NullSentinelToMissing,
    None,
}

/// Structured compiler diagnostic reporting every semantic or enforcement change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileDiagnostic {
    pub path: String,
    pub code: String,
    pub fidelity: Fidelity,
    pub enforcement: Enforcement,
    pub distinction_lost: bool,
    pub message: String,
    pub action: String,
}

/// Compiler policy options.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompileOptions {
    /// When `false` (default), any `Unsupported` diagnostic or `distinction_lost: true`
    /// fails closed (`wire_schema: None`, `decoder: DecoderKind::None`).
    /// When `true`, widened grammars without `Unsupported` / `distinction_lost` (or best-effort
    /// legacy normalization) may emit a wire schema alongside explicit diagnostics.
    pub allow_lossy_widening: bool,
}

/// Result of compiling one semantic source contract for a target [`SchemaProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileResult {
    pub target_id: String,
    pub verified_at: String,
    pub profile: SchemaProfile,
    pub fidelity: Fidelity,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wire_schema: Option<Value>,
    pub decoder: DecoderKind,
    /// JSON paths (e.g. `$.output_path`, `$.region.x`) encoded using the null-sentinel
    /// transform (`optional T` -> `required T | null`) so [`decode_wire_arguments`] strips
    /// only sentinel `null` values back to missing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub null_sentinel_paths: Vec<String>,
    pub diagnostics: Vec<CompileDiagnostic>,
}

impl CompileResult {
    pub fn has_distinction_loss(&self) -> bool {
        self.diagnostics.iter().any(|d| d.distinction_lost)
    }

    pub fn is_accepted(&self) -> bool {
        self.wire_schema.is_some()
    }
}

/// Catalog-wide compilation, budget, and compaction report (Groups B & D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogCompileReport {
    pub target_id: String,
    pub verified_at: String,
    pub profile: SchemaProfile,
    pub tool_results: BTreeMap<String, CompileResult>,
    pub catalog_diagnostics: Vec<CompileDiagnostic>,
    pub total_tools_list_bytes: usize,
    pub max_input_schema_bytes: usize,
    pub max_input_schema_tool: String,
    pub codex_compaction_warnings: Vec<SchemaViolation>,
    pub fingerprint_sha256: String,
}

/// Schema compliance violation returned by [`validate_schema_for_profile`] / [`validate_catalog`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SchemaViolation {
    pub tool_name: String,
    pub json_path: String,
    pub code: String,
    pub detail: String,
}

/// Actionable runtime validation error returned by [`validate_arguments_against_source`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArgumentValidationError {
    pub code: String,
    pub path: String,
    pub message: String,
    pub retryable: bool,
    pub retry_hint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed_values: Option<Vec<String>>,
}

/// Strip terminal escape sequences (CSI/OSC), C0/C1 control characters, zero-width spaces,
/// and bidi override/isolate characters from untrusted text, truncating to `max_chars` (C30).
pub fn sanitize_untrusted_text(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_chars));
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        // Strip ANSI escape sequences: ESC [ ... final_byte or ESC ] ... (BEL | ESC \)
        if ch == '\u{001B}' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                    continue;
                }
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\u{0007}' {
                            break;
                        }
                        if c == '\u{001B}' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                    continue;
                }
                _ => continue,
            }
        }
        // Strip C0/C1 control chars (except normal space) and zero-width / bidi overrides.
        let is_forbidden = ch.is_control()
            || matches!(
                ch,
                '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2069}'
                    | '\u{FEFF}'
            );
        if is_forbidden {
            continue;
        }
        cleaned.push(ch);
    }
    let char_count = cleaned.chars().count();
    if char_count <= max_chars {
        cleaned
    } else if max_chars <= 3 {
        cleaned.chars().take(max_chars).collect()
    } else {
        let prefix: String = cleaned.chars().take(max_chars - 3).collect();
        format!("{prefix}...")
    }
}

/// Recursively canonicalize JSON values for deterministic, prompt-cache-stable serialization:
/// object keys are stored in sorted `BTreeMap` order and schema `required` arrays are
/// deduplicated and lexicographically sorted.
pub fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                let next_v = if k == "required" {
                    if let Value::Array(reqs) = v {
                        let mut uniq: BTreeSet<String> = BTreeSet::new();
                        let mut non_strings: Vec<Value> = Vec::new();
                        for r in reqs {
                            if let Some(s) = r.as_str() {
                                uniq.insert(s.to_owned());
                            } else {
                                non_strings.push(canonicalize_json(r));
                            }
                        }
                        let mut arr: Vec<Value> = uniq.into_iter().map(Value::String).collect();
                        arr.extend(non_strings);
                        Value::Array(arr)
                    } else {
                        canonicalize_json(v)
                    }
                } else {
                    canonicalize_json(v)
                };
                sorted.insert(k.clone(), next_v);
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Emit canonical compact single-line JSON for an MCP tool catalog (byte-stable across calls).
pub fn canonical_tools_json(catalog: &[McpToolDefinition]) -> String {
    let canonical_tools: Vec<Value> = catalog
        .iter()
        .map(|tool| {
            let mut obj = Map::new();
            obj.insert(
                "description".to_owned(),
                Value::String(tool.description.clone()),
            );
            obj.insert(
                "inputSchema".to_owned(),
                canonicalize_json(&tool.input_schema),
            );
            obj.insert("name".to_owned(), Value::String(tool.name.clone()));
            Value::Object(obj)
        })
        .collect();
    serde_json::to_string(&Value::Array(canonical_tools)).unwrap_or_else(|_| "[]".to_owned())
}

/// Compute SHA-256 hex fingerprint over canonical complete tool definitions (`name`,
/// `description`, `inputSchema`) for TOFU rug-pull pinning and prompt-cache verification (C32/C35).
pub fn catalog_fingerprint_sha256(catalog: &[McpToolDefinition]) -> String {
    let canonical = canonical_tools_json(catalog);
    let digest = Sha256::digest(canonical.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Compile a semantic source contract for `profile` with fail-closed default options.
pub fn compile_schema_for_profile(schema: &Value, profile: SchemaProfile) -> CompileResult {
    compile_schema_with_options(schema, profile, CompileOptions::default())
}

/// Compile a semantic source contract for `profile` with explicit [`CompileOptions`].
pub fn compile_schema_with_options(
    schema: &Value,
    profile: SchemaProfile,
    opts: CompileOptions,
) -> CompileResult {
    let meta = profile.metadata();
    let mut ctx = CompilerCtx {
        profile,
        opts,
        defs: collect_definitions(schema),
        active_refs: Vec::new(),
        preserved_defs: BTreeMap::new(),
        node_count: 0,
        null_sentinel_paths: Vec::new(),
        diagnostics: Vec::new(),
    };

    // Pre-flight structural & SSRF security check across the full raw source schema (C19/C33).
    ctx.preflight_security(schema, "$", 0);

    // Root must be an object (C14).
    if let Some(root_obj) = schema.as_object() {
        let root_type = root_obj.get("type").and_then(Value::as_str);
        let has_root_union = root_obj.contains_key("anyOf") || root_obj.contains_key("oneOf");
        if has_root_union && root_type != Some("object") {
            ctx.push_diag(
                "$",
                "ROOT_UNION_UNSUPPORTED",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                "Root-level anyOf/oneOf union is not portable for tool inputs",
                "Hoist properties to an object root and model variants as a nested property",
            );
        } else if let Some(ty) = root_type
            && ty != "object"
        {
            ctx.push_diag(
                "$",
                "ROOT_NOT_OBJECT",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                format!("Tool input root type '{ty}' must be 'object'"),
                "Wrap the parameter in an object root schema",
            );
        } else if root_obj.get("type").is_some_and(Value::is_array) {
            ctx.push_diag(
                "$",
                "ROOT_NOT_OBJECT",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                "Tool input root cannot use a union type array",
                "Use a single 'object' root type",
            );
        }
    } else if schema.is_boolean() {
        ctx.push_diag(
            "$",
            "BOOLEAN_SCHEMA_FORBIDDEN",
            Fidelity::Unsupported,
            Enforcement::None,
            true,
            "Bare boolean schema at root is forbidden for tool inputs",
            "Replace with {\"type\":\"object\",\"additionalProperties\":false}",
        );
    }

    let mut compiled = if ctx.has_unsupported() {
        None
    } else {
        let mut node = ctx.compile_node(schema, "$", 0, true);
        if let Value::Object(ref mut obj) = node {
            obj.remove("$schema");
            obj.remove("title");
            obj.remove("definitions");
            if ctx.preserved_defs.is_empty() {
                obj.remove("$defs");
            } else {
                let mut defs_map = Map::new();
                for (k, v) in &ctx.preserved_defs {
                    defs_map.insert(k.clone(), v.clone());
                }
                obj.insert("$defs".to_owned(), Value::Object(defs_map));
            }
        }
        Some(canonicalize_json(&node))
    };

    let worst_fidelity = ctx
        .diagnostics
        .iter()
        .fold(Fidelity::Exact, |acc, d| acc.worst(d.fidelity));
    let has_distinction_loss = ctx.diagnostics.iter().any(|d| d.distinction_lost);

    // Fail-closed policy: block Unsupported always, and block distinction_lost unless explicitly allowed.
    let blocked = worst_fidelity == Fidelity::Unsupported
        || (has_distinction_loss && !opts.allow_lossy_widening);
    if blocked {
        compiled = None;
    }

    let decoder = if compiled.is_none() {
        DecoderKind::None
    } else if !ctx.null_sentinel_paths.is_empty() {
        DecoderKind::NullSentinelToMissing
    } else {
        DecoderKind::Identity
    };

    CompileResult {
        target_id: meta.target_id.to_owned(),
        verified_at: meta.verified_at.to_owned(),
        profile,
        fidelity: worst_fidelity,
        wire_schema: compiled,
        decoder,
        null_sentinel_paths: if decoder == DecoderKind::NullSentinelToMissing {
            ctx.null_sentinel_paths
        } else {
            Vec::new()
        },
        diagnostics: ctx.diagnostics,
    }
}

/// Normalizes a canonical JSON Schema for `profile` (backward-compatible helper backed by
/// the 4-layer compiler with lossy-widening fallback enabled for legacy callers).
pub fn normalize_schema_for_profile(schema: &Value, profile: SchemaProfile) -> Value {
    let res = compile_schema_with_options(
        schema,
        profile,
        CompileOptions {
            allow_lossy_widening: true,
        },
    );
    res.wire_schema.unwrap_or_else(|| canonicalize_json(schema))
}

/// Compile an entire tool catalog for `profile`, checking request-level provider limits
/// (Anthropic strict aggregate caps, C24), Codex compaction thresholds (C34), total
/// `tools/list` byte budgets (C35), and SHA-256 fingerprint (C32/C35).
pub fn compile_catalog_for_profile(
    catalog: &[McpToolDefinition],
    profile: SchemaProfile,
) -> CatalogCompileReport {
    let meta = profile.metadata();
    let mut tool_results = BTreeMap::new();
    let mut catalog_diagnostics = Vec::new();
    let mut codex_compaction_warnings = Vec::new();
    let mut max_input_schema_bytes = 0usize;
    let mut max_input_schema_tool = String::new();

    let mut total_optional_params = 0usize;
    let mut total_union_params = 0usize;

    for tool in catalog {
        let compiled = compile_schema_for_profile(&tool.input_schema, profile);
        let effective_schema = compiled.wire_schema.as_ref().unwrap_or(&tool.input_schema);
        let schema_bytes = serde_json::to_string(&canonicalize_json(effective_schema))
            .map(|s| s.len())
            .unwrap_or(0);
        if schema_bytes > max_input_schema_bytes {
            max_input_schema_bytes = schema_bytes;
            max_input_schema_tool = tool.name.clone();
        }
        if schema_bytes > CODEX_COMPACTION_THRESHOLD_BYTES {
            codex_compaction_warnings.push(SchemaViolation {
                tool_name: tool.name.clone(),
                json_path: "$".to_owned(),
                code: "codex_compaction_threshold_exceeded".to_owned(),
                detail: format!(
                    "normalized inputSchema is {schema_bytes} bytes (exceeds {CODEX_COMPACTION_THRESHOLD_BYTES}-byte Codex compaction threshold)"
                ),
            });
        }
        let (opt_count, union_count) = count_optional_and_union_params(effective_schema, 0);
        total_optional_params += opt_count;
        total_union_params += union_count;
        tool_results.insert(tool.name.clone(), compiled);
    }

    if profile == SchemaProfile::AnthropicStrict {
        if catalog.len() > ANTHROPIC_STRICT_MAX_TOOLS {
            catalog_diagnostics.push(CompileDiagnostic {
                path: "$".to_owned(),
                code: "ANTHROPIC_STRICT_TOOL_LIMIT".to_owned(),
                fidelity: Fidelity::Unsupported,
                enforcement: Enforcement::None,
                distinction_lost: false,
                message: format!(
                    "Catalog has {} strict tools (Anthropic raw strict limit is {ANTHROPIC_STRICT_MAX_TOOLS})",
                    catalog.len()
                ),
                action: "Use ToolProfile::Compact or filter active workflow groups to <= 20 tools"
                    .to_owned(),
            });
        }
        if total_optional_params > ANTHROPIC_STRICT_MAX_OPTIONAL_PARAMS {
            catalog_diagnostics.push(CompileDiagnostic {
                path: "$".to_owned(),
                code: "ANTHROPIC_OPTIONAL_PARAM_LIMIT".to_owned(),
                fidelity: Fidelity::Unsupported,
                enforcement: Enforcement::None,
                distinction_lost: false,
                message: format!(
                    "Catalog has {total_optional_params} optional parameters (Anthropic raw strict limit is {ANTHROPIC_STRICT_MAX_OPTIONAL_PARAMS} combined)"
                ),
                action: "Reduce active strict tools or narrow optional parameter count".to_owned(),
            });
        }
        if total_union_params > ANTHROPIC_STRICT_MAX_UNION_PARAMS {
            catalog_diagnostics.push(CompileDiagnostic {
                path: "$".to_owned(),
                code: "ANTHROPIC_UNION_PARAM_LIMIT".to_owned(),
                fidelity: Fidelity::Unsupported,
                enforcement: Enforcement::None,
                distinction_lost: false,
                message: format!(
                    "Catalog has {total_union_params} union-typed parameters (Anthropic raw strict limit is {ANTHROPIC_STRICT_MAX_UNION_PARAMS} combined)"
                ),
                action: "Flatten union schemas or scope active strict tools".to_owned(),
            });
        }
    }

    let canonical_json = canonical_tools_json(catalog);
    let total_tools_list_bytes = canonical_json.len();
    let fingerprint_sha256 = catalog_fingerprint_sha256(catalog);

    CatalogCompileReport {
        target_id: meta.target_id.to_owned(),
        verified_at: meta.verified_at.to_owned(),
        profile,
        tool_results,
        catalog_diagnostics,
        total_tools_list_bytes,
        max_input_schema_bytes,
        max_input_schema_tool,
        codex_compaction_warnings,
        fingerprint_sha256,
    }
}

fn count_optional_and_union_params(node: &Value, depth: usize) -> (usize, usize) {
    if depth > MAX_SCHEMA_DEPTH {
        return (0, 0);
    }
    let Some(obj) = node.as_object() else {
        return (0, 0);
    };
    let mut opt = 0usize;
    let mut unions = 0usize;
    let req: BTreeSet<&str> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (k, v) in props {
            if !req.contains(k.as_str()) {
                opt += 1;
            }
            if is_union_schema(v) {
                unions += 1;
            }
            let (co, cu) = count_optional_and_union_params(v, depth + 1);
            opt += co;
            unions += cu;
        }
    }
    if let Some(items) = obj.get("items") {
        let (co, cu) = count_optional_and_union_params(items, depth + 1);
        opt += co;
        unions += cu;
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(comb).and_then(Value::as_array) {
            for item in arr {
                let (co, cu) = count_optional_and_union_params(item, depth + 1);
                opt += co;
                unions += cu;
            }
        }
    }
    (opt, unions)
}

fn is_union_schema(node: &Value) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };
    obj.contains_key("anyOf")
        || obj.contains_key("oneOf")
        || matches!(obj.get("type"), Some(Value::Array(arr)) if arr.len() > 1)
}

struct CompilerCtx {
    profile: SchemaProfile,
    opts: CompileOptions,
    defs: BTreeMap<String, Value>,
    active_refs: Vec<String>,
    preserved_defs: BTreeMap<String, Value>,
    node_count: usize,
    null_sentinel_paths: Vec<String>,
    diagnostics: Vec<CompileDiagnostic>,
}

impl CompilerCtx {
    #[allow(clippy::too_many_arguments)]
    fn push_diag(
        &mut self,
        path: impl Into<String>,
        code: impl Into<String>,
        fidelity: Fidelity,
        enforcement: Enforcement,
        distinction_lost: bool,
        message: impl Into<String>,
        action: impl Into<String>,
    ) {
        self.diagnostics.push(CompileDiagnostic {
            path: path.into(),
            code: code.into(),
            fidelity,
            enforcement,
            distinction_lost,
            message: message.into(),
            action: action.into(),
        });
    }

    fn has_unsupported(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.fidelity == Fidelity::Unsupported)
    }

    fn preflight_security(&mut self, node: &Value, path: &str, depth: usize) {
        self.node_count += 1;
        if self.node_count > MAX_SCHEMA_NODES {
            if !self
                .diagnostics
                .iter()
                .any(|d| d.code == "SCHEMA_COMPLEXITY_LIMIT")
            {
                self.push_diag(
                    path,
                    "SCHEMA_COMPLEXITY_LIMIT",
                    Fidelity::Unsupported,
                    Enforcement::None,
                    true,
                    format!("Schema exceeds maximum {MAX_SCHEMA_NODES} AST nodes"),
                    "Flatten or split the schema before compilation",
                );
            }
            return;
        }
        if depth > MAX_SCHEMA_DEPTH {
            self.push_diag(
                path,
                "SCHEMA_DEPTH_EXCEEDED",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                format!("Schema nesting depth exceeds maximum {MAX_SCHEMA_DEPTH}"),
                "Reduce schema nesting depth",
            );
            return;
        }
        let Some(map) = node.as_object() else {
            return;
        };
        if let Some(id_str) = map.get("$id").and_then(Value::as_str)
            && is_external_uri(id_str)
        {
            self.push_diag(
                format!("{path}.$id"),
                "EXTERNAL_ID_FORBIDDEN",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                format!(
                    "External $id URI '{}' is forbidden (SSRF protection)",
                    sanitize_untrusted_text(id_str, MAX_UNTRUSTED_ERROR_ECHO_CHARS)
                ),
                "Remove external $id URIs and inline local definitions",
            );
        }
        if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
            if is_external_uri(ref_str) || !ref_str.starts_with("#/") {
                self.push_diag(
                    format!("{path}.$ref"),
                    "EXTERNAL_REF_FORBIDDEN",
                    Fidelity::Unsupported,
                    Enforcement::None,
                    true,
                    format!(
                        "External or non-local $ref '{}' is forbidden (never dereference network/filesystem URIs)",
                        sanitize_untrusted_text(ref_str, MAX_UNTRUSTED_ERROR_ECHO_CHARS)
                    ),
                    "Resolve and inline trusted definitions explicitly before compiling",
                );
            } else {
                let key = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"));
                if let Some(k) = key {
                    if !self.defs.contains_key(k) {
                        self.push_diag(
                            format!("{path}.$ref"),
                            "UNRESOLVED_REF",
                            Fidelity::Unsupported,
                            Enforcement::None,
                            true,
                            format!("Internal $ref '{ref_str}' target '{k}' not found in $defs/definitions"),
                            "Define the referenced schema in root $defs",
                        );
                    }
                } else {
                    self.push_diag(
                        format!("{path}.$ref"),
                        "UNSUPPORTED_REF_POINTER",
                        Fidelity::Unsupported,
                        Enforcement::None,
                        true,
                        format!("Unsupported JSON Pointer $ref '{ref_str}'"),
                        "Reference definitions under #/$defs/<Name>",
                    );
                }
            }
        }
        for (k, v) in map {
            if matches!(k.as_str(), "properties" | "$defs" | "definitions")
                && let Some(sub) = v.as_object()
            {
                for (sk, sv) in sub {
                    self.preflight_security(sv, &format!("{path}.{k}.{sk}"), depth + 1);
                }
            } else if k == "items" {
                match v {
                    Value::Array(arr) => {
                        for (idx, item) in arr.iter().enumerate() {
                            self.preflight_security(
                                item,
                                &format!("{path}.items[{idx}]"),
                                depth + 1,
                            );
                        }
                    }
                    other => self.preflight_security(other, &format!("{path}.items"), depth + 1),
                }
            } else if k == "additionalProperties" && v.is_object() {
                self.preflight_security(v, &format!("{path}.additionalProperties"), depth + 1);
            } else if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf")
                && let Some(arr) = v.as_array()
            {
                for (idx, item) in arr.iter().enumerate() {
                    self.preflight_security(item, &format!("{path}.{k}[{idx}]"), depth + 1);
                }
            }
        }
    }

    fn compile_node(&mut self, node: &Value, path: &str, depth: usize, is_root: bool) -> Value {
        if depth > MAX_SCHEMA_DEPTH {
            self.push_diag(
                path,
                "SCHEMA_DEPTH_EXCEEDED",
                Fidelity::Unsupported,
                Enforcement::None,
                true,
                format!("Exceeded max schema depth {MAX_SCHEMA_DEPTH}"),
                "Flatten schema nesting",
            );
            return json!({ "type": "object" });
        }

        match node {
            Value::Bool(b) => {
                if self.opts.allow_lossy_widening {
                    self.push_diag(
                        path,
                        "BOOLEAN_SCHEMA_COERCED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!("Boolean JSON schema '{b}' coerced to object schema"),
                        "Replace boolean schemas with explicit typed object schemas",
                    );
                    json!({ "type": "object" })
                } else {
                    self.push_diag(
                        path,
                        "BOOLEAN_SCHEMA_FORBIDDEN",
                        Fidelity::Unsupported,
                        Enforcement::None,
                        true,
                        format!("Bare boolean JSON schema '{b}' is forbidden"),
                        "Replace with an explicit object/typed JSON schema",
                    );
                    json!({ "type": "object" })
                }
            }
            Value::Object(map) => {
                // Handle internal `$ref` resolution and recursion detection (C17, C18).
                if let Some(Value::String(ref_str)) = map.get("$ref")
                    && let Some(key) = ref_str
                        .strip_prefix("#/$defs/")
                        .or_else(|| ref_str.strip_prefix("#/definitions/"))
                    && let Some(target) = self.defs.get(key).cloned()
                {
                    if self.active_refs.iter().any(|r| r == key) {
                        // Recursive cycle detected!
                        match self.profile {
                            SchemaProfile::StrictMcp
                            | SchemaProfile::OpenAi
                            | SchemaProfile::OpenAiStrict
                            | SchemaProfile::DeepSeekStrict => {
                                let mut out = Map::new();
                                out.insert(
                                    "$ref".to_owned(),
                                    Value::String(format!("#/$defs/{key}")),
                                );
                                if let Some(desc) = map.get("description") {
                                    out.insert("description".to_owned(), desc.clone());
                                }
                                return Value::Object(out);
                            }
                            SchemaProfile::AnthropicStrict
                            | SchemaProfile::Gemini
                            | SchemaProfile::OpenApi => {
                                self.push_diag(
                                    path,
                                    "RECURSIVE_REF_UNSUPPORTED",
                                    Fidelity::Unsupported,
                                    Enforcement::None,
                                    true,
                                    format!(
                                        "Recursive $ref '#/$defs/{key}' is unsupported by {}",
                                        self.profile.as_str()
                                    ),
                                    "Unroll bounded recursion or use a non-recursive schema",
                                );
                                return json!({ "type": "object" });
                            }
                        }
                    }

                    let is_recursive_target = schema_references_def(&target, key, &self.defs, 0);
                    if is_recursive_target
                        && matches!(
                            self.profile,
                            SchemaProfile::StrictMcp
                                | SchemaProfile::OpenAi
                                | SchemaProfile::OpenAiStrict
                                | SchemaProfile::DeepSeekStrict
                        )
                    {
                        self.active_refs.push(key.to_owned());
                        if !self.preserved_defs.contains_key(key) {
                            let compiled_def = self.compile_node(
                                &target,
                                &format!("$.$defs.{key}"),
                                depth + 1,
                                false,
                            );
                            self.preserved_defs.insert(key.to_owned(), compiled_def);
                        }
                        self.active_refs.pop();
                        let mut out = Map::new();
                        out.insert("$ref".to_owned(), Value::String(format!("#/$defs/{key}")));
                        if let Some(desc) = map.get("description") {
                            out.insert("description".to_owned(), desc.clone());
                        }
                        return Value::Object(out);
                    }

                    self.active_refs.push(key.to_owned());
                    let mut resolved = self.compile_node(&target, path, depth + 1, is_root);
                    self.active_refs.pop();
                    if let Value::Object(ref mut out) = resolved
                        && let Some(desc) = map.get("description")
                    {
                        out.entry("description".to_owned())
                            .or_insert_with(|| desc.clone());
                    }
                    return resolved;
                }

                // Target-specific combiners (`allOf`, `oneOf`, `anyOf`).
                if matches!(self.profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                    if let Some(Value::Array(subschemas)) = map.get("allOf") {
                        return self.compile_gemini_openapi_allof(map, subschemas, path, depth);
                    }
                    for combiner in ["oneOf", "anyOf"] {
                        if let Some(Value::Array(variants)) = map.get(combiner) {
                            return self.compile_gemini_openapi_union(
                                map, combiner, variants, path, depth,
                            );
                        }
                    }
                }

                // Strict targets: `allOf` / `not` / conditionals handling (C16).
                if matches!(
                    self.profile,
                    SchemaProfile::OpenAiStrict
                        | SchemaProfile::AnthropicStrict
                        | SchemaProfile::DeepSeekStrict
                ) {
                    for forbidden in ["not", "if", "then", "else", "dependentSchemas"] {
                        if map.contains_key(forbidden) {
                            self.push_diag(
                                format!("{path}.{forbidden}"),
                                "UNSUPPORTED_KEYWORD",
                                Fidelity::Unsupported,
                                Enforcement::None,
                                true,
                                format!(
                                    "Keyword '{forbidden}' is rejected by {}",
                                    self.profile.as_str()
                                ),
                                "Express constraints without conditional/negation keywords",
                            );
                        }
                    }
                    if let Some(Value::Array(subschemas)) = map.get("allOf") {
                        if subschemas.len() == 1 {
                            let mut merged =
                                self.compile_node(&subschemas[0], path, depth + 1, is_root);
                            if let Value::Object(ref mut out) = merged
                                && let Some(desc) = map.get("description")
                            {
                                out.entry("description".to_owned())
                                    .or_insert_with(|| desc.clone());
                            }
                            return merged;
                        }
                        self.push_diag(
                            format!("{path}.allOf"),
                            "ALLOF_UNSUPPORTED",
                            Fidelity::Unsupported,
                            Enforcement::None,
                            true,
                            format!(
                                "Multi-branch 'allOf' is unsupported by {}",
                                self.profile.as_str()
                            ),
                            "Merge subschemas into a single flat object in the source contract",
                        );
                    }
                }

                // Collect source required set before transforming properties.
                let source_required: BTreeSet<String> = map
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();

                let mut out = Map::new();
                let mut wire_required: BTreeSet<String> = source_required.clone();

                for (k, v) in map {
                    match k.as_str() {
                        "$schema" | "$defs" | "definitions" | "title" => continue,
                        "additionalProperties" => {
                            self.compile_additional_properties(v, path, depth, &mut out);
                        }
                        "format" => {
                            self.compile_format(v, path, &mut out);
                        }
                        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
                        | "multipleOf" => {
                            self.compile_numeric_bound(k, v, path, &mut out);
                        }
                        "minLength" | "maxLength" => {
                            self.compile_length_bound(k, v, path, &mut out);
                        }
                        "minItems" | "maxItems" => {
                            self.compile_array_bound(k, v, path, &mut out);
                        }
                        "type" => {
                            self.compile_type(v, path, &mut out);
                        }
                        "oneOf" => {
                            self.compile_oneof(v, path, depth, &mut out);
                        }
                        "anyOf" => {
                            if let Value::Array(arr) = v {
                                let compiled_arr: Vec<Value> = arr
                                    .iter()
                                    .enumerate()
                                    .map(|(i, item)| {
                                        self.compile_node(
                                            item,
                                            &format!("{path}.anyOf[{i}]"),
                                            depth + 1,
                                            false,
                                        )
                                    })
                                    .collect();
                                out.insert("anyOf".to_owned(), Value::Array(compiled_arr));
                            }
                        }
                        "allOf" => {
                            if let Value::Array(arr) = v {
                                let compiled_arr: Vec<Value> = arr
                                    .iter()
                                    .enumerate()
                                    .map(|(i, item)| {
                                        self.compile_node(
                                            item,
                                            &format!("{path}.allOf[{i}]"),
                                            depth + 1,
                                            false,
                                        )
                                    })
                                    .collect();
                                out.insert("allOf".to_owned(), Value::Array(compiled_arr));
                            }
                        }
                        "properties" => {
                            if let Value::Object(props) = v {
                                let mut new_props = Map::new();
                                for (pk, pv) in props {
                                    let prop_path = format!("{path}.{pk}");
                                    let is_req = source_required.contains(pk);
                                    let src_nullable = self.is_schema_nullable(pv, 0);
                                    let mut compiled_prop =
                                        self.compile_node(pv, &prop_path, depth + 1, false);

                                    if self.profile == SchemaProfile::OpenAiStrict && !is_req {
                                        if src_nullable {
                                            // C05: optional T | null collapses missing vs explicit null!
                                            self.push_diag(
                                                &prop_path,
                                                "OPTIONAL_NULLABLE_STATE_COLLAPSE",
                                                Fidelity::Lossy,
                                                Enforcement::None,
                                                true,
                                                format!(
                                                    "Optional nullable property '{pk}' collapses missing vs explicit null on OpenAI strict"
                                                ),
                                                "reject",
                                            );
                                            wire_required.insert(pk.clone());
                                        } else {
                                            // C04: optional non-nullable T -> required T | null + decoder
                                            compiled_prop = make_schema_nullable(compiled_prop);
                                            wire_required.insert(pk.clone());
                                            self.null_sentinel_paths.push(prop_path.clone());
                                            self.push_diag(
                                                &prop_path,
                                                "OPTIONAL_NULL_SENTINEL",
                                                Fidelity::Reversible,
                                                Enforcement::Grammar,
                                                false,
                                                format!(
                                                    "Encoded optional non-nullable property '{pk}' as required nullable wire sentinel"
                                                ),
                                                "Decode wire null back to missing via null-sentinel-to-missing before source validation",
                                            );
                                        }
                                    } else if self.profile == SchemaProfile::DeepSeekStrict
                                        && !is_req
                                    {
                                        // DeepSeek strict beta requires every property in `required`
                                        // and does not document `null` encoding; never guess.
                                        self.push_diag(
                                            &prop_path,
                                            "DEEPSEEK_OPTIONAL_UNSUPPORTED_IN_STRICT",
                                            Fidelity::Unsupported,
                                            Enforcement::None,
                                            true,
                                            format!(
                                                "Optional property '{pk}' cannot be losslessly compiled for deepseek.beta.chat.function.strict (null encoding undocumented)"
                                            ),
                                            "Use non-strict DeepSeek chat tools (SchemaProfile::OpenAi) or require all properties in the source contract",
                                        );
                                    }

                                    new_props.insert(pk.clone(), compiled_prop);
                                }
                                out.insert("properties".to_owned(), Value::Object(new_props));
                            }
                        }
                        "required" => {
                            // Handled after `properties` so wire_required stays canonical.
                        }
                        "items" => {
                            let transformed = match v {
                                Value::Bool(b) => {
                                    if self.opts.allow_lossy_widening {
                                        self.push_diag(
                                            format!("{path}.items"),
                                            "BOOLEAN_SCHEMA_COERCED",
                                            Fidelity::Lossy,
                                            Enforcement::Runtime,
                                            false,
                                            format!(
                                                "Boolean array items '{b}' coerced to object schema"
                                            ),
                                            "Declare an explicit schema-valued items object",
                                        );
                                        json!({ "type": "object" })
                                    } else {
                                        self.push_diag(
                                            format!("{path}.items"),
                                            "BOOLEAN_SCHEMA_FORBIDDEN",
                                            Fidelity::Unsupported,
                                            Enforcement::None,
                                            true,
                                            format!("Boolean array items '{b}' is forbidden"),
                                            "Declare an explicit schema-valued items object",
                                        );
                                        json!({ "type": "object" })
                                    }
                                }
                                Value::Array(arr) => arr
                                    .first()
                                    .map(|first| {
                                        self.compile_node(
                                            first,
                                            &format!("{path}.items"),
                                            depth + 1,
                                            false,
                                        )
                                    })
                                    .unwrap_or_else(|| json!({ "type": "object" })),
                                other => self.compile_node(
                                    other,
                                    &format!("{path}.items"),
                                    depth + 1,
                                    false,
                                ),
                            };
                            out.insert("items".to_owned(), transformed);
                        }
                        _ => {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                }

                // Re-attach canonicalized `required` array.
                let is_object_node = out.get("type").and_then(Value::as_str) == Some("object")
                    || out.contains_key("properties");
                let has_props = out
                    .get("properties")
                    .and_then(Value::as_object)
                    .is_some_and(|p| !p.is_empty());

                if is_object_node {
                    if !wire_required.is_empty() {
                        out.insert(
                            "required".to_owned(),
                            Value::Array(wire_required.into_iter().map(Value::String).collect()),
                        );
                    } else if matches!(
                        self.profile,
                        SchemaProfile::OpenAiStrict | SchemaProfile::DeepSeekStrict
                    ) {
                        out.entry("properties".to_owned())
                            .or_insert_with(|| Value::Object(Map::new()));
                        out.insert("required".to_owned(), Value::Array(Vec::new()));
                    }
                }

                // Genuine no-argument object shape (C01):
                // MCP 2026-07-28 uses `{"type":"object","additionalProperties":false}` without
                // empty `"properties":{}` or `"required":[]` bloat when genuinely no-arg.
                if is_root
                    && is_object_node
                    && !has_props
                    && out
                        .get("required")
                        .and_then(Value::as_array)
                        .is_none_or(Vec::is_empty)
                    && matches!(
                        map.get("additionalProperties"),
                        None | Some(Value::Bool(false))
                    )
                {
                    match self.profile {
                        SchemaProfile::StrictMcp => {
                            out.remove("properties");
                            out.remove("required");
                            out.insert("additionalProperties".to_owned(), Value::Bool(false));
                        }
                        SchemaProfile::OpenAiStrict | SchemaProfile::DeepSeekStrict => {
                            out.insert("properties".to_owned(), Value::Object(Map::new()));
                            out.insert("required".to_owned(), Value::Array(Vec::new()));
                            out.insert("additionalProperties".to_owned(), Value::Bool(false));
                        }
                        SchemaProfile::AnthropicStrict => {
                            out.remove("required");
                            out.insert("additionalProperties".to_owned(), Value::Bool(false));
                        }
                        SchemaProfile::OpenAi => {
                            out.entry("additionalProperties".to_owned())
                                .or_insert(Value::Bool(false));
                        }
                        SchemaProfile::Gemini | SchemaProfile::OpenApi => {
                            out.remove("additionalProperties");
                            out.entry("properties".to_owned())
                                .or_insert_with(|| Value::Object(Map::new()));
                        }
                    }
                }

                // Ensure arrays always have a typed `items` schema.
                if out.get("type").and_then(Value::as_str) == Some("array") {
                    match out.get("items") {
                        Some(Value::Object(item_obj))
                            if item_obj.contains_key("type")
                                || item_obj.contains_key("$ref")
                                || item_obj.contains_key("anyOf") => {}
                        _ => {
                            self.push_diag(
                                format!("{path}.items"),
                                "UNTYPED_ARRAY_ITEMS_COERCED",
                                Fidelity::Lossy,
                                Enforcement::Runtime,
                                false,
                                "Array schema lacked a typed items definition; coerced to object",
                                "Provide an explicit typed items schema",
                            );
                            out.insert("items".to_owned(), json!({ "type": "object" }));
                        }
                    }
                }

                // Gemini / OpenAPI require concrete string `type` on every node.
                if matches!(self.profile, SchemaProfile::Gemini | SchemaProfile::OpenApi)
                    && !out.get("type").is_some_and(Value::is_string)
                {
                    out.insert("type".to_owned(), Value::String("object".to_owned()));
                }

                // Close objects on strict targets (and on OpenAI non-strict when properties exist).
                if is_object_node {
                    match self.profile {
                        SchemaProfile::OpenAiStrict
                        | SchemaProfile::AnthropicStrict
                        | SchemaProfile::DeepSeekStrict => {
                            if !out.contains_key("additionalProperties") {
                                if !has_props
                                    && !is_root
                                    && map.get("properties").is_none()
                                    && map.get("additionalProperties").is_none()
                                {
                                    // Untyped free-form object without properties (e.g. Value/Map)
                                    self.push_diag(
                                        path,
                                        "OPEN_OBJECT_UNSUPPORTED",
                                        Fidelity::Unsupported,
                                        Enforcement::None,
                                        true,
                                        format!(
                                            "Unconstrained open object cannot be represented in {} (requires additionalProperties: false)",
                                            self.profile.as_str()
                                        ),
                                        "Declare explicit object properties or use a non-strict target profile",
                                    );
                                } else {
                                    out.insert(
                                        "additionalProperties".to_owned(),
                                        Value::Bool(false),
                                    );
                                }
                            }
                        }
                        SchemaProfile::OpenAi => {
                            if out.contains_key("properties") {
                                out.entry("additionalProperties".to_owned())
                                    .or_insert(Value::Bool(false));
                            }
                        }
                        SchemaProfile::StrictMcp => {
                            if is_root {
                                out.entry("additionalProperties".to_owned())
                                    .or_insert(Value::Bool(false));
                            }
                        }
                        SchemaProfile::Gemini | SchemaProfile::OpenApi => {}
                    }
                }

                Value::Object(out)
            }
            other => other.clone(),
        }
    }

    fn compile_additional_properties(
        &mut self,
        v: &Value,
        path: &str,
        depth: usize,
        out: &mut Map<String, Value>,
    ) {
        let is_open = matches!(v, Value::Bool(true) | Value::Object(_));
        match self.profile {
            SchemaProfile::Gemini | SchemaProfile::OpenApi => {
                if v == &Value::Bool(false) {
                    self.push_diag(
                        format!("{path}.additionalProperties"),
                        "ADDITIONAL_PROPERTIES_STRIPPED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!(
                            "additionalProperties: false stripped for {} (enforced at runtime)",
                            self.profile.as_str()
                        ),
                        "Validate closed object policy in runtime source validator",
                    );
                } else if is_open {
                    self.push_diag(
                        format!("{path}.additionalProperties"),
                        "OPEN_OBJECT_CONSTRAINT_STRIPPED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!(
                            "additionalProperties map schema stripped for {} (enforced at runtime)",
                            self.profile.as_str()
                        ),
                        "Validate map value types in runtime source validator",
                    );
                }
            }
            SchemaProfile::OpenAiStrict
            | SchemaProfile::AnthropicStrict
            | SchemaProfile::DeepSeekStrict => {
                if is_open {
                    // C07: intentionally open object cannot be closed silently.
                    self.push_diag(
                        format!("{path}.additionalProperties"),
                        "OPEN_OBJECT_UNSUPPORTED",
                        Fidelity::Unsupported,
                        Enforcement::None,
                        true,
                        format!(
                            "Intentionally open object (additionalProperties != false) is unsupported by {}",
                            self.profile.as_str()
                        ),
                        "Model key/value pairs as an explicit array of {key, value} objects or use a non-strict target",
                    );
                } else {
                    out.insert("additionalProperties".to_owned(), Value::Bool(false));
                }
            }
            SchemaProfile::StrictMcp | SchemaProfile::OpenAi => {
                if v.is_object() {
                    let compiled = self.compile_node(
                        v,
                        &format!("{path}.additionalProperties"),
                        depth + 1,
                        false,
                    );
                    out.insert("additionalProperties".to_owned(), compiled);
                } else {
                    out.insert("additionalProperties".to_owned(), v.clone());
                }
            }
        }
    }

    fn compile_format(&mut self, v: &Value, path: &str, out: &mut Map<String, Value>) {
        let fmt = v.as_str().unwrap_or_default();
        if crate::schemas::RUST_NUMERIC_FORMATS.contains(&fmt) {
            return;
        }
        match self.profile {
            SchemaProfile::StrictMcp | SchemaProfile::OpenAi | SchemaProfile::OpenApi => {
                out.insert("format".to_owned(), v.clone());
            }
            SchemaProfile::Gemini => {
                self.push_diag(
                    format!("{path}.format"),
                    "UNSUPPORTED_FORMAT_STRIPPED",
                    Fidelity::Lossy,
                    Enforcement::Runtime,
                    false,
                    format!("Format '{fmt}' stripped for Gemini FunctionDeclaration"),
                    "Enforce format constraint in runtime validator",
                );
            }
            SchemaProfile::OpenAiStrict => {
                if OPENAI_STRICT_FORMATS.contains(&fmt) {
                    out.insert("format".to_owned(), v.clone());
                } else {
                    self.push_diag(
                        format!("{path}.format"),
                        "UNSUPPORTED_FORMAT_STRIPPED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!(
                            "Format '{fmt}' is not in OpenAI strict allowlist; stripped to runtime"
                        ),
                        "Enforce format constraint in runtime validator",
                    );
                }
            }
            SchemaProfile::AnthropicStrict => {
                if ANTHROPIC_STRICT_FORMATS.contains(&fmt) {
                    out.insert("format".to_owned(), v.clone());
                } else {
                    self.push_diag(
                        format!("{path}.format"),
                        "UNSUPPORTED_FORMAT_STRIPPED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!("Format '{fmt}' is not in Anthropic strict allowlist; stripped to runtime"),
                        "Enforce format constraint in runtime validator",
                    );
                }
            }
            SchemaProfile::DeepSeekStrict => {
                if DEEPSEEK_STRICT_FORMATS.contains(&fmt) {
                    out.insert("format".to_owned(), v.clone());
                } else {
                    self.push_diag(
                        format!("{path}.format"),
                        "UNSUPPORTED_FORMAT_STRIPPED",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!("Format '{fmt}' is not in DeepSeek strict beta allowlist (email, hostname, ipv4, ipv6, uuid); stripped to runtime"),
                        "Enforce format constraint in runtime validator",
                    );
                }
            }
        }
    }

    fn compile_numeric_bound(
        &mut self,
        keyword: &str,
        v: &Value,
        path: &str,
        out: &mut Map<String, Value>,
    ) {
        match self.profile {
            SchemaProfile::Gemini | SchemaProfile::AnthropicStrict => {
                self.push_diag(
                    format!("{path}.{keyword}"),
                    "CONSTRAINT_STRIPPED_TO_RUNTIME",
                    Fidelity::Lossy,
                    Enforcement::Runtime,
                    false,
                    format!(
                        "Numeric keyword '{keyword}' stripped for {} (enforced at runtime)",
                        self.profile.as_str()
                    ),
                    "Validate numeric bounds in runtime source validator",
                );
            }
            SchemaProfile::StrictMcp
            | SchemaProfile::OpenAi
            | SchemaProfile::OpenAiStrict
            | SchemaProfile::DeepSeekStrict
            | SchemaProfile::OpenApi => {
                out.insert(keyword.to_owned(), v.clone());
            }
        }
    }

    fn compile_length_bound(
        &mut self,
        keyword: &str,
        v: &Value,
        path: &str,
        out: &mut Map<String, Value>,
    ) {
        match self.profile {
            SchemaProfile::Gemini
            | SchemaProfile::AnthropicStrict
            | SchemaProfile::DeepSeekStrict => {
                self.push_diag(
                    format!("{path}.{keyword}"),
                    "KEYWORD_STRIPPED_TO_RUNTIME",
                    Fidelity::Lossy,
                    Enforcement::Runtime,
                    false,
                    format!(
                        "String length keyword '{keyword}' rejected by {}; stripped to runtime",
                        self.profile.as_str()
                    ),
                    "Validate string length in runtime source validator",
                );
            }
            SchemaProfile::StrictMcp
            | SchemaProfile::OpenAi
            | SchemaProfile::OpenAiStrict
            | SchemaProfile::OpenApi => {
                out.insert(keyword.to_owned(), v.clone());
            }
        }
    }

    fn compile_array_bound(
        &mut self,
        keyword: &str,
        v: &Value,
        path: &str,
        out: &mut Map<String, Value>,
    ) {
        match self.profile {
            SchemaProfile::Gemini | SchemaProfile::DeepSeekStrict => {
                self.push_diag(
                    format!("{path}.{keyword}"),
                    "KEYWORD_STRIPPED_TO_RUNTIME",
                    Fidelity::Lossy,
                    Enforcement::Runtime,
                    false,
                    format!(
                        "Array bound keyword '{keyword}' unsupported by {}; stripped to runtime",
                        self.profile.as_str()
                    ),
                    "Validate array bounds in runtime source validator",
                );
            }
            SchemaProfile::AnthropicStrict => {
                // Anthropic raw strict only supports `minItems` of 0 or 1.
                if keyword == "minItems" && matches!(v.as_u64(), Some(0 | 1)) {
                    out.insert(keyword.to_owned(), v.clone());
                } else {
                    self.push_diag(
                        format!("{path}.{keyword}"),
                        "CONSTRAINT_STRIPPED_TO_RUNTIME",
                        Fidelity::Lossy,
                        Enforcement::Runtime,
                        false,
                        format!(
                            "Array bound '{keyword}'={v} unsupported by Anthropic raw strict; stripped to runtime"
                        ),
                        "Validate array bounds in runtime source validator",
                    );
                }
            }
            SchemaProfile::StrictMcp
            | SchemaProfile::OpenAi
            | SchemaProfile::OpenAiStrict
            | SchemaProfile::OpenApi => {
                out.insert(keyword.to_owned(), v.clone());
            }
        }
    }

    fn compile_type(&mut self, v: &Value, path: &str, out: &mut Map<String, Value>) {
        if let Value::Array(types) = v {
            match self.profile {
                SchemaProfile::StrictMcp
                | SchemaProfile::OpenAiStrict
                | SchemaProfile::AnthropicStrict => {
                    out.insert("type".to_owned(), v.clone());
                }
                SchemaProfile::DeepSeekStrict => {
                    let non_null: Vec<&str> = types
                        .iter()
                        .filter_map(Value::as_str)
                        .filter(|t| *t != "null")
                        .collect();
                    if non_null.len() < types.len() {
                        self.push_diag(
                            format!("{path}.type"),
                            "DEEPSEEK_NULL_TYPE_UNSUPPORTED",
                            Fidelity::Unsupported,
                            Enforcement::None,
                            true,
                            "Nullable type array is undocumented in DeepSeek strict beta",
                            "Use non-strict DeepSeek chat tools or non-nullable schema",
                        );
                    }
                    out.insert("type".to_owned(), v.clone());
                }
                SchemaProfile::OpenApi => {
                    let non_null: Vec<&str> = types
                        .iter()
                        .filter_map(Value::as_str)
                        .filter(|t| *t != "null")
                        .collect();
                    let single = non_null.first().copied().unwrap_or("string");
                    out.insert("type".to_owned(), Value::String(single.to_owned()));
                    if non_null.len() < types.len() {
                        out.insert("nullable".to_owned(), Value::Bool(true));
                    }
                    if non_null.len() > 1 {
                        self.push_diag(
                            format!("{path}.type"),
                            "MULTI_TYPE_COLLAPSED",
                            Fidelity::Lossy,
                            Enforcement::Runtime,
                            false,
                            format!("Multi-type array collapsed to '{single}' for OpenAPI 3.0"),
                            "Validate union types in runtime validator",
                        );
                    }
                }
                SchemaProfile::Gemini | SchemaProfile::OpenAi => {
                    let non_null: Vec<&str> = types
                        .iter()
                        .filter_map(Value::as_str)
                        .filter(|t| *t != "null")
                        .collect();
                    let single = non_null.first().copied().unwrap_or("string");
                    out.insert("type".to_owned(), Value::String(single.to_owned()));
                    if non_null.len() < types.len() || non_null.len() > 1 {
                        self.push_diag(
                            format!("{path}.type"),
                            "TYPE_ARRAY_COLLAPSED",
                            Fidelity::Lossy,
                            Enforcement::Runtime,
                            false,
                            format!(
                                "Type array {v} collapsed to '{single}' for {}",
                                self.profile.as_str()
                            ),
                            "Enforce exact nullability/type union in runtime validator",
                        );
                    }
                }
            }
        } else {
            out.insert("type".to_owned(), v.clone());
        }
    }

    fn compile_oneof(&mut self, v: &Value, path: &str, depth: usize, out: &mut Map<String, Value>) {
        let Some(arr) = v.as_array() else {
            return;
        };
        let compiled_arr: Vec<Value> = arr
            .iter()
            .enumerate()
            .map(|(i, item)| {
                self.compile_node(item, &format!("{path}.oneOf[{i}]"), depth + 1, false)
            })
            .collect();
        match self.profile {
            SchemaProfile::StrictMcp => {
                out.insert("oneOf".to_owned(), Value::Array(compiled_arr));
            }
            SchemaProfile::AnthropicStrict
            | SchemaProfile::OpenAiStrict
            | SchemaProfile::OpenAi
            | SchemaProfile::DeepSeekStrict => {
                // C15 / C38: lower `oneOf` to `anyOf` with explicit diagnostic and runtime exclusivity.
                self.push_diag(
                    format!("{path}.oneOf"),
                    "ONEOF_LOWERED_TO_ANYOF",
                    Fidelity::Lossy,
                    Enforcement::Runtime,
                    false,
                    format!(
                        "Lowered 'oneOf' to 'anyOf' for {} (exclusive match enforced at runtime)",
                        self.profile.as_str()
                    ),
                    "Validate single-branch exclusivity in runtime source validator",
                );
                out.insert("anyOf".to_owned(), Value::Array(compiled_arr));
            }
            SchemaProfile::Gemini | SchemaProfile::OpenApi => {
                // Already handled in compile_gemini_openapi_union above.
                out.insert("anyOf".to_owned(), Value::Array(compiled_arr));
            }
        }
    }

    fn compile_gemini_openapi_allof(
        &mut self,
        map: &Map<String, Value>,
        subschemas: &[Value],
        path: &str,
        depth: usize,
    ) -> Value {
        let mut merged = Map::new();
        let mut merged_props = Map::new();
        let mut merged_required: BTreeSet<String> = BTreeSet::new();
        if subschemas.len() > 1 {
            self.push_diag(
                format!("{path}.allOf"),
                "ALLOF_MERGED",
                Fidelity::Lossy,
                Enforcement::Runtime,
                false,
                format!("Merged allOf subschemas for {}", self.profile.as_str()),
                "Validate full allOf semantics at runtime",
            );
        }
        for (idx, sub) in subschemas.iter().enumerate() {
            let transformed =
                self.compile_node(sub, &format!("{path}.allOf[{idx}]"), depth + 1, false);
            if let Value::Object(sub_obj) = transformed {
                for (sk, sv) in sub_obj {
                    match sk.as_str() {
                        "properties" => {
                            if let Value::Object(props) = sv {
                                for (pk, pv) in props {
                                    merged_props.insert(pk, pv);
                                }
                            }
                        }
                        "required" => {
                            if let Value::Array(reqs) = sv {
                                for r in reqs {
                                    if let Some(s) = r.as_str() {
                                        merged_required.insert(s.to_owned());
                                    }
                                }
                            }
                        }
                        _ => {
                            merged.entry(sk).or_insert(sv);
                        }
                    }
                }
            }
        }
        for (k, v) in map {
            match k.as_str() {
                "allOf"
                | "$schema"
                | "$defs"
                | "definitions"
                | "title"
                | "additionalProperties" => continue,
                "format" | "minimum" | "maximum" | "minLength" | "maxLength" | "minItems"
                | "maxItems"
                    if self.profile == SchemaProfile::Gemini =>
                {
                    continue;
                }
                "properties" => {
                    if let Value::Object(props) = v {
                        for (pk, pv) in props {
                            merged_props.insert(
                                pk.clone(),
                                self.compile_node(pv, &format!("{path}.{pk}"), depth + 1, false),
                            );
                        }
                    }
                }
                "required" => {
                    if let Value::Array(reqs) = v {
                        for r in reqs {
                            if let Some(s) = r.as_str() {
                                merged_required.insert(s.to_owned());
                            }
                        }
                    }
                }
                _ => {
                    merged.insert(k.clone(), v.clone());
                }
            }
        }
        if !merged_props.is_empty() {
            merged.insert("properties".to_owned(), Value::Object(merged_props));
            merged
                .entry("type".to_owned())
                .or_insert_with(|| Value::String("object".to_owned()));
        }
        if !merged_required.is_empty() {
            merged.insert(
                "required".to_owned(),
                Value::Array(merged_required.into_iter().map(Value::String).collect()),
            );
        }
        if !merged.get("type").is_some_and(Value::is_string) {
            merged.insert("type".to_owned(), Value::String("object".to_owned()));
        }
        Value::Object(merged)
    }

    fn compile_gemini_openapi_union(
        &mut self,
        map: &Map<String, Value>,
        combiner: &str,
        variants: &[Value],
        path: &str,
        depth: usize,
    ) -> Value {
        let non_null: Vec<&Value> = variants.iter().filter(|v| !is_null_schema(v)).collect();
        let had_null = non_null.len() < variants.len();
        if non_null.len() > 1 {
            self.push_diag(
                format!("{path}.{combiner}"),
                "UNION_COLLAPSED_TO_FIRST_BRANCH",
                Fidelity::Lossy,
                Enforcement::Runtime,
                false,
                format!(
                    "Collapsed {}-branch '{combiner}' to first non-null branch for {}",
                    non_null.len(),
                    self.profile.as_str()
                ),
                "Validate all union branches at runtime",
            );
        } else if had_null && self.profile == SchemaProfile::Gemini {
            self.push_diag(
                format!("{path}.{combiner}"),
                "NULLABLE_UNION_UNWRAPPED",
                Fidelity::Lossy,
                Enforcement::Runtime,
                false,
                "Unwrapped nullable union branch for Gemini FunctionDeclaration",
                "Enforce nullability semantics at runtime",
            );
        }
        let mut chosen = if let Some(first) = non_null.first() {
            self.compile_node(first, path, depth + 1, false)
        } else {
            json!({ "type": "string" })
        };
        if let Value::Object(ref mut out) = chosen {
            if let Some(desc) = map.get("description") {
                out.entry("description".to_owned())
                    .or_insert_with(|| desc.clone());
            }
            if had_null && self.profile == SchemaProfile::OpenApi {
                out.insert("nullable".to_owned(), Value::Bool(true));
            }
            if !out.get("type").is_some_and(Value::is_string) {
                out.insert("type".to_owned(), Value::String("object".to_owned()));
            }
        }
        chosen
    }

    fn is_schema_nullable(&self, node: &Value, depth: usize) -> bool {
        if depth > MAX_SCHEMA_DEPTH {
            return false;
        }
        let Some(obj) = node.as_object() else {
            return false;
        };
        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str)
            && let Some(key) = ref_str
                .strip_prefix("#/$defs/")
                .or_else(|| ref_str.strip_prefix("#/definitions/"))
            && let Some(target) = self.defs.get(key)
        {
            return self.is_schema_nullable(target, depth + 1);
        }
        if obj.get("nullable") == Some(&Value::Bool(true)) {
            return true;
        }
        if let Some(ty) = obj.get("type") {
            if ty.as_str() == Some("null") {
                return true;
            }
            if let Some(arr) = ty.as_array()
                && arr.iter().any(|t| t.as_str() == Some("null"))
            {
                return true;
            }
        }
        for comb in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(comb).and_then(Value::as_array)
                && arr.iter().any(is_null_schema)
            {
                return true;
            }
        }
        false
    }
}

/// Convert a compiled non-nullable schema into its OpenAI-strict nullable wire equivalent
/// (including `null` inside `enum`, per `tool-schema-design` §3 and C04).
fn make_schema_nullable(mut schema: Value) -> Value {
    let Some(obj) = schema.as_object_mut() else {
        return json!({ "anyOf": [schema, { "type": "null" }] });
    };
    if obj.contains_key("$ref") || obj.contains_key("const") {
        let desc = obj.remove("description");
        let mut wrapper = Map::new();
        if let Some(d) = desc {
            wrapper.insert("description".to_owned(), d);
        }
        wrapper.insert(
            "anyOf".to_owned(),
            json!([Value::Object(obj.clone()), { "type": "null" }]),
        );
        return Value::Object(wrapper);
    }
    if let Some(Value::Array(any_of)) = obj.get_mut("anyOf") {
        if !any_of.iter().any(is_null_schema) {
            any_of.push(json!({ "type": "null" }));
        }
        return schema;
    }
    if let Some(ty) = obj.get("type").cloned() {
        match ty {
            Value::String(s) if s == "object" || s == "array" => {
                let desc = obj.remove("description");
                let mut wrapper = Map::new();
                if let Some(d) = desc {
                    wrapper.insert("description".to_owned(), d);
                }
                wrapper.insert(
                    "anyOf".to_owned(),
                    json!([Value::Object(obj.clone()), { "type": "null" }]),
                );
                return Value::Object(wrapper);
            }
            Value::String(s) if s != "null" => {
                obj.insert("type".to_owned(), json!([s, "null"]));
                if let Some(Value::Array(en)) = obj.get_mut("enum")
                    && !en.iter().any(Value::is_null)
                {
                    en.push(Value::Null);
                }
                return schema;
            }
            Value::Array(mut arr) => {
                if !arr.iter().any(|t| t.as_str() == Some("null")) {
                    arr.push(Value::String("null".to_owned()));
                }
                obj.insert("type".to_owned(), Value::Array(arr));
                if let Some(Value::Array(en)) = obj.get_mut("enum")
                    && !en.iter().any(Value::is_null)
                {
                    en.push(Value::Null);
                }
                return schema;
            }
            _ => {}
        }
    }
    if let Some(Value::Array(en)) = obj.get_mut("enum") {
        if !en.iter().any(Value::is_null) {
            en.push(Value::Null);
        }
        return schema;
    }
    json!({ "anyOf": [schema, { "type": "null" }] })
}

fn collect_definitions(root: &Value) -> BTreeMap<String, Value> {
    let mut defs = BTreeMap::new();
    if let Value::Object(map) = root {
        for container in ["$defs", "definitions"] {
            if let Some(Value::Object(entries)) = map.get(container) {
                for (k, v) in entries {
                    defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    defs
}

fn is_external_uri(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
        || lower.starts_with("data:")
}

fn schema_references_def(
    node: &Value,
    target_key: &str,
    defs: &BTreeMap<String, Value>,
    depth: usize,
) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    let Some(obj) = node.as_object() else {
        return false;
    };
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str)
        && let Some(key) = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"))
    {
        if key == target_key {
            return true;
        }
        if let Some(sub) = defs.get(key)
            && schema_references_def(sub, target_key, defs, depth + 1)
        {
            return true;
        }
    }
    for (k, v) in obj {
        if matches!(k.as_str(), "properties")
            && let Some(props) = v.as_object()
        {
            for pv in props.values() {
                if schema_references_def(pv, target_key, defs, depth + 1) {
                    return true;
                }
            }
        } else if k == "items" {
            if schema_references_def(v, target_key, defs, depth + 1) {
                return true;
            }
        } else if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf")
            && let Some(arr) = v.as_array()
        {
            for item in arr {
                if schema_references_def(item, target_key, defs, depth + 1) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_null_schema(v: &Value) -> bool {
    v.as_object()
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        == Some("null")
}

/// Layer 4A: Decode wire arguments using the decoder declared by [`CompileResult`].
///
/// For [`DecoderKind::NullSentinelToMissing`], strips `null` values strictly at paths
/// recorded in `compile_result.null_sentinel_paths` back to missing, leaving required
/// nullable `null` values intact.
pub fn decode_wire_arguments(args: &Value, compile_result: &CompileResult) -> Value {
    match compile_result.decoder {
        DecoderKind::Identity | DecoderKind::None => args.clone(),
        DecoderKind::NullSentinelToMissing => {
            let mut decoded = args.clone();
            let sentinel_set: BTreeSet<&str> = compile_result
                .null_sentinel_paths
                .iter()
                .map(String::as_str)
                .collect();
            strip_sentinel_nulls(&mut decoded, "$", &sentinel_set, 0);
            decoded
        }
    }
}

fn strip_sentinel_nulls(
    node: &mut Value,
    path: &str,
    sentinel_paths: &BTreeSet<&str>,
    depth: usize,
) {
    if depth > MAX_SCHEMA_DEPTH {
        return;
    }
    match node {
        Value::Object(map) => {
            let keys_to_remove: Vec<String> = map
                .iter()
                .filter_map(|(k, v)| {
                    let child_path = format!("{path}.{k}");
                    if v.is_null() && sentinel_paths.contains(child_path.as_str()) {
                        Some(k.clone())
                    } else {
                        None
                    }
                })
                .collect();
            for k in keys_to_remove {
                map.remove(&k);
            }
            for (k, v) in map.iter_mut() {
                strip_sentinel_nulls(v, &format!("{path}.{k}"), sentinel_paths, depth + 1);
            }
        }
        Value::Array(items) => {
            let item_path = format!("{path}.items");
            for item in items.iter_mut() {
                strip_sentinel_nulls(item, &item_path, sentinel_paths, depth + 1);
            }
        }
        _ => {}
    }
}

/// Wire-compatibility helper for non-strict MCP clients that emit explicit `null` for
/// optional non-nullable properties (e.g. `{"grid": null}`). Preserves `null` on required
/// or explicitly nullable fields so strict semantic validation still catches invalid nulls.
pub fn strip_wire_null_optionals(source_schema: &Value, args: &Value) -> Value {
    let defs = collect_definitions(source_schema);
    let mut out = args.clone();
    strip_wire_nulls_node(source_schema, &defs, &mut out, 0);
    out
}

fn strip_wire_nulls_node(
    schema: &Value,
    defs: &BTreeMap<String, Value>,
    val: &mut Value,
    depth: usize,
) {
    if depth > MAX_SCHEMA_DEPTH {
        return;
    }
    let resolved_schema = resolve_local_ref(schema, defs, 0);
    let Some(s_obj) = resolved_schema.as_object() else {
        return;
    };
    if let Value::Object(map) = val
        && let Some(props) = s_obj.get("properties").and_then(Value::as_object)
    {
        let required: BTreeSet<&str> = s_obj
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut to_remove = Vec::new();
        for (k, v) in map.iter() {
            if v.is_null()
                && !required.contains(k.as_str())
                && let Some(prop_schema) = props.get(k)
                && !schema_allows_null(prop_schema, defs, 0)
            {
                to_remove.push(k.clone());
            }
        }
        for k in to_remove {
            map.remove(&k);
        }
        for (k, v) in map.iter_mut() {
            if let Some(prop_schema) = props.get(k) {
                strip_wire_nulls_node(prop_schema, defs, v, depth + 1);
            }
        }
    } else if let Value::Array(items) = val
        && let Some(item_schema) = s_obj.get("items")
    {
        for item in items.iter_mut() {
            strip_wire_nulls_node(item_schema, defs, item, depth + 1);
        }
    }
}

/// Normalize whole-number JSON floats (e.g. `720.0`) into exact JSON integers where the
/// semantic source schema declares `"integer"` so downstream `serde` integer deserialization
/// (`u32`, `i64`, `usize`, etc.) succeeds cleanly after Layer-4 validation.
pub fn normalize_integer_floats(source_schema: &Value, args: &Value) -> Value {
    let defs = collect_definitions(source_schema);
    let mut out = args.clone();
    normalize_integer_floats_node(source_schema, &defs, &mut out, 0);
    out
}

fn schema_expects_integer(schema: &Value, defs: &BTreeMap<String, Value>, depth: usize) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    let resolved = resolve_local_ref(schema, defs, depth);
    let Some(obj) = resolved.as_object() else {
        return false;
    };
    if let Some(ty) = obj.get("type") {
        if ty.as_str() == Some("integer") {
            return true;
        }
        if let Some(arr) = ty.as_array()
            && arr.iter().any(|t| t.as_str() == Some("integer"))
        {
            return true;
        }
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(comb).and_then(Value::as_array)
            && arr
                .iter()
                .any(|sub| schema_expects_integer(sub, defs, depth + 1))
        {
            return true;
        }
    }
    false
}

fn float_to_json_int(n: &serde_json::Number) -> Option<serde_json::Number> {
    if n.is_i64() || n.is_u64() {
        return None;
    }
    let f = n.as_f64()?;
    if !f.is_finite() || f.fract() != 0.0 {
        return None;
    }
    if (0.0..18446744073709551616.0).contains(&f) {
        let u = f as u64;
        if (u as f64) == f {
            return Some(serde_json::Number::from(u));
        }
    }
    if ((i64::MIN as f64)..9223372036854775808.0).contains(&f) {
        let i = f as i64;
        if (i as f64) == f {
            return Some(serde_json::Number::from(i));
        }
    }
    None
}

fn normalize_integer_floats_node(
    schema: &Value,
    defs: &BTreeMap<String, Value>,
    val: &mut Value,
    depth: usize,
) {
    if depth > MAX_SCHEMA_DEPTH {
        return;
    }
    let resolved = resolve_local_ref(schema, defs, depth);
    let Some(s_obj) = resolved.as_object() else {
        return;
    };

    match val {
        Value::Number(n) => {
            if schema_expects_integer(resolved, defs, depth)
                && let Some(int_num) = float_to_json_int(n)
            {
                *n = int_num;
            }
        }
        Value::Object(map) => {
            let props = s_obj.get("properties").and_then(Value::as_object);
            let addl = s_obj.get("additionalProperties").filter(|v| v.is_object());
            for (k, v) in map.iter_mut() {
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    normalize_integer_floats_node(prop_schema, defs, v, depth + 1);
                } else if let Some(addl_schema) = addl {
                    normalize_integer_floats_node(addl_schema, defs, v, depth + 1);
                }
            }
            for comb in ["allOf", "anyOf", "oneOf"] {
                if let Some(Value::Array(branches)) = s_obj.get(comb) {
                    for sub in branches {
                        if validate_value_against_schema(
                            "",
                            sub,
                            defs,
                            &Value::Object(map.clone()),
                            "$",
                            depth + 1,
                        )
                        .is_ok()
                        {
                            let mut clone_val = Value::Object(std::mem::take(map));
                            normalize_integer_floats_node(sub, defs, &mut clone_val, depth + 1);
                            if let Value::Object(updated) = clone_val {
                                *map = updated;
                            }
                            if comb != "allOf" {
                                break;
                            }
                        }
                    }
                }
            }
        }
        Value::Array(items) => {
            if let Some(item_schema) = s_obj.get("items") {
                for item in items.iter_mut() {
                    normalize_integer_floats_node(item_schema, defs, item, depth + 1);
                }
            }
            for comb in ["allOf", "anyOf", "oneOf"] {
                if let Some(Value::Array(branches)) = s_obj.get(comb) {
                    for sub in branches {
                        if validate_value_against_schema(
                            "",
                            sub,
                            defs,
                            &Value::Array(items.clone()),
                            "$",
                            depth + 1,
                        )
                        .is_ok()
                        {
                            let mut clone_val = Value::Array(std::mem::take(items));
                            normalize_integer_floats_node(sub, defs, &mut clone_val, depth + 1);
                            if let Value::Array(updated) = clone_val {
                                *items = updated;
                            }
                            if comb != "allOf" {
                                break;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Layer 4B: Validate decoded tool arguments strictly against the **semantic source contract**
/// before execution (`additionalProperties: false`, required fields, explicit nullability,
/// strict integer checks, enums, bounds, linear-time `pattern`, `anyOf`/`oneOf`/`allOf`).
pub fn validate_arguments_against_source(
    tool_name: &str,
    source_schema: &Value,
    args: &Value,
) -> Result<(), Box<ArgumentValidationError>> {
    let defs = collect_definitions(source_schema);
    if !args.is_object() {
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".to_owned(),
            path: "$".to_owned(),
            message: format!("Tool '{tool_name}' arguments must be a JSON object"),
            retryable: true,
            retry_hint: "Pass a JSON object matching the tool's inputSchema.".to_owned(),
            allowed_values: None,
        }));
    }
    validate_value_against_schema(tool_name, source_schema, &defs, args, "$", 0)
}

fn resolve_local_ref<'a>(
    schema: &'a Value,
    defs: &'a BTreeMap<String, Value>,
    depth: usize,
) -> &'a Value {
    if depth > MAX_SCHEMA_DEPTH {
        return schema;
    }
    if let Some(ref_str) = schema
        .as_object()
        .and_then(|o| o.get("$ref"))
        .and_then(Value::as_str)
        && let Some(key) = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"))
        && let Some(target) = defs.get(key)
    {
        return resolve_local_ref(target, defs, depth + 1);
    }
    schema
}

fn schema_allows_null(schema: &Value, defs: &BTreeMap<String, Value>, depth: usize) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    let resolved = resolve_local_ref(schema, defs, depth);
    let Some(obj) = resolved.as_object() else {
        return false;
    };
    if obj.get("nullable") == Some(&Value::Bool(true)) {
        return true;
    }
    if let Some(ty) = obj.get("type") {
        if ty.as_str() == Some("null") {
            return true;
        }
        if let Some(arr) = ty.as_array()
            && arr.iter().any(|t| t.as_str() == Some("null"))
        {
            return true;
        }
    }
    for comb in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(comb).and_then(Value::as_array)
            && arr.iter().any(|b| schema_allows_null(b, defs, depth + 1))
        {
            return true;
        }
    }
    false
}

fn validate_value_against_schema(
    tool_name: &str,
    raw_schema: &Value,
    defs: &BTreeMap<String, Value>,
    val: &Value,
    path: &str,
    depth: usize,
) -> Result<(), Box<ArgumentValidationError>> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".to_owned(),
            path: path.to_owned(),
            message: format!("Argument nesting exceeds maximum depth ({MAX_SCHEMA_DEPTH})"),
            retryable: true,
            retry_hint: "Reduce argument nesting depth.".to_owned(),
            allowed_values: None,
        }));
    }

    let schema = resolve_local_ref(raw_schema, defs, depth);
    let Some(s_obj) = schema.as_object() else {
        return Ok(());
    };

    // Combiners: `allOf`, `anyOf`, `oneOf` (runtime enforces C15/C38 exclusivity!).
    if let Some(Value::Array(all_of)) = s_obj.get("allOf") {
        for sub in all_of {
            validate_value_against_schema(tool_name, sub, defs, val, path, depth + 1)?;
        }
    }
    if let Some(Value::Array(any_of)) = s_obj.get("anyOf") {
        let mut last_err = None;
        let mut matched = false;
        for sub in any_of {
            match validate_value_against_schema(tool_name, sub, defs, val, path, depth + 1) {
                Ok(()) => {
                    matched = true;
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        if !matched {
            return Err(last_err.unwrap_or_else(|| {
                Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".to_owned(),
                    path: path.to_owned(),
                    message: format!(
                        "Value at {path} did not match any allowed anyOf schema branch"
                    ),
                    retryable: true,
                    retry_hint: "Provide a value matching one of the allowed union variants."
                        .to_owned(),
                    allowed_values: None,
                })
            }));
        }
    }
    if let Some(Value::Array(one_of)) = s_obj.get("oneOf") {
        let mut match_count = 0usize;
        let mut last_err = None;
        for sub in one_of {
            match validate_value_against_schema(tool_name, sub, defs, val, path, depth + 1) {
                Ok(()) => match_count += 1,
                Err(e) => last_err = Some(e),
            }
        }
        if match_count != 1 {
            return Err(if match_count == 0 {
                last_err.unwrap_or_else(|| {
                    Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".to_owned(),
                        path: path.to_owned(),
                        message: format!(
                            "Value at {path} matched 0 oneOf variants (expected exactly 1)"
                        ),
                        retryable: true,
                        retry_hint: "Provide a value matching exactly one allowed variant."
                            .to_owned(),
                        allowed_values: None,
                    })
                })
            } else {
                Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".to_owned(),
                    path: path.to_owned(),
                    message: format!(
                        "Value at {path} matched {match_count} oneOf variants (expected exactly 1)"
                    ),
                    retryable: true,
                    retry_hint:
                        "Disambiguate the payload so it matches exactly one schema variant."
                            .to_owned(),
                    allowed_values: None,
                })
            });
        }
    }

    // `const` check.
    if let Some(expected_const) = s_obj.get("const")
        && val != expected_const
    {
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".to_owned(),
            path: path.to_owned(),
            message: format!("Parameter {path} must equal {expected_const}"),
            retryable: true,
            retry_hint: format!("Set {path} to {expected_const}."),
            allowed_values: Some(vec![expected_const.to_string()]),
        }));
    }

    // `enum` check.
    if let Some(Value::Array(allowed)) = s_obj.get("enum")
        && !allowed.iter().any(|a| a == val)
    {
        let allowed_strs: Vec<String> = allowed
            .iter()
            .map(|v| {
                v.as_str()
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| v.to_string())
            })
            .collect();
        let preview = sanitize_untrusted_text(
            &val.as_str()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| val.to_string()),
            MAX_UNTRUSTED_ERROR_ECHO_CHARS,
        );
        return Err(Box::new(ArgumentValidationError {
            code: "INVALID_PARAMS".to_owned(),
            path: path.to_owned(),
            message: format!(
                "Invalid value '{preview}' for {path}; expected one of: {}",
                allowed_strs.join(", ")
            ),
            retryable: true,
            retry_hint: format!("Choose one of: {}", allowed_strs.join(", ")),
            allowed_values: Some(allowed_strs),
        }));
    }

    // `type` check (strict integer check included!).
    if let Some(type_spec) = s_obj.get("type") {
        let allowed_types: Vec<&str> = match type_spec {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !allowed_types.is_empty()
            && !allowed_types
                .iter()
                .any(|t| value_matches_json_type(val, t))
        {
            let nullable_ok = s_obj.get("nullable") == Some(&Value::Bool(true)) && val.is_null();
            if !nullable_ok {
                let actual = json_value_type_name(val);
                return Err(Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".to_owned(),
                    path: path.to_owned(),
                    message: format!(
                        "Parameter {path} expected type {} but got {actual}",
                        allowed_types.join(" | ")
                    ),
                    retryable: true,
                    retry_hint: format!(
                        "Pass a valid {} value for {path} (or omit it if optional).",
                        allowed_types.join(" or ")
                    ),
                    allowed_values: None,
                }));
            }
        }
    }

    // String constraints (`minLength`, `maxLength`, `pattern`, `format`).
    if let Some(s) = val.as_str() {
        let char_len = s.chars().count();
        if let Some(min_len) = s_obj.get("minLength").and_then(Value::as_u64)
            && (char_len as u64) < min_len
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!(
                    "Parameter {path} length ({char_len}) is shorter than minLength ({min_len})"
                ),
                retryable: true,
                retry_hint: format!("Provide a string with at least {min_len} character(s)."),
                allowed_values: None,
            }));
        }
        if let Some(max_len) = s_obj.get("maxLength").and_then(Value::as_u64)
            && (char_len as u64) > max_len
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!(
                    "Parameter {path} length ({char_len}) exceeds maxLength ({max_len})"
                ),
                retryable: true,
                retry_hint: format!("Shorten {path} to at most {max_len} character(s)."),
                allowed_values: None,
            }));
        }
        if let Some(pattern) = s_obj.get("pattern").and_then(Value::as_str) {
            let compiled = RegexBuilder::new(pattern)
                .size_limit(REGEX_SIZE_LIMIT_BYTES)
                .dfa_size_limit(REGEX_SIZE_LIMIT_BYTES)
                .build()
                .map_err(|_| {
                    Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".to_owned(),
                        path: path.to_owned(),
                        message: format!("Schema pattern at {path} could not be safely compiled"),
                        retryable: false,
                        retry_hint: "Contact the server maintainer to simplify the schema regex."
                            .to_owned(),
                        allowed_values: None,
                    })
                })?;
            if !compiled.is_match(s) {
                let preview = sanitize_untrusted_text(s, MAX_UNTRUSTED_ERROR_ECHO_CHARS);
                return Err(Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".to_owned(),
                    path: path.to_owned(),
                    message: format!(
                        "Parameter {path} value '{preview}' does not match pattern /{pattern}/"
                    ),
                    retryable: true,
                    retry_hint: format!("Format {path} to match pattern /{pattern}/."),
                    allowed_values: None,
                }));
            }
        }
        if let Some(fmt) = s_obj.get("format").and_then(Value::as_str)
            && !validate_string_format(s, fmt)
        {
            let preview = sanitize_untrusted_text(s, MAX_UNTRUSTED_ERROR_ECHO_CHARS);
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!(
                    "Parameter {path} value '{preview}' is not a valid '{fmt}' format"
                ),
                retryable: true,
                retry_hint: format!("Provide a valid {fmt} string for {path}."),
                allowed_values: None,
            }));
        }
    }

    // Numeric constraints (`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`).
    if let Some(num) = val.as_f64() {
        if !num.is_finite() {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!("Parameter {path} must be a finite number"),
                retryable: true,
                retry_hint: "Pass a finite JSON number.".to_owned(),
                allowed_values: None,
            }));
        }
        if let Some(min) = s_obj.get("minimum").and_then(Value::as_f64)
            && num < min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!("Parameter {path} ({num}) must be >= {min}"),
                retryable: true,
                retry_hint: format!("Pass a value >= {min} for {path}."),
                allowed_values: None,
            }));
        }
        if let Some(max) = s_obj.get("maximum").and_then(Value::as_f64)
            && num > max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!("Parameter {path} ({num}) must be <= {max}"),
                retryable: true,
                retry_hint: format!("Pass a value <= {max} for {path}."),
                allowed_values: None,
            }));
        }
        if let Some(ex_min) = s_obj.get("exclusiveMinimum").and_then(Value::as_f64)
            && num <= ex_min
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!("Parameter {path} ({num}) must be > {ex_min}"),
                retryable: true,
                retry_hint: format!("Pass a value strictly greater than {ex_min} for {path}."),
                allowed_values: None,
            }));
        }
        if let Some(ex_max) = s_obj.get("exclusiveMaximum").and_then(Value::as_f64)
            && num >= ex_max
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!("Parameter {path} ({num}) must be < {ex_max}"),
                retryable: true,
                retry_hint: format!("Pass a value strictly less than {ex_max} for {path}."),
                allowed_values: None,
            }));
        }
        if let Some(mult) = s_obj.get("multipleOf").and_then(Value::as_f64)
            && mult > 0.0
        {
            let ratio = num / mult;
            if (ratio - ratio.round()).abs() > 1e-9 {
                return Err(Box::new(ArgumentValidationError {
                    code: "INVALID_PARAMS".to_owned(),
                    path: path.to_owned(),
                    message: format!("Parameter {path} ({num}) must be a multiple of {mult}"),
                    retryable: true,
                    retry_hint: format!("Pass a multiple of {mult} for {path}."),
                    allowed_values: None,
                }));
            }
        }
    }

    // Array constraints (`minItems`, `maxItems`, `uniqueItems`, `items`).
    if let Some(arr) = val.as_array() {
        if let Some(min_items) = s_obj.get("minItems").and_then(Value::as_u64)
            && (arr.len() as u64) < min_items
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!(
                    "Array {path} has {} item(s), fewer than minItems ({min_items})",
                    arr.len()
                ),
                retryable: true,
                retry_hint: format!("Provide at least {min_items} item(s) in {path}."),
                allowed_values: None,
            }));
        }
        if let Some(max_items) = s_obj.get("maxItems").and_then(Value::as_u64)
            && (arr.len() as u64) > max_items
        {
            return Err(Box::new(ArgumentValidationError {
                code: "INVALID_PARAMS".to_owned(),
                path: path.to_owned(),
                message: format!(
                    "Array {path} has {} item(s), exceeding maxItems ({max_items})",
                    arr.len()
                ),
                retryable: true,
                retry_hint: format!("Provide at most {max_items} item(s) in {path}."),
                allowed_values: None,
            }));
        }
        if s_obj.get("uniqueItems") == Some(&Value::Bool(true)) {
            let mut seen = BTreeSet::new();
            for item in arr {
                let canon = serde_json::to_string(&canonicalize_json(item)).unwrap_or_default();
                if !seen.insert(canon) {
                    return Err(Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".to_owned(),
                        path: path.to_owned(),
                        message: format!("Array {path} must not contain duplicate items"),
                        retryable: true,
                        retry_hint: format!("Deduplicate elements in {path}."),
                        allowed_values: None,
                    }));
                }
            }
        }
        if let Some(item_schema) = s_obj.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                validate_value_against_schema(
                    tool_name,
                    item_schema,
                    defs,
                    item,
                    &format!("{path}[{idx}]"),
                    depth + 1,
                )?;
            }
        }
    }

    // Object constraints (`required`, `properties`, `additionalProperties`).
    if let Some(obj) = val.as_object() {
        let props = s_obj.get("properties").and_then(Value::as_object);
        if let Some(Value::Array(reqs)) = s_obj.get("required") {
            for req in reqs {
                if let Some(req_key) = req.as_str()
                    && !obj.contains_key(req_key)
                {
                    let allowed = props
                        .and_then(|p| p.get(req_key))
                        .and_then(|ps| ps.get("enum"))
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .map(|v| {
                                    v.as_str()
                                        .map(ToOwned::to_owned)
                                        .unwrap_or_else(|| v.to_string())
                                })
                                .collect::<Vec<_>>()
                        });
                    let hint = if let Some(ref vals) = allowed {
                        format!(
                            "Include required parameter '{req_key}' (allowed: {}).",
                            vals.join(", ")
                        )
                    } else {
                        format!("Include required parameter '{req_key}' in {tool_name} arguments.")
                    };
                    return Err(Box::new(ArgumentValidationError {
                        code: "INVALID_PARAMS".to_owned(),
                        path: format!("{path}.{req_key}"),
                        message: format!(
                            "Missing required parameter '{req_key}' for tool '{tool_name}'"
                        ),
                        retryable: true,
                        retry_hint: hint,
                        allowed_values: allowed,
                    }));
                }
            }
        }

        let addl = s_obj.get("additionalProperties");
        for (k, v) in obj {
            if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                validate_value_against_schema(
                    tool_name,
                    prop_schema,
                    defs,
                    v,
                    &format!("{path}.{k}"),
                    depth + 1,
                )?;
            } else {
                match addl {
                    Some(Value::Bool(false)) => {
                        let known_keys: Vec<String> = props
                            .map(|p| p.keys().cloned().collect())
                            .unwrap_or_default();
                        let safe_k = sanitize_untrusted_text(k, MAX_UNTRUSTED_ERROR_ECHO_CHARS);
                        let suggestion = closest_match(k, &known_keys);
                        let hint = match suggestion {
                            Some(s) => {
                                format!("Remove unknown parameter '{safe_k}'; did you mean '{s}'?")
                            }
                            None if !known_keys.is_empty() => format!(
                                "Remove unknown parameter '{safe_k}'. Allowed parameters: {}.",
                                known_keys.join(", ")
                            ),
                            None => format!(
                                "Remove unknown parameter '{safe_k}'; '{tool_name}' accepts no parameters."
                            ),
                        };
                        return Err(Box::new(ArgumentValidationError {
                            code: "INVALID_PARAMS".to_owned(),
                            path: format!("{path}.{safe_k}"),
                            message: format!(
                                "Unknown parameter '{safe_k}' is not allowed on tool '{tool_name}'"
                            ),
                            retryable: true,
                            retry_hint: hint,
                            allowed_values: if known_keys.is_empty() {
                                None
                            } else {
                                Some(known_keys)
                            },
                        }));
                    }
                    Some(addl_schema) if addl_schema.is_object() => {
                        validate_value_against_schema(
                            tool_name,
                            addl_schema,
                            defs,
                            v,
                            &format!("{path}.{k}"),
                            depth + 1,
                        )?;
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(())
}

fn value_matches_json_type(val: &Value, expected: &str) -> bool {
    match expected {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        "number" => val.is_number(),
        // Strict integer check: rejects fractional floats (1.5), strings ("1"), booleans (true).
        "integer" => match val {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        _ => true,
    }
}

fn json_value_type_name(val: &Value) -> &'static str {
    match val {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn validate_string_format(s: &str, fmt: &str) -> bool {
    match fmt {
        "date" => {
            // YYYY-MM-DD (strict ASCII guard before any byte indexing/slicing).
            if !s.is_ascii() || s.len() != 10 {
                return false;
            }
            let b = s.as_bytes();
            b[4] == b'-'
                && b[7] == b'-'
                && b[..4].iter().all(u8::is_ascii_digit)
                && b[5..7].iter().all(u8::is_ascii_digit)
                && b[8..10].iter().all(u8::is_ascii_digit)
                && s[5..7].parse::<u8>().is_ok_and(|m| (1..=12).contains(&m))
                && s[8..10].parse::<u8>().is_ok_and(|d| (1..=31).contains(&d))
        }
        "time" => {
            // RFC 3339 full-time: HH:MM:SS(.frac)?(Z|z|[+-]HH:MM)
            if !s.is_ascii() || s.len() < 9 {
                return false;
            }
            let b = s.as_bytes();
            if b[2] != b':' || b[5] != b':' {
                return false;
            }
            if !b[0..2].iter().all(u8::is_ascii_digit)
                || !b[3..5].iter().all(u8::is_ascii_digit)
                || !b[6..8].iter().all(u8::is_ascii_digit)
            {
                return false;
            }
            let hh = s[0..2].parse::<u8>().ok();
            let mm = s[3..5].parse::<u8>().ok();
            let ss = s[6..8].parse::<u8>().ok();
            if !matches!((hh, mm, ss), (Some(h), Some(m), Some(sec)) if h <= 23 && m <= 59 && sec <= 60)
            {
                return false;
            }
            let mut rest = &s[8..];
            if let Some(after_dot) = rest.strip_prefix('.') {
                let frac_digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
                if frac_digits == 0 {
                    return false;
                }
                rest = &after_dot[frac_digits..];
            }
            if rest == "Z" || rest == "z" {
                return true;
            }
            let rb = rest.as_bytes();
            rb.len() == 6
                && (rb[0] == b'+' || rb[0] == b'-')
                && rb[3] == b':'
                && rb[1..3].iter().all(u8::is_ascii_digit)
                && rb[4..6].iter().all(u8::is_ascii_digit)
                && rest[1..3].parse::<u8>().is_ok_and(|h| h <= 23)
                && rest[4..6].parse::<u8>().is_ok_and(|m| m <= 59)
        }
        "date-time" => {
            if !s.is_ascii() || s.len() < 20 {
                return false;
            }
            let b = s.as_bytes();
            (b[10] == b'T' || b[10] == b't')
                && validate_string_format(&s[..10], "date")
                && validate_string_format(&s[11..], "time")
        }
        "hostname" => {
            if !s.is_ascii() || s.is_empty() || s.len() > 253 {
                return false;
            }
            s.split('.').all(|label| {
                !label.is_empty()
                    && label.len() <= 63
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        }
        "email" => {
            let mut parts = s.split('@');
            match (parts.next(), parts.next(), parts.next()) {
                (Some(local), Some(domain), None) => {
                    !local.is_empty()
                        && domain.contains('.')
                        && !domain.starts_with('.')
                        && !domain.ends_with('.')
                        && !s.chars().any(char::is_whitespace)
                }
                _ => false,
            }
        }
        "uuid" => uuid::Uuid::parse_str(s).is_ok(),
        "ipv4" => s.parse::<std::net::Ipv4Addr>().is_ok(),
        "ipv6" => s.parse::<std::net::Ipv6Addr>().is_ok(),
        "uri" => s.contains("://") && !s.chars().any(char::is_whitespace),
        _ => true,
    }
}

fn closest_match<'a>(needle: &str, candidates: &'a [String]) -> Option<&'a str> {
    let needle_lower = needle.to_ascii_lowercase();
    let mut best: Option<(usize, &'a str)> = None;
    for cand in candidates {
        let dist = levenshtein(&needle_lower, &cand.to_ascii_lowercase());
        if dist <= 2 && best.is_none_or(|(b_dist, _)| dist < b_dist) {
            best = Some((dist, cand.as_str()));
        }
    }
    best.map(|(_, s)| s)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];
    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

/// Recursively validates `schema` against `profile`, returning all violations.
pub fn validate_schema_for_profile(
    tool_name: &str,
    schema: &Value,
    profile: SchemaProfile,
) -> Vec<SchemaViolation> {
    let mut violations = Vec::new();
    let defs = collect_definitions(schema);
    if let Some(root) = schema.as_object() {
        if root.get("type").and_then(Value::as_str) != Some("object") {
            violations.push(SchemaViolation {
                tool_name: tool_name.to_owned(),
                json_path: "$".to_owned(),
                code: "root_not_object".to_owned(),
                detail: "tool inputSchema root must declare type: \"object\"".to_owned(),
            });
        }
    } else {
        violations.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: "$".to_owned(),
            code: "root_not_object".to_owned(),
            detail: "tool inputSchema root must be a JSON object".to_owned(),
        });
        return violations;
    }
    validate_node(tool_name, "$", schema, &defs, profile, &mut violations, 0);
    violations
}

fn validate_node(
    tool_name: &str,
    path: &str,
    node: &Value,
    defs: &BTreeMap<String, Value>,
    profile: SchemaProfile,
    out: &mut Vec<SchemaViolation>,
    depth: usize,
) {
    if depth > MAX_SCHEMA_DEPTH {
        out.push(SchemaViolation {
            tool_name: tool_name.to_owned(),
            json_path: path.to_owned(),
            code: "schema_depth_exceeded".to_owned(),
            detail: format!("schema nesting exceeds max depth {MAX_SCHEMA_DEPTH}"),
        });
        return;
    }
    match node {
        Value::Bool(b) => {
            out.push(SchemaViolation {
                tool_name: tool_name.to_owned(),
                json_path: path.to_owned(),
                code: "boolean_schema".to_owned(),
                detail: format!("boolean JSON schema '{b}' is rejected by strict providers"),
            });
        }
        Value::Object(map) => {
            // External $ref / $id SSRF guard on ALL profiles (C19/C33).
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
                if is_external_uri(ref_str) || !ref_str.starts_with("#/") {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "external_ref_forbidden".to_owned(),
                        detail: format!("external $ref '{ref_str}' is forbidden"),
                    });
                } else if profile != SchemaProfile::StrictMcp
                    && !matches!(
                        profile,
                        SchemaProfile::OpenAiStrict | SchemaProfile::DeepSeekStrict
                    )
                {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "unresolved_ref".to_owned(),
                        detail: "$ref must be inlined for provider compatibility".to_owned(),
                    });
                } else if let Some(key) = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"))
                    && !defs.contains_key(key)
                {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "unresolved_ref".to_owned(),
                        detail: format!("$ref target '{key}' does not exist in $defs/definitions"),
                    });
                }
            }

            // Validate `required` entries exist in `properties` and contain no duplicates (CI gate).
            if let Some(Value::Array(reqs)) = map.get("required") {
                let mut seen = BTreeSet::new();
                let props = map.get("properties").and_then(Value::as_object);
                for req in reqs {
                    if let Some(r) = req.as_str() {
                        if !seen.insert(r) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.required"),
                                code: "duplicate_required".to_owned(),
                                detail: format!("duplicate required entry '{r}'"),
                            });
                        }
                        if props.is_none_or(|p| !p.contains_key(r)) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.required"),
                                code: "required_missing_property".to_owned(),
                                detail: format!(
                                    "required entry '{r}' is not declared in properties"
                                ),
                            });
                        }
                    }
                }
            }

            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                for bad in ["oneOf", "anyOf", "allOf"] {
                    if map.contains_key(bad) {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.{bad}"),
                            code: "unsupported_combiner".to_owned(),
                            detail: format!("'{bad}' combiner is rejected by {}", profile.as_str()),
                        });
                    }
                }
                if matches!(map.get("additionalProperties"), Some(Value::Bool(_))) {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.additionalProperties"),
                        code: "boolean_additional_properties".to_owned(),
                        detail: format!(
                            "boolean additionalProperties is rejected by {}",
                            profile.as_str()
                        ),
                    });
                }
            }

            if profile == SchemaProfile::Gemini && map.contains_key("format") {
                out.push(SchemaViolation {
                    tool_name: tool_name.to_owned(),
                    json_path: format!("{path}.format"),
                    code: "unsupported_format".to_owned(),
                    detail: "format keyword is rejected by Gemini FunctionDeclaration".to_owned(),
                });
            }

            if matches!(
                profile,
                SchemaProfile::Gemini | SchemaProfile::OpenApi | SchemaProfile::OpenAi
            ) && matches!(map.get("type"), Some(Value::Array(_)))
            {
                out.push(SchemaViolation {
                    tool_name: tool_name.to_owned(),
                    json_path: format!("{path}.type"),
                    code: "type_array".to_owned(),
                    detail: "nullable type arrays must be collapsed to a single scalar type"
                        .to_owned(),
                });
            }

            // Strict provider invariants (OpenAiStrict, AnthropicStrict, DeepSeekStrict).
            if matches!(
                profile,
                SchemaProfile::OpenAiStrict
                    | SchemaProfile::AnthropicStrict
                    | SchemaProfile::DeepSeekStrict
            ) {
                let is_obj = map.get("type").and_then(Value::as_str) == Some("object")
                    || map.contains_key("properties");
                if is_obj && map.get("additionalProperties") != Some(&Value::Bool(false)) {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.additionalProperties"),
                        code: "missing_closed_additional_properties".to_owned(),
                        detail: format!(
                            "object must declare additionalProperties: false for {}",
                            profile.as_str()
                        ),
                    });
                }
                if matches!(
                    profile,
                    SchemaProfile::OpenAiStrict | SchemaProfile::DeepSeekStrict
                ) && let Some(Value::Object(props)) = map.get("properties")
                {
                    let reqs: BTreeSet<&str> = map
                        .get("required")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    for pk in props.keys() {
                        if !reqs.contains(pk.as_str()) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.required"),
                                code: "missing_strict_required".to_owned(),
                                detail: format!(
                                    "property '{pk}' must be listed in required for {}",
                                    profile.as_str()
                                ),
                            });
                        }
                    }
                }
                if map.contains_key("oneOf") {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.oneOf"),
                        code: "unsupported_oneof".to_owned(),
                        detail: format!("oneOf must be lowered to anyOf for {}", profile.as_str()),
                    });
                }
                if profile == SchemaProfile::DeepSeekStrict {
                    for bad in ["minLength", "maxLength", "minItems", "maxItems"] {
                        if map.contains_key(bad) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.{bad}"),
                                code: "unsupported_deepseek_keyword".to_owned(),
                                detail: format!("'{bad}' is rejected by DeepSeek strict beta"),
                            });
                        }
                    }
                    if let Some(fmt) = map.get("format").and_then(Value::as_str)
                        && !DEEPSEEK_STRICT_FORMATS.contains(&fmt)
                    {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.format"),
                            code: "unsupported_format".to_owned(),
                            detail: format!("format '{fmt}' is rejected by DeepSeek strict beta"),
                        });
                    }
                }
            }

            if map.get("type").and_then(Value::as_str) == Some("array") {
                match map.get("items") {
                    Some(Value::Object(item_obj)) => {
                        if !item_obj.contains_key("type")
                            && !item_obj.contains_key("properties")
                            && !item_obj.contains_key("$ref")
                            && !item_obj.contains_key("anyOf")
                        {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.items"),
                                code: "untyped_array_items".to_owned(),
                                detail: "array items object must declare a concrete type"
                                    .to_owned(),
                            });
                        }
                        validate_node(
                            tool_name,
                            &format!("{path}.items"),
                            &Value::Object(item_obj.clone()),
                            defs,
                            profile,
                            out,
                            depth + 1,
                        );
                    }
                    Some(Value::Bool(b)) => {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.items"),
                            code: "boolean_array_items".to_owned(),
                            detail: format!(
                                "array items is boolean '{b}' (triggers Gemini INVALID_ARGUMENT 400)"
                            ),
                        });
                    }
                    _ => {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: format!("{path}.items"),
                            code: "missing_array_items".to_owned(),
                            detail: "array schema is missing an object 'items' field".to_owned(),
                        });
                    }
                }
            }

            if let Some(Value::Object(props)) = map.get("properties") {
                for (prop_name, prop_val) in props {
                    let prop_path = format!("{path}.properties.{prop_name}");
                    if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi)
                        && let Value::Object(prop_obj) = prop_val
                        && !prop_obj.get("type").is_some_and(Value::is_string)
                    {
                        out.push(SchemaViolation {
                            tool_name: tool_name.to_owned(),
                            json_path: prop_path.clone(),
                            code: "untyped_property".to_owned(),
                            detail: format!(
                                "property '{prop_name}' must declare a concrete string 'type' for {}",
                                profile.as_str()
                            ),
                        });
                    }
                    validate_node(
                        tool_name,
                        &prop_path,
                        prop_val,
                        defs,
                        profile,
                        out,
                        depth + 1,
                    );
                }
            }

            for comb in ["anyOf", "oneOf", "allOf"] {
                if let Some(Value::Array(arr)) = map.get(comb) {
                    for (idx, item) in arr.iter().enumerate() {
                        validate_node(
                            tool_name,
                            &format!("{path}.{comb}[{idx}]"),
                            item,
                            defs,
                            profile,
                            out,
                            depth + 1,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Dynamically validates every tool in `catalog` (never hardcodes tool count).
pub fn validate_catalog(
    catalog: &[McpToolDefinition],
    profile: SchemaProfile,
) -> Vec<SchemaViolation> {
    let mut all = Vec::new();
    for tool in catalog {
        all.extend(validate_schema_for_profile(
            &tool.name,
            &tool.input_schema,
            profile,
        ));
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schemas::{
        ToolProfile, build_tool_definitions_for_profile, build_tool_definitions_for_profiles,
    };

    #[test]
    fn all_25_tools_validate_cleanly_across_all_four_schema_profiles() {
        for profile in [
            SchemaProfile::StrictMcp,
            SchemaProfile::Gemini,
            SchemaProfile::OpenAi,
            SchemaProfile::OpenApi,
        ] {
            let catalog = build_tool_definitions_for_profile(true, profile);
            assert!(catalog.len() >= 25);
            let violations = validate_catalog(&catalog, profile);
            assert!(
                violations.is_empty(),
                "profile {profile:?} reported schema violations: {violations:?}",
            );
        }
    }

    #[test]
    fn poison_items_true_is_detected_and_normalized_for_gemini() {
        let poison = json!({
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": true
                }
            }
        });
        let before = validate_schema_for_profile("phone_batch", &poison, SchemaProfile::Gemini);
        assert!(before.iter().any(|v| v.code == "boolean_array_items"));

        let fixed = normalize_schema_for_profile(&poison, SchemaProfile::Gemini);
        let after = validate_schema_for_profile("phone_batch", &fixed, SchemaProfile::Gemini);
        assert!(after.is_empty());
        assert_eq!(fixed["properties"]["steps"]["items"]["type"], "object");
    }

    #[test]
    fn audit13_allof_untyped_properties_format_and_openapi_nullable() {
        // 1. `allOf` with `$ref` normalizes cleanly for both Gemini and OpenApi
        let allof_schema = json!({
            "type": "object",
            "definitions": {
                "Region": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer", "format": "uint32" }
                    }
                }
            },
            "properties": {
                "region": {
                    "description": "Crop region",
                    "allOf": [{ "$ref": "#/definitions/Region" }]
                },
                "untyped_val": {}
            }
        });
        let raw_violations =
            validate_schema_for_profile("test_tool", &allof_schema, SchemaProfile::Gemini);
        assert!(
            raw_violations
                .iter()
                .any(|v| v.code == "unsupported_combiner")
        );
        assert!(raw_violations.iter().any(|v| v.code == "untyped_property"));

        for profile in [SchemaProfile::Gemini, SchemaProfile::OpenApi] {
            let norm = normalize_schema_for_profile(&allof_schema, profile);
            let after = validate_schema_for_profile("test_tool", &norm, profile);
            assert!(
                after.is_empty(),
                "profile {profile:?} still had violations after normalization: {after:?}"
            );
            assert_eq!(norm["properties"]["region"]["type"], "object");
            assert_eq!(norm["properties"]["region"]["description"], "Crop region");
            assert_eq!(norm["properties"]["untyped_val"]["type"], "object");
        }

        // 2. Every property across all 30 full & 5 compact tools has an explicit string `type` under Gemini
        for tp in [ToolProfile::Full, ToolProfile::Compact] {
            let catalog = build_tool_definitions_for_profiles(true, SchemaProfile::Gemini, tp);
            for tool in &catalog {
                let props = tool.input_schema["properties"].as_object().unwrap();
                for (k, v) in props {
                    assert!(
                        v.get("type").and_then(Value::as_str).is_some(),
                        "tool {} property {} missing concrete string type under Gemini: {}",
                        tool.name,
                        k,
                        v
                    );
                }
            }
        }

        // 3. Explicitly nullable source schemas emit `nullable: true` under SchemaProfile::OpenApi
        let nullable_source = json!({
            "type": "object",
            "properties": {
                "output_path": { "type": ["string", "null"] },
                "region": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": { "x": { "type": "integer" } },
                            "required": ["x"],
                            "additionalProperties": false
                        },
                        { "type": "null" }
                    ]
                }
            },
            "additionalProperties": false
        });
        let openapi_norm = normalize_schema_for_profile(&nullable_source, SchemaProfile::OpenApi);
        assert_eq!(openapi_norm["properties"]["output_path"]["nullable"], true);
        assert_eq!(openapi_norm["properties"]["output_path"]["type"], "string");
        assert_eq!(openapi_norm["properties"]["region"]["nullable"], true);

        // 4. Standard JSON Schema `format` is preserved under StrictMcp and OpenAi, stripped under Gemini;
        // non-standard Rust `schemars` numeric format hints (`uint32`, `int64`, `double`, etc.) are stripped everywhere.
        let std_fmt_schema = json!({
            "type": "object",
            "properties": {
                "created_at": { "type": "string", "format": "date-time" },
                "max_dim": { "type": "integer", "format": "uint32" }
            },
            "additionalProperties": false
        });
        let strict_norm = normalize_schema_for_profile(&std_fmt_schema, SchemaProfile::StrictMcp);
        assert_eq!(
            strict_norm["properties"]["created_at"]["format"],
            "date-time"
        );
        assert!(strict_norm["properties"]["max_dim"].get("format").is_none());

        let openai_norm = normalize_schema_for_profile(&std_fmt_schema, SchemaProfile::OpenAi);
        assert_eq!(
            openai_norm["properties"]["created_at"]["format"],
            "date-time"
        );
        assert!(openai_norm["properties"]["max_dim"].get("format").is_none());

        let gemini_norm = normalize_schema_for_profile(&std_fmt_schema, SchemaProfile::Gemini);
        assert!(
            gemini_norm["properties"]["created_at"]
                .get("format")
                .is_none()
        );
        assert!(gemini_norm["properties"]["max_dim"].get("format").is_none());

        for profile in [
            SchemaProfile::StrictMcp,
            SchemaProfile::OpenAi,
            SchemaProfile::Gemini,
        ] {
            let tools = build_tool_definitions_for_profile(true, profile);
            let obs = tools.iter().find(|t| t.name == "phone_observe").unwrap();
            assert!(
                obs.input_schema["properties"]["max_dim"]
                    .get("format")
                    .is_none(),
                "{profile:?} must strip Rust numeric format hint uint32"
            );
            assert!(
                obs.input_schema["properties"]["stable_timeout"]
                    .get("format")
                    .is_none(),
                "{profile:?} must strip Rust numeric format hint double"
            );
        }
    }

    #[test]
    fn non_ascii_utf8_date_time_returns_validation_error_without_panicking() {
        let schema = json!({
            "type": "object",
            "properties": {
                "ts": { "type": "string", "format": "date-time" },
                "day": { "type": "string", "format": "date" },
                "clock": { "type": "string", "format": "time" }
            },
            "additionalProperties": false
        });
        for bad in [
            "2026-한글-01T00:00:00Z",
            "2026-한글1234567890T00:00:00Z",
            "한글한글한글한글T12:00:00Z",
            "2026-01-01T한글:00:00Z",
        ] {
            let err =
                validate_arguments_against_source("test_tool", &schema, &json!({ "ts": bad }))
                    .unwrap_err();
            assert_eq!(err.code, "INVALID_PARAMS");
        }
        assert!(
            validate_arguments_against_source("test_tool", &schema, &json!({ "day": "2026-한글" }))
                .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &schema,
                &json!({ "clock": "한글:00:00Z" })
            )
            .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "test_tool",
                &schema,
                &json!({
                    "ts": "2026-12-22T15:30:00Z",
                    "day": "2026-12-22",
                    "clock": "15:30:00+09:00"
                })
            )
            .is_ok()
        );
    }

    #[test]
    fn whole_number_floats_normalize_to_json_integers_for_serde() {
        let schema = json!({
            "type": "object",
            "properties": {
                "max_dim": { "type": "integer", "minimum": 1 },
                "region": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "integer" },
                        "y": { "type": "integer" },
                        "width": { "type": "integer" },
                        "height": { "type": "integer" }
                    },
                    "required": ["x", "y", "width", "height"],
                    "additionalProperties": false
                },
                "stable_timeout": { "type": "number" }
            },
            "additionalProperties": false
        });
        let raw = json!({
            "max_dim": 720.0,
            "region": { "x": 10.0, "y": 20.0, "width": 300.0, "height": 400.0 },
            "stable_timeout": 2.5
        });
        assert!(validate_arguments_against_source("phone_observe", &schema, &raw).is_ok());
        let normalized = normalize_integer_floats(&schema, &raw);
        assert!(normalized["max_dim"].is_u64() || normalized["max_dim"].is_i64());
        assert_eq!(normalized["max_dim"], json!(720));
        assert!(normalized["region"]["x"].is_u64() || normalized["region"]["x"].is_i64());
        assert_eq!(normalized["stable_timeout"], json!(2.5));
        let parsed: crate::schemas::ObserveParams = serde_json::from_value(normalized).unwrap();
        assert_eq!(parsed.max_dim, Some(720));
        let region = parsed.region.unwrap();
        assert_eq!(
            (region.x, region.y, region.width, region.height),
            (10, 20, 300, 400)
        );
    }

    // =========================================================================
    // Tool-Schema-Design Conformance Suite (Groups A-D: C01-C39)
    // =========================================================================

    #[test]
    fn conformance_group_a_c01_to_c07_object_shapes_optionality_and_open_maps() {
        // C01: Genuine no-arg shape across targets
        let no_arg = json!({ "type": "object", "additionalProperties": false });
        for profile in [
            SchemaProfile::StrictMcp,
            SchemaProfile::OpenAi,
            SchemaProfile::OpenAiStrict,
            SchemaProfile::AnthropicStrict,
            SchemaProfile::DeepSeekStrict,
        ] {
            let res = compile_schema_for_profile(&no_arg, profile);
            assert!(
                res.is_accepted(),
                "C01 failed for {profile:?}: {:?}",
                res.diagnostics
            );
            let wire = res.wire_schema.unwrap();
            assert_eq!(wire["type"], "object");
            assert_eq!(wire["additionalProperties"], false);
        }
        let gem_no_arg = compile_schema_for_profile(&no_arg, SchemaProfile::Gemini);
        assert!(gem_no_arg.is_accepted());
        assert_eq!(gem_no_arg.wire_schema.unwrap()["type"], "object");

        // C02 & C03: Required non-nullable vs required nullable
        let req_schema = json!({
            "type": "object",
            "properties": {
                "id": { "type": "string" },
                "note": { "type": ["string", "null"] }
            },
            "required": ["id", "note"],
            "additionalProperties": false
        });
        assert!(
            validate_arguments_against_source(
                "t",
                &req_schema,
                &json!({ "id": "a", "note": null })
            )
            .is_ok()
        );
        assert!(
            validate_arguments_against_source(
                "t",
                &req_schema,
                &json!({ "id": null, "note": null })
            )
            .is_err()
        );

        // C04: Optional non-nullable -> OpenAI strict reversible null-sentinel + round-trip decode
        let opt_non_null = json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1, "maximum": 100 },
                "mode": { "type": "string", "enum": ["fast", "full"] }
            },
            "required": ["query"],
            "additionalProperties": false
        });
        let compiled = compile_schema_for_profile(&opt_non_null, SchemaProfile::OpenAiStrict);
        assert!(
            compiled.is_accepted(),
            "C04 compile failed: {:?}",
            compiled.diagnostics
        );
        assert_eq!(compiled.fidelity, Fidelity::Reversible);
        assert_eq!(compiled.decoder, DecoderKind::NullSentinelToMissing);
        assert!(compiled.null_sentinel_paths.contains(&"$.limit".to_owned()));
        assert!(compiled.null_sentinel_paths.contains(&"$.mode".to_owned()));
        let wire = compiled.wire_schema.as_ref().unwrap();
        // OpenAI strict must mark ALL properties required and add null to optional ones (including enum!).
        let wire_req: Vec<&str> = wire["required"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(wire_req, vec!["limit", "mode", "query"]);
        assert!(
            wire["properties"]["mode"]["enum"]
                .as_array()
                .unwrap()
                .contains(&Value::Null)
        );
        // Round-trip decode strips null sentinels back to missing keys.
        let decoded = decode_wire_arguments(
            &json!({ "query": "wifi", "limit": null, "mode": null }),
            &compiled,
        );
        assert_eq!(decoded, json!({ "query": "wifi" }));
        assert!(validate_arguments_against_source("t", &opt_non_null, &decoded).is_ok());
        // Source validator strictly rejects explicit null on optional non-nullable fields!
        assert!(
            validate_arguments_against_source(
                "t",
                &opt_non_null,
                &json!({ "query": "wifi", "limit": null })
            )
            .is_err()
        );

        // C05: Optional nullable -> OPTIONAL_NULLABLE_STATE_COLLAPSE, distinction_lost = true, rejected on OpenAiStrict
        let opt_nullable = json!({
            "type": "object",
            "properties": {
                "nickname": { "type": ["string", "null"] }
            },
            "additionalProperties": false
        });
        let collapsed = compile_schema_for_profile(&opt_nullable, SchemaProfile::OpenAiStrict);
        assert!(
            !collapsed.is_accepted(),
            "C05 optional nullable must fail closed on OpenAiStrict"
        );
        let c05_diag = collapsed
            .diagnostics
            .iter()
            .find(|d| d.code == "OPTIONAL_NULLABLE_STATE_COLLAPSE")
            .expect("expected OPTIONAL_NULLABLE_STATE_COLLAPSE diagnostic");
        assert!(c05_diag.distinction_lost);

        // C06: Nested closed object compiles cleanly on all strict targets
        let nested_closed = json!({
            "type": "object",
            "properties": {
                "point": {
                    "type": "object",
                    "properties": { "x": { "type": "number" }, "y": { "type": "number" } },
                    "required": ["x", "y"],
                    "additionalProperties": false
                }
            },
            "required": ["point"],
            "additionalProperties": false
        });
        for profile in [
            SchemaProfile::OpenAiStrict,
            SchemaProfile::AnthropicStrict,
            SchemaProfile::DeepSeekStrict,
        ] {
            let res = compile_schema_for_profile(&nested_closed, profile);
            assert!(
                res.is_accepted(),
                "C06 failed for {profile:?}: {:?}",
                res.diagnostics
            );
        }

        // C07: Intentionally open object (`additionalProperties: true`) rejected on strict targets
        // WITHOUT silently closing it!
        let open_map = json!({
            "type": "object",
            "properties": {
                "env": { "type": "object", "additionalProperties": true }
            },
            "required": ["env"],
            "additionalProperties": false
        });
        for profile in [
            SchemaProfile::OpenAiStrict,
            SchemaProfile::AnthropicStrict,
            SchemaProfile::DeepSeekStrict,
        ] {
            let res = compile_schema_for_profile(&open_map, profile);
            assert!(
                !res.is_accepted(),
                "C07 open map must be rejected on {profile:?}, never silently closed"
            );
            assert!(
                res.diagnostics
                    .iter()
                    .any(|d| d.code == "OPEN_OBJECT_UNSUPPORTED"),
                "expected OPEN_OBJECT_UNSUPPORTED for {profile:?}: {:?}",
                res.diagnostics
            );
        }
    }

    #[test]
    fn conformance_group_a_c08_to_c19_formats_bounds_combiners_and_refs() {
        // C08/C09: DeepSeek strict keeps `email`/`uuid` but strips `date` with lossy diagnostic
        let fmt_schema = json!({
            "type": "object",
            "properties": {
                "email": { "type": "string", "format": "email" },
                "day": { "type": "string", "format": "date" }
            },
            "required": ["email", "day"],
            "additionalProperties": false
        });
        let ds_compiled = compile_schema_for_profile(&fmt_schema, SchemaProfile::DeepSeekStrict);
        assert!(ds_compiled.is_accepted());
        assert_eq!(ds_compiled.fidelity, Fidelity::Lossy);
        let ds_wire = ds_compiled.wire_schema.unwrap();
        assert_eq!(ds_wire["properties"]["email"]["format"], "email");
        assert!(ds_wire["properties"]["day"].get("format").is_none());
        assert!(
            ds_compiled
                .diagnostics
                .iter()
                .any(|d| d.code == "UNSUPPORTED_FORMAT_STRIPPED"
                    && d.enforcement == Enforcement::Runtime)
        );

        // C10/C11/C12: Numeric, string, and array bounds stripped with diagnostics on AnthropicStrict
        // while enforced by Layer-4 runtime validation.
        let bounded = json!({
            "type": "object",
            "properties": {
                "count": { "type": "integer", "minimum": 1, "maximum": 10 },
                "tag": { "type": "string", "minLength": 2, "maxLength": 8, "pattern": "^[a-z]+$" },
                "items": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 3 }
            },
            "required": ["count", "tag", "items"],
            "additionalProperties": false
        });
        let anth = compile_schema_with_options(
            &bounded,
            SchemaProfile::AnthropicStrict,
            CompileOptions {
                allow_lossy_widening: true,
            },
        );
        assert!(anth.is_accepted());
        assert_eq!(anth.fidelity, Fidelity::Lossy);
        assert!(anth.diagnostics.iter().any(|d| {
            matches!(
                d.code.as_str(),
                "CONSTRAINT_STRIPPED_TO_RUNTIME" | "KEYWORD_STRIPPED_TO_RUNTIME"
            )
        }));
        // Runtime validator still enforces every single bound!
        assert!(
            validate_arguments_against_source(
                "bounded",
                &bounded,
                &json!({ "count": 5, "tag": "abc", "items": ["x"] })
            )
            .is_ok()
        );
        assert!(
            validate_arguments_against_source(
                "bounded",
                &bounded,
                &json!({ "count": 99, "tag": "abc", "items": ["x"] })
            )
            .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "bounded",
                &bounded,
                &json!({ "count": 5, "tag": "BAD!", "items": ["x"] })
            )
            .is_err()
        );
        assert!(
            validate_arguments_against_source(
                "bounded",
                &bounded,
                &json!({ "count": 5, "tag": "abc", "items": [] })
            )
            .is_err()
        );

        // C14: Root-level union rejected
        let root_union = json!({
            "anyOf": [
                { "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a"], "additionalProperties": false },
                { "type": "object", "properties": { "b": { "type": "integer" } }, "required": ["b"], "additionalProperties": false }
            ]
        });
        let root_res = compile_schema_for_profile(&root_union, SchemaProfile::OpenAiStrict);
        assert!(!root_res.is_accepted());
        assert!(
            root_res
                .diagnostics
                .iter()
                .any(|d| d.code == "ROOT_UNION_UNSUPPORTED")
        );

        // C15 / C38: `oneOf` lowered to `anyOf` with runtime exclusivity enforcement
        let one_of_schema = json!({
            "type": "object",
            "properties": {
                "target": {
                    "oneOf": [
                        { "type": "integer", "minimum": 0 },
                        { "type": "integer", "maximum": 10 }
                    ]
                }
            },
            "required": ["target"],
            "additionalProperties": false
        });
        let lowered = compile_schema_with_options(
            &one_of_schema,
            SchemaProfile::OpenAiStrict,
            CompileOptions {
                allow_lossy_widening: true,
            },
        );
        assert!(lowered.is_accepted());
        assert!(
            lowered
                .diagnostics
                .iter()
                .any(|d| d.code == "ONEOF_LOWERED_TO_ANYOF")
        );
        // `5` matches BOTH branches -> runtime rejects for violating `oneOf` exclusivity!
        assert!(
            validate_arguments_against_source("t", &one_of_schema, &json!({ "target": 5 }))
                .is_err()
        );
        // `20` matches ONLY branch 0 -> runtime accepts!
        assert!(
            validate_arguments_against_source("t", &one_of_schema, &json!({ "target": 20 }))
                .is_ok()
        );

        // C19 / C33: External `$ref` / `$id` SSRF rejected before compilation
        let ssrf = json!({
            "type": "object",
            "properties": {
                "x": { "$ref": "https://evil.example/schema.json" }
            },
            "additionalProperties": false
        });
        let ssrf_res = compile_schema_for_profile(&ssrf, SchemaProfile::StrictMcp);
        assert!(!ssrf_res.is_accepted());
        assert!(
            ssrf_res
                .diagnostics
                .iter()
                .any(|d| d.code == "EXTERNAL_REF_FORBIDDEN")
        );
    }

    #[test]
    fn conformance_group_b_c_d_caps_fingerprints_sanitization_and_codex_budget() {
        // C24: Anthropic strict aggregate caps (>20 tools)
        let dummy_tool = |i: usize| McpToolDefinition {
            name: format!("tool_{i:02}"),
            description: "Dummy tool".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": { "x": { "type": "string" } },
                "required": ["x"],
                "additionalProperties": false
            }),
        };
        let too_many: Vec<McpToolDefinition> = (0..21).map(dummy_tool).collect();
        let report = compile_catalog_for_profile(&too_many, SchemaProfile::AnthropicStrict);
        assert!(
            report
                .catalog_diagnostics
                .iter()
                .any(|d| d.code == "ANTHROPIC_STRICT_TOOL_LIMIT")
        );

        // C26 / C32 / C35: Canonical serialization & SHA-256 fingerprint determinism + change detection
        let full_tools =
            build_tool_definitions_for_profiles(true, SchemaProfile::OpenAi, ToolProfile::Full);
        let json_a = canonical_tools_json(&full_tools);
        let json_b = canonical_tools_json(&full_tools);
        assert_eq!(
            json_a, json_b,
            "canonical tools JSON must be byte-identical"
        );
        let fp_a = catalog_fingerprint_sha256(&full_tools);
        assert_eq!(fp_a.len(), 64);
        let mut mutated = full_tools.clone();
        mutated[0].description.push_str(" (mutated)");
        let fp_b = catalog_fingerprint_sha256(&mutated);
        assert_ne!(
            fp_a, fp_b,
            "C32 fingerprint must detect description rug-pull"
        );

        // C30: Untrusted input sanitization strips ANSI, bidi overrides, zero-width chars, and truncates to <=40 chars
        let malicious = "\x1b[31m\u{202E}evil\u{200B}payload_0123456789_0123456789_0123456789";
        let clean = sanitize_untrusted_text(malicious, 40);
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\u{202E}'));
        assert!(!clean.contains('\u{200B}'));
        assert!(clean.chars().count() <= 40);
        assert!(clean.ends_with("..."));

        // C34: Every single published tool in both Full (30) and Compact (5) stays strictly
        // below Codex's 5,000-byte compaction threshold across StrictMcp, Gemini, OpenAi, OpenApi.
        for tp in [ToolProfile::Full, ToolProfile::Compact] {
            for sp in [
                SchemaProfile::StrictMcp,
                SchemaProfile::Gemini,
                SchemaProfile::OpenAi,
                SchemaProfile::OpenApi,
            ] {
                let catalog = build_tool_definitions_for_profiles(true, sp, tp);
                for tool in &catalog {
                    let bytes = serde_json::to_string(&tool.input_schema).unwrap().len();
                    assert!(
                        bytes < 5000,
                        "C34 Codex compaction threshold exceeded: {tp:?}/{sp:?} {} = {bytes}B",
                        tool.name
                    );
                }
            }
        }
    }
}
