//! Provider-specific MCP JSON Schema normalization and catalog-wide validator (`PUB-UX-17`).
//!
//! Ensures every `phone_*` tool schema satisfies strict JSON Schema subsets required by
//! Gemini (`FunctionDeclaration`), OpenAI function calling, and OpenAPI 3.0 without ever
//! emitting boolean schemas (`items: true`), unresolved `$ref`, combiners (`anyOf`/`oneOf`),
//! or untyped arrays.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::schemas::McpToolDefinition;

/// Target LLM / gateway JSON Schema dialect.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaProfile {
    #[default]
    StrictMcp,
    Gemini,
    OpenAi,
    OpenApi,
}

impl SchemaProfile {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "strict_mcp" | "mcp" => Ok(Self::StrictMcp),
            "gemini" => Ok(Self::Gemini),
            "openai" => Ok(Self::OpenAi),
            "openapi" => Ok(Self::OpenApi),
            other => Err(format!(
                "unsupported schema profile '{other}' (expected strict_mcp, gemini, openai, or openapi)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictMcp => "strict_mcp",
            Self::Gemini => "gemini",
            Self::OpenAi => "openai",
            Self::OpenApi => "openapi",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SchemaViolation {
    pub tool_name: String,
    pub json_path: String,
    pub code: String,
    pub detail: String,
}

/// Normalizes a canonical JSON Schema for `profile`.
pub fn normalize_schema_for_profile(schema: &Value, profile: SchemaProfile) -> Value {
    if profile == SchemaProfile::StrictMcp {
        return schema.clone();
    }
    let defs = collect_definitions(schema);
    let mut normalized = transform_node(schema, &defs, profile, 0);
    if let Value::Object(ref mut obj) = normalized {
        obj.remove("$schema");
        obj.remove("$defs");
        obj.remove("definitions");
        obj.remove("title");
    }
    normalized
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

fn transform_node(
    node: &Value,
    defs: &BTreeMap<String, Value>,
    profile: SchemaProfile,
    depth: usize,
) -> Value {
    if depth > 32 {
        return json!({ "type": "object" });
    }
    match node {
        Value::Bool(_) => json!({ "type": "object" }),
        Value::Object(map) => {
            if let Some(Value::String(ref_str)) = map.get("$ref")
                && let Some(key) = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"))
                && let Some(target) = defs.get(key)
            {
                let mut resolved = transform_node(target, defs, profile, depth + 1);
                if let Value::Object(ref mut out) = resolved
                    && let Some(desc) = map.get("description")
                {
                    out.entry("description".to_owned())
                        .or_insert_with(|| desc.clone());
                }
                return resolved;
            }

            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                if let Some(Value::Array(subschemas)) = map.get("allOf") {
                    let mut merged = Map::new();
                    let mut merged_props = Map::new();
                    let mut merged_required: Vec<Value> = Vec::new();
                    for sub in subschemas {
                        let transformed = transform_node(sub, defs, profile, depth + 1);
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
                                                if !merged_required.contains(&r) {
                                                    merged_required.push(r);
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
                    // Also merge any sibling fields from `map` (e.g. `description`, `properties`, `required`).
                    for (k, v) in map {
                        match k.as_str() {
                            "allOf" | "$schema" | "$defs" | "definitions" | "title" => continue,
                            "additionalProperties" => continue,
                            "format" | "minimum" | "maximum" | "minLength" | "maxLength"
                            | "minItems" | "maxItems"
                                if profile == SchemaProfile::Gemini =>
                            {
                                continue;
                            }
                            "properties" => {
                                if let Value::Object(props) = v {
                                    for (pk, pv) in props {
                                        merged_props.insert(
                                            pk.clone(),
                                            transform_node(pv, defs, profile, depth + 1),
                                        );
                                    }
                                }
                            }
                            "required" => {
                                if let Value::Array(reqs) = v {
                                    for r in reqs {
                                        if !merged_required.contains(r) {
                                            merged_required.push(r.clone());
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
                        merged.insert("required".to_owned(), Value::Array(merged_required));
                    }
                    if !merged.get("type").is_some_and(Value::is_string) {
                        merged.insert("type".to_owned(), Value::String("object".to_owned()));
                    }
                    return Value::Object(merged);
                }

                for combiner in ["oneOf", "anyOf"] {
                    if let Some(Value::Array(variants)) = map.get(combiner) {
                        let non_null: Vec<&Value> =
                            variants.iter().filter(|v| !is_null_schema(v)).collect();
                        let had_null = non_null.len() < variants.len();
                        let mut chosen = if let Some(first) = non_null.first() {
                            transform_node(first, defs, profile, depth + 1)
                        } else {
                            json!({ "type": "string" })
                        };
                        if let Value::Object(ref mut out) = chosen {
                            if let Some(desc) = map.get("description") {
                                out.entry("description".to_owned())
                                    .or_insert_with(|| desc.clone());
                            }
                            if had_null && profile == SchemaProfile::OpenApi {
                                out.insert("nullable".to_owned(), Value::Bool(true));
                            }
                            if !out.get("type").is_some_and(Value::is_string) {
                                out.insert("type".to_owned(), Value::String("object".to_owned()));
                            }
                        }
                        return chosen;
                    }
                }
            }

            let mut out = Map::new();
            for (k, v) in map {
                match k.as_str() {
                    "$schema" | "$defs" | "definitions" | "title" => continue,
                    "additionalProperties" => {
                        if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                            continue;
                        }
                        out.insert(k.clone(), v.clone());
                    }
                    "format" | "minimum" | "maximum" | "minLength" | "maxLength" | "minItems"
                    | "maxItems" => {
                        if profile == SchemaProfile::Gemini {
                            continue;
                        }
                        out.insert(k.clone(), v.clone());
                    }
                    "type" => {
                        if let Value::Array(types) = v {
                            let non_null: Vec<&str> = types
                                .iter()
                                .filter_map(Value::as_str)
                                .filter(|t| *t != "null")
                                .collect();
                            let single = non_null.first().copied().unwrap_or("string");
                            out.insert("type".to_owned(), Value::String(single.to_owned()));
                            if non_null.len() < types.len() && profile == SchemaProfile::OpenApi {
                                out.insert("nullable".to_owned(), Value::Bool(true));
                            }
                        } else {
                            out.insert("type".to_owned(), v.clone());
                        }
                    }
                    "properties" => {
                        if let Value::Object(props) = v {
                            let mut new_props = Map::new();
                            for (pk, pv) in props {
                                new_props.insert(
                                    pk.clone(),
                                    transform_node(pv, defs, profile, depth + 1),
                                );
                            }
                            out.insert("properties".to_owned(), Value::Object(new_props));
                        }
                    }
                    "items" => {
                        let transformed = match v {
                            Value::Bool(_) => json!({ "type": "object" }),
                            Value::Array(arr) => arr
                                .first()
                                .map(|first| transform_node(first, defs, profile, depth + 1))
                                .unwrap_or_else(|| json!({ "type": "object" })),
                            other => transform_node(other, defs, profile, depth + 1),
                        };
                        out.insert("items".to_owned(), transformed);
                    }
                    _ => {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }

            if out.get("type").and_then(Value::as_str) == Some("array") {
                match out.get("items") {
                    Some(Value::Object(item_obj)) if item_obj.contains_key("type") => {}
                    _ => {
                        out.insert("items".to_owned(), json!({ "type": "object" }));
                    }
                }
            }

            if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi)
                && !out.get("type").is_some_and(Value::is_string)
            {
                out.insert("type".to_owned(), Value::String("object".to_owned()));
            }

            if profile == SchemaProfile::OpenAi
                && out.get("type").and_then(Value::as_str) == Some("object")
                && out.contains_key("properties")
            {
                out.entry("additionalProperties".to_owned())
                    .or_insert(Value::Bool(false));
            }

            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn is_null_schema(v: &Value) -> bool {
    v.as_object()
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        == Some("null")
}

/// Recursively validates `schema` against `profile`, returning all violations.
pub fn validate_schema_for_profile(
    tool_name: &str,
    schema: &Value,
    profile: SchemaProfile,
) -> Vec<SchemaViolation> {
    let mut violations = Vec::new();
    validate_node(tool_name, "$", schema, profile, &mut violations);
    violations
}

fn validate_node(
    tool_name: &str,
    path: &str,
    node: &Value,
    profile: SchemaProfile,
    out: &mut Vec<SchemaViolation>,
) {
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
            if profile != SchemaProfile::StrictMcp {
                if map.contains_key("$ref") {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.$ref"),
                        code: "unresolved_ref".to_owned(),
                        detail: "$ref must be inlined for provider compatibility".to_owned(),
                    });
                }
                if matches!(profile, SchemaProfile::Gemini | SchemaProfile::OpenApi) {
                    for bad in ["oneOf", "anyOf", "allOf"] {
                        if map.contains_key(bad) {
                            out.push(SchemaViolation {
                                tool_name: tool_name.to_owned(),
                                json_path: format!("{path}.{bad}"),
                                code: "unsupported_combiner".to_owned(),
                                detail: format!(
                                    "'{bad}' combiner is rejected by {}",
                                    profile.as_str()
                                ),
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
                        detail: "format keyword is rejected by Gemini FunctionDeclaration"
                            .to_owned(),
                    });
                }
                if let Some(Value::Array(_)) = map.get("type") {
                    out.push(SchemaViolation {
                        tool_name: tool_name.to_owned(),
                        json_path: format!("{path}.type"),
                        code: "type_array".to_owned(),
                        detail: "nullable type arrays must be collapsed to a single scalar type"
                            .to_owned(),
                    });
                }
            }

            if map.get("type").and_then(Value::as_str) == Some("array") {
                match map.get("items") {
                    Some(Value::Object(item_obj)) => {
                        if !item_obj.contains_key("type") && !item_obj.contains_key("properties") {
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
                            profile,
                            out,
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
                    validate_node(tool_name, &prop_path, prop_val, profile, out);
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
    use crate::schemas::build_tool_definitions_for_profile;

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
        use crate::schemas::{ToolProfile, build_tool_definitions_for_profiles};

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

        // 3. Option<String> emits `nullable: true` under SchemaProfile::OpenApi
        let openapi_tools = build_tool_definitions_for_profile(true, SchemaProfile::OpenApi);
        let obs = openapi_tools
            .iter()
            .find(|t| t.name == "phone_observe")
            .unwrap();
        assert_eq!(
            obs.input_schema["properties"]["output_path"]["nullable"],
            true
        );
        assert_eq!(
            obs.input_schema["properties"]["output_path"]["type"],
            "string"
        );
        assert_eq!(obs.input_schema["properties"]["region"]["nullable"], true);

        // 4. `format` is preserved under StrictMcp and OpenAi, stripped under Gemini
        let strict_tools = build_tool_definitions_for_profile(true, SchemaProfile::StrictMcp);
        let strict_obs = strict_tools
            .iter()
            .find(|t| t.name == "phone_observe")
            .unwrap();
        assert!(
            strict_obs.input_schema["properties"]["max_dim"]
                .get("format")
                .is_some(),
            "StrictMcp should preserve format"
        );
        let openai_tools = build_tool_definitions_for_profile(true, SchemaProfile::OpenAi);
        let openai_obs = openai_tools
            .iter()
            .find(|t| t.name == "phone_observe")
            .unwrap();
        assert!(
            openai_obs.input_schema["properties"]["max_dim"]
                .get("format")
                .is_some(),
            "OpenAi should preserve format"
        );
    }
}
