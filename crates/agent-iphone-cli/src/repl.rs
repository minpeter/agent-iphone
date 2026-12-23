//! Interactive REPL shell (`agent-iphone repl`) for rapid device inspection and control.

use std::io::IsTerminal;
use std::sync::Arc;

use agent_iphone_core::{
    AgentCallerDetection, DANGEROUSLY_ALLOW_AGENT_STOP_FLAG, ObserveOptions, PhoneAction,
    PhoneClient, build_agent_stop_confirmation_error, build_agent_stop_reason_required_error,
    detect_agent_caller,
};
use anyhow::Result;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};

const REPL_HELP: &str = "\
agent-iphone interactive REPL commands:
  status                    Show connected device status
  apps [query]              List installed applications (optional substring filter)
  read                      Read accessibility tree
  observe                   Capture screen & elements
  act <verb|json>           Execute a PhoneAction (e.g. `act home` or `act {\"action\":\"tap\",\"x\":100,\"y\":200}`)
  estop [status|trigger|clear]  Inspect, trigger, or clear emergency stop
  crashes [process]         List crash reports (optional process filter)
  help                      Show this help message
  quit | exit               Leave the REPL
";

/// Run the interactive REPL loop on stdin/stdout.
pub async fn run_repl(client: Arc<PhoneClient>) -> Result<()> {
    run_repl_io(client, tokio::io::stdin(), tokio::io::stdout()).await
}

/// Run the interactive REPL loop over arbitrary async streams (enables unit tests).
pub async fn run_repl_io<R, W>(client: Arc<PhoneClient>, reader: R, mut writer: W) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut lines = BufReader::new(reader).lines();
    writer
        .write_all(b"agent-iphone repl (type 'help' for commands, 'quit' to exit)\n")
        .await?;
    writer.flush().await?;

    while let Some(raw_line) = lines.next_line().await? {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or_default().to_ascii_lowercase();
        let rest = parts.next().unwrap_or_default().trim();

        match cmd.as_str() {
            "quit" | "exit" | "q" => {
                writer.write_all(b"bye\n").await?;
                writer.flush().await?;
                break;
            }
            "help" | "?" => {
                writer.write_all(REPL_HELP.as_bytes()).await?;
                writer.flush().await?;
            }
            _ => {
                let output = execute_repl_command(&client, &cmd, rest).await;
                let rendered = match output {
                    Ok(val) => serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".into()),
                    Err(err) => {
                        if let Some(core_err) = err.downcast_ref::<agent_iphone_core::CoreError>() {
                            serde_json::to_string_pretty(&core_err.to_json_envelope())
                                .unwrap_or_else(|_| "{}".into())
                        } else {
                            serde_json::json!({ "ok": false, "error": err.to_string() }).to_string()
                        }
                    }
                };
                writer.write_all(rendered.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
    }
    Ok(())
}

async fn execute_repl_command(client: &PhoneClient, cmd: &str, rest: &str) -> Result<Value> {
    let has_tty = agent_iphone_core::has_controlling_tty();
    let detected_agent = if cmd == "estop" {
        detect_agent_caller(std::io::stdin().is_terminal(), has_tty)
    } else {
        None
    };
    execute_repl_command_with_env(client, cmd, rest, has_tty, detected_agent.as_ref()).await
}

fn split_repl_words(tail: &str) -> Result<Vec<(String, bool)>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    let mut was_quoted = false;
    let mut has_token = false;

    for ch in tail.chars() {
        if escape {
            cur.push(ch);
            escape = false;
            has_token = true;
            continue;
        }
        if let Some(q) = quote {
            if q == '"' && ch == '\\' {
                escape = true;
            } else if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            has_token = true;
            continue;
        }
        match ch {
            '"' => {
                if !has_token {
                    was_quoted = true;
                }
                quote = Some('"');
                has_token = true;
            }
            '\'' if !has_token => {
                was_quoted = true;
                quote = Some('\'');
                has_token = true;
            }
            '\\' => {
                escape = true;
                has_token = true;
            }
            c if c.is_whitespace() => {
                if has_token {
                    tokens.push((std::mem::take(&mut cur), was_quoted));
                    was_quoted = false;
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if escape || quote.is_some() {
        return Err(agent_iphone_core::CoreError::coded(
            "INVALID_PARAMS",
            "Unterminated quote or escape in REPL `estop trigger` arguments.",
        )
        .into());
    }
    if has_token {
        tokens.push((cur, was_quoted));
    }
    Ok(tokens)
}

fn parse_repl_estop_trigger_args(tail: &str) -> Result<(bool, Option<String>)> {
    let mut confirmed = false;
    let mut reason_parts: Vec<String> = Vec::new();
    let tokens = split_repl_words(tail)?;
    let mut i = 0;
    while i < tokens.len() {
        let (ref tok, was_quoted) = tokens[i];
        if !was_quoted && tok == DANGEROUSLY_ALLOW_AGENT_STOP_FLAG {
            confirmed = true;
        } else if !was_quoted && let Some(val) = tok.strip_prefix("--reason=") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                reason_parts.push(trimmed.to_string());
            }
        } else if !was_quoted && tok == "--reason" {
            while let Some((next, next_quoted)) = tokens.get(i + 1) {
                if !next_quoted && next.starts_with('-') {
                    break;
                }
                let trimmed = next.trim();
                if !trimmed.is_empty() {
                    reason_parts.push(trimmed.to_string());
                }
                i += 1;
            }
        } else if !was_quoted && tok.starts_with('-') {
            return Err(agent_iphone_core::CoreError::coded(
                "INVALID_PARAMS",
                format!("Unknown flag '{tok}' for REPL `estop trigger`."),
            )
            .into());
        } else {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                reason_parts.push(trimmed.to_string());
            }
        }
        i += 1;
    }
    let joined = reason_parts.join(" ");
    let reason = (!joined.trim().is_empty()).then(|| joined.trim().to_string());
    Ok((confirmed, reason))
}

pub(crate) fn parse_repl_action(rest: &str) -> Result<PhoneAction> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Usage: act <verb|json>");
    }
    if trimmed.starts_with('{') {
        return Ok(serde_json::from_str(trimmed)?);
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let verb = parts.next().unwrap_or_default().trim();
    let tail = parts.next().unwrap_or_default().trim();
    let mut act = PhoneAction {
        action: Some(verb.to_string()),
        ..Default::default()
    };
    if tail.is_empty() {
        return Ok(act);
    }
    match verb.to_ascii_lowercase().as_str() {
        "tap" | "double_tap" | "long_press" => {
            let tokens: Vec<&str> = tail.split_whitespace().collect();
            if tokens.len() == 2
                && let (Ok(x), Ok(y)) = (tokens[0].parse::<f64>(), tokens[1].parse::<f64>())
                && x.is_finite()
                && y.is_finite()
            {
                act.x = Some(x);
                act.y = Some(y);
            } else if tail.starts_with("@e") {
                act.element_ref = Some(tail.to_string());
            } else {
                act.label = Some(tail.to_string());
            }
        }
        "type" | "type_text" => {
            act.action = Some("type_text".to_string());
            act.text = Some(tail.to_string());
        }
        "swipe" | "scroll" => {
            act.direction = Some(tail.to_string());
        }
        "key" | "press_key" => {
            act.action = Some("press_key".to_string());
            act.key = Some(tail.to_string());
        }
        "launch" | "launch_app" => {
            act.action = Some("launch_app".to_string());
            act.bundle_id = Some(tail.to_string());
        }
        _ => {
            act.text = Some(tail.to_string());
        }
    }
    Ok(act)
}

#[cfg(test)]
async fn execute_repl_command_with_tty(
    client: &PhoneClient,
    cmd: &str,
    rest: &str,
    has_tty: bool,
) -> Result<Value> {
    execute_repl_command_with_env(client, cmd, rest, has_tty, None).await
}

async fn execute_repl_command_with_env(
    client: &PhoneClient,
    cmd: &str,
    rest: &str,
    has_tty: bool,
    detected_agent: Option<&AgentCallerDetection>,
) -> Result<Value> {
    match cmd {
        "status" => Ok(client.status().await?),
        "apps" => {
            let query = if rest.is_empty() { None } else { Some(rest) };
            let apps = client.apps(query, false, false).await?;
            Ok(serde_json::json!({ "ok": true, "count": apps.len(), "apps": apps }))
        }
        "read" => Ok(client.read(false, false, false, false, None).await?),
        "observe" => {
            let obs = client
                .observe(&ObserveOptions {
                    include_image: false,
                    ..Default::default()
                })
                .await?;
            Ok(serde_json::to_value(obs)?)
        }
        "act" => {
            let action = parse_repl_action(rest)?;
            Ok(client.act(&action).await?)
        }
        "estop" => {
            let mut parts = rest.splitn(2, char::is_whitespace);
            let sub = parts.next().filter(|s| !s.is_empty()).unwrap_or("status");
            let tail = parts.next().unwrap_or_default().trim();
            let state = match sub.to_ascii_lowercase().as_str() {
                "trigger" | "set" | "on" => match parse_repl_estop_trigger_args(tail) {
                    Ok((true, Some(reason_str))) => client.trigger_estop(&reason_str)?,
                    Ok((true, None)) => {
                        return Err(build_agent_stop_reason_required_error("estop").into());
                    }
                    Ok((false, reason)) => {
                        if let Some(detection) = detected_agent {
                            return Err(
                                build_agent_stop_confirmation_error("estop", detection).into()
                            );
                        }
                        client.trigger_estop(reason.as_deref().unwrap_or("repl estop"))?
                    }
                    Err(err) => {
                        let has_bypass_flag = tail
                            .split_whitespace()
                            .any(|t| t == DANGEROUSLY_ALLOW_AGENT_STOP_FLAG);
                        if has_bypass_flag {
                            return Err(err);
                        }
                        if let Some(detection) = detected_agent {
                            return Err(
                                build_agent_stop_confirmation_error("estop", detection).into()
                            );
                        }
                        let fallback = (!tail.trim().is_empty()).then_some(tail.trim());
                        client.trigger_estop(fallback.unwrap_or("repl estop"))?
                    }
                },
                "clear" | "reset" | "off" => {
                    client.verify_operator_lineage()?;
                    agent_iphone_core::verify_interactive_operator_tty_with(false, has_tty)?;
                    client.clear_estop_operator()?
                }
                _ => client.estop_status()?,
            };
            Ok(serde_json::to_value(state)?)
        }
        "crashes" => {
            let mut limit = 20usize;
            let mut process: Option<&str> = None;
            if !rest.is_empty() {
                if let Ok(n) = rest.parse::<usize>() {
                    limit = n.clamp(1, 200);
                } else {
                    process = Some(rest);
                }
            }
            let res = client.crashes_filtered(limit, process, false).await?;
            Ok(res)
        }
        other => anyhow::bail!("Unknown command {other:?}. Type 'help' for available commands."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn repl_handles_status_apps_estop_crashes_help_and_quit() {
        let tmp = tempfile::tempdir().unwrap();
        let client =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf()));
        let input = b"help\nstatus\napps\nestop trigger\nestop clear\ncrashes\nquit\n";
        let mut out = Vec::new();
        run_repl_io(client, &input[..], &mut out).await.unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("agent-iphone interactive REPL commands"));
        assert!(
            !text.contains("\"crashes\": []"),
            "REPL crashes must not return a hardcoded empty stub"
        );
        assert!(text.contains("bye"));
    }

    #[tokio::test]
    async fn repl_crashes_calls_real_client_instead_of_hardcoded_stub() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());
        // The mock backend carries deterministic sample reports; a populated
        // payload proves the REPL delegates to `client.crashes(limit)`.
        let out = execute_repl_command(&client, "crashes", "")
            .await
            .expect("REPL crashes should delegate to client.crashes()");
        assert_eq!(out["count"], 2);
        assert_eq!(out["source"], "mock_afc");
        assert!(
            !out["reports"].as_array().expect("reports array").is_empty(),
            "REPL must return the client's reports, not a hardcoded empty list"
        );
    }

    #[tokio::test]
    async fn repl_estop_clear_requires_controlling_tty() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_skip_ambient_harness_check_for_test(true);
        client.trigger_estop("test repl halt").unwrap();
        assert!(client.estop_status().unwrap().active);

        // Piped / non-TTY `estop clear` MUST fail closed and leave E-stop active.
        let err = execute_repl_command_with_tty(&client, "estop", "clear", false)
            .await
            .unwrap_err();
        let core_err = err
            .downcast_ref::<agent_iphone_core::CoreError>()
            .expect("expected CoreError from TTY gate");
        assert_eq!(core_err.code(), "OPERATOR_TTY_OR_PASSKEY_REQUIRED");
        assert!(client.estop_status().unwrap().active);

        // Interactive controlling TTY allows clearing E-stop.
        let res = execute_repl_command_with_tty(&client, "estop", "clear", true)
            .await
            .unwrap();
        assert_eq!(res["active"], false);
        assert!(!client.estop_status().unwrap().active);
    }

    #[tokio::test]
    async fn repl_estop_clear_blocks_agent_descendant_even_with_tty() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());
        client.trigger_estop("test agent block").unwrap();
        agent_iphone_core::register_active_agent_pids_in_dir(
            client.base_runtime_dir(),
            std::process::id(),
        )
        .unwrap();

        let err = execute_repl_command_with_tty(&client, "estop", "clear", true)
            .await
            .unwrap_err();
        let core_err = err
            .downcast_ref::<agent_iphone_core::CoreError>()
            .expect("expected CoreError");
        assert_eq!(core_err.code(), "SELF_APPROVAL_BLOCKED");
        assert!(client.estop_status().unwrap().active);
    }

    #[tokio::test]
    async fn repl_estop_trigger_blocks_agent_without_flag_and_reason() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false)
            .with_runtime_dir(tmp.path().to_path_buf())
            .with_skip_ambient_harness_check_for_test(true);
        let det = AgentCallerDetection {
            signal: "ancestor_process".into(),
            reason: "AI agent / MCP ancestor process detected: hermes".into(),
            detail: Some("hermes".into()),
        };

        // Agent without flag is blocked and does not latch E-stop.
        let err = execute_repl_command_with_env(&client, "estop", "trigger", true, Some(&det))
            .await
            .unwrap_err();
        assert_eq!(
            err.downcast_ref::<agent_iphone_core::CoreError>()
                .unwrap()
                .code(),
            "AGENT_STOP_CONFIRMATION_REQUIRED"
        );
        assert!(!client.estop_status().unwrap().active);

        // Agent with flag but no reason is blocked.
        let err = execute_repl_command_with_env(
            &client,
            "estop",
            "trigger --dangerously-allow-agent-stop",
            true,
            Some(&det),
        )
        .await
        .unwrap_err();
        assert_eq!(
            err.downcast_ref::<agent_iphone_core::CoreError>()
                .unwrap()
                .code(),
            "AGENT_STOP_CONFIRMATION_REQUIRED"
        );
        assert!(!client.estop_status().unwrap().active);

        // Agent with flag + unknown flag is rejected instead of counting the flag as `--reason`.
        let err = execute_repl_command_with_env(
            &client,
            "estop",
            "trigger --dangerously-allow-agent-stop --bogus",
            true,
            Some(&det),
        )
        .await
        .unwrap_err();
        assert_eq!(
            err.downcast_ref::<agent_iphone_core::CoreError>()
                .unwrap()
                .code(),
            "INVALID_PARAMS"
        );
        assert!(!client.estop_status().unwrap().active);

        // Human operator emergency halt accepts free-form punctuation (apostrophes, hyphens).
        let human_res = execute_repl_command_with_env(
            &client,
            "estop",
            "trigger don't touch it - urgent",
            true,
            None,
        )
        .await
        .unwrap();
        assert_eq!(human_res["active"], true);
        assert_eq!(human_res["reason"], "don't touch it - urgent");
        client.clear_estop_operator().unwrap();

        // Balanced mid-word apostrophes remain literal rather than opening/closing single quotes.
        let apostrophe_res = execute_repl_command_with_env(
            &client,
            "estop",
            "trigger it's hot, don't touch",
            true,
            None,
        )
        .await
        .unwrap();
        assert_eq!(apostrophe_res["active"], true);
        assert_eq!(apostrophe_res["reason"], "it's hot, don't touch");
        client.clear_estop_operator().unwrap();

        // Agent with flag + quoted reason (including escaped quotes & hyphen) succeeds.
        let res = execute_repl_command_with_env(
            &client,
            "estop",
            r#"trigger --dangerously-allow-agent-stop --reason "user said \"stop\" - urgent""#,
            true,
            Some(&det),
        )
        .await
        .unwrap();
        assert_eq!(res["active"], true);
        assert_eq!(res["reason"], "user said \"stop\" - urgent");
        assert!(client.estop_status().unwrap().active);

        // `run_repl_io` deterministically preserves structured `CoreError` hint & details in
        // JSON output regardless of host terminal environment (human or agent).
        let tmp2 = tempfile::tempdir().unwrap();
        let client2 =
            Arc::new(PhoneClient::mock(true, false).with_runtime_dir(tmp2.path().to_path_buf()));
        let mut out = Vec::new();
        run_repl_io(
            client2,
            &b"estop trigger --dangerously-allow-agent-stop\nquit\n"[..],
            &mut out,
        )
        .await
        .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("\"AGENT_STOP_CONFIRMATION_REQUIRED\""));
        assert!(rendered.contains("\"hint\""));
        assert!(rendered.contains("agent-iphone lock release"));
    }

    #[test]
    fn repl_act_parses_shorthand_tap_and_type() {
        let tap_xy = parse_repl_action("tap 120 340").unwrap();
        assert_eq!(tap_xy.action.as_deref(), Some("tap"));
        assert_eq!(tap_xy.x, Some(120.0));
        assert_eq!(tap_xy.y, Some(340.0));

        let tap_ref = parse_repl_action("tap @e5").unwrap();
        assert_eq!(tap_ref.element_ref.as_deref(), Some("@e5"));

        let tap_lbl = parse_repl_action("tap General").unwrap();
        assert_eq!(tap_lbl.label.as_deref(), Some("General"));

        let typed = parse_repl_action("type hello world").unwrap();
        assert_eq!(typed.action.as_deref(), Some("type_text"));
        assert_eq!(typed.text.as_deref(), Some("hello world"));

        let swiped = parse_repl_action("swipe up").unwrap();
        assert_eq!(swiped.action.as_deref(), Some("swipe"));
        assert_eq!(swiped.direction.as_deref(), Some("up"));
    }
}
