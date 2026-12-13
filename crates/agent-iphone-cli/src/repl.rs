//! Interactive REPL shell (`agent-iphone repl`) for rapid device inspection and control.

use std::sync::Arc;

use agent_iphone_core::{ObserveOptions, PhoneAction, PhoneClient};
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
                    Err(err) => serde_json::json!({ "ok": false, "error": err.to_string() })
                        .to_string(),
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
    execute_repl_command_with_tty(
        client,
        cmd,
        rest,
        agent_iphone_core::has_controlling_tty(),
    )
    .await
}

async fn execute_repl_command_with_tty(
    client: &PhoneClient,
    cmd: &str,
    rest: &str,
    has_tty: bool,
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
            if rest.is_empty() {
                anyhow::bail!("Usage: act <verb|json>");
            }
            let action: PhoneAction = if rest.starts_with('{') {
                serde_json::from_str(rest)?
            } else {
                PhoneAction {
                    action: Some(rest.to_string()),
                    ..Default::default()
                }
            };
            Ok(client.act(&action).await?)
        }
        "estop" => {
            let sub = if rest.is_empty() {
                "status"
            } else {
                rest.split_whitespace().next().unwrap_or("status")
            };
            let state = match sub.to_ascii_lowercase().as_str() {
                "trigger" | "set" | "on" => client.trigger_estop("repl estop")?,
                "clear" | "reset" | "off" => {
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
            let mut res = client.crashes(limit).await?;
            if let Some(proc_filter) = process {
                let needle = proc_filter.to_ascii_lowercase();
                if let Some(reports) = res.get_mut("reports").and_then(Value::as_array_mut) {
                    reports.retain(|r| {
                        let name = r
                            .get("process_name")
                            .or_else(|| r.get("name"))
                            .or_else(|| r.get("filename"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_ascii_lowercase();
                        name.contains(&needle)
                    });
                    let count = reports.len();
                    if let Some(obj) = res.as_object_mut() {
                        obj.insert("count".into(), serde_json::json!(count));
                    }
                }
            }
            if let Some(obj) = res.as_object_mut() {
                obj.insert("process_filter".into(), serde_json::json!(process));
            }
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
            !out["reports"]
                .as_array()
                .expect("reports array")
                .is_empty(),
            "REPL must return the client's reports, not a hardcoded empty list"
        );
    }

    #[tokio::test]
    async fn repl_estop_clear_requires_controlling_tty() {
        let tmp = tempfile::tempdir().unwrap();
        let client = PhoneClient::mock(true, false).with_runtime_dir(tmp.path().to_path_buf());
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
}
