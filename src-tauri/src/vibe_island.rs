use std::{
    collections::HashMap,
    env,
    fs::{create_dir_all, read_to_string, rename, OpenOptions},
    io::Write as StdWrite,
    path::PathBuf,
    process::Stdio,
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::{json, Map, Value};
use sinew_app::AgentEvent;
use tauri::{AppHandle, Manager};
use tokio::{io::AsyncWriteExt, process::Command, time};

const BRIDGE_RELATIVE_PATH: &str = ".vibe-island/bin/vibe-island-bridge";
const BRIDGE_SOURCE: &str = "claude";
const BRIDGE_TIMEOUT: Duration = Duration::from_secs(2);
const BRIDGE_INTERACTIVE_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const SINEW_QUESTION_TOOL_NAME: &str = "question";
const CLAUDE_QUESTION_TOOL_NAME: &str = "AskUserQuestion";

static TOOL_NAMES: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
static TRANSCRIPT_WRITE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

pub(super) fn emit_agent_event_to_vibe_island(
    app: &AppHandle,
    workspace_id: &str,
    conversation_id: &str,
    event: &AgentEvent,
) {
    if bridge_path().is_none() {
        return;
    }

    for payload in payloads_for_event(workspace_id, conversation_id, event) {
        if is_permission_question_payload(&payload) {
            spawn_question_bridge(app.clone(), conversation_id.to_string(), payload);
        } else {
            spawn_bridge(payload);
        }
    }
}

pub(super) fn emit_user_prompt_to_vibe_island(
    workspace_id: &str,
    conversation_id: &str,
    prompt: &str,
) {
    if bridge_path().is_none() {
        return;
    }

    let payload = base_payload(workspace_id, conversation_id, "UserPromptSubmit")
        .with("prompt", json!(prompt));
    spawn_bridge(payload);
}

fn payloads_for_event(
    workspace_id: &str,
    conversation_id: &str,
    event: &AgentEvent,
) -> Vec<Map<String, Value>> {
    match event {
        AgentEvent::TurnStarted => {
            vec![base_payload(workspace_id, conversation_id, "SessionStart")]
        }
        AgentEvent::ToolStarted { id, name } => {
            remember_tool_name(conversation_id, id, name);
            Vec::new()
        }
        AgentEvent::ToolReady {
            id, args_pretty, ..
        } => {
            let tool_name = remembered_tool_name(conversation_id, id).unwrap_or_else(|| id.clone());
            let raw_tool_input = parse_json_or_string(args_pretty);
            let bridge_tool_name = tool_name_for_bridge(&tool_name);
            let bridge_tool_input = tool_input_for_bridge(&tool_name, &raw_tool_input);
            if is_question_tool(&tool_name) {
                return vec![tool_payload(
                    base_payload(workspace_id, conversation_id, "PermissionRequest")
                        .with("permission_mode", json!("default"))
                        .with("tool_use_id", json!(id))
                        .with("tool_name", json!(CLAUDE_QUESTION_TOOL_NAME))
                        .with("tool_input", bridge_tool_input)
                        .with("permission_suggestions", json!([])),
                    &tool_name,
                    &raw_tool_input,
                    CLAUDE_QUESTION_TOOL_NAME,
                )];
            }

            vec![tool_payload(
                base_payload(workspace_id, conversation_id, "PreToolUse")
                    .with("permission_mode", json!("default"))
                    .with("tool_use_id", json!(id))
                    .with("tool_name", json!(bridge_tool_name))
                    .with("tool_input", bridge_tool_input),
                &tool_name,
                &raw_tool_input,
                bridge_tool_name,
            )]
        }
        AgentEvent::ToolFinished {
            id,
            output,
            is_error,
            ..
        } => {
            let tool_name = forget_tool_name(conversation_id, id).unwrap_or_else(|| id.clone());
            let bridge_tool_name = tool_name_for_bridge(&tool_name);
            vec![tool_payload(
                base_payload(workspace_id, conversation_id, "PostToolUse")
                    .with("tool_use_id", json!(id))
                    .with("tool_name", json!(bridge_tool_name))
                    .with("tool_response", json!(truncate_for_bridge(output)))
                    .with("is_error", json!(is_error)),
                &tool_name,
                &Value::Null,
                bridge_tool_name,
            )]
        }
        AgentEvent::Interrupted => {
            vec![base_payload(workspace_id, conversation_id, "StopFailure")
                .with("reason", json!("interrupted"))]
        }
        AgentEvent::Error { message } => {
            vec![base_payload(workspace_id, conversation_id, "StopFailure")
                .with("reason", json!(truncate_for_bridge(message)))]
        }
        AgentEvent::TurnFinished { .. } => {
            vec![base_payload(workspace_id, conversation_id, "Stop")
                .with("stop_hook_active", json!(true))]
        }
        AgentEvent::SubAgentEvent {
            id,
            agent_name,
            team_name,
            model,
            initial_message,
            event,
            ..
        } => {
            let sub_conversation_id = format!("{conversation_id}:{id}");
            let mut payloads = payloads_for_event(workspace_id, &sub_conversation_id, event);
            for payload in &mut payloads {
                payload.insert("parent_session_id".into(), session_id(conversation_id));
                payload.insert("agent_name".into(), json!(agent_name));
                payload.insert("model".into(), json!(model.name));
                if let Some(team_name) = team_name {
                    payload.insert("team_name".into(), json!(team_name));
                }
                if let Some(initial_message) = initial_message {
                    payload.insert("prompt".into(), json!(initial_message));
                }
                payload.insert("title".into(), json!(format!("Sinew · {agent_name}")));
                payload.insert("customTitle".into(), json!(format!("Sinew · {agent_name}")));
            }
            payloads
        }
        _ => Vec::new(),
    }
}

fn base_payload(
    workspace_id: &str,
    conversation_id: &str,
    hook_event_name: &str,
) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("hook_event_name".into(), json!(hook_event_name));
    payload.insert("session_id".into(), session_id(conversation_id));
    payload.insert("cwd".into(), json!(workspace_id));
    if let Some(path) = transcript_path(conversation_id) {
        payload.insert("transcript_path".into(), json!(path.display().to_string()));
    }
    payload.insert("title".into(), json!("Sinew"));
    payload.insert("customTitle".into(), json!("Sinew"));
    payload.insert("sinew".into(), json!(true));
    payload
}

fn session_id(conversation_id: &str) -> Value {
    json!(format!("sinew:{conversation_id}"))
}

trait PayloadExt {
    fn with(self, key: &str, value: Value) -> Self;
}

impl PayloadExt for Map<String, Value> {
    fn with(mut self, key: &str, value: Value) -> Self {
        self.insert(key.into(), value);
        self
    }
}

fn spawn_bridge(payload: Map<String, Value>) {
    let Some(bridge) = bridge_path() else {
        return;
    };

    tauri::async_runtime::spawn(async move {
        let _ = time::timeout(BRIDGE_TIMEOUT, call_bridge(bridge, payload)).await;
    });
}

fn spawn_question_bridge(app: AppHandle, conversation_id: String, payload: Map<String, Value>) {
    let Some(bridge) = bridge_path() else {
        return;
    };
    let Some(tool_call_id) = payload
        .get("tool_use_id")
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        spawn_bridge(payload);
        return;
    };
    let tool_input = payload.get("tool_input").cloned().unwrap_or(Value::Null);

    tauri::async_runtime::spawn(async move {
        let output = time::timeout(
            BRIDGE_INTERACTIVE_TIMEOUT,
            call_bridge_capture(bridge, payload),
        )
        .await;
        let Ok(Ok(Some(response))) = output else {
            return;
        };
        apply_question_bridge_response(app, conversation_id, tool_call_id, tool_input, response)
            .await;
    });
}

async fn call_bridge(bridge: PathBuf, payload: Map<String, Value>) -> std::io::Result<()> {
    append_transcript_payload(&payload);
    let input = match serde_json::to_vec(&payload) {
        Ok(input) => input,
        Err(_) => return Ok(()),
    };

    let mut child = Command::new(bridge)
        .arg("--source")
        .arg(BRIDGE_SOURCE)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&input).await?;
    }

    let _ = child.wait().await?;
    Ok(())
}

async fn call_bridge_capture(
    bridge: PathBuf,
    payload: Map<String, Value>,
) -> std::io::Result<Option<Value>> {
    append_transcript_payload(&payload);
    let input = match serde_json::to_vec(&payload) {
        Ok(input) => input,
        Err(_) => return Ok(None),
    };

    let mut child = Command::new(bridge)
        .arg("--source")
        .arg(BRIDGE_SOURCE)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&input).await?;
    }

    let output = child.wait_with_output().await?;
    Ok(parse_bridge_stdout(&output.stdout))
}

fn parse_bridge_stdout(output: &[u8]) -> Option<Value> {
    let text = String::from_utf8_lossy(output);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str(trimmed).ok().or_else(|| {
        let start = trimmed.find('{')?;
        let end = trimmed.rfind('}')?;
        (end > start)
            .then(|| &trimmed[start..=end])
            .and_then(|json| serde_json::from_str(json).ok())
    })
}

async fn apply_question_bridge_response(
    app: AppHandle,
    conversation_id: String,
    tool_call_id: String,
    tool_input: Value,
    response: Value,
) {
    let Some(active_turns) = app
        .try_state::<crate::DesktopState>()
        .map(|state| state.active_turns.clone())
    else {
        return;
    };
    let cancel = active_turns.lock().await.get(&conversation_id).cloned();
    let Some(cancel) = cancel else {
        return;
    };

    if bridge_response_denies(&response) {
        let _ = cancel.reject_question(&tool_call_id);
        return;
    }

    let Some(answers) = question_answers_from_bridge_response(&tool_input, &response) else {
        return;
    };
    if answers.iter().all(|answer| answer.is_empty()) {
        return;
    }

    let _ = cancel.answer_question(&tool_call_id, answers, false);
}

fn bridge_path() -> Option<PathBuf> {
    let home = env::var_os("HOME")?;
    let path = PathBuf::from(home).join(BRIDGE_RELATIVE_PATH);
    path.is_file().then_some(path)
}

fn transcript_path(conversation_id: &str) -> Option<PathBuf> {
    let home = env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".vibe-island")
            .join("sinew-transcripts")
            .join(format!("{}.jsonl", safe_transcript_name(conversation_id))),
    )
}

fn safe_transcript_name(conversation_id: &str) -> String {
    let mut output = String::new();
    for ch in conversation_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            output.push(ch);
        } else {
            output.push('_');
        }
    }
    if output.is_empty() {
        "conversation".to_string()
    } else {
        output
    }
}

fn append_transcript_payload(payload: &Map<String, Value>) {
    let Some(path) = payload.get("transcript_path").and_then(Value::as_str) else {
        return;
    };
    let path = PathBuf::from(path);

    let mut entry = Map::new();
    entry.insert("timestamp_ms".into(), json!(now_ms()));
    entry.insert("type".into(), json!("hook"));
    if let Some(hook) = payload.get("hook_event_name").cloned() {
        entry.insert("hook_event_name".into(), hook);
    }
    entry.insert("payload".into(), Value::Object(payload.clone()));
    let Ok(mut line) = serde_json::to_vec(&Value::Object(entry)) else {
        return;
    };
    line.push(b'\n');

    let lock = TRANSCRIPT_WRITE_LOCK.get_or_init(Default::default);
    let Ok(_guard) = lock.lock() else {
        return;
    };
    quarantine_invalid_transcript(&path);
    if let Some(parent) = path.parent() {
        let _ = create_dir_all(parent);
    }
    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
        return;
    };
    let _ = file.write_all(&line);
}

fn quarantine_invalid_transcript(path: &PathBuf) {
    if !path.is_file() {
        return;
    }
    let Ok(content) = read_to_string(path) else {
        return;
    };
    if content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .all(|line| serde_json::from_str::<Value>(line).is_ok())
    {
        return;
    }

    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let archived = path.with_file_name(format!("{file_name}.corrupt-{}", now_ms()));
    let _ = rename(path, archived);
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or_default()
}

fn tool_key(conversation_id: &str, tool_id: &str) -> String {
    format!("{conversation_id}:{tool_id}")
}

fn remember_tool_name(conversation_id: &str, tool_id: &str, name: &str) {
    let tools = TOOL_NAMES.get_or_init(Default::default);
    if let Ok(mut tools) = tools.lock() {
        tools.insert(tool_key(conversation_id, tool_id), name.to_string());
    }
}

fn remembered_tool_name(conversation_id: &str, tool_id: &str) -> Option<String> {
    TOOL_NAMES
        .get_or_init(Default::default)
        .lock()
        .ok()?
        .get(&tool_key(conversation_id, tool_id))
        .cloned()
}

fn forget_tool_name(conversation_id: &str, tool_id: &str) -> Option<String> {
    TOOL_NAMES
        .get_or_init(Default::default)
        .lock()
        .ok()?
        .remove(&tool_key(conversation_id, tool_id))
}

fn parse_json_or_string(input: &str) -> Value {
    serde_json::from_str(input).unwrap_or_else(|_| json!(input))
}

fn truncate_for_bridge(input: &str) -> String {
    const MAX_CHARS: usize = 8_000;
    let mut output = String::new();
    for (index, ch) in input.chars().enumerate() {
        if index >= MAX_CHARS {
            output.push_str("…");
            break;
        }
        output.push(ch);
    }
    output
}

fn tool_payload(
    mut payload: Map<String, Value>,
    sinew_tool_name: &str,
    raw_tool_input: &Value,
    bridge_tool_name: &str,
) -> Map<String, Value> {
    if sinew_tool_name != bridge_tool_name {
        payload.insert("sinew_tool_name".into(), json!(sinew_tool_name));
        if !raw_tool_input.is_null() {
            payload.insert("sinew_tool_input".into(), raw_tool_input.clone());
        }
    }
    payload
}

fn is_question_tool(name: &str) -> bool {
    name == SINEW_QUESTION_TOOL_NAME || name == "Question"
}

fn tool_name_for_bridge<'a>(tool_name: &'a str) -> &'a str {
    if is_question_tool(tool_name) {
        CLAUDE_QUESTION_TOOL_NAME
    } else {
        tool_name
    }
}

fn tool_input_for_bridge(tool_name: &str, raw_tool_input: &Value) -> Value {
    if is_question_tool(tool_name) {
        claude_question_input(raw_tool_input).unwrap_or_else(|| raw_tool_input.clone())
    } else {
        raw_tool_input.clone()
    }
}

fn is_permission_question_payload(payload: &Map<String, Value>) -> bool {
    payload
        .get("hook_event_name")
        .and_then(Value::as_str)
        .is_some_and(|name| name == "PermissionRequest")
        && payload
            .get("tool_name")
            .and_then(Value::as_str)
            .is_some_and(|name| name == CLAUDE_QUESTION_TOOL_NAME)
}

fn claude_question_input(input: &Value) -> Option<Value> {
    let record = input.as_object()?;
    let questions = if let Some(items) = record.get("questions").and_then(Value::as_array) {
        items
            .iter()
            .filter_map(claude_question_from_value)
            .collect::<Vec<_>>()
    } else {
        claude_question_from_value(input)
            .into_iter()
            .collect::<Vec<_>>()
    };
    if questions.is_empty() {
        return None;
    }
    Some(json!({ "questions": questions }))
}

fn claude_question_from_value(value: &Value) -> Option<Value> {
    let record = value.as_object()?;
    let question = string_field(record, &["question", "prompt", "title"])?;
    let multiple = question_allows_multiple(record);
    let options = record
        .get("options")
        .or_else(|| record.get("choices"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(claude_question_option_from_value)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let mut output = Map::new();
    output.insert("question".into(), json!(question.clone()));
    output.insert(
        "header".into(),
        json!(string_field(record, &["header", "title"]).unwrap_or_else(|| question.clone())),
    );
    output.insert("options".into(), Value::Array(options));
    output.insert("multiSelect".into(), json!(multiple));
    output.insert(
        "type".into(),
        json!(if multiple {
            "multiple_choice"
        } else {
            "single_choice"
        }),
    );
    Some(Value::Object(output))
}

fn claude_question_option_from_value(value: &Value) -> Option<Value> {
    let mut output = Map::new();
    if let Some(label) = scalar_to_string(value) {
        output.insert("label".into(), json!(label));
        return Some(Value::Object(output));
    }

    let record = value.as_object()?;
    let label = string_field(record, &["label", "text", "value", "id"])?;
    output.insert("label".into(), json!(label));
    if let Some(description) = string_field(record, &["description", "desc", "detail"]) {
        output.insert("description".into(), json!(description));
    }
    Some(Value::Object(output))
}

fn question_allows_multiple(record: &Map<String, Value>) -> bool {
    let raw = string_field(record, &["type", "mode", "kind"])
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('-', "_")
        .replace(' ', "_");
    raw == "multiple"
        || raw == "multiple_choice"
        || raw == "multi_select"
        || record
            .get("multiple")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || record
            .get("allowMultiple")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || record
            .get("multiSelect")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

fn bridge_response_denies(response: &Value) -> bool {
    [
        "/hookSpecificOutput/decision/behavior",
        "/hookSpecificOutput/permissionDecision",
        "/permissionDecision",
        "/decision/behavior",
    ]
    .iter()
    .filter_map(|pointer| response.pointer(pointer).and_then(Value::as_str))
    .any(|value| {
        matches!(
            value.to_ascii_lowercase().as_str(),
            "deny" | "denied" | "reject" | "rejected" | "cancel" | "cancelled"
        )
    })
}

fn question_answers_from_bridge_response(
    question_input: &Value,
    response: &Value,
) -> Option<Vec<Vec<String>>> {
    let updated_input = updated_input_from_bridge_response(response);
    let answers = updated_input
        .and_then(|value| value.get("answers"))
        .or_else(|| response.get("answers"))?;
    answers_from_value(question_input, answers)
}

fn updated_input_from_bridge_response(response: &Value) -> Option<&Value> {
    response
        .pointer("/hookSpecificOutput/decision/updatedInput")
        .or_else(|| response.pointer("/hookSpecificOutput/updatedInput"))
        .or_else(|| response.get("updatedInput"))
        .or_else(|| response.get("updated_input"))
}

fn answers_from_value(question_input: &Value, answers: &Value) -> Option<Vec<Vec<String>>> {
    let questions = question_texts(question_input);
    match answers {
        Value::Object(map) => {
            if questions.is_empty() {
                let output = map
                    .values()
                    .map(answer_items_from_value)
                    .collect::<Vec<_>>();
                return (!output.is_empty()).then_some(output);
            }
            let single_fallback = (questions.len() == 1 && map.len() == 1)
                .then(|| map.values().next())
                .flatten();
            Some(
                questions
                    .iter()
                    .enumerate()
                    .map(|(index, question)| {
                        map.get(question)
                            .or_else(|| map.get(&index.to_string()))
                            .or_else(|| map.get(&(index + 1).to_string()))
                            .or(single_fallback)
                            .map(answer_items_from_value)
                            .unwrap_or_default()
                    })
                    .collect(),
            )
        }
        Value::Array(items) => {
            if questions.len() <= 1 && !items.iter().any(Value::is_array) {
                return Some(vec![answer_items_from_value(answers)]);
            }
            Some(items.iter().map(answer_items_from_value).collect())
        }
        _ => (!questions.is_empty()).then(|| vec![answer_items_from_value(answers)]),
    }
}

fn answer_items_from_value(value: &Value) -> Vec<String> {
    match value {
        Value::Array(items) => items
            .iter()
            .flat_map(answer_items_from_value)
            .collect::<Vec<_>>(),
        Value::Object(record) => string_field(record, &["label", "text", "value", "id"])
            .into_iter()
            .collect(),
        _ => scalar_to_string(value).into_iter().collect(),
    }
}

fn question_texts(input: &Value) -> Vec<String> {
    if let Some(items) = input.get("questions").and_then(Value::as_array) {
        return items
            .iter()
            .filter_map(|item| item.as_object())
            .filter_map(|record| string_field(record, &["question", "prompt", "title"]))
            .collect();
    }
    input
        .as_object()
        .and_then(|record| string_field(record, &["question", "prompt", "title"]))
        .into_iter()
        .collect()
}

fn string_field(record: &Map<String, Value>, fields: &[&str]) -> Option<String> {
    fields
        .iter()
        .find_map(|field| record.get(*field).and_then(scalar_to_string))
}

fn scalar_to_string(value: &Value) -> Option<String> {
    let value = match value {
        Value::String(value) => value.trim().to_string(),
        Value::Number(value) => value.to_string(),
        Value::Bool(value) => value.to_string(),
        _ => return None,
    };
    (!value.is_empty()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinew_question_is_adapted_to_claude_ask_user_question_input() {
        let input = json!({
            "questions": [
                {
                    "question": "Choisir une plateforme ?",
                    "type": "single_choice",
                    "options": [
                        { "id": "mac", "label": "macOS", "description": "Desktop" },
                        { "id": "web", "label": "Web" }
                    ]
                },
                {
                    "question": "Quelles priorités ?",
                    "type": "multiple_choice",
                    "options": ["Performance", "Design"]
                }
            ]
        });

        let output = tool_input_for_bridge(SINEW_QUESTION_TOOL_NAME, &input);
        let questions = output
            .get("questions")
            .and_then(Value::as_array)
            .expect("questions should be present");

        assert_eq!(
            tool_name_for_bridge(SINEW_QUESTION_TOOL_NAME),
            CLAUDE_QUESTION_TOOL_NAME
        );
        assert_eq!(questions.len(), 2);
        assert_eq!(
            questions[0].get("question"),
            Some(&json!("Choisir une plateforme ?"))
        );
        assert_eq!(questions[0].get("multiSelect"), Some(&json!(false)));
        assert_eq!(
            questions[0].get("header"),
            Some(&json!("Choisir une plateforme ?"))
        );
        assert_eq!(
            questions[0].pointer("/options/0/label"),
            Some(&json!("macOS"))
        );
        assert_eq!(
            questions[0].pointer("/options/0/description"),
            Some(&json!("Desktop"))
        );
        assert_eq!(questions[1].get("multiSelect"), Some(&json!(true)));
        assert_eq!(
            questions[1].pointer("/options/1/label"),
            Some(&json!("Design"))
        );
    }

    #[test]
    fn bridge_permission_response_maps_back_to_sinew_answers() {
        let input = json!({
            "questions": [
                { "question": "Plateforme ?", "options": [{ "label": "macOS" }] },
                { "question": "Priorités ?", "options": [{ "label": "Design" }] }
            ]
        });
        let response = json!({
            "hookSpecificOutput": {
                "hookEventName": "PermissionRequest",
                "decision": {
                    "behavior": "allow",
                    "updatedInput": {
                        "answers": {
                            "Plateforme ?": "macOS",
                            "Priorités ?": ["Design", "Performance"]
                        }
                    }
                }
            }
        });

        let answers = question_answers_from_bridge_response(&input, &response)
            .expect("answers should be parsed");

        assert_eq!(
            answers,
            vec![
                vec!["macOS".to_string()],
                vec!["Design".to_string(), "Performance".to_string()],
            ],
        );
        assert!(!bridge_response_denies(&response));
    }

    #[test]
    fn base_payload_includes_stable_safe_transcript_path() {
        let payload = base_payload(
            "/tmp/workspace",
            "conversation:with/slashes",
            "SessionStart",
        );
        let transcript_path = payload
            .get("transcript_path")
            .and_then(Value::as_str)
            .expect("transcript path should be present");

        assert!(transcript_path.ends_with("conversation_with_slashes.jsonl"));
        assert_eq!(
            payload.get("session_id"),
            Some(&json!("sinew:conversation:with/slashes"))
        );
    }
}
