//! Logging infrastructure for jcode
//!
//! Logs to ~/.jcode/logs/ with automatic rotation
//!
//! Supports thread-local context for server, session, provider, and model info.

pub mod watchdog;

use chrono::Local;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

static LOGGER: Mutex<Option<Logger>> = Mutex::new(None);
static CLEANUP_STARTED: AtomicBool = AtomicBool::new(false);
static TASK_LOG_CONTEXTS: OnceLock<Mutex<HashMap<String, LogContext>>> = OnceLock::new();
static RATE_LIMITS: OnceLock<Mutex<HashMap<String, RateLimitState>>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
    Debug,
    Auth,
    Tool,
    Crash,
}

impl LogLevel {
    fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
            Self::Debug => "DEBUG",
            Self::Auth => "AUTH",
            Self::Tool => "TOOL",
            Self::Crash => "CRASH",
        }
    }

    fn is_enabled(self) -> bool {
        !matches!(self, Self::Debug) || std::env::var("JCODE_TRACE").is_ok()
    }

    /// Whether a line at this level must be flushed (and ack'd) by the writer
    /// thread before `write` returns. ERROR and CRASH usually precede a panic
    /// or abort that would discard anything still sitting in the buffer.
    fn needs_durable_flush(self) -> bool {
        matches!(self, Self::Error | Self::Crash)
    }
}

#[derive(Clone, Copy, Debug)]
struct RateLimitState {
    last_emit: Instant,
    suppressed: u64,
}

/// Thread-local logging context
#[derive(Default, Clone)]
pub struct LogContext {
    pub server: Option<String>,
    pub session: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
}

thread_local! {
    static LOG_CONTEXT: RefCell<LogContext> = RefCell::new(LogContext::default());
}

/// Update just the session in the current context
pub fn set_session(session: &str) {
    if with_task_context_mut(|ctx| {
        ctx.session = Some(session.to_string());
    }) {
        return;
    }

    LOG_CONTEXT.with(|c| {
        c.borrow_mut().session = Some(session.to_string());
    });
}

/// Update just the server in the current context
pub fn set_server(server: &str) {
    if with_task_context_mut(|ctx| {
        ctx.server = Some(server.to_string());
    }) {
        return;
    }

    LOG_CONTEXT.with(|c| {
        c.borrow_mut().server = Some(server.to_string());
    });
}

/// Update provider and model in the current context
pub fn set_provider_info(provider: &str, model: &str) {
    if with_task_context_mut(|ctx| {
        ctx.provider = Some(provider.to_string());
        ctx.model = Some(model.to_string());
    }) {
        return;
    }

    LOG_CONTEXT.with(|c| {
        let mut ctx = c.borrow_mut();
        ctx.provider = Some(provider.to_string());
        ctx.model = Some(model.to_string());
    });
}

/// Get the current context as a prefix string
fn context_prefix() -> String {
    if let Some(task_ctx) = task_context_snapshot() {
        return context_prefix_for(&task_ctx);
    }

    LOG_CONTEXT.with(|c| context_prefix_for(&c.borrow()))
}

fn current_task_id() -> Option<String> {
    tokio::task::try_id().map(|id| id.to_string())
}

fn with_task_context_mut(update: impl FnOnce(&mut LogContext)) -> bool {
    let Some(task_id) = current_task_id() else {
        return false;
    };

    let store = TASK_LOG_CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut contexts) = store.lock() {
        let ctx = contexts.entry(task_id).or_default();
        update(ctx);
        true
    } else {
        false
    }
}

fn task_context_snapshot() -> Option<LogContext> {
    let task_id = current_task_id()?;
    let store = TASK_LOG_CONTEXTS.get()?;
    let contexts = store.lock().ok()?;
    contexts.get(&task_id).cloned()
}

/// Snapshot the current logging context for diagnostics that need stable,
/// session-scoped in-memory keys in addition to the rendered log prefix.
pub fn current_context_snapshot() -> LogContext {
    task_context_snapshot().unwrap_or_else(|| LOG_CONTEXT.with(|c| c.borrow().clone()))
}

fn context_prefix_for(ctx: &LogContext) -> String {
    let mut parts = Vec::new();

    if let Some(ref server) = ctx.server {
        parts.push(format!("srv:{}", server));
    }
    if let Some(ref session) = ctx.session {
        // Truncate session name if too long
        let short = if session.len() > 20 {
            &session[..20]
        } else {
            session
        };
        parts.push(format!("ses:{}", short));
    }
    if let Some(ref provider) = ctx.provider {
        parts.push(format!("prv:{}", provider));
    }
    if let Some(ref model) = ctx.model {
        // Just use first part of model name
        let short = model.split('-').next().unwrap_or(model);
        parts.push(format!("mod:{}", short));
    }

    if parts.is_empty() {
        String::new()
    } else {
        format!("[{}] ", parts.join("|"))
    }
}

/// Commands sent to the dedicated writer thread.
enum LogCommand {
    /// Append one already-formatted line. `flush_ack` is set for levels that
    /// must be durable before the caller continues (ERROR/CRASH); the writer
    /// flushes and acknowledges so crash evidence cannot be lost to the
    /// buffer.
    Write {
        line: String,
        flush_ack: Option<mpsc::Sender<()>>,
    },
}

/// How long the writer thread may sit on buffered lines before flushing them
/// even when nothing new arrives.
const WRITER_FLUSH_INTERVAL: Duration = Duration::from_millis(200);
/// Batch size that triggers a flush regardless of the interval.
const WRITER_FLUSH_EVERY_LINES: usize = 32;
/// How long an ERROR/CRASH caller waits for its durability ack before giving
/// up (and falling back to stderr only). Guards against a wedged writer
/// blocking the whole process on the error path.
const ERROR_FLUSH_ACK_TIMEOUT: Duration = Duration::from_secs(2);

pub struct Logger {
    sender: mpsc::Sender<LogCommand>,
    writer: Option<JoinHandle<()>>,
}

fn log_dir() -> Option<PathBuf> {
    jcode_storage::logs_dir().ok()
}

impl Logger {
    fn new() -> Option<Self> {
        let log_dir = log_dir()?;
        jcode_storage::ensure_dir(&log_dir).ok()?;

        // Use date-based log file
        let date = Local::now().format("%Y-%m-%d");
        let path = log_dir.join(format!("jcode-{}.log", date));

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;

        let (sender, writer) = spawn_writer(file)?;
        Some(Self {
            sender,
            writer: Some(writer),
        })
    }

    #[cfg(test)]
    fn new_with_file(file: File) -> Self {
        let (sender, writer) = spawn_writer(file).expect("spawn jcode-log-writer");
        Self {
            sender,
            writer: Some(writer),
        }
    }

    fn write(&self, level: LogLevel, message: &str) {
        let timestamp = Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let ctx = context_prefix();
        let line = format!("[{}] [{}] {}{}\n", timestamp, level.as_str(), ctx, message);
        // Levels that need a durable flush must reach disk before we return:
        // they usually precede a panic or abort, which would discard anything
        // still sitting in the writer thread's buffer.
        if level.needs_durable_flush() {
            let (ack, acked) = mpsc::channel();
            match self
                .sender
                .send(LogCommand::Write {
                    line,
                    flush_ack: Some(ack),
                }) {
                Ok(()) => {
                    if acked.recv_timeout(ERROR_FLUSH_ACK_TIMEOUT).is_err() {
                        eprintln!("jcode logger flush ack timed out");
                    }
                }
                Err(_) => eprintln!("jcode logger writer thread is gone"),
            }
        } else if let Err(err) = self.sender.send(LogCommand::Write {
            line,
            flush_ack: None,
        }) {
            eprintln!("jcode logger send failed: {err}");
        }
    }

    /// Close the channel and wait for the writer thread to drain every queued
    /// line and flush. After this the logger is inert.
    fn flush_and_join(self) {
        let Logger { sender, writer } = self;
        drop(sender);
        if let Some(writer) = writer {
            let _ = writer.join();
        }
    }
}

/// Start the writer thread that owns the file. All log lines flow through its
/// channel, so callers (including the TUI render thread) never touch the file
/// or its lock; the send is the only synchronous work on their side.
fn spawn_writer(file: File) -> Option<(mpsc::Sender<LogCommand>, JoinHandle<()>)> {
    let (sender, receiver) = mpsc::channel::<LogCommand>();
    let writer = std::thread::Builder::new()
        .name("jcode-log-writer".to_string())
        .spawn(move || writer_loop(receiver, file))
        .ok()?;
    Some((sender, writer))
}

fn writer_loop(receiver: mpsc::Receiver<LogCommand>, file: File) {
    let mut writer = BufWriter::new(file);
    let mut unflushed_lines = 0usize;
    let mut last_flush = Instant::now();
    loop {
        let command = match receiver.recv_timeout(WRITER_FLUSH_INTERVAL) {
            Ok(command) => command,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Nothing arrived; flush whatever is buffered so pending lines
                // still become visible within WRITER_FLUSH_INTERVAL.
                flush_writer(&mut writer);
                unflushed_lines = 0;
                last_flush = Instant::now();
                continue;
            }
            // All senders dropped and the queue drained: flush the tail and
            // exit. recv_timeout only reports Disconnected on an empty queue,
            // so no queued line is skipped here.
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match command {
            LogCommand::Write { line, flush_ack } => {
                if let Err(err) = writer.write_all(line.as_bytes()) {
                    eprintln!("jcode logger write failed: {err}");
                }
                unflushed_lines += 1;
                if flush_ack.is_some()
                    || unflushed_lines >= WRITER_FLUSH_EVERY_LINES
                    || last_flush.elapsed() >= WRITER_FLUSH_INTERVAL
                {
                    flush_writer(&mut writer);
                    unflushed_lines = 0;
                    last_flush = Instant::now();
                }
                if let Some(ack) = flush_ack {
                    let _ = ack.send(());
                }
            }
        }
    }
    flush_writer(&mut writer);
}

fn flush_writer(writer: &mut BufWriter<File>) {
    if let Err(err) = writer.flush() {
        eprintln!("jcode logger flush failed: {err}");
    }
}

/// Initialize the logger (call once at startup)
pub fn init() {
    let mut guard = match LOGGER.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.is_none() {
        *guard = Logger::new();
    }
    drop(guard);

    // Prune stale daily log files once per process, off the startup path so
    // disk I/O never blocks launch. cleanup_old_logs is scoped to our own
    // `jcode-*.log` files, so it is safe to run unconditionally.
    // Detect silent hangs in long sessions: without this a freeze leaves the
    // log simply stopping, with no phase or thread-state evidence.
    watchdog::start();

    if !CLEANUP_STARTED.swap(true, Ordering::SeqCst) {
        std::thread::Builder::new()
            .name("jcode-log-cleanup".to_string())
            .spawn(cleanup_old_logs)
            .ok();
    }
}

/// Drain and flush every pending log line, then stop the writer thread.
///
/// Log lines are buffered by the writer thread and normally flushed within a
/// few hundred milliseconds, but that guarantee dies with the process. Call
/// this on exit paths that bypass `main` returning (signal handlers,
/// `std::process::exit`) so buffered INFO/WARN lines are not lost. ERROR and
/// CRASH lines are already flushed synchronously by [`Logger::write`] before
/// the logging call returns.
///
/// Two residual gaps, accepted deliberately:
///
/// - A panic (or `abort`) that unwinds without an ERROR/CRASH line still
///   discards whatever INFO/WARN lines are sitting in the buffer; only a
///   panic hook that calls this would close that, and panics already print
///   to stderr.
/// - This joins the writer thread, so callers inside async tasks (e.g. the
///   daemon's SIGTERM handler) block a worker thread for the duration of the
///   drain. At process exit that is fine — the runtime is about to die — but
///   do not call this on a hot path.
pub fn shutdown() {
    let mut guard = match LOGGER.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(logger) = guard.take() {
        logger.flush_and_join();
    }
}

/// Log an info message
#[expect(
    clippy::collapsible_if,
    reason = "Logger lock + optional logger branching is intentionally straightforward"
)]
pub fn info(message: &str) {
    if let Ok(mut guard) = LOGGER.lock() {
        if let Some(logger) = guard.as_mut() {
            logger.write(LogLevel::Info, message);
        }
    }
}

/// Log an error message
#[expect(
    clippy::collapsible_if,
    reason = "Logger lock + optional logger branching is intentionally straightforward"
)]
pub fn error(message: &str) {
    if let Ok(mut guard) = LOGGER.lock() {
        if let Some(logger) = guard.as_mut() {
            logger.write(LogLevel::Error, message);
        }
    }
}

/// Log a warning message
#[expect(
    clippy::collapsible_if,
    reason = "Logger lock + optional logger branching is intentionally straightforward"
)]
pub fn warn(message: &str) {
    if let Ok(mut guard) = LOGGER.lock() {
        if let Some(logger) = guard.as_mut() {
            logger.write(LogLevel::Warn, message);
        }
    }
}

/// Truncate a value for inclusion in a log line, appending an ellipsis marker
/// with the original length when cut. Char-boundary safe. Use this for
/// payload-bearing values (event debug dumps, request bodies) so a routine
/// warning cannot flood the log with a multi-kilobyte line.
pub fn truncate_for_log(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let truncated: String = value.chars().take(max_chars).collect();
    format!("{}… [{} chars total]", truncated, value.chars().count())
}

/// Log a debug message (only if JCODE_TRACE is set)
#[expect(
    clippy::collapsible_if,
    reason = "Debug logging keeps env gating and logger access explicit"
)]
pub fn debug(message: &str) {
    if std::env::var("JCODE_TRACE").is_ok() {
        if let Ok(mut guard) = LOGGER.lock() {
            if let Some(logger) = guard.as_mut() {
                logger.write(LogLevel::Debug, message);
            }
        }
    }
}

pub fn event_info<K, V, I>(event_name: &str, fields: I)
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    event(LogLevel::Info, event_name, fields);
}

pub fn event_warn<K, V, I>(event_name: &str, fields: I)
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    event(LogLevel::Warn, event_name, fields);
}

pub fn event_error<K, V, I>(event_name: &str, fields: I)
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    event(LogLevel::Error, event_name, fields);
}

pub fn event_debug<K, V, I>(event_name: &str, fields: I)
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    event(LogLevel::Debug, event_name, fields);
}

pub fn event<K, V, I>(level: LogLevel, event: &str, fields: I)
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    if !level.is_enabled() {
        return;
    }
    write_level(level, &format_structured_event(event, fields));
}

pub fn event_rate_limited<K, V, I>(
    level: LogLevel,
    rate_key: &str,
    min_interval: Duration,
    event: &str,
    fields: I,
) where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    if !level.is_enabled() {
        return;
    }

    let now = Instant::now();
    let store = RATE_LIMITS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut suppressed = 0;
    let should_emit = match store.lock() {
        Ok(mut guard) => match guard.get_mut(rate_key) {
            Some(state) if now.duration_since(state.last_emit) < min_interval => {
                state.suppressed = state.suppressed.saturating_add(1);
                false
            }
            Some(state) => {
                suppressed = state.suppressed;
                state.suppressed = 0;
                state.last_emit = now;
                true
            }
            None => {
                guard.insert(
                    rate_key.to_string(),
                    RateLimitState {
                        last_emit: now,
                        suppressed: 0,
                    },
                );
                true
            }
        },
        Err(_) => true,
    };

    if !should_emit {
        return;
    }

    let mut fields: Vec<(String, String)> = fields
        .into_iter()
        .map(|(key, value)| (key.as_ref().to_string(), value.to_string()))
        .collect();
    if suppressed > 0 {
        fields.push(("suppressed".to_string(), suppressed.to_string()));
    }
    write_level(level, &format_structured_event(event, fields));
}

fn write_level(level: LogLevel, message: &str) {
    if let Ok(mut guard) = LOGGER.lock()
        && let Some(logger) = guard.as_mut()
    {
        logger.write(level, message);
    }
}

fn format_structured_event<K, V, I>(event: &str, fields: I) -> String
where
    K: AsRef<str>,
    V: ToString,
    I: IntoIterator<Item = (K, V)>,
{
    let event = sanitize_log_value(event);
    let mut ordered = BTreeMap::new();
    for (key, value) in fields {
        let raw_key = key.as_ref();
        let key = sanitize_log_key(raw_key);
        let value = redact_auth_field(raw_key, &value.to_string());
        ordered.insert(key, value);
    }

    if structured_json_enabled() {
        let mut object = serde_json::Map::new();
        object.insert("event".to_string(), serde_json::Value::String(event));
        for (key, value) in ordered {
            object.insert(key, serde_json::Value::String(value));
        }
        return format!("EVENT_JSON {}", serde_json::Value::Object(object));
    }

    let mut parts = Vec::with_capacity(ordered.len() + 1);
    parts.push(format!("event={}", format_log_field_value(&event)));
    parts.extend(
        ordered
            .into_iter()
            .map(|(key, value)| format!("{}={}", key, format_log_field_value(&value))),
    );
    format!("EVENT {}", parts.join(" "))
}

fn structured_json_enabled() -> bool {
    matches!(
        std::env::var("JCODE_LOG_JSON").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn sanitize_log_key(key: &str) -> String {
    let sanitized: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "field".to_string()
    } else {
        truncate(&sanitized, 80)
    }
}

fn format_log_field_value(value: &str) -> String {
    if value.is_empty()
        || value
            .chars()
            .any(|c| c.is_whitespace() || c == '=' || c == '"' || c == '\'')
    {
        serde_json::to_string(value).unwrap_or_else(|_| "\"<unserializable>\"".to_string())
    } else {
        value.to_string()
    }
}

/// Log a structured auth event with conservative redaction.
///
/// Callers should pass only non-secret metadata. This function still redacts any
/// field whose key looks credential-like so accidental tokens/keys do not land in
/// logs.
pub fn auth_event(event: &str, provider: &str, fields: &[(&str, &str)]) {
    let mut parts = vec![
        format!("event={}", sanitize_log_value(event)),
        format!("provider={}", sanitize_log_value(provider)),
    ];
    for (key, value) in fields {
        parts.push(format!(
            "{}={}",
            sanitize_log_value(key),
            redact_auth_field(key, value)
        ));
    }
    let msg = format!("AUTH {}", parts.join(" "));
    if let Ok(mut guard) = LOGGER.lock()
        && let Some(logger) = guard.as_mut()
    {
        logger.write(LogLevel::Auth, &msg);
    }
}

/// Log a tool call
#[expect(
    clippy::collapsible_if,
    reason = "Logger lock + optional logger branching is intentionally straightforward"
)]
pub fn tool_call(name: &str, input: &str, output: &str) {
    let msg = format!(
        "TOOL[{}] input={} output={}",
        name,
        truncate(input, 200),
        truncate(output, 500)
    );
    if let Ok(mut guard) = LOGGER.lock() {
        if let Some(logger) = guard.as_mut() {
            logger.write(LogLevel::Tool, &msg);
        }
    }
}

/// Log a crash/panic for auto-debug
#[expect(
    clippy::collapsible_if,
    reason = "Logger lock + optional logger branching is intentionally straightforward"
)]
pub fn crash(error: &str, context: &str) {
    let msg = format!("CRASH: {} | Context: {}", error, context);
    if let Ok(mut guard) = LOGGER.lock() {
        if let Some(logger) = guard.as_mut() {
            logger.write(LogLevel::Crash, &msg);
        }
    }
}

/// Get the session ID from the current logging context (thread-local or task-local).
pub fn current_session() -> Option<String> {
    if let Some(ctx) = task_context_snapshot() {
        return ctx.session;
    }
    LOG_CONTEXT.with(|c| c.borrow().session.clone())
}

/// Get path to today's log file
pub fn log_path() -> Option<PathBuf> {
    let log_dir = log_dir()?;
    let date = Local::now().format("%Y-%m-%d");
    Some(log_dir.join(format!("jcode-{}.log", date)))
}

/// Remove daily `jcode-*.log` / `jcode-desktop-*.log` files older than 7 days.
///
/// Scoped deliberately to the date-stamped log files this logger produces. The
/// log directory also holds non-log data (e.g. `memory/`, `memory-events-*.jsonl`)
/// that must NOT be touched here, so we never blanket-delete by mtime.
pub fn cleanup_old_logs() {
    if let Some(log_dir) = log_dir() {
        cleanup_old_logs_in(&log_dir, Local::now());
    }
}

/// Core of [`cleanup_old_logs`], parameterized on the directory and "now" so it
/// can be unit-tested without touching the real log directory or process env.
fn cleanup_old_logs_in(log_dir: &std::path::Path, now: chrono::DateTime<Local>) {
    let Ok(entries) = fs::read_dir(log_dir) else {
        return;
    };
    let cutoff = now - chrono::Duration::days(7);
    for entry in entries.flatten() {
        // Only consider our own date-stamped log files.
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let is_jcode_log = (name.starts_with("jcode-") || name.starts_with("jcode-desktop-"))
            && name.ends_with(".log");
        if !is_jcode_log {
            continue;
        }

        if let Ok(metadata) = entry.metadata()
            && metadata.is_file()
            && let Ok(modified) = metadata.modified()
        {
            let modified: chrono::DateTime<Local> = modified.into();
            if modified < cutoff
                && let Err(err) = fs::remove_file(entry.path())
            {
                eprintln!("jcode logger cleanup failed: {err}");
            }
        }
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() > max_len {
        format!("{}...", jcode_core::util::truncate_str(s, max_len))
    } else {
        s.to_string()
    }
}

fn redact_auth_field(key: &str, value: &str) -> String {
    let key = key.to_ascii_lowercase();
    if key.contains("token")
        || key.contains("secret")
        || key.contains("key")
        || key.contains("credential")
        || key.contains("callback")
        || key.contains("authorization")
        || key.contains("auth_code")
        || key.contains("oauth_code")
        || key.contains("code_verifier")
        || key.contains("code_challenge")
    {
        return "<redacted>".to_string();
    }
    sanitize_log_value(value)
}

fn sanitize_log_value(value: &str) -> String {
    let value = value.replace(['\n', '\r', '\t'], " ");
    let value = redact_url_queries(&value);
    truncate(&value, 160)
}

fn redact_url_queries(value: &str) -> String {
    value
        .split(' ')
        .map(|word| {
            if (word.starts_with("http://") || word.starts_with("https://")) && word.contains('?') {
                let (base, _) = word.split_once('?').unwrap_or((word, ""));
                format!("{}?<redacted>", base)
            } else {
                word.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_log_redacts_secret_like_fields() {
        assert_eq!(redact_auth_field("api_key", "sk-secret"), "<redacted>");
        assert_eq!(
            redact_auth_field("callback_url", "https://example.com/?code=secret"),
            "<redacted>"
        );
    }

    #[test]
    fn auth_log_sanitizes_urls_and_control_characters() {
        assert_eq!(
            sanitize_log_value("failed\nhttps://login.example.com/cb?code=secret&state=abc"),
            "failed https://login.example.com/cb?<redacted>"
        );
    }

    #[test]
    fn structured_event_orders_and_redacts_fields() {
        let line = format_structured_event(
            "server_request",
            vec![
                ("z", "last"),
                ("api_key", "sk-secret"),
                ("a field", "hello world"),
            ],
        );
        assert_eq!(
            line,
            "EVENT event=server_request a_field=\"hello world\" api_key=<redacted> z=last"
        );
    }

    #[test]
    fn structured_event_redacts_url_queries() {
        let line = format_structured_event(
            "callback",
            vec![("url", "https://example.test/cb?code=secret&state=abc")],
        );
        assert_eq!(
            line,
            "EVENT event=callback url=https://example.test/cb?<redacted>"
        );
    }

    #[test]
    fn structured_event_keeps_non_secret_code_fields() {
        let line = format_structured_event("tool_done", vec![("exit_code", "127")]);
        assert_eq!(line, "EVENT event=tool_done exit_code=127");
    }

    #[test]
    fn diagnostic_field_names_are_not_redacted() {
        // The model-picker / login diagnostics intentionally avoid field names
        // that collide with the secret-redaction heuristic (which masks any
        // field whose name contains key/token/secret/credential/...). If any of
        // these regress, the uploaded logs we ask users for would show
        // `<redacted>` instead of the boolean/count/env-var-name we need.
        for name in [
            "env_var",
            "input_len",
            "optional",
            "anthropic_api",
            "openai_api",
            "azure_api",
            "copilot_cred",
            "session_provider",
            "routes_in",
            "by_provider",
            "requested_model",
            "route_provider",
        ] {
            assert_eq!(
                redact_auth_field(name, "value"),
                "value",
                "diagnostic field `{name}` should not be redacted",
            );
        }
    }

    #[test]
    fn cleanup_removes_only_old_jcode_logs() {
        use std::time::{Duration, SystemTime};

        let dir = std::env::temp_dir().join(format!(
            "jcode-log-cleanup-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp log dir");

        let old_mtime = SystemTime::now() - Duration::from_secs(60 * 60 * 24 * 30); // 30 days

        let write = |name: &str, age_old: bool| {
            let path = dir.join(name);
            let mut f = File::create(&path).expect("create file");
            f.write_all(b"x").ok();
            if age_old {
                f.set_modified(old_mtime).expect("set mtime");
            }
            path
        };

        // Old log files that SHOULD be deleted.
        let old_log = write("jcode-2000-01-01.log", true);
        let old_desktop = write("jcode-desktop-2000-01-01.log", true);
        // Recent log file that SHOULD survive.
        let new_log = write("jcode-2099-01-01.log", false);
        // Non-log data that SHOULD survive even though it is old.
        let old_memory = write("memory-events-2000-01-01.jsonl", true);
        let old_other = write("notes-2000-01-01.txt", true);
        // A subdirectory (e.g. `memory/`) must never be removed.
        let subdir = dir.join("memory");
        fs::create_dir_all(&subdir).expect("create subdir");

        cleanup_old_logs_in(&dir, Local::now());

        assert!(!old_log.exists(), "old jcode log should be deleted");
        assert!(!old_desktop.exists(), "old desktop log should be deleted");
        assert!(new_log.exists(), "recent jcode log must survive");
        assert!(old_memory.exists(), "memory-events jsonl must survive");
        assert!(old_other.exists(), "unrelated files must survive");
        assert!(subdir.is_dir(), "subdirectories must survive");

        fs::remove_dir_all(&dir).ok();
    }

    mod buffered_writer_tests {
        use super::*;
        use std::io::Read;
        use std::time::SystemTime;

        fn temp_log_file(tag: &str) -> (std::path::PathBuf, File) {
            let dir = std::env::temp_dir().join(format!(
                "jcode-log-writer-test-{}-{}-{}",
                tag,
                std::process::id(),
                SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            ));
            fs::create_dir_all(&dir).expect("create temp log dir");
            let path = dir.join("jcode-test.log");
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .expect("open temp log file");
            (path, file)
        }

        fn read_lines(path: &std::path::Path) -> Vec<String> {
            let mut contents = String::new();
            File::open(path)
                .expect("open log for reading")
                .read_to_string(&mut contents)
                .expect("read log");
            contents.lines().map(str::to_string).collect()
        }

        #[test]
        fn buffered_lines_appear_after_flush_and_join() {
            let (path, file) = temp_log_file("drain");
            let logger = Logger::new_with_file(file);
            for i in 0..64 {
                logger.write(LogLevel::Info, &format!("buffered line {i}"));
            }
            // More than WRITER_FLUSH_EVERY_LINES lines were queued without any
            // ERROR/CRASH flush; shutdown must drain every one of them.
            logger.flush_and_join();
            let lines = read_lines(&path);
            assert_eq!(lines.len(), 64, "all queued lines must be drained");
            assert!(lines[0].contains("[INFO] buffered line 0"));
            assert!(lines[63].contains("[INFO] buffered line 63"));
            fs::remove_dir_all(path.parent().expect("parent dir")).ok();
        }

        #[test]
        fn error_level_write_is_durable_before_returning() {
            let (path, file) = temp_log_file("error-durable");
            let logger = Logger::new_with_file(file);
            logger.write(LogLevel::Info, "buffered before the error");
            logger.write(LogLevel::Error, "boom");
            // Logger::write only returns for ERROR once the writer flushed, so
            // both the buffered INFO line and the error line are already on
            // disk here — no shutdown, no sleep.
            let lines = read_lines(&path);
            assert_eq!(lines.len(), 2);
            assert!(lines[0].contains("[INFO] buffered before the error"));
            assert!(lines[1].contains("[ERROR] boom"));
            logger.flush_and_join();
            fs::remove_dir_all(path.parent().expect("parent dir")).ok();
        }

        #[test]
        fn idle_writer_flushes_buffered_lines_within_interval() {
            let (path, file) = temp_log_file("idle-flush");
            let logger = Logger::new_with_file(file);
            logger.write(LogLevel::Info, "pending without an error");
            // No ack and no shutdown: the writer's recv_timeout must fire and
            // flush the buffered line on its own. 2.5x the interval leaves
            // generous margin for a loaded CI machine.
            std::thread::sleep(WRITER_FLUSH_INTERVAL + WRITER_FLUSH_INTERVAL / 2);
            let lines = read_lines(&path);
            assert_eq!(lines.len(), 1);
            assert!(lines[0].contains("[INFO] pending without an error"));
            logger.flush_and_join();
            fs::remove_dir_all(path.parent().expect("parent dir")).ok();
        }
    }
}
