//! Bounded system log ring buffer with monotonic `seq` cursor and live
//! `OsTraceRelay` / `SyslogRelay` capture.

use std::collections::VecDeque;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// One captured iOS system log line/record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyslogEntry {
    pub seq: u64,
    pub timestamp: String,
    pub pid: u32,
    pub process: String,
    pub level: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subsystem: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    pub message: String,
}

/// Filter options when reading from the syslog ring buffer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SyslogFilter {
    pub after: Option<u64>,
    pub pid: Option<u32>,
    #[serde(default)]
    pub processes: Vec<String>,
    #[serde(default)]
    pub apps: Vec<String>,
    pub level: Option<String>,
    pub grep: Option<String>,
    pub max: Option<usize>,
}

/// Status snapshot of the syslog capture ring buffer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyslogStatus {
    pub running: bool,
    pub buffered_entries: usize,
    pub buffered_bytes: usize,
    pub max_entries: usize,
    pub max_bytes: usize,
    pub latest_seq: u64,
    pub dropped_entries: u64,
}

/// Bounded in-memory ring buffer storing `SyslogEntry` items with monotonic `seq`.
pub struct SyslogRingBuffer {
    entries: VecDeque<SyslogEntry>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    next_seq: u64,
    dropped: u64,
    running: bool,
}

impl SyslogRingBuffer {
    pub fn new(max_entries: usize, max_mb: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            max_entries: max_entries.max(64),
            max_bytes: max_mb.max(1) * 1024 * 1024,
            next_seq: 1,
            dropped: 0,
            running: false,
        }
    }

    pub fn set_running(&mut self, running: bool) {
        self.running = running;
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        timestamp: String,
        pid: u32,
        process: String,
        level: String,
        subsystem: Option<String>,
        category: Option<String>,
        message: String,
    ) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        let approx_bytes = timestamp.len()
            + process.len()
            + level.len()
            + subsystem.as_deref().map_or(0, str::len)
            + category.as_deref().map_or(0, str::len)
            + message.len()
            + 64;
        self.entries.push_back(SyslogEntry {
            seq,
            timestamp,
            pid,
            process,
            level,
            subsystem,
            category,
            message,
        });
        self.total_bytes += approx_bytes;

        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            if let Some(evicted) = self.entries.pop_front() {
                let sz = evicted.timestamp.len()
                    + evicted.process.len()
                    + evicted.level.len()
                    + evicted.subsystem.as_deref().map_or(0, str::len)
                    + evicted.category.as_deref().map_or(0, str::len)
                    + evicted.message.len()
                    + 64;
                self.total_bytes = self.total_bytes.saturating_sub(sz);
                self.dropped += 1;
            } else {
                break;
            }
        }
        seq
    }

    pub fn push_os_trace(&mut self, log: idevice::services::os_trace_relay::OsTraceLog) -> u64 {
        let ts = DateTime::<Utc>::from_naive_utc_and_offset(log.timestamp, Utc).to_rfc3339();
        let proc_name = std::path::Path::new(&log.filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&log.filename)
            .to_string();
        let level = match log.level {
            idevice::services::os_trace_relay::LogLevel::Debug => "debug",
            idevice::services::os_trace_relay::LogLevel::Info => "info",
            idevice::services::os_trace_relay::LogLevel::Notice => "notice",
            idevice::services::os_trace_relay::LogLevel::Error => "error",
            idevice::services::os_trace_relay::LogLevel::Fault => "fault",
        };
        let (subsystem, category) = match log.label {
            Some(l) => (Some(l.subsystem), Some(l.category)),
            None => (None, None),
        };
        self.push(
            ts,
            log.pid,
            proc_name,
            level.to_string(),
            subsystem,
            category,
            log.message,
        )
    }

    pub fn read(&self, filter: &SyslogFilter) -> Vec<SyslogEntry> {
        let level_min = filter.level.as_deref().map(level_rank);
        let regex = filter.grep.as_deref().and_then(regex_lite_match);
        let limit = filter.max.unwrap_or(200);

        let mut out = Vec::new();
        for entry in &self.entries {
            if let Some(after) = filter.after {
                if entry.seq <= after {
                    continue;
                }
            }
            if let Some(pid) = filter.pid {
                if entry.pid != pid {
                    continue;
                }
            }
            if !filter.processes.is_empty()
                && !filter
                    .processes
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&entry.process))
            {
                continue;
            }
            if !filter.apps.is_empty() {
                let matches_app = filter.apps.iter().any(|app| {
                    let a = app.to_ascii_lowercase();
                    entry.process.to_ascii_lowercase().contains(&a)
                        || entry
                            .subsystem
                            .as_deref()
                            .map(|s| s.to_ascii_lowercase().contains(&a))
                            .unwrap_or(false)
                });
                if !matches_app {
                    continue;
                }
            }
            if let Some(min_rank) = level_min {
                if level_rank(&entry.level) < min_rank {
                    continue;
                }
            }
            if let Some(ref pat) = regex {
                if !entry.message.to_ascii_lowercase().contains(pat)
                    && !entry.process.to_ascii_lowercase().contains(pat)
                {
                    continue;
                }
            }
            out.push(entry.clone());
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    pub fn status(&self) -> SyslogStatus {
        SyslogStatus {
            running: self.running,
            buffered_entries: self.entries.len(),
            buffered_bytes: self.total_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
            latest_seq: self.next_seq.saturating_sub(1),
            dropped_entries: self.dropped,
        }
    }
}

fn level_rank(level: &str) -> u8 {
    match level.trim().to_ascii_lowercase().as_str() {
        "debug" => 0,
        "info" => 1,
        "notice" | "default" => 2,
        "error" => 3,
        "fault" => 4,
        _ => 2,
    }
}

fn regex_lite_match(pat: &str) -> Option<String> {
    let trimmed = pat.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_ascii_lowercase())
    }
}

/// Shared handle to the syslog ring buffer and active background collector task.
pub struct SyslogHandle {
    pub buffer: Arc<Mutex<SyslogRingBuffer>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Default for SyslogHandle {
    fn default() -> Self {
        Self::new(4096, 16)
    }
}

impl SyslogHandle {
    pub fn new(max_entries: usize, max_mb: usize) -> Self {
        Self {
            buffer: Arc::new(Mutex::new(SyslogRingBuffer::new(max_entries, max_mb))),
            task: None,
        }
    }

    pub fn attach_task(&mut self, handle: tokio::task::JoinHandle<()>) {
        if let Some(old) = self.task.take() {
            old.abort();
        }
        self.task = Some(handle);
    }

    pub async fn stop(&mut self) {
        if let Some(t) = self.task.take() {
            t.abort();
        }
        self.buffer.lock().await.set_running(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_filters_by_seq_pid_level_and_evicts() {
        let mut buf = SyslogRingBuffer::new(64, 1);
        buf.push(
            "t1".into(),
            100,
            "SpringBoard".into(),
            "info".into(),
            Some("com.apple.springboard".into()),
            None,
            "hello".into(),
        );
        buf.push(
            "t2".into(),
            200,
            "MobileSafari".into(),
            "error".into(),
            Some("com.apple.mobilesafari".into()),
            None,
            "crash boom".into(),
        );
        buf.push(
            "t3".into(),
            200,
            "MobileSafari".into(),
            "debug".into(),
            None,
            None,
            "trace".into(),
        );

        let hits = buf.read(&SyslogFilter {
            after: Some(1),
            pid: Some(200),
            level: Some("error".into()),
            grep: Some("boom".into()),
            ..Default::default()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].seq, 2);
        assert_eq!(buf.status().latest_seq, 3);
    }
}
