//! Dual-connection `PasteboardPool`, lossless multi-item binary/image/rich-text backup & restore,
//! local-only Universal Clipboard isolation, and iOS Smart Insert space trimming (`#5a` & `Section 2 #3`).
//!
//! On iOS 27+ `com.apple.coredevice.pasteboardservice`, sharing a single XPC/RSD stream
//! between concurrent `PULL` and `SET` requests can interleave `PULL_REPLY` and `SET_REPLY`
//! frames. [`PasteboardPool`] physically separates the read and write channels under
//! independent locks so read-back verification never races with clipboard writes.
//!
//! Every write stamps [`PasteboardSourceMetadata`] (`localOnly: true`, process-scoped `nonce`,
//! `"agent-iphone"`, monotonic `changeCount`) so `dtpasteboardd` never leaks temporary
//! Korean/Unicode paste strings to nearby Macs or iPads via Apple Universal Clipboard / Handoff.
//!
//! Additionally, iOS "Smart Insert and Delete" can inject a spurious leading or trailing
//! ASCII space when pasting via `Cmd+V`. [`strip_ios_smart_insert_space`] removes that
//! single injected boundary space without altering intentional whitespace.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use idevice::services::core_device::{
    DataInclusionPolicy, GENERAL_PASTEBOARD, PasteboardEntry, PasteboardItem, PasteboardPayload,
    PasteboardSnapshot,
};
use idevice::xpc::{Dictionary as XpcDictionary, XPCObject};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::error::{ProtocolError, ProtocolResult};

/// Default bounded timeout for post-write pasteboard read-back verification.
pub const DEFAULT_PASTEBOARD_READBACK_TIMEOUT: Duration = Duration::from_millis(1_500);

/// Default number of read-back verification attempts after writing to the pasteboard.
pub const DEFAULT_PASTEBOARD_VERIFY_ATTEMPTS: usize = 3;

/// Default delay between pasteboard read-back verification retries.
pub const DEFAULT_PASTEBOARD_RETRY_DELAY: Duration = Duration::from_millis(40);

/// Default maximum plain-text payload length accepted by `PasteboardPool::set_text` (1 MiB).
pub const DEFAULT_MAX_PASTEBOARD_BYTES: usize = 1024 * 1024;

/// Maximum aggregate byte budget for lossless multi-item pasteboard backups (16 MiB).
pub const MAX_PASTEBOARD_BACKUP_BYTES: usize = 16 * 1024 * 1024;

/// Canonical source pasteboard name stamped into `sourceMetadata` to keep writes local-only.
pub const AGENT_PASTEBOARD_SOURCE_NAME: &str = "agent-iphone";

const TEXT_UTIS: [&str; 3] = ["public.utf8-plain-text", "public.plain-text", "public.text"];

/// Role of a dedicated pasteboard connection inside [`PasteboardPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PasteboardChannelKind {
    Read,
    Write,
}

/// Operation kind tracked on a pasteboard channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PasteboardOpKind {
    Pull,
    Set,
}

/// Configuration for [`PasteboardPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardPoolConfig {
    pub readback_timeout: Duration,
    pub verify_attempts: usize,
    pub retry_delay: Duration,
    pub max_bytes: usize,
    pub max_backup_bytes: usize,
    pub trim_smart_insert_space: bool,
}

impl Default for PasteboardPoolConfig {
    fn default() -> Self {
        Self {
            readback_timeout: DEFAULT_PASTEBOARD_READBACK_TIMEOUT,
            verify_attempts: DEFAULT_PASTEBOARD_VERIFY_ATTEMPTS,
            retry_delay: DEFAULT_PASTEBOARD_RETRY_DELAY,
            max_bytes: DEFAULT_MAX_PASTEBOARD_BYTES,
            max_backup_bytes: MAX_PASTEBOARD_BACKUP_BYTES,
            trim_smart_insert_space: true,
        }
    }
}

/// Metadata stamped on every `dtpasteboardd` `SET` request so writes stay `localOnly: true`
/// and never propagate over Apple Universal Clipboard / Handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardSourceMetadata {
    /// Process-scoped UUID nonce identifying this agent-iphone writer instance.
    pub nonce: String,
    /// Source pasteboard label (`"agent-iphone"`).
    pub pasteboard_name: String,
    /// Monotonic local change counter.
    pub change_count: i64,
    /// When `true` (default), instructs `dtpasteboardd` to keep the item local-only.
    pub local_only: bool,
}

impl PasteboardSourceMetadata {
    /// Create a local-only metadata stamp for `"agent-iphone"`.
    pub fn local_only(nonce: impl Into<String>, change_count: i64) -> Self {
        Self {
            nonce: nonce.into(),
            pasteboard_name: AGENT_PASTEBOARD_SOURCE_NAME.to_owned(),
            change_count,
            local_only: true,
        }
    }

    /// Encode this metadata into the XPC dictionary accepted by `com.apple.coredevice.pasteboardservice`.
    pub fn to_xpc(&self) -> XPCObject {
        let mut d = XpcDictionary::new();
        d.insert("nonce".into(), XPCObject::String(self.nonce.clone()));
        d.insert(
            "pasteboardName".into(),
            XPCObject::String(self.pasteboard_name.clone()),
        );
        d.insert("changeCount".into(), XPCObject::Int64(self.change_count));
        d.insert("localOnly".into(), XPCObject::Bool(self.local_only));
        XPCObject::Dictionary(d)
    }
}

/// One writable pasteboard item preserving exact UTI priority order and binary/rich representations
/// (e.g. `public.png`, `public.jpeg`, `com.apple.uikit.image`, `public.html`, `public.rtf`,
/// `public.file-url`, `public.utf8-plain-text`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardWriteItem {
    /// Declared UTIs in exact priority order.
    pub types: Vec<String>,
    /// Per-UTI inline byte payloads in exact UTI order.
    pub data: Vec<(String, Vec<u8>)>,
}

impl PasteboardWriteItem {
    /// Build a standard UTF-8 plain-text pasteboard item carrying all three standard text UTIs.
    pub fn from_text(text: &str) -> Self {
        let bytes = text.as_bytes().to_vec();
        let types: Vec<String> = TEXT_UTIS.iter().map(|s| (*s).to_owned()).collect();
        let data = TEXT_UTIS
            .iter()
            .map(|uti| ((*uti).to_owned(), bytes.clone()))
            .collect();
        Self { types, data }
    }

    /// Build a binary image pasteboard item (`public.png` or `public.jpeg`).
    pub fn from_image(bytes: &[u8], uti: &str) -> Self {
        let normalized = uti.trim();
        let uti_name = if normalized.is_empty() {
            "public.png".to_owned()
        } else {
            normalized.to_owned()
        };
        Self {
            types: vec![uti_name.clone()],
            data: vec![(uti_name, bytes.to_vec())],
        }
    }

    /// Total inline bytes carried across all UTI representations of this item.
    pub fn total_bytes(&self) -> usize {
        self.data.iter().map(|(_, b)| b.len()).sum()
    }

    /// Best-effort UTF-8 text contained in this item, if any standard text UTI is present.
    pub fn text(&self) -> Option<String> {
        for uti in TEXT_UTIS {
            if let Some((_, bytes)) = self.data.iter().find(|(u, _)| u == uti) {
                if let Ok(s) = std::str::from_utf8(bytes) {
                    return Some(s.to_owned());
                }
            }
        }
        None
    }

    /// Encode this item into the XPC dictionary format expected by `dtpasteboardd` `SET`.
    pub fn to_xpc(&self) -> XPCObject {
        let mut data_dict = XpcDictionary::new();
        for (uti, bytes) in &self.data {
            let mut datum = XpcDictionary::new();
            datum.insert("data".into(), XPCObject::Data(bytes.clone()));
            data_dict.insert(uti.clone(), XPCObject::Dictionary(datum));
        }

        let types_arr = self
            .types
            .iter()
            .map(|t| XPCObject::String(t.clone()))
            .collect();

        let mut item = XpcDictionary::new();
        item.insert("types".into(), XPCObject::Array(types_arr));
        item.insert("data".into(), XPCObject::Dictionary(data_dict));
        XPCObject::Dictionary(item)
    }
}

/// Build a full `com.apple.coredevice.pasteboardservice` XPC `SET` message carrying multi-item
/// UTI payloads and local-only [`PasteboardSourceMetadata`].
pub fn build_set_pasteboard_xpc(
    pasteboard_name: &str,
    items: &[PasteboardWriteItem],
    metadata: &PasteboardSourceMetadata,
) -> XPCObject {
    let items_arr: Vec<XPCObject> = items.iter().map(PasteboardWriteItem::to_xpc).collect();
    let mut msg = XpcDictionary::new();
    msg.insert("command".into(), XPCObject::String("SET".into()));
    msg.insert(
        "pasteboardName".into(),
        XPCObject::String(pasteboard_name.to_owned()),
    );
    msg.insert("items".into(), XPCObject::Array(items_arr));
    msg.insert("sourceMetadata".into(), metadata.to_xpc());
    XPCObject::Dictionary(msg)
}

/// Lossless multi-item pasteboard backup captured prior to temporary clipboard typing.
///
/// Preserves binary images (`public.png`, `public.jpeg`, `com.apple.uikit.image`), rich text
/// (`public.html`, `public.rtf`), file URLs (`public.file-url`), and plain text in exact UTI order,
/// bounded by [`MAX_PASTEBOARD_BACKUP_BYTES`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardBackup {
    pub change_count: Option<i64>,
    pub text: Option<String>,
    pub items: Vec<PasteboardWriteItem>,
    pub had_non_restorable_promised_items: bool,
    pub truncated_by_size_limit: bool,
    pub total_bytes: usize,
}

impl PasteboardBackup {
    /// Pure helper extracting all inline items and UTIs from a [`PasteboardSnapshot`] in exact
    /// UTI priority order while enforcing a `max_bytes` aggregate byte cap.
    pub fn from_snapshot(snap: &PasteboardSnapshot, max_bytes: usize) -> Self {
        let mut items = Vec::new();
        let mut had_promised = false;
        let mut truncated = false;
        let mut used_bytes = 0usize;

        for src_item in &snap.items {
            let mut ordered_utis: Vec<String> = Vec::new();
            let mut seen: BTreeSet<String> = BTreeSet::new();

            // 1. Preserve declared `item.types` order first.
            for uti in &src_item.types {
                if seen.insert(uti.clone()) {
                    ordered_utis.push(uti.clone());
                }
            }
            // 2. Append any extra UTIs present in `item.data` not already listed in `types`.
            for entry in &src_item.data {
                if seen.insert(entry.uti.clone()) {
                    ordered_utis.push(entry.uti.clone());
                }
            }

            let mut out_types = Vec::new();
            let mut out_data = Vec::new();

            for uti in ordered_utis {
                let Some(entry) = src_item.data.iter().find(|e| e.uti == uti) else {
                    // Never silently skip advertised UTI types that lack inline payload bytes:
                    // mark as non-restorable so callers fail closed instead of losing items.
                    had_promised = true;
                    continue;
                };
                match &entry.payload {
                    PasteboardPayload::Inline(bytes) => {
                        if used_bytes.saturating_add(bytes.len()) <= max_bytes {
                            used_bytes = used_bytes.saturating_add(bytes.len());
                            out_types.push(uti.clone());
                            out_data.push((uti, bytes.clone()));
                        } else {
                            truncated = true;
                        }
                    }
                    PasteboardPayload::Promised { .. } | PasteboardPayload::Error(_) => {
                        had_promised = true;
                    }
                }
            }

            if !out_data.is_empty() {
                items.push(PasteboardWriteItem {
                    types: out_types,
                    data: out_data,
                });
            }
        }

        Self {
            change_count: snap.change_count,
            text: snap.text(),
            items,
            had_non_restorable_promised_items: had_promised,
            truncated_by_size_limit: truncated,
            total_bytes: used_bytes,
        }
    }

    /// True when the clipboard carried no restorable items and no non-empty text.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty() && self.text.as_deref().is_none_or(str::is_empty)
    }

    /// All UTIs preserved across all items in order.
    pub fn utis(&self) -> Vec<String> {
        let mut out = Vec::new();
        for item in &self.items {
            out.extend(item.types.iter().cloned());
        }
        out
    }

    /// Returns `true` ONLY when this backup is byte-for-byte identical to the exact single-item
    /// plain-text representation written by [`PasteboardWriteItem::from_text`] (exact item count,
    /// exact UTI list and priority order, exact per-UTI payload bytes, and no promised/truncated
    /// representations).
    pub fn is_identical_to_written_plain_text(&self, text: &str) -> bool {
        if self.had_non_restorable_promised_items || self.truncated_by_size_limit {
            return false;
        }
        self.items == [PasteboardWriteItem::from_text(text)]
    }
}

/// Read-only summary of the device's general pasteboard returned by `clipboard get`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ClipboardContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub types: Vec<String>,
    pub item_count: usize,
    pub total_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change_count: Option<i64>,
    pub has_image: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_uti: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_bytes: Option<usize>,
    pub empty: bool,
}

impl ClipboardContent {
    /// Summarize a [`PasteboardSnapshot`] into a compact JSON-friendly [`ClipboardContent`].
    pub fn from_snapshot(snap: &PasteboardSnapshot) -> Self {
        let text = snap.text();
        let mut types = Vec::new();
        let mut seen = BTreeSet::new();
        let mut total_bytes = 0usize;
        let mut image_uti: Option<String> = None;
        let mut image_bytes: Option<usize> = None;

        for item in &snap.items {
            for uti in &item.types {
                if seen.insert(uti.clone()) {
                    types.push(uti.clone());
                }
            }
            for entry in &item.data {
                if seen.insert(entry.uti.clone()) {
                    types.push(entry.uti.clone());
                }
                if let PasteboardPayload::Inline(bytes) = &entry.payload {
                    total_bytes = total_bytes.saturating_add(bytes.len());
                    if image_uti.is_none() && is_image_uti(&entry.uti) {
                        image_uti = Some(entry.uti.clone());
                        image_bytes = Some(bytes.len());
                    }
                }
            }
        }
        let has_image = image_uti.is_some() || types.iter().any(|u| is_image_uti(u));
        let empty = snap.items.is_empty() && text.as_deref().is_none_or(str::is_empty);
        Self {
            text,
            types,
            item_count: snap.items.len(),
            total_bytes,
            change_count: snap.change_count,
            has_image,
            image_uti,
            image_bytes,
            empty,
        }
    }

    /// Build a plain-text [`ClipboardContent`] (used by simulator/mock backends).
    pub fn from_plain_text(text: Option<String>) -> Self {
        let empty = text.as_deref().is_none_or(str::is_empty);
        let total_bytes = text.as_deref().map_or(0, str::len);
        Self {
            text: if empty { None } else { text },
            types: if empty {
                Vec::new()
            } else {
                vec!["public.utf8-plain-text".to_owned()]
            },
            item_count: usize::from(!empty),
            total_bytes,
            change_count: None,
            has_image: false,
            image_uti: None,
            image_bytes: None,
            empty,
        }
    }
}

fn is_image_uti(uti: &str) -> bool {
    let lower = uti.to_ascii_lowercase();
    lower.contains("image")
        || lower.ends_with(".png")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".jpg")
        || lower.ends_with(".heic")
        || lower.ends_with(".webp")
        || lower.ends_with(".gif")
        || lower.ends_with(".tiff")
}

/// Receipt returned by [`PasteboardPool::set_items_and_verify`] and
/// [`PasteboardPool::restore_backup_and_verify`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardRestoreReceipt {
    pub restored_items: usize,
    pub restored_utis: Vec<String>,
    pub observed_utis: Vec<String>,
    pub prior_change_count: Option<i64>,
    pub observed_change_count: Option<i64>,
    pub matched: bool,
    pub cleared_empty: bool,
    pub attempts: usize,
    pub write_seq: u64,
    pub read_seq: u64,
    pub source_metadata: PasteboardSourceMetadata,
}

impl PasteboardRestoreReceipt {
    /// Human-readable warning describing a restore mismatch when [`Self::matched`] is `false`.
    pub fn warning_message(&self) -> Option<String> {
        if self.matched {
            return None;
        }
        if self.cleared_empty {
            Some(format!(
                "clipboard clear readback did not match after {} attempt(s)",
                self.attempts
            ))
        } else {
            Some(format!(
                "prior clipboard lossless restore readback differed after {} attempt(s) (restored_items={}, expected_utis={}, observed_utis={})",
                self.attempts,
                self.restored_items,
                self.restored_utis.len(),
                self.observed_utis.len()
            ))
        }
    }
}

/// Read-only pasteboard channel boundary (handles `PULL` / `PULL_REPLY` exclusively).
#[async_trait]
pub trait PasteboardReader: Send + Sync {
    async fn pull_text(&self) -> ProtocolResult<Option<String>>;

    /// Pull a full multi-item [`PasteboardSnapshot`] with the requested [`DataInclusionPolicy`].
    ///
    /// Default implementation wraps [`Self::pull_text`] so plain-text mock readers remain compatible.
    async fn pull_snapshot(
        &self,
        _policy: DataInclusionPolicy,
    ) -> ProtocolResult<PasteboardSnapshot> {
        let text = self.pull_text().await?;
        Ok(snapshot_from_optional_text(text))
    }
}

/// Write-only pasteboard channel boundary (handles `SET` / `SET_REPLY` exclusively).
#[async_trait]
pub trait PasteboardWriter: Send + Sync {
    async fn set_text(&self, text: &str) -> ProtocolResult<()>;

    /// Write plain text while stamping local-only [`PasteboardSourceMetadata`].
    async fn set_text_with_metadata(
        &self,
        text: &str,
        _metadata: &PasteboardSourceMetadata,
    ) -> ProtocolResult<()> {
        self.set_text(text).await
    }

    /// Write arbitrary multi-item UTI payloads while stamping local-only [`PasteboardSourceMetadata`].
    async fn set_items(
        &self,
        items: &[PasteboardWriteItem],
        metadata: &PasteboardSourceMetadata,
    ) -> ProtocolResult<()> {
        let fallback_text = items
            .iter()
            .find_map(PasteboardWriteItem::text)
            .unwrap_or_default();
        self.set_text_with_metadata(&fallback_text, metadata).await
    }
}

fn snapshot_from_optional_text(text: Option<String>) -> PasteboardSnapshot {
    let items = match text {
        Some(t) => vec![PasteboardItem {
            index: 0,
            types: TEXT_UTIS.iter().map(|s| (*s).to_owned()).collect(),
            data: TEXT_UTIS
                .iter()
                .map(|uti| PasteboardEntry {
                    uti: (*uti).to_owned(),
                    payload: PasteboardPayload::Inline(t.as_bytes().to_vec()),
                })
                .collect(),
        }],
        None => Vec::new(),
    };
    PasteboardSnapshot {
        pasteboard_name: Some(GENERAL_PASTEBOARD.to_owned()),
        change_count: None,
        items,
    }
}

/// Observable per-channel state snapshot for diagnostics and race auditing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardChannelState {
    pub kind: PasteboardChannelKind,
    pub generation: u64,
    pub seq: u64,
    pub total_ops: u64,
    pub error_count: u64,
    pub last_op: Option<PasteboardOpKind>,
    pub last_op_epoch_ms: Option<u64>,
    pub last_error: Option<String>,
}

impl PasteboardChannelState {
    fn new(kind: PasteboardChannelKind) -> Self {
        Self {
            kind,
            generation: 1,
            seq: 0,
            total_ops: 0,
            error_count: 0,
            last_op: None,
            last_op_epoch_ms: None,
            last_error: None,
        }
    }
}

/// Combined state snapshot for both dedicated channels in [`PasteboardPool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardPoolSnapshot {
    pub read: PasteboardChannelState,
    pub write: PasteboardChannelState,
}

/// Result of writing text to the pasteboard and verifying it via the dedicated read channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasteboardWriteReceipt {
    pub expected: String,
    pub observed: Option<String>,
    pub normalized_observed: Option<String>,
    pub matched: bool,
    pub trimmed_smart_insert: bool,
    pub attempts: usize,
    pub write_seq: u64,
    pub read_seq: u64,
}

struct ChannelSlot<T> {
    channel: T,
    state: PasteboardChannelState,
}

impl<T> ChannelSlot<T> {
    fn new(kind: PasteboardChannelKind, channel: T) -> Self {
        Self {
            channel,
            state: PasteboardChannelState::new(kind),
        }
    }

    fn begin_op(&mut self, op: PasteboardOpKind) -> u64 {
        self.state.seq = self.state.seq.saturating_add(1);
        self.state.total_ops = self.state.total_ops.saturating_add(1);
        self.state.last_op = Some(op);
        self.state.last_op_epoch_ms = Some(now_epoch_ms());
        self.state.seq
    }

    fn record_result<V>(&mut self, res: &ProtocolResult<V>) {
        match res {
            Ok(_) => self.state.last_error = None,
            Err(err) => {
                self.state.error_count = self.state.error_count.saturating_add(1);
                self.state.last_error = Some(err.to_string());
            }
        }
    }
}

/// Dual-connection pasteboard pool isolating `PULL`/`PULL_REPLY` from `SET`/`SET_REPLY`.
pub struct PasteboardPool<R, W> {
    read_slot: Arc<Mutex<ChannelSlot<R>>>,
    write_slot: Arc<Mutex<ChannelSlot<W>>>,
    config: PasteboardPoolConfig,
    source_nonce: Arc<String>,
    source_change_count: Arc<AtomicI64>,
}

impl<R, W> Clone for PasteboardPool<R, W> {
    fn clone(&self) -> Self {
        Self {
            read_slot: Arc::clone(&self.read_slot),
            write_slot: Arc::clone(&self.write_slot),
            config: self.config,
            source_nonce: Arc::clone(&self.source_nonce),
            source_change_count: Arc::clone(&self.source_change_count),
        }
    }
}

impl<R, W> PasteboardPool<R, W>
where
    R: PasteboardReader,
    W: PasteboardWriter,
{
    /// Create a new dual-connection pool with separate read and write channels.
    pub fn new(reader: R, writer: W, config: PasteboardPoolConfig) -> Self {
        Self {
            read_slot: Arc::new(Mutex::new(ChannelSlot::new(
                PasteboardChannelKind::Read,
                reader,
            ))),
            write_slot: Arc::new(Mutex::new(ChannelSlot::new(
                PasteboardChannelKind::Write,
                writer,
            ))),
            config,
            source_nonce: Arc::new(Uuid::new_v4().to_string()),
            source_change_count: Arc::new(AtomicI64::new(0)),
        }
    }

    /// Return the active pool configuration.
    pub const fn config(&self) -> PasteboardPoolConfig {
        self.config
    }

    /// Process-scoped UUID nonce stamped into [`PasteboardSourceMetadata`] on every write.
    pub fn source_nonce(&self) -> &str {
        &self.source_nonce
    }

    fn next_source_metadata(&self) -> PasteboardSourceMetadata {
        let count = self.source_change_count.fetch_add(1, Ordering::AcqRel) + 1;
        PasteboardSourceMetadata::local_only(self.source_nonce.as_str(), count)
    }

    /// Replace the dedicated read channel (e.g. after reconnect), bumping its generation.
    pub async fn replace_reader(&self, reader: R) -> u64 {
        let mut slot = self.read_slot.lock().await;
        slot.channel = reader;
        slot.state.generation = slot.state.generation.saturating_add(1);
        slot.state.last_error = None;
        slot.state.generation
    }

    /// Replace the dedicated write channel (e.g. after reconnect), bumping its generation.
    pub async fn replace_writer(&self, writer: W) -> u64 {
        let mut slot = self.write_slot.lock().await;
        slot.channel = writer;
        slot.state.generation = slot.state.generation.saturating_add(1);
        slot.state.last_error = None;
        slot.state.generation
    }

    /// Capture a point-in-time snapshot of both read and write channel states.
    pub async fn snapshot(&self) -> PasteboardPoolSnapshot {
        let read = self.read_slot.lock().await.state.clone();
        let write = self.write_slot.lock().await.state.clone();
        PasteboardPoolSnapshot { read, write }
    }

    /// Pull the current clipboard text using ONLY the dedicated read channel.
    pub async fn pull_text(&self) -> ProtocolResult<Option<String>> {
        let mut slot = self.read_slot.lock().await;
        slot.begin_op(PasteboardOpKind::Pull);
        let res = slot.channel.pull_text().await;
        slot.record_result(&res);
        res
    }

    /// Pull a full multi-item [`PasteboardSnapshot`] using ONLY the dedicated read channel.
    pub async fn pull_snapshot(
        &self,
        policy: DataInclusionPolicy,
    ) -> ProtocolResult<PasteboardSnapshot> {
        let mut slot = self.read_slot.lock().await;
        slot.begin_op(PasteboardOpKind::Pull);
        let res = slot.channel.pull_snapshot(policy).await;
        slot.record_result(&res);
        res
    }

    /// Capture a lossless multi-item [`PasteboardBackup`] (images, rich text, file URLs, plain text)
    /// bounded by `config.max_backup_bytes` (default [`MAX_PASTEBOARD_BACKUP_BYTES`] = 16 MiB).
    pub async fn read_full_backup(&self) -> ProtocolResult<PasteboardBackup> {
        self.read_full_backup_with_limit(self.config.max_backup_bytes)
            .await
    }

    /// Capture a multi-item [`PasteboardBackup`] bounded by an explicit `max_bytes` cap.
    ///
    /// Defaults to [`DataInclusionPolicy::PromiseSecondary`] so `dtpasteboardd` resolves only
    /// primary UTI representations inline and avoids the 64-second main-actor stall triggered by
    /// non-convertible secondary UTIs (e.g., Apple Notes `public.rtf`) under `AllResolved`.
    pub async fn read_full_backup_with_limit(
        &self,
        max_bytes: usize,
    ) -> ProtocolResult<PasteboardBackup> {
        self.read_full_backup_with_policy(DataInclusionPolicy::PromiseSecondary, max_bytes)
            .await
    }

    /// Capture a [`PasteboardBackup`] using an explicit [`DataInclusionPolicy`] and `max_bytes` cap.
    pub async fn read_full_backup_with_policy(
        &self,
        policy: DataInclusionPolicy,
        max_bytes: usize,
    ) -> ProtocolResult<PasteboardBackup> {
        let snap = self.pull_snapshot(policy).await?;
        Ok(PasteboardBackup::from_snapshot(&snap, max_bytes))
    }

    /// Write clipboard text using ONLY the dedicated write channel, stamped with local-only
    /// [`PasteboardSourceMetadata`].
    pub async fn set_text(&self, text: &str) -> ProtocolResult<u64> {
        if text.len() > self.config.max_bytes {
            return Err(ProtocolError::InvalidArgument(format!(
                "pasteboard payload {} bytes exceeds limit of {} bytes",
                text.len(),
                self.config.max_bytes
            )));
        }
        let metadata = self.next_source_metadata();
        let mut slot = self.write_slot.lock().await;
        let seq = slot.begin_op(PasteboardOpKind::Set);
        let res = slot.channel.set_text_with_metadata(text, &metadata).await;
        slot.record_result(&res);
        res?;
        Ok(seq)
    }

    /// Write multi-item UTI payloads on the dedicated write channel, stamped with local-only
    /// [`PasteboardSourceMetadata`].
    pub async fn set_items(
        &self,
        items: &[PasteboardWriteItem],
    ) -> ProtocolResult<(u64, PasteboardSourceMetadata)> {
        let total_bytes: usize = items.iter().map(PasteboardWriteItem::total_bytes).sum();
        if total_bytes > self.config.max_backup_bytes {
            return Err(ProtocolError::InvalidArgument(format!(
                "pasteboard multi-item payload {total_bytes} bytes exceeds limit of {} bytes",
                self.config.max_backup_bytes
            )));
        }
        let metadata = self.next_source_metadata();
        let mut slot = self.write_slot.lock().await;
        let seq = slot.begin_op(PasteboardOpKind::Set);
        let res = slot.channel.set_items(items, &metadata).await;
        slot.record_result(&res);
        res?;
        Ok((seq, metadata))
    }

    /// Write `text` on the write channel (with local-only metadata) and verify read-back on
    /// the dedicated read channel.
    ///
    /// Retries up to `config.verify_attempts` within `config.readback_timeout` so transient
    /// propagation lag on the device does not cause false negatives.
    pub async fn set_and_verify(&self, text: &str) -> ProtocolResult<PasteboardWriteReceipt> {
        let write_seq = self.set_text(text).await?;
        let attempts_limit = self.config.verify_attempts.max(1);
        let deadline = tokio::time::Instant::now() + self.config.readback_timeout;

        let mut last_observed: Option<String> = None;
        let mut last_normalized: Option<String> = None;
        let mut last_trimmed = false;
        let mut last_read_seq = 0u64;

        for attempt in 1..=attempts_limit {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }

            let pull_res = tokio::time::timeout(remaining, async {
                let mut slot = self.read_slot.lock().await;
                let seq = slot.begin_op(PasteboardOpKind::Pull);
                let res = slot.channel.pull_text().await;
                slot.record_result(&res);
                (seq, res)
            })
            .await
            .map_err(|_| {
                ProtocolError::Timeout(format!(
                    "pasteboard read-back verification timed out after {:?}",
                    self.config.readback_timeout
                ))
            })?;

            last_read_seq = pull_res.0;
            let observed = pull_res.1?;
            let (normalized, trimmed) = match observed.as_deref() {
                Some(obs) if self.config.trim_smart_insert_space => {
                    let cleaned = strip_ios_smart_insert_space(obs, text);
                    let was_trimmed = cleaned != obs;
                    (Some(cleaned), was_trimmed)
                }
                Some(obs) => (Some(obs.to_string()), false),
                None => (None, false),
            };

            let matched = normalized.as_deref() == Some(text);
            last_observed = observed;
            last_normalized = normalized;
            last_trimmed = trimmed;

            if matched {
                return Ok(PasteboardWriteReceipt {
                    expected: text.to_string(),
                    observed: last_observed,
                    normalized_observed: last_normalized,
                    matched: true,
                    trimmed_smart_insert: last_trimmed,
                    attempts: attempt,
                    write_seq,
                    read_seq: last_read_seq,
                });
            }

            if attempt < attempts_limit && !self.config.retry_delay.is_zero() {
                let sleep_for = self
                    .config
                    .retry_delay
                    .min(deadline.saturating_duration_since(tokio::time::Instant::now()));
                if !sleep_for.is_zero() {
                    tokio::time::sleep(sleep_for).await;
                }
            }
        }

        Ok(PasteboardWriteReceipt {
            expected: text.to_string(),
            observed: last_observed,
            normalized_observed: last_normalized,
            matched: false,
            trimmed_smart_insert: last_trimmed,
            attempts: attempts_limit,
            write_seq,
            read_seq: last_read_seq,
        })
    }

    /// Write multi-item `items` (with local-only [`PasteboardSourceMetadata`]) and verify via
    /// the dedicated read channel that item count, item ordering, per-item UTI ordering, and
    /// per-item, per-UTI SHA-256 payload digests match across ALL restored items.
    pub async fn set_items_and_verify(
        &self,
        items: &[PasteboardWriteItem],
    ) -> ProtocolResult<PasteboardRestoreReceipt> {
        let (write_seq, metadata) = self.set_items(items).await?;
        let expected_utis: Vec<String> = items
            .iter()
            .flat_map(|item| item.types.iter().cloned())
            .collect();

        let attempts_limit = self.config.verify_attempts.max(1);
        let deadline = tokio::time::Instant::now() + self.config.readback_timeout;

        let mut last_read_seq = 0u64;
        let mut last_observed_utis = Vec::new();
        let mut last_change_count = None;

        for attempt in 1..=attempts_limit {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }

            let verify_policy = if items.iter().all(|it| it.types.len() <= 1) {
                DataInclusionPolicy::PromiseSecondary
            } else {
                DataInclusionPolicy::AllResolved
            };
            let pull_res = tokio::time::timeout(remaining, async {
                let mut slot = self.read_slot.lock().await;
                let seq = slot.begin_op(PasteboardOpKind::Pull);
                let res = slot.channel.pull_snapshot(verify_policy).await;
                slot.record_result(&res);
                (seq, res)
            })
            .await
            .map_err(|_| {
                ProtocolError::Timeout(format!(
                    "pasteboard multi-item verification timed out after {:?}",
                    self.config.readback_timeout
                ))
            })?;

            last_read_seq = pull_res.0;
            let snap = pull_res.1?;
            last_change_count = snap.change_count;
            let obs_utis: Vec<String> = snap
                .items
                .iter()
                .flat_map(|it| it.types.iter().cloned())
                .collect();
            let matched = verify_restored_snapshot(items, &snap);
            last_observed_utis = obs_utis;

            if matched {
                return Ok(PasteboardRestoreReceipt {
                    restored_items: items.len(),
                    restored_utis: expected_utis,
                    observed_utis: last_observed_utis,
                    prior_change_count: None,
                    observed_change_count: last_change_count,
                    matched: true,
                    cleared_empty: false,
                    attempts: attempt,
                    write_seq,
                    read_seq: last_read_seq,
                    source_metadata: metadata,
                });
            }

            if attempt < attempts_limit && !self.config.retry_delay.is_zero() {
                let sleep_for = self
                    .config
                    .retry_delay
                    .min(deadline.saturating_duration_since(tokio::time::Instant::now()));
                if !sleep_for.is_zero() {
                    tokio::time::sleep(sleep_for).await;
                }
            }
        }

        Ok(PasteboardRestoreReceipt {
            restored_items: items.len(),
            restored_utis: expected_utis,
            observed_utis: last_observed_utis,
            prior_change_count: None,
            observed_change_count: last_change_count,
            matched: false,
            cleared_empty: false,
            attempts: attempts_limit,
            write_seq,
            read_seq: last_read_seq,
            source_metadata: metadata,
        })
    }

    /// Clear the pasteboard to zero items (`items: []`) with local-only metadata and strictly
    /// verify via the dedicated read channel that the pasteboard has **zero items**
    /// (`snap.items.is_empty()`), not merely an empty string item.
    pub async fn clear_and_verify(&self) -> ProtocolResult<PasteboardRestoreReceipt> {
        let mut receipt = self.set_items_and_verify(&[]).await?;
        receipt.cleared_empty = true;
        Ok(receipt)
    }

    /// Restore a previously captured [`PasteboardBackup`] (full multi-item binary/image/rich-text
    /// when non-empty, or verified zero-item clear via [`Self::clear_and_verify`] when previously
    /// empty) and verify read-back.
    pub async fn restore_backup_and_verify(
        &self,
        backup: &PasteboardBackup,
    ) -> ProtocolResult<PasteboardRestoreReceipt> {
        if !backup.items.is_empty() {
            let mut receipt = self.set_items_and_verify(&backup.items).await?;
            receipt.prior_change_count = backup.change_count;
            return Ok(receipt);
        }

        if let Some(prev_text) = backup.text.as_deref().filter(|t| !t.is_empty()) {
            let write_receipt = self.set_and_verify(prev_text).await?;
            let meta = PasteboardSourceMetadata::local_only(
                self.source_nonce.as_str(),
                self.source_change_count.load(Ordering::Acquire),
            );
            return Ok(PasteboardRestoreReceipt {
                restored_items: 1,
                restored_utis: TEXT_UTIS.iter().map(|s| (*s).to_owned()).collect(),
                observed_utis: if write_receipt.matched {
                    TEXT_UTIS.iter().map(|s| (*s).to_owned()).collect()
                } else {
                    Vec::new()
                },
                prior_change_count: backup.change_count,
                observed_change_count: None,
                matched: write_receipt.matched,
                cleared_empty: false,
                attempts: write_receipt.attempts,
                write_seq: write_receipt.write_seq,
                read_seq: write_receipt.read_seq,
                source_metadata: meta,
            });
        }

        let mut clear_receipt = self.clear_and_verify().await?;
        clear_receipt.prior_change_count = backup.change_count;
        Ok(clear_receipt)
    }
}

fn sha256_digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Strictly verify that `snap` matches `expected` across every item:
/// exact item count, exact item ordering, exact per-item UTI ordering, and exact per-item,
/// per-UTI SHA-256 payload digest (binary images, RTF, HTML, text) with no promised/error items.
fn verify_restored_snapshot(expected: &[PasteboardWriteItem], snap: &PasteboardSnapshot) -> bool {
    if snap.items.len() != expected.len() {
        return false;
    }

    for (exp_item, obs_item) in expected.iter().zip(snap.items.iter()) {
        if obs_item.types != exp_item.types {
            return false;
        }

        let mut exp_digests: BTreeMap<&str, [u8; 32]> = BTreeMap::new();
        for (uti, bytes) in &exp_item.data {
            if exp_digests
                .insert(uti.as_str(), sha256_digest(bytes))
                .is_some()
            {
                return false;
            }
        }

        if exp_digests.len() != exp_item.types.len()
            || !exp_item
                .types
                .iter()
                .all(|uti| exp_digests.contains_key(uti.as_str()))
        {
            return false;
        }

        let mut obs_digests: BTreeMap<&str, [u8; 32]> = BTreeMap::new();
        for entry in &obs_item.data {
            let PasteboardPayload::Inline(bytes) = &entry.payload else {
                return false;
            };
            if obs_digests
                .insert(entry.uti.as_str(), sha256_digest(bytes))
                .is_some()
            {
                return false;
            }
        }

        if obs_digests != exp_digests {
            return false;
        }
    }

    true
}

/// Remove spurious leading and/or trailing single ASCII space injected by iOS Smart Insert
/// after a `Cmd+V` paste operation.
///
/// Only strips a boundary space when `observed` differs from `expected` solely by at most
/// one leading `' '` and/or one trailing `' '`. Intentional spaces already present in
/// `expected`, multiple spaces, or unrelated text mismatches are preserved verbatim.
pub fn strip_ios_smart_insert_space(observed: &str, expected: &str) -> String {
    if observed == expected {
        return observed.to_string();
    }

    // Check single leading space, single trailing space, or both.
    if let Some(rest) = observed.strip_prefix(' ') {
        if rest == expected {
            return rest.to_string();
        }
        if let Some(inner) = rest.strip_suffix(' ') {
            if inner == expected {
                return inner.to_string();
            }
        }
    }

    if let Some(rest) = observed.strip_suffix(' ') {
        if rest == expected {
            return rest.to_string();
        }
    }

    observed.to_string()
}

/// Strip a spurious Smart Insert space inserted around `pasted` inside an existing
/// text field value composed of `prefix + pasted + suffix`.
pub fn strip_ios_smart_insert_around_paste(
    observed: &str,
    prefix: &str,
    pasted: &str,
    suffix: &str,
) -> String {
    let expected = format!("{prefix}{pasted}{suffix}");
    if observed == expected {
        return expected;
    }

    let candidates = [
        format!("{prefix} {pasted}{suffix}"),
        format!("{prefix}{pasted} {suffix}"),
        format!("{prefix} {pasted} {suffix}"),
    ];
    if candidates.iter().any(|c| c == observed) {
        expected
    } else {
        observed.to_string()
    }
}

/// Returns `true` when `observed` differs from `expected` solely by an iOS Smart Insert
/// leading and/or trailing single ASCII space.
pub fn is_smart_insert_space_diff(observed: &str, expected: &str) -> bool {
    observed != expected && strip_ios_smart_insert_space(observed, expected) == expected
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct MockSharedClipboard {
        value: Arc<Mutex<Option<String>>>,
        pull_calls: Arc<AtomicUsize>,
        set_calls: Arc<AtomicUsize>,
        inject_trailing_space: bool,
    }

    #[async_trait]
    impl PasteboardReader for MockSharedClipboard {
        async fn pull_text(&self) -> ProtocolResult<Option<String>> {
            self.pull_calls.fetch_add(1, Ordering::SeqCst);
            let guard = self.value.lock().await;
            Ok(guard.clone().map(|s| {
                if self.inject_trailing_space {
                    format!("{s} ")
                } else {
                    s
                }
            }))
        }
    }

    #[async_trait]
    impl PasteboardWriter for MockSharedClipboard {
        async fn set_text(&self, text: &str) -> ProtocolResult<()> {
            self.set_calls.fetch_add(1, Ordering::SeqCst);
            let mut guard = self.value.lock().await;
            *guard = Some(text.to_string());
            Ok(())
        }
    }

    struct MockRichClipboard {
        snapshot: Arc<Mutex<PasteboardSnapshot>>,
        last_metadata: Arc<Mutex<Option<PasteboardSourceMetadata>>>,
    }

    #[async_trait]
    impl PasteboardReader for MockRichClipboard {
        async fn pull_text(&self) -> ProtocolResult<Option<String>> {
            Ok(self.snapshot.lock().await.text())
        }

        async fn pull_snapshot(
            &self,
            _policy: DataInclusionPolicy,
        ) -> ProtocolResult<PasteboardSnapshot> {
            Ok(self.snapshot.lock().await.clone())
        }
    }

    #[async_trait]
    impl PasteboardWriter for MockRichClipboard {
        async fn set_text(&self, text: &str) -> ProtocolResult<()> {
            let mut guard = self.snapshot.lock().await;
            guard.change_count = Some(guard.change_count.unwrap_or(0) + 1);
            guard.items = vec![PasteboardItem {
                index: 0,
                types: TEXT_UTIS.iter().map(|s| (*s).to_owned()).collect(),
                data: TEXT_UTIS
                    .iter()
                    .map(|u| PasteboardEntry {
                        uti: (*u).to_owned(),
                        payload: PasteboardPayload::Inline(text.as_bytes().to_vec()),
                    })
                    .collect(),
            }];
            Ok(())
        }

        async fn set_text_with_metadata(
            &self,
            text: &str,
            metadata: &PasteboardSourceMetadata,
        ) -> ProtocolResult<()> {
            *self.last_metadata.lock().await = Some(metadata.clone());
            self.set_text(text).await
        }

        async fn set_items(
            &self,
            items: &[PasteboardWriteItem],
            metadata: &PasteboardSourceMetadata,
        ) -> ProtocolResult<()> {
            *self.last_metadata.lock().await = Some(metadata.clone());
            let mut guard = self.snapshot.lock().await;
            guard.change_count = Some(guard.change_count.unwrap_or(0) + 1);
            guard.items = items
                .iter()
                .enumerate()
                .map(|(index, item)| PasteboardItem {
                    index,
                    types: item.types.clone(),
                    data: item
                        .data
                        .iter()
                        .map(|(uti, bytes)| PasteboardEntry {
                            uti: uti.clone(),
                            payload: PasteboardPayload::Inline(bytes.clone()),
                        })
                        .collect(),
                })
                .collect();
            Ok(())
        }
    }

    #[test]
    fn strips_single_smart_insert_boundary_spaces_only() {
        assert_eq!(strip_ios_smart_insert_space("hello", "hello"), "hello");
        assert_eq!(strip_ios_smart_insert_space("hello ", "hello"), "hello");
        assert_eq!(strip_ios_smart_insert_space(" hello", "hello"), "hello");
        assert_eq!(strip_ios_smart_insert_space(" hello ", "hello"), "hello");
        assert_eq!(strip_ios_smart_insert_space("  hello", "hello"), "  hello");
        assert_eq!(strip_ios_smart_insert_space("hello  ", "hello"), "hello  ");
        assert_eq!(strip_ios_smart_insert_space("world ", "hello"), "world ");
        assert_eq!(strip_ios_smart_insert_space(" hello", " hello"), " hello");
        assert!(is_smart_insert_space_diff("hello ", "hello"));
        assert!(!is_smart_insert_space_diff("hello", "hello"));
    }

    #[test]
    fn strips_smart_insert_around_inline_paste() {
        assert_eq!(
            strip_ios_smart_insert_around_paste("foo bar baz", "foo", "bar", "baz"),
            "foobarbaz"
        );
        assert_eq!(
            strip_ios_smart_insert_around_paste("foo barbaz", "foo", "bar", "baz"),
            "foobarbaz"
        );
        assert_eq!(
            strip_ios_smart_insert_around_paste("foobar baz", "foo", "bar", "baz"),
            "foobarbaz"
        );
        assert_eq!(
            strip_ios_smart_insert_around_paste("foo  barbaz", "foo", "bar", "baz"),
            "foo  barbaz"
        );
    }

    #[test]
    fn backup_from_snapshot_preserves_multi_item_binary_html_text_and_caps_size() {
        let png_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];
        let html_bytes = b"<b>Hello</b>".to_vec();
        let text_bytes = b"Hello".to_vec();

        let snap = PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: Some(42),
            items: vec![
                PasteboardItem {
                    index: 0,
                    types: vec![
                        "public.png".into(),
                        "public.html".into(),
                        "public.utf8-plain-text".into(),
                    ],
                    data: vec![
                        PasteboardEntry {
                            uti: "public.utf8-plain-text".into(),
                            payload: PasteboardPayload::Inline(text_bytes.clone()),
                        },
                        PasteboardEntry {
                            uti: "public.png".into(),
                            payload: PasteboardPayload::Inline(png_bytes.clone()),
                        },
                        PasteboardEntry {
                            uti: "public.html".into(),
                            payload: PasteboardPayload::Inline(html_bytes.clone()),
                        },
                    ],
                },
                PasteboardItem {
                    index: 1,
                    types: vec!["public.jpeg".into()],
                    data: vec![PasteboardEntry {
                        uti: "public.jpeg".into(),
                        payload: PasteboardPayload::Promised { size: Some(9999) },
                    }],
                },
            ],
        };

        let backup = PasteboardBackup::from_snapshot(&snap, MAX_PASTEBOARD_BACKUP_BYTES);
        assert_eq!(backup.change_count, Some(42));
        assert_eq!(backup.text.as_deref(), Some("Hello"));
        assert!(backup.had_non_restorable_promised_items);
        assert!(!backup.truncated_by_size_limit);
        assert_eq!(backup.items.len(), 1);
        // Exact declared UTI order preserved: PNG -> HTML -> plain-text!
        assert_eq!(
            backup.items[0].types,
            vec!["public.png", "public.html", "public.utf8-plain-text"]
        );
        assert_eq!(
            backup.items[0].data[0],
            ("public.png".into(), png_bytes.clone())
        );
        assert_eq!(
            backup.items[0].data[1],
            ("public.html".into(), html_bytes.clone())
        );
        assert_eq!(
            backup.items[0].data[2],
            ("public.utf8-plain-text".into(), text_bytes.clone())
        );
        assert_eq!(
            backup.total_bytes,
            png_bytes.len() + html_bytes.len() + text_bytes.len()
        );

        // Enforce tight cap: only PNG fits when cap = 15 bytes
        let capped = PasteboardBackup::from_snapshot(&snap, 15);
        assert!(capped.truncated_by_size_limit);
        assert_eq!(capped.items.len(), 1);
        assert_eq!(capped.items[0].types, vec!["public.png"]);
        assert_eq!(capped.total_bytes, png_bytes.len());
    }

    #[test]
    fn source_metadata_xpc_stamps_local_only() {
        let meta = PasteboardSourceMetadata::local_only("nonce-123", 7);
        assert!(meta.local_only);
        assert_eq!(meta.pasteboard_name, "agent-iphone");
        let xpc = build_set_pasteboard_xpc(
            GENERAL_PASTEBOARD,
            &[PasteboardWriteItem::from_text("안녕")],
            &meta,
        );
        let XPCObject::Dictionary(root) = xpc else {
            panic!("expected XPC dictionary");
        };
        assert_eq!(root.get("command"), Some(&XPCObject::String("SET".into())));
        let Some(XPCObject::Dictionary(sm)) = root.get("sourceMetadata") else {
            panic!("expected sourceMetadata dictionary");
        };
        assert_eq!(sm.get("localOnly"), Some(&XPCObject::Bool(true)));
        assert_eq!(
            sm.get("pasteboardName"),
            Some(&XPCObject::String("agent-iphone".into()))
        );
        assert_eq!(
            sm.get("nonce"),
            Some(&XPCObject::String("nonce-123".into()))
        );
        assert_eq!(sm.get("changeCount"), Some(&XPCObject::Int64(7)));
    }

    #[tokio::test]
    async fn pool_backs_up_and_restores_binary_image_and_rich_text_with_local_only_metadata() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 42, 99];
        let initial_snap = PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: Some(10),
            items: vec![PasteboardItem {
                index: 0,
                types: vec!["public.png".into(), "public.html".into()],
                data: vec![
                    PasteboardEntry {
                        uti: "public.png".into(),
                        payload: PasteboardPayload::Inline(png.clone()),
                    },
                    PasteboardEntry {
                        uti: "public.html".into(),
                        payload: PasteboardPayload::Inline(b"<p>photo</p>".to_vec()),
                    },
                ],
            }],
        };

        let storage = Arc::new(Mutex::new(initial_snap));
        let last_meta = Arc::new(Mutex::new(None));
        let reader = MockRichClipboard {
            snapshot: Arc::clone(&storage),
            last_metadata: Arc::clone(&last_meta),
        };
        let writer = MockRichClipboard {
            snapshot: Arc::clone(&storage),
            last_metadata: Arc::clone(&last_meta),
        };

        let pool = PasteboardPool::new(reader, writer, PasteboardPoolConfig::default());
        let backup = pool.read_full_backup().await.unwrap();
        assert_eq!(backup.items.len(), 1);
        assert_eq!(backup.utis(), vec!["public.png", "public.html"]);

        // Temporarily overwrite clipboard with Korean text to type via Cmd+V.
        let write_rcpt = pool.set_and_verify("안녕하세요").await.unwrap();
        assert!(write_rcpt.matched);
        let meta1 = last_meta.lock().await.clone().unwrap();
        assert!(meta1.local_only);
        assert_eq!(meta1.pasteboard_name, "agent-iphone");
        assert_eq!(meta1.change_count, 1);

        // Restore full image + HTML backup and verify!
        let restore_rcpt = pool.restore_backup_and_verify(&backup).await.unwrap();
        assert!(restore_rcpt.matched);
        assert!(!restore_rcpt.cleared_empty);
        assert_eq!(restore_rcpt.restored_items, 1);
        assert_eq!(
            restore_rcpt.restored_utis,
            vec!["public.png", "public.html"]
        );
        assert_eq!(restore_rcpt.source_metadata.change_count, 2);
        assert!(restore_rcpt.source_metadata.local_only);
        assert_eq!(restore_rcpt.source_metadata.nonce, meta1.nonce);

        let final_snap = storage.lock().await.clone();
        assert_eq!(final_snap.image(), Some(("public.png", png)));
    }

    #[tokio::test]
    async fn pool_separates_read_and_write_channels_and_verifies_readback() {
        let storage = Arc::new(Mutex::new(None));
        let pull_calls = Arc::new(AtomicUsize::new(0));
        let set_calls = Arc::new(AtomicUsize::new(0));

        let reader = MockSharedClipboard {
            value: Arc::clone(&storage),
            pull_calls: Arc::clone(&pull_calls),
            set_calls: Arc::clone(&set_calls),
            inject_trailing_space: true,
        };
        let writer = MockSharedClipboard {
            value: Arc::clone(&storage),
            pull_calls: Arc::clone(&pull_calls),
            set_calls: Arc::clone(&set_calls),
            inject_trailing_space: false,
        };

        let pool = PasteboardPool::new(reader, writer, PasteboardPoolConfig::default());
        let receipt = pool.set_and_verify("agent-iphone").await.unwrap();
        assert!(receipt.matched);
        assert!(receipt.trimmed_smart_insert);
        assert_eq!(receipt.observed.as_deref(), Some("agent-iphone "));
        assert_eq!(receipt.normalized_observed.as_deref(), Some("agent-iphone"));
        assert_eq!(receipt.write_seq, 1);
        assert_eq!(receipt.read_seq, 1);

        let snap = pool.snapshot().await;
        assert_eq!(snap.read.kind, PasteboardChannelKind::Read);
        assert_eq!(snap.write.kind, PasteboardChannelKind::Write);
        assert_eq!(snap.read.total_ops, 1);
        assert_eq!(snap.write.total_ops, 1);
        assert_eq!(snap.read.last_op, Some(PasteboardOpKind::Pull));
        assert_eq!(snap.write.last_op, Some(PasteboardOpKind::Set));
    }

    #[tokio::test]
    async fn pool_rejects_oversized_payload_without_touching_writer() {
        let storage = Arc::new(Mutex::new(None));
        let pull_calls = Arc::new(AtomicUsize::new(0));
        let set_calls = Arc::new(AtomicUsize::new(0));
        let reader = MockSharedClipboard {
            value: Arc::clone(&storage),
            pull_calls: Arc::clone(&pull_calls),
            set_calls: Arc::clone(&set_calls),
            inject_trailing_space: false,
        };
        let writer = MockSharedClipboard {
            value: Arc::clone(&storage),
            pull_calls,
            set_calls: Arc::clone(&set_calls),
            inject_trailing_space: false,
        };
        let cfg = PasteboardPoolConfig {
            max_bytes: 8,
            ..Default::default()
        };
        let pool = PasteboardPool::new(reader, writer, cfg);
        let err = pool.set_text("0123456789").await.unwrap_err();
        assert!(matches!(err, ProtocolError::InvalidArgument(_)));
        assert_eq!(set_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn backup_from_snapshot_marks_missing_inline_payload_as_non_restorable() {
        // Advertises `public.heic` in `item.types` without inline bytes in `item.data`.
        let snap = PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: Some(7),
            items: vec![PasteboardItem {
                index: 0,
                types: vec!["public.heic".into(), "public.utf8-plain-text".into()],
                data: vec![PasteboardEntry {
                    uti: "public.utf8-plain-text".into(),
                    payload: PasteboardPayload::Inline(b"caption".to_vec()),
                }],
            }],
        };

        let backup = PasteboardBackup::from_snapshot(&snap, MAX_PASTEBOARD_BACKUP_BYTES);
        assert!(
            backup.had_non_restorable_promised_items,
            "advertised UTI without inline payload bytes MUST set had_non_restorable_promised_items"
        );
        assert_eq!(backup.items.len(), 1);
        assert_eq!(backup.items[0].types, vec!["public.utf8-plain-text"]);

        // Item whose ONLY advertised UTI has no inline bytes at all must still fail closed.
        let empty_data_snap = PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: Some(8),
            items: vec![PasteboardItem {
                index: 0,
                types: vec!["com.apple.uikit.image".into()],
                data: Vec::new(),
            }],
        };
        let empty_backup =
            PasteboardBackup::from_snapshot(&empty_data_snap, MAX_PASTEBOARD_BACKUP_BYTES);
        assert!(empty_backup.had_non_restorable_promised_items);
        assert!(empty_backup.items.is_empty());
    }

    struct TamperedReadClipboard {
        read_snapshot: Arc<Mutex<PasteboardSnapshot>>,
        written_snapshot: Arc<Mutex<PasteboardSnapshot>>,
    }

    #[async_trait]
    impl PasteboardReader for TamperedReadClipboard {
        async fn pull_text(&self) -> ProtocolResult<Option<String>> {
            Ok(self.read_snapshot.lock().await.text())
        }

        async fn pull_snapshot(
            &self,
            _policy: DataInclusionPolicy,
        ) -> ProtocolResult<PasteboardSnapshot> {
            Ok(self.read_snapshot.lock().await.clone())
        }
    }

    #[async_trait]
    impl PasteboardWriter for TamperedReadClipboard {
        async fn set_text(&self, _text: &str) -> ProtocolResult<()> {
            Ok(())
        }

        async fn set_items(
            &self,
            items: &[PasteboardWriteItem],
            _metadata: &PasteboardSourceMetadata,
        ) -> ProtocolResult<()> {
            let mut guard = self.written_snapshot.lock().await;
            guard.items = items
                .iter()
                .enumerate()
                .map(|(index, item)| PasteboardItem {
                    index,
                    types: item.types.clone(),
                    data: item
                        .data
                        .iter()
                        .map(|(uti, bytes)| PasteboardEntry {
                            uti: uti.clone(),
                            payload: PasteboardPayload::Inline(bytes.clone()),
                        })
                        .collect(),
                })
                .collect();
            Ok(())
        }
    }

    fn empty_snapshot() -> PasteboardSnapshot {
        PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: None,
            items: Vec::new(),
        }
    }

    fn make_item(entries: Vec<(&str, Vec<u8>)>) -> PasteboardWriteItem {
        let types = entries.iter().map(|(u, _)| (*u).to_owned()).collect();
        let data = entries
            .into_iter()
            .map(|(u, b)| (u.to_owned(), b))
            .collect();
        PasteboardWriteItem { types, data }
    }

    fn snapshot_from_write_items(items: &[PasteboardWriteItem]) -> PasteboardSnapshot {
        PasteboardSnapshot {
            pasteboard_name: Some(GENERAL_PASTEBOARD.into()),
            change_count: Some(99),
            items: items
                .iter()
                .enumerate()
                .map(|(index, item)| PasteboardItem {
                    index,
                    types: item.types.clone(),
                    data: item
                        .data
                        .iter()
                        .map(|(uti, bytes)| PasteboardEntry {
                            uti: uti.clone(),
                            payload: PasteboardPayload::Inline(bytes.clone()),
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    #[tokio::test]
    async fn multi_item_restore_verification_rejects_missing_duplicate_reordered_and_mutated_binary()
     {
        let png_a = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x10, 0x20];
        let png_b = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x30, 0x40];
        let rtf = br"{\rtf1\ansi Hello}".to_vec();
        let html = b"<p>Hello</p>".to_vec();
        let text = b"Hello".to_vec();

        let item0 = make_item(vec![
            ("public.png", png_a.clone()),
            ("public.rtf", rtf.clone()),
            ("public.html", html.clone()),
            ("public.utf8-plain-text", text.clone()),
        ]);
        let item1 = make_item(vec![("public.png", png_b.clone())]);
        let expected = vec![item0.clone(), item1.clone()];

        let fast_cfg = PasteboardPoolConfig {
            verify_attempts: 1,
            retry_delay: Duration::ZERO,
            ..Default::default()
        };

        // 0. Exact multi-item match (even if `data` vec arrives in reversed dictionary order while
        //    `types` keeps exact UTI priority order) -> matched == true.
        let mut exact_snap = snapshot_from_write_items(&expected);
        exact_snap.items[0].data.reverse();
        let pool_ok = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(exact_snap)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_ok = pool_ok.set_items_and_verify(&expected).await.unwrap();
        assert!(rcpt_ok.matched, "exact multi-item restore should match");

        // 1. Missing duplicate item (2 items with `public.png` written, only item0 restored) -> matched == false.
        let missing_dup = snapshot_from_write_items(std::slice::from_ref(&item0));
        let pool_missing = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(missing_dup)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_missing = pool_missing.set_items_and_verify(&expected).await.unwrap();
        assert!(
            !rcpt_missing.matched,
            "missing duplicate item must fail strict multi-item verification"
        );

        // 2. Reordered items ([item1, item0] instead of [item0, item1]) -> matched == false.
        let reordered = snapshot_from_write_items(&[item1.clone(), item0.clone()]);
        let pool_reordered = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(reordered)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_reordered = pool_reordered
            .set_items_and_verify(&expected)
            .await
            .unwrap();
        assert!(
            !rcpt_reordered.matched,
            "reordered items must fail strict multi-item verification"
        );

        // 3. 1-byte binary mutation in second item's PNG (even though all UTIs and first text match!) -> matched == false.
        let mut mutated_snap = snapshot_from_write_items(&expected);
        if let PasteboardPayload::Inline(ref mut bytes) = mutated_snap.items[1].data[0].payload {
            bytes[9] ^= 0x01;
        }
        let pool_mutated = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(mutated_snap)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_mutated = pool_mutated.set_items_and_verify(&expected).await.unwrap();
        assert!(
            !rcpt_mutated.matched,
            "1-byte binary mutation in restored image must fail SHA-256 verification"
        );

        // 4. 1-byte mutation in RTF/HTML on item0 (first text still matches!) -> matched == false.
        let mut mutated_rtf_snap = snapshot_from_write_items(&expected);
        if let PasteboardPayload::Inline(ref mut bytes) = mutated_rtf_snap.items[0].data[1].payload
        {
            bytes[0] ^= 0xFF;
        }
        let pool_rtf = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(mutated_rtf_snap)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_rtf = pool_rtf.set_items_and_verify(&expected).await.unwrap();
        assert!(
            !rcpt_rtf.matched,
            "1-byte RTF mutation must fail SHA-256 verification"
        );

        // 5. Reordered UTIs within item0 -> matched == false.
        let mut swapped_uti_snap = snapshot_from_write_items(&expected);
        swapped_uti_snap.items[0].types.swap(0, 1);
        let pool_uti = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(swapped_uti_snap)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_uti = pool_uti.set_items_and_verify(&expected).await.unwrap();
        assert!(
            !rcpt_uti.matched,
            "reordered UTIs within an item must fail verification"
        );
        assert!(rcpt_uti.warning_message().is_some());
    }

    #[test]
    fn identical_plain_text_skip_restore_check_compares_full_multi_item_representations() {
        let exact = PasteboardBackup {
            change_count: Some(1),
            text: Some("hello".into()),
            items: vec![PasteboardWriteItem::from_text("hello")],
            had_non_restorable_promised_items: false,
            truncated_by_size_limit: false,
            total_bytes: 15,
        };
        assert!(exact.is_identical_to_written_plain_text("hello"));
        assert!(!exact.is_identical_to_written_plain_text("world"));

        // Extra custom/rich text UTI on item 0 must NOT skip restore.
        let mut extra_uti = exact.clone();
        extra_uti.items[0]
            .types
            .push("public.utf16-plain-text".into());
        extra_uti.items[0]
            .data
            .push(("public.utf16-plain-text".into(), b"hello".to_vec()));
        assert!(!extra_uti.is_identical_to_written_plain_text("hello"));

        // Reordered UTIs must NOT skip restore.
        let mut reordered_uti = exact.clone();
        reordered_uti.items[0].types.swap(0, 1);
        assert!(!reordered_uti.is_identical_to_written_plain_text("hello"));

        // Different payload bytes in secondary text UTI must NOT skip restore.
        let mut mutated_secondary = exact.clone();
        mutated_secondary.items[0].data[1].1 = b"HELLO".to_vec();
        assert!(!mutated_secondary.is_identical_to_written_plain_text("hello"));

        // Multiple items must NOT skip restore even when first item matches plain text.
        let mut multi_item = exact.clone();
        multi_item
            .items
            .push(PasteboardWriteItem::from_text("second"));
        assert!(!multi_item.is_identical_to_written_plain_text("hello"));

        // Promised or truncated backup must NOT skip restore.
        let mut promised = exact.clone();
        promised.had_non_restorable_promised_items = true;
        assert!(!promised.is_identical_to_written_plain_text("hello"));

        // Empty backup (0 items) must NOT be considered identical to 1-item empty string "".
        let empty_backup = PasteboardBackup::default();
        assert!(!empty_backup.is_identical_to_written_plain_text(""));
    }

    #[tokio::test]
    async fn clear_and_verify_requires_zero_items_not_merely_empty_text() {
        let fast_cfg = PasteboardPoolConfig {
            verify_attempts: 1,
            retry_delay: Duration::ZERO,
            ..Default::default()
        };

        // 1. Truly empty pasteboard (0 items) succeeds with cleared_empty = true, matched = true.
        let empty_storage = Arc::new(Mutex::new(empty_snapshot()));
        let last_meta = Arc::new(Mutex::new(None));
        let pool_clean = PasteboardPool::new(
            MockRichClipboard {
                snapshot: Arc::clone(&empty_storage),
                last_metadata: Arc::clone(&last_meta),
            },
            MockRichClipboard {
                snapshot: Arc::clone(&empty_storage),
                last_metadata: Arc::clone(&last_meta),
            },
            fast_cfg,
        );
        // Write something first, then restore an originally empty backup.
        pool_clean.set_text("temp").await.unwrap();
        assert_eq!(empty_storage.lock().await.items.len(), 1);
        let empty_backup = PasteboardBackup::default();
        let rcpt_ok = pool_clean
            .restore_backup_and_verify(&empty_backup)
            .await
            .unwrap();
        assert!(rcpt_ok.matched);
        assert!(rcpt_ok.cleared_empty);
        assert!(empty_storage.lock().await.items.is_empty());

        // 2. A lingering 1-item empty-string `""` item MUST fail zero-item clear verification!
        let leftover_empty_text = snapshot_from_write_items(&[PasteboardWriteItem::from_text("")]);
        let pool_leftover = PasteboardPool::new(
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(leftover_empty_text)),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            TamperedReadClipboard {
                read_snapshot: Arc::new(Mutex::new(empty_snapshot())),
                written_snapshot: Arc::new(Mutex::new(empty_snapshot())),
            },
            fast_cfg,
        );
        let rcpt_bad = pool_leftover.clear_and_verify().await.unwrap();
        assert!(
            !rcpt_bad.matched,
            "1-item empty-string clipboard must NOT pass zero-item empty verification"
        );
        assert!(rcpt_bad.cleared_empty);
        assert!(rcpt_bad.warning_message().is_some());
    }
}
