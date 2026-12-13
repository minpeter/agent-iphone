/**
 * phone-use-spec v1 — Code Mode TypeScript Declarations (`phone.d.ts`)
 *
 * Self-contained ambient declarations for the sandboxed QuickJS (`rquickjs`)
 * Code Mode runtime shared by `agent-iphone` (iOS) and `agent-android` (Android).
 *
 * Prompt-injection & safety invariants enforced by the host runtime:
 * - Read-only by default: mutating calls fail with `CONTROL_DISABLED` (`not_sent`)
 *   unless the operator enabled `--allow-control`.
 * - Outcome contract: every device call reports `outcome: "done" | "not_sent" | "unknown"`.
 *   If any call fails with `outcome === "unknown"`, the runtime poisons the run and
 *   refuses all subsequent host calls (even inside `try / catch`) so partial input is
 *   never blindly retried.
 * - Operator-only resume: `phone.pause()` is available for human takeover, but `resume`
 *   is intentionally omitted from this API.
 * - Sandbox limits: no filesystem, network, process, or env globals exist.
 */

// ---------------------------------------------------------------------------
// Core Primitives & Contracts
// ---------------------------------------------------------------------------

type PlatformKind = "ios" | "android" | "mock";

type TransportKind = "usb" | "wifi" | "mock" | "unknown";

/**
 * Input delivery certainty:
 * - `"done"`: command finished cleanly (even if `ok: false`, e.g. `scroll` until not found).
 * - `"not_sent"`: nothing reached the device; safe to retry.
 * - `"unknown"`: input may have reached the device; NEVER retry without observing first.
 */
type Outcome = "done" | "not_sent" | "unknown";

/**
 * Unified coordinate spaces (internal HID / scrcpy spaces are never exposed here):
 * - `"point"`: logical points (iOS pt / Android dp = px / scale). Matches `read()` frames
 *   and `observe({ point_coords: true })` previews 1:1.
 * - `"pixel"`: raw framebuffer pixels. Matches `observe()` PNG & `elements[].bounds`.
 * - `"normalized"`: `[0.0, 1.0]` fraction of screen width/height.
 */
type CoordSpace = "point" | "pixel" | "normalized";

type Orientation = "portrait" | "landscape";

type Direction = "up" | "down" | "left" | "right";

type SwipeDirection = Direction | "back" | "home_bar";

type RotateDirection = "left" | "right";

type ElementsMode = "auto" | "vision" | "ocr" | "none";

type TypeMethod = "auto" | "pasteboard" | "hid";

type HardwareButton =
  | "home"
  | "back"
  | "lock"
  | "volume_up"
  | "volume_down"
  | "mute"
  | "siri"
  | "assistant"
  | "recents";

type AxRole =
  | "application"
  | "button"
  | "switch"
  | "text_field"
  | "search_field"
  | "secure_text_field"
  | "link"
  | "tab"
  | "tab_bar"
  | "header"
  | "image"
  | "text"
  | "adjustable"
  | "key"
  | "other";

type SomBadgeTag =
  | "BTN"
  | "TAB"
  | "HDR"
  | "TOGGLE"
  | "SLIDER"
  | "INPUT"
  | "SEARCH";

type ErrorCode =
  | "NOT_FOUND"
  | "AMBIGUOUS"
  | "STALE_OBSERVATION"
  | "CONTROL_DISABLED"
  | "CONTROL_LOCKED"
  | "CONTROL_BUSY"
  | "PAUSED"
  | "POLICY_BLOCKED"
  | "RISKY_ACTION"
  | "INCOMING_CALL_DETECTED"
  | "UNEXPECTED_APP"
  | "PHONE_LOCKED"
  | "WAIT_TIMEOUT"
  | "OUTCOME_UNKNOWN"
  | "SCRIPT_STOPPED"
  | "SCRIPT_TIMEOUT"
  | "SCRIPT_MEMORY_LIMIT"
  | "INVALID_ARGUMENT"
  | "DEVICE_UNAVAILABLE"
  | "UNSUPPORTED_ON_PLATFORM"
  | "INTERNAL_ERROR";

/** Element ref from `observe()` (`"@e1"`) or 4-digit Cobalt `#3A5CFF` SoM badge (`"0001"`). */
type ElementRef = `@e${number}` | string;

interface Rect {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

interface PixelBounds {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

type PointInput = readonly [number, number] | { readonly x: number; readonly y: number };

interface ScreenGeometry {
  readonly width: number;
  readonly height: number;
  readonly point_width: number;
  readonly point_height: number;
  readonly scale: number;
  readonly orientation: Orientation;
}

// ---------------------------------------------------------------------------
// Unified Selector & Target
// ---------------------------------------------------------------------------

/**
 * Structured accessibility selector (equivalent to CLI text syntax such as
 * `'role=button label~="Wi" enabled=true'`).
 */
interface SelectorObject {
  label?: string;
  label_contains?: string;
  label_regex?: string;
  value?: string;
  value_contains?: string;
  value_regex?: string;
  role?: AxRole | string;
  /** Element handle from `read()` (exact) or accessibility identifier / Android `resource-id`. */
  id?: string;
  id_contains?: string;
  id_regex?: string;
  /** Alias of `id`. */
  identifier?: string;
  hint?: string;
  hint_contains?: string;
  hint_regex?: string;
  enabled?: boolean;
  focused?: boolean;
  selected?: boolean;
  within?: Selector;
  index?: number;
}

/** Plain string (`"General"` or `'role=button label~="Wi"'`) or `SelectorObject`. */
type Selector = string | SelectorObject;

/** Unified action target: accessibility selector, `@eN`/`000N` SoM ref, or `[x, y]` / `{x, y}`. */
type Target = Selector | ElementRef | PointInput;

// ---------------------------------------------------------------------------
// Perception & Tree Models
// ---------------------------------------------------------------------------

interface AxNode {
  readonly id: string;
  readonly role: AxRole | string;
  readonly label: string | null;
  readonly value: string | null;
  readonly identifier: string | null;
  readonly hint: string | null;
  /** Logical point/dp frame matching `coord_space: "point"`. */
  readonly frame: Rect;
  readonly traits: readonly string[];
  readonly enabled: boolean;
  readonly selected: boolean;
  readonly focused: boolean;
  readonly on_screen: boolean;
  readonly parent: string | null;
  readonly depth: number;
  readonly pid: number | null;
}

interface UiElement {
  /** 1-indexed short reference (`"@e1"`, `"@e2"`, ...), 1:1 with `badge`. */
  readonly ref: `@e${number}`;
  /** 4-digit zero-padded Cobalt `#3A5CFF` SoM badge (`"0001"`, `"0002"`, ...). */
  readonly badge: string;
  readonly label: string;
  readonly role: string;
  readonly badge_tag?: SomBadgeTag;
  /** Physical pixel bounding box matching `geometry.width x height`. */
  readonly bounds: PixelBounds;
  readonly source?: "vision" | "ocr" | "ax" | "fused";
  readonly confidence?: number;
  readonly ax_node_id?: string | null;
}

interface ScreenDiff {
  readonly changed: boolean;
  readonly changed_ratio?: number;
  readonly added_labels: readonly string[];
  readonly removed_labels: readonly string[];
}

interface ForegroundApp {
  readonly name: string;
  readonly app_id?: string | null;
  readonly pid?: number | null;
}

// ---------------------------------------------------------------------------
// Envelopes & Result Types
// ---------------------------------------------------------------------------

interface BaseResult {
  readonly ok: true;
  readonly outcome: Outcome;
}

/**
 * Thrown by any `phone.*` method when the host returns `ok: false`.
 * NOTE: Catching a `PhoneError` with `outcome === "unknown"` does NOT un-poison
 * the script; subsequent host calls still fail with `SCRIPT_STOPPED`.
 */
interface PhoneError extends Error {
  readonly name: "PhoneError";
  readonly cmd: string;
  readonly code: ErrorCode | string;
  readonly outcome: Outcome;
  readonly hint?: string;
  readonly line?: number | null;
  readonly result: Readonly<Record<string, unknown>>;
}

interface DeviceSummary {
  readonly id: string;
  readonly name?: string | null;
  readonly platform: PlatformKind;
  readonly transport: TransportKind;
  readonly os_version?: string | null;
  readonly model?: string | null;
  readonly connected: boolean;
}

interface DevicesResult extends BaseResult {
  readonly devices: readonly DeviceSummary[];
}

interface ControlLockInfo {
  readonly locked: boolean;
  readonly owner?: string | null;
  readonly reason?: string | null;
  readonly expires_at_ms?: number | null;
  readonly owned_by_caller?: boolean;
}

interface StatusResult extends BaseResult {
  readonly platform: PlatformKind;
  readonly device_id: string;
  readonly name?: string | null;
  readonly os_version?: string | null;
  readonly transport: TransportKind;
  /**
   * Tri-state lock status:
   * - `true`: device is locked (call `phone.waitAuth({ until_unlocked: true })`).
   * - `false`: device is unlocked.
   * - `null`: indeterminate (e.g. iOS 27.3+ CoreDevice privacy omission); verify via `read()`.
   */
  readonly locked: boolean | null;
  readonly geometry: ScreenGeometry;
  readonly control_enabled: boolean;
  readonly paused: boolean;
  readonly stream_sleeping?: boolean;
  readonly keep_awake?: boolean;
  readonly active_lock?: ControlLockInfo;
  readonly extensions?: Readonly<Record<string, unknown>>;
}

interface ObserveOptions {
  /** Overlay Cobalt `#3A5CFF` bounding boxes & `0001..00NN` badges (1:1 with `@e1..@eN`). */
  som?: boolean;
  /** Resize inline preview to logical `point_width x point_height` (1:1 with `coord_space: "point"`). */
  point_coords?: boolean;
  /** Wait for loading spinners/transitions to settle before capturing. */
  wait_stable?: boolean;
  stable_timeout_s?: number;
  stable_settle_s?: number;
  stable_threshold?: number;
  elements_mode?: ElementsMode;
  grid?: boolean;
  grid_step?: number;
  include_diff?: boolean;
  region?: PixelBounds;
  output_path?: string;
}

interface ObserveResult extends BaseResult {
  readonly observation_id: string;
  readonly platform: PlatformKind;
  readonly screenshot_path: string;
  readonly geometry: ScreenGeometry;
  readonly elements: readonly UiElement[];
  readonly elements_mode: ElementsMode;
  readonly som_enabled: boolean;
  readonly point_coords: boolean;
  readonly locked: boolean | null;
  readonly diff?: ScreenDiff;
}

interface ReadOptions {
  /** Only return elements belonging to the foreground app. */
  app_only?: boolean;
  /** Include elements outside the visible viewport. */
  include_offscreen?: boolean;
  /** Wait for second-pass identifiers & hints (iOS `additional` pass). */
  full?: boolean;
  /** Reuse a cached tree dump up to this age in milliseconds. */
  max_age_ms?: number;
}

interface ReadResult extends BaseResult {
  readonly width: number;
  readonly height: number;
  readonly apps: readonly ForegroundApp[];
  readonly elements: readonly AxNode[];
  readonly element_count: number;
  readonly phone_locked?: boolean;
  readonly elapsed_ms: number;
}

interface FindOptions {
  include_offscreen?: boolean;
  limit?: number;
}

interface FindResult extends BaseResult {
  readonly count: number;
  readonly matches: readonly AxNode[];
}

interface GuardOptions {
  /** Reject with `STALE_OBSERVATION` if `observation_id` does not match latest `observe()`. */
  observation_id?: string;
  /** Dismiss floating top push banners before tapping top UI (`y < 25%`). */
  banner_guard?: boolean;
  /** Abort with `INCOMING_CALL_DETECTED` if a call banner/screen is visible. */
  call_guard?: boolean;
  /** Explicit override for risky keyword speed bumps. */
  confirm_risky?: boolean;
  /** Idempotency key for deduplicated retries. */
  request_id?: string;
}

interface ObserveAfterOptions {
  observe_after?: boolean;
  observe_delay_ms?: number;
  wait_stable?: boolean;
  som?: boolean;
  point_coords?: boolean;
}

interface TapOptions extends GuardOptions, ObserveAfterOptions {
  coord_space?: CoordSpace;
  double?: boolean;
  long_ms?: number;
  timeout_ms?: number;
  /** Return immediately after one read without waiting for UI settle. */
  no_wait?: boolean;
}

interface FillOptions extends GuardOptions, ObserveAfterOptions {
  coord_space?: CoordSpace;
  clear?: boolean;
  submit?: boolean;
  type_method?: TypeMethod;
}

interface SwipeOptions extends GuardOptions, ObserveAfterOptions {
  start?: PointInput;
  end?: PointInput;
  coord_space?: CoordSpace;
  duration_ms?: number;
  /** Decelerate to a stop at the end (no inertial fling). */
  drag?: boolean;
}

interface ScrollOptions extends GuardOptions, ObserveAfterOptions {
  /** Scroll until this selector becomes visible (`ok: false, outcome: "done"` if exhausted). */
  until?: Selector;
  max_steps?: number;
}

interface PinchOptions extends GuardOptions, ObserveAfterOptions {
  direction?: "in" | "out";
  /** End finger span / start finger span (`< 1` pinch in, `> 1` spread out). */
  scale?: number;
  /** Two-finger rotation angle in degrees (positive = clockwise). */
  rotate_deg?: number;
  at?: Target;
  coord_space?: CoordSpace;
  duration_ms?: number;
}

interface TypeOptions extends GuardOptions, ObserveAfterOptions {
  clear?: boolean;
  submit?: boolean;
  type_method?: TypeMethod;
}

interface ButtonOptions extends GuardOptions, ObserveAfterOptions {
  hold_ms?: number;
}

interface LaunchOptions extends GuardOptions, ObserveAfterOptions {
  /** Terminate running instance before relaunching. */
  restart?: boolean;
  arguments?: readonly string[];
  environment?: Readonly<Record<string, string>>;
}

interface AxPressOptions extends GuardOptions, ObserveAfterOptions {
  /** Require exact match on label/token (recommended for single digits on secure keypads). */
  exact?: boolean;
  max_elements?: number;
  timeout_ms?: number;
}

interface ActResult extends BaseResult {
  readonly action: string;
  readonly sent?: boolean;
  readonly verified?: boolean;
  readonly screen_changed?: boolean;
  readonly app_changed?: boolean;
  readonly element?: AxNode | UiElement | null;
  readonly value_before?: string | null;
  readonly value?: string | null;
  readonly warning?: string | null;
  readonly found?: boolean;
  readonly scrolls?: number;
  readonly observation?: ObserveResult;
}

interface WaitOptions {
  text?: string;
  gone_text?: string;
  label?: string;
  identifier?: string;
  selector?: Selector;
  screen_changed?: boolean;
  since_observation_id?: string;
  timeout_ms?: number;
  interval_ms?: number;
}

interface WaitResult extends BaseResult {
  readonly matched: boolean;
  readonly elapsed_ms: number;
  readonly element?: AxNode | UiElement | null;
  readonly observation?: ObserveResult;
}

interface WaitAuthOptions {
  /** Poll device lock state until unlocked instead of visual diff settle. */
  until_unlocked?: boolean;
  timeout_ms?: number;
  settle_ms?: number;
  ignore_top_ratio?: number;
}

interface WaitAuthResult extends BaseResult {
  readonly unlocked?: boolean;
  readonly settled: boolean;
  readonly elapsed_ms: number;
  readonly observation?: ObserveResult;
}

interface AppInfo {
  /** Bundle ID on iOS (`com.apple.Preferences`) or package name on Android (`com.android.settings`). */
  readonly app_id: string;
  readonly name: string;
  readonly version?: string | null;
  readonly developer_app?: boolean;
  readonly container_accessible?: boolean;
  readonly system_app?: boolean;
}

interface AppsResult extends BaseResult {
  readonly apps: readonly AppInfo[];
}

interface ReadFieldSpec {
  selector: Selector;
  take?: "value" | "label" | "hint";
  regex?: string;
  timeout_ms?: number;
}

interface ReadListSpec {
  item: Selector;
  scroll?: Direction;
  max_scrolls?: number;
  take?: "label" | "value" | "both";
  stop_when?: Selector;
}

interface ReadListResult extends BaseResult {
  readonly items: readonly string[];
  readonly scrolls: number;
}

interface FileTransferOptions {
  domain?: "temporary" | "media" | "appDataContainer" | "appGroupDataContainer" | "systemCrashLogs";
  identifier?: string;
  transport?: "auto" | "coredevice" | "afc" | "adb";
  overwrite?: boolean;
}

interface FileTransferResult extends BaseResult {
  readonly local_path: string;
  readonly remote_path: string;
  readonly bytes: number;
}

interface SyslogOptions {
  after?: number;
  apps?: readonly string[];
  processes?: readonly string[];
  pid?: number;
  level?: "debug" | "info" | "notice" | "default" | "error" | "fault";
  grep?: string;
  max?: number;
  buffer_entries?: number;
  buffer_mb?: number;
  output_path?: string;
}

interface SyslogEntry {
  readonly seq: number;
  readonly timestamp_ms: number;
  readonly level: string;
  readonly process: string;
  readonly pid: number;
  readonly message: string;
}

interface SyslogResult extends BaseResult {
  readonly running: boolean;
  readonly seq?: number;
  readonly entries?: readonly SyslogEntry[];
  readonly dropped?: number;
}

interface RecordOptions {
  output_path?: string;
  max_seconds?: number;
  rotation?: 0 | 90 | 180 | 270;
}

interface RecordResult extends BaseResult {
  readonly recording: boolean;
  readonly output_path?: string;
  readonly duration_ms?: number;
  readonly frames?: number;
  readonly bytes?: number;
}

interface LockAcquireOptions {
  owner: string;
  reason: string;
  ttl_s?: number;
}

interface LockReleaseOptions {
  /** Stop screen keep-awake so normal Auto-Lock resumes (ONLY when user asks to end session). */
  end_keep_awake?: boolean;
}

interface DndResult extends BaseResult {
  readonly active: boolean;
  readonly focus?: string | null;
}

// ---------------------------------------------------------------------------
// Global Code Mode API (`phone`)
// ---------------------------------------------------------------------------

interface PhoneAPI {
  // Discovery & Session
  devices(): DevicesResult;
  status(): StatusResult;
  apps(query?: string): AppsResult;
  lockStatus(): BaseResult & ControlLockInfo;
  lockAcquire(opts: LockAcquireOptions): BaseResult & ControlLockInfo;
  lockRelease(opts?: LockReleaseOptions): BaseResult & ControlLockInfo;
  /** Hand control to human owner & detach virtual HID/IME. Resuming is CLI operator-only. */
  pause(reason?: string): BaseResult & { readonly paused: true };

  // Perception
  observe(opts?: ObserveOptions): ObserveResult;
  screenshot(path?: string): BaseResult & { readonly path: string; readonly width: number; readonly height: number };
  read(opts?: ReadOptions): ReadResult;
  find(selector: Selector, opts?: FindOptions): FindResult;
  readField(spec: ReadFieldSpec): string | null;
  readList(spec: ReadListSpec): ReadListResult;

  // Actions (require operator `--allow-control`)
  tap(target: Target, opts?: TapOptions): ActResult;
  doubleTap(target: Target, opts?: Omit<TapOptions, "double" | "long_ms">): ActResult;
  longPress(target: Target, opts?: Omit<TapOptions, "double">): ActResult;
  fill(target: Target, text: string, opts?: FillOptions): ActResult;
  swipe(directionOrOpts: SwipeDirection | SwipeOptions, opts?: SwipeOptions): ActResult;
  drag(start: PointInput, end: PointInput, opts?: Omit<SwipeOptions, "start" | "end" | "drag">): ActResult;
  scroll(direction: Direction, opts?: ScrollOptions): ActResult;
  pinch(opts: PinchOptions): ActResult;
  type(text: string, opts?: TypeOptions): ActResult;
  key(keySpec: string, opts?: GuardOptions & ObserveAfterOptions): ActResult;
  button(name: HardwareButton, opts?: ButtonOptions): ActResult;
  home(opts?: GuardOptions & ObserveAfterOptions): ActResult;
  back(opts?: GuardOptions & ObserveAfterOptions): ActResult;
  rotate(direction: RotateDirection, opts?: GuardOptions & ObserveAfterOptions): ActResult;
  launch(appIdOrName: string, opts?: LaunchOptions): ActResult;
  terminate(appId: string, opts?: GuardOptions): ActResult;
  /** Locate and tap one or more elements on capture-blocked / secure keypad screens. */
  axPress(labelOrLabels: string | readonly string[], opts?: AxPressOptions): ActResult;

  // Synchronization & Auth Handoff
  wait(opts: WaitOptions): WaitResult;
  waitFor(selector: Selector, opts?: { timeout_ms?: number }): WaitResult;
  waitAuth(opts?: WaitAuthOptions): WaitAuthResult;

  // Files, Telemetry & Environment
  push(localPath: string, remotePath: string, opts?: FileTransferOptions): FileTransferResult;
  pull(remotePath: string, localPath: string, opts?: FileTransferOptions): FileTransferResult;
  syslog(action: "start" | "read" | "stop" | "status", opts?: SyslogOptions): SyslogResult;
  record(action: "start" | "stop" | "status", opts?: RecordOptions): RecordResult;
  dnd(action: "on" | "off" | "status", opts?: { focus?: string }): DndResult;

  // Structured script output
  output(key: string, value: unknown): void;
}

/** Frozen input arguments passed into `phone_exec({ code, args })`. */
declare const args: Readonly<Record<string, unknown>>;

/** Primary unified cross-platform phone automation handle. */
declare const phone: PhoneAPI;

/** Pause script execution inside the sandbox (clamped to 0..60_000 ms). */
declare function sleep(ms: number): void;

/** Emit a structured diagnostic log line (capped at 200 lines / 2000 chars per line). */
declare function log(...items: unknown[]): void;

/** Throw an AssertionError if `condition` is falsy. */
declare function assert(condition: unknown, message?: string): asserts condition;

declare const console: Readonly<{
  log(...items: unknown[]): void;
  info(...items: unknown[]): void;
  warn(...items: unknown[]): void;
  error(...items: unknown[]): void;
}>;
