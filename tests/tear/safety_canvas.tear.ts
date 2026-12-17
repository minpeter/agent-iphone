import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { JsonLineHarness, openStateHarness } from "./harness";

type SafetyAct =
  | { op: "taint_mark" }
  | { op: "taint_observe" }
  | { op: "taint_clear" }
  | { op: "taint_check_mutate" }
  | { op: "taint_corrupt_disk" }
  | { op: "quarantine_mark"; udid: "DEV-1" | "DEV-2" }
  | { op: "quarantine_check"; udid: "DEV-1" | "DEV-2" }
  | { op: "quarantine_clear"; udid: "DEV-1" | "DEV-2" }
  | { op: "quarantine_corrupt"; udid: "DEV-2" }
  | { op: "idemp_act"; request_id: "r0" | "r1" | "r2" }
  | { op: "canvas_observe" }
  | { op: "canvas_act" };

interface SafetySnap {
  tainted: boolean;
  observed_since_taint: boolean;
  journal_len: number;
  dispatched_actions: number;
}

interface SafetyState {
  tainted: boolean;
  observedSinceTaint: boolean;
  quarantined: { "DEV-1": boolean; "DEV-2": boolean };
  seenReqIds: string[];
  totalDispatched: number;
  obsCounter: number;
}

let sharedSafetyHarness: JsonLineHarness | null = null;
function getSafetyHarness(): JsonLineHarness {
  if (!sharedSafetyHarness) {
    sharedSafetyHarness = openStateHarness();
  }
  return sharedSafetyHarness;
}

function normalizeSafetyReply(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const k of [
    "ok",
    "error",
    "tainted",
    "mutate_blocked",
    "quarantined",
    "removed",
    "dispatched_delta",
    "total_dispatched",
    "replayed",
    "schema",
    "succeeded_count",
    "succeeded",
    "failed",
    "journal_len",
  ]) {
    if (raw[k] !== undefined) out[k] = raw[k];
  }
  return out;
}

const safetyHost = host<JsonLineHarness, SafetyAct, Record<string, unknown>, SafetySnap>({
  async open(ctx) {
    const h = getSafetyHarness();
    await h.call({ op: "reset", bug: ctx.bug ?? null });
    return h;
  },
  async act(app, a) {
    let raw: Record<string, unknown>;
    if (a.op === "taint_mark") {
      raw = await app.call({ op: "taint_mark", reason: "ambiguous-timeout" });
    } else if (a.op === "taint_observe") {
      raw = await app.call({ op: "taint_observe", obs_id: "obs-fresh" });
    } else if (a.op === "taint_clear") {
      raw = await app.call({ op: "taint_clear", force: false });
    } else if (a.op === "taint_check_mutate") {
      raw = await app.call({ op: "taint_check_mutate" });
    } else if (a.op === "taint_corrupt_disk") {
      raw = await app.call({ op: "taint_corrupt_disk" });
    } else if (a.op === "quarantine_mark") {
      raw = await app.call({ op: "quarantine_mark", udid: a.udid, reason: "stuck-hid" });
    } else if (a.op === "quarantine_check") {
      raw = await app.call({ op: "quarantine_check", udid: a.udid });
    } else if (a.op === "quarantine_clear") {
      raw = await app.call({ op: "quarantine_clear", udid: a.udid });
    } else if (a.op === "quarantine_corrupt") {
      raw = await app.call({ op: "quarantine_corrupt", udid: a.udid });
    } else if (a.op === "idemp_act") {
      raw = await app.call({ op: "idemp_act", request_id: a.request_id, action: "home" });
    } else if (a.op === "canvas_observe") {
      raw = await app.call({ op: "canvas_observe" });
    } else {
      raw = await app.call({
        op: "canvas_act",
        actions: [
          { target: "iphone", action: "home" },
          { target: "ipad", action: "home" },
        ],
      });
    }
    return normalizeSafetyReply(raw);
  },
  async observe(app) {
    const snap = await app.call({ op: "snapshot" });
    return {
      tainted: Boolean(snap.tainted),
      observed_since_taint: Boolean(snap.observed_since_taint),
      journal_len: Number(snap.journal_len ?? 0),
      dispatched_actions: Number(snap.dispatched_actions ?? 0),
    };
  },
});

export const safetyAndCanvasModel = test<SafetyAct, SafetyState, { app: typeof safetyHost }>({
  id: "iphone-taint-quarantine-idemp-canvas",
  maxSteps: 16,
  concurrency: 2,
  bug: "taint-skip-observe",
  hosts: { app: safetyHost },
  state: () => ({
    tainted: false,
    observedSinceTaint: false,
    quarantined: { "DEV-1": false, "DEV-2": false },
    seenReqIds: [],
    totalDispatched: 0,
    obsCounter: 0,
  }),
  choices(): Choice<SafetyAct>[] {
    return [
      choice<SafetyAct>({ op: "taint_mark" }, 2),
      choice<SafetyAct>({ op: "taint_observe" }, 2),
      choice<SafetyAct>({ op: "taint_clear" }, 2),
      choice<SafetyAct>({ op: "taint_check_mutate" }, 2),
      choice<SafetyAct>({ op: "taint_corrupt_disk" }, 1),
      choice<SafetyAct>({ op: "quarantine_mark", udid: "DEV-1" }, 2),
      choice<SafetyAct>({ op: "quarantine_check", udid: "DEV-1" }, 2),
      choice<SafetyAct>({ op: "quarantine_check", udid: "DEV-2" }, 2),
      choice<SafetyAct>({ op: "quarantine_clear", udid: "DEV-1" }, 1),
      choice<SafetyAct>({ op: "quarantine_corrupt", udid: "DEV-2" }, 1),
      choice<SafetyAct>({ op: "idemp_act", request_id: "r0" }, 2),
      choice<SafetyAct>({ op: "idemp_act", request_id: "r1" }, 2),
      choice<SafetyAct>({ op: "idemp_act", request_id: "r2" }, 1),
      choice<SafetyAct>({ op: "canvas_observe" }, 1),
      choice<SafetyAct>({ op: "canvas_act" }, 2),
    ];
  },
  act(w, a) {
    w.hosts.app.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action;
    if (a.op === "taint_mark") {
      assert(Boolean(reply.ok), "taint-mark-ok", "taint_mark must succeed");
      w.state.tainted = true;
      w.state.observedSinceTaint = false;
    } else if (a.op === "taint_observe") {
      if (w.state.tainted) {
        w.state.tainted = false;
        w.state.observedSinceTaint = true;
      }
      w.state.obsCounter += 1;
    } else if (a.op === "taint_clear") {
      if (w.state.tainted && !w.state.observedSinceTaint) {
        assert(
          !reply.ok,
          "clear-requires-observe",
          "taint_clear(force=false) succeeded without a fresh observe!",
        );
      } else if (reply.ok) {
        w.state.tainted = false;
        w.state.observedSinceTaint = false;
      }
    } else if (a.op === "taint_check_mutate") {
      if (w.state.tainted) {
        assert(!reply.ok, "tainted-blocks-mutations", "mutation allowed while session tainted!");
      } else {
        assert(Boolean(reply.ok), "clean-allows-mutations", "mutation blocked when untainted");
      }
    } else if (a.op === "taint_corrupt_disk") {
      assert(
        Boolean(reply.tainted) && Boolean(reply.mutate_blocked),
        "corrupt-taint-fails-closed",
        "corrupted session_taint.json did not fail closed!",
      );
      w.state.tainted = true;
      w.state.observedSinceTaint = false;
    } else if (a.op === "quarantine_mark") {
      assert(Boolean(reply.ok), "quarantine-mark-ok", "quarantine mark failed");
      w.state.quarantined[a.udid] = true;
    } else if (a.op === "quarantine_clear") {
      assert(Boolean(reply.ok), "quarantine-clear-ok", "quarantine clear failed");
      w.state.quarantined[a.udid] = false;
    } else if (a.op === "quarantine_check") {
      const expectedQ = w.state.quarantined[a.udid];
      expect(Boolean(reply.quarantined), "quarantine-cross-process-persists").toEqual(expectedQ);
      if (expectedQ) {
        expect(reply.error, "quarantine-error-code").toEqual("HID_INPUT_QUARANTINED");
      }
    } else if (a.op === "quarantine_corrupt") {
      assert(
        Boolean(reply.quarantined) && reply.error === "HID_INPUT_QUARANTINED",
        "corrupt-quarantine-fails-closed",
        "corrupted quarantine marker did not fail closed!",
      );
      w.state.quarantined[a.udid] = true;
    } else if (a.op === "idemp_act") {
      assert(Boolean(reply.ok), "idemp-act-ok", `idemp_act failed: ${JSON.stringify(reply)}`);
      const delta = Number(reply.dispatched_delta ?? 0);
      if (w.state.seenReqIds.includes(a.request_id)) {
        assert(
          delta === 0,
          "idempotent-no-redispatch",
          `duplicate request_id ${a.request_id} dispatched ${delta} extra HID actions!`,
        );
      } else {
        assert(
          delta >= 1,
          "fresh-request-dispatches",
          `fresh request_id ${a.request_id} did not dispatch to backend`,
        );
        w.state.seenReqIds.push(a.request_id);
      }
    } else if (a.op === "canvas_observe") {
      expect(reply.schema, "canvas-schema-valid").toEqual("agent-canvas/v1");
      assert(Boolean(reply.ok), "canvas-observe-ok", "canvas_observe failed");
      expect(Number(reply.succeeded_count), "canvas-two-tiles").toEqual(2);
    } else if (a.op === "canvas_act") {
      expect(reply.schema, "canvas-act-schema-valid").toEqual("agent-canvas/v1");
      assert(Boolean(reply.ok), "canvas-act-ok", "canvas_act failed");
      expect(Number(reply.succeeded), "canvas-act-two-succeeded").toEqual(2);
    }
  },
  check(w) {
    const snap = w.snapshots.app;
    assert(snap.journal_len <= 8, "journal-ring-bounded", `journal grew to ${snap.journal_len}`);
    expect(snap.tainted, "snapshot-taint-matches").toEqual(w.state.tainted);
  },
});

export default safetyAndCanvasModel;
