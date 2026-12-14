import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { JsonLineHarness, openStateHarness } from "./harness";

type LockAct =
  | { op: "lock_acquire"; session: "s1" | "s2"; owner: "w1" | "w2" }
  | { op: "lock_release"; session: "s1" | "s2" }
  | { op: "lock_check_admitted"; session: "s1" | "s2" }
  | { op: "estop_trigger" }
  | { op: "estop_clear" }
  | { op: "lock_check_epoch"; command_epoch: number };

interface LockSnap {
  epoch: number;
  estopped: boolean;
  lock: { owner: string; reason: string; mine: boolean } | null;
}

interface LockState {
  holder: "s1" | "s2" | null;
  maxEpoch: number;
  estopped: boolean;
}

let sharedLockHarness: JsonLineHarness | null = null;
function getLockHarness(): JsonLineHarness {
  if (!sharedLockHarness) {
    sharedLockHarness = openStateHarness();
  }
  return sharedLockHarness;
}

function normalizeLockReply(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ok: Boolean(raw.ok) };
  if (raw.epoch !== undefined) out.epoch = Number(raw.epoch);
  if (raw.error !== undefined) out.error = raw.error;
  if (raw.admitted !== undefined) out.admitted = Boolean(raw.admitted);
  if (raw.control_lock && typeof raw.control_lock === "object") {
    const cl = raw.control_lock as Record<string, unknown>;
    out.control_lock = { owner: cl.owner ?? null, mine: Boolean(cl.mine) };
  }
  if (raw.estop && typeof raw.estop === "object") {
    const es = raw.estop as Record<string, unknown>;
    out.estop = { active: Boolean(es.active) };
  }
  return out;
}

const lockHost = host<JsonLineHarness, LockAct, Record<string, unknown>, LockSnap>({
  async open(ctx) {
    const h = getLockHarness();
    await h.call({ op: "reset", bug: ctx.bug ?? null });
    return h;
  },
  async act(app, a) {
    let raw: Record<string, unknown>;
    if (a.op === "lock_acquire") {
      raw = await app.call({
        op: "lock_acquire",
        session: a.session,
        owner: a.owner,
        reason: "tear-trial",
        ttl: 60,
      });
    } else if (a.op === "lock_release") {
      raw = await app.call({ op: "lock_release", session: a.session });
    } else if (a.op === "lock_check_admitted") {
      raw = await app.call({ op: "lock_check_admitted", session: a.session });
    } else if (a.op === "estop_trigger") {
      raw = await app.call({ op: "estop_trigger", reason: "tear-estop" });
    } else if (a.op === "estop_clear") {
      raw = await app.call({ op: "estop_clear" });
    } else {
      raw = await app.call({ op: "lock_check_epoch", command_epoch: a.command_epoch });
    }
    return normalizeLockReply(raw);
  },
  async observe(app) {
    const snap = await app.call({ op: "snapshot" });
    const rawLock = (snap.lock as Record<string, unknown> | null) ?? null;
    return {
      epoch: Number(snap.epoch ?? 0),
      estopped: Boolean(snap.estopped),
      lock: rawLock
        ? {
            owner: (rawLock.owner as string | null) ?? null,
            mine: Boolean(rawLock.mine),
          }
        : null,
    };
  },
});

export const controlLockModel = test<LockAct, LockState, { lock: typeof lockHost }>({
  id: "iphone-control-lock-and-estop",
  maxSteps: 16,
  concurrency: 2,
  bug: "lock-double-acquire",
  hosts: { lock: lockHost },
  state: () => ({ holder: null, maxEpoch: 0, estopped: false }),
  choices(w): Choice<LockAct>[] {
    const staleEpoch = w.state.maxEpoch > 0 ? w.state.maxEpoch - 1 : 0;
    return [
      choice<LockAct>({ op: "lock_acquire", session: "s1", owner: "w1" }, 3),
      choice<LockAct>({ op: "lock_acquire", session: "s2", owner: "w2" }, 3),
      choice<LockAct>({ op: "lock_release", session: "s1" }, 2),
      choice<LockAct>({ op: "lock_release", session: "s2" }, 2),
      choice<LockAct>({ op: "lock_check_admitted", session: "s1" }, 1),
      choice<LockAct>({ op: "lock_check_admitted", session: "s2" }, 1),
      choice<LockAct>({ op: "estop_trigger" }, 1),
      choice<LockAct>({ op: "estop_clear" }, 1),
      choice<LockAct>({ op: "lock_check_epoch", command_epoch: staleEpoch }, 2),
    ];
  },
  act(w, a) {
    w.hosts.lock.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action;
    const ok = Boolean(reply.ok);
    const epoch = Number(reply.epoch ?? reply.current_epoch ?? w.state.maxEpoch);

    assert(
      epoch >= w.state.maxEpoch,
      "epoch-monotonic",
      `epoch regressed from ${w.state.maxEpoch} to ${epoch}`,
    );
    w.state.maxEpoch = Math.max(w.state.maxEpoch, epoch);

    if (a.op === "lock_acquire") {
      if (w.state.holder !== null && w.state.holder !== a.session) {
        assert(
          !ok,
          "mutual-exclusion",
          `session ${a.session} acquired lock while held by ${w.state.holder}`,
        );
        expect(reply.error, "lock-contended-code").toEqual("CONTROL_LOCKED");
      } else if (ok) {
        w.state.holder = a.session;
      }
    } else if (a.op === "lock_release") {
      if (w.state.holder !== null && w.state.holder !== a.session) {
        assert(
          !ok,
          "only-owner-can-release",
          `non-owner ${a.session} released lock held by ${w.state.holder}`,
        );
      } else if (ok) {
        w.state.holder = null;
      }
    } else if (a.op === "lock_check_admitted") {
      if (w.state.holder !== null && w.state.holder !== a.session) {
        assert(
          !ok,
          "non-holder-not-admitted",
          `session ${a.session} admitted while held by ${w.state.holder}`,
        );
      }
    } else if (a.op === "estop_trigger") {
      assert(ok, "estop-trigger-ok", "estop_trigger should succeed");
      w.state.estopped = true;
    } else if (a.op === "estop_clear") {
      assert(ok, "estop-clear-ok", "estop_clear should succeed");
      w.state.estopped = false;
    } else if (a.op === "lock_check_epoch") {
      const current = Number(reply.current_epoch ?? 0);
      if (a.command_epoch < current) {
        assert(
          !ok,
          "stale-epoch-rejected",
          `stale epoch ${a.command_epoch} accepted at current epoch ${current}`,
        );
        expect(reply.error, "stale-epoch-code").toEqual("STALE_CONTROL_EPOCH");
      }
    }
  },
  check(w) {
    const snap = w.snapshots.lock;
    assert(
      snap.epoch >= w.state.maxEpoch,
      "snapshot-epoch-monotonic",
      `snapshot epoch ${snap.epoch} < max ${w.state.maxEpoch}`,
    );
    expect(snap.estopped, "snapshot-estop-matches").toEqual(w.state.estopped);
    if (w.state.holder === null) {
      expect(snap.lock, "snapshot-unlocked").toEqual(null);
    } else {
      assert(snap.lock !== null, "snapshot-locked", "expected active lock in snapshot");
    }
  },
});

export default controlLockModel;
