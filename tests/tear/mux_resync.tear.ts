import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { JsonLineHarness, openMuxHarness } from "./harness";

type MuxAct =
  | { op: "send_tcp_fragmented"; txSeq: number; rxSeq: number; alt: boolean; payloadHex: string; splitAt: number }
  | { op: "send_back_to_back"; txSeq: number; payloadA: string; payloadB: string }
  | { op: "send_garbage_then_valid"; garbageHex: string; txSeq: number; payloadHex: string };

interface MuxSnap {
  version: string;
  buffered: number;
}

interface MuxState {
  decodedCount: number;
}

let sharedMuxHarness: JsonLineHarness | null = null;
function getMuxHarness(): JsonLineHarness {
  if (!sharedMuxHarness) {
    sharedMuxHarness = openMuxHarness();
  }
  return sharedMuxHarness;
}

const muxHost = host<JsonLineHarness, MuxAct, Record<string, unknown>, MuxSnap>({
  async open() {
    const h = getMuxHarness();
    await h.callRawLine("RESET V2");
    return h;
  },
  async act(app, a) {
    if (a.op === "send_tcp_fragmented") {
      const enc = await app.callRawLine(
        `ENCODE_TCP ${a.txSeq} ${a.rxSeq} ${a.alt ? "alt" : "std"} ${a.payloadHex}`,
      );
      const hex = String(enc.hex);
      const splitChars = Math.max(2, Math.min(hex.length - 2, a.splitAt * 2));
      const r1 = await app.callRawLine(`FEED ${hex.slice(0, splitChars)}`);
      const r2 = await app.callRawLine(`FEED ${hex.slice(splitChars)}`);
      return {
        ok: true,
        packets: [...((r1.packets as unknown[]) ?? []), ...((r2.packets as unknown[]) ?? [])],
        errors: [...((r1.errors as unknown[]) ?? []), ...((r2.errors as unknown[]) ?? [])],
        buffered: r2.buffered,
      };
    }
    if (a.op === "send_back_to_back") {
      const e1 = await app.callRawLine(`ENCODE_TCP ${a.txSeq} 1 std ${a.payloadA}`);
      const e2 = await app.callRawLine(`ENCODE_TCP ${a.txSeq + 1} 2 alt ${a.payloadB}`);
      const combined = String(e1.hex) + String(e2.hex);
      return app.callRawLine(`FEED ${combined}`);
    }
    // Inject garbage bytes immediately followed by a valid V2 TCP packet in one bulk read!
    const valid = await app.callRawLine(`ENCODE_TCP ${a.txSeq} 7 std ${a.payloadHex}`);
    const combined = a.garbageHex + String(valid.hex);
    return app.callRawLine(`FEED ${combined}`);
  },
  async observe(app) {
    const st = await app.callRawLine("STATE");
    return {
      version: String(st.version ?? "V2"),
      buffered: Number(st.buffered ?? 0),
    };
  },
});

export const muxResyncModel = test<MuxAct, MuxState, { mux: typeof muxHost }>({
  id: "iphone-mux-frame-resync",
  maxSteps: 12,
  hosts: { mux: muxHost },
  state: () => ({ decodedCount: 0 }),
  choices(): Choice<MuxAct>[] {
    return [
      choice<MuxAct>(
        { op: "send_tcp_fragmented", txSeq: 1, rxSeq: 2, alt: false, payloadHex: "deadbeef", splitAt: 5 },
        2,
      ),
      choice<MuxAct>(
        { op: "send_tcp_fragmented", txSeq: 3, rxSeq: 4, alt: true, payloadHex: "cafebabe0102", splitAt: 17 },
        2,
      ),
      choice<MuxAct>(
        { op: "send_back_to_back", txSeq: 10, payloadA: "68656c6c6f", payloadB: "776f726c64" },
        2,
      ),
      choice<MuxAct>(
        { op: "send_garbage_then_valid", garbageHex: "ff00ff0011223344", txSeq: 42, payloadHex: "aabbccdd" },
        2,
      ),
    ];
  },
  act(w, a) {
    w.hosts.mux.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action;
    const packets = (reply.packets as Array<Record<string, unknown>>) ?? [];
    const errors = (reply.errors as string[]) ?? [];

    if (a.op === "send_tcp_fragmented") {
      expect(errors.length, "fragmented-zero-errors").toEqual(0);
      expect(packets.length, "fragmented-one-packet").toEqual(1);
      expect(packets[0]?.tx_seq, "fragmented-tx-seq").toEqual(a.txSeq);
      expect(packets[0]?.data_hex, "fragmented-payload").toEqual(a.payloadHex);
      w.state.decodedCount += 1;
    } else if (a.op === "send_back_to_back") {
      expect(errors.length, "b2b-zero-errors").toEqual(0);
      expect(packets.length, "b2b-two-packets").toEqual(2);
      expect(packets[0]?.data_hex, "b2b-first-payload").toEqual(a.payloadA);
      expect(packets[1]?.data_hex, "b2b-second-payload").toEqual(a.payloadB);
      w.state.decodedCount += 2;
    } else if (a.op === "send_garbage_then_valid") {
      assert(errors.length >= 1, "garbage-reports-error", "expected FrameError for corrupt prefix");
      assert(
        packets.length === 1 && packets[0]?.data_hex === a.payloadHex,
        "resync-recovers-trailing-valid-packet",
        `after corrupt prefix (${a.garbageHex}), FrameDecoder dropped the valid V2 packet in the same USB read (decoded=${packets.length}, errors=${JSON.stringify(errors)})`,
      );
      w.state.decodedCount += 1;
    }
  },
  check(w) {
    expect(w.snapshots.mux.buffered, "decoder-drained-cleanly").toEqual(0);
  },
});

export default muxResyncModel;
