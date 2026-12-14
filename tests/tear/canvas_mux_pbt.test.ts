import { expect } from "bun:test";
import { gen, property } from "@anomaly/tear/pbt";
import { propTest } from "@anomaly/tear/pbt/bun";
import { openMuxHarness, openStateHarness } from "./harness";

const stateHarness = openStateHarness();
const muxHarness = openMuxHarness();

propTest(
  "CanvasRef canonical + wireless host:port + alias round-trips via real Rust parser",
  property(
    gen.constantFrom("ios", "ios_simulator", "android", "android_emulator"),
    gen.int({ min: 1, max: 500 }),
    gen.bool(),
    gen.int({ min: 1000, max: 9999 }),
    async (platform, elemNum, useAt, port) => {
      const at = useAt ? "@" : "";
      const devId =
        platform.startsWith("android") ? `192.168.1.10:${port}` : `00008140-DEV${port}`;
      const raw = `${platform}:${devId}:${at}e${elemNum}`;
      const res = await stateHarness.call({ op: "canvas_parse_ref", raw });
      expect(res.ok).toBe(true);
      expect(res.element_index).toBe(elemNum);
      expect(res.device_ref).toBe(`@e${elemNum}`);
    },
  ),
);

propTest(
  "CanvasRef rejects malformed and path-traversal refs fail-closed",
  property(
    gen.constantFrom(
      "e1",
      "iphone:e0",
      "iphone:bad",
      "../evil:e1",
      "ios:../evil:e1",
      ":e1",
      "iphone:",
      "ios:a/b:e1",
    ),
    async (bad) => {
      const res = await stateHarness.call({ op: "canvas_parse_ref", raw: bad });
      expect(res.ok).toBe(false);
      expect(res.error).toBe("INVALID_CANVAS_REF");
    },
  ),
);

propTest(
  "Canvas layout has zero overlapping tiles and projected bounds stay inside tile content rect",
  property(
    gen.int({ min: 1, max: 5 }),
    gen.constantFrom("auto", "horizontal", "vertical", "grid"),
    gen.int({ min: -50, max: 500 }),
    gen.int({ min: -50, max: 1000 }),
    gen.int({ min: 1, max: 300 }),
    gen.int({ min: 1, max: 200 }),
    async (deviceCount, mode, bx, by, bw, bh) => {
      const sizes = Array.from({ length: deviceCount }, (_, i) => [393 + i * 20, 852 + i * 30]);
      const res = await stateHarness.call({
        op: "canvas_project_bounds",
        tile_sizes: sizes,
        mode,
        max_dim: 480,
        x: bx,
        y: by,
        w: bw,
        h: bh,
      });
      expect(res.ok).toBe(true);
      const rects = res.rects as Array<{
        x: number;
        y: number;
        width: number;
        height: number;
        content_x: number;
        content_y: number;
        content_width: number;
        content_height: number;
      }>;
      expect(rects.length).toBe(deviceCount);

      // Pairwise non-overlap invariant
      for (let i = 0; i < rects.length; i++) {
        for (let j = i + 1; j < rects.length; j++) {
          const a = rects[i];
          const b = rects[j];
          const separated =
            a.x + a.width <= b.x ||
            b.x + b.width <= a.x ||
            a.y + a.height <= b.y ||
            b.y + b.height <= a.y;
          expect(separated).toBe(true);
        }
      }

      // Projected element bounds stay strictly inside tile[0] content rect
      const proj = res.projected as { x: number; y: number; width: number; height: number };
      const t0 = rects[0];
      expect(proj.x).toBeGreaterThanOrEqual(t0.content_x);
      expect(proj.y).toBeGreaterThanOrEqual(t0.content_y);
      expect(proj.x + proj.width).toBeLessThanOrEqual(t0.content_x + t0.content_width);
      expect(proj.y + proj.height).toBeLessThanOrEqual(t0.content_y + t0.content_height);
      expect(proj.width).toBeGreaterThanOrEqual(0);
      expect(proj.height).toBeGreaterThanOrEqual(0);
    },
  ),
);

propTest(
  "Mux FrameDecoder is invariant under arbitrary byte chunking",
  property(
    gen.int({ min: 1, max: 4 }),
    gen.int({ min: 1, max: 19 }),
    gen.bool(),
    async (pktCount, chunkBytes, altMagic) => {
      await muxHarness.callRawLine("RESET V2");
      let wire = "";
      const expectedPayloads: string[] = [];
      for (let i = 0; i < pktCount; i++) {
        const pHex = `a${i}b${i}c${i}d${i}`;
        expectedPayloads.push(pHex);
        const enc = await muxHarness.callRawLine(
          `ENCODE_TCP ${i + 1} ${i} ${altMagic ? "alt" : "std"} ${pHex}`,
        );
        wire += String(enc.hex);
      }

      const stepChars = chunkBytes * 2;
      const decoded: Array<Record<string, unknown>> = [];
      for (let off = 0; off < wire.length; off += stepChars) {
        const chunk = wire.slice(off, off + stepChars);
        const res = await muxHarness.callRawLine(`FEED ${chunk}`);
        expect((res.errors as string[]).length).toBe(0);
        decoded.push(...((res.packets as Array<Record<string, unknown>>) ?? []));
      }
      expect(decoded.length).toBe(pktCount);
      for (let i = 0; i < pktCount; i++) {
        expect(decoded[i].tx_seq).toBe(i + 1);
        expect(decoded[i].data_hex).toBe(expectedPayloads[i]);
      }
    },
  ),
);
