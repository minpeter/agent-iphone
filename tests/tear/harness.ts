import { spawn, type Subprocess } from "bun";
import { resolve } from "node:path";

const REPO_ROOT = resolve(import.meta.dir, "../..");

export class JsonLineHarness {
  private proc: Subprocess<"pipe", "pipe", "inherit">;
  private reader: ReadableStreamDefaultReader<Uint8Array>;
  private decoder = new TextDecoder();
  private buffer = "";
  private pending: Promise<void> = Promise.resolve();

  constructor(binRelPath: string) {
    const binPath = resolve(REPO_ROOT, binRelPath);
    this.proc = spawn([binPath], {
      stdin: "pipe",
      stdout: "pipe",
      stderr: "inherit",
    });
    this.reader = this.proc.stdout.getReader();
  }

  private async readLine(): Promise<string> {
    while (true) {
      const nl = this.buffer.indexOf("\n");
      if (nl >= 0) {
        const line = this.buffer.slice(0, nl);
        this.buffer = this.buffer.slice(nl + 1);
        return line;
      }
      const { value, done } = await this.reader.read();
      if (done) {
        throw new Error("Harness process closed stdout unexpectedly");
      }
      this.buffer += this.decoder.decode(value, { stream: true });
    }
  }

  async call(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    let result!: Record<string, unknown>;
    const run = async () => {
      const line = JSON.stringify(payload) + "\n";
      this.proc.stdin.write(line);
      await this.proc.stdin.flush();
      const raw = await this.readLine();
      result = JSON.parse(raw) as Record<string, unknown>;
    };
    const next = this.pending.then(run, run);
    this.pending = next.catch(() => {});
    await next;
    return result;
  }

  async callRawLine(cmd: string): Promise<Record<string, unknown>> {
    let result!: Record<string, unknown>;
    const run = async () => {
      this.proc.stdin.write(cmd + "\n");
      await this.proc.stdin.flush();
      const raw = await this.readLine();
      result = JSON.parse(raw) as Record<string, unknown>;
    };
    const next = this.pending.then(run, run);
    this.pending = next.catch(() => {});
    await next;
    return result;
  }

  close(): void {
    try {
      this.proc.stdin.end();
    } catch {
      // ignore
    }
    try {
      this.proc.kill();
    } catch {
      // ignore
    }
  }
}

export function openStateHarness(): JsonLineHarness {
  return new JsonLineHarness("target/debug/examples/tear_state_harness");
}

export function openMuxHarness(): JsonLineHarness {
  return new JsonLineHarness("target/debug/examples/tear_mux_harness");
}
