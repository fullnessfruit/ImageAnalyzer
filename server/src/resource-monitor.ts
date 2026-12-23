import * as os from "node:os";
import path from "node:path";
import { spawn, ChildProcess } from "node:child_process";
import type { Socket } from "node:net";

type Reading = number | null;
export interface WindowsResources {
  at: string;
  memory: { availableBytes: Reading; committedBytes: Reading; commitLimitBytes: Reading;
    cacheResidentBytes: Reading; standbyBytes: Reading; pageReadsPerSec: Reading;
    pagesInputPerSec: Reading; pagesOutputPerSec: Reading } | null;
  cache: { copyReadsPerSec: Reading; copyReadHitsPercent: Reading; dataMapsPerSec: Reading; dataMapHitsPercent: Reading } | null;
  disk: { readsPerSec: Reading; busyPercent: Reading } | null;
  gpus: { id: string; busyPercent: Reading; dedicatedUsedBytes: Reading; sharedUsedBytes: Reading; committedBytes: Reading }[];
  nvidiaGpus: { id: string; totalBytes: Reading; usedBytes: Reading; busyPercent: Reading }[];
  errors: string[];
  collectorMs: number;
  collectorCpuMs: number;
  samplerWorkingSetBytes: number;
}

export interface ResourceSnapshot {
  at: number;
  totalMemoryBytes: number;
  availableMemoryBytes: number;
  processRssBytes: number;
  cpuBusyPercent: Reading;
  processCpuPercent: Reading;
  otherCpuPercent: Reading;
  windows: WindowsResources | null;
  windowsAgeMs: number | null;
  monitorError?: string;
}

function cpuTimes() {
  const cores = os.cpus();
  let idle = 0, total = 0;
  for (const { times } of cores) { idle += times.idle; total += Object.values(times).reduce((a, b) => a + b, 0); }
  return { idle, total, count: cores.length };
}

/** Keep CPU sampling cheap; isolate slower Windows providers in one helper. */
export class ResourceMonitor {
  private previous = { cpu: cpuTimes(), process: process.cpuUsage(), at: performance.now() };
  private windows: WindowsResources | null = null;
  private receivedAt = 0;
  private helperStartedAt = 0;
  private error: string | undefined;
  private child?: ChildProcess;
  private timer?: NodeJS.Timeout;
  private retryAt = 0;
  private latest?: ResourceSnapshot;
  private waiting = false;
  private stopOnExit = () => this.stop();

  start(onSample: (snapshot: ResourceSnapshot) => void) {
    if (this.timer) return;
    process.once("exit", this.stopOnExit);
    this.startWindowsHelper();
    this.timer = setInterval(() => {
      this.latest = this.sample();
      onSample(this.latest);
      if (!this.child && Date.now() >= this.retryAt) this.startWindowsHelper();
      // A blocked provider must not leave a stale reading masquerading as idle.
      if (this.child && Date.now() - Math.max(this.receivedAt, this.helperStartedAt) > 45000) this.child.kill();
    }, 2000);
    if (!this.waiting) this.timer.unref();
  }

  /** A paused CLI still has work; keep sampling until its queue can resume. */
  keepAlive(waiting: boolean) {
    this.waiting = waiting;
    if (waiting) this.timer?.ref();
    else this.timer?.unref();
  }

  private startWindowsHelper() {
    if (process.platform !== "win32" || this.child) return;
    const child = spawn("powershell.exe", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
      path.resolve(__dirname, "..", "..", "scripts", "resource-sampler.ps1"),
      "-ParentProcessId", String(process.pid)], { windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
    this.child = child;
    this.helperStartedAt = Date.now();
    let pending = "";
    child.stdout!.setEncoding("utf8");
    child.stdout!.on("data", (chunk: string) => {
      pending += chunk;
      if (pending.length > 256 * 1024) { this.error = "Resource sampler output too large"; child.kill(); return; }
      let end: number;
      while ((end = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, end).trim(); pending = pending.slice(end + 1);
        try {
          const value = JSON.parse(line);
          if (!Number.isFinite(Date.parse(value.at)) || !Array.isArray(value.gpus) ||
              !Array.isArray(value.nvidiaGpus) || !Array.isArray(value.errors)) throw new Error("Invalid sampler fields");
          this.windows = value;
          this.receivedAt = Date.now();
          this.error = undefined;
        } catch { this.error = "Invalid resource sampler response"; }
      }
    });
    child.stderr!.on("data", chunk => { this.error = String(chunk).replace(/\s+/g, " ").slice(0, 500); });
    child.on("error", error => { this.error = error.message; });
    child.on("close", code => {
      if (this.child !== child) return;
      this.child = undefined;
      this.retryAt = Date.now() + 30000;
      this.error ||= `Resource sampler stopped: ${code}`;
    });
    // Sampling must not keep short CLI analyses alive after their work finishes.
    child.unref();
    (child.stdout as Socket).unref();
    (child.stderr as Socket).unref();
  }

  sample(): ResourceSnapshot {
    const cpu = cpuTimes(), usage = process.cpuUsage(), now = performance.now();
    const total = cpu.total - this.previous.cpu.total;
    const elapsed = now - this.previous.at;
    const busy = total > 0 ? Math.max(0, Math.min(100, 100 * (1 - (cpu.idle - this.previous.cpu.idle) / total))) : null;
    const own = elapsed > 0 && cpu.count > 0
      ? Math.max(0, Math.min(100, (usage.user + usage.system - this.previous.process.user - this.previous.process.system) / (elapsed * 1000 * cpu.count) * 100)) : null;
    this.previous = { cpu, process: usage, at: now };
    return { at: Date.now(), totalMemoryBytes: os.totalmem(), availableMemoryBytes: os.freemem(),
      processRssBytes: process.memoryUsage.rss(), cpuBusyPercent: busy, processCpuPercent: own,
      otherCpuPercent: busy !== null && own !== null ? Math.max(0, busy - own) : null,
      windows: this.windows, windowsAgeMs: this.windows ? Date.now() - this.receivedAt : null,
      monitorError: this.error };
  }

  current(): ResourceSnapshot {
    return { ...(this.latest || { at: Date.now(), totalMemoryBytes: os.totalmem(), cpuBusyPercent: null,
      processCpuPercent: null, otherCpuPercent: null }), availableMemoryBytes: os.freemem(),
      processRssBytes: process.memoryUsage.rss(), windows: this.windows,
      windowsAgeMs: this.windows ? Date.now() - this.receivedAt : null, monitorError: this.error };
  }

  stop() {
    if (this.timer) clearInterval(this.timer);
    this.timer = undefined;
    const child = this.child; this.child = undefined;
    child?.kill();
    process.removeListener("exit", this.stopOnExit);
  }
}
