import type { ResourceSnapshot } from "./resource-monitor";

const fraction = (n: number) => Math.max(0, Math.min(1, n));
const value = (n: number | null | undefined) => typeof n === "number" && Number.isFinite(n) && n >= 0 ? n : null;

/** Admission feedback, separate from sampling so pressure/recovery can be replayed. */
export class AdaptiveInference {
  concurrency = 1;
  private previous?: ResourceSnapshot;
  private memoryGrowth = 0;
  private healthy = 0;
  private pressured = 0;
  private changedAt = 0;
  private otherCpu = 0;
  private previousStandby: number | null = null;
  private windowsAt?: string;
  private cacheChurn = 0;
  decision = { reason: "starting", cpuCeiling: 1, memoryCeiling: 1, pressure: 0, estimatedRunBytes: 0 };

  constructor(readonly maximum: number, readonly cpus: number, readonly threads: number,
    private readonly windowsExpected = process.platform === "win32") {}

  observeMemory(before: number, after: number) {
    // Retained ONNX arenas make later growth zero; retain the observed high water.
    this.memoryGrowth = Math.max(this.memoryGrowth, after - before);
  }

  update(s: ResourceSnapshot, demand: boolean): number {
    const before = this.concurrency;
    const interval = this.previous ? Math.max(1, (s.at - this.previous.at) / 1000) : 2;
    const falling = this.previous ? Math.max(0, this.previous.availableMemoryBytes - s.availableMemoryBytes) / interval : 0;
    const cost = Math.max(this.memoryGrowth, s.processRssBytes * 0.05, s.totalMemoryBytes / 4096);
    const fresh = s.windows !== null && s.windowsAgeMs !== null && s.windowsAgeMs <= 30000;
    const w = fresh ? s.windows : null;
    let headroom = s.availableMemoryBytes - falling * 5;
    if (value(w?.memory?.commitLimitBytes) !== null && value(w?.memory?.committedBytes) !== null) {
      headroom = Math.min(headroom, w!.memory!.commitLimitBytes! - w!.memory!.committedBytes!);
    }
    // Available memory already includes reclaimable standby cache. Do not add it
    // again, or subtract the entire cache as if it were pinned application RAM.
    const emergency = headroom < cost / 2;
    const memoryCeiling = emergency ? 1 : Math.max(1, Math.min(this.maximum,
      before + Math.floor(headroom / cost) - 1));

    let gpuPressure = 0;
    for (const gpu of w?.gpus || []) {
      if (value(gpu.busyPercent) !== null) gpuPressure = Math.max(gpuPressure, fraction(gpu.busyPercent! / 100) * 0.5);
    }
    for (const gpu of w?.nvidiaGpus || []) {
      if (value(gpu.busyPercent) === null) continue;
      const occupied = value(gpu.totalBytes) !== null && gpu.totalBytes! > 0 && value(gpu.usedBytes) !== null
        ? fraction(gpu.usedBytes! / gpu.totalBytes!) : 0;
      gpuPressure = Math.max(gpuPressure, fraction(gpu.busyPercent! / 100) * (0.5 + occupied * 0.5));
    }
    const observedOther = value(s.otherCpuPercent);
    if (observedOther !== null) this.otherCpu = this.previous ? 0.5 * this.otherCpu + 0.5 * observedOther : observedOther;
    // CPU inference cannot use VRAM. Active graphics workloads get additional CPU
    // room; allocated but idle VRAM alone is not CPU or physical-RAM pressure.
    const cpuCeiling = Math.max(1, Math.min(this.maximum,
      Math.floor(this.cpus * (1 - fraction(this.otherCpu / 100)) * (1 - 0.35 * gpuPressure) / this.threads)));

    if (w && w.at !== this.windowsAt) {
      const standby = value(w.memory?.standbyBytes);
      this.cacheChurn = standby !== null && this.previousStandby !== null
        ? fraction((this.previousStandby - standby) / Math.max(cost, this.previousStandby)) : 0;
      this.previousStandby = standby;
      this.windowsAt = w.at;
    }
    const diskBusy = fraction((value(w?.disk?.busyPercent) ?? 0) / 100);
    const pageReads = value(w?.memory?.pageReadsPerSec) ?? 0;
    const readShare = fraction(pageReads / Math.max(1, value(w?.disk?.readsPerSec) ?? 0));
    const scarcity = fraction(cost / Math.max(1, headroom) - 0.25);
    let reads = 0, misses = 0;
    for (const [rate, hit] of [[w?.cache?.copyReadsPerSec, w?.cache?.copyReadHitsPercent],
      [w?.cache?.dataMapsPerSec, w?.cache?.dataMapHitsPercent]]) {
      if (value(rate) !== null && rate! > 0 && value(hit) !== null) {
        reads += rate!; misses += rate! * (1 - fraction(hit! / 100));
      }
    }
    const cachePressure = diskBusy * fraction(this.cacheChurn * 5) * (reads > 0 ? misses / reads : 0);
    const pressure = Math.max(diskBusy * readShare * scarcity, cachePressure);
    const measured = observedOther !== null && !s.monitorError && (!this.windowsExpected || (fresh && w?.memory !== null));
    let target = Math.min(cpuCeiling, memoryCeiling);
    if (pressure > 0.2) target = Math.min(target, Math.max(1, before - Math.max(1, Math.floor(before * pressure / 2))));
    if (!measured) target = Math.min(target, before); // Missing observations are not idle resources.

    let reason = !measured ? "telemetry-pending" : "steady";
    if (emergency || target < before) {
      this.healthy = 0;
      this.pressured++;
      if (emergency || this.pressured >= 2) {
        this.concurrency = target;
        this.changedAt = s.at;
        this.pressured = 0;
        reason = emergency || memoryCeiling < before ? "memory-headroom" :
          cachePressure > 0.2 ? "file-cache-pressure" : pressure > 0.2 ? "paging-pressure" :
          gpuPressure > 0.25 ? "graphics-workload" : "other-cpu-workload";
      }
    } else {
      this.pressured = 0;
      if (measured && demand && target > before && pressure < 0.1) this.healthy++;
      else this.healthy = 0;
      if (this.healthy >= 3 && s.at - this.changedAt >= 6000) {
        this.concurrency++;
        this.changedAt = s.at;
        this.healthy = 0;
        reason = "headroom-recovered";
      }
    }
    this.decision = { reason, cpuCeiling, memoryCeiling, pressure, estimatedRunBytes: cost };
    this.previous = s;
    return this.concurrency;
  }

  /** Recheck immediately before admission if memory disappeared between samples. */
  admissionLimit(available: number, rss: number, commitHeadroom?: number): number {
    const room = commitHeadroom === undefined ? available : Math.min(available, commitHeadroom);
    return room < Math.max(this.memoryGrowth, rss * 0.05) / 2 ? 0 : this.concurrency;
  }
}
