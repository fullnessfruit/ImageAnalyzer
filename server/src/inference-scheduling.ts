import { availableParallelism, totalmem, setPriority, getPriority, constants } from "node:os";
import { checkCancellation, jobSignal, withCancellationSignal } from "./job-cancellation";
import { cpuCapacity } from "./inference-capacity";
import { ResourceMonitor, ResourceSnapshot } from "./resource-monitor";
import { AdaptiveInference } from "./adaptive-inference";
import { AsyncLocalStorage, AsyncResource } from "node:async_hooks";

/** Conservative ceilings, not a promise that every model scales with CPU count. */
export function executionProfile(cpus: number, memory: number, requested = "auto", poolSize = 4) {
  if (requested !== "auto" && (!/^[1-9][0-9]*$/.test(requested) || !Number.isSafeInteger(Number(requested)))) {
    throw new Error("IMAGEANALYZER_PARALLELISM must be auto or a positive integer");
  }
  const { threads, slots } = cpuCapacity(cpus);
  const pool = Number.isSafeInteger(poolSize) && poolSize > 0 ? poolSize : 4;
  const maximum = Math.min(slots, Math.max(1, pool - 1), requested === "auto" ? slots : Number(requested));
  return { cpus, threads, maximum, requested, poolSize: pool, totalMemoryMiB: Math.floor(memory / 1024 ** 2) };
}

export const inferenceProfile = executionProfile(availableParallelism(), totalmem(),
  process.env.IMAGEANALYZER_PARALLELISM || "auto", Number(process.env.UV_THREADPOOL_SIZE || 4));
const controller = new AdaptiveInference(inferenceProfile.maximum, inferenceProfile.cpus, inferenceProfile.threads);
const monitor = new ResourceMonitor();
let monitoring = false;
let demandedAt = 0;
let externalDemand = false;
export function setParallelDemand(demand: boolean) { externalDemand = demand; }
let priorityError: string | undefined;
const observers = new Set<(status: ReturnType<typeof inferenceResources>) => void>();
function admissionLimit(s: ResourceSnapshot) {
  const memory = s.windowsAgeMs !== null && s.windowsAgeMs <= 30000 ? s.windows?.memory : null;
  const commitHeadroom = typeof memory?.commitLimitBytes === "number" && typeof memory?.committedBytes === "number"
    ? memory.commitLimitBytes - memory.committedBytes : undefined;
  return controller.admissionLimit(s.availableMemoryBytes, s.processRssBytes, commitHeadroom);
}
export const inferenceConcurrency = () => admissionLimit(monitor.current());
export function inferenceResources() {
  const resources = monitor.current();
  return { ...inferenceProfile, concurrency: admissionLimit(resources), decision: controller.decision,
    activeInferences: inferenceQueue.activeCount, waitingInferences: inferenceQueue.pending,
    activeImages: imageQueue.activeCount, waitingImages: imageQueue.pending,
    executionProvider: "cpu", priorityError, resources };
}

export function startInferenceMonitoring() {
  if (monitoring) return;
  monitoring = true;
  // A background process can still use idle cores fully, but foreground tasks
  // get scheduled first even before the next resource observation arrives.
  if (process.platform === "win32") {
    try { if (getPriority() < constants.priority.PRIORITY_BELOW_NORMAL) setPriority(constants.priority.PRIORITY_BELOW_NORMAL); }
    catch (error: any) { priorityError = error.message; }
  }
  let lastLog = 0;
  let lastAdmission = inferenceConcurrency();
  monitor.start((sample: ResourceSnapshot) => {
    controller.update(sample, externalDemand || inferenceQueue.runnablePending || imageQueue.runnablePending || (inferenceQueue.activeCount > 0 && sample.at - demandedAt < 10000));
    inferenceQueue.refresh();
    imageQueue.refresh();
    const status = inferenceResources();
    const changed = status.concurrency !== lastAdmission;
    if (changed) console.log(`[${new Date().toISOString()}] Inference capacity changed - concurrent: ${status.concurrency}/${status.maximum}, reason: ${status.concurrency === 0 ? "memory-pause" : status.decision.reason}, otherCpuPercent: ${sample.otherCpuPercent?.toFixed(1) ?? "unknown"}, availableMemoryMiB: ${Math.floor(sample.availableMemoryBytes / 1024 ** 2)}`);
    if (changed || sample.at - lastLog >= 60000) {
      lastLog = sample.at;
      for (const observe of observers) observe(status);
    }
    lastAdmission = status.concurrency;
  });
}

export function observeInferenceResources(observe: (status: ReturnType<typeof inferenceResources>) => void) {
  observers.add(observe);
  startInferenceMonitoring();
  return () => observers.delete(observe);
}

interface WaitingRun {
  key: object;
  start: () => void;
  detach: () => void;
}

/** CPU ONNX sessions support concurrent Run; each call owns its inputs and RunOptions. */
export class InferenceQueue {
  private active = new Set<WaitingRun>();
  private waiting: WaitingRun[] = [];
  constructor(private readonly limit: () => number, private readonly memoryDone?: (before: number, after: number) => void,
    private readonly demand?: () => void, private readonly pendingChanged?: (pending: number) => void) {}
  get pending() { return this.waiting.length; }
  get activeCount() { return this.active.size; }
  get runnablePending() { return this.waiting.length > 0; }
  refresh() { this.drain(); }

  run<T>(key: object, operation: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    signal?.throwIfAborted();
    const execute = AsyncResource.bind(operation);
    return new Promise<T>((resolve, reject) => {
      const abort = () => {
        const index = this.waiting.indexOf(entry);
        if (index < 0) return;
        this.waiting.splice(index, 1);
        entry.detach();
        reject(signal!.reason);
        this.drain();
      };
      const entry: WaitingRun = {
        key,
        detach: () => signal?.removeEventListener("abort", abort),
        start: () => {
          this.active.add(entry);
          const memory = this.memoryDone ? process.memoryUsage.rss() : 0;
          // operation captures its own signal; another job may release this slot.
          void Promise.resolve().then(() => {
            signal?.throwIfAborted();
            return execute();
          }).then(resolve, reject).finally(() => {
            this.memoryDone?.(memory, process.memoryUsage.rss());
            this.active.delete(entry);
            this.drain();
          });
        },
      };
      this.waiting.push(entry);
      if (this.active.size >= this.limit()) this.demand?.();
      signal?.addEventListener("abort", abort, { once: true });
      this.drain();
    });
  }

  private drain() {
    try {
      while (this.active.size < this.limit()) {
        const entry = this.waiting.shift();
        if (!entry) return;
        entry.detach();
        entry.start();
      }
    } finally { this.pendingChanged?.(this.waiting.length); }
  }
}

const keepWaitingAlive = () => monitor.keepAlive(inferenceQueue.pending > 0 || imageQueue.pending > 0);
export const inferenceQueue = new InferenceQueue(inferenceConcurrency, (before, after) => controller.observeMemory(before, after),
  () => { demandedAt = Date.now(); }, keepWaitingAlive);
const imageQueue = new InferenceQueue(inferenceConcurrency, undefined, undefined, keepWaitingAlive);
const imageScope = new AsyncLocalStorage<boolean>();

/** Bound decoded images/lattices across worker jobs and concurrent HTTP requests. */
export function runImageTask<T>(work: () => Promise<T>): Promise<T> {
  if (imageScope.getStore()) return work();
  startInferenceMonitoring();
  const signal = jobSignal();
  return imageQueue.run({}, () => withOptionalSignal(signal, () => imageScope.run(true, work)), signal);
}

function withOptionalSignal<T>(signal: AbortSignal | undefined, work: () => Promise<T>) {
  return signal ? withCancellationSignal(signal, work) : work();
}

/** Preserve input order and finish all started branches before returning an error. */
export async function parallelTasks<T extends unknown[]>(
  tasks: { [K in keyof T]: () => Promise<T[K]> }, limit = inferenceProfile.maximum,
): Promise<T> {
  const results: unknown[] = new Array(tasks.length);
  let next = 0;
  let failure: { error: unknown } | undefined;
  const cancellation = new AbortController();
  const parent = jobSignal();
  const abort = () => cancellation.abort(parent!.reason);
  if (parent?.aborted) abort();
  else parent?.addEventListener("abort", abort, { once: true });
  const lane = async () => {
    while (!failure && next < tasks.length) {
      const index = next++;
      try {
        checkCancellation();
        results[index] = await tasks[index]();
      } catch (error) { failure ??= { error }; cancellation.abort(error); }
    }
  };
  try {
    await withCancellationSignal(cancellation.signal, () =>
      Promise.all(Array.from({ length: Math.min(tasks.length, Math.max(1, limit)) }, lane)));
  } finally { parent?.removeEventListener("abort", abort); }
  if (failure) throw failure.error;
  return results as T;
}
