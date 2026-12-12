// Jobs in the mirror are inputs, not leases. Only grants from the broker may run.
export class WorkerQueue<T extends { jobId: string; relatedJobId?: string }> {
  private ready = new Map<string, T>();
  private grants: T[] = [];
  cursor = "";
  private lastReport = 0;

  get pending() { return this.grants.length; }
  take() { return this.grants.shift(); }

  reported(at: number) { this.lastReport = at; }

  nextCheck(now: number) {
    if (!this.lastReport) return now + 60000;
    return this.lastReport + (Math.floor(Math.max(0, now - this.lastReport) / 60000) + 1) * 60000;
  }

  discardRelated(job: T) {
    this.grants = this.grants.filter(other => other.jobId !== job.relatedJobId || other.relatedJobId !== job.jobId);
  }

  receive(data: { jobs?: (T & { queueRef?: string })[];
    queueSync?: { reset: boolean; upsert: T[]; remove: string[]; cursor: string } }) {
    // Resolve grants before applying removals for the same revision.
    for (const grant of data.jobs || []) {
      const cached = grant.queueRef && this.ready.get(grant.queueRef);
      if (grant.queueRef && !cached) {
        this.cursor = "";
        throw new Error("Missing broker queue entry for " + grant.queueRef);
      }
      this.grants.push(cached ? { ...cached, ...grant } : grant);
    }
    const delta = data.queueSync;
    if (!delta || delta.reset) this.ready.clear();
    this.cursor = delta?.cursor || "";
    if (!delta) return;
    for (const id of delta.remove) this.ready.delete(id);
    for (const job of delta.upsert) this.ready.set(job.jobId, job);
  }
}
