// Jobs in the mirror are inputs, not leases. Only grants from the broker may run.
export class WorkerQueue<T extends { jobId: string; relatedJobId?: string; postedAt?: number; createdAt?: string }> {
  private ready = new Map<string, T>();
  private grants: T[] = [];
  cursor = "";
  private lastReport = 0;
  private retiredEpochs = new Set<string>();

  get pending() { return this.grants.length; }
  take() { return this.grants.shift(); }

  takeBundle(): T[] | null {
    const first = this.take();
    if (!first) return null;
    const index = this.grants.findIndex(job => job.jobId === first.relatedJobId && job.relatedJobId === first.jobId);
    return index < 0 ? [first] : [first, ...this.grants.splice(index, 1)];
  }

  returnGrants(jobs: T[]) { this.grants.unshift(...jobs); }

  upcoming(limit: number): T[] {
    if (limit <= 0) return [];
    const time = (job: T) => job.postedAt || Date.parse(job.createdAt || '') || 0;
    const selected: {job: T; time: number}[] = [];
    const compare = (a: typeof selected[number], b: typeof selected[number]) =>
      a.time - b.time || a.job.jobId.localeCompare(b.job.jobId);
    for (const job of this.ready.values()) {
      const item = {job, time: time(job)};
      if (selected.length >= limit && compare(item, selected[selected.length - 1]) >= 0) continue;
      selected.push(item); selected.sort(compare);
      if (selected.length > limit) selected.pop();
    }
    return selected.map(item => item.job);
  }

  reported(at: number) { this.lastReport = Math.max(this.lastReport, at); }

  nextCheck(now: number) {
    if (!this.lastReport) return now + 60000;
    return this.lastReport + (Math.floor(Math.max(0, now - this.lastReport) / 60000) + 1) * 60000;
  }

  discardRelated(job: T) {
    this.grants = this.grants.filter(other => other.jobId !== job.relatedJobId || other.relatedJobId !== job.jobId);
  }

  receive(data: { jobs?: (T & { queueRef?: string })[];
    queueSync?: { reset: boolean; upsert: T[]; remove: string[]; cursor: string } }, requestedCursor?: string): boolean {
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
    const split = (value: string) => { const i = value.lastIndexOf('/'); return [value.slice(0, i), value.slice(i + 1)] as const; };
    if (delta && requestedCursor !== undefined) {
      if (delta.reset && requestedCursor !== this.cursor) return false;
      if (!delta.reset && requestedCursor !== this.cursor) {
        const [basis, since] = split(requestedCursor), [current, through] = split(this.cursor);
        // A late watch based on a higher cursor cannot fill a partially rebuilt
        // snapshot; accepting it would skip the remaining full-sync pages.
        if (!this.cursor || basis !== current || !/^\d+$/.test(since) || !/^\d+$/.test(through) || BigInt(since) > BigInt(through)) return false;
      }
    }
    if (delta && this.cursor) {
      // Compacted history can require a full reset whose FIRST page has a lower
      // sequence than the old cursor. Accept it only for the current request basis.
      const currentReset = delta.reset && requestedCursor === this.cursor;
      const [oldEpoch, oldSequence] = split(this.cursor);
      const [epoch, sequence] = split(delta.cursor);
      // Multiple cancellation watches can finish in a different order than they started.
      if (this.retiredEpochs.has(epoch)) return false;
      if (!currentReset && epoch === oldEpoch && /^\d+$/.test(sequence) && /^\d+$/.test(oldSequence) && BigInt(sequence) <= BigInt(oldSequence)) return false;
      if (epoch !== oldEpoch) this.retiredEpochs.add(oldEpoch);
    }
    if (!delta || delta.reset) this.ready.clear();
    this.cursor = delta?.cursor || "";
    if (!delta) return true;
    for (const id of delta.remove) this.ready.delete(id);
    for (const job of delta.upsert) this.ready.set(job.jobId, job);
    return true;
  }
}
