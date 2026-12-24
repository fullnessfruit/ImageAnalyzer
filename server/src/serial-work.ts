/** Serialize shared-state updates without blocking unrelated keys. Failed work releases the lock. */
export class SerialWork {
  private tails = new Map<string, Promise<unknown>>();

  async run<T>(key: string, work: () => Promise<T>): Promise<T> {
    const previous = this.tails.get(key) || Promise.resolve();
    const next = previous.catch(() => {}).then(work);
    this.tails.set(key, next);
    try { return await next; }
    finally { if (this.tails.get(key) === next) this.tails.delete(key); }
  }
}
