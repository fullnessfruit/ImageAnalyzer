interface Prefetched {
  controller: AbortController;
  result: Promise<Buffer | null>;
  reserved: number;
}

/** Speculation downloads bytes only. It never claims a job or starts inference. */
export class ImagePrefetch {
  private entries = new Map<string, Prefetched>();
  private consumed = new Set<string>();
  constructor(private readonly fetch: (url: string, signal: AbortSignal) => Promise<Buffer | null>,
    private readonly maxImageBytes: number) {}

  prime(urls: string[], slots: number, budgetBytes: number) {
    const wanted = new Set(urls);
    for (const url of this.consumed) if (!wanted.has(url)) this.consumed.delete(url);
    let reserved = 0, count = 0;
    for (const [url, entry] of this.entries) {
      if (!wanted.has(url) || count >= slots || reserved + entry.reserved > budgetBytes) {
        this.entries.delete(url); entry.controller.abort();
      } else { reserved += entry.reserved; count++; }
    }
    for (const url of wanted) {
      if (count >= slots || reserved + this.maxImageBytes > budgetBytes) break;
      if (this.entries.has(url) || this.consumed.has(url)) continue;
      const controller = new AbortController();
      const entry: Prefetched = { controller, reserved: this.maxImageBytes, result: Promise.resolve(null) };
      entry.result = Promise.resolve().then(() => this.fetch(url, controller.signal)).then(buffer => {
        if (buffer && buffer.length > this.maxImageBytes) return null;
        entry.reserved = buffer?.length ?? 0;
        return buffer;
      }).catch(() => null); // A speculative failure never poisons the real download.
      this.entries.set(url, entry);
      reserved += this.maxImageBytes; count++;
    }
  }

  async take(url: string, signal?: AbortSignal): Promise<Buffer | null> {
    signal?.throwIfAborted();
    this.consumed.add(url);
    const entry = this.entries.get(url);
    if (!entry) return null;
    this.entries.delete(url);
    const abort = () => entry.controller.abort(signal?.reason);
    signal?.addEventListener('abort', abort, {once:true});
    try { const buffer = await entry.result; signal?.throwIfAborted(); return buffer; }
    finally { signal?.removeEventListener('abort', abort); }
  }

  clear() { this.prime([], 0, 0); }
  get size() { return this.entries.size; }
}
