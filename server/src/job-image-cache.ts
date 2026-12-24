/** A job may contain different URLs that return identical image bytes. Cache only successful inference. */
export class JobImageCache<T> {
  private readonly analyzed = new Map<string, { result: T; sourceUrl: string }>();
  private readonly pending = new Map<string, { result: Promise<T>; sourceUrl: string }>();

  async getOrAnalyze(
    imageSha256: string,
    imageUrl: string,
    analyze: () => Promise<T>,
  ): Promise<{ result: T; reusedFromImageUrl?: string }> {
    const previous = this.analyzed.get(imageSha256);
    if (previous) return { result: previous.result, reusedFromImageUrl: previous.sourceUrl };

    const running = this.pending.get(imageSha256);
    if (running) return { result: await running.result, reusedFromImageUrl: running.sourceUrl };
    const promise = Promise.resolve().then(analyze);
    this.pending.set(imageSha256, { result: promise, sourceUrl: imageUrl });
    try {
      const result = await promise;
      this.analyzed.set(imageSha256, { result, sourceUrl: imageUrl });
      return { result };
    } finally { this.pending.delete(imageSha256); }
  }
}

export interface CacheWindow { since: number; until: number; }

/** Reuse a successful result for the same URL and analysis inputs across broker jobs. */
export class TimedImageResultCache<T> {
  private readonly entries = new Map<string, {
    url: string;
    result: T;
    imageSha256: string;
    bytes: number;
    expiresAt: number;
    brokerKey?: string;
  }>();
  private readonly byUrl = new Map<string, Set<string>>();

  private remove(key: string) {
    const entry = this.entries.get(key);
    if (!entry) return;
    this.entries.delete(key);
    const keys = this.byUrl.get(entry.url)!;
    keys.delete(key);
    if (!keys.size) this.byUrl.delete(entry.url);
  }

  /** A prefetch hint only; actual reuse still requires the full analysis key. */
  hasFreshUrl(url: string): boolean {
    for (const key of this.byUrl.get(url) || []) {
      if (this.entries.get(key)!.expiresAt > this.now()) return true;
      this.remove(key);
    }
    return false;
  }

  private probeOffset = 0;

  probeKeys(limit: number): string[] {
    const keys = [...new Set([...this.entries.values()].map(entry => entry.brokerKey).filter((key): key is string => !!key))];
    if (keys.length <= limit) return keys;
    const result = Array.from({length: limit}, (_, index) => keys[(this.probeOffset + index) % keys.length]);
    this.probeOffset = (this.probeOffset + limit) % keys.length;
    return result;
  }

  sync(windows: Record<string, CacheWindow>): void {
    for (const [key, entry] of this.entries) {
      const window = entry.brokerKey && windows[entry.brokerKey];
      if (!window) continue;
      if (entry.expiresAt <= window.since) this.remove(key);
      else entry.expiresAt = window.until;
    }
  }

  constructor(private readonly ttlMs = 7 * 24 * 60 * 60 * 1000, private readonly now = Date.now) {}

  get(url: string, analysisKey: string): { result: T; imageSha256: string; bytes: number } | undefined {
    const key = JSON.stringify([url, analysisKey]);
    const entry = this.entries.get(key);
    if (!entry) return undefined;
    if (entry.expiresAt <= this.now()) {
      this.remove(key);
      return undefined;
    }
    return { result: entry.result, imageSha256: entry.imageSha256, bytes: entry.bytes };
  }

  set(url: string, analysisKey: string, result: T, imageSha256: string, bytes: number, brokerKey?: string, window?: CacheWindow): void {
    const key = JSON.stringify([url, analysisKey]);
    this.entries.set(key, {
      url, result, imageSha256, bytes, brokerKey, expiresAt: window?.until ?? this.now() + this.ttlMs,
    });
    const keys = this.byUrl.get(url) || new Set<string>();
    keys.add(key);
    this.byUrl.set(url, keys);
  }

  prune(): void {
    const now = this.now();
    for (const [key, entry] of this.entries) {
      if (entry.expiresAt <= now) this.remove(key);
    }
  }
}
