/** Claim only when a lane is available; related OCR/image jobs occupy one lane together. */
export async function dispatchWork<T>(options: {
  capacity: () => number;
  claim: () => Promise<T | null>;
  run: (work: T) => Promise<boolean>;
  takeWorkHint?: () => boolean;
  refreshMs?: number;
}): Promise<void> {
  const active = new Set<Promise<void>>();
  let empty = false, failed = false;
  let failure: { error: unknown } | undefined;
  try {
    while (!failed && (!empty || active.size)) {
      while (!empty && !failed && active.size < options.capacity()) {
        const work = await options.claim();
        if (work === null) { empty = true; break; }
        let task: Promise<void>;
        task = Promise.resolve().then(() => options.run(work)).then(ok => { if (!ok) failed = true; }, error => {
          failed = true; failure ??= { error };
        }).finally(() => active.delete(task));
        active.add(task);
      }
      if (empty && !failed && options.takeWorkHint?.()) empty = false;
      if ((empty || failed) && !active.size) break;
      if (!empty && !failed && active.size < options.capacity()) continue;
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([...active, new Promise<void>(resolve => {
          timer = setTimeout(resolve, options.refreshMs ?? 2000);
        })]);
      } finally { if (timer) clearTimeout(timer); }
    }
  } finally { await Promise.all(active); }
  if (failure) throw failure.error;
}
