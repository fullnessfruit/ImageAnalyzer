import { AsyncLocalStorage } from "node:async_hooks";

// Keep concurrent HTTP/manual analyses outside the worker's cancellation scope.
const current = new AsyncLocalStorage<AbortSignal>();
export const jobSignal = () => current.getStore();
export const checkCancellation = () => jobSignal()?.throwIfAborted();
export const withCancellationSignal = <T>(signal: AbortSignal, run: () => Promise<T>): Promise<T> => current.run(signal, run);

export async function runCancellable<T>(
  watch: ((active: () => boolean) => Promise<{ cancelled: boolean }>) | undefined, run: () => Promise<T>,
): Promise<T> {
  if (!watch) return run();
  const controller = new AbortController();
  let finished = false;
  const monitor = async () => {
    while (!finished) {
      try {
        const reply = await watch(() => !finished);
        if (finished) return;
        if (reply.cancelled) {
          controller.abort(new JobCancelled());
          return;
        }
      } catch {
        // A broken watch is not a cancellation. The broker still checks the upload.
        if (!finished) await new Promise(resolve => setTimeout(resolve, 2000));
      }
    }
  };
  void monitor();
  try {
    return await current.run(controller.signal, async () => {
      const value = await run();
      checkCancellation();
      return value;
    });
  } finally {
    finished = true;
  }
}

export class JobCancelled extends Error {}
