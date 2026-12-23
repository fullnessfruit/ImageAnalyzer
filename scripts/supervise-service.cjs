// Supervise only long-running npm services. Registration, tests and sample replay finish normally.
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {setTimeout: delay} = require('node:timers/promises');
const {runtimePath} = require('./vision-node.cjs');
const {cpuCapacity} = require('../server/src/inference-capacity');
const os = require('node:os');

async function main() {
  const [, , service, ...args] = process.argv;
  const entries = {worker: 'server/dist/worker.js', server: 'server/dist/index.js', status: 'scripts/worker-status.cjs'};
  if (!Object.hasOwn(entries, service)) throw new Error('Unknown ImageAnalyzer service');
  const stop = new AbortController();
  let active;
  const shutdown = () => {
    stop.abort();
    if (active) active.kill('SIGTERM');
  };
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
  if (process.platform !== 'win32') process.once('SIGUSR2', shutdown); // nodemon reload

  async function run(executable, arguments_) {
    const env = {...process.env};
    if (service !== 'status' && !env.UV_THREADPOOL_SIZE) env.UV_THREADPOOL_SIZE = String(cpuCapacity(os.availableParallelism()).poolSize);
    active = spawn(executable, arguments_, {stdio: 'inherit', env});
    try {
      const [code, signal] = await once(active, 'exit');
      return code ?? signal;
    } finally { active = undefined; }
  }

  while (!stop.signal.aborted) {
    try {
      let buildCode = service === 'status' ? 0 :
        await run(process.execPath, ['server/native/build.cjs', '--if-missing']);
      if (stop.signal.aborted) break;
      if (service !== 'status' && !buildCode)
        buildCode = await run(process.execPath, [require.resolve('typescript/bin/tsc'), '-p', 'server/tsconfig.json']);
      if (stop.signal.aborted) break;
      const code = buildCode || await run(service === 'status' ? process.execPath : runtimePath(), [entries[service], ...args]);
      if (stop.signal.aborted) break;
      console.log(`[${new Date().toISOString()}] ${service} exited (${code}). Retrying in 10 minutes.`);
    } catch (error) {
      if (stop.signal.aborted) break;
      console.error(`[${new Date().toISOString()}] ${service} launch failed: ${error.message}. Retrying in 10 minutes.`);
    }
    try { await delay(600_000, undefined, {signal: stop.signal}); }
    catch (error) { if (!stop.signal.aborted) throw error; }
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
