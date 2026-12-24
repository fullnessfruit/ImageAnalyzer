const test = require('node:test');
const assert = require('node:assert/strict');
const {executionProfile, InferenceQueue, parallelTasks} = require('../server/dist/inference-scheduling');
const {runCancellable, JobCancelled, jobSignal} = require('../server/dist/job-cancellation');
const turn = () => new Promise(resolve => setImmediate(resolve));
const deferred = () => Promise.withResolvers();

test('hardware, the native work pool and an explicit override bound the controller', () => {
  const GiB = 1024 ** 3;
  assert.equal(executionProfile(2, 4 * GiB).threads, 1);
  assert.equal(executionProfile(2, 4 * GiB).maximum, 2);
  assert.equal(executionProfile(8, 8 * GiB).maximum, 2);
  assert.equal(executionProfile(24, 64 * GiB).maximum, 3);
  assert.equal(executionProfile(24, 64 * GiB, 'auto', 7).maximum, 6);
  assert.equal(executionProfile(24, 4 * GiB, 'auto', 7).maximum, 6);
  assert.equal(executionProfile(24, 64 * GiB, '1').maximum, 1);
  assert.equal(executionProfile(2, 4 * GiB, '3').maximum, 2);
  assert.throws(() => executionProfile(24, 64 * GiB, '0'), /IMAGEANALYZER_PARALLELISM/);
});

test('same-session CPU calls overlap within the shared budget', async () => {
  const queue = new InferenceQueue(() => 2);
  const model = {};
  const release = deferred();
  const started = [];
  const a = queue.run(model, async () => { started.push('a'); await release.promise; return 'a'; });
  const b = queue.run(model, async () => { started.push('b'); await release.promise; return 'b'; });
  const c = queue.run({}, async () => { started.push('c'); return 'c'; });
  await turn();
  assert.deepEqual(started, ['a', 'b']);
  assert.equal(queue.activeCount, 2);
  release.resolve();
  assert.deepEqual(await Promise.all([a, b, c]), ['a', 'b', 'c']);
});

test('admission preserves the callers cancellation scope when another job drains the queue', async () => {
  const {withCancellationSignal} = require('../server/dist/job-cancellation');
  let limit = 0;
  const queue = new InferenceQueue(() => limit);
  const a = new AbortController(), b = new AbortController();
  const first = withCancellationSignal(a.signal, () => queue.run({}, async () => jobSignal()));
  const unscoped = queue.run({}, async () => jobSignal());
  limit = 2;
  await withCancellationSignal(b.signal, async () => queue.refresh());
  assert.equal(await first, a.signal);
  assert.equal(await unscoped, undefined);
});

test('a queued cancellation never starts inference or blocks later jobs', async () => {
  const queue = new InferenceQueue(() => 1);
  const release = deferred();
  const first = queue.run({}, () => release.promise);
  const abort = new AbortController();
  let ran = false;
  const cancelled = assert.rejects(queue.run({}, async () => { ran = true; }, abort.signal), /cancelled/);
  const third = queue.run({}, async () => 'next');
  abort.abort(new Error('cancelled'));
  await cancelled;
  release.resolve();
  await first;
  assert.equal(await third, 'next');
  assert.equal(ran, false);
});

test('memory pressure reduces new admissions and failure releases its slot', async () => {
  let limit = 2;
  const queue = new InferenceQueue(() => limit);
  const a = deferred(), b = deferred();
  const p1 = queue.run({}, () => a.promise);
  const p2 = queue.run({}, () => b.promise);
  let started = false;
  const p3 = queue.run({}, async () => { started = true; return 3; });
  limit = 1;
  a.resolve();
  await p1;
  await turn();
  assert.equal(started, false);
  const failed = assert.rejects(p2, /model failed/);
  b.reject(new Error('model failed'));
  await failed;
  assert.equal(await p3, 3);
});

test('parallel branches preserve input order and drain started work on failure', async () => {
  const release = deferred();
  let drained = false, extra = false, returned = false;
  const error = new Error('failed');
  const result = parallelTasks([
    async () => { throw error; },
    async () => { await release.promise; drained = true; },
    async () => { extra = true; },
  ], 2).catch(err => { returned = true; throw err; });
  const failed = assert.rejects(result, err => err === error);
  await turn();
  assert.equal(returned, false);
  release.resolve();
  await failed;
  assert.equal(drained, true);
  assert.equal(extra, false);
  assert.deepEqual(await parallelTasks([async () => { await turn(); return 'first'; }, async () => 'second'], 2), ['first', 'second']);
});

test('one job cancelling does not cancel another job waiting for the same model', async () => {
  const queue = new InferenceQueue(() => 1);
  const model = {};
  const watch = deferred();
  const started = deferred();
  const cancelled = runCancellable(() => watch.promise, async () => {
    const signal = jobSignal();
    return queue.run(model, () => new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), {once:true});
      started.resolve();
    }), signal);
  });
  const failure = assert.rejects(cancelled, JobCancelled);
  await started.promise;
  const healthy = queue.run(model, async () => 'healthy');
  watch.resolve({cancelled:true});
  await failure;
  assert.equal(await healthy, 'healthy');
});

test('a memory pause admits nothing, remains cancellable, and resumes on refresh', async () => {
  let limit=0;
  const queue=new InferenceQueue(()=>limit);
  let ran=0;
  const abort=new AbortController();
  const cancelled=assert.rejects(queue.run({}, async()=>{ran++;},abort.signal), /cancelled/);
  const waiting=queue.run({},async()=>{ran++;return 'resumed';});
  await turn();assert.equal(ran,0);
  abort.abort(new Error('cancelled'));await cancelled;
  limit=1;queue.refresh();
  assert.equal(await waiting,'resumed');assert.equal(ran,1);
});

test('a branch failure cancels siblings waiting through a memory pause', async () => {
  const queue=new InferenceQueue(()=>0);
  let ran=false;
  await assert.rejects(parallelTasks([
    async()=>{throw new Error('branch failed');},
    async()=>queue.run({},async()=>{ran=true;},jobSignal()),
  ],2),/branch failed/);
  assert.equal(queue.pending,0);assert.equal(ran,false);
});

test('a paused CLI stays alive until fresh observations resume its queued work', async () => {
  const {execFile} = require('node:child_process');
  const {promisify} = require('node:util');
  const {stdout} = await promisify(execFile)(process.execPath, ['-e', `
    const {ResourceMonitor}=require('./server/dist/resource-monitor');
    const {InferenceQueue}=require('./server/dist/inference-scheduling');
    const monitor=new ResourceMonitor();monitor.start(()=>{});
    let limit=0;
    const queue=new InferenceQueue(()=>limit,undefined,undefined,n=>monitor.keepAlive(n>0));
    queue.run({},async()=>process.stdout.write('resumed')).finally(()=>monitor.stop());
    setTimeout(()=>{limit=1;queue.refresh();},100).unref();
  `], {cwd: require('node:path').resolve(__dirname, '..'), timeout:10000});
  assert.equal(stdout,'resumed');
});
