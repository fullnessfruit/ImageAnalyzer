const test = require('node:test');
const assert = require('node:assert/strict');
const {SerialWork} = require('../server/dist/serial-work');
const {WorkerQueue} = require('../server/dist/worker-queue');
const {dispatchWork} = require('../server/dist/worker-dispatch');
const {ImagePrefetch} = require('../server/dist/image-prefetch');
const turn = () => new Promise(resolve => setImmediate(resolve));
async function until(check) {
  const end = Date.now() + 2000;
  while (!check()) { if (Date.now() > end) throw new Error('condition timed out'); await new Promise(resolve => setTimeout(resolve, 2)); }
}

test('a failed state update releases its key while unrelated keys proceed', async () => {
  const gate = new SerialWork(), release = Promise.withResolvers(), events = [];
  const a = gate.run('same', async () => { events.push('a'); await release.promise; throw new Error('failed'); });
  const failure = assert.rejects(a, /failed/);
  const b = gate.run('same', async () => events.push('b'));
  const c = gate.run('other', async () => events.push('c'));
  await c; assert.deepEqual(events, ['a', 'c']);
  release.resolve(); await failure; await b;
  assert.deepEqual(events, ['a', 'c', 'b']);
});

test('queue references resolve before removals and OCR/image companions stay in one bundle', () => {
  const queue = new WorkerQueue();
  const ocr = {jobId:'ocr-a',relatedJobId:'image-a',createdAt:'2026-01-01'}, image = {jobId:'image-a',relatedJobId:'ocr-a'};
  queue.receive({queueSync:{reset:true,upsert:[ocr,image],remove:[],cursor:'epoch/ocr,image/1'}});
  queue.receive({jobs:[{jobId:'ocr-a',queueRef:'ocr-a'},{jobId:'image-a',queueRef:'image-a'}],queueSync:{reset:false,upsert:[],remove:['ocr-a','image-a'],cursor:'epoch/ocr,image/2'}});
  assert.deepEqual(queue.takeBundle().map(job => job.jobId), ['ocr-a','image-a']);
  assert.equal(queue.takeBundle(), null);
  assert.deepEqual(queue.upcoming(10), []);
  // A delayed cancellation watch must not resurrect a leased or removed job.
  queue.receive({queueSync:{reset:true,upsert:[ocr,image],remove:[],cursor:'epoch/ocr,image/1'}});
  assert.equal(queue.cursor, 'epoch/ocr,image/2');
  assert.deepEqual(queue.upcoming(10), []);
  queue.receive({queueSync:{reset:true,upsert:[],remove:[],cursor:'new/ocr,image/1'}});
  queue.receive({queueSync:{reset:true,upsert:[ocr],remove:[],cursor:'epoch/ocr,image/3'}});
  assert.deepEqual(queue.upcoming(10), []);
});

test('dispatcher increases and reduces lanes without claiming work to sit idle', async () => {
  let capacity = 1, claims = 0;
  const releases = Array.from({length:3}, () => Promise.withResolvers());
  const started = [];
  const done = dispatchWork({capacity:()=>capacity,refreshMs:5,
    claim:async()=>++claims <= 3 ? claims - 1 : null,
    run:async index=>{started.push(index);await releases[index].promise;return true;}});
  await until(()=>started.length===1); assert.equal(claims,1);
  capacity=2; await until(()=>started.length===2); assert.equal(claims,2);
  capacity=1; releases[0].resolve(); await turn(); assert.equal(claims,2);
  releases[1].resolve(); await until(()=>started.length===3);
  releases[2].resolve(); await done;
  assert.equal(claims,4);
});

test('a compacted queue accepts a fresh paginated reset with a lower first-page cursor', () => {
  const queue=new WorkerQueue();
  queue.receive({queueSync:{reset:true,upsert:[{jobId:'obsolete'}],remove:[],cursor:'epoch/ocr/20'}});
  assert.equal(queue.receive({queueSync:{reset:true,upsert:[{jobId:'old-ready'}],remove:[],cursor:'epoch/ocr/5'}},'epoch/ocr/20'),true);
  assert.equal(queue.cursor,'epoch/ocr/5');
  assert.equal(queue.receive({queueSync:{reset:false,upsert:[{jobId:'late-watch'}],remove:[],cursor:'epoch/ocr/25'}},'epoch/ocr/20'),false);
  assert.equal(queue.cursor,'epoch/ocr/5');
  queue.receive({queueSync:{reset:false,upsert:[{jobId:'new-ready'}],remove:[],cursor:'epoch/ocr/30'}},'epoch/ocr/5');
  assert.deepEqual(queue.upcoming(10).map(job=>job.jobId).sort(),['new-ready','old-ready']);
  assert.equal(queue.receive({queueSync:{reset:true,upsert:[{jobId:'obsolete'}],remove:[],cursor:'epoch/ocr/5'}},'epoch/ocr/20'),false);
  assert.equal(queue.cursor,'epoch/ocr/30');
  queue.reported(2000);queue.reported(1000);
  assert.equal(queue.nextCheck(2000),62000);
});

test('a claim failure drains already running work before returning', async () => {
  const release=Promise.withResolvers();let calls=0,finished=false,returned=false;
  const done=dispatchWork({capacity:()=>2,claim:async()=>{if(calls++)throw new Error('offline');return 1;},
    run:async()=>{await release.promise;finished=true;return true;}}).finally(()=>{returned=true;});
  const failure=assert.rejects(done,/offline/);
  await turn();assert.equal(returned,false);
  release.resolve();await failure;assert.equal(finished,true);
});

test('new work hints fill a free lane while an earlier job is still running', async () => {
  const release=Promise.withResolvers();let hint=false,available=[1],started=[];
  const done=dispatchWork({capacity:()=>2,refreshMs:5,
    takeWorkHint:()=>{const value=hint;hint=false;return value;},
    claim:async()=>available.shift()??null,
    run:async id=>{started.push(id);if(id===1)await release.promise;return true;}});
  await until(()=>started.length===1);
  available.push(2);hint=true;
  await until(()=>started.length===2);
  release.resolve();await done;
});

test('prefetch overlaps current work, bounds bytes and transfers cancellation to its consumer', async () => {
  const requests=[];
  const cache=new ImagePrefetch((url,signal)=>{
    const pending=Promise.withResolvers();requests.push({url,signal,pending});
    signal.addEventListener('abort',()=>pending.reject(signal.reason),{once:true});return pending.promise;
  },100);
  cache.prime(['next-a','next-b','next-c'],3,200);
  await turn();assert.deepEqual(requests.map(x=>x.url),['next-a','next-b']);
  requests[0].pending.resolve(Buffer.from('prepared'));
  assert.equal((await cache.take('next-a')).toString(),'prepared');
  cache.prime(['next-a','next-b','next-c'],2,200);await turn();
  assert.equal(requests.filter(x=>x.url==='next-a').length,1);
  const cancelled=new AbortController();
  const waiting=assert.rejects(cache.take('next-b',cancelled.signal),/cancelled/);
  cancelled.abort(new Error('cancelled'));await waiting;
  assert.equal(requests[1].signal.aborted,true);
  cache.prime(['next-c'],0,0);await turn();
  assert.equal(requests[2].signal.aborted,true);assert.equal(cache.size,0);
});

test('speculation failure falls back without caching a failure as image data', async () => {
  const cache=new ImagePrefetch(async()=>{throw new Error('offline');},100);
  cache.prime(['future'],1,100);await turn();
  assert.equal(await cache.take('future'),null);cache.clear();
});
