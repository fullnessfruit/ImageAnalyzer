const test = require('node:test');
const assert = require('node:assert/strict');
const {AdaptiveInference} = require('../server/dist/adaptive-inference');
const GiB = 1024 ** 3;

function frame(at, changes = {}) {
  return {at, totalMemoryBytes:64*GiB, availableMemoryBytes:16*GiB, processRssBytes:2*GiB,
    cpuBusyPercent:100, processCpuPercent:100, otherCpuPercent:0, windowsAgeMs:0,
    windows:{at:String(at), memory:{availableBytes:16*GiB, committedBytes:50*GiB, commitLimitBytes:90*GiB,
      standbyBytes:12*GiB, cacheResidentBytes:GiB, pageReadsPerSec:0, pagesInputPerSec:0, pagesOutputPerSec:0},
      cache:{copyReadsPerSec:100, copyReadHitsPercent:100, dataMapsPerSec:0, dataMapHitsPercent:null},
      disk:{readsPerSec:0,busyPercent:0},gpus:[],nvidiaGpus:[],errors:[],collectorMs:30}, ...changes};
}
const advance = (controller, from, count, change = () => ({})) => {
  for(let i=1;i<=count;i++) controller.update(frame(from+i*2000, change(i)), true);
};

test('busy CPU from our own work can ramp up; other work yields and later recovers', () => {
  const c=new AdaptiveInference(6,24,4,true);
  advance(c,0,9);
  assert.equal(c.concurrency,4);
  advance(c,18000,4,()=>({otherCpuPercent:95,processCpuPercent:5}));
  assert.equal(c.concurrency,1);
  advance(c,26000,12);
  assert.ok(c.concurrency>=3);
});

test('idle or missing observations never cause unobserved growth', () => {
  const c=new AdaptiveInference(6,24,4,true);
  for(let t=2000;t<=20000;t+=2000)c.update(frame(t), false);
  assert.equal(c.concurrency,1);
  advance(c,20000,6,()=>({windows:null,windowsAgeMs:null}));
  assert.equal(c.concurrency,1);
  advance(c,32000,6,()=>({windowsAgeMs:60000}));
  assert.equal(c.concurrency,1);
});

test('falling memory or exhausted commit headroom backs off and can recover', () => {
  const c=new AdaptiveInference(6,24,4,true);
  advance(c,0,9);
  c.observeMemory(2*GiB,3*GiB);
  c.update(frame(20000,{availableMemoryBytes:0.2*GiB}),true);
  assert.equal(c.concurrency,1);
  advance(c,20000,9);
  assert.ok(c.concurrency>=3);
  const s=frame(40000);s.windows.memory.committedBytes=s.windows.memory.commitLimitBytes;
  c.update(s,true);
  assert.equal(c.concurrency,1);
});

test('reclaimable standby is not counted a second time as extra free RAM', () => {
  const c=new AdaptiveInference(6,24,4,true);c.concurrency=3;c.observeMemory(0,2*GiB);
  for(const t of [2000,4000]){const s=frame(t,{availableMemoryBytes:1.1*GiB});s.windows.memory.standbyBytes=GiB;c.update(s,true);}
  assert.ok(c.concurrency<3);
});

test('cold file reads with ample memory do not falsely imply memory shortage', () => {
  const c=new AdaptiveInference(6,24,4,true);
  for(let t=2000;t<=18000;t+=2000){const s=frame(t);s.windows.memory.pageReadsPerSec=10000;
    s.windows.disk={readsPerSec:10000,busyPercent:100};c.update(s,true);}
  assert.equal(c.concurrency,4);
});

test('cache loss together with misses and busy disk yields, then restores speed', () => {
  const c=new AdaptiveInference(6,24,4,true);advance(c,0,9);
  const loss=frame(20000);loss.windows.memory.standbyBytes=6*GiB;
  loss.windows.cache.copyReadHitsPercent=10;loss.windows.disk={readsPerSec:10000,busyPercent:100};
  c.update(loss,true);c.update({...loss,at:22000,windowsAgeMs:2000},true);
  assert.ok(c.concurrency<4);assert.equal(c.decision.reason,'file-cache-pressure');
  advance(c,22000,12);
  assert.ok(c.concurrency>=4);
});

test('a busy GPU with occupied VRAM gets room; idle allocated VRAM does not prevent recovery', () => {
  const c=new AdaptiveInference(6,24,4,true);advance(c,0,12);assert.equal(c.concurrency,5);
  for(const t of [26000,28000]){const s=frame(t);s.windows.nvidiaGpus=[{id:'test',busyPercent:100,totalBytes:8*GiB,usedBytes:7.9*GiB}];c.update(s,true);}
  assert.ok(c.concurrency<=3);
  for(let t=30000;t<=52000;t+=2000){const s=frame(t);s.windows.nvidiaGpus=[{id:'test',busyPercent:0,totalBytes:8*GiB,usedBytes:7.9*GiB}];c.update(s,true);}
  assert.ok(c.concurrency>=5);
});

test('unavailable VRAM capacity and inactive cache reads stay unknown, not invented ratios', () => {
  const c=new AdaptiveInference(4,16,4,true);
  for(let t=2000;t<=18000;t+=2000){const s=frame(t);s.windows.nvidiaGpus=[{id:'test',busyPercent:null,totalBytes:null,usedBytes:null}];
    s.windows.cache={copyReadsPerSec:0,copyReadHitsPercent:null,dataMapsPerSec:0,dataMapHitsPercent:null};c.update(s,true);}
  assert.equal(c.concurrency,4);assert.equal(c.decision.pressure,0);
});

test('critical RAM or commit shortage pauses admissions and recovers from fresh headroom', () => {
  const c=new AdaptiveInference(6,24,4,true);c.observeMemory(0,GiB);
  assert.equal(c.admissionLimit(0.1*GiB,2*GiB),0);
  assert.equal(c.admissionLimit(16*GiB,2*GiB,0),0);
  assert.equal(c.admissionLimit(16*GiB,2*GiB),1);
});
