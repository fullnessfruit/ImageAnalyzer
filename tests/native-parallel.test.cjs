const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const root = path.resolve(__dirname,'..');
const available = fs.existsSync(path.join(root,'server/native',`vision-${process.platform}-${process.arch}.node`));

test('CPU session concurrent runs keep variable-shape outputs isolated and cancel only one run', {skip:!available || !fs.existsSync(path.join(root,'models/ocr-rec-ja.onnx')),timeout:60000}, async () => {
  const {InferenceSession,native}=require('../server/dist/native-runtime');
  const session=await InferenceSession.create(path.join(root,'models/ocr-rec-ja.onnx'),{intraOpNumThreads:1});
  const source=width=>Float32Array.from({length:3*48*width},(_,i)=>Math.sin(i*0.013));
  const small=source(64),wide=source(96);
  const run=(data,width)=>native.run(session.model.session,data,[1,3,48,width]);
  const plain=await run(small,64).result, other=await run(wide,96).result;
  const equal=(actual,expected)=>{
    assert.deepEqual(Object.keys(actual),Object.keys(expected));
    for(const name of Object.keys(expected)){
      assert.deepEqual(actual[name].dims,expected[name].dims);
      assert.deepEqual(actual[name].data,expected[name].data);
    }
  };
  try {
    const results=await Promise.all(Array.from({length:6},(_,i)=>run(i%2?wide:small,i%2?96:64).result));
    results.forEach((result,i)=>equal(result,i%2?other:plain));
    const cancelled=run(source(1200),1200), healthy=run(small,64);
    const rejected=assert.rejects(cancelled.result);
    native.terminate(cancelled.token);
    await rejected;equal(await healthy.result,plain);
  } finally {await session.release();}
});

test('parallel candidate writers enforce per-name caps and embedding deduplication', {skip:!available}, async () => {
  const sharp=require('sharp');
  const {initDB,countCandidates}=require('../server/dist/db');
  const {collectCandidate}=require('../server/dist/candidates');
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'image-candidate-test-'));
  const db=initDB(path.join(dir,'db'));
  try {
    const crop=await sharp({create:{width:8,height:8,channels:3,background:'#ffffff'}}).png().toBuffer();
    const common={dataDir:dir,kind:'face',space:'arcface',crop,score:0.8,source:'test',config:{enabled:true,maxPerName:1,dedupThreshold:0.99}};
    await Promise.all([
      collectCandidate({...common,name:'cap',embedding:new Float32Array([1,0])}),
      collectCandidate({...common,name:'cap',score:0.9,embedding:new Float32Array([0,1])}),
      collectCandidate({...common,name:'other',embedding:new Float32Array([1,0])}),
    ]);
    assert.equal(countCandidates('face','cap'),1);assert.equal(countCandidates('face','other'),1);
    const duplicate={...common,name:'dedup',embedding:new Float32Array([1,0]),config:{...common.config,maxPerName:10}};
    await Promise.all([collectCandidate(duplicate),collectCandidate({...duplicate,score:0.9})]);
    assert.equal(countCandidates('face','dedup'),1);
  } finally {db.close();fs.rmSync(dir,{recursive:true,force:true});}
});
