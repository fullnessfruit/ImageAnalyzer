const test=require('node:test');
const assert=require('node:assert/strict');
const {promisify}=require('node:util');
const {execFile}=require('node:child_process');
const path=require('node:path');
for(const mode of ['success','cancel','retired'])test(`worker parallel jobs, image order and OCR companion handling: ${mode}`,async()=>{
  const {stdout}=await promisify(execFile)(process.execPath,[path.join(__dirname,'helpers/worker-harness.cjs'),mode],{timeout:15000});
  assert.match(stdout,new RegExp('HARNESS_OK '+mode));
});
