const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const http=require('node:http');
const {once}=require('node:events');
const {MODELS,OCR_MODEL_NAMES,ensureModelsDownloaded}=require('../server/dist/model-downloader');
const {inferenceProfile}=require('../server/dist/inference-scheduling');

test('model downloads overlap and a truncated transfer never publishes a partial model', {skip:inferenceProfile.maximum<2,timeout:10000}, async()=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'image-model-download-'));
  const selected=['ocr-det','ocr-rec-ja'];
  const originals=selected.map(name=>MODELS[name].url);
  const replies=[];
  const server=http.createServer((request,response)=>{
    replies.push({request,response});
    if(replies.length!==2)return;
    for(const {request,response} of replies){
      if(request.url==='/bad'){
        response.writeHead(200,{'Content-Length':'100'});response.write('truncated');
        setImmediate(()=>response.destroy());
      }else response.end('complete-model');
    }
  });
  server.listen(0,'127.0.0.1');await once(server,'listening');
  try{
    for(const name of OCR_MODEL_NAMES)if(!selected.includes(name))fs.writeFileSync(path.join(dir,MODELS[name].filename),'present');
    selected.forEach((name,i)=>MODELS[name].url=`http://127.0.0.1:${server.address().port}/${i?'bad':'good'}`);
    await ensureModelsDownloaded(dir,true);
    assert.equal(replies.length,2);
    assert.equal(fs.readFileSync(path.join(dir,MODELS['ocr-det'].filename),'utf8'),'complete-model');
    assert.equal(fs.existsSync(path.join(dir,MODELS['ocr-rec-ja'].filename)),false);
    assert.equal(fs.readdirSync(dir).some(file=>file.endsWith('.part')),false);
  }finally{
    selected.forEach((name,i)=>MODELS[name].url=originals[i]);
    server.closeAllConnections();await new Promise(resolve=>server.close(resolve));
    fs.rmSync(dir,{recursive:true,force:true});
  }
});
