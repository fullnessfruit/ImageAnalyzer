// Exercise the actual worker orchestration with an in-memory broker and models.
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const mode = process.argv[2];
const stub = (name, exports) => {
  const filename = require.resolve(path.join(root, name));
  require.cache[filename] = {id:filename,filename,loaded:true,exports};
};
const scheduling = require('../../server/dist/inference-scheduling');
const {jobSignal} = require('../../server/dist/job-cancellation');
const pause = (ms, signal) => new Promise((resolve,reject) => {
  signal?.throwIfAborted();
  const abort=()=>{clearTimeout(timer);reject(signal.reason);};
  const timer=setTimeout(()=>{signal?.removeEventListener('abort',abort);resolve();},ms);
  signal?.addEventListener('abort',abort,{once:true});
});
const reports=[], releases=[], analyzed=[], downloads=[], events=[];
const active = new Set();let overlap=false, claims=0, waits=0;
const url = name => `https://pbs.twimg.com/media/${name}`;
const make = (id,kind,images,related) => ({jobId:id,kind,imageUrls:images.map(url),relatedJobId:related,
  postUrl:`https://x.com/test/status/${id}`,restId:id,createdAt:'2026-01-01T00:00:00Z',names:['registered'],searchStrings:id==='ocr-a'?'hit':'miss'});
const a=make('ocr-a','ocr',['a1','a2','a1-copy'],'image-a');
if(mode==='cancel')a.cancelToken='cancel-a';
const bundles=[[a,make('image-a','image',['a1'],'ocr-a')],
  [make('ocr-b','ocr',['b1'],'image-b'),make('image-b','image',['b1'],'ocr-b')]];
class WorkerConnection {
  constructor(){this.socket={live:true};}
  async connect(){}
  takeWorkHint(){return false;}
  async wait(){
    if(++waits===1)return;
    try {
      assert.ok(downloads.includes('future'));
      assert.ok(!analyzed.includes('future'));
      assert.equal(events.includes('image:a1'),mode==='retired');
      assert.ok(events.indexOf('reported:ocr-b')<events.indexOf('image:b1'));
      assert.equal(releases.length,0);
      if(mode==='cancel'){
        assert.deepEqual(reports.map(x=>x.id),['ocr-b','image-b']);
        assert.ok(events.includes('aborted:a1'));
      }else if(mode==='retired'){
        assert.deepEqual(reports.map(x=>x.id).sort(),['image-a','image-b','ocr-b']);
      }else{
        assert.equal(overlap,true);
        assert.equal(reports.length,3);
        assert.deepEqual(reports.find(x=>x.id==='ocr-a').payload.found,['hit:a1','hit:a2']);
        assert.equal(analyzed.filter(x=>x==='a1').length,1);
      }
      console.log('HARNESS_OK '+mode);process.exit(0);
    }catch(error){console.error(error);process.exit(1);}
  }
  async request(endpoint,init){
    const body=JSON.parse(init.body || '{}');
    if(endpoint==='/claim'){
      const jobs=bundles[claims++] || [];
      return {jobs,queueSync:{reset:claims===1,upsert:claims===1?[make('future','ocr',['future'])]:[],remove:[],cursor:`epoch/ocr,image/${claims}`}};
    }
    if(endpoint==='/queue/sync'){
      assert.equal(body.cancelToken,'cancel-a');await pause(25);return {cancelled:true};
    }
    const match=endpoint.match(/^\/jobs\/([^/]+)\/(result|release)$/);assert.ok(match);
    if(match[2]==='release'){releases.push(match[1]);return {ok:true};}
    if(mode==='retired' && match[1]==='ocr-a')throw Object.assign(new Error('already-completed'),{status:409});
    assert.equal(body.nextClaim,undefined);
    reports.push({id:match[1],payload:body});events.push('reported:'+match[1]);
    return {ok:true,matched:body.found.length>0};
  }
}
stub('server/dist/worker-connection.js',{WorkerConnection});
stub('scripts/shared-secret.cjs',{readSecret:()=> 'test-only-secret'});
stub('server/dist/native-runtime.js',{powerSaveEnabled:false});
stub('server/dist/analysis-init.js',{loadAnalysisModels:async()=>{}});
stub('server/dist/model-downloader.js',{ensureModelsDownloaded:async()=>{}});
stub('server/dist/config.js',{PROJECT_ROOT:root,loadConfig:()=>({ocr:{scoreThreshold:0.5,detScales:[960]}})});
stub('server/dist/db.js',{initDB:()=>{},getDB:()=>({prepare:()=>({get:()=>({data_version:1})})})});
stub('server/dist/inference-scheduling.js',{...scheduling,
  inferenceConcurrency:()=>2,runImageTask:run=>run(),observeInferenceResources:()=>()=>{},
  inferenceResources:()=>({concurrency:2,maximum:2,threads:1,cpus:4,resources:{availableMemoryBytes:8*1024**3}})});
stub('server/dist/analysis-log.js',{logInferenceResources:()=>{},appendAnalysisLog:()=>{},summarizeAnalysisError:error=>error.message});
stub('server/dist/ocr.js',{
  parseSearchLists:raw=>[{raw,parts:[raw]}],parseKeywordBlocks:blocks=>blocks,
  performOCR:async buffer=>{
    const id=buffer.toString();analyzed.push(id);active.add(id);if([...active].some(x=>x.startsWith('a'))&&active.has('b1'))overlap=true;
    try {await pause(id==='a2'?5:60,jobSignal());}
    catch(error){events.push('aborted:'+id);throw error;}
    finally{active.delete(id);}
    return {found:id.startsWith('a')?['hit:'+id]:[],matchedKeywords:[],detail:[],regions:1};
  },
});
stub('server/dist/named-analysis.js',{
  availableNames:names=>names,registeredKinds:()=>new Map(),foundNames:matches=>matches.map(x=>x.name),
  analyzeNamedImage:async buffer=>{events.push('image:'+buffer.toString());return [{name:'registered',kind:'face'}];},
});
global.fetch=async (address,options)=>{
  const id=new URL(address).pathname.split('/').pop();downloads.push(id);
  await pause(2,options.signal);
  return new Response(Buffer.from(id==='a1-copy'?'a1':id));
};
process.argv.push('--all');
process.env.IMAGEANALYZER_OCR_ONLY='0';process.env.OCR_WORKER_BATTERY_SHUTDOWN_PERCENT='0';
require('../../server/dist/worker');
