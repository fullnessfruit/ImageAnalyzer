import * as fs from "node:fs";
import * as path from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { jobSignal } from "./job-cancellation";
import { inferenceProfile, inferenceQueue, startInferenceMonitoring } from "./inference-scheduling";
import type { GalleryEntry } from "./db";

export const powerSaveEnabled = process.argv.slice(2).includes("--power-save");

// Keep a running worker's native module separate from the copy updated by git.
function binding() {
  const dir = path.resolve(__dirname, "..", "native");
  const name = `vision-${process.platform}-${process.arch}.node`;
  const source = path.join(dir, name);
  if (process.platform !== "win32") return require(source);
  const cache = path.resolve(__dirname, "..", "..", "node_modules", ".cache", "image-analyzer");
  const bytes = fs.readFileSync(source);
  const digest = (b: Buffer) => createHash("sha256").update(b).digest("hex");
  const hash = digest(bytes);
  const filename = path.join(cache, hash + ".node");
  fs.mkdirSync(cache, { recursive: true });
  if (!fs.existsSync(filename)) {
    const staging = path.join(cache, randomUUID() + ".tmp");
    try {
      fs.writeFileSync(staging, bytes, { flag: "wx" });
      try { fs.renameSync(staging, filename); }
      catch (err) { if (!fs.existsSync(filename)) throw err; }
    } finally { fs.rmSync(staging, { force: true }); }
  }
  if (digest(fs.readFileSync(filename)) !== hash) throw new Error("Native runtime checksum mismatch");
  for (const old of fs.readdirSync(cache)) {
    if (/^[a-f0-9]{64}\.node$/.test(old) && old !== path.basename(filename)) {
      try { fs.unlinkSync(path.join(cache, old)); } catch { /* Another active worker may own it. */ }
    }
  }
  return require(filename);
}
type NativeModel = {session: object, inputNames:string[], outputNames:string[], shape:number[]};
type Lattice = {data:Float32Array, T:number, C:number};
export const native: {
  load(lib: string, file: string, target: string, threads: number, level:number, powerSave: boolean): {result:Promise<NativeModel>};
  run(session: object, data: Float32Array, shape:number[]): {result:Promise<Record<string,Tensor>>, token:object};
  terminate(token:object):void;
  release(session:object):void;
  pixels(source:Buffer, dest:Float32Array, width:number, height:number, stride:number, offset:number, flags:number,
    scale:number, mean:number[], deviation:number[]):void;
  normalize(data:Float32Array):Float32Array;
  greedy(lat:Lattice):number[];
  ctc(lat:Lattice,classes:number[][]):{score:number,endStep:number};
  cosine(a:Float32Array,b:Float32Array):number;
  score(q:Float32Array,entry:GalleryEntry,mode:string):number;
  rank(q:Float32Array,entries:GalleryEntry[],mode:string):{index:number,score:number,runnerUp:number};
}=binding();

export const MIRROR=1, BGR=2, CHANNELS_LAST=4, DIVIDE_BY_255=8;
export function inputPixels(data:Buffer,width:number,height:number,scale:number,mean:number[],std:number[],flags=0){
  const input=new Float32Array(3*width*height);
  native.pixels(data,input,width,height,width,0,flags,scale,mean,std);
  return input;
}

export class Tensor {
  constructor(readonly type:"float32",readonly data:Float32Array,readonly dims:number[]) {}
}

export namespace InferenceSession {
  export interface SessionOptions {
    intraOpNumThreads?: number;
    graphOptimizationLevel?: "all" | "disabled";
    optimizedModelFilePath?: string;
    logSeverityLevel?: number;
  }
}

export class InferenceSession {
  readonly inputNames:string[];
  readonly outputNames:string[];
  readonly inputMetadata:Record<string,{shape:number[]}>;
  private constructor(private readonly model:NativeModel) {
    this.inputNames=model.inputNames;
    this.outputNames=model.outputNames;
    this.inputMetadata={ [model.inputNames[0]]:{shape:model.shape} };
  }
  static async create(file:string,opts:InferenceSession.SessionOptions={}) {
    startInferenceMonitoring();
    const dir=path.dirname(require.resolve("onnxruntime-node/package.json"));
    const lib=process.platform==="win32" ? "onnxruntime.dll" : process.platform==="darwin" ?
      "libonnxruntime."+require("onnxruntime-node/package.json").version+".dylib" : "libonnxruntime.so.1";
    const runtime=path.join(dir,"bin","napi-v6",process.platform,process.arch,lib);
    const prepared=opts.optimizedModelFilePath;
    if (!!prepared !== (opts.graphOptimizationLevel==="disabled")) throw new Error("Invalid graph export options");
    const model=await inferenceQueue.run({}, () => native.load(runtime,path.resolve(file),prepared?path.resolve(prepared):"",
      opts.intraOpNumThreads ?? inferenceProfile.threads, opts.logSeverityLevel ?? 2, powerSaveEnabled).result, jobSignal());
    return new InferenceSession(model);
  }
  async run(inputs:Record<string,Tensor>) {
    const signal=jobSignal();
    signal?.throwIfAborted();
    return inferenceQueue.run(this.model.session, async () => {
      const input=inputs[this.inputNames[0]];
      const {token,result}=native.run(this.model.session,input.data,input.dims);
      const abort=()=>native.terminate(token);
      signal?.addEventListener("abort",abort,{once:true});
      try {
        const output=await result;
        signal?.throwIfAborted();
        return output;
      }catch(error){
        signal?.throwIfAborted();
        throw error;
      }finally{ signal?.removeEventListener("abort",abort); }
    }, signal);
  }
  async release(){native.release(this.model.session);}
}
