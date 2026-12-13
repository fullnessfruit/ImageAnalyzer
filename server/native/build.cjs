// Build against the stable Node-API and the C++ API shipped by the pinned ONNX runtime.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const {spawnSync} = require('node:child_process');
const sums = require('./headers.json');
const windows = process.platform === 'win32';
const output = path.join(__dirname, 'vision-' + process.platform + '-' + process.arch + '.node');

async function build() {
  if (process.argv.includes('--if-missing') && fs.existsSync(output)) return;
  const directory = process.env.IMAGE_ANALYZER_HEADERS || path.join(os.tmpdir(), 'image-analyzer-ort1243-node22');
  fs.mkdirSync(directory, {recursive: true});
  for (const [name, expected] of Object.entries(sums)) {
    const file = path.join(directory, name);
    let data;
    if (fs.existsSync(file)) data = fs.readFileSync(file);
    else {
      const url = name.startsWith('onnxruntime') ?
        'https://raw.githubusercontent.com/microsoft/onnxruntime/v1.24.3/include/onnxruntime/core/session/' :
        'https://raw.githubusercontent.com/nodejs/node/v22.16.0/src/';
      const response = await fetch(url + name, {signal: AbortSignal.timeout(30000)});
      if (!response.ok) throw Error('Unable to get ' + name + ': ' + response.status);
      data = Buffer.from(await response.arrayBuffer());
    }
    if (crypto.createHash('sha256').update(data).digest('hex') !== expected) throw Error('Unexpected header: ' + name);
    if (!fs.existsSync(file)) fs.writeFileSync(file, data, {flag:'wx'});
  }
  const args = ['-std=c++20','-O2','-DNDEBUG','-Wall','-Wextra','-isystem',directory,'-shared'];
  if (windows) args.push('-static','-s','-Wl,--no-insert-timestamp');
  else if (process.platform === 'darwin') args.push('-fPIC','-undefined','dynamic_lookup');
  else args.push('-fPIC','-pthread','-ldl');
  const cmd=process.env.CXX || (windows?'clang++.exe':'c++');
  const run=spawnSync(cmd,[...args,'runtime.cpp','-o',output],{cwd:__dirname,stdio:'inherit',windowsHide:true});
  if (run.error) throw run.error;
  if (run.status !== 0) throw Error('Native build failed: ' + run.status);
}
build().catch(error => { console.error(error.message); process.exitCode=1; });
