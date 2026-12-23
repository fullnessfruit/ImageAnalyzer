// Launch model-loading commands with the ONNX DLL delivered with this installation.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {spawn} = require('node:child_process');
const {cpuCapacity} = require('../server/src/inference-capacity');

function runtimePath() {
  if (process.platform !== 'win32') return process.execPath;
  const bindingDir = path.join(path.dirname(require.resolve('onnxruntime-node/package.json')),
    'bin', 'napi-v6', 'win32', process.arch);
  fs.accessSync(path.join(bindingDir, 'onnxruntime.dll'));
  // Windows checks the executable's directory for native dependencies. One copy
  // per installed Node build also lets the old process finish during an update.
  const stat = fs.statSync(process.execPath);
  const filename = `imageanalyzer-node-${process.versions.node}-${stat.size}-${Math.trunc(stat.mtimeMs)}.exe`;
  const exe = path.join(bindingDir, filename);
  if (!fs.existsSync(exe)) {
    const staging = fs.mkdtempSync(path.join(bindingDir, '.imageanalyzer-node-'));
    try {
      const tmp = path.join(staging, filename);
      fs.copyFileSync(process.execPath, tmp);
      try { fs.renameSync(tmp, exe); }
      catch (error) { if (!fs.existsSync(exe)) throw error; }
    } finally { fs.rmSync(staging, {recursive: true, force: true}); }
    for (const old of fs.readdirSync(bindingDir)) {
      if (old !== filename && /^imageanalyzer-node-[\d.]+-\d+-\d+\.exe$/.test(old)) {
        try { fs.unlinkSync(path.join(bindingDir, old)); } catch (_) { /* Another worker may still use it. */ }
      }
    }
  }
  return exe;
}

function launch(executable, args) {
  // Set before Node starts: its shared pool must leave room for Sharp and DNS.
  const env = {...process.env};
  if (!env.UV_THREADPOOL_SIZE) env.UV_THREADPOOL_SIZE = String(cpuCapacity(os.availableParallelism()).poolSize);
  const child = spawn(executable, args, {stdio: 'inherit', env});
  // On Windows the child receives console Ctrl+C itself. On POSIX also
  // forward signals sent directly to the launcher (e.g. by a service manager).
  for (const sig of ['SIGTERM', 'SIGINT']) {
    process.on(sig, () => { if (process.platform !== 'win32' || sig === 'SIGTERM') child.kill(sig); });
  }
  child.on('error', err => { console.error(err.message); process.exitCode = 1; });
  child.on('exit', (code, sig) => { process.exitCode = code ?? (128 + (os.constants.signals[sig] || 0)); });
}

if (require.main === module) {
  try {
    if (process.argv[2] === '--print-pool-size') console.log(cpuCapacity(os.availableParallelism()).poolSize);
    else {
      const executable = runtimePath();
      if (process.argv[2] === '--print-runtime') console.log(executable);
      else launch(executable, process.argv.slice(2));
    }
  } catch (err) {
    console.error(`ImageAnalyzer runtime launch failed: ${err.message}`);
    process.exitCode = 1;
  }
}

module.exports = {runtimePath};
