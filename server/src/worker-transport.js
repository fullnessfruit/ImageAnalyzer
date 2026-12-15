'use strict';

const {execFile} = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const {promisify} = require('node:util');
const {createHash} = require('node:crypto');

const root = path.resolve(__dirname, '../..');

async function loadTransport(directory, version) {
  const modulePath = path.join(directory, 'node_modules', 'quico');
  if (!fs.existsSync(path.join(modulePath, 'package.json'))) return null;
  try {
    if (require(path.join(modulePath, 'package.json')).version !== version) return null;
    const {createQuicClientSocket} = await require(modulePath).ready;
    return typeof createQuicClientSocket === 'function' ? createQuicClientSocket : null;
  } catch (error) {
    console.warn('[Broker] Cannot load local quico - ' + String(error.message).split(/\r?\n/)[0]);
    return null;
  }
}

// A git sync can add dependencies to an existing worker. Install only the
// locked transport tree in a private cache. Never run npm ci in the project.
async function prepareTransport() {
  if (Number(process.versions.node.split('.')[0]) < 24)
    throw new Error('quico requires Node.js 24 or newer');
  const {quico} = require(path.join(root, 'package.json')).dependencies;
  const installed = await loadTransport(root, quico);
  if (installed) return installed;

  const manifest = {name:'image-analyzer-transport', version:'1.0.0', private:true, dependencies:{quico}};
  const lock = require(path.join(root, 'package-lock.json'));
  const packages = {'':manifest};
  function include(name) {
    const key = 'node_modules/' + name;
    if (packages[key]) return;
    const entry = lock.packages[key];
    if (!entry?.integrity || !entry.resolved) throw new Error('Missing lock entry for ' + name);
    packages[key] = entry;
    for (const dependency of Object.keys(entry.dependencies || {})) include(dependency);
  }
  include('quico');
  if (packages['node_modules/quico'].version !== quico) throw new Error('quico lock version mismatch');
  const pinned = JSON.stringify({name:manifest.name,version:manifest.version,lockfileVersion:lock.lockfileVersion, requires:true, packages});
  const cache = path.join(root, 'node_modules', '.cache', 'image-analyzer');
  const target = path.join(cache, 'quico-' + createHash('sha256').update(pinned).digest('hex').slice(0,16));
  const cached = await loadTransport(target, quico);
  if (cached) return cached;

  console.log('[Broker] Preparing missing quico ' + quico + ' for QUIC');
  fs.mkdirSync(cache, {recursive:true});
  const temp = fs.mkdtempSync(path.join(cache, 'install-'));
  try {
    fs.writeFileSync(path.join(temp, 'package.json'), JSON.stringify(manifest));
    fs.writeFileSync(path.join(temp, 'package-lock.json'), pinned);
    const args = ['ci','--prefix','.','--workspaces=false','--ignore-scripts','--no-audit','--no-fund','--prefer-offline','--fetch-retries=0','--fetch-timeout=15000'];
    const win = process.platform === 'win32';
    const command = win ? 'cmd.exe' : 'npm';
    await promisify(execFile)(command, win ? ['/d','/c','npm.cmd',...args] : args,
      {cwd:temp, windowsHide:true, timeout:30000});
    try { fs.renameSync(temp, target); }
    catch (error) { if (!fs.existsSync(target)) throw error; } // A concurrent worker can finish first.
  } finally {
    fs.rmSync(temp, {recursive:true,force:true});
  }
  const prepared = await loadTransport(target, quico);
  if (!prepared) throw new Error('Installed quico could not be loaded');
  return prepared;
}

module.exports = {prepareTransport};
