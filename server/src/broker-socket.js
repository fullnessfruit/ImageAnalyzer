'use strict';
// Same frame format for a WebTransport stream, an upgraded TCP stream and
// binary WebSocket messages. A fresh authenticated session owns every request.
class BrokerSocket {
  static hex(data) {
    return Array.from(new Uint8Array(data), byte => byte.toString(16).padStart(2,'0')).join('');
  }

  static delay(elapsed) {
    return elapsed < 600000 ? 60000 : elapsed < 3600000 ? 600000 : 3600000;
  }

  static async bounded(promise, timeout, cancel) {
    let timer;
    try {
      return await Promise.race([promise, new Promise((_, reject) => {
        timer = setTimeout(() => {
          reject(new Error('Broker connection timed out'));
          cancel();
        }, timeout);
      })]);
    } finally { clearTimeout(timer); }
  }

  constructor(base, secret, options) {
    this.base = base;
    this.options = options;
    this.secret = secret;
    this.key = crypto.subtle.importKey('raw',new TextEncoder().encode(secret),
      {name:'HMAC',hash:'SHA-256'},false,['sign']);
    this.pending = new Map();
    this.stopped = false;
    this.retry = options.retry || {};
    this.limit = options.role === 'extension' ? 80 * 1024 * 1024 : 8 * 1024 * 1024;
    this.channels = new Set();
  }

  async sign(text) {
    return BrokerSocket.hex(await crypto.subtle.sign('HMAC',await this.key,new TextEncoder().encode(text)));
  }

  async hash(bytes) {
    return BrokerSocket.hex(await crypto.subtle.digest('SHA-256', bytes));
  }

  async dial(type) {
    const url = new URL(this.base + '/stream/v1');
    const channel = { type, sequence: Object.create(null), ended: false };
    this.channels.add(channel);
    const close = error => {
      if (channel.ended) return;
      channel.ended = true;
      this.channels.delete(channel);
      for (const [key, p] of this.pending) {
        if (p.channel === channel) {
          this.pending.delete(key);
          clearTimeout(p.timer);
          p.reject(error instanceof Error ? error : new Error('Broker connection closed'));
        }
      }
      try { channel.abort?.(); } catch {}
      if (channel === this.live) {
        this.live = null;
        clearInterval(this.pulse);
        if (!this.stopped) this.failed(error);
      }
    };
    channel.close = close;
    const receive = bytes => this.receive(channel, bytes).catch(close);
    try {
      const open = async () => {
        if (type === 'tcp') {
          await this.options.tcp(channel, url, receive, close, this.limit);
        } else if (type === 'webtransport') {
          url.protocol = 'https:';
          if (url.hostname === 'localhost') url.hostname = '127.0.0.1';
          const WT = await this.options.webTransport();
          if (channel.ended) return;
          const value = Uint8Array.from(this.cert.match(/../g), s => parseInt(s,16));
          const wt = new WT(url.href, { serverCertificateHashes: [{algorithm:'sha-256',value}] });
          channel.abort = () => wt.close();
          wt.closed.then(close, close);
          await wt.ready;
          const stream = await wt.createBidirectionalStream();
          const writer = stream.writable.getWriter();
          const reader = stream.readable.getReader();
          channel.abort = () => {
            reader.cancel().catch(()=>{});
            writer.abort().catch(()=>{});
            wt.close();
          };
          channel.send = bytes => {
            const block = new Uint8Array(bytes.length + 4);
            new DataView(block.buffer).setUint32(0,bytes.length);
            block.set(bytes,4);
            writer.write(block).catch(close);
          };
          BrokerSocket.readFrames(reader, receive, this.limit).then(close,close);
        } else {
          url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
          const ws = new WebSocket(url.href);
          ws.binaryType = 'arraybuffer';
          channel.abort = () => ws.close();
          channel.send = bytes => {
            if (ws.bufferedAmount > this.limit) throw new Error('WebSocket backpressure');
            ws.send(bytes);
          };
          await new Promise((resolve,reject) => {
            ws.onopen = resolve;
            ws.onerror = ws.onclose = () => {
              const err = new Error('WebSocket closed');
              reject(err);
              close(err);
            };
            ws.onmessage = e => receive(new Uint8Array(e.data));
          });
        }
        if (channel.ended) throw new Error('Connection was closed during setup');
        const info = await this.call(channel, 'POST', '/socket/open', JSON.stringify({
          role:this.options.role,kinds:this.options.kinds
        }),false,10000);
        const body = JSON.parse(info.text);
        if (body.service !== 'ocr-broker' || body.transport !== type) throw new Error('Invalid broker session');
        return body;
      };
      const info = await BrokerSocket.bounded(open(),type === 'webtransport' ? 5500 : 10000,close);
      channel.hash = info.certificateHash;
      if (channel.ended) throw new Error('Session ended');
      return channel;
    } catch (error) {
      close(error);
      throw error;
    }
  }

  static async readFrames(reader, receive, limit) {
    let size = new Uint8Array(4), current = size, used = 0;
    for (;;) {
      const {value,done} = await reader.read();
      if (done) return;
      let pos = 0;
      while (pos < value.length) {
        const n = Math.min(value.length-pos,current.length-used);
        current.set(value.subarray(pos,pos+n),used);
        pos += n;
        used += n;
        if (used !== current.length) continue;
        used = 0;
        if (current === size) {
          const length = new DataView(size.buffer).getUint32(0);
          if (length < 2 || length > limit + 4096) throw new Error('Invalid frame length');
          current = new Uint8Array(length);
        } else {
          receive(current);
          current = size;
        }
      }
    }
  }

  async receive(channel, bytes) {
    if (channel.ended) return;
    const sep = bytes.indexOf(10);
    if (sep < 1 || sep > 4096 || bytes.length > this.limit + 4096) throw new Error('Bad broker frame');
    const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(0,sep)));
    let data = bytes.subarray(sep+1);
    const p = this.pending.get(meta.id);
    if (!meta.event && (!p || p.channel !== channel)) return;
    if (meta.gzip) {
      const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
      const reader = stream.getReader(), chunks = [];
      let total = 0;
      for (;;) {
        const {done,value} = await reader.read();
        if (done) break;
        total += value.length;
        if (total > this.limit) { await reader.cancel(); throw new Error('Broker response too large'); }
        chunks.push(value);
      }
      data = new Uint8Array(await new Blob(chunks).arrayBuffer());
    }
    const nonce = meta.event ? channel.nonce : meta.id;
    const expected = await this.sign(nonce + '\n' + await this.hash(data));
    if (expected !== meta.sig) throw new Error('Broker response signature mismatch');
    const text = new TextDecoder().decode(data);
    if (meta.event) {
      const event = JSON.parse(text);
      if (channel === this.live && event.sequence > (channel.sequence[event.type] || 0)) {
        channel.sequence[event.type] = event.sequence;
        this.options.wake(event.type);
      }
    } else if (this.pending.delete(meta.id)) {
      clearTimeout(p.timer);
      p.resolve({status:meta.status, text});
    }
  }

  async call(channel,method,path,text,analysis,timeout) {
    let data = new TextEncoder().encode(text);
    let gzip = false;
    if (data.length > 1024 && typeof CompressionStream !== 'undefined') {
      const zipped = new Uint8Array(await new Response(new Blob([data]).stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer());
      if (zipped.length < data.length*0.95) { data = zipped; gzip = true; }
    }
    const id = BrokerSocket.hex(crypto.getRandomValues(new Uint8Array(12)));
    if (path === '/socket/open') channel.nonce = id;
    const stamp = Date.now();
    const sig = await this.sign([method,path,stamp,id,await this.hash(data)].join('\n'));
    const auth = 'OCR1 ts=' + stamp + ',nonce=' + id + ',sig=' + sig;
    const meta = new TextEncoder().encode(JSON.stringify({method,path,analysis,auth,id,gzip}) + '\n');
    const frame = new Uint8Array(meta.length+data.length);
    frame.set(meta); frame.set(data,meta.length);
    if (channel.ended || this.stopped) throw new Error('No active broker channel');
    if (this.pending.size >= 64) throw new Error('Too many pending broker requests');
    return new Promise((resolve,reject) => {
      const timer = setTimeout(() => channel.close(new Error('Broker timeout ' + path)),timeout);
      this.pending.set(id,{channel,timer,resolve,reject});
      try { channel.send(frame); } catch (error) { channel.close(error); }
    });
  }

  async negotiate() {
    // Bootstrap the short-lived TLS pin over an OCR1-authenticated connection.
    // No job is submitted until the final transport has been selected.
    let channel;
    if (this.cert && this.options.webTransport) {
      try { channel = await this.dial('webtransport'); } catch {}
    }
    if (!channel && this.options.tcp) {
      try { channel = await this.dial('tcp'); } catch {}
    }
    if (!channel) channel = await this.dial('websocket');
    if (channel.type !== 'webtransport' && channel.hash && channel.hash !== this.cert && this.options.webTransport) {
      this.cert = channel.hash;
      try {
        const wt = await this.dial('webtransport');
        channel.close();
        channel = wt;
      } catch (error) { this.options.log?.('UDP unavailable, using ' + channel.type + ' - ' + error.message); }
    }
    if (this.stopped || channel.ended) {
      channel.close();
      throw new Error('Broker disconnected during negotiation');
    }
    this.live = channel;
    this.retry = {};
    clearTimeout(this.timer);
    this.options.save?.(this.retry);
    this.options.log?.('Connected via ' + channel.type);
    this.pulse = setInterval(() => {
      if (this.options.heartbeat) this.options.heartbeat();
      else this.request('POST','/socket/ping','{}',false,15000).catch(() => {});
    },20000);
    this.options.wake('connected');
    return channel;
  }

  failed(error) {
    if (this.stopped || this.retry.at > Date.now()) return;
    const now = Date.now(), since = this.retry.since || now;
    const elapsed = Math.max(0,now - since);
    const period = BrokerSocket.delay(elapsed);
    const at = since + (Math.floor(elapsed / period) + 1) * period;
    this.retry = {since,at};
    this.options.log?.('Offline, retry ' + new Date(at).toISOString() + ' - ' + (error?.message || 'disconnected'));
    this.options.save?.(this.retry);
    this.schedule();
    this.options.wake('offline');
  }

  schedule() {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.ensure().catch(() => {}),Math.max(1,this.retry.at-Date.now()));
  }

  async ensure() {
    if (this.stopped) throw new Error('Broker disabled');
    if (this.live) return this.live;
    if (this.connecting) return this.connecting;
    if (this.retry.at > Date.now()) {
      this.schedule();
      throw new Error('Waiting for scheduled broker reconnect');
    }
    this.connecting = this.negotiate().catch(error => {
      this.failed(error);
      throw error;
    }).finally(() => { this.connecting = null; });
    return this.connecting;
  }

  async request(method,path,text,analysis=false,timeout=60000) {
    const channel = await this.ensure();
    return this.call(channel,method,path,text,analysis,timeout);
  }

  stop() {
    this.stopped = true;
    clearInterval(this.pulse);
    clearTimeout(this.timer);
    for (const channel of this.channels) channel.close();
  }
}
if (typeof module !== 'undefined') module.exports = { BrokerSocket };
