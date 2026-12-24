'use strict';
const {Readable} = require('node:stream');
const {BrokerSocket} = require('./broker-socket');
const {connectQuic} = require('./worker-quic');
const {prepareTransport} = require('./worker-transport');

function useStream(channel,socket,receive,close,limit) {
  channel.abort=()=>socket.destroy();
  socket.once('error',close);
  socket.once('close',close);
  channel.send=bytes=>{
    if(socket.writableLength>limit)throw new Error('Broker stream backpressure');
    const frame=Buffer.allocUnsafe(bytes.length+4);
    frame.writeUInt32BE(bytes.length);
    frame.set(bytes,4);
    socket.write(frame);
  };
  BrokerSocket.readFrames(Readable.toWeb(socket).getReader(),receive,limit).then(close,close);
}

// Share port 3100 with the management site. After the single HTTP Upgrade
// handshake both peers send length-prefixed binary frames over the TCP stream.
function tcp(channel,url,receive,close,limit) {
  return new Promise((resolve,reject)=>{
    const http = url.protocol === 'https:' ? require('node:https') : require('node:http');
    const request=http.request(url,{agent:false,headers:{Connection:'Upgrade',Upgrade:'aa-stream-v1'}});
    channel.abort=()=>request.destroy();
    request.once('error',reject);
    request.once('response',response=>{
      response.destroy();
      reject(new Error('TCP upgrade unavailable'));
    });
    request.once('upgrade',(response,socket,head)=>{
      if(channel.ended || response.statusCode!==101 || response.headers.upgrade!=='aa-stream-v1'){
        socket.destroy();
        return reject(new Error('Invalid broker upgrade'));
      }
      socket.setNoDelay(true);
      if(head.length)socket.unshift(head);
      useStream(channel,socket,receive,close,limit);
      resolve();
    });
    request.end();
  });
}

class WorkerConnection {
  constructor(base,secret,kinds,onOffline) {
    this.ready=true;
    this.socket=new BrokerSocket(base,secret,{
      role:'worker',kinds,tcp,
      wake:type=>{
        if(type==='offline')onOffline?.();
        if(type==='work'||type==='connected'){
          this.ready=true;
          this.resume?.();
        }
      },
      log:message=>console.log('[Broker] '+message)
    });
  }
  async connect() {
    // Dependency preparation must finish outside the QUIC handshake timeout.
    try {
      const createSocket = await prepareTransport();
      this.socket.options.quic = async (channel, url, receive, close, limit, pin) => {
        const stream = await connectQuic(createSocket, channel, url, pin);
        if (channel.ended) return stream.destroy();
        useStream(channel, stream, receive, close, limit);
      };
    } catch (error) {
      const reason = String(error.message).split(/\r?\n/)[0];
      console.warn('[Broker] QUIC dependency unavailable, trying TCP or WebSocket - ' + reason);
    }
    await this.socket.ensure().catch(() => {});
  }
  async wait() {
    if(!this.ready)await new Promise(resolve=>{this.resume=resolve;});
    this.ready=false;
    this.resume=null;
  }
  takeWorkHint() {
    const ready=this.ready;
    this.ready=false;
    return ready;
  }
  async request(path,init={}) {
    const {status,text}=await this.socket.request(init.method||'GET',path,init.body||'',false,path==='/queue/sync'?75000:60000);
    if(status<200||status>=300)throw Object.assign(new Error('Broker '+status+' '+text.slice(0,200)),{status});
    return JSON.parse(text);
  }
}
module.exports={WorkerConnection,tcp};
