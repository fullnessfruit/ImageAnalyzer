'use strict';

const {X509Certificate, timingSafeEqual} = require('node:crypto');
const {lookup} = require('node:dns/promises');
const {Duplex} = require('node:stream');

const ALPN = 'aa-stream-v1';

function verify(connection, pin) {
  const leaf = connection.getPeerCertificateChain()?.[0];
  if (connection.alpnProtocol !== ALPN || !leaf || !/^[a-f0-9]{64}$/.test(pin))
    throw new Error('Invalid QUIC handshake');
  const cert = new X509Certificate(Buffer.from(leaf));
  const digest = Buffer.from(cert.fingerprint256.replaceAll(':',''), 'hex');
  const now = Date.now();
  if (!timingSafeEqual(digest, Buffer.from(pin, 'hex')) ||
      now < cert.validFromDate.getTime() || now > cert.validToDate.getTime())
    throw new Error('Unexpected or expired QUIC certificate');
}

// The first client-initiated bidirectional stream is 0. Never send an OCR1
// frame until TLS has completed and its leaf matches the signed bootstrap.
async function connectQuic(createSocket, channel, url, pin) {
  const {address} = await lookup(url.hostname, {family:4});
  if (channel.ended) throw new Error('QUIC connection cancelled');
  return new Promise((resolve, reject) => {
    let connection, stream;
    const fail = error => {
      if (stream) stream.destroy(error);
      else reject(error);
    };
    const socket = createSocket({
      remoteIp:address, remotePort:Number(url.port || (url.protocol === 'https:' ? 443 : 80)),
      hostname:url.hostname, alpn:[ALPN], rejectUnauthorized:false,
      onError:fail,
      onSocket(q) {
        connection = q;
        q.on('error', fail);
        for (const event of ['closing','close','stop_sending','stream_reset']) {
          q.on(event, () => fail(new Error('QUIC stream closed')));
        }
        q.on('stream', (id, bytes, fin) => {
          if (!stream || id !== 0) return fail(new Error('Unexpected QUIC stream'));
          if (bytes.length) stream.push(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength));
          if (fin) stream.push(null);
        });
      },
      onConnect(q) {
        try {
          if (channel.ended) return q.close();
          verify(q, pin);
          stream = new Duplex({
            read() {},
            write(bytes, encoding, done) {
              try {
                q.sendStream(0, bytes, false);
                q.whenStreamSent(0, this.writableHighWaterMark, done);
              } catch (error) { done(error); }
            },
            destroy(error, done) {
              q.close();
              done(error);
            }
          });
          stream.once('error', channel.close);
          resolve(stream);
        } catch (error) { fail(error); }
      }
    });
    channel.abort = () => {
      if (stream) stream.destroy();
      else if (connection) connection.close();
      else socket.close();
    };
  });
}

module.exports = {connectQuic};
