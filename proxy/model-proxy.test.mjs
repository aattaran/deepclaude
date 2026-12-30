import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';
import test from 'node:test';
import { startModelProxy } from './model-proxy.js';

function send(message, body, chunked) {
    if (!chunked) return message.end(body);
    message.setHeader('Trailer', 'X-Test');
    message.write(body.slice(0, 1));
    message.addTrailers({ 'X-Test': 'done' });
    message.end(body.slice(1));
}

function checkFraming(headers, body) {
    assert.equal(headers['transfer-encoding'], undefined);
    assert.equal(headers.trailer, undefined);
    assert.equal(Number(headers['content-length']), Buffer.byteLength(body));
}

test('buffered messages have one correct byte length', async t => {
    // Use a loopback HTTP provider in place of the outbound TLS transport.
    const original = https.request;
    https.request = http.request;
    syncBuiltinESMExports();
    t.after(() => {
        https.request = original;
        syncBuiltinESMExports();
    });

    const body = JSON.stringify({ model: 'test', messages: [], text: '你好' });
    let received;
    const upstream = http.createServer(async (req, res) => {
        let data = '';
        for await (const part of req.setEncoding('utf8')) data += part;
        received = { headers: req.headers, data };
        res.setHeader('Content-Type', 'application/json');
        send(res, JSON.stringify({ type: 'message', text: 'héllo' }), req.headers['x-chunk-response'] === 'yes');
    });
    upstream.listen(0, '127.0.0.1');
    await once(upstream, 'listening');
    t.after(() => upstream.close());
    const proxy = await startModelProxy({
        targetUrl: `https://127.0.0.1:${upstream.address().port}`, apiKey: 'test', startPort: 0,
    });
    t.after(() => proxy.close());

    for (const upload of [false, true]) {
        for (const download of [false, true]) {
            await t.test(`chunked request: ${upload}, chunked response: ${download}`, async () => {
                const req = http.request({
                    hostname: '127.0.0.1', port: proxy.port, method: 'POST', path: '/v1/messages',
                    headers: { 'x-chunk-response': download ? 'yes' : 'no' },
                });
                send(req, body, upload);
                const [res] = await once(req, 'response');
                let data = '';
                for await (const part of res.setEncoding('utf8')) data += part;
                assert.equal(res.statusCode, 200);
                assert.equal(received.data, body);
                checkFraming(received.headers, body);
                checkFraming(res.headers, data);
                assert.deepEqual(JSON.parse(data), {
                    type: 'message', text: 'héllo', usage: { input_tokens: 0, output_tokens: 0 },
                });
            });
        }
    }
});
