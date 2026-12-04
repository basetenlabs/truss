import { createServer } from "node:http"
import test from 'ava'

import { PerformanceClient, HttpClientWrapper, RequestProcessingPreference } from '../index.js'

// Test client initialization
test('PerformanceClient initialization', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.truthy(client, 'Client should be initialized')
})

// Test client has embed method
test('client has embed method', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.is(typeof client.embed, 'function', 'embed should be a function')
})

// Test client has rerank method
test('client has rerank method', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.is(typeof client.rerank, 'function', 'rerank should be a function')
})

// Test client has classify method
test('client has classify method', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.is(typeof client.classify, 'function', 'classify should be a function')
})

// Test client has batchPost method
test('client has batchPost method', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.is(typeof client.batchPost, 'function', 'batchPost should be a function')
})

// Test HttpClientWrapper initialization
test('HttpClientWrapper initialization', (t) => {
  const wrapper = new HttpClientWrapper()
  t.truthy(wrapper, 'HttpClientWrapper should be initialized with default http_version')

  const wrapper1 = new HttpClientWrapper(1)
  t.truthy(wrapper1, 'HttpClientWrapper should be initialized with http_version=1')

  const wrapper2 = new HttpClientWrapper(2)
  t.truthy(wrapper2, 'HttpClientWrapper should be initialized with http_version=2')
})

// Test client initialization with HttpClientWrapper
test('PerformanceClient initialization with HttpClientWrapper', (t) => {
  const wrapper = new HttpClientWrapper(1)
  const client = new PerformanceClient('https://api.example.com', 'test-api-key', 1, wrapper)
  t.truthy(client, 'Client should be initialized with HttpClientWrapper')
})

// Test getClientWrapper method
test('client has getClientWrapper method', (t) => {
  const client = new PerformanceClient('https://api.example.com', 'test-api-key')
  t.is(typeof client.getClientWrapper, 'function', 'getClientWrapper should be a function')

  const wrapper = client.getClientWrapper()
  t.truthy(wrapper, 'getClientWrapper should return an HttpClientWrapper')
})

// Test sharing HttpClientWrapper between clients
test('HttpClientWrapper can be shared between clients', (t) => {
  const wrapper = new HttpClientWrapper(1)

  const client1 = new PerformanceClient('https://api1.example.com', 'test-api-key-1', 1, wrapper)
  const client2 = new PerformanceClient('https://api2.example.com', 'test-api-key-2', 1, wrapper)

  t.truthy(client1, 'First client should be initialized')
  t.truthy(client2, 'Second client should be initialized')
})

test('RequestProcessingPreference supports non-retryable status codes', (t) => {
  const preference = new RequestProcessingPreference(
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    [529, 429, 529],
  )

  t.deepEqual(preference.nonRetryableStatusCodes, [429, 529])
})

// Test getting wrapper from one client and using it in another
test('HttpClientWrapper from one client can be used in another', (t) => {
  const client1 = new PerformanceClient('https://api1.example.com', 'test-api-key-1')
  const wrapper = client1.getClientWrapper()

  const client2 = new PerformanceClient('https://api2.example.com', 'test-api-key-2', 1, wrapper)
  t.truthy(client2, 'Second client should be initialized with wrapper from first client')
})

// Runs run(client) against a local server and returns each request's headers.
// Bearer tokens in rejectedTokens get the 401 Baseten answers a refused token with.
async function recordRequestHeaders(t, run, {credentials, rejectedTokens = []} = {}) {
  const seen = []
  const server = createServer((req, res) => {
    seen.push(req.headers)
    req.resume()
    if (rejectedTokens.includes(req.headers.authorization.replace(/^Bearer /, ''))) {
      res.statusCode = 401
      res.setHeader('WWW-Authenticate', 'Bearer realm="baseten", error="invalid_token"')
      res.end()
      return
    }
    res.setHeader('Content-Type', 'application/json')
    res.end(JSON.stringify({ok: true}))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  t.teardown(() => server.close())
  const baseUrl = `http://127.0.0.1:${server.address().port}`
  await run(
    credentials
      ? new PerformanceClient(baseUrl, undefined, 1, undefined, undefined, undefined, credentials)
      : new PerformanceClient(baseUrl, 'test-key'),
  )
  return seen
}

test('explicit trace context reaches the server and can be disabled', async (t) => {
  const parent = '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01'
  const seen = await recordRequestHeaders(t, async (client) => {
    const preference = new RequestProcessingPreference()
    preference.traceContext = {traceparent: parent, tracestate: 'vendor=value'}
    await client.batchPost('/echo', [{}], preference)
    preference.traceContext = undefined
    await client.batchPost('/echo', [{}], preference)
  })
  t.is(seen[0].traceparent, parent)
  t.is(seen[0].tracestate, 'vendor=value')
  t.is(seen[1].traceparent, undefined)
  t.is(seen[1].tracestate, undefined)
})

test('sendBatchKey sends the call request ID as the batch key on every request', async (t) => {
  const preference = new RequestProcessingPreference()
  t.false(preference.sendBatchKey)
  preference.sendBatchKey = true
  t.true(preference.sendBatchKey)
  const seen = await recordRequestHeaders(t, async (client) => {
    await client.batchPost('/echo', [{}, {}, {}], preference)
    await client.batchPost('/echo', [{}])
  })
  const keyed = seen.slice(0, 3)
  const keys = new Set(keyed.map((headers) => headers['x-baseten-batch-key']))
  t.is(keys.size, 1)
  const [key] = keys
  t.truthy(key)
  for (const headers of keyed) {
    t.true(headers['x-baseten-customer-request-id'].startsWith(`${key}-`))
  }
  t.is(seen[3]['x-baseten-batch-key'], undefined)
})

test('batchPostAsCompleted yields results before earlier requests finish', async (t) => {
  let releaseSlow
  const slowReleased = new Promise((resolve) => { releaseSlow = resolve })
  const server = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    const { id } = JSON.parse(Buffer.concat(chunks))
    if (id === 0) await slowReleased
    res.writeHead(200, { 'content-type': 'application/json', 'x-result': String(id) })
    res.end(JSON.stringify({ id }))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  const client = new PerformanceClient(`http://127.0.0.1:${server.address().port}`, 'test-key')
  let stream
  try {
    stream = client.batchPostAsCompleted('/echo', [{ id: 0 }, { id: 1 }])
    const first = await stream.next()
    t.false(first.done)
    t.is(first.value.index, 1)
    t.deepEqual(first.value.data, { id: 1 })
    t.is(first.value.responseHeaders['x-result'], '1')
    t.true(first.value.duration >= 0)
    releaseSlow()
    const rest = []
    for await (const response of stream) rest.push(response.index)
    t.deepEqual(rest, [0])
  } finally {
    releaseSlow()
    await stream?.return()
    server.closeAllConnections?.()
    await new Promise((resolve) => server.close(resolve))
  }
})

test('breaking batchPostAsCompleted aborts pending requests', async (t) => {
  t.timeout(5000)
  let startSlow
  let disconnectSlow
  const slowStarted = new Promise((resolve) => { startSlow = resolve })
  const slowDisconnected = new Promise((resolve) => { disconnectSlow = resolve })
  const server = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    const { id } = JSON.parse(Buffer.concat(chunks))
    if (id === 0) {
      res.on('close', disconnectSlow)
      res.writeHead(200, { 'content-type': 'application/json' })
      res.flushHeaders()
      startSlow()
    } else {
      await slowStarted
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ id }))
    }
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    const client = new PerformanceClient(`http://127.0.0.1:${server.address().port}`, 'test-key')
    const stream = client.batchPostAsCompleted('/echo', [{ id: 0 }, { id: 1 }])
    for await (const item of stream) {
      t.is(item.index, 1)
      break
    }
    await slowDisconnected
    t.true((await stream.next()).done)
  } finally {
    server.closeAllConnections?.()
    await new Promise((resolve) => server.close(resolve))
  }
})

// Shaped like Credentials from @basetenlabs/client.
function credentialsFrom(accessToken) {
  return {accessToken}
}

const HOUR_MS = 60 * 60 * 1000

// Records each call's options and hands out token-1, token-2, ... valid for lifetimeMs.
function countingCredentials(lifetimeMs) {
  let calls = 0
  const options = []
  const credentials = credentialsFrom(async (opts) => {
    options.push(opts)
    return {token: `token-${++calls}`, expiresAt: new Date(Date.now() + lifetimeMs)}
  })
  return {credentials, options}
}

async function postThreeOneAtATime(client) {
  const maxConcurrentRequests = 1
  const preference = new RequestProcessingPreference(maxConcurrentRequests)
  await client.batchPost('/echo', [{}, {}, {}], preference)
}

test('credentials token is reused until due for refresh', async (t) => {
  const {credentials, options} = countingCredentials(HOUR_MS)
  const seen = await recordRequestHeaders(t, postThreeOneAtATime, {credentials})
  t.deepEqual(
    seen.map((headers) => headers.authorization),
    Array(3).fill('Bearer token-1'),
  )
  t.deepEqual(options, [{}])
})

test('credentials are asked again once the token is due for refresh', async (t) => {
  const {credentials, options} = countingCredentials(0)
  const seen = await recordRequestHeaders(t, postThreeOneAtATime, {credentials})
  t.deepEqual(seen.map((headers) => headers.authorization).sort(), [
    'Bearer token-1',
    'Bearer token-2',
    'Bearer token-3',
  ])
  t.deepEqual(options, [{}, {}, {}])
})

test('a refused token is passed to the next call, not retried', async (t) => {
  const tokens = ['stale', 'fresh']
  const options = []
  const seen = await recordRequestHeaders(
    t,
    async (client) => {
      const maxRetries = 0
      const preference = new RequestProcessingPreference(...Array(9).fill(undefined), maxRetries)
      t.is(preference.maxRetries, 0)
      await t.throwsAsync(client.batchPost('/echo', [{}], preference), {message: /401/})
      await client.batchPost('/echo', [{}])
    },
    {
      credentials: credentialsFrom(async (opts) => {
        options.push(opts)
        return {token: tokens.shift(), expiresAt: new Date(Date.now() + HOUR_MS)}
      }),
      rejectedTokens: ['stale'],
    },
  )
  t.deepEqual(
    seen.map((headers) => headers.authorization),
    ['Bearer stale', 'Bearer fresh'],
  )
  t.deepEqual(options, [{}, {refusedToken: 'stale'}])
})

test('credentials failures fail the call without sending it', async (t) => {
  for (const [accessToken, message] of [
    [() => { throw new Error('identity provider unavailable') }, /threw: Error: identity provider unavailable/],
    [async () => { throw new Error('identity provider unavailable') }, /rejected: Error: identity provider unavailable/],
    [async () => 'bare-token', /must resolve to \{ token: string, expiresAt: Date \}, got token undefined/],
    [async () => ({token: 't'}), /got no valid expiresAt/],
    // String() throws for these, so the message falls back instead of crashing Node.js.
    [() => { throw Object.create(null) }, /threw: \[object Object\]/],
    [async () => { throw Object.create(null) }, /rejected: \[object Object\]/],
  ]) {
    const seen = await recordRequestHeaders(
      t,
      async (client) => {
        await t.throwsAsync(client.batchPost('/echo', [{}]), {message})
      },
      {credentials: credentialsFrom(accessToken)},
    )
    t.deepEqual(seen, [])
  }
})

test('credentials are validated when the client is created', (t) => {
  t.throws(
    () => new PerformanceClient('http://127.0.0.1:1', 'key', 1, undefined, undefined, undefined, credentialsFrom(async () => ({token: 't'}))),
    {message: /either apiKey or credentials/},
  )
  t.throws(
    () => new PerformanceClient('http://127.0.0.1:1', undefined, 1, undefined, undefined, undefined, {}),
    {message: /accessToken\(options\) method/},
  )
})

test('requestBodyFormat opts into MessagePack without changing the response format', async (t) => {
  const server = createServer(async (req, res) => {
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({
      contentType: req.headers['content-type'],
      accept: req.headers.accept,
      body: Buffer.concat(chunks).toString('hex'),
    }))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  try {
    const client = new PerformanceClient(`http://127.0.0.1:${server.address().port}`, 'test-key')
    const preference = new RequestProcessingPreference()
    t.is(preference.requestBodyFormat, 'json')
    preference.requestBodyFormat = 'msgpack'
    const { data } = await client.batchPost('/echo', [{ x: 1 }], preference)
    t.deepEqual(data, [{
      contentType: 'application/msgpack',
      accept: 'application/json, application/msgpack',
      body: '81a17801',
    }])
    t.throws(() => { preference.requestBodyFormat = 'yaml' }, { message: /unsupported request body format/ })
    preference.requestBodyFormat = null
    t.is(preference.requestBodyFormat, 'json')
  } finally {
    server.closeAllConnections?.()
    await new Promise((resolve) => server.close(resolve))
  }
})
