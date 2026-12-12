# High performance client for Baseten.co - Node.js Bindings

This library provides a high-performance Node.js client for Baseten.co endpoints including embeddings, reranking, and classification. It was built for massive concurrent POST requests to any URL, also outside of baseten.co. The PerformanceClient is built on top of Rust (using napi-rs), reqwest and tokio and is MIT licensed.

Similar to the Python version, this client supports >1200 rps per client and was benchmarked in [our blog](https://www.baseten.co/blog/your-client-code-matters-10x-higher-embedding-throughput-with-python-and-rust/).

![benchmarks](https://www.baseten.co/_next/image/?url=https%3A%2F%2Fwww.datocms-assets.com%2F104802%2F1749832130-diagram-9.png%3Fauto%3Dformat%26fit%3Dmax%26w%3D1200&w=3840&q=75)

## Installation

```bash
npm install @basetenlabs/performance-client
```

## Usage

### Basic Setup

Since different endpoints require different clients, you'll typically need to create separate clients for embeddings and reranking deployments.

```javascript
const { PerformanceClient, HttpClientWrapper } = require('@basetenlabs/performance-client');

const apiKey = process.env.BASETEN_API_KEY;
const embedBaseUrl = "https://model-yqv4yjjq.api.baseten.co/environments/production/sync";
const rerankBaseUrl = "https://model-abc123.api.baseten.co/environments/production/sync";

// Create separate clients for different endpoints
const embedClient = new PerformanceClient(embedBaseUrl, apiKey);
const rerankClient = new PerformanceClient(rerankBaseUrl, apiKey);

// Advanced setup with custom HTTP version and client wrapper
const httpWrapper = new HttpClientWrapper(2); // Use HTTP/2
const advancedClient = new PerformanceClient(baseUrl, apiKey, 2, httpWrapper);
```

### Embeddings

```javascript
const texts = ["Hello world", "Example text", "Another sample"];

const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

try {
    const preference = new RequestProcessingPreference(
        8,         // maxConcurrentRequests
        2,         // batchSize
        30,        // timeoutS
        undefined, // maxCharsPerRequest
        undefined, // pinInitialEndpointOnce
        undefined, // hedgeDelay
        undefined, // totalTimeoutS
        undefined, // hedgeBudgetPct
        undefined, // retryBudgetPct
        undefined, // maxRetries
        undefined, // initialBackoffMs
        undefined, // cancelToken
        undefined, // primaryApiKeyOverride
        {"x-custom-header": "value"} // extraHeaders
    );
    const response = await embedClient.embed(
        texts,
        "text-embedding-3-small", // model
        null, null, null, // encoding_format, dimensions, user
        preference // preference parameter
    );

    console.log(`Model used: ${response.model}`);
    console.log(`Total tokens used: ${response.usage.total_tokens}`);
    console.log(`Total time: ${response.total_time.toFixed(4)}s`);

    if (response.individual_request_times) {
        response.individual_request_times.forEach((time, i) => {
            console.log(`  Time for batch ${i}: ${time.toFixed(4)}s`);
        });
    }

    response.data.forEach((embedding, i) => {
        console.log(`Embedding for text ${i} (original input index ${embedding.index}):`);
        console.log(`  First 3 dimensions: ${embedding.embedding.slice(0, 3)}`);
        console.log(`  Length: ${embedding.embedding.length}`);
    });
} catch (error) {
    console.error('Embedding failed:', error.message);
}
```

### Reranking

```javascript
const query = "What is the best framework?";
const documents = [
    "Machine learning is a subset of artificial intelligence",
    "JavaScript is a programming language",
    "Deep learning uses neural networks",
    "Python is popular for data science"
];

const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

try {
    const preference = new RequestProcessingPreference(
        4,         // maxConcurrentRequests
        2,         // batchSize
        30,        // timeoutS
        undefined, // maxCharsPerRequest
        undefined, // pinInitialEndpointOnce
        undefined, // hedgeDelay
        undefined, // totalTimeoutS
        undefined, // hedgeBudgetPct
        undefined, // retryBudgetPct
        undefined  // maxRetries
    );
    const response = await rerankClient.rerank(
        query,
        documents,
        false, // raw_scores
        true,  // return_text
        false, // truncate
        "Right", // truncation_direction
        preference // preference parameter
    );

    console.log(`Reranked ${response.data.length} documents`);
    console.log(`Total time: ${response.total_time.toFixed(4)}s`);

    response.data.forEach((result, i) => {
        console.log(`${i + 1}. Score: ${result.score.toFixed(3)} - ${result.text?.substring(0, 50)}...`);
    });
} catch (error) {
    console.error('Reranking failed:', error.message);
}
```

### Classification

```javascript
const textsToClassify = [
    "This is great!",
    "I did not like it.",
    "Neutral experience."
];

const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

try {
    const preference = new RequestProcessingPreference(
        4,         // maxConcurrentRequests
        2,         // batchSize
        30,        // timeoutS
        undefined, // maxCharsPerRequest
        undefined, // pinInitialEndpointOnce
        undefined, // hedgeDelay
        undefined, // totalTimeoutS
        undefined, // hedgeBudgetPct
        undefined, // retryBudgetPct
        undefined, // maxRetries
        undefined, // initialBackoffMs
        undefined, // cancelToken
        undefined, // primaryApiKeyOverride
        {"x-custom-header": "value"} // extraHeaders
    );
    const response = await rerankClient.classify(
        textsToClassify,
        false, // raw_scores
        false, // truncate
        "Right", // truncation_direction
        preference // preference parameter
    );

    console.log(`Classified ${response.data.length} texts`);
    console.log(`Total time: ${response.total_time.toFixed(4)}s`);

    response.data.forEach((group, i) => {
        console.log(`Text ${i + 1}:`);
        group.forEach(result => {
            console.log(`  ${result.label}: ${result.score.toFixed(3)}`);
        });
    });
} catch (error) {
    console.error('Classification failed:', error.message);
}
```

### General Batch POST

The batch_post method is generic and can be used to send POST requests to any URL, not limited to Baseten endpoints:

```javascript
const payloads = [
    { "model": "text-embedding-3-small", "input": ["Hello"] },
    { "model": "text-embedding-3-small", "input": ["World"] }
];

const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

try {
    const preference = new RequestProcessingPreference(
        4,         // maxConcurrentRequests
        2,         // batchSize
        30,        // timeoutS
        undefined, // maxCharsPerRequest
        undefined, // pinInitialEndpointOnce
        undefined, // hedgeDelay
        undefined, // totalTimeoutS
        undefined, // hedgeBudgetPct
        undefined, // retryBudgetPct
        undefined, // maxRetries
        undefined, // initialBackoffMs
        undefined, // cancelToken
        undefined, // primaryApiKeyOverride
        {"x-custom-header": "value"} // extraHeaders
    );
    const response = await embedClient.batchPost(
        "/v1/embeddings", // URL path
        payloads,
        undefined, // custom headers
        preference // preference parameter
    );

    console.log(`Processed ${response.data.length} batch requests`);
    console.log(`Total time: ${response.total_time.toFixed(4)}s`);

    response.data.forEach((result, i) => {
        console.log(`Request ${i + 1}: ${JSON.stringify(result).substring(0, 100)}...`);
    });

    // Access response headers and individual request times
    response.response_headers.forEach((headers, i) => {
        console.log(`Response ${i + 1} headers:`, headers);
    });

    response.individual_request_times.forEach((time, i) => {
        console.log(`Request ${i + 1} took: ${time.toFixed(4)}s`);
    });
} catch (error) {
    console.error('Batch POST failed:', error.message);
}
```

### Advanced Features

#### RequestProcessingPreference

The `RequestProcessingPreference` class provides a unified way to configure all request processing parameters. This is the recommended approach for advanced configuration as it provides better type safety and clearer intent.

```javascript
const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

// Create a preference with custom settings
const preference = new RequestProcessingPreference(
    64,        // maxConcurrentRequests (default: 256)
    32,        // batchSize (default: 8)
    30.0,      // timeoutS (default: 3600.0)
    undefined, // maxCharsPerRequest (default: 8000)
    undefined, // pinInitialEndpointOnce
    0.5,       // hedgeDelay
    undefined, // totalTimeoutS
    0.15,      // hedgeBudgetPct (default: 0.10)
    0.08,      // retryBudgetPct (default: 0.05)
    3,         // maxRetries (default: 5)
    250        // initialBackoffMs (default: 125)
);

// Use with any method
const response = await embedClient.embed(
    ["text1", "text2"],
    "my_model",
    undefined, undefined, undefined, // encodingFormat, dimensions, user
    preference // preference parameter
);
```

**Budget Percentages:**
- `hedgeBudgetPct`: Percentage of total requests allocated for hedging (default: 10%)
- `retryBudgetPct`: Percentage of total requests allocated for retries (default: 5%)
- Maximum allowed: 300% for both budgets

**Retry Configuration:**
- HTTP status-code retries are controlled by `maxRetries`, not by `retryBudgetPct`.
- Retryable status codes by default: `408`, `409`, `429`, and `500` through `599`.
- Use `nonRetryableStatusCodes=[529]` to opt specific statuses out of the default retry policy.
- `maxRetries`: Maximum HTTP status-code retries per request (default: 5, max: 6). Set to 0 to disable these retries.
- `retryBudgetPct`: Budget for timeout and network-error retry paths (default: 5%, max: 300%).
- `initialBackoffMs`: Initial backoff duration in milliseconds (default: 125, range: 50-45000).
- Backoff multiplies by 4 after each retry, caps at 45000ms, and adds 0-99ms jitter. With defaults, the retry sleeps are about 125ms, 500ms, 2000ms, 8000ms, and 32000ms; a sixth retry sleeps about 45000ms.

#### Request Hedging
The client supports request hedging for improved latency:

```javascript
const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

const preference = new RequestProcessingPreference(
    8,          // maxConcurrentRequests
    2,          // batchSize
    30,         // timeoutS
    100000,     // maxCharsPerRequest
    undefined,  // pinInitialEndpointOnce
    0.5,        // hedgeDelay
    60,         // totalTimeoutS
    0.1,        // hedgeBudgetPct
    0.05,       // retryBudgetPct
    3,          // maxRetries
    250,        // initialBackoffMs
    undefined,  // cancelToken
    undefined,  // primaryApiKeyOverride
    {"x-custom-header": "value"} // extraHeaders
);
const response = await embedClient.embed(
    texts,
    "text-embedding-3-small",
    null, null, null, // encoding_format, dimensions, user
    preference // preference parameter
);
```

#### Retry Configuration
Configure retry behavior and backoff settings:

```javascript
const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

// Configure for more aggressive retrying
const preference = new RequestProcessingPreference(
    32,        // maxConcurrentRequests
    16,        // batchSize
    60.0,      // timeoutS
    undefined, // maxCharsPerRequest
    undefined, // pinInitialEndpointOnce
    undefined, // hedgeDelay
    undefined, // totalTimeoutS
    undefined, // hedgeBudgetPct
    0.10,      // retryBudgetPct (10% for retries)
    6,         // maxRetries (maximum allowed)
    500,       // initialBackoffMs (start with 500ms backoff)
    undefined, // cancelToken
    undefined, // primaryApiKeyOverride
    {"x-custom-header": "value"} // extraHeaders
);

const response = await embedClient.embed(
    texts,
    "text-embedding-3-small",
    null, null, null, // encoding_format, dimensions, user
    preference // preference parameter
);
```

#### Custom Headers
Use custom headers with all requests using RequestProcessingPreference:

```javascript
const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

const preference = new RequestProcessingPreference(
    4, // maxConcurrentRequests
    undefined, // batchSize
    30, // timeoutS
    undefined, // maxCharsPerRequest
    undefined, // pinInitialEndpointOnce
    undefined, // hedgeDelay
    undefined, // totalTimeoutS
    undefined, // hedgeBudgetPct
    undefined, // retryBudgetPct
    undefined, // maxRetries
    undefined, // initialBackoffMs
    undefined, // cancelToken
    undefined, // primaryApiKeyOverride
    { "x-custom-header": "value" } // extraHeaders
);

// Use with any method (embed, rerank, classify, batchPost)
const response = await client.embed(
    texts,
    "text-embedding-3-small",
    null, null, null, // encoding_format, dimensions, user
    preference // preference parameter
);

const batchResponse = await client.batchPost(
    "/v1/embeddings",
    payloads,
    preference // preference parameter (headers come from preference)
);
```

#### HTTP Version Selection
Choose between HTTP/1.1 and HTTP/2:

```javascript
// HTTP/1.1 (default for compatibility)
const clientHttp1 = new PerformanceClient(baseUrl, apiKey, 1);

// HTTP/2 (better performance for multiple requests)
const clientHttp2 = new PerformanceClient(baseUrl, apiKey, 2);
```

#### HTTP Proxy Support
Route all HTTP requests through a proxy (e.g., for connection pooling with Envoy):

```javascript
const { HttpClientWrapper } = require('@basetenlabs/performance-client');

// Create wrapper with HTTP proxy
const wrapper = new HttpClientWrapper(
    1,  // http_version
    "http://envoy-proxy.local:8080"  // proxy
);

// Share the wrapper across multiple clients
const client1 = new PerformanceClient(
    "https://api1.example.com",
    "your_key",
    undefined,  // http_version
    wrapper
);
const client2 = new PerformanceClient(
    "https://api2.example.com",
    "your_key",
    undefined,  // http_version
    wrapper
);
// Both clients will use the same connection pool and proxy
```

You can also specify the proxy directly when creating a client:

```javascript
const client = new PerformanceClient(
    "https://api.example.com",
    "your_key",
    undefined,  // http_version
    undefined,  // client_wrapper
    "http://envoy-proxy.local:8080"  // proxy
);
```

#### Short-lived Tokens

Short-lived credentials, such as Baseten access tokens obtained through workload identity
federation, can expire while a long-running client is still in use. Instead of an API key, pass
`credentials`: an object shaped like `Credentials` from `@basetenlabs/client`, such as
`WorkloadIdentityCredentials`. Its `accessToken(options)` is called on the main thread before
every HTTP attempt, and the resolved `token` is sent as `Authorization: Bearer <token>`. The SDK's
credentials cache the token and refresh it before it expires. This package does not depend on the
SDK; any object with the same method works.

- A `401` is returned as is, without retrying: on a model endpoint it can come from the model
  itself. When Baseten refused the token, the next request passes it as `refusedToken` so the
  credentials replace it.
- If `accessToken` throws, rejects or resolves without a string `token`, the call rejects without
  sending the request.
- `credentials` cannot be combined with `apiKey`, and the API key environment variables are not
  read. A per-call `primaryApiKeyOverride` still takes precedence.
- `Endpoint` health checks in an `EndpointPool` keep using each endpoint's own API key.

```javascript
const { WorkloadIdentityCredentials } = require('@basetenlabs/client');
const { PerformanceClient } = require('@basetenlabs/performance-client');

const client = new PerformanceClient(
  "https://model-yqv4yjjq.api.baseten.co/environments/production/sync",
  undefined, // apiKey
  undefined, // httpVersion
  undefined, // clientWrapper
  undefined, // proxy
  undefined, // endpointPool
  new WorkloadIdentityCredentials({
    identityTokenFile: "/var/run/secrets/tokens/baseten",
    trustRuleId: "my-trust-rule-id",
  }),
);
```

## API Reference

### Constructors

#### PerformanceClient

```javascript
new PerformanceClient(baseUrl, apiKey?, httpVersion?, clientWrapper?, proxy?, endpointPool?, credentials?, useHickoryDns?)
```

- `baseUrl` (string): The base URL for the API endpoint
- `apiKey` (string, optional): API key. If not provided, will use `BASETEN_API_KEY` or `OPENAI_API_KEY` environment variables
- `httpVersion` (number, optional): HTTP version to use (1 for HTTP/1.1, 2 for HTTP/2). Default: 2
- `clientWrapper` (HttpClientWrapper, optional): Custom HTTP client wrapper for advanced configuration
- `useHickoryDns` (boolean, default false) enables the shared DNS cache. With a custom wrapper, set it on the wrapper instead, e.g. `new HttpClientWrapper(2, undefined, true)`.
- `proxy` (string, optional): Proxy URL to route all HTTP requests through (e.g., "http://proxy:8080")
- `endpointPool` (EndpointPool, optional): Weighted endpoint routing with background health checks
- `credentials` (object, optional): Has `accessToken(options)` resolving to `{ token }`, like `WorkloadIdentityCredentials` from `@basetenlabs/client`, for short-lived tokens. Cannot be combined with `apiKey`. See [Short-lived Tokens](#short-lived-tokens)

#### RequestProcessingPreference

```javascript
new RequestProcessingPreference(maxConcurrentRequests?, batchSize?, timeoutS?, maxCharsPerRequest?, pinInitialEndpointOnce?, hedgeDelay?, totalTimeoutS?, hedgeBudgetPct?, retryBudgetPct?, maxRetries?, initialBackoffMs?, cancelToken?, primaryApiKeyOverride?, extraHeaders?, nonRetryableStatusCodes?, traceContext?, sendBatchKey?, compression?)
```

- `maxConcurrentRequests` (number, optional): Maximum number of parallel requests (default: 256)
- `batchSize` (number, optional): Number of items per batch (default: 8)
- `timeoutS` (number, optional): Per-request timeout in seconds (default: 3600.0)
- `maxCharsPerRequest` (number, optional): Character-based batching limit (default: 8000; range: 50-1,048,576)
- `pinInitialEndpointOnce` (boolean, optional): Route all initial requests in one operation to one selected endpoint (default: false)
- `hedgeDelay` (number, optional): Request hedging delay in seconds (default: undefined)
- `totalTimeoutS` (number, optional): Total timeout for the entire operation in seconds (default: undefined)
- `hedgeBudgetPct` (number, optional): Hedge budget percentage (default: 0.10, range: 0.0-3.0)
- `retryBudgetPct` (number, optional): Retry budget percentage (default: 0.05, range: 0.0-3.0)
- `maxRetries` (number, optional): Maximum number of HTTP status-code retries per request (default: 5, max: 6)
- `initialBackoffMs` (number, optional): Initial backoff duration in milliseconds (default: 125, range: 50-45000)
- `cancelToken` (CancellationToken, optional): Token for cancelling operations
- `primaryApiKeyOverride` (string, optional): Override API key for requests
- `extraHeaders` (Record<string, string>, optional): Custom headers to include with all requests
- `nonRetryableStatusCodes` (number[], optional): Status codes that should not be retried even if the default policy would retry them
- `traceContext` (TraceContext, optional): W3C trace context to forward to the model
- `sendBatchKey` (boolean, optional): Send the call's request ID as `x-baseten-batch-key` on every request, so a deployment running active-active across clusters serves the whole call from one cluster (default: false). Cannot be combined with `x-baseten-batch-key` in `extraHeaders`. Also settable as `preference.sendBatchKey = true`
- `compression` (string, optional): Compress request bodies. Supported: `"zstd"` (`Content-Encoding: zstd`) or `"br"`/`"brotli"` (`Content-Encoding: br`); `null`/`undefined` disables it (default: undefined). Cannot be combined with a `Content-Encoding` entry in `extraHeaders`. Also settable as `preference.compression = "zstd"`
- `requestBodyFormat` (string, optional) defaults to `"json"`. Set `preference.requestBodyFormat = "msgpack"` for an endpoint that accepts MessagePack request bodies. The client sets `Content-Type: application/msgpack` and handles response negotiation separately.

### Methods

#### embed(input, model, encodingFormat?, dimensions?, user?, preference?)

- `input` (Array<string>): List of texts to embed
- `model` (string): Model name
- `encodingFormat` (string, optional): Encoding format
- `dimensions` (number, optional): Number of dimensions
- `user` (string, optional): User identifier
- `preference` (RequestProcessingPreference, optional): Advanced configuration preference object

#### rerank(query, texts, rawScores?, model?, returnText?, truncate?, truncationDirection?, preference?)

- `query` (string): Query text
- `texts` (Array<string>): List of texts to rerank
- `rawScores` (boolean, optional): Return raw scores (default: false)
- `model` (string, optional): Model name for reranking
- `returnText` (boolean, optional): Return text in response (default: false)
- `truncate` (boolean, optional): Truncate long texts (default: false)
- `truncationDirection` (string, optional): "Left" or "Right" (default: "Right")
- `preference` (RequestProcessingPreference, optional): Advanced configuration preference object

#### classify(inputs, rawScores?, model?, truncate?, truncationDirection?, preference?)

- `inputs` (Array<string>): List of texts to classify
- `rawScores` (boolean, optional): Return raw scores (default: false)
- `model` (string, optional): Model name for classification
- `truncate` (boolean, optional): Truncate long texts (default: false)
- `truncationDirection` (string, optional): "Left" or "Right" (default: "Right")
- `preference` (RequestProcessingPreference, optional): Advanced configuration preference object

#### batchPost(urlPath, payloads, preference?)

- `urlPath` (string): URL path for the POST request
- `payloads` (Array<Object>): List of JSON payloads
- `preference` (RequestProcessingPreference, optional): Advanced configuration preference object (headers come from preference.extraHeaders)

## Error Handling

The client throws standard JavaScript errors for various failure cases:

```javascript
const { RequestProcessingPreference } = require('@basetenlabs/performance-client');

try {
    const preference = new RequestProcessingPreference();
    const response = await embedClient.embed(texts, "model", null, null, null, preference);
} catch (error) {
    if (error.message.includes('cannot be empty')) {
        console.error('Parameter validation error:', error.message);
    } else if (error.message.includes('HTTP')) {
        console.error('Network error:', error.message);
    } else {
        console.error('Other error:', error.message);
    }
}
```

## Testing

Run the test suite:

```bash
npm test
```

The tests use a simple built-in test framework and validate parameter handling, constructor behavior, and error conditions.

## Development

To build the native module:

```bash
# Install dependencies
npm install

# Build release version
npm run build

# Build debug version
npm run build:debug
```

## Releasing

To release a new version of the Node.js bindings:

1. **Update the version in `Cargo.toml`** - This is the source of truth for versioning
2. **Sync versions with NAPI** - Run the version sync command to update `package.json` and regenerate code:
   ```bash
   napi version
   ```
3. **Build the project** - This regenerates the `index.js` file with the correct version checks:
   ```bash
   npm run build
   ```
4. **Commit the changes** - Include both `Cargo.toml` and `package.json` updates:
   ```bash
   git add Cargo.toml package.json
   git commit -m "chore: bump version to x.y.z"
   ```
5. **Publish** - The CI will automatically publish when run via workflow dispatch and setting "release" or "next" as the publish type

### Important Notes
- Always update `Cargo.toml` first, then run `napi version` to sync to `package.json`
- The `napi version` command ensures version consistency between Rust and Node.js
- Rebuilding after version sync is crucial to update hardcoded version checks in the generated `index.js` file
- The CI will fail if `package.json` version doesn't match the built-in version checks

## Benchmarks

Like the Python version, this Node.js client provides significant performance improvements over standard HTTP clients, especially for high-throughput embedding and reranking workloads.

## License

MIT License

## Acknowledgements:
Venkatesh Narayan (Clay.com) for the prototpe of this here https://github.com/basetenlabs/truss/pull/1778
and Suren (Baseten) for getting a PoC and protyping the release pipeline. https://github.com/suren-atoyan/rust-ts-package

## System One decisions

Send independent requests to `/v1/systemone`; use a one-element array for one request.

```javascript
const response = await client.batchSystemOne([{
  state: "My invoice was charged twice.",
  questions: { route: {
    type: "choice",
    instructions: "Which team should handle this?",
    criteria: { billing: null, support: null },
  } },
}]);
console.log(response.data[0].answers.route);
```

Add `model` or backend-specific fields to each request as needed. `data` preserves
input order; the response also includes timings and headers. Existing request
preferences apply. Supported question types depend on the backend.
