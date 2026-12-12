export type JsonValue = null | boolean | number | string | Array<JsonValue> | { [key: string]: JsonValue }
/**
 * Which binding artifact the generated loader actually loaded: `'native'` for
 * a native addon, otherwise the `platformArchABI` of the WASI flavor. Every
 * flavor napi-rs can build is listed, because `NAPI_RS_NATIVE_LIBRARY_PATH`
 * can point the loader at a WASI artifact this package does not build itself.
 */
export declare const __napiBindingTarget: 'native' | 'wasm32-wasi' | 'wasm32-wasip1'

export declare class BatchPostIterator {
  [globalThis.Symbol.asyncIterator](): this
  next(): Promise<IteratorResult<BatchPostItem>>
  return(): Promise<IteratorResult<BatchPostItem>>
}

/** CancellationToken for cancelling async operations */
export declare class CancellationToken {
  /** Create a new cancellation token */
  constructor()
  /** Cancel all operations using this token */
  cancel(): void
  /** Check if cancellation has been requested */
  get isCancelled(): boolean
}

export declare class Endpoint {
  constructor(baseUrl: string, apiKey: string, clientWrapper: HttpClientWrapper, deepHealthUrl?: string | undefined | null, deploymentHealthPath?: string | undefined | null, healthCheckIntervalS?: number | undefined | null, healthCheckTimeoutS?: number | undefined | null, healthCheckRetries?: number | undefined | null, healthFailOnFirst?: boolean | undefined | null, deploymentTimeoutIsNoVote?: boolean | undefined | null, deepTimeoutIsNoVote?: boolean | undefined | null)
}

export declare class EndpointPool {
  constructor(endpoints: Array<Endpoint>, endpointWeights?: Array<number> | undefined | null)
}

export declare class HttpClientWrapper {
  constructor(httpVersion?: number | undefined | null, proxy?: string | undefined | null, useHickoryDns?: boolean | undefined | null)
}

export declare class PerformanceClient {
  constructor(baseUrl: string, apiKey?: string | undefined | null, httpVersion?: number | undefined | null, clientWrapper?: HttpClientWrapper | undefined | null, proxy?: string | undefined | null, endpointPool?: EndpointPool | undefined | null, credentials?: { accessToken(options: { signal?: AbortSignal; refusedToken?: string }): Promise<{ token: string }> }, useHickoryDns?: boolean | undefined | null)
  getClientWrapper(): HttpClientWrapper
  embed(input: Array<string>, model: string, encodingFormat?: string | undefined | null, dimensions?: number | undefined | null, user?: string | undefined | null, preference?: RequestProcessingPreference | undefined | null): Promise<any>
  rerank(query: string, texts: Array<string>, rawScores?: boolean | undefined | null, model?: string | undefined | null, returnText?: boolean | undefined | null, truncate?: boolean | undefined | null, truncationDirection?: string | undefined | null, preference?: RequestProcessingPreference | undefined | null): Promise<any>
  classify(inputs: Array<string>, model?: string | undefined | null, rawScores?: boolean | undefined | null, truncate?: boolean | undefined | null, truncationDirection?: string | undefined | null, preference?: RequestProcessingPreference | undefined | null): Promise<any>
  /** Send one System One POST per request, preserving response order and backend fields. */
  batchSystemOne(requests: Array<Record<string, JsonValue>>, preference?: RequestProcessingPreference | undefined | null): Promise<any>
  /** Yield one response at a time in completion order. */
  batchPostAsCompleted(urlPath: string, payloads: Array<JsonValue>, preference?: RequestProcessingPreference | undefined | null, method?: string | undefined | null): AsyncIterableIterator<BatchPostItem>
  batchPost(urlPath: string, payloads: Array<JsonValue>, preference?: RequestProcessingPreference | undefined | null, method?: string | undefined | null): Promise<any>
}

/** Provides sensible defaults and getters for all properties. */
export declare class RequestProcessingPreference {
  constructor(maxConcurrentRequests?: number | undefined | null, batchSize?: number | undefined | null, timeoutS?: number | undefined | null, maxCharsPerRequest?: number | undefined | null, pinInitialEndpointOnce?: boolean | undefined | null, hedgeDelay?: number | undefined | null, totalTimeoutS?: number | undefined | null, hedgeBudgetPct?: number | undefined | null, retryBudgetPct?: number | undefined | null, maxRetries?: number | undefined | null, initialBackoffMs?: number | undefined | null, cancelToken?: CancellationToken | undefined | null, primaryApiKeyOverride?: string | undefined | null, extraHeaders?: Record<string, string> | undefined | null, nonRetryableStatusCodes?: Array<number> | undefined | null, traceContext?: TraceContext | undefined | null, sendBatchKey?: boolean | undefined | null, compression?: string | undefined | null, requestBodyFormat?: string | undefined | null)
  set traceContext(context: TraceContext | undefined | null)
  get traceContext(): TraceContext | null
  get maxConcurrentRequests(): number
  get batchSize(): number
  get timeoutS(): number
  get maxCharsPerRequest(): number | null
  get hedgeDelay(): number | null
  get pinInitialEndpointOnce(): boolean
  set sendBatchKey(value: boolean)
  get sendBatchKey(): boolean
  set compression(value: string | undefined | null)
  get compression(): string | null
  set requestBodyFormat(value: string | undefined | null)
  get requestBodyFormat(): string
  get totalTimeoutS(): number | null
  get hedgeBudgetPct(): number
  get retryBudgetPct(): number
  get maxRetries(): number
  get initialBackoffMs(): number
  get primaryApiKeyOverride(): string | null
  get extraHeaders(): Record<string, string> | null
  get nonRetryableStatusCodes(): Array<number>
}

/** One completed request. Duration is measured in seconds. */
export interface BatchPostItem {
  index: number
  data: JsonValue
  responseHeaders: Record<string, string>
  duration: number
}

/** Explicit caller-owned W3C parent context. */
export interface TraceContext {
  traceparent: string
  tracestate?: string
}
