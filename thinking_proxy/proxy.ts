import { normalizeAnthropicSse } from "./anthropic_sse";
import {
  handleOpenAiMessagesRequest,
  isAnthropicMessagesPath,
  openAiTargetUrl,
} from "./openai_adapter";

// This file owns HTTP proxy concerns: auth, logging, forwarding, and response
// body normalization. Protocol translation lives in openai_adapter.ts, and SSE
// event repair lives in anthropic_sse.ts.
const encoder = new TextEncoder();
const decoder = new TextDecoder();

const PROXY_HOST = Bun.env.PROXY_HOST ?? "0.0.0.0";
const PROXY_PORT = Number(Bun.env.PROXY_PORT ?? "8080");

const TARGET_PROTOCOL = Bun.env.TARGET_PROTOCOL ?? "http";
const TARGET_HOST = Bun.env.TARGET_HOST ?? "localhost";
const TARGET_PORT = Number(Bun.env.TARGET_PORT ?? "3000");
const TARGET_ORIGIN = `${TARGET_PROTOCOL}://${TARGET_HOST}:${TARGET_PORT}`;

const MODEL_TYPE = (Bun.env.model_type ?? Bun.env.MODEL_TYPE ?? "local")
  .trim()
  .toLowerCase();
const MODEL_NAME = Bun.env.model_name ?? Bun.env.MODEL_NAME ?? "";
const REASONING_EFFORT = normalizeReasoningEffort(
  Bun.env.reasoning_effort ??
    Bun.env.REASONING_EFFORT ??
    Bun.env.reasoning ??
    Bun.env.REASONING,
);
const PROXY_API_KEY = Bun.env.proxy_api_key ?? Bun.env.PROXY_API_KEY;
const OLLAMA_MODEL_NAME = Bun.env.OLLAMA_MODEL_NAME ?? Bun.env.ollama_model_name ?? "mistral";
const EXTERNAL_API_KEY =
  Bun.env.external_api_key ??
  Bun.env.EXTERNAL_API_KEY ??
  Bun.env.openai_api_key ??
  Bun.env.OPENAI_API_KEY;

const LOG_BODY_LIMIT_BYTES = Number(Bun.env.LOG_BODY_LIMIT_BYTES ?? "4096");
const ENABLE_ANTHROPIC_SSE_SHIM =
  (Bun.env.ENABLE_ANTHROPIC_SSE_SHIM ?? "true").toLowerCase() !== "false";
const LOG_SEPARATOR = "=".repeat(80);

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
]);

let requestCounter = 0;

// Bun keeps this module loaded as the long-running service entrypoint.
Bun.serve({
  hostname: PROXY_HOST,
  port: PROXY_PORT,
  fetch: handleRequest,
});

console.log(`[proxy] Listening on ${PROXY_HOST}:${PROXY_PORT}`);
console.log(`[proxy] Model type: ${MODEL_TYPE}`);
console.log(`[proxy] Anthropic SSE shim enabled: ${ENABLE_ANTHROPIC_SSE_SHIM}`);
console.log(
  `[proxy] Proxy API key check enabled: ${PROXY_API_KEY !== undefined}`,
);
if (MODEL_TYPE === "openai") {
  console.log(
    `[proxy] Forwarding Anthropic messages to OpenAI model: ${MODEL_NAME}`,
  );
  console.log(`[proxy] Reasoning effort: ${REASONING_EFFORT ?? "<default>"}`);
} else {
  console.log(`[proxy] Forwarding to ${TARGET_ORIGIN}`);
}

async function handleRequest(req: Request): Promise<Response> {
  const requestId = ++requestCounter;
  const requestUrl = new URL(req.url);
  const incomingBody = new Uint8Array(await req.arrayBuffer());

  // The proxy has two operating modes:
  // - local: transparent forwarding to an Anthropic-compatible local server.
  // - openai: translate Anthropic /v1/messages requests to OpenAI Responses.
  if (MODEL_TYPE === "openai") {
    return handleOpenAiRequest(req, requestUrl, incomingBody, requestId);
  }

  if (MODEL_TYPE === "local") {
    return handleLocalRequest(req, requestUrl, incomingBody, requestId);
  }

  return jsonResponse({ error: `Unsupported model_type: ${MODEL_TYPE}` }, 500);
}

function maybeRewriteModelName(body: Uint8Array): Uint8Array {
  if (MODEL_TYPE !== "local" || body.byteLength === 0) return body;
  
  try {
    const text = decoder.decode(body);
    const obj = JSON.parse(text);
    if (obj.model) {
      obj.model = OLLAMA_MODEL_NAME;
      return encoder.encode(JSON.stringify(obj));
    }
  } catch {
    // Not JSON or parse failed, return unchanged
  }
  return body;
}

async function handleLocalRequest(
  req: Request,
  requestUrl: URL,
  incomingBody: Uint8Array,
  requestId: number,
): Promise<Response> {
  if (!proxyApiKeyMatches(req.headers)) {
    return unauthorizedResponse();
  }

  const targetUrl = buildTargetUrl(requestUrl);
  const incomingContentType = req.headers.get("content-type");
  const forwardHeaders = buildForwardHeaders(req.headers, incomingBody);

  logRequest(
    requestId,
    req.method,
    targetUrl,
    req.headers,
    incomingBody,
    incomingContentType,
  );
  
  const bodyToSend = maybeRewriteModelName(incomingBody);
  const upstreamResponse = await fetch(targetUrl, {
    method: req.method,
    headers: forwardHeaders,
    body: shouldSendBody(req.method) ? bodyToSend : undefined,
    redirect: "manual",
  });

  const upstreamBody = new Uint8Array(await upstreamResponse.arrayBuffer());
  const upstreamContentType = upstreamResponse.headers.get("content-type");
  const outgoingBody = maybeNormalizeAnthropicSseBody(
    upstreamBody,
    upstreamContentType,
    requestId,
    requestUrl.pathname,
  );
  const outgoingHeaders = buildResponseHeaders(
    upstreamResponse.headers,
    upstreamBody,
    outgoingBody,
  );

  logResponse(
    requestId,
    upstreamResponse.status,
    upstreamResponse.statusText,
    upstreamResponse.headers,
    outgoingBody,
    upstreamContentType,
  );

  return new Response(outgoingBody, {
    status: upstreamResponse.status,
    statusText: upstreamResponse.statusText,
    headers: outgoingHeaders,
  });
}

async function handleOpenAiRequest(
  req: Request,
  requestUrl: URL,
  incomingBody: Uint8Array,
  requestId: number,
): Promise<Response> {
  if (!proxyApiKeyMatches(req.headers)) {
    return unauthorizedResponse();
  }

  const targetUrl = openAiTargetUrl();
  const incomingContentType = req.headers.get("content-type");

  logRequest(
    requestId,
    req.method,
    targetUrl,
    req.headers,
    incomingBody,
    incomingContentType,
  );

  if (req.method !== "POST" || !isAnthropicMessagesPath(requestUrl.pathname)) {
    return jsonResponse(
      { error: "OpenAI mode only supports POST /v1/messages" },
      404,
    );
  }

  if (!EXTERNAL_API_KEY) {
    return jsonResponse(
      {
        error:
          "external_api_key or openai_api_key is required when model_type=openai",
      },
      500,
    );
  }

  if (!MODEL_NAME) {
    return jsonResponse(
      { error: "model_name is required when model_type=openai" },
      500,
    );
  }

  const upstreamResponse = await handleOpenAiMessagesRequest(incomingBody, {
    apiKey: EXTERNAL_API_KEY,
    modelName: MODEL_NAME,
    reasoningEffort: REASONING_EFFORT,
  });

  const outgoingBody = new Uint8Array(await upstreamResponse.arrayBuffer());
  const outgoingContentType = upstreamResponse.headers.get("content-type");

  logResponse(
    requestId,
    upstreamResponse.status,
    upstreamResponse.statusText,
    upstreamResponse.headers,
    outgoingBody,
    outgoingContentType,
  );

  return new Response(outgoingBody, {
    status: upstreamResponse.status,
    statusText: upstreamResponse.statusText,
    headers: upstreamResponse.headers,
  });
}

function buildTargetUrl(sourceUrl: URL): URL {
  return new URL(sourceUrl.pathname + sourceUrl.search, TARGET_ORIGIN);
}

function buildForwardHeaders(
  requestHeaders: Headers,
  incomingBody: Uint8Array,
): Headers {
  const headers = sanitizeHeaders(requestHeaders);
  headers.set("host", `${TARGET_HOST}:${TARGET_PORT}`);
  if (incomingBody.byteLength === 0) headers.delete("content-length");
  return headers;
}

function buildResponseHeaders(
  responseHeaders: Headers,
  upstreamBody: Uint8Array,
  outgoingBody: Uint8Array,
): Headers {
  const headers = sanitizeHeaders(responseHeaders);
  if (upstreamBody.byteLength !== outgoingBody.byteLength)
    headers.delete("content-length");
  return headers;
}

function sanitizeHeaders(input: Headers): Headers {
  const output = new Headers(input);
  // Hop-by-hop headers describe only the current connection and should not be
  // forwarded to the next HTTP hop.
  for (const key of HOP_BY_HOP_HEADERS) output.delete(key);
  return output;
}

function shouldSendBody(method: string): boolean {
  return method !== "GET" && method !== "HEAD";
}

function proxyApiKeyMatches(headers: Headers): boolean {
  if (!PROXY_API_KEY) return true;
  return requestApiKey(headers) === PROXY_API_KEY;
}

function requestApiKey(headers: Headers): string | undefined {
  const apiKey = headers.get("x-api-key");
  if (apiKey) return apiKey;

  const authorization = headers.get("authorization");
  const match = authorization?.match(/^Bearer\s+(.+)$/i);
  return match?.[1];
}

function unauthorizedResponse(): Response {
  return jsonResponse({ error: "Unauthorized" }, 401);
}

function normalizeReasoningEffort(
  value: string | undefined,
): string | undefined {
  const effort = value?.trim().toLowerCase();
  if (!effort) return undefined;

  const allowed = new Set([
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
  ]);
  if (allowed.has(effort)) return effort;

  console.error(`[proxy] Ignoring unsupported reasoning effort: ${value}`);
  return undefined;
}

function maybeNormalizeAnthropicSseBody(
  body: Uint8Array,
  contentType: string | null,
  requestId: number,
  requestPathname: string,
): Uint8Array {
  if (!shouldNormalizeAnthropicSse(body, contentType, requestPathname))
    return body;

  try {
    const text = decoder.decode(body);
    const normalized = normalizeAnthropicSse(text);
    if (normalized === text) return body;

    // Some local servers emit Anthropic SSE records in an order the Metabase
    // client cannot consume. Keep the upstream status and headers, but repair
    // the event body before returning it.
    console.log(`[proxy][${requestId}] normalized Anthropic SSE stream`);
    return encoder.encode(normalized);
  } catch (error) {
    console.error(
      `[proxy][${requestId}] Failed to normalize Anthropic SSE ordering:`,
      error,
    );
    return body;
  }
}

function shouldNormalizeAnthropicSse(
  body: Uint8Array,
  contentType: string | null,
  requestPathname: string,
): boolean {
  return (
    ENABLE_ANTHROPIC_SSE_SHIM &&
    body.byteLength > 0 &&
    contentType?.toLowerCase().includes("text/event-stream") === true &&
    isAnthropicMessagesPath(requestPathname)
  );
}

function isTextLike(contentType: string | null): boolean {
  if (!contentType) return false;

  const value = contentType.toLowerCase();
  return [
    "text/",
    "json",
    "xml",
    "x-www-form-urlencoded",
    "javascript",
    "svg",
  ].some((textType) => value.includes(textType));
}

function bodyPreview(
  body: Uint8Array,
  contentType: string | null,
  maxBytes = LOG_BODY_LIMIT_BYTES,
): string {
  if (body.byteLength === 0) return "<empty>";

  const preview =
    Number.isFinite(maxBytes) && maxBytes >= 0
      ? body.subarray(0, maxBytes)
      : body;
  const isTruncated = body.byteLength > preview.byteLength;
  let suffix = "";
  if (isTruncated) {
    suffix = ` ...<truncated ${body.byteLength - preview.byteLength} bytes>`;
  }

  if (!isTextLike(contentType)) {
    const encodedPreview = Buffer.from(preview).toString("base64");
    return `<binary ${body.byteLength} bytes, base64 preview: ${encodedPreview}>${suffix}`;
  }

  try {
    const text = decoder.decode(preview);
    return formatBodyText(text, contentType, isTruncated) + suffix;
  } catch {
    return `<unreadable text body: ${body.byteLength} bytes>`;
  }
}

function formatBodyText(
  text: string,
  contentType: string | null,
  isTruncated: boolean,
): string {
  if (isTruncated) return text;

  if (contentType?.toLowerCase().includes("text/event-stream")) {
    return formatSseText(text);
  }

  const prettyJson = prettyJsonText(text);
  return prettyJson ?? text;
}

function prettyJsonText(text: string): string | undefined {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return undefined;
  }
}

function formatSseText(text: string): string {
  const normalized = text.replace(/\r\n/g, "\n");
  const records = normalized
    .split("\n\n")
    .filter((record) => record.trim().length > 0);
  if (records.length === 0) return text;

  return records.map(formatSseRecord).join("\n\n");
}

function formatSseRecord(record: string): string {
  return record
    .split("\n")
    .map((line) => {
      if (!line.startsWith("data:")) return line;

      const data = line.slice("data:".length).trimStart();
      const prettyJson = prettyJsonText(data);
      return prettyJson ? `data:\n${indent(prettyJson, 2)}` : line;
    })
    .join("\n");
}

function indent(text: string, spaces: number): string {
  const prefix = " ".repeat(spaces);
  return text
    .split("\n")
    .map((line) => `${prefix}${line}`)
    .join("\n");
}

function logRequest(
  requestId: number,
  method: string,
  targetUrl: URL,
  headers: Headers,
  body: Uint8Array,
  contentType: string | null,
): void {
  console.log(LOG_SEPARATOR);
  console.log(`[proxy][${requestId}] REQUEST START`);
  console.log(`[proxy][${requestId}] -> ${method} ${targetUrl.toString()}`);
  console.log(
    `[proxy][${requestId}] request headers:`,
    headersToObject(headers),
  );
  console.log(
    `[proxy][${requestId}] request body:`,
    bodyPreview(body, contentType, -1),
  );
  console.log(`[proxy][${requestId}] REQUEST END`);
  console.log(LOG_SEPARATOR);
}

function logResponse(
  requestId: number,
  status: number,
  statusText: string,
  headers: Headers,
  body: Uint8Array,
  contentType: string | null,
): void {
  console.log(LOG_SEPARATOR);
  console.log(`[proxy][${requestId}] RESPONSE START`);
  console.log(`[proxy][${requestId}] <- ${status} ${statusText}`);
  console.log(
    `[proxy][${requestId}] response headers:`,
    headersToObject(headers),
  );
  console.log(
    `[proxy][${requestId}] response body:`,
    bodyPreview(body, contentType, -1),
  );
  console.log(`[proxy][${requestId}] RESPONSE END`);
  console.log(LOG_SEPARATOR);
}

function headersToObject(headers: Headers): Record<string, string> {
  const redactedHeaders = new Headers(headers);
  for (const key of ["authorization", "x-api-key"]) {
    if (redactedHeaders.has(key)) redactedHeaders.set(key, "<redacted>");
  }

  return Object.fromEntries(redactedHeaders.entries());
}

function jsonResponse(value: unknown, status: number): Response {
  return new Response(JSON.stringify(value), {
    status,
    headers: { "content-type": "application/json" },
  });
}
