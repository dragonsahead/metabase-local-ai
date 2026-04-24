const encoder = new TextEncoder();
const decoder = new TextDecoder();

const OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses";

type JsonRecord = Record<string, unknown>;

type OpenAiAdapterOptions = {
  apiKey: string;
  modelName: string;
  reasoningEffort?: string;
};

type AnthropicMessage = {
  id: string;
  type: "message";
  role: "assistant";
  model: string;
  content: JsonRecord[];
  stop_reason: string;
  stop_sequence: null;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
};

export function isAnthropicMessagesPath(pathname: string): boolean {
  return /\/v1\/messages\/?$/.test(pathname);
}

export function openAiTargetUrl(): URL {
  return new URL(OPENAI_RESPONSES_URL);
}

export async function handleOpenAiMessagesRequest(
  body: Uint8Array,
  options: OpenAiAdapterOptions,
): Promise<Response> {
  const anthropicRequest = parseJsonBody(body);
  if (!anthropicRequest) {
    return jsonResponse(
      { error: { message: "Invalid JSON request body" } },
      400,
    );
  }

  const stream = anthropicRequest.stream === true;
  // The OpenAI Responses API handles the actual model call. This adapter keeps
  // Metabase's Anthropic-shaped request and response contract stable.
  const upstreamBody = buildOpenAiRequest(
    anthropicRequest,
    options.modelName,
    options.reasoningEffort,
  );
  const upstreamResponse = await fetch(OPENAI_RESPONSES_URL, {
    method: "POST",
    headers: {
      authorization: `Bearer ${options.apiKey}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(upstreamBody),
  });

  const upstreamBytes = new Uint8Array(await upstreamResponse.arrayBuffer());
  if (!upstreamResponse.ok) {
    return new Response(upstreamBytes, {
      status: upstreamResponse.status,
      statusText: upstreamResponse.statusText,
      headers: copyContentHeaders(upstreamResponse.headers),
    });
  }

  const upstreamJson = parseJsonBody(upstreamBytes);
  if (!upstreamJson) {
    return jsonResponse(
      { error: { message: "OpenAI returned invalid JSON" } },
      502,
    );
  }

  const message = openAiResponseToAnthropicMessage(
    upstreamJson,
    options.modelName,
  );
  if (stream) {
    return new Response(encoder.encode(anthropicMessageToSse(message)), {
      headers: {
        "content-type": "text/event-stream",
        "cache-control": "no-cache",
        connection: "keep-alive",
      },
    });
  }

  return jsonResponse(message, 200);
}

function buildOpenAiRequest(
  anthropicRequest: JsonRecord,
  modelName: string,
  reasoningEffort: string | undefined,
): JsonRecord {
  const request: JsonRecord = {
    model: normalizeModelName(modelName),
    input: anthropicMessagesToResponseInput(anthropicRequest.messages),
    stream: false,
    store: false,
  };

  if (reasoningEffort) {
    request.reasoning = { effort: reasoningEffort };
  }

  const instructions = systemToInstructions(anthropicRequest.system);
  if (instructions) request.instructions = instructions;

  const maxTokens = integerFrom(anthropicRequest.max_tokens);
  if (maxTokens !== undefined) request.max_output_tokens = maxTokens;

  copyNumber(anthropicRequest, request, "temperature");
  copyNumber(anthropicRequest, request, "top_p");

  const tools = anthropicToolsToOpenAiTools(anthropicRequest.tools);
  if (tools.length > 0) {
    request.tools = tools;
    // Anthropic and OpenAI use different tool choice enums, but the behavior
    // maps cleanly enough for the modes Metabase sends.
    request.tool_choice =
      anthropicToolChoiceToOpenAi(anthropicRequest.tool_choice) ?? "auto";
  }

  return request;
}

function normalizeModelName(modelName: string): string {
  const trimmed = modelName.trim();
  if (trimmed === "gpt5.5") return "gpt-5.5";
  if (/^gpt\d/.test(trimmed)) return trimmed.replace(/^gpt/, "gpt-");
  return trimmed;
}

function systemToInstructions(system: unknown): string | undefined {
  if (typeof system === "string") return system;
  if (!Array.isArray(system)) return undefined;

  const text = system
    .map((part) =>
      isRecord(part) && typeof part.text === "string" ? part.text : undefined,
    )
    .filter((part): part is string => part !== undefined)
    .join("\n");

  return text || undefined;
}

function anthropicMessagesToResponseInput(messages: unknown): JsonRecord[] {
  if (!Array.isArray(messages)) return [];

  return messages.flatMap((message) => {
    if (!isRecord(message)) return [];

    const role = message.role === "assistant" ? "assistant" : "user";
    return anthropicContentToResponseInput(role, message.content);
  });
}

function anthropicContentToResponseInput(
  role: string,
  content: unknown,
): JsonRecord[] {
  if (typeof content === "string") {
    return [{ type: "message", role, content }];
  }

  if (!Array.isArray(content)) {
    return [{ type: "message", role, content: stringifyUnknown(content) }];
  }

  const input: JsonRecord[] = [];
  let textBuffer: string[] = [];

  // Consecutive Anthropic text blocks are sent as one OpenAI message item so the
  // adapter does not introduce artificial turns between fragments.
  const flushText = (): void => {
    const text = textBuffer.join("\n");
    textBuffer = [];
    if (text.length > 0) input.push({ type: "message", role, content: text });
  };

  for (const block of content) {
    if (!isRecord(block)) continue;

    if (block.type === "text" && typeof block.text === "string") {
      textBuffer.push(block.text);
      continue;
    }

    flushText();

    if (block.type === "tool_use") {
      input.push(anthropicToolUseToFunctionCall(block));
    } else if (block.type === "tool_result") {
      input.push(anthropicToolResultToFunctionOutput(block));
    } else {
      textBuffer.push(stringifyUnknown(block));
    }
  }

  flushText();
  return input;
}

function anthropicToolUseToFunctionCall(block: JsonRecord): JsonRecord {
  const callId = stringFrom(block.id) ?? `call_${crypto.randomUUID()}`;

  return {
    type: "function_call",
    call_id: callId.slice(0, 64),
    name: stringFrom(block.name) ?? "unknown_tool",
    arguments: JSON.stringify(isRecord(block.input) ? block.input : {}),
    status: "completed",
  };
}

function anthropicToolResultToFunctionOutput(block: JsonRecord): JsonRecord {
  return {
    type: "function_call_output",
    call_id: stringFrom(block.tool_use_id) ?? `call_${crypto.randomUUID()}`,
    output: toolResultContentToString(block.content),
    status: block.is_error === true ? "incomplete" : "completed",
  };
}

function toolResultContentToString(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return stringifyUnknown(content);

  const text = content
    .map((part) =>
      isRecord(part) && typeof part.text === "string" ? part.text : undefined,
    )
    .filter((part): part is string => part !== undefined)
    .join("\n");

  return text || stringifyUnknown(content);
}

function anthropicToolsToOpenAiTools(tools: unknown): JsonRecord[] {
  if (!Array.isArray(tools)) return [];

  return tools.flatMap((tool) => {
    if (!isRecord(tool) || typeof tool.name !== "string") return [];

    return [
      {
        type: "function",
        name: tool.name,
        description:
          typeof tool.description === "string" ? tool.description : "",
        parameters: isRecord(tool.input_schema)
          ? tool.input_schema
          : { type: "object" },
        strict: false,
      },
    ];
  });
}

function anthropicToolChoiceToOpenAi(toolChoice: unknown): unknown {
  if (!isRecord(toolChoice)) return undefined;

  if (toolChoice.type === "auto") return "auto";
  if (toolChoice.type === "any") return "required";
  if (toolChoice.type === "none") return "none";
  if (toolChoice.type === "tool" && typeof toolChoice.name === "string") {
    return { type: "function", name: toolChoice.name };
  }

  return undefined;
}

function openAiResponseToAnthropicMessage(
  response: JsonRecord,
  requestedModel: string,
): AnthropicMessage {
  const content = openAiOutputToAnthropicContent(response.output);
  const hasToolUse = content.some((block) => block.type === "tool_use");

  return {
    id: stringFrom(response.id) ?? `msg_${crypto.randomUUID()}`,
    type: "message",
    role: "assistant",
    model: stringFrom(response.model) ?? normalizeModelName(requestedModel),
    content,
    stop_reason: stopReasonFromResponse(response, hasToolUse),
    stop_sequence: null,
    usage: {
      input_tokens: integerFrom(valueAt(response.usage, "input_tokens")) ?? 0,
      output_tokens: integerFrom(valueAt(response.usage, "output_tokens")) ?? 0,
    },
  };
}

function openAiOutputToAnthropicContent(output: unknown): JsonRecord[] {
  if (!Array.isArray(output)) return [];

  return output.flatMap((item) => {
    if (!isRecord(item)) return [];

    if (item.type === "message") {
      return openAiMessageContentToTextBlocks(item.content);
    }

    if (item.type === "function_call") {
      return [openAiFunctionCallToToolUse(item)];
    }

    return [];
  });
}

function openAiMessageContentToTextBlocks(content: unknown): JsonRecord[] {
  if (!Array.isArray(content)) return [];

  const text = content
    .map((part) => {
      if (!isRecord(part)) return undefined;
      if (part.type === "output_text" && typeof part.text === "string")
        return part.text;
      if (part.type === "text" && typeof part.text === "string")
        return part.text;
      return undefined;
    })
    .filter((part): part is string => part !== undefined)
    .join("");

  return text ? [{ type: "text", text }] : [];
}

function openAiFunctionCallToToolUse(item: JsonRecord): JsonRecord {
  return {
    type: "tool_use",
    id:
      stringFrom(item.call_id) ??
      stringFrom(item.id) ??
      `call_${crypto.randomUUID()}`,
    name: stringFrom(item.name) ?? "unknown_tool",
    input: parseJsonObject(stringFrom(item.arguments)) ?? {},
  };
}

function stopReasonFromResponse(
  response: JsonRecord,
  hasToolUse: boolean,
): string {
  if (hasToolUse) return "tool_use";

  const incompleteReason = valueAt(response.incomplete_details, "reason");
  if (incompleteReason === "max_output_tokens") return "max_tokens";

  return "end_turn";
}

function anthropicMessageToSse(message: AnthropicMessage): string {
  const events: string[] = [
    sseEvent("message_start", {
      type: "message_start",
      message: {
        ...message,
        content: [],
        stop_reason: null,
        usage: {
          input_tokens: message.usage.input_tokens,
          output_tokens: 0,
        },
      },
    }),
  ];

  message.content.forEach((block, index) => {
    events.push(...contentBlockToSse(index, block));
  });

  // Return a complete Anthropic SSE transcript even though OpenAI was called in
  // non-streaming mode. Metabase only requires the event shape, not token-level
  // streaming from the upstream provider.
  events.push(
    sseEvent("message_delta", {
      type: "message_delta",
      delta: {
        stop_reason: message.stop_reason,
        stop_sequence: null,
      },
      usage: {
        output_tokens: message.usage.output_tokens,
      },
    }),
    sseEvent("message_stop", { type: "message_stop" }),
  );

  return `${events.join("\n\n")}\n\n`;
}

function contentBlockToSse(index: number, block: JsonRecord): string[] {
  if (block.type === "tool_use") {
    return toolUseBlockToSse(index, block);
  }

  const text = typeof block.text === "string" ? block.text : "";
  return [
    sseEvent("content_block_start", {
      type: "content_block_start",
      index,
      content_block: { type: "text", text: "" },
    }),
    sseEvent("content_block_delta", {
      type: "content_block_delta",
      index,
      delta: { type: "text_delta", text },
    }),
    sseEvent("content_block_stop", {
      type: "content_block_stop",
      index,
    }),
  ];
}

function toolUseBlockToSse(index: number, block: JsonRecord): string[] {
  const inputJson = JSON.stringify(isRecord(block.input) ? block.input : {});

  return [
    sseEvent("content_block_start", {
      type: "content_block_start",
      index,
      content_block: {
        type: "tool_use",
        id: block.id,
        name: block.name,
        input: {},
      },
    }),
    sseEvent("content_block_delta", {
      type: "content_block_delta",
      index,
      delta: {
        type: "input_json_delta",
        partial_json: inputJson,
      },
    }),
    sseEvent("content_block_stop", {
      type: "content_block_stop",
      index,
    }),
  ];
}

function sseEvent(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}`;
}

function copyContentHeaders(headers: Headers): Headers {
  const output = new Headers();
  const contentType = headers.get("content-type");
  if (contentType) output.set("content-type", contentType);
  return output;
}

function jsonResponse(value: unknown, status: number): Response {
  return new Response(encoder.encode(JSON.stringify(value)), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function parseJsonBody(body: Uint8Array): JsonRecord | undefined {
  try {
    const parsed = JSON.parse(decoder.decode(body));
    return isRecord(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

function parseJsonObject(value: string | undefined): JsonRecord | undefined {
  if (!value) return undefined;

  try {
    const parsed = JSON.parse(value);
    return isRecord(parsed) ? parsed : undefined;
  } catch {
    return undefined;
  }
}

function copyNumber(from: JsonRecord, to: JsonRecord, key: string): void {
  if (typeof from[key] === "number") to[key] = from[key];
}

function integerFrom(value: unknown): number | undefined {
  return typeof value === "number" && Number.isInteger(value)
    ? value
    : undefined;
}

function stringFrom(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function valueAt(value: unknown, key: string): unknown {
  return isRecord(value) ? value[key] : undefined;
}

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stringifyUnknown(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}
