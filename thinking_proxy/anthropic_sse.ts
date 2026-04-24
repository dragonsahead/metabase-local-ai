type ContentBlockEventType =
  | "content_block_start"
  | "content_block_delta"
  | "content_block_stop";

type ParsedSseRecord = {
  raw: string;
  eventType?: string;
  contentType?: ContentBlockEventType;
  contentIndex?: number;
  payload?: unknown;
};

type SseDocument = {
  records: ParsedSseRecord[];
  usesCrLf: boolean;
  hasTrailingSeparator: boolean;
};

type ContentBlockGroup = {
  start?: ParsedSseRecord;
  deltas: ParsedSseRecord[];
  stop?: ParsedSseRecord;
};

// Repairs Anthropic-compatible SSE streams emitted by local model servers.
// The normalizer is intentionally text-preserving where possible so unchanged
// streams keep their original line endings and trailing record separator.
export function normalizeAnthropicSse(text: string): string {
  return canonicalizeContentBlocks(moveStopsBeforeMessageEvents(text));
}

function parseSseDocument(text: string): SseDocument | undefined {
  const usesCrLf = text.includes("\r\n");
  const normalized = usesCrLf ? text.replace(/\r\n/g, "\n") : text;
  const hasTrailingSeparator = normalized.endsWith("\n\n");
  const chunks = normalized.split("\n\n");

  if (chunks.at(-1) === "") {
    chunks.pop();
  }

  if (chunks.length === 0) return undefined;

  return {
    records: chunks.map(parseSseRecord),
    usesCrLf,
    hasTrailingSeparator,
  };
}

function formatSseDocument(
  document: SseDocument,
  records: ParsedSseRecord[],
): string {
  let text = records.map((record) => record.raw).join("\n\n");
  if (document.hasTrailingSeparator) text += "\n\n";
  return document.usesCrLf ? text.replace(/\n/g, "\r\n") : text;
}

function parseSseRecord(raw: string): ParsedSseRecord {
  let eventName: string | undefined;
  const dataLines: string[] = [];

  for (const line of raw.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }

  const dataText = dataLines.join("\n");
  const payload = parsePayload(dataText);
  const eventType = getString(payload, "type") ?? eventName;
  const contentIndex =
    parseInteger(getValue(payload, "index")) ??
    parseIndexFromDataText(dataText);

  if (isContentBlockEvent(eventType) && contentIndex !== undefined) {
    return {
      raw,
      eventType,
      contentType: eventType,
      contentIndex,
      payload,
    };
  }

  return { raw, eventType, payload };
}

function parsePayload(dataText: string): unknown {
  if (dataText.length === 0) return undefined;

  try {
    return JSON.parse(dataText);
  } catch {
    return undefined;
  }
}

function getValue(value: unknown, key: string): unknown {
  return isPlainObject(value) ? value[key] : undefined;
}

function getString(value: unknown, key: string): string | undefined {
  const candidate = getValue(value, key);
  return typeof candidate === "string" ? candidate : undefined;
}

function parseInteger(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string" && /^\d+$/.test(value)) return Number(value);
  return undefined;
}

function parseIndexFromDataText(dataText: string): number | undefined {
  const match = dataText.match(/"index"\s*:\s*(\d+)/);
  return match ? Number(match[1]) : undefined;
}

function isContentBlockEvent(value: unknown): value is ContentBlockEventType {
  return (
    value === "content_block_start" ||
    value === "content_block_delta" ||
    value === "content_block_stop"
  );
}

function isContentBlockRecord(record: ParsedSseRecord): boolean {
  return record.contentType !== undefined && record.contentIndex !== undefined;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function createSseRecord(eventType: string, payload: unknown): ParsedSseRecord {
  return parseSseRecord(
    `event: ${eventType}\ndata: ${JSON.stringify(payload)}`,
  );
}

function moveStopsBeforeMessageEvents(text: string): string {
  const document = parseSseDocument(text);
  if (!document) return text;

  const { records } = document;
  if (!records.some(isContentBlockRecord)) return text;

  const openBlocks: number[] = [];
  const openSet = new Set<number>();
  const movedStopPositions = new Set<number>();
  const insertBefore = new Map<number, ParsedSseRecord[]>();

  // Track block indexes that have started but have not yet emitted a stop. If
  // another block or a message-level event appears first, move the matching stop
  // forward so the stream remains valid for strict Anthropic SSE consumers.
  const closeBlock = (index: number): void => {
    if (!openSet.delete(index)) return;
    const position = openBlocks.indexOf(index);
    if (position >= 0) openBlocks.splice(position, 1);
  };

  const queueStopBefore = (
    blockIndex: number,
    insertPosition: number,
  ): void => {
    const stopPosition = findNextStopPosition(
      records,
      movedStopPositions,
      blockIndex,
      insertPosition,
    );
    if (stopPosition === -1) return;

    movedStopPositions.add(stopPosition);
    insertBefore.set(insertPosition, [
      ...(insertBefore.get(insertPosition) ?? []),
      records[stopPosition],
    ]);
    closeBlock(blockIndex);
  };

  for (let position = 0; position < records.length; position++) {
    const record = records[position];

    if (
      record.contentType === "content_block_start" &&
      record.contentIndex !== undefined
    ) {
      for (const openIndex of [...openBlocks]) {
        if (openIndex !== record.contentIndex)
          queueStopBefore(openIndex, position);
      }
      if (!openSet.has(record.contentIndex)) {
        openSet.add(record.contentIndex);
        openBlocks.push(record.contentIndex);
      }
      continue;
    }

    if (
      record.contentType === "content_block_stop" &&
      record.contentIndex !== undefined
    ) {
      if (!movedStopPositions.has(position)) closeBlock(record.contentIndex);
      continue;
    }

    if (
      record.eventType === "message_delta" ||
      record.eventType === "message_stop"
    ) {
      for (const openIndex of [...openBlocks])
        queueStopBefore(openIndex, position);
    }
  }

  if (movedStopPositions.size === 0) return text;

  const rewrittenRecords: ParsedSseRecord[] = [];
  for (let position = 0; position < records.length; position++) {
    rewrittenRecords.push(...(insertBefore.get(position) ?? []));
    if (!movedStopPositions.has(position))
      rewrittenRecords.push(records[position]);
  }

  const rewrittenText = formatSseDocument(document, rewrittenRecords);
  return rewrittenText === text ? text : rewrittenText;
}

function findNextStopPosition(
  records: ParsedSseRecord[],
  movedStopPositions: Set<number>,
  blockIndex: number,
  fromPosition: number,
): number {
  for (let position = fromPosition + 1; position < records.length; position++) {
    if (movedStopPositions.has(position)) continue;

    const candidate = records[position];
    if (
      candidate.contentType === "content_block_stop" &&
      candidate.contentIndex === blockIndex
    ) {
      return position;
    }
  }

  return -1;
}

function canonicalizeContentBlocks(text: string): string {
  const document = parseSseDocument(text);
  if (!document) return text;

  const { records } = document;
  if (records.some((record) => record.eventType === "error")) return text;

  const firstBlockPosition = records.findIndex(isContentBlockRecord);
  if (firstBlockPosition === -1) return text;

  const lastBlockPosition = findLastIndex(records, isContentBlockRecord);
  if (lastBlockPosition < firstBlockPosition) return text;

  // Local servers can interleave text deltas and block starts in ways that are
  // legal SSE but awkward for the downstream Anthropic parser. Rebuild only the
  // content-block section and leave message-level events around it untouched.
  const { blockOrder, groups } = groupContentBlocks(
    records.slice(firstBlockPosition, lastBlockPosition + 1),
  );

  const rewrittenRecords = [
    ...records
      .slice(0, firstBlockPosition)
      .filter((record) => !isContentBlockRecord(record)),
    ...canonicalizeGroups(blockOrder, groups),
    ...records
      .slice(lastBlockPosition + 1)
      .filter((record) => !isContentBlockRecord(record)),
  ];

  const rewrittenText = formatSseDocument(document, rewrittenRecords);
  return rewrittenText === text ? text : rewrittenText;
}

function groupContentBlocks(records: ParsedSseRecord[]): {
  blockOrder: number[];
  groups: Map<number, ContentBlockGroup>;
} {
  const blockOrder: number[] = [];
  const groups = new Map<number, ContentBlockGroup>();

  const groupFor = (index: number): ContentBlockGroup => {
    const existing = groups.get(index);
    if (existing) return existing;

    const created: ContentBlockGroup = { deltas: [] };
    groups.set(index, created);
    blockOrder.push(index);
    return created;
  };

  for (const record of records) {
    if (!isContentBlockRecord(record)) continue;

    const { contentIndex } = record;
    if (contentIndex === undefined) continue;

    const group = groupFor(contentIndex);
    if (record.contentType === "content_block_start") {
      group.start ??= record;
    } else if (record.contentType === "content_block_delta") {
      group.deltas.push(record);
    } else {
      group.stop ??= record;
    }
  }

  return { blockOrder, groups };
}

function canonicalizeGroups(
  blockOrder: number[],
  groups: Map<number, ContentBlockGroup>,
): ParsedSseRecord[] {
  const records: ParsedSseRecord[] = [];

  for (const index of blockOrder) {
    const group = groups.get(index);
    if (!group?.start) continue;

    const startRecord = canonicalizeContentBlockStart(group.start);
    records.push(startRecord);

    if (contentBlockType(startRecord) === "text") {
      const mergedText = mergeTextDeltas(group.deltas);
      if (mergedText.length > 0)
        records.push(createTextDelta(index, mergedText));
    } else {
      records.push(...group.deltas);
    }

    records.push(group.stop ?? createContentBlockStop(index));
  }

  return records;
}

function canonicalizeContentBlockStart(
  record: ParsedSseRecord,
): ParsedSseRecord {
  if (!isPlainObject(record.payload)) return record;

  const contentBlock = record.payload.content_block;
  if (!isPlainObject(contentBlock)) return record;

  return createSseRecord(record.eventType ?? "content_block_start", {
    ...record.payload,
    content_block: canonicalContentBlock(contentBlock),
  });
}

function canonicalContentBlock(
  contentBlock: Record<string, unknown>,
): Record<string, unknown> {
  if (contentBlock.type === "text") {
    return { ...contentBlock, text: "" };
  }

  if (contentBlock.type === "thinking") {
    return { ...contentBlock, thinking: "", signature: "" };
  }

  if (
    contentBlock.type === "tool_use" ||
    contentBlock.type === "server_tool_use"
  ) {
    return {
      ...contentBlock,
      input: isPlainObject(contentBlock.input) ? contentBlock.input : {},
    };
  }

  return { ...contentBlock };
}

function contentBlockType(record: ParsedSseRecord): unknown {
  if (!isPlainObject(record.payload)) return undefined;

  const contentBlock = record.payload.content_block;
  return isPlainObject(contentBlock) ? contentBlock.type : undefined;
}

function mergeTextDeltas(deltas: ParsedSseRecord[]): string {
  const mergedText = deltas
    .map(textFromDelta)
    .filter((text): text is string => text !== undefined)
    .join("");

  return normalizeSuspiciousAssistantText(mergedText);
}

function textFromDelta(record: ParsedSseRecord): string | undefined {
  if (!isPlainObject(record.payload)) return undefined;

  const delta = record.payload.delta;
  if (!isPlainObject(delta)) return undefined;

  if (delta.type !== "text_delta" || typeof delta.text !== "string")
    return undefined;
  return delta.text;
}

function createTextDelta(index: number, text: string): ParsedSseRecord {
  return createSseRecord("content_block_delta", {
    type: "content_block_delta",
    index,
    delta: {
      type: "text_delta",
      text,
    },
  });
}

function createContentBlockStop(index: number): ParsedSseRecord {
  return createSseRecord("content_block_stop", {
    type: "content_block_stop",
    index,
  });
}

function normalizeSuspiciousAssistantText(text: string): string {
  const normalized = text.replace(/\r\n/g, "\n");
  const lines = normalized
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  if (!looksLikeOneWordPerLine(lines)) return text;

  // Some local models stream assistant prose as one short token per line. That
  // makes markdown links and punctuation unreadable after deltas are merged, so
  // collapse those fragments back into normal paragraphs.
  const collapsed = normalized
    .split(/\n{2,}/)
    .map(rebuildParagraph)
    .join("\n\n")
    .replace(/\s{2,}/g, " ")
    .replace(/\[\s+/g, "[")
    .replace(/\s+\]/g, "]")
    .replace(/\(\s+/g, "(")
    .replace(/\s+\)/g, ")")
    .replace(/`\s+/g, "`")
    .replace(/\s+`/g, "`")
    .replace(
      /\(metabase\s*:\s*\/\s*\/\s*([^)]+)\)/g,
      (_whole, inner: string) => {
        const path = inner.replace(/\s*\/\s*/g, "/").replace(/\s+/g, "");
        return `(metabase://${path})`;
      },
    );

  return collapsed === normalized ? text : collapsed;
}

function looksLikeOneWordPerLine(lines: string[]): boolean {
  if (lines.length < 8) return false;

  const shortLineCount = lines.filter((line) => line.length <= 16).length;
  return shortLineCount / lines.length >= 0.7;
}

function rebuildParagraph(paragraph: string): string {
  let rebuilt = "";

  for (const rawPiece of paragraph
    .split("\n")
    .filter((piece) => piece.trim().length > 0)) {
    const piece = rawPiece.trim();

    if (rebuilt.length === 0) {
      rebuilt = piece;
    } else if (/^\s+/.test(rawPiece)) {
      rebuilt += rawPiece;
    } else if (shouldAttachWithoutSpace(rebuilt, piece)) {
      rebuilt += piece;
    } else {
      rebuilt += ` ${piece}`;
    }
  }

  return rebuilt;
}

function shouldAttachWithoutSpace(
  previousText: string,
  nextPiece: string,
): boolean {
  const previousChar = previousText.at(-1) ?? "";
  const isShortContinuation =
    /^[a-z0-9]+$/.test(nextPiece) &&
    nextPiece.length <= 4 &&
    /[A-Za-z0-9]$/.test(previousChar);

  return (
    /^[,.;:!?)}\]`]+$/.test(nextPiece) ||
    /^[([{`]+$/.test(nextPiece) ||
    nextPiece === "/" ||
    nextPiece === ":" ||
    nextPiece === "://" ||
    "[({`/:-".includes(previousChar) ||
    isShortContinuation
  );
}

function findLastIndex<T>(
  items: readonly T[],
  predicate: (value: T) => boolean,
): number {
  for (let index = items.length - 1; index >= 0; index--) {
    if (predicate(items[index])) return index;
  }

  return -1;
}
