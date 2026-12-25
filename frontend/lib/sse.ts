import type { ChatEvent, Turn } from "./types";

export type RawEvent = { event: string; data: unknown };

/** Split a text/event-stream buffer into complete events plus the unfinished tail. */
export function parseSSE(buffer: string): { events: RawEvent[]; rest: string } {
  const normalised = buffer.replace(/\r\n/g, "\n");
  const blocks = normalised.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events: RawEvent[] = [];

  for (const block of blocks) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (data.length === 0) continue;
    try {
      events.push({ event, data: JSON.parse(data.join("\n")) });
    } catch {
      // A damaged block is dropped; the stream's own error/done events still arrive.
    }
  }
  return { events, rest };
}

export type ChatBody = { question: string; history: Turn[] };

/** POST a question and deliver each server event as it arrives. */
export async function streamChat(
  url: string,
  body: ChatBody,
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    throw new Error(
      response.status === 422
        ? "That question could not be sent. Shorten it, or reload the page to start a new conversation."
        : `The assistant is unavailable (HTTP ${response.status}).`,
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSSE(buffer);
    buffer = parsed.rest;
    for (const event of parsed.events) onEvent(event as ChatEvent);
  }
}
