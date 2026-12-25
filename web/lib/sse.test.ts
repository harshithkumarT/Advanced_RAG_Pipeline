import { describe, expect, it } from "vitest";
import { parseSSE } from "./sse";

describe("parseSSE", () => {
  it("reads two complete events from one buffer", () => {
    const { events, rest } = parseSSE(
      'event: trace\ndata: {"trace_id":"t1"}\n\nevent: status\ndata: {"stage":"retrieving"}\n\n',
    );
    expect(events).toEqual([
      { event: "trace", data: { trace_id: "t1" } },
      { event: "status", data: { stage: "retrieving" } },
    ]);
    expect(rest).toBe("");
  });

  it("keeps an unfinished event as rest until its end arrives", () => {
    const first = parseSSE('event: trace\ndata: {"trace_id":"t1"}\n\nevent: ans');
    expect(first.events).toHaveLength(1);
    expect(first.rest).toBe("event: ans");
    const second = parseSSE(first.rest + 'wer\ndata: {"answer":1}\n\n');
    expect(second.events).toEqual([{ event: "answer", data: { answer: 1 } }]);
    expect(second.rest).toBe("");
  });

  it("accepts CRLF line endings", () => {
    const { events } = parseSSE('event: done\r\ndata: {}\r\n\r\n');
    expect(events).toEqual([{ event: "done", data: {} }]);
  });

  it("skips a block whose data is not valid JSON instead of throwing", () => {
    const { events } = parseSSE('event: status\ndata: {oops\n\nevent: done\ndata: {}\n\n');
    expect(events).toEqual([{ event: "done", data: {} }]);
  });

  it("ignores comment and keep-alive lines", () => {
    const { events } = parseSSE(': ping\n\nevent: done\ndata: {}\n\n');
    expect(events).toEqual([{ event: "done", data: {} }]);
  });
});
