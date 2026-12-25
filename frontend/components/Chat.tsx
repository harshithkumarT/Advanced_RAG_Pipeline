"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import AnswerView from "@/components/AnswerView";
import SourcePanel from "@/components/SourcePanel";
import { API_BASE, sendFeedback } from "@/lib/api";
import { streamChat } from "@/lib/sse";
import type { Answer, ChatEvent, SourceRef, Stage, Turn } from "@/lib/types";
import { REFUSAL_TEXT } from "@/lib/types";

type Exchange = {
  id: number;
  question: string;
  state: "working" | "done" | "error" | "stopped";
  stage: Stage | null;
  answer: Answer | null;
  error: string | null;
  traceId: string | null;
  rating: "up" | "down" | null;
};

const STAGE_TEXT: Record<Stage, string> = {
  rewriting: "Rewriting question…",
  retrieving: "Searching documents…",
  generating: "Writing answer…",
};

const EXAMPLES = [
  "How many days a week can I work remotely?",
  "Who approves an expense above 25,000?",
  "What is the API endpoint for submitting leave requests?",
];

const MAX_HISTORY_TURNS = 20;

function answerText(answer: Answer): string {
  return answer.answerable ? answer.claims.map((claim) => claim.text).join(" ") : REFUSAL_TEXT;
}

const MAX_TURN_CHARS = 8000; // the API's limit per history turn

function historyOf(exchanges: Exchange[]): Turn[] {
  const turns: Turn[] = [];
  for (const exchange of exchanges) {
    if (exchange.state !== "done" || !exchange.answer) continue;
    turns.push({ role: "user", content: exchange.question });
    turns.push({ role: "assistant", content: answerText(exchange.answer).slice(0, MAX_TURN_CHARS) });
  }
  return turns.slice(-MAX_HISTORY_TURNS);
}

export default function Chat() {
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [openSource, setOpenSource] = useState<SourceRef | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [exchanges]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const patch = useCallback((id: number, change: Partial<Exchange>) => {
    setExchanges((all) => all.map((item) => (item.id === id ? { ...item, ...change } : item)));
  }, []);

  const ask = useCallback(
    async (question: string, previous: Exchange[]) => {
      const id = nextId.current++;
      const exchange: Exchange = {
        id, question, state: "working", stage: "retrieving", answer: null, error: null, traceId: null, rating: null,
      };
      setExchanges([...previous, exchange]);
      setBusy(true);

      const controller = new AbortController();
      abortRef.current = controller;
      let finished = false;

      const onEvent = (event: ChatEvent) => {
        if (event.event === "trace") patch(id, { traceId: event.data.trace_id });
        else if (event.event === "status") patch(id, { stage: event.data.stage });
        else if (event.event === "answer") {
          finished = true;
          patch(id, { state: "done", stage: null, answer: event.data.answer });
        } else if (event.event === "error") {
          finished = true;
          patch(id, { state: "error", stage: null, error: event.data.message });
        }
      };

      try {
        await streamChat(`${API_BASE}/chat`, { question, history: historyOf(previous) }, onEvent, controller.signal);
        if (!finished) patch(id, { state: "error", stage: null, error: "The connection closed before an answer arrived." });
      } catch (error) {
        if (finished) {
          // The answer (or the server's own error) already arrived; a dropped connection afterwards changes nothing.
        } else if (controller.signal.aborted) patch(id, { state: "stopped", stage: null });
        else {
          const message = error instanceof TypeError ? "Could not reach the assistant. Check your connection." : (error as Error).message;
          patch(id, { state: "error", stage: null, error: message });
        }
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
        setBusy(false);
        inputRef.current?.focus();
      }
    },
    [patch],
  );

  const submit = () => {
    const question = draft.trim();
    if (!question || busy) return;
    setDraft("");
    void ask(question, exchanges);
  };

  const retry = (exchange: Exchange) => {
    if (busy) return;
    void ask(exchange.question, exchanges.filter((item) => item.id !== exchange.id));
  };

  const rate = async (exchange: Exchange, rating: "up" | "down") => {
    if (!exchange.traceId || exchange.rating) return;
    patch(exchange.id, { rating });
    try {
      await sendFeedback({ trace_id: exchange.traceId, rating, question: exchange.question });
    } catch {
      patch(exchange.id, { rating: null });
    }
  };

  const closePanel = useCallback(() => setOpenSource(null), []);

  return (
    <div className={openSource ? "workspace with-panel" : "workspace"}>
      <main className="chat">
        <div className="thread" aria-live="polite">
          {exchanges.length === 0 && (
            <section className="welcome">
              <h1>Ask about company documents</h1>
              <p className="muted">
                Each sentence in an answer has to quote the document it cites, and the quote is checked
                against that document. If the documents don&apos;t cover your question, you&apos;ll be told so.
              </p>
              <ul className="examples">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <button type="button" className="ghost" disabled={busy} onClick={() => void ask(example, exchanges)}>
                      {example}
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {exchanges.map((exchange) => (
            <article key={exchange.id} className="exchange">
              <p className="question">{exchange.question}</p>
              <div className="reply">
                {exchange.state === "working" && (
                  <p className="status" role="status">
                    <span className="spinner" aria-hidden="true" />
                    {exchange.stage ? STAGE_TEXT[exchange.stage] : "Working…"}
                  </p>
                )}
                {exchange.state === "stopped" && <p className="muted">Stopped.</p>}
                {exchange.state === "error" && (
                  <div className="error" role="alert">
                    <p>{exchange.error}</p>
                    <button type="button" className="ghost" disabled={busy} onClick={() => retry(exchange)}>
                      Retry
                    </button>
                  </div>
                )}
                {exchange.state === "done" && exchange.answer && (
                  <>
                    <AnswerView answer={exchange.answer} activeSource={openSource} onOpenSource={setOpenSource} />
                    <div className="feedback">
                      <button
                        type="button"
                        className="ghost small"
                        aria-pressed={exchange.rating === "up"}
                        disabled={exchange.rating !== null}
                        onClick={() => void rate(exchange, "up")}
                      >
                        Helpful
                      </button>
                      <button
                        type="button"
                        className="ghost small"
                        aria-pressed={exchange.rating === "down"}
                        disabled={exchange.rating !== null}
                        onClick={() => void rate(exchange, "down")}
                      >
                        Not helpful
                      </button>
                      {exchange.rating && <span className="muted small">Thanks for the feedback.</span>}
                    </div>
                  </>
                )}
              </div>
            </article>
          ))}
          <div ref={endRef} />
        </div>

        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <label htmlFor="question" className="visually-hidden">
            Your question
          </label>
          <textarea
            id="question"
            ref={inputRef}
            rows={2}
            maxLength={2000}
            placeholder="Ask a question about the documents"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                submit();
              }
            }}
          />
          {busy ? (
            <button type="button" className="secondary" onClick={() => abortRef.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" className="primary" disabled={!draft.trim()}>
              Ask
            </button>
          )}
        </form>
      </main>

      {openSource && <SourcePanel source={openSource} onClose={closePanel} />}
    </div>
  );
}
