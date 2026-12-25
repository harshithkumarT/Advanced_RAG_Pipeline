"use client";

import { useEffect, useRef } from "react";
import { splitByQuotes } from "@/lib/highlight";
import type { SourceRef } from "@/lib/types";

export default function SourcePanel({ source, onClose }: { source: SourceRef; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);

  // Remember what opened the panel and hand focus back to it on close.
  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    return () => {
      if (opener?.isConnected) opener.focus();
    };
  }, []);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [source, onClose]);

  const parts = splitByQuotes(source.passage, source.quotes);
  return (
    <aside className="panel" aria-label={`Source ${source.number}`}>
      <div className="panel-head">
        <div>
          <h2>{source.heading}</h2>
          <p className="muted">
            {source.file_name} · page {source.page}
          </p>
        </div>
        <button ref={closeRef} type="button" className="ghost" onClick={onClose} aria-label="Close source">
          Close
        </button>
      </div>
      <p className="passage">
        {parts.map((part, index) => (part.hit ? <mark key={index}>{part.text}</mark> : part.text))}
      </p>
      {source.quotes.length > 0 && (
        <p className="muted small">Highlighted text is what the answer relies on.</p>
      )}
    </aside>
  );
}
