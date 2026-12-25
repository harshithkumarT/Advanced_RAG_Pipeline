import type { Answer, SourceRef } from "@/lib/types";
import { REFUSAL_TEXT } from "@/lib/types";

type Props = {
  answer: Answer;
  activeSource: SourceRef | null;
  onOpenSource: (source: SourceRef) => void;
};

function SourceButton({ source, active, onOpen }: { source: SourceRef; active: boolean; onOpen: () => void }) {
  return (
    <button type="button" className="source-row" aria-pressed={active} onClick={onOpen}>
      <span className="chip" aria-hidden="true">
        {source.number}
      </span>
      <span>
        <strong>{source.heading}</strong>
        <span className="muted">
          {" "}
          · {source.file_name}, page {source.page}
        </span>
      </span>
    </button>
  );
}

export default function AnswerView({ answer, activeSource, onOpenSource }: Props) {
  if (!answer.answerable) {
    return (
      <div>
        <p className="refusal">{REFUSAL_TEXT}</p>
        {answer.nearest.length > 0 && (
          <>
            <p className="list-label">Closest passages</p>
            <ul className="source-list">
              {answer.nearest.map((source) => (
                <li key={source.number}>
                  <SourceButton
                    source={source}
                    active={activeSource === source}
                    onOpen={() => onOpenSource(source)}
                  />
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    );
  }

  const byNumber = new Map(answer.sources.map((source) => [source.number, source]));
  return (
    <div>
      <p className="claims">
        {answer.claims.map((claim, index) => {
          const numbers = [...new Set(claim.citations.map((c) => c.source))];
          return (
            <span key={index}>
              {claim.text}
              {numbers.map((number) => {
                const source = byNumber.get(number);
                if (!source) return null;
                return (
                  <button
                    key={number}
                    type="button"
                    className="chip"
                    aria-label={`Source ${number}`}
                    aria-pressed={activeSource === source}
                    onClick={() => onOpenSource(source)}
                  >
                    {number}
                  </button>
                );
              })}{" "}
            </span>
          );
        })}
      </p>
      <p className="list-label">Sources</p>
      <ul className="source-list">
        {answer.sources.map((source) => (
          <li key={source.number}>
            <SourceButton source={source} active={activeSource === source} onOpen={() => onOpenSource(source)} />
          </li>
        ))}
      </ul>
    </div>
  );
}
