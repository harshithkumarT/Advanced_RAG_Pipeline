export type Citation = { source: number; quote: string };
export type Claim = { text: string; citations: Citation[] };

export type SourceRef = {
  number: number;
  file_name: string;
  page: number;
  heading: string;
  passage: string;
  quotes: string[];
};

export type Answer = {
  answerable: boolean;
  claims: Claim[];
  sources: SourceRef[];
  nearest: SourceRef[];
  unsupported_claims?: number;
};

export type DocumentRecord = {
  doc_id: string;
  file_name: string;
  sha256: string;
  pages: number;
  chunks: number;
  status: "pending" | "indexed" | "failed";
  error: string | null;
  indexed_at: string;
};

export type Job = {
  job_id: string;
  kind: "upload" | "reindex";
  status: "pending" | "done" | "failed";
  file_name: string | null;
  created_at: string;
  record: DocumentRecord | null;
  records: DocumentRecord[] | null;
  error: string | null;
};

export type Turn = { role: "user" | "assistant"; content: string };

export type Stage = "rewriting" | "retrieving" | "generating";

export type ChatEvent =
  | { event: "trace"; data: { trace_id: string } }
  | { event: "status"; data: { stage: Stage; query?: string } }
  | { event: "answer"; data: { answer: Answer; query: string } }
  | { event: "error"; data: { message: string } }
  | { event: "done"; data: Record<string, never> };

export const REFUSAL_TEXT = "The documents don't cover this.";
