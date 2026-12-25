import type { DocumentRecord } from "./types";

/** Same-origin by default (proxied to the backend by next.config.ts).
 *  Set NEXT_PUBLIC_API_URL to call the backend directly instead. */
export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "") + "/api";

async function failure(response: Response): Promise<Error> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") return new Error(body.detail);
  } catch {
    // not JSON: fall through to the generic message
  }
  return new Error(`Request failed (HTTP ${response.status}).`);
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_BASE + path, { cache: "no-store", ...init });
  if (!response.ok) throw await failure(response);
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

export const listDocuments = () => json<DocumentRecord[]>("/documents");

export const reindexDocuments = () => json<DocumentRecord[]>("/documents/reindex", { method: "POST" });

export const deleteDocument = (docId: string) =>
  json<void>(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });

export function uploadDocument(file: File) {
  const form = new FormData();
  form.append("file", file);
  return json<DocumentRecord>("/documents", { method: "POST", body: form });
}

export function sendFeedback(body: { trace_id: string; rating: "up" | "down"; question: string }) {
  return json<void>("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
