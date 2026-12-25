import { waitForJob } from "./jobs";
import type { DocumentRecord, Job } from "./types";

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

const getJob = (jobId: string) => json<Job>(`/documents/jobs/${encodeURIComponent(jobId)}`);

/** Indexing runs on the server after the request returns; follow it to the end. */
async function finished(started: Job, onAccepted?: () => void): Promise<Job> {
  onAccepted?.();
  const job = await waitForJob(started.job_id, getJob);
  if (job.status === "failed") throw new Error(job.error ?? "Indexing failed.");
  return job;
}

export async function reindexDocuments(onAccepted?: () => void): Promise<DocumentRecord[]> {
  const job = await finished(await json<Job>("/documents/reindex", { method: "POST" }), onAccepted);
  return job.records ?? [];
}

export const deleteDocument = (docId: string) =>
  json<void>(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });

export async function uploadDocument(file: File, onAccepted?: () => void): Promise<DocumentRecord> {
  const form = new FormData();
  form.append("file", file);
  const job = await finished(await json<Job>("/documents", { method: "POST", body: form }), onAccepted);
  if (!job.record) throw new Error("Indexing finished without a result.");
  return job.record;
}

export function sendFeedback(body: { trace_id: string; rating: "up" | "down"; question: string }) {
  return json<void>("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
