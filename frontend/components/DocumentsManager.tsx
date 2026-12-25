"use client";

import { useEffect, useRef, useState } from "react";
import { deleteDocument, listDocuments, reindexDocuments, uploadDocument } from "@/lib/api";
import type { DocumentRecord } from "@/lib/types";

function when(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

export default function DocumentsManager() {
  const [documents, setDocuments] = useState<DocumentRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [working, setWorking] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let cancelled = false;
    listDocuments().then(
      (rows) => {
        if (!cancelled) setDocuments(rows);
      },
      (problem: Error) => {
        if (!cancelled) setError(problem.message);
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  // Refresh the table without disturbing the status line (used while a job runs).
  const showCurrent = () => {
    listDocuments().then(setDocuments, () => undefined);
  };

  const run = async (label: string, action: () => Promise<string | null>) => {
    setWorking(label);
    setError(null);
    setNotice(null);
    try {
      setNotice(await action());
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      // Whatever happened, show what is really indexed now and let the same file be picked again.
      if (fileRef.current) fileRef.current.value = "";
      try {
        setDocuments(await listDocuments());
      } catch {
        // keep the list we have; the action's own error is already shown
      }
      setWorking(null);
    }
  };

  const upload = (files: FileList | null) => {
    const list = Array.from(files ?? []);
    if (list.length === 0) return;
    void run("Uploading…", async () => {
      const failed: string[] = [];
      for (const file of list) {
        try {
          setWorking(list.length === 1 ? `Indexing ${file.name}…` : `Indexing ${file.name} (${list.indexOf(file) + 1} of ${list.length})…`);
          const record = await uploadDocument(file, showCurrent);
          if (record.status === "failed") failed.push(`${file.name}: ${record.error}`);
        } catch (problem) {
          failed.push(`${file.name}: ${(problem as Error).message}`);
        }
      }
      if (failed.length > 0) throw new Error(failed.join(" "));
      return list.length === 1 ? `${list[0].name} is indexed.` : `${list.length} documents are indexed.`;
    });
  };

  const remove = (record: DocumentRecord) => {
    if (!window.confirm(`Remove "${record.file_name}"? Answers will no longer use it.`)) return;
    void run("Removing…", async () => {
      await deleteDocument(record.doc_id);
      return `${record.file_name} was removed.`;
    });
  };

  const reindex = () =>
    void run("Re-indexing…", async () => {
      const rows = await reindexDocuments();
      // (documents whose file was deleted are removed by the same pass)
      return `Checked ${rows.length} file${rows.length === 1 ? "" : "s"}. Unchanged files were skipped; documents whose file is gone were removed.`;
    });

  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h1>Documents</h1>
          <p className="muted">PDFs the assistant answers from.</p>
        </div>
        <div className="actions">
          <button type="button" className="secondary" disabled={working !== null} onClick={reindex}>
            Re-index all
          </button>
          <label className={working ? "primary file disabled" : "primary file"}>
            Upload PDF
            <input
              ref={fileRef}
              type="file"
              accept="application/pdf,.pdf"
              multiple
              disabled={working !== null}
              onChange={(event) => upload(event.target.files)}
            />
          </label>
        </div>
      </div>

      <div aria-live="polite">
        {working && (
          <p className="status" role="status">
            <span className="spinner" aria-hidden="true" />
            {working}
          </p>
        )}
        {notice && !working && <p className="notice">{notice}</p>}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </div>

      {documents === null && !error && <p className="muted">Loading…</p>}
      {documents?.length === 0 && (
        <p className="empty">No documents yet. Upload a PDF, or choose Re-index all to load the bundled ones.</p>
      )}
      {documents && documents.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">Name</th>
                <th scope="col" className="num">Pages</th>
                <th scope="col" className="num">Passages</th>
                <th scope="col">Status</th>
                <th scope="col">Indexed</th>
                <th scope="col">
                  <span className="visually-hidden">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {documents.map((record) => (
                <tr key={record.doc_id}>
                  <th scope="row">{record.file_name}</th>
                  <td className="num">{record.pages}</td>
                  <td className="num">{record.chunks}</td>
                  <td>
                    {record.status === "indexed" ? (
                      <span className="badge ok">Indexed</span>
                    ) : record.status === "pending" ? (
                      <span className="badge wait">Indexing…</span>
                    ) : (
                      <>
                        <span className="badge bad">Failed</span>
                        <span className="muted small"> {record.error}</span>
                      </>
                    )}
                  </td>
                  <td className="muted">{when(record.indexed_at)}</td>
                  <td>
                    {record.status !== "pending" && (
                      <button type="button" className="ghost small" disabled={working !== null} onClick={() => remove(record)}>
                        Remove
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}
