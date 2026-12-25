import type { Job } from "./types";

type Options = { intervalMs?: number; timeoutMs?: number; maxErrors?: number };

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Poll an indexing job until it finishes. A few failed status checks in a row are
 *  tolerated: the job runs on the server whether or not we can see it. */
export async function waitForJob(
  jobId: string,
  fetchJob: (jobId: string) => Promise<Job>,
  { intervalMs = 1000, timeoutMs = 30 * 60 * 1000, maxErrors = 5 }: Options = {},
): Promise<Job> {
  const deadline = Date.now() + timeoutMs;
  let errors = 0;
  for (;;) {
    try {
      const job = await fetchJob(jobId);
      if (job.status !== "pending") return job;
      errors = 0;
    } catch (problem) {
      errors += 1;
      if (errors >= maxErrors) throw problem;
    }
    if (Date.now() >= deadline) {
      throw new Error("This is still being indexed. Reload the page later to see the result.");
    }
    await sleep(intervalMs);
  }
}
