import { describe, expect, it } from "vitest";
import { waitForJob } from "./jobs";
import type { Job } from "./types";

const job = (status: Job["status"], extra: Partial<Job> = {}): Job => ({
  job_id: "j1", kind: "upload", status, file_name: "a.pdf", created_at: "", record: null, records: null, error: null, ...extra,
});

describe("waitForJob", () => {
  it("polls until the job is no longer pending and returns it", async () => {
    const answers = [job("pending"), job("pending"), job("done")];
    let calls = 0;
    const result = await waitForJob("j1", async () => answers[calls++], { intervalMs: 1 });
    expect(result.status).toBe("done");
    expect(calls).toBe(3);
  });

  it("keeps polling through a failed status request", async () => {
    let calls = 0;
    const result = await waitForJob(
      "j1",
      async () => {
        calls += 1;
        if (calls === 1) throw new Error("network blip");
        return job("done");
      },
      { intervalMs: 1 },
    );
    expect(result.status).toBe("done");
  });

  it("gives up with a clear message when the job never finishes", async () => {
    await expect(waitForJob("j1", async () => job("pending"), { intervalMs: 1, timeoutMs: 20 })).rejects.toThrow(
      /still being indexed/i,
    );
  });

  it("gives up after repeated status failures", async () => {
    await expect(
      waitForJob("j1", async () => { throw new Error("down"); }, { intervalMs: 1, maxErrors: 3 }),
    ).rejects.toThrow(/down/);
  });
});
