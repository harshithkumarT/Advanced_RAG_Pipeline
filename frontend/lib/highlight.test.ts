import { describe, expect, it } from "vitest";
import { splitByQuotes } from "./highlight";

const passage = "Salaries are paid on the last working day. Questions go to payroll.";

describe("splitByQuotes", () => {
  it("marks one quote and leaves the rest plain", () => {
    expect(splitByQuotes(passage, ["paid on the last working day"])).toEqual([
      { text: "Salaries are ", hit: false },
      { text: "paid on the last working day", hit: true },
      { text: ". Questions go to payroll.", hit: false },
    ]);
  });

  it("marks two separate quotes in passage order", () => {
    const parts = splitByQuotes(passage, ["Questions go to payroll", "Salaries are paid"]);
    expect(parts.filter((p) => p.hit).map((p) => p.text)).toEqual(["Salaries are paid", "Questions go to payroll"]);
    expect(parts.map((p) => p.text).join("")).toBe(passage);
  });

  it("returns the passage unmarked when a quote is not in it", () => {
    expect(splitByQuotes(passage, ["not present anywhere"])).toEqual([{ text: passage, hit: false }]);
  });

  it("merges overlapping quotes into one mark", () => {
    const parts = splitByQuotes(passage, ["Salaries are paid on", "paid on the last"]);
    expect(parts).toEqual([
      { text: "Salaries are paid on the last", hit: true },
      { text: " working day. Questions go to payroll.", hit: false },
    ]);
  });

  it("handles empty quotes and an empty passage", () => {
    expect(splitByQuotes(passage, [""])).toEqual([{ text: passage, hit: false }]);
    expect(splitByQuotes("", ["x"])).toEqual([]);
  });
});
