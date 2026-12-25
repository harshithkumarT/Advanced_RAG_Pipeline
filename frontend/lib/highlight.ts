export type Part = { text: string; hit: boolean };

/** Cut a passage into plain and highlighted parts, one highlight per quoted span. */
export function splitByQuotes(passage: string, quotes: string[]): Part[] {
  if (!passage) return [];

  const ranges: [number, number][] = [];
  for (const quote of quotes) {
    if (!quote) continue;
    const at = passage.indexOf(quote);
    if (at !== -1) ranges.push([at, at + quote.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);

  const merged: [number, number][] = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
    else merged.push([...range]);
  }

  const parts: Part[] = [];
  let cursor = 0;
  for (const [start, end] of merged) {
    if (start > cursor) parts.push({ text: passage.slice(cursor, start), hit: false });
    parts.push({ text: passage.slice(start, end), hit: true });
    cursor = end;
  }
  if (cursor < passage.length) parts.push({ text: passage.slice(cursor), hit: false });
  return parts;
}
