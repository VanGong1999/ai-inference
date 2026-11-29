import test from "node:test";
import assert from "node:assert/strict";
import {
  findReadingContext,
  normalizeReadingPreferences,
} from "../src/lib/reading.ts";
const books = [
  {
    id: "viz",
    rootHref: "vizuara/book.zh.html",
    chapters: [
      { id: "one", href: "vizuara/book.zh.html#one" },
      { id: "two", href: "vizuara/book.zh.html#two" },
    ],
  },
  {
    id: "notes",
    rootHref: "md.html?src=llm-notes/README.md",
    chapters: [
      { id: "intro", href: "md.html?src=llm-notes/01-推理问题.md" },
      { id: "hardware", href: "md.html?src=llm-notes/02-硬件基础.md" },
    ],
  },
];
test("reading navigation matches HTML anchors and keeps the correct adjacent chapters", () => {
  const context = findReadingContext("book.zh.html#two", books);
  assert.equal(context.book.id, "viz");
  assert.equal(context.index, 1);
  assert.equal(context.previous.id, "one");
  assert.equal(context.next, null);
  assert.equal(findReadingContext("vizuara/book.zh.html", books).index, -1);
});
test("reading navigation handles encoded Markdown paths without confusing books", () => {
  const c = findReadingContext(
    "md.html?src=llm-notes%2F01-%E6%8E%A8%E7%90%86%E9%97%AE%E9%A2%98.md",
    books,
  );
  assert.equal(c.book.id, "notes");
  assert.equal(c.index, 0);
  assert.equal(c.next.id, "hardware");
  assert.equal(
    findReadingContext("https://example.com/book.zh.html", books),
    null,
  );
  assert.equal(
    findReadingContext("vizuara/flashattention-1-2.html", books),
    null,
  );
});
test("reading preferences recover safely from invalid persisted values", () => {
  assert.deepEqual(normalizeReadingPreferences(null), {
    fontSize: 18,
    width: "wide",
    sidebar: true,
  });
  assert.deepEqual(
    normalizeReadingPreferences({
      fontSize: 999,
      width: "other",
      sidebar: "yes",
    }),
    { fontSize: 24, width: "wide", sidebar: true },
  );
  assert.equal(normalizeReadingPreferences({ fontSize: NaN }).fontSize, 18);
  assert.equal(
    normalizeReadingPreferences({
      fontSize: 12,
      width: "comfortable",
      sidebar: false,
    }).fontSize,
    16,
  );
});

test("text becomes readable at DOM readiness without waiting for all figures", async () => {
  const { isReadingFrameReady } = await import("../src/lib/reading.ts");
  assert.equal(
    isReadingFrameReady(
      "interactive",
      true,
      "https://local/book.html#two",
      "https://local/book.html#two",
    ),
    true,
  );
  assert.equal(
    isReadingFrameReady(
      "loading",
      true,
      "https://local/book.html",
      "https://local/book.html",
    ),
    false,
  );
  assert.equal(
    isReadingFrameReady(
      "complete",
      true,
      "about:blank",
      "https://local/book.html",
    ),
    false,
  );
  assert.equal(
    isReadingFrameReady(
      "complete",
      false,
      "https://local/book.html",
      "https://local/book.html",
    ),
    false,
  );
});
