import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { featured, label, topic, topics } from "../src/lib/editions.ts";
import { lastChapter } from "../src/lib/reading.ts";

const { books } = JSON.parse(
  readFileSync(new URL("../src/data/catalog.json", import.meta.url), "utf8"),
);

test("every volume is reachable by topic and the featured shelf has valid IDs", () => {
  for (const book of books) {
    assert.ok(topics.includes(topic(book)), book.id);
    assert.ok(label(book).trim(), book.id);
  }
  assert.equal(new Set(featured).size, featured.length);
  for (const id of featured) assert.ok(books.some((b) => b.id === id), id);
});

test("resume only accepts an existing chapter in the requested volume", (t) => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, "localStorage", descriptor);
    else delete globalThis.localStorage;
  });
  const book = books.find((b) => b.chapters.length > 1);
  const chapter = book.chapters[1];
  const data = new Map([["library-last-" + book.id, chapter.id]]);
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: { getItem: (key) => data.get(key) ?? null },
  });
  assert.equal(lastChapter(book), chapter);
  assert.equal(lastChapter({ ...book, id: "another" }), undefined);
  assert.equal(lastChapter({ ...book, chapters: [] }), undefined);
  Object.defineProperty(globalThis, "localStorage", {
    get() { throw new Error("Storage disabled"); },
  });
  assert.equal(lastChapter(book), undefined);
});
