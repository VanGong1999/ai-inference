import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const docs = fileURLToPath(new URL("../../docs/", import.meta.url));
const paths = fs.readdirSync(docs, { recursive: true });

test("the Pages directory fits below 1 GB and contains no PDFs or videos", () => {
  let bytes = 0;
  for (const file of paths) {
    const stat = fs.statSync(path.join(docs, file));
    if (!stat.isFile()) continue;
    assert.doesNotMatch(file, /\.(pdf|mp4|mkv|mov)$/i);
    bytes += stat.size;
  }
  assert.ok(bytes < 1_000_000_000, `docs contains ${bytes} bytes`);
});

test("course notes retain their local images after conversion", () => {
  // These four references also lack source images in the original course ZIPs.
  const missingInSource = new Set([
    "courses/build-reasoning-model/slides/04-01-27-20.jpg",
    "courses/build-reasoning-model/slides/07-00-33-10.jpg",
    "courses/build-reasoning-model/slides/08-00-50-05.jpg",
    "courses/cs336/slides/16/16-00-47-05.jpg",
  ]);
  const existing = new Set(paths.map((name) => name.split(path.sep).join("/")));
  const missing = [];
  for (const name of existing) {
    if (!name.startsWith("courses/") || !name.endsWith(".md")) continue;
    const md = fs.readFileSync(path.join(docs, name), "utf8");
    for (const match of md.matchAll(/!\[.*?\]\(([^)\n]+)\)/g)) {
      const src = match[1];
      if (/^(?:[a-z]+:|\/\/)/i.test(src)) continue;
      const file = path.posix.join(
        path.posix.dirname(name),
        decodeURIComponent(src.split(/[?#]/)[0]),
      );
      if (!existing.has(file) && !missingInSource.has(file)) {
        missing.push(`${name} -> ${src}`);
      }
    }
  }
  assert.deepEqual(missing, []);
});

test("Vizuara figures resolve in both languages and the individual parts", () => {
  const knownMissing = new Set([
    "figures/ch13-fig7-2-gguf-level-zoo/final.png",
    "figures/ch13-fig8-2-qat-training-loop/final.png",
  ]);
  const root = path.join(docs, "vizuara");
  const pages = fs
    .readdirSync(root)
    .filter((p) => /^(book(\.zh)?|_part_\d+)\.html$/.test(p));
  for (const page of pages) {
    const html = fs.readFileSync(path.join(root, page), "utf8");
    for (const [, src] of html.matchAll(/src="(figures\/[^"]+)"/g)) {
      if (!knownMissing.has(src))
        assert.ok(fs.existsSync(path.join(root, src)), page + ": " + src);
    }
  }
});
