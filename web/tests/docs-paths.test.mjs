import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { canonicalDocsPath } from "../src/lib/docs-paths.ts";

test("old book links preserve fragments and Markdown source queries", () => {
  assert.equal(
    canonicalDocsPath("book.zh.html#ch03-the-roofline"),
    "vizuara/book.zh.html#ch03-the-roofline",
  );
  assert.equal(canonicalDocsPath("figures/a.png"), "vizuara/figures/a.png");
  assert.equal(
    canonicalDocsPath("md.html?src=guides%2FREADME.md"),
    "md.html?src=vizuara%2Fguides%2FREADME.md",
  );
  assert.equal(
    canonicalDocsPath("md.html?src=llm-notes%2FREADME.md"),
    "md.html?src=llm-notes%2FREADME.md",
  );
  assert.equal(
    canonicalDocsPath("https://example.com/book.zh.html"),
    "https://example.com/book.zh.html",
  );
  assert.equal(canonicalDocsPath("gpu?topic=warp"), "gpu?topic=warp");
});
test("all book directories and chapter links resolve", () => {
  const root = new URL("../../docs/", import.meta.url);
  for (const name of [
    "vizuara",
    "inference-engineering",
    "llm-notes",
    "modelplane-inference-guide-zh",
    "gpu-glossary",
    "small-llms-2026-zh",
    "cuda-programming-guide-zh",
    "courses/cuda-programming",
    "courses/mxmaca-training",
    "courses/hung-yi-lee/speed-up-llm-generation/01-flash-attention",
    "courses/hung-yi-lee/speed-up-llm-generation/02-kv-cache",
    "courses/hung-yi-lee/generative-ai-ml-2025",
    "courses/fsdl-2022",
    "courses/hung-yi-lee/drl",
    "courses/hung-yi-lee/diffusion",
    "courses/hung-yi-lee/ml-next-step",
    "courses/vllm-office-hours",
    "courses/post-training/most-impactful-research-directions",
    "courses/post-training/post-training-course",
    "courses/stanford-mlsys-88",
    "courses/pytorch101",
    "courses/vllm-class",
    "courses/moon-uncle/ep00",
    "courses/moon-uncle/ep03",
    "courses/moon-uncle/ep04",
    "courses/moon-uncle/ep05",
    "courses/build-reasoning-model",
    "courses/cs336/notes_parts",
    "courses/cs336/slides",
  ])
    assert.ok(fs.statSync(new URL(name, root)).isDirectory());
  assert.ok(!fs.existsSync(new URL("book.zh.html", root)));
  assert.ok(!fs.existsSync(new URL("guides", root)));
  const catalog = JSON.parse(
    fs.readFileSync(new URL("../src/data/catalog.json", import.meta.url)),
  );
  assert.equal(catalog.books.length, 28);
  for (const book of catalog.books)
    for (const chapter of book.chapters) {
      if (chapter.kind === "route") continue;
      const url = new URL(chapter.href, "https://local/");
      const source = url.pathname.endsWith("md.html")
        ? url.searchParams.get("src")
        : url.pathname.slice(1);
      assert.ok(
        fs.existsSync(new URL(source, root)),
        `${book.id}: ${chapter.href}`,
      );
    }
});

test('legacy source paths accept slash and dot prefixes before directory mapping',()=>{
 assert.equal(canonicalDocsPath('/guides/README.md'),'vizuara/guides/README.md');
 assert.equal(canonicalDocsPath('./guides/README.md'),'vizuara/guides/README.md');
})

test('Hung-yi Lee notes are simplified Chinese and retain TeX delimiters', () => {
  const files = [
    new URL('../../docs/courses/hung-yi-lee/speed-up-llm-generation/01-flash-attention/notes.md', import.meta.url),
    new URL('../../docs/courses/hung-yi-lee/speed-up-llm-generation/02-kv-cache/notes.md', import.meta.url),
  ];
  for (const file of files) {
    const markdown = fs.readFileSync(file, 'utf8');
    assert.doesNotMatch(markdown, /講|課堂|這些|為例|顯示|範圍|與/);
    assert.match(markdown, /\\\(/);
    assert.match(markdown, /\\\[/);
  }
});

test('standalone Markdown reader registers KaTeX for inline and block math', () => {
  const reader = fs.readFileSync(new URL('../../docs/md.html', import.meta.url), 'utf8');
  assert.match(reader, /katex@0\.16\.9\/dist\/katex\.min\.css/);
  assert.match(reader, /katex@0\.16\.9\/dist\/katex\.min\.js/);
  assert.match(reader, /name: 'mathBlock'/);
  assert.match(reader, /name: 'mathInline'/);
  assert.match(reader, /katex\.renderToString/);
});

test('vLLM Office Hours catalog includes all imported sessions', () => {
  const catalog = JSON.parse(
    fs.readFileSync(new URL("../src/data/catalog.json", import.meta.url)),
  );
  const officeHours = catalog.books.find((book) => book.id === "vllm-office-hours");
  assert.ok(officeHours);
  assert.equal(officeHours.chapters.length, 48);
  const dates = officeHours.chapters.map(chapter => chapter.no);
  assert.deepEqual(dates, [...new Set(dates)].sort());
  assert.ok(
    officeHours.chapters.every((chapter) => /^\d{4}-\d{2}-\d{2}(\/\d{2})?$/.test(chapter.no)),
    'Office Hours catalog should display publication dates, not session numbers',
  );
  assert.ok(officeHours.chapters.every((chapter) => chapter.href.includes("courses%2Fvllm-office-hours%2F")));
  for (const chapter of officeHours.chapters) {
    const url = new URL(chapter.href, "https://local/");
    const source = url.searchParams.get("src");
    assert.ok(source);
    assert.ok(
      fs.existsSync(new URL(source, new URL("../../docs/", import.meta.url))),
      `${chapter.id}: ${source}`,
    );
  }
  assert.ok(
    catalog.graph.nodes.some(
      (node) => node.id === "book-vllm-office-hours" && node.bookId === "vllm-office-hours",
    ),
  );
  assert.ok(
    catalog.graph.links.some(
      (link) => link.source === "hub" && link.target === "book-vllm-office-hours",
    ),
  );
});

test('Post-Training Course catalog includes all twenty-one imported lessons', () => {
  const catalog = JSON.parse(
    fs.readFileSync(new URL("../src/data/catalog.json", import.meta.url)),
  );
  const course = catalog.books.find((book) => book.id === "post-training-course");
  assert.ok(course);
  assert.equal(course.chapters.length, 21);
  assert.ok(course.chapters.every((chapter) => chapter.href.includes("courses%2Fpost-training%2Fpost-training-course%2F")));
});
