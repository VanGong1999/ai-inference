import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import crypto from "node:crypto";
import {
  coalescing,
  bankConflicts,
  occupancy,
  roofline,
  schedule,
  graphTimes,
  matrixProduct,
  rooflineDomain,
  schedulerFrameForCode,
} from "../src/gpu/models.ts";

test("coalescing counts 32B sectors, including alignment and 8-byte values", () => {
  assert.equal(coalescing(1, 4, 0).transactions, 4);
  assert.equal(coalescing(1, 4, 4).transactions, 5);
  assert.equal(coalescing(8, 4, 0).transactions, 32);
  assert.equal(coalescing(1, 8, 0).transactions, 8);
  assert.throws(() => coalescing(-1, 4, 0));
});
test("bank conflict distinguishes distinct addresses from broadcast and padding", () => {
  assert.equal(bankConflicts(1).degree, 1);
  assert.equal(bankConflicts(32).degree, 32);
  assert.equal(bankConflicts(33).degree, 1);
  assert.equal(bankConflicts(0).degree, 1);
  assert.equal(bankConflicts(0).broadcast, true);
});
test("Hopper occupancy respects resources and warp rounding", () => {
  assert.equal(occupancy(32, 8, 12).blocks, 19);
  assert.equal(occupancy(32, 8, 12).warps, 19);
  assert.equal(occupancy(256, 32, 0).percent, 100);
  assert.equal(occupancy(1024, 128, 0).blocks, 0);
  assert.equal(occupancy(33, 32, 0).warpsPerBlock, 2);
  assert.throws(() => occupancy(0, 32, 0));
});
test("roofline keeps units consistent and identifies impossible measurements", () => {
  const r = roofline(100, 2, 1000, 100, 30);
  assert.equal(r.intensity, 10);
  assert.equal(r.bound, 20);
  assert.equal(r.ridge, 50);
  assert.equal(r.computeMs, 10);
  assert.equal(r.memoryMs, 50);
  assert.equal(r.bottleneck, "memory");
  assert.equal(r.invalidMeasurement, true);
  assert.throws(() => roofline(100, 2, 1, 0));
});
test("scheduler is deterministic and more warps hide idle cycles", () => {
  const one = schedule(1, 8, 2),
    many = schedule(8, 8, 2);
  assert.deepEqual(schedule(1, 8, 2), one);
  assert.ok(many.efficiency > one.efficiency);
  for (const row of many.timeline)
    assert.ok(row.filter((x) => x === "issue").length <= 1);
});
test("graphs model host/device overlap and matrix accumulators are exact", () => {
  assert.deepEqual(graphTimes(3, 10, 2), {
    traditional: 32,
    graph: 16,
    hostTraditional: 30,
    hostGraph: 10,
  });
  assert.deepEqual(
    matrixProduct(
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ),
    [
      [19, 22],
      [43, 50],
    ],
  );
});
test("every original source is present verbatim with resolvable semantic links", () => {
  const data = JSON.parse(
    fs.readFileSync(new URL("../src/gpu/content.json", import.meta.url)),
  );
  const coverage = JSON.parse(
    fs.readFileSync(
      new URL("../../docs/gpu-glossary/coverage.json", import.meta.url),
    ),
  );
  const sourceRoot = new URL("../../docs/gpu-glossary/", import.meta.url);
  const originalPaths = fs
    .readdirSync(sourceRoot, { recursive: true })
    .filter((p) => p.endsWith(".md"))
    .sort();
  assert.deepEqual(data.documents.map((d) => d.path).sort(), originalPaths);
  assert.equal(coverage.documents.length, originalPaths.length);
  for (const doc of data.documents) {
    assert.equal(
      doc.markdown,
      fs.readFileSync(
        new URL("../../docs/gpu-glossary/" + doc.path, import.meta.url),
        "utf8",
      ),
    );
    for (const relation of doc.related)
      assert.ok(data.documents.some((d) => d.id === relation));
    assert.equal(
      coverage.documents.find((d) => d.id === doc.id)?.sha256,
      crypto.createHash("sha256").update(doc.markdown).digest("hex"),
    );
    for (const name of doc.images)
      assert.ok(
        fs.existsSync(
          new URL("../../docs/gpu-glossary/assets/" + name, import.meta.url),
        ),
      );
  }
});

test("Roofline axes include the smallest allowed kernel without clamping", () => {
  const d = rooflineDomain(1 / 128, 1 / 256, 4000, 2000);
  assert.ok(2 ** d.lx < 1 / 128);
  assert.ok(2 ** d.ly < 1 / 256);
  assert.ok(2 ** d.hx > 4000);
});
test("scheduler code links resolve actual load and ALU events", () => {
  const s = schedule(12, 1, 8);
  const load = schedulerFrameForCode(s.events, 1),
    alu = schedulerFrameForCode(s.events, 4);
  assert.equal(load, 0);
  assert.equal(alu, 12);
  assert.equal(s.events[load].operation, "load");
  assert.equal(s.events[alu].operation, "alu");
  assert.equal(schedulerFrameForCode(s.events, 3), null);
});

test("malformed nested upstream image captions render as real local SVG images", async () => {
  const { normalizeThemedImages } = await import(
    "../src/gpu/markdown-source.ts"
  );
  const a =
    "![CUDA 模型](/gpu-glossary/model)的说明。](themed-image://model.svg)";
  const b =
    "![[脊点左侧的[内核](/gpu-glossary/kernel)。](themed-image://roof.svg)";
  const out = normalizeThemedImages(a + "\n\n" + b, "/ai-inference/");
  const { marked } = await import("marked");
  const html = marked.parse(out);
  assert.equal((html.match(/<img /g) || []).length, 2);
  assert.ok(html.includes('src="/ai-inference/gpu-glossary/assets/model.svg"'));
  assert.ok(html.includes('src="/ai-inference/gpu-glossary/assets/roof.svg"'));
  assert.ok(html.includes('href="/gpu-glossary/model"'));
});

test("architecture presets and custom SM limits change occupancy resource budgets", async () => {
  const { occupancyLimits } = await import("../src/gpu/models.ts");
  assert.equal(
    occupancy(32, 8, 12, occupancyLimits({ device: 80 })).blocks,
    13,
  );
  assert.equal(
    occupancy(32, 8, 12, occupancyLimits({ device: 90 })).blocks,
    19,
  );
  const custom = occupancyLimits({
    device: 0,
    smWarps: 32,
    smBlocks: 8,
    smRegisters: 32768,
    smShared: 64,
  });
  assert.equal(occupancy(256, 32, 0, custom).warps, 32);
});
