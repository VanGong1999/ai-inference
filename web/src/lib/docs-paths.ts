/** Canonical locations for the five book collections. Legacy links use this same map. */
export const docsMoves: Record<string, string> = {
  "DeepSeek-Sparse": "vizuara/DeepSeek-Sparse",
  "_part_01.html": "vizuara/_part_01.html",
  "_part_02.html": "vizuara/_part_02.html",
  "_part_03.html": "vizuara/_part_03.html",
  "_part_04.html": "vizuara/_part_04.html",
  "_part_05.html": "vizuara/_part_05.html",
  "_part_06.html": "vizuara/_part_06.html",
  "_part_07.html": "vizuara/_part_07.html",
  _translate: "vizuara/_translate",
  "ai-chip-ideas-guide": "vizuara/ai-chip-ideas-guide",
  assets: "vizuara/assets",
  "attention-variants-inference-comparison.html":
    "vizuara/attention-variants-inference-comparison.html",
  "attention-variants-retraining.html":
    "vizuara/attention-variants-retraining.html",
  "book.html": "vizuara/book.html",
  "book.zh.html": "vizuara/book.zh.html",
  "deepseek-v4-kv-cache-walkthrough":
    "vizuara/deepseek-v4-kv-cache-walkthrough",
  "disaggregated-serving-visual-walkthrough.html":
    "vizuara/disaggregated-serving-visual-walkthrough.html",
  "dna-of-a-transformer": "vizuara/dna-of-a-transformer",
  "fft-visual-walkthrough.html": "vizuara/fft-visual-walkthrough.html",
  figures: "vizuara/figures",
  "flashattention-1-2.html": "vizuara/flashattention-1-2.html",
  "flashattention-3.html": "vizuara/flashattention-3.html",
  guides: "vizuara/guides",
  "kv-cache-eviction-walkthrough.html":
    "vizuara/kv-cache-eviction-walkthrough.html",
  "kv-cache-token-reduction-walkthrough":
    "vizuara/kv-cache-token-reduction-walkthrough",
  "lecture-notes": "vizuara/lecture-notes",
  "mamba-architecture-step-by-step.html":
    "vizuara/mamba-architecture-step-by-step.html",
  "mamba-why-selectivity-matters.html":
    "vizuara/mamba-why-selectivity-matters.html",
  "million-request-llm-system-design.html":
    "vizuara/million-request-llm-system-design.html",
  "perplexity-anatomy.html": "vizuara/perplexity-anatomy.html",
  "production-inference-systems.html":
    "vizuara/production-inference-systems.html",
  "quantization-visual-walkthrough": "vizuara/quantization-visual-walkthrough",
  "radix-and-semantic-caching.html": "vizuara/radix-and-semantic-caching.html",
  "receptive-field-sliding-window-walkthrough.html":
    "vizuara/receptive-field-sliding-window-walkthrough.html",
  "receptive-field-sliding-window.html":
    "vizuara/receptive-field-sliding-window.html",
  "roofline-to-vllm.html": "vizuara/roofline-to-vllm.html",
  "structured-output-evals.html": "vizuara/structured-output-evals.html",
  "turboquant-rotation-visual-guide":
    "vizuara/turboquant-rotation-visual-guide",
  "visual-walkthroughs.html": "vizuara/visual-walkthroughs.html",
};
export function canonicalDocsPath(input: string): string {
  if (/^[a-z][a-z0-9+.-]*:/i.test(input) || input.startsWith("//"))
    return input;
  const match = /^([^?#]*)([\s\S]*)$/.exec(input)!;
  const path = match[1].replace(/^(?:\.\/|\/)+/, "");
  const first = path.split("/")[0];
  let next = docsMoves[first]
    ? docsMoves[first] + path.slice(first.length)
    : path;
  let suffix = match[2];
  if (path === "md.html" && suffix.startsWith("?")) {
    const url = new URL(input, "https://docs.local/");
    const src = url.searchParams.get("src");
    if (src) {
      const mapped = canonicalDocsPath(src);
      if (mapped !== src) {
        url.searchParams.set("src", mapped);
        suffix = url.search + url.hash;
      }
    }
  }
  return next + suffix;
}

/** Old Reader URLs wrap a second, encoded md.html?src= URL. */
export function migratedCourseUrl(input: string): string | null {
  if (!input.includes("hung-yi-lee")) return null;
  try {
    const url = new URL(input, "https://reader.local/");
    let path = url.pathname;
    let hash = url.hash;
    if (path.endsWith("/read") || path.endsWith("/md.html")) {
      const inner = new URL(
        url.searchParams.get("src") || "",
        "https://reader.local/",
      );
      path = inner.pathname;
      hash = hash || inner.hash;
      if (path === "/md.html") {
        const file = new URL(
          inner.searchParams.get("src") || "",
          "https://reader.local/",
        );
        path = file.pathname;
        hash = hash || file.hash;
      }
    }
    const match = /^\/(?:ai-inference\/)?courses\/hung-yi-lee\/(.*)$/.exec(
      path,
    );
    if (!match) return null;
    const relative = match[1].replace(/(?:notes|README)\.md$/, "");
    return (
      "https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/" +
      relative +
      hash
    );
  } catch {
    return null;
  }
}
