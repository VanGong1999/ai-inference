import { useMemo } from "react";
import { Marked } from "marked";
import DOMPurify from "dompurify";
import katex from "katex";
import hljs from "highlight.js/lib/core";
import cpp from "highlight.js/lib/languages/cpp";
import python from "highlight.js/lib/languages/python";
import x86asm from "highlight.js/lib/languages/x86asm";
import { normalizeThemedImages } from "./markdown-source";
import { byId } from "./content";
import type { Document } from "./content";
import { staticUrl } from "../lib/paths";
import "katex/dist/katex.min.css";
hljs.registerLanguage("cpp", cpp);
hljs.registerLanguage("python", python);
hljs.registerLanguage("nasm", x86asm);
const parser = new Marked({ gfm: true, breaks: false });
parser.use({
  renderer: {
    code({ text, lang }) {
      const language = lang?.split(/\s/)[0] ?? "";
      const alias = ["c", "cuda"].includes(language)
        ? "cpp"
        : ["sass", "ptx"].includes(language)
          ? "nasm"
          : language;
      const code = hljs.getLanguage(alias)
        ? hljs.highlight(text, { language: alias }).value
        : hljs.highlight(text, { language: "cpp", ignoreIllegals: true }).value;
      return `<div class="source-code"><span>${language || "TEXT"}</span><pre><code>${code}</code></pre></div>`;
    },
  },
});
parser.use({
  extensions: [
    {
      name: "mathBlock",
      level: "block",
      start: (src) => src.indexOf("$$"),
      tokenizer(src) {
        const match = /^\$\$\s*\n?([\s\S]+?)\$\$(?:\n|$)/.exec(src);
        if (match) return { type: "mathBlock", raw: match[0], text: match[1] };
        return undefined;
      },
      renderer(token) {
        return katex.renderToString(token.text, {
          displayMode: true,
          throwOnError: false,
        });
      },
    },
    {
      name: "mathInline",
      level: "inline",
      start: (src) => src.indexOf("$"),
      tokenizer(src) {
        const match = /^\$([^\n$]+?)\$(?!\d)/.exec(src);
        if (match) return { type: "mathInline", raw: match[0], text: match[1] };
        return undefined;
      },
      renderer(token) {
        return katex.renderToString(token.text, { throwOnError: false });
      },
    },
  ],
});
export function Markdown({
  doc,
  onTopic,
}: {
  doc: Document;
  onTopic: (id: string) => void;
}) {
  const html = useMemo(() => {
    let md = doc.markdown.replace(/^---\n[\s\S]*?\n---\n/, "");
    md = normalizeThemedImages(md, staticUrl(""));
    md = md.replace(
      /\]\(\/gpu-glossary(?:\/([\w/-]+))?(#[^)]*)?\)/g,
      (_, path, hash) => {
        const id = path ? path.split("/").at(-1) : "readme";
        return byId[id]
          ? `](#gpu-topic=${id}${hash ?? ""})`
          : `](https://modal.com/gpu-glossary/${path ?? ""}${hash ?? ""})`;
      },
    );
    md = md.replace(
      /\]\(\/(?!gpu-glossary)([^)]*)\)/g,
      "](https://modal.com/$1)",
    );
    return DOMPurify.sanitize(parser.parse(md, { async: false }), {
      ADD_TAGS: [
        "semantics",
        "annotation",
        "math",
        "mrow",
        "mi",
        "mo",
        "mn",
        "msup",
        "mfrac",
        "mtext",
      ],
      ADD_ATTR: ["target", "rel"],
    });
  }, [doc]);
  return (
    <div
      className="gpu-prose"
      onClick={(e) => {
        const a = (e.target as HTMLElement).closest("a");
        if (!a) return;
        const href = a.getAttribute("href") ?? "";
        if (href.startsWith("#gpu-topic=")) {
          e.preventDefault();
          onTopic(href.slice(11).split("#")[0]);
        } else if (href.startsWith("https:")) {
          a.target = "_blank";
          a.rel = "noopener noreferrer";
        }
      }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
export function Formula({ text }: { text: string }) {
  return (
    <div
      className="gpu-formula"
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(text, {
          displayMode: true,
          throwOnError: false,
        }),
      }}
    />
  );
}
