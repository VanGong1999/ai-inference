/** Repair only the display representation; source Markdown remains byte-for-byte intact. */
export function normalizeThemedImages(markdown: string, base: string) {
  return markdown.replace(
    /!\[([\s\S]*?)\]\(themed-image:\/\/([^\s)]+)\)/g,
    (_, raw: string, name: string) => {
      let caption = raw.replace(/\s*\n\s*/g, " ").trim();
      // The translation contains one missing outer bracket and one extra opening bracket.
      if (
        caption.includes("](") &&
        !caption.slice(0, caption.indexOf("](")).includes("[")
      )
        caption = "[" + caption;
      const imbalance =
        (caption.match(/\[/g) || []).length -
        (caption.match(/\]/g) || []).length;
      if (imbalance > 0 && caption.startsWith("[")) caption = caption.slice(1);
      const alt = caption
        .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
        .replace(/[\[\]<>]/g, "")
        .replace(/"/g, "&quot;");
      return `![${alt}](${base}gpu-glossary/assets/${name})\n\n> ${caption}\n\n`;
    },
  );
}
