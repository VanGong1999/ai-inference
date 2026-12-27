import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const catalog = JSON.parse(fs.readFileSync(path.join(root, 'web/src/data/catalog.json'), 'utf8'));
for (const id of ['rl-infra', 'mit-65940', 'llm-work', 'andrej-karpathy']) {
  const book = catalog.books.find(book => book.id === id);
  const source = path.join(root, id);
  const destination = path.join(root, 'docs/courses', id);
  // Publish only notes and their images; PDFs and video production files stay local.
  for (const relative of fs.readdirSync(source, { recursive: true })) {
    if (!/\.(md|png)$/i.test(relative) || relative.startsWith('B站视频/')) continue;
    const target = path.join(destination, relative);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.copyFileSync(path.join(source, relative), target);
  }
  const entries = book.chapters.map(chapter => {
    const src = new URL(chapter.href, 'https://local/').searchParams.get('src');
    const relative = src.slice(`courses/${id}/`.length);
    return `- [${chapter.title}](${relative})`;
  });
  fs.writeFileSync(path.join(destination, 'index.md'), `# ${book.title}\n\n${book.summary}\n\n## 阅读目录\n\n${entries.join('\n')}\n`);
  console.log(`${id}: published ${book.chapters.length} reading entries`);
}
