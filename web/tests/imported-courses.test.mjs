import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('../../', import.meta.url));
const catalog = JSON.parse(fs.readFileSync(path.join(repo, 'web/src/data/catalog.json'), 'utf8'));
for (const id of ['rl-infra', 'mit-65940', 'llm-work', 'andrej-karpathy']) {
  test(`${id} is discoverable and publishes every note and image without media exports`, () => {
    const book = catalog.books.find(book => book.id === id);
    assert.ok(book, `${id} must appear in the library`);
    const source = path.join(repo, id);
    const published = path.join(repo, 'docs/courses', id);
    const files = fs.readdirSync(source, { recursive: true }).filter(file => /\.(md|png)$/.test(file) && !file.startsWith('B站视频/'));
    for (const file of files) {
      assert.deepEqual(fs.readFileSync(path.join(published, file)), fs.readFileSync(path.join(source, file)), file);
      if (file.endsWith('.md') && path.basename(file) !== 'README.md') {
        assert.ok(book.chapters.some(chapter => new URL(chapter.href, 'https://local/').searchParams.get('src') === `courses/${id}/${file}`), `${file} must be in the chapter list`);
      }
    }
    for (const entry of [{ href: book.rootHref }, ...book.chapters]) {
      const src = new URL(entry.href, 'https://local/').searchParams.get('src');
      assert.ok(src && fs.existsSync(path.join(repo, 'docs', src)), entry.href);
    }
    assert.ok(!fs.readdirSync(published, { recursive: true }).some(file => /\.(pdf|mp4|srt|py)$/.test(file)));
    assert.ok(catalog.graph.nodes.some(node => node.bookId === id));
    assert.ok(catalog.graph.links.some(link => link.source === 'hub' && link.target === `book-${id}`));
  });
}
