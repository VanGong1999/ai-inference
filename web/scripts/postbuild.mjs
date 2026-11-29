import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../docs')
const indexHtml = path.join(docs, 'index.html')
const notFound = path.join(docs, '404.html')
const assetsDir = path.join(docs, 'portal-assets')

if (!fs.existsSync(indexHtml)) {
  console.error('postbuild: docs/index.html missing — did Vite build succeed?')
  process.exit(1)
}

fs.copyFileSync(indexHtml, notFound)
console.log('postbuild: copied docs/index.html → docs/404.html')

const html = fs.readFileSync(indexHtml, 'utf8')
const referenced = new Set(
  [...html.matchAll(/portal-assets\/([^"'?\s]+)/g)].map((m) => m[1]),
)

// Preserve lazy route chunks, fonts and CSS listed by the Vite manifest.
const manifestPath = path.join(docs, 'portal-assets/manifest.json')
if (fs.existsSync(manifestPath)) {
  referenced.add('manifest.json')
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'))
  for (const entry of Object.values(manifest)) {
    for (const asset of [entry.file, ...(entry.css || []), ...(entry.assets || [])]) {
      if (asset?.startsWith('portal-assets/')) referenced.add(asset.slice('portal-assets/'.length))
    }
  }
}
if (fs.existsSync(assetsDir)) {
  for (const name of fs.readdirSync(assetsDir)) {
    if (!referenced.has(name)) {
      fs.unlinkSync(path.join(assetsDir, name))
      console.log(`postbuild: removed stale ${name}`)
    }
  }
}
