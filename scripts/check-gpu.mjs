// Runs check.html in headless Chromium with software WebGPU (SwiftShader).
// Usage: npm run build && node scripts/check-gpu.mjs   (serves dist/ via vite preview)
import { createRequire } from 'node:module';
import { preview } from 'vite';

// Playwright is not a project dependency: use a local or globally installed copy.
const { chromium } = createRequire(import.meta.url)('playwright');

const server = await preview({ preview: { port: 4317, strictPort: true } });
const url = 'http://localhost:4317/check.html';
const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--use-angle=vulkan', '--enable-unsafe-swiftshader'],
});
let failed = true;
try {
  const page = await browser.newPage();
  page.on('console', (m) => console.log('[page]', m.text()));
  await page.goto(url);
  await page.waitForFunction(() => window.__checkResult !== undefined, null, { timeout: 600_000 });
  console.log(await page.textContent('#log'));
  const res = await page.evaluate(() => window.__checkResult);
  failed = !Array.isArray(res) || res.some((r) => !r.pass);
} finally {
  await browser.close();
  server.httpServer.close();
}
process.exit(failed ? 1 : 0);
