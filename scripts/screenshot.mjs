// Headless screenshots of the app (software WebGPU via SwiftShader).
// Usage: node scripts/screenshot.mjs <out.png> "<query string>" [targetStep] [width] [height]
// Needs a build (npm run build); serves dist/ with vite preview.
import { createRequire } from 'node:module';
import { preview } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright');
const [out = 'shot.png', query = '', target = '500', width = '1280', height = '800'] = process.argv.slice(2);
const port = Number(process.env.PORT ?? 4318);
const server = await preview({ preview: { port, strictPort: true }, logLevel: 'warn' });
const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--use-angle=vulkan', '--enable-unsafe-swiftshader'],
});
try {
  const page = await browser.newPage({ viewport: { width: Number(width), height: Number(height) } });
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[page ${m.type()}]`, m.text()); });
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  await page.goto(`http://localhost:${port}/?${query}`);
  await page.waitForFunction(() => window.__lbm?.sim, null, { timeout: 60_000 });
  const t0 = Date.now();
  await page.waitForFunction((t) => window.__lbm.sim.step >= t || !window.__lbm.sim.healthy, Number(target), { timeout: 900_000, polling: 1000 });
  const info = await page.evaluate(() => ({ step: window.__lbm.sim.step, healthy: window.__lbm.sim.healthy, stats: document.getElementById('stats').textContent, warn: document.getElementById('warnings').textContent }));
  console.log(JSON.stringify({ ...info, seconds: (Date.now() - t0) / 1000 }));
  await page.waitForTimeout(500);
  await page.screenshot({ path: out });
} finally {
  await browser.close();
  server.httpServer.close();
}
