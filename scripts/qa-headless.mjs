import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const DIST_DIR = path.join(ROOT, 'dist');
const SCREENSHOT_DIR = path.join(ROOT, 'docs', 'screenshots');
fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
};

function startStaticServer(dir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const reqPath = (req.url || '/').split('?')[0];
      const safeRel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
      const fullPath = path.join(dir, safeRel);
      if (!fullPath.startsWith(dir) || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(fullPath);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function inspectCanvasPixels(page) {
  return page.evaluate(() => {
    const canvas = document.querySelector('.spatial-webgl-canvas');
    if (!canvas) return { ok: false, reason: 'No .spatial-webgl-canvas found' };
    const rect = canvas.getBoundingClientRect();
    const tmp = document.createElement('canvas');
    tmp.width = 160;
    tmp.height = 100;
    const ctx = tmp.getContext('2d');
    if (!ctx) return { ok: false, reason: 'No 2D sampling context' };
    ctx.drawImage(canvas, 0, 0, tmp.width, tmp.height);
    const data = ctx.getImageData(0, 0, tmp.width, tmp.height).data;
    let nonBgPixels = 0;
    let brightPixels = 0;
    const distinctBuckets = new Set();
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      // Background is #060b14 (6, 11, 20)
      if (Math.abs(r - 6) + Math.abs(g - 11) + Math.abs(b - 20) > 20) {
        nonBgPixels++;
      }
      if (r + g + b > 140) {
        brightPixels++;
      }
      distinctBuckets.add(`${r >> 4}-${g >> 4}-${b >> 4}`);
    }
    return {
      ok: rect.width >= 280 && rect.height >= 240 && nonBgPixels > 1200 && distinctBuckets.size >= 8,
      width: Math.round(rect.width),
      height: Math.round(rect.height),
      nonBgPixels,
      brightPixels,
      colorBuckets: distinctBuckets.size,
    };
  });
}

async function checkViewport(browser, url, width, height, label, captureFn) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => {
    pageErrors.push(String(err));
  });
  page.on('requestfailed', (req) => {
    failedRequests.push(`${req.url()} (${req.failure()?.errorText || 'failed'})`);
  });

  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForTimeout(900);

  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
    overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
  }));

  const canvasCheck = await inspectCanvasPixels(page);
  let interactionReport = null;
  if (captureFn) {
    interactionReport = await captureFn(page);
  }

  await context.close();
  return {
    label,
    viewport: `${width}x${height}`,
    consoleErrors,
    pageErrors,
    failedRequests,
    overflow,
    canvasCheck,
    interactionReport,
  };
}

async function main() {
  const { server, url } = await startStaticServer(DIST_DIR);
  const launchOpts = {
    headless: true,
    args: [
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
    ],
  };
  if (process.env.CHROME_BIN && fs.existsSync(process.env.CHROME_BIN)) {
    launchOpts.executablePath = process.env.CHROME_BIN;
  }

  const browser = await chromium.launch(launchOpts);
  try {
    const desktopRes = await checkViewport(browser, url, 1440, 900, 'desktop', async (page) => {
      // Screenshot 1: Full 3D Orbital Docking Bay + Inspector & AST Rules
      await page.screenshot({
        path: path.join(SCREENSHOT_DIR, '01-orbital-bay-overview.png'),
        fullPage: false,
      });

      // Verify AST security block in sandbox
      await page.click('[data-rule-preset="eval(\'1+1\') == 2"]');
      await page.waitForTimeout(150);
      const astBlockedText = await page.locator('.sandbox-blocked').textContent();

      // Switch to Thermal Map + focus Radiator B-04 + switch to Spatial Anchors tab + pin custom probe
      await page.click('#toggle-thermal');
      await page.click('[data-focus-comp="therm_rad_02"]');
      await page.waitForTimeout(950);
      await page.click('[data-tab="anchors"]');
      await page.waitForTimeout(200);
      await page.click('#btn-drop-sample-anchor');
      await page.waitForTimeout(450);

      // Simulate PICO controller mode + trigger dwell pulse
      await page.click('[data-input-mode="pico_controller"]');
      await page.click('#btn-sim-trigger');
      await page.waitForTimeout(250);
      await page.evaluate(() => document.getElementById('toast-banner')?.classList.add('hidden'));
      await page.waitForTimeout(100);

      // Screenshot 2: Thermal Heatmap + Pinned 3D Probe + PICO Dwell FSM
      await page.screenshot({
        path: path.join(SCREENSHOT_DIR, '02-thermal-heatmap-anchors.png'),
        fullPage: false,
      });

      const anchorCount = await page.locator('.anchor-item').count();

      // Switch off thermal map, open AI Copilot & SHA-256 Export tab, run query, focus Docking Ring cleanly
      await page.click('#toggle-thermal');
      await page.click('[data-tab="copilot"]');
      await page.waitForTimeout(250);
      await page.click('[data-copilot-q="Critical fault summary"]');
      await page.waitForTimeout(750);
      // Dismiss transient toast so SHA-256 manifest preview is completely unobstructed
      await page.evaluate(() => document.getElementById('toast-banner')?.classList.add('hidden'));
      await page.waitForTimeout(100);

      // Screenshot 3: Spatial AI Copilot Cited Receipts + SHA-256 Verified PICO Manifest
      await page.screenshot({
        path: path.join(SCREENSHOT_DIR, '03-copilot-sha256-manifest.png'),
        fullPage: false,
      });

      const digestText = await page.locator('.digest-box').textContent();
      return {
        astBlocked: Boolean(astBlockedText && astBlockedText.includes('AST Security Policy')),
        anchorCountAfterDrop: anchorCount,
        digestVerified: Boolean(digestText && digestText.includes('VERIFIED')),
      };
    });

    const mobileRes = await checkViewport(browser, url, 390, 844, 'mobile', async (page) => {
      await page.click('[data-tab="copilot"]');
      await page.waitForTimeout(250);
      const mobileOverflowAfterTab = await page.evaluate(
        () => Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
      );
      return { mobileOverflowAfterTab };
    });

    const summary = { desktop: desktopRes, mobile: mobileRes };
    console.log(JSON.stringify(summary, null, 2));

    const failures = [];
    for (const r of [desktopRes, mobileRes]) {
      if (r.consoleErrors.length) failures.push(`${r.label}: console errors: ${r.consoleErrors.join('; ')}`);
      if (r.pageErrors.length) failures.push(`${r.label}: page errors: ${r.pageErrors.join('; ')}`);
      if (r.failedRequests.length) failures.push(`${r.label}: failed requests: ${r.failedRequests.join('; ')}`);
      if (r.overflow.overflowPx > 0) failures.push(`${r.label}: horizontal overflow ${r.overflow.overflowPx}px`);
      if (!r.canvasCheck.ok) failures.push(`${r.label}: WebGL canvas check failed: ${JSON.stringify(r.canvasCheck)}`);
    }
    if (!desktopRes.interactionReport?.astBlocked) failures.push('AST sandbox block verification failed');
    if ((desktopRes.interactionReport?.anchorCountAfterDrop ?? 0) < 7) failures.push('Custom anchor placement failed');
    if (!desktopRes.interactionReport?.digestVerified) failures.push('SHA-256 report verification badge missing');
    if ((mobileRes.interactionReport?.mobileOverflowAfterTab ?? 1) > 0) failures.push('Mobile tab overflow detected');

    if (failures.length > 0) {
      console.error('QA FAILURES:\n - ' + failures.join('\n - '));
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
