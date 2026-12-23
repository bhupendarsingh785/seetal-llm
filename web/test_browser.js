#!/usr/bin/env node
/**
 * test_browser.js — asli Chromium me web UI verify karo.
 *
 * SIDE EFFECT: kuch nahi likhta (read-only test).
 *
 * Kya check karta hai:
 *  1. model.json load hota hai
 *  2. JS logits Python se match karte hain (logit parity)
 *  3. generate chalta hai aur text deta hai
 *  4. koi page error nahi
 *  5. speed naapo
 */
'use strict';
const path = require('path');
const fs = require('fs');
const http = require('http');
const { spawnSync } = require('child_process');

const ROOT = path.dirname(__dirname);
const CHROME = ['/usr/local/bin/chromium', '/usr/local/bin/google-chrome',
                '/usr/bin/chromium', '/usr/bin/google-chrome']
  .find(p => fs.existsSync(p));

if (!CHROME) { console.error('chromium nahi mila'); process.exit(2); }

let puppeteer;
try { puppeteer = require('puppeteer-core'); }
catch (e) { console.error('puppeteer-core nahi mila'); process.exit(2); }

const results = [];
function check(name, pass, detail) {
  results.push({ name, pass: !!pass, detail: detail || '' });
  console.log(`  ${pass ? '✅' : '❌'} ${name}${detail ? '  ' + detail : ''}`);
  return !!pass;
}

/** Chhota static server — `file://` par fetch blocked hota hai (CORS). */
function startServer(root) {
  const types = { '.html': 'text/html', '.js': 'text/javascript',
                  '.json': 'application/json' };
  const srv = http.createServer((req, res) => {
    const rel = decodeURIComponent(req.url.split('?')[0]).replace(/^\//, '') || 'index.html';
    const fp = path.join(root, rel);
    if (!fp.startsWith(root) || !fs.existsSync(fp)) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, { 'Content-Type': types[path.extname(fp)] || 'application/octet-stream' });
    fs.createReadStream(fp).pipe(res);
  });
  return new Promise(resolve => {
    srv.listen(0, '127.0.0.1', () => resolve({ srv, port: srv.address().port }));
  });
}

(async () => {
  console.log('='.repeat(60));
  console.log('SEETAL-LLM BROWSER TEST — asli Chromium');
  console.log('='.repeat(60));

  const { srv, port } = await startServer(path.join(ROOT, 'web'));

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage'],
    headless: 'new'
  });
  const page = await browser.newPage();

  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

  const url = `http://127.0.0.1:${port}/index.html`;
  await page.goto(url, { waitUntil: 'load' });

  // model load hone ka intezaar
  await page.waitForFunction('window.__ready === true', { timeout: 30000 })
    .catch(() => {});

  const ready = await page.evaluate(() => window.__ready === true);
  check('model load hua (browser me)', ready);

  const meta = await page.evaluate(() => {
    if (!window.SeetalLLM) return null;
    const el = document.getElementById('info');
    return el ? el.textContent : null;
  });
  check('model info dikha', !!meta, meta || '');

  // ── LOGIT PARITY — Python se match ──
  const parity = await page.evaluate(() => {
    // page ke andar model instance chahiye — naya banao
    return fetch('model.json').then(r => r.json()).then(p => {
      const m = new SeetalLLM(p);
      const ids = [10, 20, 30, 40, 50];
      const lg = m.forwardLast(ids);
      let am = 0;
      for (let i = 1; i < lg.length; i++) if (lg[i] > lg[am]) am = i;
      return { argmax: am, first5: Array.from(lg.slice(0, 5)).map(x => +x.toFixed(5)) };
    });
  });
  // PYTHON REFERENCE — KHUD banao, file se mat padho.
  //
  // BUG THA: `/tmp/py_logits.json` se compare karta tha. Woh file purane
  // model ki thi — model retrain hone ke baad bhi wahi purana reference
  // use hota tha. Naapa: browser 414 vs python 266 (dono "sahi" par
  // alag models ke).
  //
  // FIX: har run par Python se fresh logits nikaalo.
  let pyArgmax = null;
  try {
    const py = require('child_process').spawnSync('python3', ['-c', `
import sys, json, numpy as np
sys.path.insert(0, '${ROOT}')
from seetal_llm.modern import ModernTransformer
m = ModernTransformer.load('checkpoints/model.npz')
lg = m.forward(np.array([[10,20,30,40,50]]))[0,-1,:]
print(int(np.argmax(lg)))
`], { encoding: 'utf8', timeout: 120000 });
    if (py.status === 0) pyArgmax = parseInt(py.stdout.trim(), 10);
  } catch (e) { /* python nahi chala — niche NOT_TESTED */ }

  if (pyArgmax === null) {
    check('argmax Python se match', false, 'python reference nahi bana — verify nahi hua');
  } else {
    check('argmax Python se match', parity.argmax === pyArgmax,
          `browser ${parity.argmax} vs python ${pyArgmax}`);
  }

  // ── GENERATE ──
  const gen = await page.evaluate(async () => {
    document.getElementById('prompt').value = 'सीखना';
    document.getElementById('ntok').value = '15';
    document.getElementById('go').click();
    await new Promise(r => setTimeout(r, 3000));
    return {
      text: window.__lastOutput || '',
      ms: window.__lastMs || 0,
      shown: document.getElementById('out').textContent
    };
  });
  check('generate chala', gen.text.length > 0, gen.text.slice(0, 40));
  check('output UI me dikha', gen.shown && gen.shown.length > 0);
  check('speed theek', gen.ms > 0 && gen.ms < 20000,
        gen.ms ? gen.ms.toFixed(0) + ' ms' : 'na');

  check('koi page error nahi', errors.length === 0, errors.slice(0, 2).join(' | '));

  await browser.close();
  srv.close();

  const pass = results.filter(r => r.pass).length;
  console.log('\n' + '-'.repeat(60));
  console.log(`  ${pass}/${results.length} pass`);
  if (gen.text) console.log(`  output: ${gen.text.slice(0, 60)}`);

  process.exit(pass === results.length ? 0 : 1);
})().catch(e => { console.error('FAIL:', e.message); process.exit(1); });
