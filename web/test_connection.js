#!/usr/bin/env node
/**
 * test_connection.js — Chromium connection ki sehat.
 *
 * SIDE EFFECT: kuch nahi likhta (read-only).
 *
 * Kya check karta hai:
 *   1. launch reliability (10x)
 *   2. CDP protocol version
 *   3. features — evaluate, screenshot, canvas, WebGL
 *   4. local HTTP + file:// + fetch
 *   5. memory / stability
 *
 *   node web/test_connection.js
 */
const puppeteer=require('puppeteer-core');
(async()=>{
  console.log('=== 1. LAUNCH RELIABILITY (10x) ===');
  let ok=0, fails=[];
  for(let i=0;i<10;i++){
    let b;
    try{
      b=await puppeteer.launch({executablePath:'/usr/local/bin/chromium',
        args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'],headless:'new',timeout:20000});
      const p=await b.newPage(); await p.goto('about:blank');
      ok++;
    }catch(e){ fails.push(e.message.slice(0,70)); }
    finally{ if(b) await b.close().catch(()=>{}); }
  }
  console.log(`  ${ok}/10 launch OK`);
  if(fails.length) console.log('  fails:', fails.slice(0,2));

  console.log('\n=== 2. CDP PROTOCOL ===');
  const b=await puppeteer.launch({executablePath:'/usr/local/bin/chromium',
    args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'],headless:'new'});
  const p=await b.newPage();
  const ver=await b.version();
  console.log('  browser:', ver);
  const cdp=await p.createCDPSession();
  const info=await cdp.send('Browser.getVersion');
  console.log('  protocol:', info.protocolVersion);
  console.log('  product:', info.product);
  const expected=require('puppeteer-core/internal/revisions.js');
  console.log('  puppeteer expects:', expected.PUPPETEER_REVISIONS?.chrome || '?');

  console.log('\n=== 3. FEATURES ===');
  await p.setContent('<h1 id=t>hello</h1><canvas id=c width=100 height=100></canvas>');
  const txt=await p.evaluate(()=>document.getElementById('t').textContent);
  console.log('  evaluate:', txt==='hello'?'OK':'FAIL');
  const shot=await p.screenshot({encoding:'base64'});
  console.log('  screenshot:', shot.length>1000?`OK (${Math.round(shot.length/1024)} KB base64)`:'FAIL');
  const canvas=await p.evaluate(()=>{
    const c=document.getElementById('c');const x=c.getContext('2d');
    x.fillStyle='#f00';x.fillRect(0,0,50,50);
    return x.getImageData(10,10,1,1).data[0];
  });
  console.log('  canvas 2d:', canvas===255?'OK':'FAIL ('+canvas+')');
  const wgl=await p.evaluate(()=>{
    const c=document.createElement('canvas');
    const g=c.getContext('webgl2')||c.getContext('webgl');
    return g?g.getParameter(g.VERSION):null;
  });
  console.log('  webgl:', wgl||'NAHI (software render)');

  console.log('\n=== 4. NETWORK / LOCAL SERVER ===');
  const http=require('http');
  const s=http.createServer((q,r)=>{r.writeHead(200,{'Content-Type':'text/html'});r.end('<p id=x>served</p>');});
  await new Promise(res=>s.listen(0,'127.0.0.1',res));
  const port=s.address().port;
  await p.goto(`http://127.0.0.1:${port}/`);
  const served=await p.evaluate(()=>document.getElementById('x')?.textContent);
  console.log('  local http:', served==='served'?'OK':'FAIL');
  s.close();

  console.log('\n=== 5. FILE:// ===');
  const fs=require('fs');
  fs.writeFileSync('/tmp/bt/f.html','<p id=y>fromfile</p>');
  await p.goto('file:///tmp/bt/f.html');
  const fv=await p.evaluate(()=>document.getElementById('y')?.textContent);
  console.log('  file:// load:', fv==='fromfile'?'OK':'FAIL');
  const fetchOk=await p.evaluate(()=>fetch('data:text/plain,hi').then(()=>'OK').catch(e=>'FAIL:'+e.message.slice(0,30)));
  console.log('  fetch data:', fetchOk);

  console.log('\n=== 6. MEMORY / STABILITY ===');
  const mem=await p.evaluate(()=>performance.memory?Math.round(performance.memory.usedJSHeapSize/1048576):null);
  console.log('  JS heap:', mem?mem+' MB':'NA');
  const t0=Date.now();
  for(let i=0;i<20;i++) await p.evaluate(()=>1+1);
  console.log('  20 evaluate:', (Date.now()-t0)+'ms');

  await b.close();
  console.log('\n=== DONE ===');
})().catch(e=>{console.error('FATAL:',e.message);process.exit(1);});
