#!/usr/bin/env node
/**
 * test_pages.js — kisi bhi folder ke HTML pages ko asli Chromium me test karo.
 *
 * SIDE EFFECT: kuch nahi likhta (read-only).
 *
 *   node web/test_pages.js <root-dir> page1.html,page2.html
 */
const path=require('path'), fs=require('fs'), http=require('http');
const puppeteer=require('puppeteer-core');
const CHROME=['/usr/local/bin/chromium','/usr/local/bin/google-chrome'].find(p=>fs.existsSync(p));
const ROOT=process.argv[2];
const PAGES=(process.argv[3]||'index.html').split(',');

function serve(root){
  const t={'.html':'text/html','.js':'text/javascript','.json':'application/json','.css':'text/css','.svg':'image/svg+xml','.png':'image/png'};
  const s=http.createServer((q,r)=>{
    let p=decodeURIComponent(q.url.split('?')[0]).replace(/^\//,'')||'index.html';
    const fp=path.join(root,p);
    if(!fp.startsWith(root)||!fs.existsSync(fp)){r.writeHead(404);r.end('nf');return;}
    r.writeHead(200,{'Content-Type':t[path.extname(fp)]||'application/octet-stream'});
    fs.createReadStream(fp).pipe(r);
  });
  return new Promise(res=>s.listen(0,'127.0.0.1',()=>res({s,port:s.address().port})));
}

(async()=>{
  const {s,port}=await serve(ROOT);
  const b=await puppeteer.launch({executablePath:CHROME,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'],headless:'new'});
  let pass=0,total=0;
  for(const pg of PAGES){
    total++;
    const page=await b.newPage();
    const errs=[];
    page.on('pageerror',e=>errs.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errs.push('console: '+m.text());});
    let ok=false, detail='';
    try{
      // domcontentloaded — networkidle2 canvas animation par kabhi settle nahi hota
      await page.goto(`http://127.0.0.1:${port}/${pg}`,{waitUntil:'domcontentloaded',timeout:20000});
      await page.waitForFunction("document.readyState === 'complete'", {timeout:8000}).catch(()=>{});
      await new Promise(r=>setTimeout(r,1500));
      const info=await page.evaluate(()=>({
        title:document.title||'',
        bodyLen:(document.body?.innerText||'').length,
        canvases:document.querySelectorAll('canvas').length,
        buttons:document.querySelectorAll('button').length,
        svgs:document.querySelectorAll('svg').length
      }));
      ok = errs.length===0 && (info.bodyLen>0 || info.canvases>0 || info.svgs>0);
      detail=`${info.bodyLen} chars, ${info.canvases} canvas, ${info.buttons} btn, ${info.svgs} svg${errs.length?' | ERR: '+errs[0].slice(0,60):''}`;
      if(!ok && errs.length) detail=errs[0].slice(0,90);
    }catch(e){ detail=e.message.slice(0,90); }
    console.log(`  ${ok?'✅':'❌'} ${pg.padEnd(16)} ${detail}`);
    if(ok) pass++;
    await page.close();
  }
  await b.close(); s.close();
  console.log(`\n  ${pass}/${total} page pass`);
  process.exit(pass===total?0:1);
})().catch(e=>{console.error('FAIL:',e.message);process.exit(1);});
