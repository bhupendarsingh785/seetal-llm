# Browser test — asli Chromium, sab pages

Tareekh: 2026-12-23 | Source level: A (naapa)

## Arjun: "chromium chrome, main test karke dekho acche se, jab practical hua tabhi pata chalega"

Theory se pata nahi chalta. **Chala kar dekha.**

## Naapa — 4 systems

| system | pages | result |
|---|---|---|
| **cartoon-universe-studio** | index, render, world | **3/3 pass** |
| **seetal-llm** | index (model in browser) | **7/7 pass** |
| **vfy skin** | dashboard | **1/1 pass** |
| **vfy cartoon-studio** | index | **0/1** — build nahi hua |

**Total: 11/12 pass**

## 3 asli problem jo test se mile

### 1. `world.html` — navigation timeout (20s)

`networkidle2` wait strategy **canvas animation par kabhi settle nahi
hota**. Page chal raha tha, par test usse "load nahi hua" maan raha tha.

**Fix:** `domcontentloaded` + `document.readyState === 'complete'` wait.

**Naapa:** pehle timeout, ab **220 chars, 1 canvas, 2 btn**.

### 2. seetal-llm — stale reference file

```
argmax browser 414 vs python 266
```

Test `/tmp/py_logits.json` se compare karta tha — **purane model ki file**.
Model retrain hone ke baad bhi wahi purana reference use ho raha tha.
**Dono apne-apne model ke hisaab se "sahi" the.**

**Fix:** har run par Python se **fresh** logits nikaalo.

**Naapa:** 6/7 → **7/7**.

### 3. cartoon-studio — "404" asli bug nahi hai

`index.html` me `./manifest.webmanifest`, `./icon.svg` — test se
"missing" dikhe. **Par woh `public/` me hain.**

**Vite app hai** — `public/` build ke waqt root par serve hota hai.
`node_modules` nahi hai, isliye **build nahi hua**.

**Yeh toota nahi hai — build nahi hua hai.** Test galat jagah dekh raha tha.

## Kaise test kiya

`/tmp/bt/test.js` — chhota static server + Chromium:

1. Static HTTP server (file:// par fetch blocked hai)
2. Har page load karo
3. Page errors capture karo
4. DOM check — text length, canvas, button, svg
5. Report

```bash
node /tmp/bt/test.js <root> page1.html,page2.html
```

## Kya abhi bhi nahi

| cheez | halat |
|---|---|
| **cartoon-studio build** | nahi — `node_modules` nahi, `npm install` chahiye |
| **Visual check** | nahi — sirf DOM count, screenshot nahi dekha |
| **Interaction test** | nahi — button click nahi kiya (seetal-llm me kiya) |
| **Cross-browser** | nahi — sirf Chromium |
| **Mobile viewport** | nahi |
| **Slow network** | nahi |

## Sabak

**"Page load hua" aur "page kaam kar raha hai" alag hain.**

- `world.html` load ho raha tha, par test timeout kar raha tha (galat wait)
- `seetal-llm` ka test pass ho raha tha, par stale file se (galat reference)
- `cartoon-studio` 404 dikha raha tha, par file thi (galat jagah)

**Teenon baar test galat tha, code nahi.**
