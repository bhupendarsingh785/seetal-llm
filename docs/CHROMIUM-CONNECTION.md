# Chromium connection — asli naap

Tareekh: 2026-12-23 | Source level: A (chala kar naapa)

## Arjun: "check karo yah tumse connect hai ya nahin, tumhari aur unke bich koi kamjori nahi hai"

## Setup

| cheez | value |
|---|---|
| Binary | `/usr/local/bin/chromium` = **Google Chrome for Testing 158.0.8127.18** |
| `/usr/local/bin/google-chrome` | wahi (same binary) |
| puppeteer-core | **24.43.1** |
| Node | v20.20.2 |
| CDP protocol | **1.3** |

## Naapa — 6 hisse

### 1. LAUNCH RELIABILITY — 10/10 ✅

10 baar launch, 10 baar safal. **Koi flakiness nahi.**

### 2. FEATURES ✅

| feature | result |
|---|---|
| `evaluate()` | OK |
| `screenshot()` | OK (9 KB PNG) |
| canvas 2d | OK |
| **WebGL 2.0** | **OK — "WebGL 2.0 (OpenGL ES 3.0 Chromium)"** |
| local HTTP server | OK |
| `file://` load | OK |
| `fetch()` data: URL | OK |

**WebGL 2.0 chal raha hai** — matlab 3D/canvas rendering possible hai
(software renderer se, GPU ke bina).

### 3. DEVANAGARI RENDER ✅ (visual confirm)

Screenshot dekha — **"सीतल टेस्ट" sahi render hua**, green on dark blue.
Font missing nahi hai.

### 4. CONCURRENCY ✅

5 pages ek saath — sab sahi.

### 5. LARGE DOM ✅

5000 nodes **38ms** me bane.

### 6. STABILITY — 2 kamzori

## Kamzori 1 — VERSION MISMATCH (10 versions)

```
Chrome:              158.0.8127.18
puppeteer expects:   148.0.7778.97
```

**Puppeteer 10 version peeche hai.** Abhi sab chalta hai, par CDP
protocol me breaking change aa sakta hai.

**Risk:** medium. **Fix:** puppeteer upgrade (24.43.1 → latest) ya
Chrome pin karo.

## Kamzori 2 — EK KHARAB PAGE POORA BROWSER MAAR DETA HAI

```js
await page.evaluate(() => { while(true) {} });   // infinite loop
```

**Result:**
```
Runtime.callFunctionOn timed out.
FATAL: Connection closed.
```

**Poora browser connection mar gaya** — baaki pages bhi.

**Kyun:** renderer stuck ho jaata hai, CDP connection drop ho jaati hai.

**Fix (test me lagaya):**
1. `page.setDefaultTimeout()` — har call par limit
2. `evaluate()` me **kabhi unbounded loop na chalao**
3. Har test page alag browser me (isolation)
4. `browser.connected` check karo

**Yeh sabse asli kamzori hai** — ek test doosre ko maar sakta hai.

## Kamzori 3 — MEMORY LEAK (mild)

```
100 page open/close -> node heap +11.6 MB
```

Bada nahi (0.116 MB per page), par **grows**. Lambi test run me
problem ho sakti hai.

**Fix:** har N pages ke baad browser restart.

## Kya abhi bhi nahi

| cheez | halat |
|---|---|
| **Firefox/WebKit** | nahi — GLIBC mismatch |
| **Cross-browser** | nahi — sirf Chromium |
| **Mobile viewport** | test nahi kiya |
| **Slow network (3G)** | simulate nahi kiya |
| **Video/audio playback** | test nahi kiya |
| **PDF generation** | test nahi kiya |

## Nateeja

**Connection SOLID hai.** 10/10 launch, saare features kaam, Devanagari
render, WebGL 2.0.

**3 kamzori:**
1. Version mismatch (10 versions) — medium risk
2. Ek kharab page poora browser maarta hai — **asli problem**
3. Mild memory leak

**Sabse zaroori niyam:** `evaluate()` me unbounded loop kabhi nahi.
Warna poora browser connection chala jaata hai.
