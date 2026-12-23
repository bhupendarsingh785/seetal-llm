/**
 * infer.js — seetal-llm forward pass, browser me, pure JS.
 *
 * ## Kyun
 *
 * Model ko Chrome me chalana — koi Python server nahi, koi API nahi.
 * Yeh prompt §2 ka asli matlab: apna model, apna inference, apni
 * infrastructure.
 *
 * ## Python se exact match
 *
 * `seetal_llm/modern.py` ka `ModernTransformer.forward` ka port hai.
 * Har step verify kiya gaya hai (web/test_browser.js dekho).
 *
 * Architecture: RMSNorm -> RoPE Attention (GQA) -> +residual
 *               -> RMSNorm -> SwiGLU -> +residual
 *               -> RMSNorm -> Linear -> logits
 *
 * Research: Vaswani 2017, Zhang & Sennrich 2019 (RMSNorm),
 * Su 2021 (RoPE), Shazeer 2020 (SwiGLU), Ainslie 2023 (GQA)
 */
(function (root) {
  'use strict';

  // ── BASE64 -> FLOAT32 ────────────────────────────────────────────
  function b64ToFloat32(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  // ── TENSOR HELPERS ───────────────────────────────────────────────
  // weights flat array me hain (row-major). [rows, cols]
  /**
   * x @ W  — vector times matrix.
   *
   * PYTHON `h @ wq` isi ka matlab hai: out[j] = sum_i x[i] * W[i][j].
   *
   * BUG THA: main `W @ x` kar raha tha (`matmulVec`). Non-symmetric
   * matrix me dono ALAG hote hain. Naapa: q_pre_rope
   * py [-2.91978,...] vs js [1.55961,...].
   */
  function vecMat(x, w, rows, cols) {
    const out = new Float32Array(cols);
    for (let r = 0; r < rows; r++) {
      const xr = x[r];
      if (xr === 0) continue;
      const off = r * cols;
      for (let c = 0; c < cols; c++) out[c] += xr * w[off + c];
    }
    return out;
  }

  function matmulVec(w, rows, cols, x) {
    // w @ x  ->  [rows]
    const out = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = 0;
      const off = r * cols;
      for (let c = 0; c < cols; c++) s += w[off + c] * x[c];
      out[r] = s;
    }
    return out;
  }

  function rmsnorm(x, g) {
    const n = x.length;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const rms = Math.sqrt(ss / n + 1e-6);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (x[i] / rms) * g[i];
    return out;
  }

  function swish(x) {
    return x / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
  }

  function softmaxInPlace(a, n) {
    let mx = -Infinity;
    for (let i = 0; i < n; i++) if (a[i] > mx) mx = a[i];
    let sum = 0;
    for (let i = 0; i < n; i++) { a[i] = Math.exp(a[i] - mx); sum += a[i]; }
    for (let i = 0; i < n; i++) a[i] /= sum;
  }

  // ── MODEL ────────────────────────────────────────────────────────
  class SeetalLLM {
    constructor(payload) {
      this.meta = payload.meta;
      this.w = {};
      for (const k in payload.weights) {
        this.w[k] = b64ToFloat32(payload.weights[k]);
      }
      this.vocab = payload.vocab || {};
      this._rope = this._buildRope();
    }

    _buildRope() {
      const T = this.meta.max_len;
      const half = this.meta.d_head / 2;
      const cos = new Float32Array(T * half);
      const sin = new Float32Array(T * half);
      for (let p = 0; p < T; p++) {
        for (let i = 0; i < half; i++) {
          const theta = Math.pow(10000, -2 * i / this.meta.d_head);
          const ang = p * theta;
          cos[p * half + i] = Math.cos(ang);
          sin[p * half + i] = Math.sin(ang);
        }
      }
      return { cos, sin, half };
    }

    /** Ek token ka embedding + position. */
    _embed(tokId, pos) {
      const d = this.meta.d_model;
      const out = new Float32Array(d);
      const off = tokId * d;
      for (let i = 0; i < d; i++) out[i] = this.w['tok_emb'][off + i];
      return out;
    }

    /**
     * Poora forward — (T) token ids -> logits (vocab).
     * Sirf last token ke logits chahiye (generation ke liye).
     */
    forwardLast(ids) {
      const { d_model: d, n_heads: nh, n_kv_heads: nkv, d_head: hd,
              n_layers: NL, vocab_size: V } = this.meta;
      const g = nh / nkv;
      const T = ids.length;

      // token embeddings
      const x = [];
      for (let t = 0; t < T; t++) x.push(this._embed(ids[t], t));

      const { cos, sin, half } = this._rope;

      for (let L = 0; L < NL; L++) {
        const k = 'L' + L + '.';
        const W = this.w;

        // ── attention ──
        const h = x.map(v => rmsnorm(v, W[k + 'n1_g']));

        // q, k, v — per token
        const Q = [], K = [], Vv = [];
        for (let t = 0; t < T; t++) {
          Q.push(vecMat(h[t], W[k + 'wq'], d, nh * hd));
          K.push(vecMat(h[t], W[k + 'wk'], d, nkv * hd));
          Vv.push(vecMat(h[t], W[k + 'wv'], d, nkv * hd));
        }

        // RoPE
        for (let t = 0; t < T; t++) {
          for (let hh = 0; hh < nh; hh++) {
            for (let i = 0; i < half; i++) {
              const c = cos[t * half + i], s = sin[t * half + i];
              const a = Q[t][hh * hd + i], b = Q[t][hh * hd + i + half];
              Q[t][hh * hd + i] = a * c - b * s;
              Q[t][hh * hd + i + half] = a * s + b * c;
            }
          }
          for (let hh = 0; hh < nkv; hh++) {
            for (let i = 0; i < half; i++) {
              const c = cos[t * half + i], s = sin[t * half + i];
              const a = K[t][hh * hd + i], b = K[t][hh * hd + i + half];
              K[t][hh * hd + i] = a * c - b * s;
              K[t][hh * hd + i + half] = a * s + b * c;
            }
          }
        }

        // ATTENTION — SAB POSITIONS ke liye
        //
        // BUG THA: sirf last token ka x update karta tha. Par agli layer
        // ki K/V SAARE positions se aati hai — aur unka x purana reh jaata
        // tha. Isliye layer 1 se output galat.
        // Naapa: py argmax 266 vs js argmax 284, logit diff 4.23.
        // FIX: har layer me saare positions update karo (Python jaisa).
        const scale = 1 / Math.sqrt(hd);
        const ctxAll = [];
        for (let tq = 0; tq < T; tq++) {
          const ctx = new Float32Array(nh * hd);
          for (let hh = 0; hh < nh; hh++) {
            const kvh = Math.floor(hh / g);
            const scores = new Float32Array(tq + 1);
            for (let t = 0; t <= tq; t++) {
              let s = 0;
              for (let i = 0; i < hd; i++) {
                s += Q[tq][hh * hd + i] * K[t][kvh * hd + i];
              }
              scores[t] = s * scale;
            }
            softmaxInPlace(scores, tq + 1);
            for (let i = 0; i < hd; i++) {
              let acc = 0;
              for (let t = 0; t <= tq; t++) acc += scores[t] * Vv[t][kvh * hd + i];
              ctx[hh * hd + i] = acc;
            }
          }
          ctxAll.push(ctx);
        }

        // output projection + residual — SAARE positions
        const hidden = this.meta.hidden;
        for (let t = 0; t < T; t++) {
          const ao = vecMat(ctxAll[t], W[k + 'wo'], nh * hd, d);
          for (let i = 0; i < d; i++) x[t][i] += ao[i];

          // ── SwiGLU ──
          const h2 = rmsnorm(x[t], W[k + 'n2_g']);
          const a = vecMat(h2, W[k + 'w1'], d, hidden);
          const b = vecMat(h2, W[k + 'w3'], d, hidden);
          const gate = new Float32Array(hidden);
          for (let i = 0; i < hidden; i++) gate[i] = a[i] * swish(b[i]);
          const f2 = vecMat(gate, W[k + 'w2'], hidden, d);
          for (let i = 0; i < d; i++) x[t][i] += f2[i];
        }
      }

      const xf = rmsnorm(x[T - 1], this.w['nf_g']);
      return matmulVec(this.w['wout'], V, d, xf);
    }

    /** Greedy / temperature generate. */
    generate(promptIds, maxNew, opts) {
      opts = opts || {};
      const temp = opts.temperature === undefined ? 0.8 : opts.temperature;
      const topK = opts.topK || 40;
      const topP = opts.topP === undefined ? 0.95 : opts.topP;
      let seed = opts.seed === undefined ? 42 : opts.seed;
      const rnd = () => {
        seed ^= seed << 13; seed >>>= 0;
        seed ^= seed >> 17;
        seed ^= seed << 5; seed >>>= 0;
        return seed / 4294967296;
      };

      const ids = promptIds.slice(-this.meta.max_len);
      const out = [];

      for (let n = 0; n < maxNew; n++) {
        if (ids.length > this.meta.max_len) ids.shift();
        const logits = this.forwardLast(ids);

        let nxt;
        if (temp <= 1e-6) {
          let best = 0;
          for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
          nxt = best;
        } else {
          const lg = new Float32Array(logits.length);
          for (let i = 0; i < logits.length; i++) lg[i] = logits[i] / temp;

          // top-k
          if (topK && topK < lg.length) {
            const sorted = Array.from(lg).sort((x, y) => y - x);
            const th = sorted[topK - 1];
            for (let i = 0; i < lg.length; i++) if (lg[i] < th) lg[i] = -Infinity;
          }

          softmaxInPlace(lg, lg.length);

          // top-p
          const idx = Array.from({ length: lg.length }, (_, i) => i)
            .sort((a, b) => lg[b] - lg[a]);
          let cum = 0, cut = idx.length;
          for (let i = 0; i < idx.length; i++) {
            cum += lg[idx[i]];
            if (cum >= topP) { cut = i + 1; break; }
          }
          const keep = new Set(idx.slice(0, cut));
          let sum = 0;
          for (let i = 0; i < lg.length; i++) {
            if (!keep.has(i)) lg[i] = 0; else sum += lg[i];
          }
          for (let i = 0; i < lg.length; i++) lg[i] /= sum;

          let r = rnd(), acc = 0;
          nxt = lg.length - 1;
          for (let i = 0; i < lg.length; i++) {
            acc += lg[i];
            if (r <= acc) { nxt = i; break; }
          }
        }

        ids.push(nxt);
        out.push(nxt);
      }
      return out;
    }

    /** Token id -> text (vocab base64 se). */
    decode(ids) {
      let out = '';
      for (const id of ids) {
        const b = this.vocab[String(id)];
        if (!b) continue;
        try {
          const bin = atob(b);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          out += new TextDecoder('utf-8', { fatal: false }).decode(bytes);
        } catch (e) { /* skip bad token */ }
      }
      return out;
    }
  }

  root.SeetalLLM = SeetalLLM;
})(typeof window !== 'undefined' ? window : globalThis);
