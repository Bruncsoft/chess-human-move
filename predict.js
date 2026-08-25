// Server-side inference for the chess human-move predictor.
//
// The ONNX model lives in server/models (NOT in public/, so it is never served
// or downloadable). It is loaded once and reused. Position/move encoding is the
// shared chess-encode.mjs — the exact same encoder the training pipeline uses
// (packages/chess-predict/encode.py), kept in parity by test_js_parity.mjs.

import ort from 'onnxruntime-node';
import { Chess } from 'chess.js';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';
import { boardToPlanes, moveToIndex, NUM_PLANES } from './encode.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const MODEL_PATH = join(__dirname, 'model.onnx');

let sessionPromise = null;
function getSession() {
  if (!sessionPromise) sessionPromise = ort.InferenceSession.create(MODEL_PATH);
  return sessionPromise;
}

// Warm the model at startup so the first request isn't slow (best-effort).
export function warmup() {
  getSession().catch(err => console.error('chess model load failed:', err));
}

/**
 * Predict the moves a human is most likely to play in `fen`.
 * @returns {Promise<{turn:'w'|'b', moves:{san:string, uci:string, p:number}[]}>}
 * @throws if the FEN is invalid.
 */
export async function predict(fen, topK = 3) {
  const game = new Chess(fen); // throws on invalid FEN
  const legal = game.moves({ verbose: true });
  if (legal.length === 0) return { turn: game.turn(), moves: [] };

  const session = await getSession();
  const input = new ort.Tensor('float32', boardToPlanes(game), [1, NUM_PLANES, 8, 8]);
  const out = await session.run({ planes: input });
  const logits = out.logits.data; // Float32Array(4096)

  // Collapse legal moves by from*64+to (promotions share an index → prefer queen).
  const byIdx = new Map();
  for (const m of legal) {
    const idx = moveToIndex(m);
    const cur = byIdx.get(idx);
    if (!cur || m.promotion === 'q') byIdx.set(idx, m);
  }
  const entries = [...byIdx.entries()].map(([idx, m]) => ({ m, logit: logits[idx] }));
  const max = Math.max(...entries.map(e => e.logit));
  let z = 0;
  for (const e of entries) { e.p = Math.exp(e.logit - max); z += e.p; }
  for (const e of entries) e.p /= z;
  entries.sort((a, b) => b.p - a.p);

  return {
    turn: game.turn(),
    moves: entries.slice(0, topK).map(e => ({
      san: e.m.san, uci: e.m.from + e.m.to + (e.m.promotion || ''), p: e.p,
    })),
  };
}
