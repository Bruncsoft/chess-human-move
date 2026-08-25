// Position / move encoding — the JS twin of packages/chess-predict/encode.py.
// Used server-side by server/chess-model.js for inference. These two MUST stay
// byte-for-byte equivalent or the model sees different input at inference than it
// saw in training. A node parity test (packages/chess-predict/test_js_parity.mjs)
// checks them against each other on a set of FENs.
//
// 17 planes 8x8, absolute orientation. NCHW flat index = c*64 + rank*8 + file,
// rank 0 = rank "1", file 0 = file "a". Square index = file + rank*8.

export const NUM_PLANES = 17;
export const NUM_MOVES = 64 * 64;
const PIECE_IDX = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };

export function boardToPlanes(game) {
  const planes = new Float32Array(NUM_PLANES * 64);
  const board = game.board();                  // board[r][f], r=0 is rank 8
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const cell = board[r][f];
      if (!cell) continue;
      const rankIdx = 7 - r;                    // 0 = rank 1
      const base = cell.color === 'w' ? 0 : 6;
      planes[(base + PIECE_IDX[cell.type]) * 64 + rankIdx * 8 + f] = 1;
    }
  }
  if (game.turn() === 'w') for (let i = 0; i < 64; i++) planes[12 * 64 + i] = 1;
  const cast = game.fen().split(' ')[2] || '-';
  const setPlane = (p) => { for (let i = 0; i < 64; i++) planes[p * 64 + i] = 1; };
  if (cast.includes('K')) setPlane(13);
  if (cast.includes('Q')) setPlane(14);
  if (cast.includes('k')) setPlane(15);
  if (cast.includes('q')) setPlane(16);
  return planes;
}

export const squareToIndex = (sq) => (sq.charCodeAt(0) - 97) + (sq.charCodeAt(1) - 49) * 8;
export const indexToSquare = (i) => String.fromCharCode(97 + (i % 8)) + String.fromCharCode(49 + Math.floor(i / 8));
export const moveToIndex = (m) => squareToIndex(m.from) * 64 + squareToIndex(m.to);
