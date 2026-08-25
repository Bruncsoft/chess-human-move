// Run with: npm install && node example.mjs
import { predict, warmup } from './predict.js';

const positions = [
  ['opening',        'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'],
  ['after 1.e4',     'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'],
  ['Italian game',   'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3'],
];

await warmup();
for (const [name, fen] of positions) {
  const { moves } = await predict(fen);
  const top = moves.slice(0, 3).map(m => `${m.san} ${(m.p * 100).toFixed(1)}%`).join('   ');
  console.log(`${name.padEnd(14)} ${top}`);
}
