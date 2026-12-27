# chess-human-move

**Predicts the move a *human* will actually play — not the move an engine says is best.**

Every chess engine answers "what is the strongest move here". This answers a different
question: *given this position, what will the person across the board actually do?* Those are
not the same question, and for anything that has to model an opponent — a training tool, a
bot that should feel human, an analysis of where players go wrong — the second one is the
useful one.

```js
import { predict, warmup } from './predict.js';

await warmup();                       // load the model once
const out = await predict('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');

// out.moves → [ { san: 'c4', uci: 'c2c4', p: 0.268 },
//               { san: 'd4', uci: 'd2d4', p: 0.171 },
//               { san: 'g3', uci: 'g2g3', p: 0.156 }, … ]
```

Only legal moves are ever returned — the raw distribution is masked by `chess.js` before it is
normalised, so a probability is always over moves you can actually make.

---

## How good it is

Measured against **2014-10, a month the model never saw**, over 15 000 positions:

| | |
|---|---|
| Top-1 (its first guess was the move played) | **38.5 %** |
| Top-3 (the move played was in its top three) | **64.0 %** |
| Legal-random baseline | 5.5 % |

**Read those numbers carefully.** Top-1 of 38.5 % is not "the model is 38.5 % accurate at
chess" — it is *"in more than a third of positions, the single move it named first is the one
a human actually played"*, against a baseline of one in eighteen. In quiet middlegames where
a dozen moves are reasonable, no model gets close to certainty, because the humans themselves
do not agree.

## What it is

A residual CNN — 128 channels, 12 blocks — trained on **1.2 million positions** from the
[Lichess open database](https://database.lichess.org) (2014-07). Board state goes in as 17
planes; the output is a distribution over all 64×64 from-to squares, masked to legal moves.

Exported to ONNX and run through `onnxruntime-node`, so inference needs no Python and no GPU.

> **It starts memorising at epoch 8** — training loss keeps falling while validation stalls —
> so the exported checkpoint is **epoch 7**. If you retrain it, watch for the same thing.

> **Older figures of 0.250 / 0.306 / 0.342 exist in some notes and are NOT comparable.** They
> were local runs validated on a split of the same month they trained on. The numbers above
> are the only ones measured on unseen data, and they are the only ones worth quoting.

## Limits worth knowing

- **One month of training data, from 2014.** Opening fashions move; a model trained on 2014
  Lichess predicts a 2014 Lichess player.
- **No rating conditioning.** A 900 and a 2400 play very different moves and this model
  averages them. Conditioning on rating is the obvious next step and is not done.
- **No move history.** It sees a position, not a game — so it cannot know you have been
  pushing on the kingside for ten moves.
- **It does not know what is good.** It models what people play, which includes what people
  blunder. That is the point, but do not use it as an evaluation.

## Files

```
predict.js   load the model, mask to legal moves, return a distribution
encode.mjs   FEN → 17 planes. Must stay identical to the trainer's encoder.
model.onnx   the trained weights (~31 MB)
```

**`encode.mjs` and the Python trainer's `encode.py` must agree exactly.** A mismatch does not
crash — it silently produces a model that scores well in training and badly in the world.

## Licence

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 **Bruncsoft**.\
Created by **Viktor Brunclík**.

Training data from the [Lichess open database](https://database.lichess.org), which is in the
public domain (CC0).

Built as part of [Bruncsoft](https://bruncsoft.com).
