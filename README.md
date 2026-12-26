# card-chess-engine

A bot for [CardChess](https://github.com/bovizdb/card-chess), a chess-like card
game in which you can't see the other player's cards. It learned the game by
playing against itself, runs entirely in the browser and never looks at your
hidden cards. The code was written with AI under my direction.

[![Play in your browser](https://img.shields.io/badge/play-in%20your%20browser-19c37d?style=for-the-badge)](https://gmiszori.github.io/card-chess-engine/)

![A game of CardChess: the bot's blue cards capture their way down the board and beat red](docs/images/demo.gif)

[![License: MIT and GPL-3.0](https://img.shields.io/badge/license-MIT%20and%20GPL--3.0-blue.svg)](#license)
![C++](https://img.shields.io/badge/engine-C++20-00599C)
![WebAssembly](https://img.shields.io/badge/runs%20in-WebAssembly-654FF0)
![JavaScript](https://img.shields.io/badge/game-JavaScript-F7DF1E)

## Features

- **Fair play.** The bot is told only what a player in its seat can see. It
  works out your hidden cards from how you play.
- **Five levels.** Pick one at the top left, at any time during a game.
- **Adjustable think time.** Maximum thinks for 3 seconds a move unless you
  change it. The other levels answer at once.
- **No server.** The game is a folder of static files, so any web host will do.

How the levels score against the game's original bot (a draw counts as half a
win):

| Level | Score | How it picks a move |
|-------|-------|---------------------|
| Beginner | 37% | Network, very loose |
| Easy | 55% | Network, loose |
| Medium | 82% | Network, slightly loose |
| Hard | 92% | Network, close to its best move |
| Maximum | 98% | Network and search |

Maximum was measured over 492 games with 50,000 positions looked at per move,
which is less than it manages in 3 seconds: 476 wins, 12 draws and 4 losses.

**Can it be beaten?** Three times, a second bot was trained only to beat this
one, and the first two then joined its training. When the attackers search,
they also get a copy of the bot's network to predict its moves. The final bot
against the third attacker:

| Both sides look at | Attacker's score |
|--------------------|------------------|
| No positions ahead | 49.3% ± 0.1 (54,366 games) |
| 1,500 positions per move | 52.2% ± 0.8 (2,208 games) |
| 12,000 positions per move | 50.3% ± 1.0 (1,384 games) |

So with very little time to think it can still be beaten slightly more often
than not. With more time, this attacker found no advantage, though the test
could miss one of up to about 2 points. A different kind of attack may still
find one, and the bot has not been measured against strong human players.

## Quick start

You need Python 3 to serve the files; the engine is already built.

```bash
python3 -m http.server 8080 -d web
```

Open http://localhost:8080. You play red and move first.

To run the tests you also need `make`, a C++20 compiler and Node.js. This one
plays random games through the browser engine and checks every position against
the native one:

```bash
make && ./build/trace 30 9 | node tests/wasm.mjs
```

This one checks the rules against the original game's code, from a clone of
card-chess next to this repository:

```bash
./build/trace 300 | node tests/diff.mjs ../card-chess/Script
```

This one plays whole games in the real page and needs Playwright:

```bash
node tests/browser.cjs 3 max
```

## How it works

```
your move ─► bot.js ─► up to 4 workers ─► network ─► search ─► bot's move
                       (WebAssembly)      │           │
                                          │           └ plays likely deals forward
                                          └ rates moves, guesses hidden cards
```

One network rates the legal moves and guesses which hidden card is which. The
search then deals out the hidden cards many times according to those guesses,
plays each promising move forward and keeps the one that does best on average.
In its later rounds it also works out your reply, again only from what you can
see.

The rules follow the original code, including where it differs from the rules
text, so the bot plays the game as it really behaves.

| Directory | What |
|-----------|------|
| `web/` | The playable game: a copy of CardChess with the bot built in. |
| `engine/` | Rules, network, search, training and match programs in C++. |
| `model/` | The trained network at full precision. |
| `tests/` | Checks against the original rules, the browser engine and the page. |

### Training

Train a network by self-play; the arguments are the output folder and the time
in hours:

```bash
./build/train runs/new 4 epochs=1 batch=4096 lr=4e-3 lr_end=6e-5 ent_end=0.003 allq=0
```

Train an attacker that learns only to beat one fixed network. Start it from a
copy of that network, here in `runs/attacker`:

```bash
./build/train runs/attacker 1.25 foe=model past=1 foetemp=0.5 epochs=1 batch=4096 allq=0 lr=2e-3 lr_end=5e-5 ent=0.003 ent_end=0.001 lambda=0.95
```

Let it play the bot, with a copy of the bot to predict its moves:

```bash
./build/match runs/attacker,rival=model,evals=12000,reply=12,eta=0.015,temp=0 model,evals=12000,reply=12,eta=0.015,temp=0 200
```

Let two bots play each other, here the search against the original bot in 200
games:

```bash
./build/match model,evals=50000,reply=12,eta=0.015,temp=0 orig 200
```

Rebuild the browser version with [Emscripten](https://emscripten.org) installed:

```bash
make web
```

## License

[MIT](LICENSE), except for the parts that come from
[CardChess](https://github.com/bovizdb/card-chess), which keep its license,
[GPL-3.0](LICENSE-GPL):

- The game in `web/`, but not `Script/bot.js`, `Script/bot-worker.js` and
  `Engine/model.bin`, which are MIT. To add the bot, `index.html`, `style.css`
  and `createfields.js`, `move.js`, `promote.js` and `refresh.js` in `Script/`
  were changed in December 2026.
- `engine/game.h` and `engine/bots.h`, which bring the rules and the original
  bot to C++.
- `docs/images/demo.gif`, which shows the card images.

The playable game and the compiled programs contain some of these parts, so as
a whole they are under GPL-3.0.
