// Replays games from tests/trace.cpp in the original JS game and compares every position.
// Usage: node diff.mjs <path to original Script dir> < trace
import fs from "node:fs";
import vm from "node:vm";
import readline from "node:readline";

const dir = process.argv[2];
const src = ["variables", "contain", "capture", "removemark", "availables", "move", "refresh", "promote"]
    .map(f => fs.readFileSync(`${dir}/${f}.js`, "utf8")).join("\n;\n");

const style = () => new Proxy({ removeProperty() {} }, { get: (t, k) => k in t ? t[k] : "0px", set: (t, k, v) => { t[k] = v; return true; } });
const elem = () => ({ style: style(), addEventListener() {}, appendChild() {} });
let result = null;
const ctx = {
    console,
    window: { innerWidth: 800, innerHeight: 800 },
    document: { getElementById: elem, createElement: elem, querySelectorAll: () => [], addEventListener: (_, f) => f() },
    Image: function () { return elem(); },
    setTimeout: f => { queueMicrotask(f); },
    slideAnimation: async () => {}, flipAnimation: async () => {}, selectAnimation: async () => {}, deselectAnimation: async () => {},
    gameOver: w => { result ??= w; },
};
vm.createContext(ctx);
// The game's automatic bot move after refresh() is cut off by making it throw.
vm.runInContext(src + `
;select = async () => {};
const G = {
  set(b, s0, s1) {
    board.length = 0; for (let i = 0; i < 6; i++) board.push(b.slice(i * 4, i * 4 + 4));
    swapCardRed = s0; swapCardBlue = s1; capturedRed = []; capturedBlue = []; lifeRed2 = lifeBlue2 = 1;
    visible = {}; gameOverFlag = false; turn = 0; selected = [-1, -1]; availableFields = [];
    ids.length = 0;
    for (const c of "rb") for (let i = 1; i < 14; i++) { const id = c + (i < 10 ? "0" : "") + i; ids.push(id); visible[id] = 0; images[id] = { style: { left: "0px", top: "0px" }, addEventListener() {} }; }
    for (let i = -1; i < 6; i++) for (let j = 0; j < 4; j++) positions[i + "," + j] = { x: 0, y: 0 };
    positions["red-deck"] = positions["blue-deck"] = { x: 0, y: 0 };
  },
  setTurn(t) { turn = t; },
  avail(x, y) { selected = [x, y]; const real = turn; availables(x, y); return availableFields.map(f => f.slice()); },
  get() { return { board: board.flat(), s: [swapCardRed, swapCardBlue], life: [lifeRed2, lifeBlue2], visible, cap: [...capturedRed, ...capturedBlue] }; },
  flip(a) { visible[a] = 1; },
  at(x, y) { return board[x][y]; },
  setPromoted(p) { waitForClick = async () => { promoted = p; }; },
  move, over() { gameOverFlag = true; },
  // refresh() with the bot's own turn removed
  noBot() { const real = getCoords; getCoords = () => { throw "stop"; }; },
};
G.noBot();
globalThis.G = G;`, ctx);
const G = ctx.G;
process.on("unhandledRejection", e => { if (e !== "stop") { console.error("JS error", e); process.exit(1); } });

const name = c => c < 0 ? "000" : (c < 13 ? "r" : "b") + String(c % 13 + 1).padStart(2, "0");
const id = n => n === "000" ? -1 : (n[0] === "b" ? 13 : 0) + Number(n.slice(1)) - 1;
const xy = (sq, side) => sq === 24 ? [-1, side] : [sq >> 2, sq & 3];
const fail = (msg, a, b) => { console.error(`game ${games}, turn ${turn}: ${msg}\n expected ${a}\n original ${b}`); process.exit(1); };
let games = 0, turn = 0, checked = 0, pending = null, promos = 0, fresh = false;
const results = {};

async function flush() {
    if (!pending) return;
    const { from, to, promo } = pending; pending = null;
    const side = turn % 2, [x1, y1] = xy(from, side), [x2, y2] = xy(to, side);
    result = null;
    G.setTurn(turn);
    G.setPromoted(promo === undefined ? null : name(promo));
    if (x2 >= 0) { // select() turns both cards over before an attack
        const a = G.at(x1, y1), b = G.at(x2, y2);
        if (b !== "000" && a[0] !== b[0]) { G.flip(a); G.flip(b); }
    }
    try { await G.move(x1, y1, x2, y2); } catch (e) { if (e !== "stop") throw e; }
    await new Promise(r => setImmediate(r));
    turn++;
}

for await (const line of readline.createInterface({ input: process.stdin })) {
    const [k, ...f] = line.split(" ");
    if (k === "G") { games++; turn = 0; fresh = true; }
    else if (k === "S") {
        const p = f.join(" ").split("|").map(s => s.trim().split(" ").filter(Boolean).map(Number));
        if (fresh) { G.set(p[0].map(name), name(p[1][0]), name(p[1][1])); fresh = false; continue; }
        await flush();
        if (result) fail("original ended the game", "ongoing", result);
        const g = G.get();
        const want = JSON.stringify([p[0], p[1], p[2], p[3], p[4]]);
        const vis = Array.from({ length: 26 }, (_, c) => g.visible[name(c)]);
        const got = JSON.stringify([g.board.map(id), g.s.map(id), g.life, vis, g.cap.map(id).sort((a, b) => a - b)]);
        if (want !== got) fail("position differs", want, got);
        checked++;
    } else if (k === "L") {
        G.setTurn(turn);
        const side = turn % 2, b = G.get().board, got = new Set();
        b.forEach((c, s) => { if (c !== "000" && (c[0] === "b") === (side === 1)) for (const [x, y] of G.avail(s >> 2, s & 3)) got.add(`${s},${x < 0 ? 24 : x * 4 + y}`); });
        // Choosing the swap card first offers the same swaps the other way round.
        const viaSlot = G.avail(-1, side).map(([x, y]) => `${x * 4 + y},24`).sort().join(" ");
        const swaps = f.filter(m => m.endsWith(",24")).sort().join(" ");
        if (viaSlot !== swaps) fail("swap-card moves differ", swaps, viaSlot);
        const want = f.slice().sort().join(" "), have = [...got].sort().join(" ");
        if (want !== have) fail("legal moves differ", want, have);
    } else if (k === "M") pending = { from: +f[0], to: +f[1] };
    else if (k === "P") { pending.promo = +f[0]; promos++; }
    else if (k === "R") {
        await flush();
        const want = [, "red", "blue", "draw"][+f[0]];
        if (result !== want) fail("result differs", want, result);
        results[want] = (results[want] ?? 0) + 1;
    }
}
console.log(`OK: ${games} games, ${checked} positions, ${promos} promotions with a choice, results ${JSON.stringify(results)}`);
