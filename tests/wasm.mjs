// Feeds random games (tests/trace.cpp) to the browser engine with public information only
// and checks that its view of the game never drifts. Usage: node wasm.mjs < trace
import { createRequire } from "node:module";
import fs from "node:fs";
import readline from "node:readline";

const dir = new URL("../web/Engine/", import.meta.url).pathname;
const model = fs.readFileSync(dir + "model.bin");
const engines = [];
for (const side of [0, 1]) {
    const M = await createRequire(import.meta.url)(dir + "engine.js")();
    const p = M._cc_alloc(model.length);
    M.HEAPU8.set(model, p);
    if (!M._cc_load(p, 0.5)) throw new Error("model does not load");
    engines.push({ side, M });
}
const sideOf = c => c >= 13 ? 1 : 0;
let turn = 0, fresh = false, prev, move = null, promo, games = 0, checked = 0, searches = 0, over = false;
const legal = ({ M }) => {
    const n = M._cc_legal(), io = M._cc_io() >> 2;
    return Array.from({ length: n }, (_, i) => `${M.HEAP32[io + 2 * i]},${M.HEAP32[io + 2 * i + 1]}`).sort().join(" ");
};
function apply() {
    const [from, to] = move, a = prev.board[from], b = to === 24 ? -1 : prev.board[to];
    for (const { side, M } of engines) {
        if (b >= 0 && sideOf(a) !== sideOf(b)) M._cc_reveal(sideOf(a) === side ? to : from, (sideOf(a) === side ? b : a) % 13);
        // Name the swap card first in every other game: the page allows both orders.
        const pending = games % 2 && to === 24 ? M._cc_play(24, from) : M._cc_play(from, to);
        if ((pending === 1) !== (promo !== undefined)) throw new Error(`game ${games} turn ${turn}: promotion mismatch`);
        if (promo !== undefined) {
            if (sideOf(a) !== side) M._cc_reveal(to, a % 13);
            M._cc_promote(promo % 13);
        }
    }
    move = null; promo = undefined; turn++;
}
for await (const line of readline.createInterface({ input: process.stdin })) {
    const [k, ...f] = line.split(" ");
    if (k === "G") { fresh = true; turn = 0; games++; move = null; }
    else if (k === "S") {
        const p = f.join(" ").split("|").map(s => s.trim().split(" ").filter(Boolean).map(Number));
        if (fresh) for (const { side, M } of engines) {
            M.HEAP32.set([...p[0].filter(c => sideOf(c) === side), p[1][side]].map(c => c % 13), M._cc_io() >> 2);
            M._cc_new(side);
        } else apply();
        fresh = false;
        prev = { board: p[0] };
    } else if (k === "L") {
        const e = engines[turn % 2], want = f.slice().sort().join(" "), got = legal(e);
        if (want !== got) { console.error(`game ${games} turn ${turn}\n want ${want}\n got  ${got}`); process.exit(1); }
        checked++;
        if (checked % 40 === 0) { // the search must survive any position
            const n = e.M._cc_begin(1), io = e.M._cc_io() >> 2, all = new Set(want.split(" "));
            for (let i = 0; i < n; i++) if (!all.has(`${e.M.HEAP32[io + 2 * i]},${e.M.HEAP32[io + 2 * i + 1]}`)) throw new Error("the search lists an illegal move");
            e.M.HEAP32.set([...Array(n).keys()], e.M._cc_io() >> 2);
            const deep = searches % 2;
            e.M._cc_round(n, 0, deep);
            const s = e.M._cc_stats() >> 3;
            for (let i = 0; i < n; i++) if (!(Math.abs(e.M.HEAPF64[s + 2 * i]) <= e.M.HEAPF64[s + 2 * i + 1] + 1e-6)) throw new Error("bad search value");
            searches++;
        }
    } else if (k === "M") move = f.map(Number);
    else if (k === "P") promo = +f[0];
    else if (k === "R") { try { apply(); } catch (e) { if (!/promotion/.test(e.message)) throw e; } }
}
console.log(`OK: ${games} games, ${checked} positions, ${searches} searches`);
