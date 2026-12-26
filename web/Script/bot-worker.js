// SPDX-License-Identifier: MIT (see LICENSE in the top folder)
// Runs one copy of the engine. Messages are handled strictly in order.
importScripts("../Engine/engine.js");
let M;
const ready = (async () => {
    M = await createEngine({ locateFile: f => new URL("../Engine/" + f, self.location.href).href });
    const model = new Uint8Array(await (await fetch("../Engine/model.bin")).arrayBuffer());
    const p = M._cc_alloc(model.length);
    M.HEAPU8.set(model, p);
    if (!M._cc_load(p, Math.random())) throw new Error("model.bin does not match the engine");
})();

const handlers = {
    load() {},
    newGame({ side, cards }) { M.HEAP32.set(cards, M._cc_io() >> 2); M._cc_new(side); },
    reveal({ square, rank }) { M._cc_reveal(square, rank); },
    play({ from, to }) { return M._cc_play(from, to); },
    promote({ rank }) { M._cc_promote(rank); },
    begin({ tactics }) {
        const n = M._cc_begin(tactics), io = M._cc_io() >> 2, moves = [];
        for (let i = 0; i < n; i++) moves.push([M.HEAP32[io + 2 * i], M.HEAP32[io + 2 * i + 1]]);
        const s = M._cc_stats() >> 3;
        return { moves, priors: Array.from(M.HEAPF64.subarray(s, s + n)) };
    },
    round({ arms, ms, deep }) {
        M.HEAP32.set(arms, M._cc_io() >> 2);
        const evals = M._cc_round(arms.length, ms, deep), s = M._cc_stats() >> 3;
        return { evals, stats: arms.map(a => [M.HEAPF64[s + 2 * a], M.HEAPF64[s + 2 * a + 1]]) };
    },
};
let queue = ready;
onmessage = ({ data }) => {
    queue = queue.then(() => handlers[data.type](data))
        .then(result => postMessage({ id: data.id, result }), e => postMessage({ id: data.id, error: String(e) }));
};
