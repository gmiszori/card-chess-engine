// SPDX-License-Identifier: MIT (see LICENSE in the top folder)
// Bot front end: keeps the engine informed of what blue can legitimately see and asks it for moves.
// Levels with a temperature play straight from the network; a higher one plays more loosely. Maximum searches.
// Without `tactics` a level may miss a win that is in plain sight, or hand one over.
const BOT_LEVELS = {
    beginner: { name: "Beginner", temperature: 15 },
    easy: { name: "Easy", temperature: 5 },
    medium: { name: "Medium", temperature: 4, tactics: true },
    hard: { name: "Hard", temperature: 0.5, tactics: true },
    max: { name: "Maximum", tactics: true },
};
const ETA = 0.015; // same meaning as SearchParams::eta in engine/search.h
// Search rounds: how many moves stay in, share of the time, and whether the opponent's reply is thought through.
const ROUNDS = [
    { width: Infinity, share: 0.1, deep: 0 },
    { width: 12, share: 0.1, deep: 0 },
    { width: 6, share: 0.4, deep: 1 },
    { width: 3, share: 0.4, deep: 1 },
];

const Bot = (() => {
    let level = "max", seconds = 3;
    try {
        const s = JSON.parse(localStorage.getItem("bot") ?? "{}");
        if (BOT_LEVELS[s.level]) level = s.level;
        if (s.seconds > 0) seconds = s.seconds;
    } catch {}
    const count = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    const workers = Array.from({ length: count }, () => new Worker("Script/bot-worker.js"));
    const waiting = new Map();
    let nextId = 0;
    workers.forEach(w => {
        w.onmessage = ({ data }) => {
            const p = waiting.get(data.id);
            waiting.delete(data.id);
            data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
        };
    });
    const ask = (w, msg) => new Promise((resolve, reject) => {
        const id = nextId++;
        waiting.set(id, { resolve, reject });
        w.postMessage({ ...msg, id });
    });
    const all = msg => Promise.all(workers.map(w => ask(w, msg)));
    const tell = msg => { all(msg).catch(e => console.error("Bot:", e)); };
    const square = (x, y) => x == -1 ? 24 : x * 4 + y;
    const rank = card => Number(card.slice(1)) - 1;

    function pick(weights) {
        let u = Math.random() * weights.reduce((a, b) => a + b, 0);
        for (let i = 0; i < weights.length; i++) if ((u -= weights[i]) < 0) return i;
        return weights.length - 1;
    }

    // Returns [from, to] squares, or [-1, rank] for a promotion.
    async function think() {
        const { temperature, tactics } = BOT_LEVELS[level];
        const { moves, priors } = (await all({ type: "begin", tactics: tactics ? 1 : 0 }))[0];
        if (moves.length == 1) return moves[0];
        if (temperature) return moves[pick(priors.map(p => Math.pow(p, 1 / temperature)))];
        let sum = moves.map(() => 0), n = moves.map(() => 0), wasDeep = 0;
        const score = i => (n[i] ? sum[i] / n[i] : -2) / ETA + Math.log(priors[i] + 1e-6);
        let arms = moves.map((_, i) => i), evals = 0;
        for (const { width, share, deep } of ROUNDS) {
            arms = arms.sort((a, b) => score(b) - score(a)).slice(0, width);
            if (deep != wasDeep) { sum = sum.map(() => 0); n = n.map(() => 0); wasDeep = deep; } // the two kinds of value don't mix
            for (const r of await all({ type: "round", arms, deep, ms: seconds * share * 1000 })) {
                evals += r.evals;
                r.stats.forEach(([s, c], k) => { sum[arms[k]] += s; n[arms[k]] += c; });
            }
        }
        arms.sort((a, b) => score(b) - score(a));
        Bot.last = { evals, value: sum[arms[0]] / n[arms[0]] };
        return moves[arms[0]];
    }

    return {
        last: null,
        // Only blue's own cards are handed over.
        newGame() {
            tell({ type: "newGame", side: 1, cards: [...board[0], ...board[1], ...board[2], swapCardBlue].map(rank) });
        },
        // Called before a move is carried out; red's card is named only if the move turns it face up.
        moved(x1, y1, x2, y2, first, second) {
            if (second != "000" && first[0] != second[0]) {
                if (first[0] == 'r') tell({ type: "reveal", square: square(x1, y1), rank: rank(first) });
                else tell({ type: "reveal", square: square(x2, y2), rank: rank(second) });
            }
            tell({ type: "play", from: square(x1, y1), to: square(x2, y2) });
        },
        // Called when a card is exchanged for a captured one; the arriving card goes face up on the pile.
        promoted(x, y, arriving, chosen) {
            if (arriving == chosen) return;
            if (arriving[0] == 'r') tell({ type: "reveal", square: square(x, y), rank: rank(arriving) });
            tell({ type: "promote", rank: rank(chosen) });
        },
        async chooseMove() {
            return (await think()).map(s => s == 24 ? [-1, 1] : [Math.floor(s / 4), s % 4]);
        },
        async choosePromotion() {
            return "b" + String((await think())[1] + 1).padStart(2, "0");
        },
        settings: () => ({ level, seconds }),
        configure(l, s) {
            if (BOT_LEVELS[l]) level = l;
            if (s >= 0.1 && s <= 60) seconds = s;
            try { localStorage.setItem("bot", JSON.stringify({ level, seconds })); } catch {}
        },
    };
})();

(() => {
    const select = document.getElementById("bot-level"), time = document.getElementById("bot-seconds");
    for (const [key, l] of Object.entries(BOT_LEVELS)) select.add(new Option(l.name, key));
    const show = () => {
        const s = Bot.settings();
        select.value = s.level;
        time.value = s.seconds;
        time.parentElement.style.visibility = BOT_LEVELS[s.level].temperature ? "hidden" : "visible";
    };
    const apply = () => { Bot.configure(select.value, Number(time.value)); show(); };
    select.addEventListener("change", apply);
    time.addEventListener("change", apply);
    show();
})();
