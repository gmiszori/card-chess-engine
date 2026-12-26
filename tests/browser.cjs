// Plays whole games in the real page as red (random moves) and checks that the bot always answers.
// Usage: node browser.cjs [games] [level]
const { chromium } = require("playwright");
const http = require("node:http"), fs = require("node:fs"), path = require("node:path");
const root = path.join(__dirname, "../web"), games = Number(process.argv[2] ?? 3), level = process.argv[3] ?? "max";
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".png": "image/png" };
const server = http.createServer((q, r) => {
    const f = path.join(root, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/\/$/, "/index.html"));
    if (!f.startsWith(root) || !fs.existsSync(f)) return r.writeHead(404).end();
    r.writeHead(200, { "content-type": types[path.extname(f)] ?? "application/octet-stream" }).end(fs.readFileSync(f));
}).listen(0, "127.0.0.1", async () => {
    const browser = await chromium.launch(), url = `http://127.0.0.1:${server.address().port}/`;
    const tally = {};
    for (let g = 0; g < games; g++) {
        const page = await browser.newPage(), errors = [];
        page.on("pageerror", e => errors.push(String(e)));
        page.on("console", m => { if (m.type() === "error" && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
        await page.addInitScript(level => {
            localStorage.setItem("bot", JSON.stringify({ level, seconds: 0.2 }));
            const real = window.setTimeout;
            window.setTimeout = (f, ms, ...a) => real(f, ms / 25, ...a); // faster animations
            // The game clears the selection when refresh() ends, so red must not click before that.
            window.busy = 0;
            document.addEventListener("DOMContentLoaded", () => {
                const refreshBoard = refresh;
                refresh = async () => { busy++; try { await refreshBoard(); } finally { busy--; } };
            });
        }, level);
        await page.goto(url, { waitUntil: "load" });
        let last = -1, since = Date.now(), turns = 0;
        for (;;) {
            const s = await page.evaluate(() => ({ turn, over: gameOverFlag, busy, promo: promotionFlag, text: document.getElementById("gameover").innerText, cap: capturedRed.length }));
            if (errors.length) throw new Error(`game ${g}: ${errors.join("; ")}`);
            if (s.over) { tally[s.text.split("\n")[0]] = (tally[s.text.split("\n")[0]] ?? 0) + 1; break; }
            if (s.turn !== last) { last = s.turn; since = Date.now(); turns++; }
            if (Date.now() - since > 15000) throw new Error(`game ${g}: stuck at turn ${s.turn} (${s.promo ? "promotion" : "move"})`);
            if (turns > 160) { tally.unfinished = (tally.unfinished ?? 0) + 1; break; }
            if (s.promo && s.turn % 2 === 1 && s.cap) await page.evaluate(() => { promoted = capturedRed[0]; document.body.click(); });
            else if (s.turn % 2 === 0 && !s.promo && !s.busy) await page.evaluate(async t => {
                if (selected[0] !== -1 || availableFields.length || window.moved === t) return;
                const own = [];
                for (let i = 0; i < 6; i++) for (let j = 0; j < 4; j++) if (board[i][j][0] === "r") own.push([i, j]);
                const [x, y] = own[Math.floor(Math.random() * own.length)];
                await select(x, y);
                const all = availableFields.filter(f => f[0] !== -1), f = all[Math.floor(Math.random() * all.length)];
                if (!f) { remove(); deselect(); return; }
                window.moved = t;
                await select(f[0], f[1]);
            }, s.turn);
            await page.waitForTimeout(20);
        }
        await page.close();
    }
    console.log(`OK: ${games} games on ${level}`, tally);
    await browser.close(); server.close();
});
process.on("unhandledRejection", e => { console.error(e.message ?? e); process.exit(1); });
