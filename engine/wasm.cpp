// C interface for the browser. One instance per worker, one game at a time.
// Hidden enemy cards hold placeholder identities that are corrected only when a card is revealed.
#include <emscripten.h>
#include "search.h"
using namespace cc;

static Net pol, crit;
static Search* se;
static State st;
static int me;
static int32_t io[512];
static double stats[MAX_MOVES * 3];
#define API extern "C" EMSCRIPTEN_KEEPALIVE

// Model file: per net 6 header ints, then for each 512-value block a float scale and int16 values.
// A scale of 0 stands for a block of zeros and has no values.
static const uint8_t* readNet(Net& n, const uint8_t* d) {
    int hd[6]; std::memcpy(hd, d, 24); d += 24;
    if (hd[0] != 0x43434e31) return nullptr;
    n.shape(hd[1], hd[2], hd[3], hd[4], hd[5]);
    for (size_t i = 0; i < n.p.size(); i += 512) {
        const size_t k = std::min<size_t>(512, n.p.size() - i);
        float sc; std::memcpy(&sc, d, 4); d += 4;
        if (!sc) { std::fill_n(&n.p[i], k, 0.f); continue; }
        for (size_t j = 0; j < k; j++, d += 2) { int16_t v; std::memcpy(&v, d, 2); n.p[i + j] = v * sc; }
    }
    return d;
}

API int32_t* cc_io() { return io; }
API double* cc_stats() { return stats; }
API uint8_t* cc_alloc(int n) { return (uint8_t*)malloc(n); }
API int cc_load(uint8_t* d, double seed) {
    const uint8_t* e = readNet(pol, d);
    if (e) e = readNet(crit, e);
    free(d);
    if (!e || pol.in != POLICY_IN || crit.in != CRITIC_IN) return 0;
    delete se;
    SearchParams p; p.batch = 96; p.reply = 12;
    se = new Search(pol, crit, p, uint64_t(seed * 4294967296.0));
    return 1;
}
API void cc_params(int depth, double eta) { se->prm.depth = depth; se->prm.eta = eta; }

// io[0..11]: ranks (0-12) of the bot's cards on its own 12 squares in absolute square order, io[12]: its swap card.
API void cc_new(int side) {
    me = side;
    const int op = side ^ 1;
    int8_t b[24], sl[2];
    int k = 0;
    for (int s = 0; s < 24; s++) {
        const bool mine = canon(side, s) >= 12;
        if (mine) { b[s] = side * 13 + io[k]; k++; }
    }
    k = 0;
    for (int s = 0; s < 24; s++) if (canon(op, s) >= 12) b[s] = canon(op, s) == 20 ? op * 13 + K : op * 13 + k++;
    sl[side] = side * 13 + io[12];
    sl[op] = op * 13 + 11;
    st.setup(b, sl[0], sl[1]);
}

// Tells the engine the true rank of the enemy card at a square (SLOT = swap card).
API void cc_reveal(int sq, int rank) {
    const int op = me ^ 1, c = sq == SLOT ? st.slot[op] : st.bd[sq];
    swapIdentity(st, c, op * 13 + rank);
}

static int typeOf(int from, int to) {
    if (to == SLOT) return SWAP;
    const int a = canon(st.side, from), b = canon(st.side, to), dr = a / 4 - b / 4, dc = b % 4 - a % 4;
    if (dr == 0) return dc < 0 ? L : R;
    if (dc) return dc < 0 ? DL : DR;
    const int foe = st.bd[to];
    if (State::rankOf(st.bd[from]) == Q && foe >= 0 && State::sideOf(foe) != st.side) return REVEAL;
    return dr == 1 ? F : JUMP;
}
// Plays a move by absolute squares. Returns 1 if a promotion choice is pending, 2 if the engine sees the game as over.
API int cc_play(int from, int to) {
    if (st.result) return 2;
    if (from == SLOT) std::swap(from, to);
    const int c = st.bd[from];
    int type = typeOf(from, to);
    if (st.side != me && !st.known(c)) {
        // Moves that only one rank can make, and a non-king arriving at the back row.
        int must = -1;
        if (type == JUMP) must = J;
        else if (type == F && st.bd[to] >= 0 && State::sideOf(st.bd[to]) == st.side) must = A;
        if (must >= 0) cc_reveal(from, must);
        else if (State::rankOf(c) == K && to < 24 && canon(st.side, to) < 4)
            for (int r = 0; r < 12; r++) if (!st.known((me ^ 1) * 13 + r)) { cc_reveal(from, r); break; }
        type = typeOf(from, to);
    }
    st.play(canon(st.side, from) * 8 + type);
    return st.result ? 2 : st.promo >= 0;
}
API void cc_promote(int rank) { if (st.promo >= 0) st.play(PROMO_BASE + rank); }

// Writes moves of the side to act to io as [from, to] pairs, or promotion ranks as [-1, rank].
static int list(const int16_t* m, int n) {
    for (int i = 0; i < n; i++) {
        io[2 * i] = m[i] >= PROMO_BASE ? -1 : canon(st.side, m[i] >> 3);
        io[2 * i + 1] = m[i] >= PROMO_BASE ? m[i] - PROMO_BASE : st.target(m[i]);
    }
    return n;
}
// All legal moves.
API int cc_legal() {
    int16_t m[MAX_MOVES];
    return list(m, st.legal(m));
}
// Starts a search. io gets the moves it considers, stats their priors. With `tactics` it takes a win that is
// in plain sight and leaves out moves that hand one over.
API int cc_begin(int tactics) {
    se->prm.tactics = tactics;
    se->begin(st);
    for (int i = 0; i < se->n; i++) stats[i] = se->prior[i];
    return list(se->act, se->n);
}
// Searches the move indices io[0..na-1] for `ms` milliseconds, with thoughtful opponent replies if `deep`. stats gets this round's (sum, count) pairs. Returns evals.
API double cc_round(int na, double ms, int deep) {
    int arms[MAX_MOVES];
    for (int i = 0; i < na; i++) arms[i] = io[i];
    se->restart();
    se->evals = 0;
    const double t = emscripten_get_now();
    do se->batch(arms, na, deep); while (emscripten_get_now() - t < ms);
    for (int i = 0; i < se->n; i++) { stats[2 * i] = se->sum[i]; stats[2 * i + 1] = se->cnt[i]; }
    return se->evals;
}
