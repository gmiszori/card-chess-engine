// Moves worth considering: takes a certain win at once and skips moves that hand the opponent one.
// Uses only what the player to act can see, so it never gives away a hidden card.
#pragma once
#include "game.h"

namespace cc {

// Whether a rank can attack straight ahead (t = 0), diagonally (1, 2) or by jumping (3).
inline bool attacks(int rank, int t) {
    return rank == A ? false : rank == J ? t == 0 || t == 3 : rank == Q ? t == 1 || t == 2 : t < 3;
}

// A king standing one row before the goal of `side` that both players know to be able to walk or capture its way in.
inline bool kingWalksIn(const State& s, int side) {
    const int k = side * 13 + K, q = s.pos[k] < 24 ? canon(side, s.pos[k]) : 0;
    if (q / 4 != 1) return false;
    for (int dc = -1; dc <= 1; dc++) {
        const int c = q % 4 + dc;
        if (c < 0 || c > 3) continue;
        const int o = s.bd[canon(side, c)];
        if (o < 0) { if (!dc) return true; continue; }
        if (State::sideOf(o) == side || !s.known(o)) continue;
        const int r = State::rankOf(o);
        if (r != A && r != K && !(r == SHIELD && s.life[side ^ 1])) return true;
    }
    return false;
}

// Whether the opponent of `me`, about to move, has a win that `me` can see coming.
inline bool losesAtOnce(const State& s, int me) {
    const int op = me ^ 1, k = me * 13 + K;
    if (s.known(op * 13 + K) && kingWalksIn(s, op)) return true;
    if (!s.known(k) || s.pos[k] >= 24) return false;
    const int q = canon(me, s.pos[k]), r = q / 4, y = q % 4;
    static constexpr int UP[4] = {1, 1, 1, 2}, DC[4] = {0, -1, 1, 0};
    for (int t = 0; t < 4; t++) {
        const int a = r - UP[t], b = y + DC[t];
        if (a < 0 || b < 0 || b > 3) continue;
        const int e = s.bd[canon(me, a * 4 + b)];
        if (e < 0 || State::sideOf(e) == me || !s.known(e)) continue;
        const int rank = State::rankOf(e);
        if (rank < TEN || rank == K || !attacks(rank, t)) continue;
        if (t == 3 && s.bd[canon(me, (r - 1) * 4 + y)] < 0) continue;
        return true;
    }
    return false;
}

// Like State::legal, but only the sensible moves. Never empty if there is a legal move.
inline int sensible(const State& s, int16_t* out) {
    const int n = s.legal(out), me = s.side;
    if (n < 2 || s.promo >= 0) return n;
    bool keep[MAX_MOVES];
    int kept = 0;
    const bool near = s.pos[me * 13 + K] < 24 && canon(me, s.pos[me * 13 + K]) / 4 == 1;
    for (int i = 0; i < n; i++) {
        const int t = s.target(out[i]), c = s.bd[canon(me, out[i] >> 3)], rank = State::rankOf(c);
        const int o = t < 24 ? s.bd[t] : -1;
        const bool hit = o >= 0 && State::sideOf(o) != me;
        keep[i] = true;
        if (hit && !s.known(o)) { kept++; continue; }  // the outcome is not known
        if ((hit && rank >= TEN && (out[i] & 7) != REVEAL && State::rankOf(o) == K) || (near && rank == K && canon(me, t) < 4 && t < 24)) {
            State y = s;
            y.play(out[i]);
            if (y.score(me) > 0) { out[0] = out[i]; return 1; }
        }
        State y = s;
        y.play(out[i]);
        keep[i] = y.score(me) >= 0 && (y.result || y.side == me || !losesAtOnce(y, me));
        kept += keep[i];
    }
    if (!kept || kept == n) return n;
    int k = 0;
    for (int i = 0; i < n; i++) if (keep[i]) out[k++] = out[i];
    return k;
}

}  // namespace cc
