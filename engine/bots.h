// SPDX-License-Identifier: GPL-3.0-only (based on CardChess, see LICENSE-GPL in the top folder)
// Reference opponents: random mover and a port of the original game's bot (playable for either side).
#pragma once
#include "game.h"

namespace cc {

inline int randomBot(const State& s, Rng& rng) {
    int16_t m[MAX_MOVES];
    return m[rng.below(s.legal(m))];
}

inline int originalBot(const State& s, Rng& rng) {
    int16_t m[MAX_MOVES];
    const int n = s.legal(m), me = s.side, op = me ^ 1;
    if (s.promo >= 0) return m[n - 1];
    auto has = [&](int a) { for (int i = 0; i < n; i++) if (m[i] == a) return true; return false; };
    // Rank of a visible enemy card at a canonical offset, or -1.
    auto foe = [&](int sq, int dr, int dc) {
        const int r = sq / 4 - dr, c = sq % 4 + dc;
        if (r < 0 || c < 0 || c > 3) return -1;
        const int q = s.bd[canon(me, r * 4 + c)];
        return q >= 0 && State::sideOf(q) == op && s.vis[q] ? State::rankOf(q) : -1;
    };
    auto big = [](int r) { return r >= TEN && r <= Q; };
    auto sq = [&](int rank) { const int p = s.pos[me * 13 + rank]; return p < 24 ? canon(me, p) : -1; };
    int k = sq(K), a = -1;
    if (big(foe(k, 1, -1))) a = k * 8 + DL;
    else if (big(foe(k, 1, 0))) a = k * 8 + F;
    else if (big(foe(k, 1, 1))) a = k * 8 + DR;
    if (a < 0 && (k = sq(Q)) >= 0) a = foe(k, 1, -1) == K ? k * 8 + DL : foe(k, 1, 1) == K ? k * 8 + DR : -1;
    if (a < 0 && (k = sq(J)) >= 0) a = foe(k, 1, 0) == K ? k * 8 + F : foe(k, 2, 0) == K ? k * 8 + JUMP : -1;
    if (a < 0 && (k = sq(TEN)) >= 0) a = foe(k, 1, -1) == K ? k * 8 + DL : foe(k, 1, 0) == K ? k * 8 + F : -1;
    if (a >= 0 && has(a)) return a;
    for (int tries = 0; tries < 20000; tries++) {
        const int c = me * 13 + rng.below(13), p = s.pos[c];
        if (p > SLOT) continue;
        if (p == SLOT) {  // picks the swap card, then any of its own squares
            int sw[12], cnt = 0;
            for (int i = 0; i < n; i++) if ((m[i] & 7) == SWAP) sw[cnt++] = m[i];
            if (cnt && rng.uniform() < 0.8f) return sw[rng.below(cnt)];
            continue;
        }
        const int cs = canon(me, p), f = cs >= 4 ? s.bd[canon(me, cs - 4)] : -1;
        if (rng.uniform() >= (f < 0 || State::sideOf(f) == op ? 0.8f : 0.02f)) continue;
        int own[8], cnt = 0;
        for (int i = 0; i < n; i++) if (m[i] >> 3 == cs) own[cnt++] = m[i];
        if (!cnt) continue;
        for (int j = 0; j < 500; j++) {
            const int x = own[rng.below(cnt)], t = s.target(x);
            if (t < 24) {
                const int q = s.bd[t];
                if (q >= 0 && State::sideOf(q) == op && s.vis[q] && State::rankOf(q) > State::rankOf(c)) continue;
            }
            const int y = x & 7;
            const bool forward = y != SWAP && y != L && y != R;
            if (rng.uniform() < (forward ? 0.8f : 0.02f)) return x;
        }
    }
    return m[rng.below(n)];
}

}  // namespace cc
