// SPDX-License-Identifier: GPL-3.0-only (based on CardChess, see LICENSE-GPL in the top folder)
// CardChess rules, written to match the behaviour of the original JS game exactly (quirks included),
// plus tracking of what is publicly known about every card.
#pragma once
#include <cstdint>
#include <cstring>
#include <utility>

namespace cc {

// Card id = side*13 + (rank-1). side 0 = red (moves first, bottom rows), 1 = blue.
// Squares are row*4+col with row 0 = blue's back row.
enum { RED = 0, BLUE = 1 };
enum { A = 0, SHIELD = 1, TEN = 9, J = 10, Q = 11, K = 12 };  // rank index
enum { SLOT = 24, CAPTURED = 25, GONE = 26 };                 // values of State::pos besides squares
enum { ONGOING = 0, RED_WINS = 1, BLUE_WINS = 2, DRAW = 3 };

// Actions are canonical: seen from the mover's side, own back row = row 5, columns unchanged.
enum { F = 0, DL = 1, DR = 2, L = 3, R = 4, JUMP = 5, SWAP = 6, REVEAL = 7 };
constexpr int PROMO_BASE = 24 * 8;
constexpr int NUM_ACTIONS = PROMO_BASE + 12;
constexpr int MAX_MOVES = 80;

constexpr uint16_t ALL_RANKS = 0x1fff;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return uint32_t(((next() >> 32) * n) >> 32); }
    float uniform() { return float(next() >> 40) * (1.0f / 16777216.0f); }
};

inline int canon(int side, int sq) { return side == RED ? sq : (5 - sq / 4) * 4 + sq % 4; }

struct State {
    int8_t bd[24];       // card id or -1
    int8_t pos[26];      // square, SLOT, CAPTURED or GONE
    uint8_t vis[26];     // the game's own `visible` flag (matters for the queen's reveal)
    uint16_t cand[26];   // ranks the opponent can logically still assume; a single bit = known
    uint8_t moves[26];   // how often the card moved (capped)
    int16_t last[26];    // ply of the card's last move, -100 if never
    uint8_t fromSlot[26];// card entered the board from the swap slot
    uint8_t life[2];     // shield lives
    int8_t slot[2];      // card in the swap slot
    int8_t promo;        // square with a pending promotion choice, or -1
    uint8_t side;        // side to act
    uint8_t result;
    int16_t ply;

    static int sideOf(int c) { return c >= 13; }
    static int rankOf(int c) { return c >= 13 ? c - 13 : c; }
    bool known(int c) const { return (cand[c] & (cand[c] - 1)) == 0; }

    void setup(const int8_t board[24], int8_t slotRed, int8_t slotBlue) {
        std::memset(this, 0, sizeof *this);
        promo = -1;
        life[0] = life[1] = 1;
        for (int c = 0; c < 26; c++) last[c] = -100;
        for (int s = 0; s < 24; s++) {
            bd[s] = board[s];
            pos[bd[s]] = s;
            bool backRow = canon(sideOf(bd[s]), s) >= 20;
            cand[bd[s]] = backRow ? ALL_RANKS : ALL_RANKS & ~(1 << K);
        }
        slot[0] = slotRed; slot[1] = slotBlue;
        for (int i = 0; i < 2; i++) { pos[slot[i]] = SLOT; cand[slot[i]] = ALL_RANKS & ~(1 << K); }
    }

    void random(Rng& rng) {
        int8_t b[24], sl[2];
        for (int side = 0; side < 2; side++) {
            int8_t c[12];
            for (int i = 0; i < 12; i++) c[i] = side * 13 + i;
            for (int i = 11; i > 0; i--) std::swap(c[i], c[rng.below(i + 1)]);
            sl[side] = c[11];
            int king = 20 + rng.below(4), k = 0;
            for (int s = 12; s < 24; s++) b[canon(side, s)] = s == king ? side * 13 + K : c[k++];
        }
        setup(b, sl[0], sl[1]);
    }

    int at(int r, int c) const { return bd[r * 4 + c]; }

    // Fills canonical actions, returns their number.
    int legal(int16_t* out) const {
        int n = 0;
        if (result) return 0;
        const int me = side;
        if (promo >= 0) {
            for (int r = 0; r < 12; r++) if (pos[me * 13 + r] == CAPTURED) out[n++] = PROMO_BASE + r;
            return n;
        }
        const int d = me == RED ? -1 : 1;
        for (int c = me * 13; c < me * 13 + 13; c++) {
            const int s = pos[c];
            if (s >= 24) continue;
            const int r = s / 4, y = s % 4, rank = c - me * 13;
            const int16_t base = canon(me, s) * 8;
            auto own = [&](int q) { return q >= 0 && sideOf(q) == me; };
            auto foe = [&](int q) { return q >= 0 && sideOf(q) != me; };
            if (rank != K) out[n++] = base + SWAP;
            const int nr = r + d;
            const bool in1 = nr >= 0 && nr < 6;
            if (rank == A) {
                // The original treats the two aces differently.
                if (me == RED) {
                    if (in1 && at(nr, y) < 0) out[n++] = base + F;
                    if (y > 0 && !foe(at(r, y - 1))) out[n++] = base + L;
                } else {
                    if (in1 && !foe(at(nr, y))) out[n++] = base + F;
                    if (y > 0 && own(at(r, y - 1))) out[n++] = base + L;
                }
                if (y < 3 && !foe(at(r, y + 1))) out[n++] = base + R;
                continue;
            }
            if (y > 0 && !foe(at(r, y - 1))) out[n++] = base + L;
            if (y < 3 && !foe(at(r, y + 1))) out[n++] = base + R;
            if (!in1) continue;
            const int f = at(nr, y);
            if (rank == J) {
                if (!own(f)) out[n++] = base + F;
                const int r2 = r + 2 * d;
                if (r2 >= 0 && r2 < 6 && !own(at(r2, y)) && f >= 0) out[n++] = base + JUMP;
                continue;
            }
            if (y > 0 && foe(at(nr, y - 1))) out[n++] = base + DL;
            if (y < 3 && foe(at(nr, y + 1))) out[n++] = base + DR;
            if (rank == Q) {
                if (f < 0) out[n++] = base + F;
                for (int q = nr; q >= 0 && q < 6; q += d)
                    if (foe(at(q, y)) && !vis[at(q, y)]) { out[n++] = base + REVEAL; break; }
            } else if (!own(f)) out[n++] = base + F;
        }
        return n;
    }

    // Absolute target square of a board action (SLOT for swaps).
    int target(int a) const {
        const int me = side, d = me == RED ? -4 : 4, s = canon(me, a >> 3);
        switch (a & 7) {
            case F: return s + d;
            case DL: return s + d - 1;
            case DR: return s + d + 1;
            case L: return s - 1;
            case R: return s + 1;
            case JUMP: return s + 2 * d;
            case REVEAL:
                for (int q = s + d; q >= 0 && q < 24; q += d)
                    if (bd[q] >= 0 && sideOf(bd[q]) != me && !vis[bd[q]]) return q;
        }
        return SLOT;
    }

    void show(int c) { vis[c] = 1; cand[c] = 1 << rankOf(c); }
    void put(int c, int s) { bd[s] = c; pos[c] = s; }
    void touch(int c) { if (moves[c] < 3) moves[c]++; last[c] = ply; }
    void capture(int c) {
        bd[pos[c]] = -1;
        pos[c] = CAPTURED;
        // The pile is face up. The original only sets `visible` for blue cards here.
        cand[c] = 1 << rankOf(c);
        if (sideOf(c) == BLUE) vis[c] = 1;
        fromSlot[c] = 0;
    }
    void endTurn() { side ^= 1; ply++; }

    void play(int a) {
        const int me = side;
        if (a >= PROMO_BASE) { promote(me * 13 + a - PROMO_BASE); return; }
        const int s = canon(me, a >> 3), t = target(a), c = bd[s];
        const int type = a & 7;
        if (type == SWAP) {
            const int in = slot[me];
            put(in, s); slot[me] = c; pos[c] = SLOT;
            cand[c] &= ~(1 << K);
            fromSlot[in] = 1; fromSlot[c] = 0;
            touch(in); touch(c);
            endTurn();
            return;
        }
        const int o = bd[t];
        if (type == JUMP) cand[c] = 1 << J;
        if (o < 0) {
            if (me == BLUE && type == L) cand[c] &= ~(1 << A);
            bd[s] = -1; put(c, t); touch(c);
        } else if (sideOf(o) == me) {
            if (type == F) cand[c] = 1 << A;  // only blue's ace can swap forwards
            put(c, t); put(o, s); touch(c); touch(o);
        } else {
            show(c); show(o); touch(c);
            const int rc = rankOf(c), ro = rankOf(o);
            if (type == REVEAL) {
            } else if (ro == A) {
                if (rc == K) { result = me == RED ? BLUE_WINS : RED_WINS; return; }
                capture(c); capture(o);
            } else if (ro == SHIELD) {
                if (life[me ^ 1] && rc != SHIELD) life[me ^ 1] = 0;
                else { capture(o); bd[s] = -1; put(c, t); }
            } else if (ro == K) {
                if (rc == K) { result = DRAW; return; }
                if (rc >= TEN) { result = me == RED ? RED_WINS : BLUE_WINS; return; }
                capture(c);
            } else if (rc == ro) { capture(c); capture(o); }
            else if (rc > ro) { capture(o); bd[s] = -1; put(c, t); }
            else capture(c);
        }
        const int p = pos[c];
        if (p < 24 && canon(me, p) < 4) {
            if (rankOf(c) == K) { result = me == RED ? RED_WINS : BLUE_WINS; return; }
            for (int r = 0; r < 12; r++) if (pos[me * 13 + r] == CAPTURED) { promo = p; return; }
            promo = p;
            cand[c] &= ~(1 << K);  // the game goes on, so it cannot be the king
            promote(c);
            return;
        }
        endTurn();
    }

    void promote(int chosen) {
        const int me = side, p = promo, c = bd[p], y = p % 4;
        int spot = -1;
        for (int r = 5; r >= 0 && spot < 0; r--) {
            const int q = canon(me, r * 4 + y);
            if (bd[q] < 0) spot = q;
        }
        if (chosen != c) capture(c); else { bd[p] = -1; pos[c] = GONE; }  // vanishes if the column is full
        if (spot >= 0) { put(chosen, spot); touch(chosen); }
        promo = -1;
        endTurn();
    }

    // Result for a side: +1, 0, -1
    int score(int s) const {
        if (result == RED_WINS) return s == RED ? 1 : -1;
        if (result == BLUE_WINS) return s == BLUE ? 1 : -1;
        return 0;
    }
};

}  // namespace cc
