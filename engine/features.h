// Sparse binary inputs. The policy net sees only what the player to act may know;
// the critic additionally gets the opponent's hidden ranks (used in training and inside sampled worlds).
#pragma once
#include <algorithm>
#include "tactics.h"

namespace cc {

constexpr int NLOC = 26;                       // 24 canonical squares, own slot, opponent slot
constexpr int PER_LOC = 26 + 13 + 1 + 9;       // own rank x known, foe known rank, foe hidden, public traits
constexpr int GLOBALS = 13 * 5 + 10;
constexpr int BASE_IN = NLOC * PER_LOC + GLOBALS;
// Relations between cards. Outcomes of an attack, seen by the attacker:
enum { WIN_GAME, TAKE, TRADE, BOUNCE, DIE, DRAW_GAME, LOSE_GAME, OUTCOMES };
constexpr int CLS = OUTCOMES + 13;             // known outcome, or the player's own rank if the enemy card is hidden
constexpr int REL_PUBLIC = 24 * 4 * CLS * 2 + 24 * 6 * 6;
constexpr int REL_TRUE = 24 * 4 * OUTCOMES * 2 + 24 * 6 * 6;
constexpr int POLICY_IN = BASE_IN + REL_PUBLIC;
constexpr int CRITIC_IN = BASE_IN + 25 * 13 + REL_TRUE;
constexpr int MAX_FEATS = 420;
constexpr int BELIEF_OUT = 25 * 13;            // rank logits for hidden cards on 24 squares + opponent slot
constexpr int POLICY_OUT = NUM_ACTIONS + BELIEF_OUT;

// Where card c is seen from `me`: 0..23 canonical square, 24 own slot, 25 opponent slot, -1 off board.
inline int locOf(const State& s, int me, int c) {
    const int p = s.pos[c];
    if (p < 24) return canon(me, p);
    if (p == SLOT) return State::sideOf(c) == me ? 24 : 25;
    return -1;
}
// Belief index of an opponent card's location.
inline int beliefLoc(int loc) { return loc == 25 ? 24 : loc; }

inline int outcome(int att, int def, bool shieldLife) {
    if (def == A) return att == K ? LOSE_GAME : TRADE;
    if (def == SHIELD) return shieldLife && att != SHIELD ? BOUNCE : TAKE;
    if (def == K) return att == K ? DRAW_GAME : att >= TEN ? WIN_GAME : DIE;
    return att == def ? TRADE : att > def ? TAKE : DIE;
}

// Attacks for both players and the danger at every square the player could move to.
// all: every card counts as known (critic); otherwise only what the player to act knows.
inline int relations(const State& s, uint16_t* out, int base, bool all) {
    static constexpr int DR_[4] = {1, 1, 1, 2}, DC[4] = {0, -1, 1, 0};
    const int me = s.side, cls = all ? int(OUTCOMES) : CLS;
    int n = 0;
    auto at = [&](int r, int c) { return r < 0 || r > 5 || c < 0 || c > 3 ? -1 : int(s.bd[canon(me, r * 4 + c)]); };
    auto foe = [&](int c) { return c >= 0 && State::sideOf(c) != me; };
    auto open = [&](int c) { return all || s.known(c); };
    for (int c = me * 13; c < me * 13 + 13; c++) {
        if (s.pos[c] >= 24) continue;
        const int q = canon(me, s.pos[c]), r = q / 4, y = q % 4, rank = State::rankOf(c);
        for (int t = 0; t < 4; t++) {
            int e = at(r - DR_[t], y + DC[t]);
            if (!foe(e) || (t == 3 && at(r - 1, y) < 0)) continue;
            if (attacks(rank, t)) out[n++] = base + (q * 4 + t) * cls + (open(e) ? outcome(rank, State::rankOf(e), s.life[me ^ 1]) : OUTCOMES + rank);
            if (open(e) ? attacks(State::rankOf(e), t) : t < 3)
                out[n++] = base + (96 + q * 4 + t) * cls + (open(e) ? outcome(State::rankOf(e), rank, s.life[me]) : OUTCOMES + rank);
        }
    }
    if (s.promo >= 0) return n;
    int16_t m[MAX_MOVES];
    const int k = s.legal(m);
    for (int i = 0; i < k; i++) {
        const int type = m[i] & 7, q = m[i] >> 3;
        if (type > JUMP) continue;
        const int to = canon(me, s.target(m[i])), r = to / 4, y = to % 4, rank = State::rankOf(s.bd[canon(me, q)]);
        int worst = 0;  // 1 hidden neighbour, 2 even trade, 3 card or game lost
        for (int t = 0; t < 3; t++) {
            const int e = at(r - 1, y + DC[t]);
            if (!foe(e)) continue;
            if (!open(e)) { worst = std::max(worst, 1); continue; }
            if (!attacks(State::rankOf(e), t)) continue;
            const int o = outcome(State::rankOf(e), rank, s.life[me]);
            worst = std::max(worst, o == TAKE || o == WIN_GAME ? 3 : o == TRADE || o == DRAW_GAME ? 2 : 0);
        }
        if (worst) out[n++] = base + 192 * cls + (q * 6 + type) * 6 + (rank == K) * 3 + worst - 1;
    }
    return n;
}

// The policy net reads out[0 .. policy), the critic out[skip .. skip + critic); both share the base inputs in the middle.
struct Feats { int policy, skip, critic; };
inline Feats features(const State& s, uint16_t* out, bool wantPolicy = true, bool wantCritic = false) {
    const int me = s.side, op = me ^ 1;
    const int skip = wantPolicy ? relations(s, out, BASE_IN, false) : 0;
    int n = skip;
    for (int c = 0; c < 26; c++) {
        const int l = locOf(s, me, c);
        if (l < 0) continue;
        const int base = l * PER_LOC, rank = State::rankOf(c);
        const bool known = s.known(c);
        if (State::sideOf(c) == me) out[n++] = base + rank * 2 + known;
        else out[n++] = base + (known ? 26 + rank : 39);
        const int t = base + 40;
        if (!known) {
            if (!(s.cand[c] >> K & 1)) out[n++] = t;
            if (!(s.cand[c] & 1)) out[n++] = t + 1;
        } else if (!s.vis[c]) out[n++] = t + 2;
        if (s.moves[c]) out[n++] = t + 2 + s.moves[c];
        const int ago = s.ply - s.last[c];
        if (ago <= 2) out[n++] = t + 6; else if (ago <= 6) out[n++] = t + 7;
        if (s.fromSlot[c]) out[n++] = t + 8;
    }
    const int g = NLOC * PER_LOC;
    for (int r = 0; r < 13; r++) {
        const int a = me * 13 + r, b = op * 13 + r;
        if (s.pos[a] == CAPTURED) out[n++] = g + r;
        if (s.pos[b] == CAPTURED) out[n++] = g + 13 + r;
        if (s.pos[a] == GONE) out[n++] = g + 26 + r;
        if (s.pos[b] == GONE) out[n++] = g + 39 + r;
        if (!s.known(b)) out[n++] = g + 52 + r;
    }
    const int h = g + 65;
    if (s.life[me]) out[n++] = h;
    if (s.life[op]) out[n++] = h + 1;
    out[n++] = h + 2 + me;
    if (s.promo >= 0) out[n++] = h + 4;
    out[n++] = h + 5 + (s.ply < 10 ? 0 : s.ply < 25 ? 1 : s.ply < 50 ? 2 : s.ply < 100 ? 3 : 4);
    const int policy = n;
    if (wantCritic) {
        for (int c = op * 13; c < op * 13 + 13; c++) {
            const int l = locOf(s, me, c);
            if (l >= 0 && !s.known(c)) out[n++] = BASE_IN + beliefLoc(l) * 13 + State::rankOf(c);
        }
        n += relations(s, out + n, BASE_IN + 25 * 13, true);
    }
    return {policy, skip, n - skip};
}

}  // namespace cc
