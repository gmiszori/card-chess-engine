// Decision-time search for hidden information: sample worlds consistent with everything the player has seen,
// play each candidate move out with the policy net, score leaves with the critic, narrow candidates in rounds.
// The hidden identities stored in the root State are never used.
#pragma once
#include "features.h"
#include "net.h"

namespace cc {

// Exchanges the identities of two hidden cards of one side; everything the opponent can observe stays put.
inline void swapIdentity(State& s, int a, int b) {
    if (a == b) return;
    const int side = State::sideOf(a), pa = s.pos[a], pb = s.pos[b];
    auto place = [&](int c, int p) { s.pos[c] = p; if (p < 24) s.bd[p] = c; else if (p == SLOT) s.slot[side] = c; };
    place(a, pb); place(b, pa);
    std::swap(s.vis[a], s.vis[b]); std::swap(s.cand[a], s.cand[b]); std::swap(s.moves[a], s.moves[b]);
    std::swap(s.last[a], s.last[b]); std::swap(s.fromSlot[a], s.fromSlot[b]);
}

// Markov chain over assignments of hidden ranks to hidden cards, weighted by the belief head.
struct WorldSampler {
    int n = 0, loc[13], place[13], rank[13], side = 0;  // token i sits at place[i] and currently has rank[i]
    uint16_t cand[13];
    float w[13][13];
    State base;

    // logits: belief head output for the player to act in s; may be null for a uniform belief.
    void init(const State& s, const float* logits, float temp, Rng& rng) {
        base = s; side = s.side ^ 1; n = 0;
        int ranks[13];
        for (int c = side * 13; c < side * 13 + 13; c++) {
            const int l = locOf(s, s.side, c);
            if (l < 0 || s.known(c)) continue;
            loc[n] = beliefLoc(l); place[n] = s.pos[c]; cand[n] = s.cand[c]; ranks[n++] = State::rankOf(c);
        }
        for (int i = 0; i < n; i++) for (int r = 0; r < 13; r++)
            w[i][r] = logits ? std::max(-9.f, std::min(9.f, logits[loc[i] * 13 + r])) / temp : 0.f;
        // Random valid start, so nothing leaks from the identities stored in s.
        for (;;) {
            for (int i = n - 1; i > 0; i--) std::swap(ranks[i], ranks[rng.below(i + 1)]);
            bool ok = true;
            for (int i = 0; i < n && ok; i++) ok = cand[i] >> ranks[i] & 1;
            if (ok) break;
        }
        for (int i = 0; i < n; i++) rank[i] = ranks[i];
        mix(60 * n, rng);
    }
    void mix(int k, Rng& rng) {
        if (n < 2) return;
        while (k--) {
            const int i = rng.below(n), j = rng.below(n);
            const int a = rank[i], b = rank[j];
            if (i == j || !(cand[i] >> b & 1) || !(cand[j] >> a & 1)) continue;
            const float d = w[i][b] + w[j][a] - w[i][a] - w[j][b];
            if (d >= 0 || rng.uniform() < std::exp(d)) std::swap(rank[i], rank[j]);
        }
    }
    State world() const {
        State s = base;
        for (int i = 0; i < n; i++) {
            const int c = place[i] == SLOT ? s.slot[side] : s.bd[place[i]];
            swapIdentity(s, c, side * 13 + rank[i]);
        }
        return s;
    }
    State next(Rng& rng) { mix(4 * n, rng); return world(); }
};

struct SearchParams {
    int depth = 8;          // plies of policy play before the critic is asked
    float eta = 0.04f;      // how much value outweighs one nat of prior: score = Q / eta + log prior
    float gamma = 0.998f;
    float beliefTemp = 1.f;
    int batch = 192;
    int reply = 0;          // worlds the opponent considers for its first reply in the later rounds; 0 = plain policy
    float replyEta = 0.02f;
    bool tactics = true;    // leave out moves that miss or hand over a certain win
    bool own = false;       // the searching player's own next move is chosen the same way
};

struct Search {
    const Net &pol, &crit;
    const Net* rival;       // plays the opponent's moves in the rollouts; the own policy unless set
    float rivalTemp = 1;
    SearchParams prm;
    Rng rng;
    int n = 0;
    int16_t act[MAX_MOVES];
    float prior[MAX_MOVES];
    double sum[MAX_MOVES], cnt[MAX_MOVES];
    long evals = 0;
    WorldSampler ws;
    // scratch
    std::vector<State> st;
    std::vector<uint16_t> f;
    std::vector<const uint16_t*> ptr;
    std::vector<int> fc, who, arm;
    std::vector<float> val;
    Acts acts, foeActs;
    WorldSampler foe;
    Acts ract;
    std::vector<uint16_t> rf;
    std::vector<const uint16_t*> rp;
    std::vector<int> rc, rw;
    std::vector<float> rv;
    std::vector<char> replied;

    Search(const Net& p, const Net& c, SearchParams sp, uint64_t seed) : pol(p), crit(c), rival(&p), prm(sp), rng(seed) {}

    // A move for the player to act in s that has looked one move ahead, knowing only what that player can see.
    // lg: policy net output for s, belief included.
    int thoughtful(const State& s, const float* lg) {
        int16_t m[MAX_MOVES]; float pr[MAX_MOVES], q[MAX_MOVES] = {};
        const int c = moves(s, m);
        if (c == 1) return m[0];
        policyOf(lg, m, c, pr);
        foe.init(s, lg + NUM_ACTIONS, prm.beliefTemp, rng);
        const int B = prm.reply * c;
        rf.resize(size_t(B) * MAX_FEATS); rp.resize(B); rc.resize(B); rw.resize(B);
        int k = 0;
        for (int w = 0; w < prm.reply; w++) {
            const State x = foe.next(rng);
            for (int a = 0; a < c; a++) {
                State y = x;
                y.play(m[a]);
                if (y.result) { q[a] += y.score(s.side); continue; }
                uint16_t* p = &rf[size_t(k) * MAX_FEATS];
                rc[k] = features(y, p, false, true).critic;
                rp[k] = p; rw[k++] = y.side == s.side ? a : -1 - a;
            }
        }
        if (k) forward(crit, ract, rp.data(), rc.data(), k);
        evals += k;
        for (int i = 0; i < k; i++) {
            const float v = std::tanh(ract.o[size_t(i) * crit.outp]);
            if (rw[i] >= 0) q[rw[i]] += v; else q[-1 - rw[i]] -= v;
        }
        for (int a = 0; a < c; a++) q[a] = std::log(pr[a] + 1e-6f) + q[a] / prm.reply / prm.replyEta;
        const float mx = *std::max_element(q, q + c);
        float z = 0;
        for (int a = 0; a < c; a++) z += pr[a] = std::exp(q[a] - mx);
        for (int a = 0; a < c; a++) pr[a] /= z;
        return m[sample(pr, c, rng)];
    }
    int moves(const State& s, int16_t* m) const { return prm.tactics ? sensible(s, m) : s.legal(m); }
    void begin(const State& s) {
        n = moves(s, act);
        std::fill(sum, sum + MAX_MOVES, 0.0); std::fill(cnt, cnt + MAX_MOVES, 0.0);
        evals = 0;
        uint16_t ff[MAX_FEATS]; const uint16_t* p = ff;
        int k = features(s, ff).policy;
        forward(pol, acts, &p, &k, 1);
        policyOf(acts.o.data(), act, n, prior);
        ws.init(s, acts.o.data() + NUM_ACTIONS, prm.beliefTemp, rng);
    }
    double q(int i) const { return cnt[i] > 0 ? sum[i] / cnt[i] : -2; }
    double score(int i) const { return q(i) / prm.eta + std::log(prior[i] + 1e-6); }

    // One batch: the same worlds for each arm listed in `arms`.
    void batch(const int* arms, int na, bool deep = false) {
        const int W = std::max(1, (deep ? prm.batch / 4 : prm.batch) / na), B = W * na, me = ws.base.side;
        st.resize(B); f.resize(size_t(B) * MAX_FEATS); ptr.resize(B); fc.resize(B); who.resize(B); arm.resize(B); val.assign(B, 0.f); replied.assign(B, deep ? prm.own ? 0 : 1 : 3);  // bit 0: own move done, bit 1: reply done
        for (int w = 0; w < W; w++) {
            const State x = ws.next(rng);
            for (int a = 0; a < na; a++) { State& y = st[w * na + a]; y = x; y.play(act[arms[a]]); arm[w * na + a] = arms[a]; }
        }
        const int ply0 = ws.base.ply;
        const long before = evals;
        for (int d = 0; d <= prm.depth; d++) {
            int k = 0;
            const bool leaf = d == prm.depth;
            for (int i = 0; i < B; i++) {
                if (st[i].result) continue;
                uint16_t* p = &f[size_t(k) * MAX_FEATS];
                const Feats x = features(st[i], p, !leaf, leaf);
                ptr[k] = p; fc[k] = leaf ? x.critic : x.policy; who[k++] = i;
            }
            if (!k) break;
            bool wise = false;
            for (int j = 0; j < k && !leaf; j++) wise |= !(replied[who[j]] >> (st[who[j]].side != me) & 1);
            int own = k;  // lines [own, k) are the rival's to move when it has a net of its own
            if (!leaf && rival != &pol) {
                own = 0;
                for (int j = 0; j < k; j++) if (st[who[j]].side == me) {
                    std::swap(ptr[own], ptr[j]); std::swap(fc[own], fc[j]); std::swap(who[own++], who[j]);
                }
                if (own < k) forward(*rival, foeActs, ptr.data() + own, fc.data() + own, k - own, wise ? 0 : NUM_ACTIONS);
            }
            if (own) forward(leaf ? crit : pol, acts, ptr.data(), fc.data(), own, leaf || wise ? 0 : NUM_ACTIONS);
            evals += k;
            for (int j = 0; j < k; j++) {
                State& s = st[who[j]];
                const float* lg = leaf ? nullptr : j < own ? &acts.o[size_t(j) * pol.outp] : &foeActs.o[size_t(j - own) * pol.outp];
                if (leaf) {
                    const float v = std::tanh(acts.o[size_t(j) * crit.outp]);
                    val[who[j]] = s.side == me ? v : -v;
                } else if (!(replied[who[j]] >> (s.side != me) & 1)) {
                    replied[who[j]] |= 1 << (s.side != me);
                    s.play(thoughtful(s, lg));
                } else {
                    int16_t m[MAX_MOVES]; float pr[MAX_MOVES];
                    const int c = moves(s, m);
                    policyOf(lg, m, c, pr, s.side == me ? 1.f : rivalTemp);
                    s.play(m[sample(pr, c, rng)]);
                }
            }
        }
        if (evals == before) evals += B;  // every line ended at once; still counts, or run() would never finish
        for (int i = 0; i < B; i++) {
            const State& s = st[i];
            const float v = s.result ? s.score(me) : val[i];
            sum[arm[i]] += v * std::pow(prm.gamma, float(s.ply - ply0));
            cnt[arm[i]]++;
        }
    }
    // Indices of the best k moves by score (by prior before any sample).
    int best(int* out, int k) const {
        std::vector<int> o(n);
        for (int i = 0; i < n; i++) o[i] = i;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return score(a) > score(b); });
        k = std::min(k, n);
        std::copy(o.begin(), o.begin() + k, out);
        return k;
    }
    // Final choice between the best three; temp 0 = best move, else sample from the improved policy.
    int choose(float temp) {
        int arms[3];
        const int na = best(arms, 3);
        if (temp <= 0) return act[arms[0]];
        float p[3], z = 0;
        for (int i = 0; i < na; i++) z += p[i] = std::exp(float(score(arms[i]) - score(arms[0])) / temp);
        for (int i = 0; i < na; i++) p[i] /= z;
        return act[arms[sample(p, na, rng)]];
    }
    // Forgets all samples; moves that are not sampled again rank last.
    void restart() { std::fill(sum, sum + MAX_MOVES, 0.0); std::fill(cnt, cnt + MAX_MOVES, 0.0); }
    // Full search with an evaluation budget. With thoughtful replies the first two rounds stay cheap.
    int run(const State& s, long budget, float temp) {
        begin(s);
        if (n == 1) return act[0];
        const int width[4] = {MAX_MOVES, 12, 6, 3};
        int arms[MAX_MOVES];
        for (int r = 0; r < 4; r++) {
            const int na = best(arms, width[r]);
            const bool deep = prm.reply && r >= 2;
            if (deep && r == 2) restart();
            do batch(arms, na, deep); while (evals < (prm.reply ? budget * (r < 2 ? (r + 1) * 0.1 : r == 2 ? 0.6 : 1.0) : budget * (r + 1) / 4));
        }
        return choose(temp);
    }
};

}  // namespace cc
