// Self-play training: PPO with entropy regularisation, a full-information critic and a belief head.
// Usage: train <run dir> <hours> [key=value ...]
//   foe=dir[,dir...] plays the `past` share of games against these fixed networks instead of own snapshots;
//   with past=1 the run learns only how to beat them. own=1 keeps own snapshots in the pool as well.
#include <barrier>
#include <chrono>
#include <thread>
#include <map>
#include <filesystem>
#include "bots.h"
#include "features.h"
#include "net.h"
using namespace cc;
using Clock = std::chrono::steady_clock;

static std::map<std::string, double> cfg = {
    {"threads", 4}, {"envs", 256}, {"steps", 64}, {"batch", 8192}, {"epochs", 2},
    {"lr", 5e-4}, {"lr_end", 3e-5}, {"ent", 0.05}, {"ent_end", 0.004}, {"lambda", 0.9}, {"gamma", 0.998},
    {"clip", 0.2}, {"h1", 512}, {"h2", 256}, {"c1", 512}, {"c2", 256}, {"maxply", 250}, {"belief", 0.1}, {"past", 0.15}, {"save_min", 5}, {"seed", 1}, {"eps", 1e-8}, {"from", 0}, {"to", 1},
    {"allq", 1}, {"beta", 0.3}, {"flat", 0}, {"judge", 0}, {"foetemp", 1}, {"own", 0}};  // judge: train only the critic, on games of the fixed policy
    // flat: with allq, every legal move gets the full signal, however unlikely it is
    // allq: learn from the critic's value of every legal move; beta: weight of the played line's surprise

struct Sample {
    uint16_t f[MAX_FEATS];
    int16_t m[MAX_MOVES];
    int8_t truth[25];  // hidden opponent rank per belief location, -1 = none
    Feats nf;
    int n, a;
    float logp, v, adv, ret;
    float q[MAX_MOVES];  // value of each legal move for the player to act
    bool learn, sameNext, done;
    float reward;
};

struct Adam {
    std::vector<float> m, v;
    int t = 0;
    void size(size_t n) { m.assign(n, 0); v.assign(n, 0); }
};

struct Env { State s; int pastSide; };

int main(int argc, char** argv) {
    if (argc < 3) return fprintf(stderr, "usage: train <dir> <hours> [key=value]\n"), 1;
    const std::string dir = argv[1];
    const double hours = atof(argv[2]);
    std::vector<Net> foes;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i]; auto e = a.find('=');
        if (a.rfind("foe=", 0) == 0) {
            for (size_t b = 4; b < a.size();) {
                const size_t c = std::min(a.find(',', b), a.size());
                foes.emplace_back();
                if (!foes.back().load(a.substr(b, c - b) + "/policy.bin", POLICY_IN)) return fprintf(stderr, "cannot load %s\n", a.substr(b, c - b).c_str()), 1;
                b = c + 1;
            }
            continue;
        }
        if (e == std::string::npos || !cfg.count(a.substr(0, e))) return fprintf(stderr, "bad option %s\n", argv[i]), 1;
        cfg[a.substr(0, e)] = atof(a.c_str() + e + 1);
    }
    std::filesystem::create_directories(dir);
    const int NT = cfg["threads"], E = cfg["envs"], T = cfg["steps"], BS = cfg["batch"], EP = cfg["epochs"], MAXPLY = cfg["maxply"];
    const float eps = cfg["eps"], gamma = cfg["gamma"], lambda = cfg["lambda"], clip = cfg["clip"], beliefW = cfg["belief"], pastFrac = cfg["judge"] ? 0 : cfg["past"], beta = cfg["beta"];
    const bool allq = cfg["allq"], flat = cfg["flat"], judge = cfg["judge"];

    Net net[2], past;  // 0 policy, 1 critic
    Rng init(99 + (uint64_t)cfg["seed"]);
    net[0].shape(POLICY_IN, cfg["h1"], cfg["h2"], cfg["h2"], POLICY_OUT);
    net[1].shape(CRITIC_IN, cfg["c1"], cfg["c2"], cfg["c2"], 1);
    if (!net[0].load(dir + "/policy.bin", POLICY_IN)) net[0].init(init);
    if (!net[1].load(dir + "/critic.bin", CRITIC_IN)) net[1].init(init);
    past = foes.empty() ? net[0] : foes[0];
    const bool own = foes.empty() || cfg["own"];
    const float foeTemp = cfg["foetemp"];
    std::vector<Net> pool;
    Adam opt[2];
    for (int k = 0; k < 2; k++) opt[k].size(net[k].p.size());

    std::vector<std::vector<Sample>> buf(NT, std::vector<Sample>(size_t(E) * T));
    std::vector<std::vector<Env>> env(NT, std::vector<Env>(E));
    std::vector<Rng> rng;
    for (int t = 0; t < NT; t++) rng.emplace_back(uint64_t(cfg["seed"]) * 1000 + t + Clock::now().time_since_epoch().count() % 1000003);
    std::vector<Grad> grad[2];
    for (int k = 0; k < 2; k++) { grad[k].resize(NT); for (auto& g : grad[k]) { g.size(net[k]); g.refresh(net[k]); } }
    struct Stat { double games = 0, plies = 0, red = 0, draws = 0, ent = 0, vloss = 0, bloss = 0, kl = 0, n = 0, bn = 0, pg = 0, pw = 0; };
    std::vector<Stat> st(NT);
    std::vector<uint32_t> order;
    std::barrier<> bar(NT);
    const auto t0 = Clock::now();
    auto hoursNow = [&] { return std::chrono::duration<double>(Clock::now() - t0).count() / 3600; };
    bool stop = false;
    int iter = 0;
    float lr = 0, ent = 0, gscale[2] = {1, 1};
    double lastSave = 0, lastLog = 0, steps = 0;
    FILE* log = fopen((dir + "/log.txt").c_str(), "a");

    auto newGame = [&](Env& e, Rng& r) { e.s.random(r); e.pastSide = r.uniform() < pastFrac ? int(r.below(2)) : -1; };

    auto worker = [&](int id) {
        Rng& R = rng[id];
        for (auto& e : env[id]) { newGame(e, R); }
        Acts ap, ac, aq, an;
        constexpr int QB = 512;
        std::vector<uint16_t> qf(size_t(QB) * MAX_FEATS);
        std::vector<const uint16_t*> qp(QB);
        std::vector<int> qc(QB);
        std::vector<std::pair<float*, float>> qo(QB);
        int nq = 0;
        auto flushQ = [&] {
            if (nq) forward(net[1], an, qp.data(), qc.data(), nq);
            for (int i = 0; i < nq; i++) *qo[i].first = qo[i].second * std::tanh(an.o[size_t(i) * net[1].outp]);
            nq = 0;
        };
        auto moveValues = [&](const State& s, Sample& x) {
            for (int k = 0; k < x.n; k++) {
                State y = s;
                y.play(x.m[k]);
                if (y.result) { x.q[k] = y.score(s.side); continue; }
                uint16_t* p = &qf[size_t(nq) * MAX_FEATS];
                qc[nq] = features(y, p, false, true).critic;
                qp[nq] = p; qo[nq] = {&x.q[k], y.side == s.side ? gamma : -gamma};
                if (++nq == QB) flushQ();
            }
        };
        std::vector<const uint16_t*> ptr(std::max(E, BS)), ptrC(std::max(E, BS)), ptr2(E);
        std::vector<int> cp(std::max(E, BS)), cc_(std::max(E, BS)), cp2(E), idx2(E);
        std::vector<float> dp, dc, boot(E);
        std::vector<Sample> tail(E);
        float pr[MAX_MOVES];
        auto observe = [&](const Env& e, Sample& x) { x.n = sensible(e.s, x.m); x.nf = features(e.s, x.f, true, true); };
        while (true) {
            // --- collect ---
            for (int t = 0; t <= T; t++) {
                Sample* row = t < T ? &buf[id][size_t(t) * E] : tail.data();
                int np = 0;
                for (int i = 0; i < E; i++) {
                    observe(env[id][i], row[i]);
                    ptr[i] = row[i].f; cp[i] = row[i].nf.policy; ptrC[i] = row[i].f + row[i].nf.skip; cc_[i] = row[i].nf.critic;
                    row[i].learn = env[id][i].s.side != env[id][i].pastSide;
                    if (!row[i].learn) { ptr2[np] = row[i].f; cp2[np] = row[i].nf.policy; idx2[np++] = i; }
                }
                forward(net[1], ac, ptrC.data(), cc_.data(), E);
                for (int i = 0; i < E; i++) row[i].v = std::tanh(ac.o[size_t(i) * net[1].outp]);
                if (t == T) break;
                forward(net[0], ap, ptr.data(), cp.data(), E, NUM_ACTIONS);
                if (np) forward(past, aq, ptr2.data(), cp2.data(), np, NUM_ACTIONS);
                for (int i = 0, q = 0; i < E; i++) {
                    Sample& x = row[i]; Env& e = env[id][i]; State& s = e.s;
                    const float* lg = &ap.o[size_t(i) * net[0].outp];
                    if (!x.learn) lg = &aq.o[size_t(q++) * past.outp];
                    policyOf(lg, x.m, x.n, pr, x.learn ? 1.f : foeTemp);
                    x.a = sample(pr, x.n, R);
                    x.logp = std::log(pr[x.a] + 1e-20f);
                    std::memset(x.truth, -1, sizeof x.truth);
                    const int op = s.side ^ 1, me = s.side;
                    for (int c = op * 13; c < op * 13 + 13; c++) {
                        const int l = locOf(s, me, c);
                        if (l >= 0 && !s.known(c)) x.truth[beliefLoc(l)] = State::rankOf(c);
                    }
                    if (allq && !judge && x.learn && x.n > 1) moveValues(s, x);
                    s.play(x.m[x.a]);
                    x.done = s.result || s.ply >= MAXPLY;
                    x.reward = s.score(me);
                    x.sameNext = s.side == me;
                    if (x.done) {
                        st[id].games++; st[id].plies += s.ply; st[id].red += s.result == RED_WINS; st[id].draws += s.score(0) == 0;
                        if (e.pastSide >= 0) { st[id].pg++; st[id].pw += 0.5 + 0.5 * s.score(e.pastSide ^ 1); }
                        newGame(e, R);
                    }
                }
            }
            flushQ();
            for (int i = 0; i < E; i++) {
                float adv = 0;
                for (int t = T - 1; t >= 0; t--) {
                    Sample& x = buf[id][size_t(t) * E + i];
                    const Sample& y = t == T - 1 ? tail[i] : buf[id][size_t(t + 1) * E + i];
                    if (x.done) adv = x.reward - x.v;
                    else {
                        const float sg = x.sameNext ? gamma : -gamma;
                        adv = sg * y.v - x.v + sg * lambda * (t == T - 1 ? 0.f : adv);
                    }
                    x.adv = adv; x.ret = x.v + adv;
                }
            }
            bar.arrive_and_wait();
            // --- learn ---
            const int N = NT * E * T;
            for (int ep = 0; ep < EP; ep++) {
                if (id == 0) {
                    // from/to: the part of the annealing schedule this run covers, so long runs can be split
                    const double f = cfg["from"] + (cfg["to"] - cfg["from"]) * std::min(1.0, hoursNow() / hours);
                    lr = cfg["lr"] * std::pow(cfg["lr_end"] / cfg["lr"], f) * std::min(1.0, (iter + 1) / 20.0);
                    ent = cfg["ent"] * std::pow(cfg["ent_end"] / cfg["ent"], std::min(1.0, f * 1.25));
                    order.resize(N);
                    for (int i = 0; i < N; i++) order[i] = i;
                    for (int i = N - 1; i > 0; i--) std::swap(order[i], order[R.below(i + 1)]);
                }
                bar.arrive_and_wait();
                for (int b0 = 0; b0 + BS <= N; b0 += BS) {
                    const int lo = b0 + BS / NT * id, hi = lo + BS / NT;
                    constexpr int CH = 256;
                    for (int c0 = lo; c0 < hi; c0 += CH) {
                        const int b = std::min(CH, hi - c0);
                        const Sample* xs[CH];
                        for (int i = 0; i < b; i++) {
                            const uint32_t o = order[c0 + i];
                            xs[i] = &buf[o / (E * T)][o % (E * T)];
                            ptr[i] = xs[i]->f; cp[i] = xs[i]->nf.policy; ptrC[i] = xs[i]->f + xs[i]->nf.skip; cc_[i] = xs[i]->nf.critic;
                        }
                        const Net &P = net[0], &C = net[1];
                        const float inv = 1.f / BS;
                        if (!judge) forward(P, ap, ptr.data(), cp.data(), b);
                        dp.assign(size_t(b) * P.outp, 0.f);
                        if (judge) st[id].n += b;
                        for (int i = 0; i < b && !judge; i++) {
                            const Sample& x = *xs[i];
                            const float* lg = &ap.o[size_t(i) * P.outp];
                            float* d = &dp[size_t(i) * P.outp];
                            if (x.learn && x.n > 1) {
                                policyOf(lg, x.m, x.n, pr);
                                float H = 0, lp[MAX_MOVES];
                                for (int k = 0; k < x.n; k++) { lp[k] = std::log(pr[k] + 1e-12f); H -= pr[k] * lp[k]; }
                                const float ratio = std::exp(lp[x.a] - x.logp);
                                const bool clipped = x.adv > 0 ? ratio > 1 + clip : ratio < 1 - clip;
                                float w = clipped ? 0.f : ratio * x.adv, base = 0;
                                if (allq) {
                                    w = beta * std::min(ratio, 1 + clip) * (x.v + x.adv - x.q[x.a]);
                                    for (int k = 0; k < x.n; k++) base += pr[k] * x.q[k];
                                }
                                if (allq && flat) {  // logits move towards q / ent, so rare moves can come back
                                    float g[MAX_MOVES], mean = 0;
                                    for (int k = 0; k < x.n; k++) mean += g[k] = x.q[k] - ent * lp[k];
                                    mean /= x.n;
                                    for (int k = 0; k < x.n; k++) d[x.m[k]] = -inv * (g[k] - mean);
                                } else for (int k = 0; k < x.n; k++)  // minus gradient of (surrogate + ent * H)
                                    d[x.m[k]] = -inv * (w * ((k == x.a) - pr[k]) + (allq ? pr[k] * (x.q[k] - base) : 0.f) - ent * pr[k] * (lp[k] + H));
                                st[id].ent += H; st[id].kl += x.logp - lp[x.a]; st[id].n++;
                            }
                            for (int l = 0; l < 25; l++) if (x.truth[l] >= 0) {
                                const float* z = lg + NUM_ACTIONS + l * 13;
                                float mx = z[0], q[13], sum = 0;
                                for (int r = 1; r < 13; r++) mx = std::max(mx, z[r]);
                                for (int r = 0; r < 13; r++) sum += q[r] = std::exp(z[r] - mx);
                                for (int r = 0; r < 13; r++) d[NUM_ACTIONS + l * 13 + r] = inv * beliefW * (q[r] / sum - (r == x.truth[l]));
                                st[id].bloss -= std::log(q[x.truth[l]] / sum + 1e-12f); st[id].bn++;
                            }
                        }
                        if (!judge) grad[0][id].backward(P, ap, dp.data(), ptr.data(), cp.data(), b);
                        forward(C, ac, ptrC.data(), cc_.data(), b);
                        dc.assign(size_t(b) * C.outp, 0.f);
                        for (int i = 0; i < b; i++) {
                            const float v = std::tanh(ac.o[size_t(i) * C.outp]), e = v - xs[i]->ret;
                            dc[size_t(i) * C.outp] = inv * e * (1 - v * v + 0.02f);
                            st[id].vloss += e * e;
                        }
                        grad[1][id].backward(C, ac, dc.data(), ptrC.data(), cc_.data(), b);
                    }
                    bar.arrive_and_wait();
                    static double norm[2][64];
                    for (int k = 0; k < 2; k++) {  // reduce into thread 0's gradient, slice per thread
                        const size_t n = net[k].p.size(), a = n * id / NT, z = n * (id + 1) / NT;
                        float* g = grad[k][0].g.data();
                        for (int t = 1; t < NT; t++) {
                            float* h = grad[k][t].g.data();
                            for (size_t i = a; i < z; i++) { g[i] += h[i]; h[i] = 0; }
                        }
                        float s = 0;
#pragma GCC ivdep
                        for (size_t i = a; i < z; i++) s += g[i] * g[i];
                        norm[k][id] = s;
                    }
                    bar.arrive_and_wait();
                    if (id == 0) for (int k = 0; k < 2; k++) {
                        double s = 0; for (int t = 0; t < NT; t++) s += norm[k][t];
                        gscale[k] = std::min(1.0, 0.5 / (std::sqrt(s) + 1e-9));
                        opt[k].t++;
                    }
                    bar.arrive_and_wait();
                    for (int k = 0; k < 2; k++) {
                        const size_t n = net[k].p.size(), a = n * id / NT, z = n * (id + 1) / NT;
                        float *g = grad[k][0].g.data(), *m = opt[k].m.data(), *v = opt[k].v.data(), *p = net[k].p.data();
                        const float c1 = 1 - std::pow(0.9, opt[k].t), c2 = 1 - std::pow(0.999, opt[k].t), gs = gscale[k], step = lr / c1;
                        for (size_t i = a; i < z; i++) {
                            const float x = g[i] * gs;
                            m[i] = 0.9f * m[i] + 0.1f * x;
                            v[i] = 0.999f * v[i] + 0.001f * x * x;
                            p[i] -= step * m[i] / (std::sqrt(v[i] / c2) + eps);
                            g[i] = 0;
                        }
                    }
                    bar.arrive_and_wait();
                    if (!judge) grad[0][id].refresh(net[0]);
                    grad[1][id].refresh(net[1]);
                }
                bar.arrive_and_wait();
            }
            if (id == 0) {
                iter++; steps += N;
                const double h = hoursNow();
                stop = h >= hours;
                if ((h - lastLog) * 3600 > 30 || stop) {
                    Stat s;
                    for (auto& x : st) {
                        s.games += x.games; s.plies += x.plies; s.red += x.red; s.draws += x.draws; s.ent += x.ent; s.vloss += x.vloss;
                        s.bloss += x.bloss; s.kl += x.kl; s.n += x.n; s.bn += x.bn; s.pg += x.pg; s.pw += x.pw; x = Stat();
                    }
                    for (FILE* f : {stdout, log}) {
                        fprintf(f, "%6.1fmin iter %d steps %.1fM (%.0fk/s) len %.1f red %.3f draw %.3f H %.3f kl %.4f v %.4f belief %.3f past %.3f lr %.1e ent %.4f\n",
                                h * 60, iter, steps / 1e6, steps / (h * 3600) / 1e3, s.plies / s.games, s.red / s.games, s.draws / s.games, s.ent / s.n, s.kl / s.n,
                                s.vloss / (s.n + 1), s.bloss / s.bn, s.pg ? s.pw / s.pg : 0.5, lr, ent);
                        fflush(f);
                    }
                    lastLog = h;
                }
                if ((h - lastSave) * 60 > cfg["save_min"] || stop) {
                    net[0].save(dir + "/policy.bin"); net[1].save(dir + "/critic.bin");
                    if (own) pool.push_back(net[0]);
                    if (pool.size() > 12) pool.erase(pool.begin() + R.below(8));
                    lastSave = h;
                }
                if (const size_t k = foes.size(), n = k + pool.size(); n) {
                    const size_t j = R.below(n);
                    past = j < k ? foes[j] : pool[j - k];
                }
            }
            bar.arrive_and_wait();
            if (stop) return;
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < NT; t++) th.emplace_back(worker, t);
    for (auto& t : th) t.join();
}
