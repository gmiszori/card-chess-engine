// Teaches the policy net to play like the search.
// Usage: distill gen <dir> <file> <seconds> [evals] [threads]   appends positions from games of the searching bot
//        distill fit <dir in> <dir out> <seconds> <lr> <file...> trains the policy and belief on them; every 20th game is held out
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <filesystem>
#include "search.h"
using namespace cc;
using Clock = std::chrono::steady_clock;

struct Record {
    State s;         // true position; the net is only shown its public part
    int16_t act[3];  // the search's favourite moves and how much it wants each
    float want[3];
    uint32_t game;
};
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

static int gen(int argc, char** argv) {
    const std::string dir = argv[2];
    const double secs = atof(argv[4]);
    const long evals = argc > 5 ? atol(argv[5]) : 1500;
    const int NT = argc > 6 ? atoi(argv[6]) : 4;
    Net pol, crit;
    if (!pol.load(dir + "/policy.bin", POLICY_IN) || !crit.load(dir + "/critic.bin", CRITIC_IN)) return puts("cannot load nets"), 1;
    FILE* f = fopen(argv[3], "ab");
    if (!f) return puts("cannot write"), 1;
    const auto t0 = Clock::now();
    const uint64_t seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::mutex mu;
    long total = 0, games = 0;
    std::vector<std::thread> th;
    for (int t = 0; t < NT; t++) th.emplace_back([&, t] {
        SearchParams sp; sp.depth = 4; sp.batch = 64; sp.eta = 0.015f;
        Search se(pol, crit, sp, seed + t);
        Rng rng(seed * 31 + t);
        while (since(t0) < secs) {
            State s; s.random(rng);
            std::vector<Record> r;
            const uint32_t id = rng.next() >> 32;
            while (!s.result && s.ply < 250) {
                int a = se.run(s, evals, 0.5f);
                if (se.n > 1) {
                    Record x{}; x.s = s; x.game = id;
                    int arms[3]; const int k = se.best(arms, 3);
                    float z = 0;
                    for (int i = 0; i < 3; i++) x.act[i] = -1;
                    for (int i = 0; i < k; i++) { x.act[i] = se.act[arms[i]]; z += x.want[i] = std::exp(float(se.score(arms[i]) - se.score(arms[0]))); }
                    for (int i = 0; i < k; i++) x.want[i] /= z;
                    r.push_back(x);
                }
                if (rng.uniform() < 0.05f) { int16_t m[MAX_MOVES]; a = m[rng.below(s.legal(m))]; }  // some variety
                s.play(a);
            }
            std::lock_guard<std::mutex> l(mu);
            fwrite(r.data(), sizeof(Record), r.size(), f); total += r.size(); games++;
        }
    });
    for (auto& x : th) x.join();
    fclose(f);
    printf("%ld positions from %ld games\n", total, games);
    return 0;
}

static int fit(int argc, char** argv) {
    const std::string in = argv[2], out = argv[3];
    const double secs = atof(argv[4]), lr0 = atof(argv[5]);
    Net net;
    if (!net.load(in + "/policy.bin", POLICY_IN)) return puts("cannot load net"), 1;
    std::vector<Record> tr, te;
    for (int i = 6; i < argc; i++) {
        FILE* f = fopen(argv[i], "rb");
        if (!f) return printf("cannot read %s\n", argv[i]), 1;
        Record r;
        while (fread(&r, sizeof r, 1, f) == 1) (r.game % 20 ? tr : te).push_back(r);
        fclose(f);
    }
    printf("%zu training, %zu held-out positions\n", tr.size(), te.size());
    const int NT = std::thread::hardware_concurrency(), BS = 2048;
    struct Out { double ce = 0, hit = 0, n = 0, b = 0, bn = 0; };
    std::vector<Grad> g(NT);
    for (auto& x : g) { x.size(net); x.refresh(net); }
    std::vector<float> m(net.p.size()), v(net.p.size());
    // Runs records idx[lo..hi), with gradients if gr is given.
    auto pass = [&](const std::vector<Record>& d, const uint32_t* idx, int k, Grad* gr, Out& o, float inv) {
        constexpr int CH = 128;
        thread_local std::vector<uint16_t> f(size_t(CH) * MAX_FEATS);
        thread_local Acts ac;
        thread_local std::vector<float> dp;
        const uint16_t* ptr[CH]; int cnt[CH];
        for (int c = 0; c < k; c += CH) {
            const int b = std::min(CH, k - c);
            for (int i = 0; i < b; i++) { ptr[i] = &f[size_t(i) * MAX_FEATS]; cnt[i] = features(d[idx[c + i]].s, &f[size_t(i) * MAX_FEATS]).policy; }
            forward(net, ac, ptr, cnt, b);
            dp.assign(size_t(b) * net.outp, 0.f);
            for (int i = 0; i < b; i++) {
                const Record& r = d[idx[c + i]];
                const float* lg = &ac.o[size_t(i) * net.outp];
                float* e = &dp[size_t(i) * net.outp];
                int16_t mv[MAX_MOVES]; float pr[MAX_MOVES];
                const int n = sensible(r.s, mv);
                policyOf(lg, mv, n, pr);
                int top = 0;
                for (int j = 0; j < n; j++) {
                    if (pr[j] > pr[top]) top = j;
                    float want = 0;
                    for (int q = 0; q < 3; q++) if (r.act[q] == mv[j]) want = r.want[q];
                    e[mv[j]] = inv * (pr[j] - want);
                    if (want > 0) o.ce -= want * std::log(pr[j] + 1e-12f);
                }
                o.hit += mv[top] == r.act[0]; o.n++;
                const int me = r.s.side;
                for (int q = (me ^ 1) * 13; q < (me ^ 1) * 13 + 13; q++) {
                    const int l = locOf(r.s, me, q);
                    if (l < 0 || r.s.known(q)) continue;
                    const int at = NUM_ACTIONS + beliefLoc(l) * 13;
                    float mx = -1e30f, z = 0, p[13];
                    for (int y = 0; y < 13; y++) mx = std::max(mx, lg[at + y]);
                    for (int y = 0; y < 13; y++) z += p[y] = std::exp(lg[at + y] - mx);
                    for (int y = 0; y < 13; y++) e[at + y] = inv * 0.1f * (p[y] / z - (y == State::rankOf(q)));
                    o.b -= std::log(p[State::rankOf(q)] / z + 1e-12f); o.bn++;
                }
            }
            if (gr) gr->backward(net, ac, dp.data(), ptr, cnt, b);
        }
    };
    auto parallel = [&](auto fn) {
        std::vector<std::thread> th;
        for (int t = 0; t < NT; t++) th.emplace_back(fn, t);
        for (auto& x : th) x.join();
    };
    std::vector<uint32_t> all(te.size());
    for (size_t i = 0; i < all.size(); i++) all[i] = i;
    auto report = [&](const char* tag, const Out& w) {
        std::vector<Out> o(NT);
        parallel([&](int t) { const size_t a = all.size() * t / NT, z = all.size() * (t + 1) / NT; pass(te, &all[a], int(z - a), nullptr, o[t], 0); });
        Out s; for (auto& x : o) { s.ce += x.ce; s.hit += x.hit; s.n += x.n; s.b += x.b; s.bn += x.bn; }
        printf("%s | training: loss %.3f, same move %.1f%% | held out: loss %.3f, same move %.1f%%, belief %.3f\n", tag, w.ce / std::max(1.0, w.n), 100 * w.hit / std::max(1.0, w.n),
               s.ce / s.n, 100 * s.hit / s.n, s.b / s.bn);
        fflush(stdout);
    };
    report("start", Out());
    Rng rng(5);
    std::vector<uint32_t> ord(tr.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
    size_t at = ord.size();
    const auto t0 = Clock::now();
    Out run; double lastLog = 0; int step = 0; long seen = 0;
    while (since(t0) < secs) {
        if (at + BS > ord.size()) { for (size_t i = ord.size() - 1; i > 0; i--) std::swap(ord[i], ord[rng.below(i + 1)]); at = 0; }
        std::vector<Out> o(NT);
        parallel([&](int t) { const int a = BS * t / NT, z = BS * (t + 1) / NT; pass(tr, &ord[at + a], z - a, &g[t], o[t], 1.f / BS); });
        at += BS; seen += BS; step++;
        for (auto& x : o) { run.ce += x.ce; run.hit += x.hit; run.n += x.n; }
        const double fr = since(t0) / secs;
        const float lr = lr0 * std::min(1.0, step / 50.0) * 0.5 * (1 + std::cos(3.14159 * std::min(1.0, fr)));
        const float c1 = 1 - std::pow(0.9, step), c2 = 1 - std::pow(0.999, step);
        parallel([&](int t) {
            for (size_t i = net.p.size() * t / NT, z = net.p.size() * (t + 1) / NT; i < z; i++) {
                float x = 0;
                for (auto& y : g) { x += y.g[i]; y.g[i] = 0; }
                m[i] = 0.9f * m[i] + 0.1f * x; v[i] = 0.999f * v[i] + 0.001f * x * x;
                net.p[i] -= lr * (m[i] / c1 / (std::sqrt(v[i] / c2) + 1e-8f) + 0.01f * net.p[i]);
            }
        });
        parallel([&](int t) { g[t].refresh(net); });
        if (since(t0) - lastLog > secs / 6) {
            char tag[64]; snprintf(tag, sizeof tag, "%4.0fs %.1f passes", since(t0), double(seen) / tr.size());
            report(tag, run); run = Out(); lastLog = since(t0);
        }
    }
    report("end", run);
    std::filesystem::create_directories(out);
    net.save(out + "/policy.bin");
    std::filesystem::copy_file(in + "/critic.bin", out + "/critic.bin", std::filesystem::copy_options::overwrite_existing);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 4 && !strcmp(argv[1], "gen")) return gen(argc, argv);
    if (argc > 6 && !strcmp(argv[1], "fit")) return fit(argc, argv);
    return fprintf(stderr, "usage: see the top of engine/distill.cpp\n"), 1;
}
