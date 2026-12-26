// Plays raw networks (or "orig" / "random") against each other, both colours, no search.
// Usage: arena <a> <b> [games] [temperature]
#include <thread>
#include "bots.h"
#include "features.h"
#include "net.h"
using namespace cc;

struct Player { std::string name; Net net; };

int main(int argc, char** argv) {
    Player p[2];
    for (int i = 0; i < 2; i++) {
        p[i].name = argv[1 + i];
        if (p[i].name != "orig" && p[i].name != "random" && !p[i].net.load(p[i].name, POLICY_IN)) return fprintf(stderr, "cannot load %s\n", argv[1 + i]), 1;
    }
    const int games = argc > 3 ? atoi(argv[3]) : 4000, NT = 4;
    const float temp = argc > 4 ? atof(argv[4]) : 1.f;
    long res[4][2][3] = {};  // thread, colour of a, win/draw/loss
    std::vector<std::thread> th;
    for (int t = 0; t < NT; t++) th.emplace_back([&, t] {
        Rng rng(1000 + t);
        const int B = std::max(2, games / NT);
        std::vector<State> s(B);
        for (auto& x : s) x.random(rng);
        std::vector<uint16_t> f(size_t(B) * MAX_FEATS);
        std::vector<const uint16_t*> ptr(B);
        std::vector<int> cnt(B), who(B);
        Acts ac;
        for (bool any = true; any;) {
            any = false;
            for (int k = 0; k < 2; k++) {  // games with index parity i: player a has colour i&1
                int n = 0;
                for (int i = 0; i < B; i++) if (!s[i].result && s[i].ply < 300 && ((s[i].side ^ (i & 1)) == k)) {
                    any = true;
                    if (p[k].name == "orig") { s[i].play(originalBot(s[i], rng)); continue; }
                    if (p[k].name == "random") { s[i].play(randomBot(s[i], rng)); continue; }
                    ptr[n] = &f[size_t(n) * MAX_FEATS];
                    cnt[n] = features(s[i], &f[size_t(n) * MAX_FEATS]).policy;
                    who[n++] = i;
                }
                if (!n) continue;
                forward(p[k].net, ac, ptr.data(), cnt.data(), n, NUM_ACTIONS);
                for (int j = 0; j < n; j++) {
                    int16_t m[MAX_MOVES]; float pr[MAX_MOVES];
                    State& x = s[who[j]];
                    const int c = x.legal(m);
                    policyOf(&ac.o[size_t(j) * p[k].net.outp], m, c, pr, temp);
                    x.play(m[sample(pr, c, rng)]);
                }
            }
        }
        for (int i = 0; i < B; i++) res[t][i & 1][1 - s[i].score(i & 1)]++;
    });
    for (auto& x : th) x.join();
    double tot = 0, n = 0;
    for (int c = 0; c < 2; c++) {
        long w = 0, d = 0, l = 0;
        for (int t = 0; t < NT; t++) { w += res[t][c][0]; d += res[t][c][1]; l += res[t][c][2]; }
        printf("  as %s: +%ld =%ld -%ld  score %.3f\n", c ? "blue" : "red ", w, d, l, (w + d * 0.5) / (w + d + l));
        tot += w + d * 0.5; n += w + d + l;
    }
    printf("%s vs %s: %.3f +- %.3f\n", argv[1], argv[2], tot / n, 0.5 / std::sqrt(n));
}
