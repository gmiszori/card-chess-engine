// Plays two configured players against each other; positions are mirrored so that each deal is played with both colours.
// Usage: match <dirA>[,key=value...] <dirB>[,key=value...] [games] [threads] [seconds] [seed]
//   keys: evals (0 = raw net), depth, eta, temp (final move choice), btemp, batch, reply, reta, own, tactics,
//   rival (directory of the net that plays the opponent's moves in rollouts), rtemp (its temperature).  dir "orig" = original bot.
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include "bots.h"
#include "search.h"
using namespace cc;

struct Player {
    std::string dir;
    Net pol, crit, rival;
    std::string rivalDir;
    float rtemp = 1;
    SearchParams prm;
    long evals = 0;
    float temp = 1;
    bool parse(const std::string& a) {
        size_t i = a.find(',');
        dir = a.substr(0, i);
        while (i != std::string::npos) {
            size_t j = a.find(',', i + 1);
            std::string kv = a.substr(i + 1, j == std::string::npos ? j : j - i - 1), k = kv.substr(0, kv.find('='));
            i = j;
            if (k == "rival") { rivalDir = kv.substr(6); continue; }
            double v = atof(kv.c_str() + kv.find('=') + 1);
            if (k == "evals") evals = v; else if (k == "depth") prm.depth = v; else if (k == "eta") prm.eta = v;
            else if (k == "temp") temp = v; else if (k == "btemp") prm.beliefTemp = v; else if (k == "batch") prm.batch = v;
            else if (k == "reply") prm.reply = v; else if (k == "reta") prm.replyEta = v;
            else if (k == "own") prm.own = v; else if (k == "tactics") prm.tactics = v;
            else if (k == "rtemp") rtemp = v;
            else return false;
        }
        if (!rivalDir.empty() && !rival.load(rivalDir + "/policy.bin", POLICY_IN)) return false;
        return dir == "orig" || (pol.load(dir + "/policy.bin", POLICY_IN) && crit.load(dir + "/critic.bin", CRITIC_IN));
    }
};

int main(int argc, char** argv) {
    Player p[2];
    for (int i = 0; i < 2; i++) if (!p[i].parse(argv[1 + i])) return fprintf(stderr, "bad player %s\n", argv[1 + i]), 1;
    const int games = argc > 3 ? atoi(argv[3]) : 200, NT = argc > 4 ? atoi(argv[4]) : 4;
    const double limit = argc > 5 ? atof(argv[5]) : 1e9;  // no new deal is started after this
    const long seed = argc > 6 ? atol(argv[6]) : 0;  // different seeds play different deals
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next{0};
    std::mutex mu;
    double sc = 0, sq = 0, byCol[2] = {}, len = 0; int done = 0, wdl[3] = {};
    std::vector<std::thread> th;
    for (int t = 0; t < NT; t++) th.emplace_back([&, t] {
        Search se[2] = {{p[0].pol, p[0].crit, p[0].prm, uint64_t(77 + t + seed * 100003)}, {p[1].pol, p[1].crit, p[1].prm, uint64_t(1077 + t + seed * 100003)}};
        for (int i = 0; i < 2; i++) if (!p[i].rivalDir.empty()) { se[i].rival = &p[i].rival; se[i].rivalTemp = p[i].rtemp; }
        Rng rng(5000 + t + seed * 100003);
        WorldSampler blind;
        for (int g; (g = next++) < games / 2 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < limit;) {
            Rng deal(900000 + g + seed * 100003);
            State start; start.random(deal);
            double pair = 0;
            for (int col = 0; col < 2; col++) {  // colour of player A
                State s = start;
                while (!s.result && s.ply < 300) {
                    const int k = s.side ^ col;
                    int a;
                    if (p[k].dir == "orig") a = originalBot(s, rng);
                    else if (p[k].evals) {
                        // The true ranks of the hidden enemy cards are shuffled first, so the search cannot use them.
                        blind.init(s, nullptr, 1, rng);
                        a = se[k].run(blind.world(), p[k].evals, p[k].temp);
                    }
                    else {
                        uint16_t f[MAX_FEATS]; const uint16_t* fp = f; int c = features(s, f).policy;
                        int16_t m[MAX_MOVES]; float pr[MAX_MOVES];
                        const int n = se[k].moves(s, m);
                        forward(p[k].pol, se[k].acts, &fp, &c, 1, NUM_ACTIONS);
                        policyOf(se[k].acts.o.data(), m, n, pr, std::max(0.01f, p[k].temp));
                        a = m[sample(pr, n, rng)];
                    }
                    s.play(a);
                }
                const double r = 0.5 + 0.5 * s.score(col);
                pair += r / 2;
                std::lock_guard<std::mutex> l(mu);
                byCol[col] += r; len += s.ply; wdl[1 - s.score(col)]++;
            }
            std::lock_guard<std::mutex> l(mu);
            sc += pair; sq += pair * pair; done++;
        }
    });
    for (auto& x : th) x.join();
    const double m = sc / done, se = std::sqrt(std::max(0.0, sq / done - m * m) / done);
    printf("%s vs %s: %.3f +- %.3f (red %.3f, blue %.3f, %d games, length %.0f) +%d =%d -%d\n", argv[1], argv[2], m, se, byCol[0] / done, byCol[1] / done, done * 2, len / done / 2, wdl[0], wdl[1], wdl[2]);
}
