// Prints random games so that tests/diff.mjs can replay them in the original JS.
#include "../engine/game.h"
#include <cstdio>
#include <cstdlib>
using namespace cc;

static void dump(const State& s) {
    printf("S");
    for (int i = 0; i < 24; i++) printf(" %d", s.bd[i]);
    printf(" | %d %d | %d %d |", s.slot[0], s.slot[1], s.life[0], s.life[1]);
    for (int c = 0; c < 26; c++) printf(" %d", s.vis[c]);
    printf(" |");
    for (int c = 0; c < 26; c++) if (s.pos[c] == CAPTURED) printf(" %d", c);
    printf("\n");
}

int main(int argc, char** argv) {
    const int games = argc > 1 ? atoi(argv[1]) : 100;
    Rng rng(argc > 2 ? atoi(argv[2]) : 1);
    for (int g = 0; g < games; g++) {
        State s; s.random(rng);
        printf("G\n"); dump(s);
        int16_t m[MAX_MOVES];
        while (!s.result && s.ply < 400) {
            const int n = s.legal(m), me = s.side;
            printf("L");
            for (int i = 0; i < n; i++) printf(" %d,%d", canon(me, m[i] >> 3), s.target(m[i]));
            printf("\n");
            // Prefer attacks and advances so that games reach promotions and endings.
            int a = m[rng.below(n)];
            for (int k = 0; k < 6 && ((a & 7) == SWAP || (a & 7) == L || (a & 7) == R); k++) a = m[rng.below(n)];
            printf("M %d %d\n", canon(me, a >> 3), s.target(a));
            s.play(a);
            if (s.promo >= 0) {
                const int k = s.legal(m);
                // The original always promotes blue to its highest captured card.
                const int p = me == BLUE ? m[k - 1] : m[rng.below(k)];
                printf("P %d\n", me * 13 + p - PROMO_BASE);
                s.play(p);
            }
            if (s.result) printf("R %d\n", s.result); else dump(s);
        }
        printf("E\n");
    }
}
