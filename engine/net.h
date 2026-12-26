// Small MLP with a sparse binary input layer, three hidden layers and one residual connection.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "game.h"

namespace cc {

#if defined(__wasm__)
constexpr int VW = 4, MR = 4, NR = 2;
#elif defined(__AVX512F__)
constexpr int VW = 16, MR = 6, NR = 4;
#else
constexpr int VW = 8, MR = 4, NR = 2;
#endif
typedef float vf __attribute__((vector_size(VW * 4)));
typedef float vfu __attribute__((vector_size(VW * 4), aligned(4)));

template <int M, int V>
inline void kernel(int kk, const float* a, int rs, int cs, const float* b, int ldb, float* c, int ldc) {
    vf acc[M][V];
    for (int i = 0; i < M; i++) for (int v = 0; v < V; v++) acc[i][v] = *(const vfu*)(c + i * ldc + v * VW);
    for (int k = 0; k < kk; k++) {
        const float* bk = b + k * ldb;
        for (int i = 0; i < M; i++) {
            const float x = a[i * rs + k * cs];
            for (int v = 0; v < V; v++) acc[i][v] += x * *(const vfu*)(bk + v * VW);
        }
    }
    for (int i = 0; i < M; i++) for (int v = 0; v < V; v++) *(vfu*)(c + i * ldc + v * VW) = acc[i][v];
}

// C[m x n] += A[m x k] * B[k x n]; A has strides rs, cs; n is padded to a multiple of VW.
inline void gemm(int m, int k, int n, const float* a, int rs, int cs, const float* b, int ldb, float* c, int ldc) {
    constexpr int KB = 256;
    for (int k0 = 0; k0 < k; k0 += KB) {
        const int kk = std::min(KB, k - k0);
        for (int j = 0; j < n;) {
            const bool wide = n - j >= NR * VW;
            for (int i = 0; i < m;) {
                const float *ap = a + i * rs + k0 * cs, *bp = b + k0 * ldb + j;
                float* cp = c + i * ldc + j;
                if (m - i >= MR) {
                    wide ? kernel<MR, NR>(kk, ap, rs, cs, bp, ldb, cp, ldc) : kernel<MR, 1>(kk, ap, rs, cs, bp, ldb, cp, ldc);
                    i += MR;
                } else {
                    wide ? kernel<1, NR>(kk, ap, rs, cs, bp, ldb, cp, ldc) : kernel<1, 1>(kk, ap, rs, cs, bp, ldb, cp, ldc);
                    i++;
                }
            }
            j += wide ? NR * VW : VW;
        }
    }
}

inline int pad(int n) { return (n + 15) / 16 * 16; }

struct Net {
    int in, h1, h2, h3, out, outp;
    std::vector<float> p;  // w1 b1 w2 b2 w3 b3 w4 b4
    size_t ow1, ob1, ow2, ob2, ow3, ob3, ow4, ob4;

    void shape(int in_, int h1_, int h2_, int h3_, int out_) {
        in = in_; h1 = pad(h1_); h2 = pad(h2_); h3 = pad(h3_); out = out_; outp = pad(out_);
        size_t o = 0;
        auto take = [&](size_t n) { size_t r = o; o += n; return r; };
        ow1 = take(size_t(in) * h1); ob1 = take(h1);
        ow2 = take(size_t(h1) * h2); ob2 = take(h2);
        ow3 = take(size_t(h2) * h3); ob3 = take(h3);
        ow4 = take(size_t(h3) * outp); ob4 = take(outp);
        p.assign(o, 0.f);
    }
    void init(Rng& rng) {
        auto fill = [&](size_t o, size_t n, float sd) {
            for (size_t i = 0; i < n; i++) {
                float u = std::sqrt(-2.f * std::log(rng.uniform() + 1e-7f)) * std::cos(6.2831853f * rng.uniform());
                p[o + i] = u * sd;
            }
        };
        fill(ow1, size_t(in) * h1, std::sqrt(2.f / 80));
        fill(ow2, size_t(h1) * h2, std::sqrt(2.f / h1));
        fill(ow3, size_t(h2) * h3, std::sqrt(1.f / h2));
        fill(ow4, size_t(h3) * outp, 0.01f / std::sqrt(float(h3)));
    }
    bool save(const std::string& f) const {
        FILE* fp = fopen((f + ".tmp").c_str(), "wb");
        if (!fp) return false;
        int hd[6] = {0x43434e31, in, h1, h2, h3, out};
        fwrite(hd, 4, 6, fp);
        fwrite(p.data(), 4, p.size(), fp);
        fclose(fp);
        return rename((f + ".tmp").c_str(), f.c_str()) == 0;
    }
    // Older files with fewer inputs get zero weights for the new ones, which changes nothing.
    bool load(const std::string& f, int inputs = 0) {
        FILE* fp = fopen(f.c_str(), "rb");
        if (!fp) return false;
        int hd[6];
        bool ok = fread(hd, 4, 6, fp) == 6 && hd[0] == 0x43434e31;
        if (ok) {
            shape(std::max(hd[1], inputs), hd[2], hd[3], hd[4], hd[5]);
            const size_t a = size_t(hd[1]) * h1, b = p.size() - ob1;
            ok = fread(p.data(), 4, a, fp) == a && fread(p.data() + ob1, 4, b, fp) == b;
        }
        fclose(fp);
        return ok;
    }
};

// Activations of one batch.
struct Acts {
    std::vector<float> a1, a2, a3, r3, o;
    void size(const Net& n, int b) {
        a1.resize(size_t(b) * n.h1); a2.resize(size_t(b) * n.h2); a3.resize(size_t(b) * n.h3); r3.resize(size_t(b) * n.h3);
        o.resize(size_t(b) * n.outp);
    }
};

inline void bias(float* x, const float* b, int rows, int n) {
    for (int i = 0; i < rows; i++) std::memcpy(x + size_t(i) * n, b, n * 4);
}
inline void relu(float* x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] > 0 ? x[i] : 0; }

// feats[i] points at cnt[i] active input indices. Only the first `outs` outputs are computed (0 = all).
inline void forward(const Net& n, Acts& t, const uint16_t* const* feats, const int* cnt, int b, int outs = 0) {
    t.size(n, b);
    const float* p = n.p.data();
    for (int i = 0; i < b; i++) {
        float* y = t.a1.data() + size_t(i) * n.h1;
        std::memcpy(y, p + n.ob1, n.h1 * 4);
        int k = 0;
        for (; k + 4 <= cnt[i]; k += 4) {
            const float *w0 = p + n.ow1 + size_t(feats[i][k]) * n.h1, *w1 = p + n.ow1 + size_t(feats[i][k + 1]) * n.h1,
                        *w2 = p + n.ow1 + size_t(feats[i][k + 2]) * n.h1, *w3 = p + n.ow1 + size_t(feats[i][k + 3]) * n.h1;
            for (int j = 0; j < n.h1; j++) y[j] += w0[j] + w1[j] + w2[j] + w3[j];
        }
        for (; k < cnt[i]; k++) {
            const float* w = p + n.ow1 + size_t(feats[i][k]) * n.h1;
            for (int j = 0; j < n.h1; j++) y[j] += w[j];
        }
    }
    relu(t.a1.data(), size_t(b) * n.h1);
    bias(t.a2.data(), p + n.ob2, b, n.h2);
    gemm(b, n.h1, n.h2, t.a1.data(), n.h1, 1, p + n.ow2, n.h2, t.a2.data(), n.h2);
    relu(t.a2.data(), size_t(b) * n.h2);
    bias(t.r3.data(), p + n.ob3, b, n.h3);
    gemm(b, n.h2, n.h3, t.a2.data(), n.h2, 1, p + n.ow3, n.h3, t.r3.data(), n.h3);
    relu(t.r3.data(), size_t(b) * n.h3);
    for (size_t i = 0; i < size_t(b) * n.h3; i++) t.a3[i] = t.r3[i] + t.a2[i];  // h2 == h3
    bias(t.o.data(), p + n.ob4, b, n.outp);
    gemm(b, n.h3, outs ? pad(outs) : n.outp, t.a3.data(), n.h3, 1, p + n.ow4, n.outp, t.o.data(), n.outp);
}

struct Grad {
    std::vector<float> g, d1, d2, d3, w2t, w3t, w4t;
    void size(const Net& n) { g.assign(n.p.size(), 0.f); }
    static void transpose(const float* w, int r, int c, std::vector<float>& t) {
        t.resize(size_t(r) * c);
        for (int i = 0; i < r; i += 16) for (int j = 0; j < c; j += 16)
            for (int x = i; x < i + 16; x++) for (int y = j; y < j + 16; y++) t[size_t(y) * r + x] = w[size_t(x) * c + y];
    }
    void refresh(const Net& n) {  // call after every parameter change
        transpose(&n.p[n.ow2], n.h1, n.h2, w2t);
        transpose(&n.p[n.ow3], n.h2, n.h3, w3t);
        transpose(&n.p[n.ow4], n.h3, n.outp, w4t);
    }
    // dout: dLoss/dOutput, b x outp
    void backward(const Net& n, const Acts& t, const float* dout, const uint16_t* const* feats, const int* cnt, int b) {
        auto sumRows = [&](float* dst, const float* d, int w) {
            for (int i = 0; i < b; i++) for (int j = 0; j < w; j++) dst[j] += d[size_t(i) * w + j];
        };
        gemm(n.h3, b, n.outp, t.a3.data(), 1, n.h3, dout, n.outp, &g[n.ow4], n.outp);
        sumRows(&g[n.ob4], dout, n.outp);
        d3.assign(size_t(b) * n.h3, 0.f);
        gemm(b, n.outp, n.h3, dout, n.outp, 1, w4t.data(), n.h3, d3.data(), n.h3);
        d2 = d3;  // residual path
        for (size_t i = 0; i < d3.size(); i++) if (t.r3[i] <= 0) d3[i] = 0;
        gemm(n.h2, b, n.h3, t.a2.data(), 1, n.h2, d3.data(), n.h3, &g[n.ow3], n.h3);
        sumRows(&g[n.ob3], d3.data(), n.h3);
        gemm(b, n.h3, n.h2, d3.data(), n.h3, 1, w3t.data(), n.h2, d2.data(), n.h2);
        for (size_t i = 0; i < d2.size(); i++) if (t.a2[i] <= 0) d2[i] = 0;
        gemm(n.h1, b, n.h2, t.a1.data(), 1, n.h1, d2.data(), n.h2, &g[n.ow2], n.h2);
        sumRows(&g[n.ob2], d2.data(), n.h2);
        d1.assign(size_t(b) * n.h1, 0.f);
        gemm(b, n.h2, n.h1, d2.data(), n.h2, 1, w2t.data(), n.h1, d1.data(), n.h1);
        for (size_t i = 0; i < d1.size(); i++) if (t.a1[i] <= 0) d1[i] = 0;
        sumRows(&g[n.ob1], d1.data(), n.h1);
        for (int i = 0; i < b; i++) {
            const float* d = d1.data() + size_t(i) * n.h1;
            for (int k = 0; k < cnt[i]; k++) {
                float* w = &g[n.ow1 + size_t(feats[i][k]) * n.h1];
                for (int j = 0; j < n.h1; j++) w[j] += d[j];
            }
        }
    }
};

// Softmax over the legal moves only.
inline void policyOf(const float* logits, const int16_t* m, int n, float* pr, float temp = 1.f) {
    float mx = -1e30f, sum = 0;
    for (int i = 0; i < n; i++) mx = std::max(mx, logits[m[i]]);
    for (int i = 0; i < n; i++) sum += pr[i] = std::exp((logits[m[i]] - mx) / temp);
    for (int i = 0; i < n; i++) pr[i] /= sum;
}
inline int sample(const float* pr, int n, Rng& rng) {
    float u = rng.uniform();
    for (int i = 0; i < n - 1; i++) if ((u -= pr[i]) < 0) return i;
    return n - 1;
}

}  // namespace cc
