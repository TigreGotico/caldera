// tests/kernels/gqa_prompt128_parity.cpp - gqa_prompt_attn_128 (an int8 cache, heads 128 wide) against a double-precision
// reference on the dequantized cells, at rows on and around the block and key-tile edges. --bench times it beside
// gqa_window_attn_segs on the same chunk. Exit 77 without a GPU, or when the backend does not build the kernel.
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HD = 128;
std::mt19937 rng(5);

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::puts("FAIL upload");
        std::exit(1);
    }
    return d;
}

struct Cells {
    std::vector<int8_t> c;
    std::vector<uint16_t> s;
    float at(size_t i) const { return c[i] * f32_from_f16(s[i / 64]); }
};
Cells cells(size_t n) {
    std::normal_distribution<float> nd;
    Cells r{std::vector<int8_t>(n), std::vector<uint16_t>(n / 64)};
    for (size_t g = 0; g < n / 64; ++g) {
        float x[64], a = 0;
        for (float& v : x) a = std::max(a, std::fabs(v = nd(rng)));
        r.s[g] = f16_from_f32(a / 127);
        const float s = f32_from_f16(r.s[g]);
        for (int i = 0; i < 64; ++i) r.c[g * 64 + i] = (int8_t) std::max(-127.f, std::min(127.f, std::nearbyint(x[i] / s)));
    }
    return r;
}

// a query rounded to int8 per 64 values, as the kernel reads it
std::vector<float> rounded(const float* q) {
    std::vector<float> r(q, q + HD);
    for (int g = 0; g < HD; g += 64) {
        float a = 0;
        for (int i = 0; i < 64; ++i) a = std::max(a, std::fabs(q[g + i]));
        for (int i = 0; i < 64; ++i) r[g + i] = a > 0 ? std::nearbyint(q[g + i] * (127 / a)) * (a / 127) : 0.f;
    }
    return r;
}

int run(int nh, int nkv, int64_t pos, int T, bool bench) {
    const int64_t L = pos + T;
    std::normal_distribution<float> nd;
    std::vector<float> q((size_t) T * nh * HD);
    for (float& v : q) v = 2 * nd(rng);
    const Cells k = cells((size_t) L * nkv * HD), v = cells((size_t) L * nkv * HD);
    KvInt8 q8;
    q8.k = up(k.c); q8.v = up(v.c); q8.ks = up(k.s); q8.vs = up(v.s);
    float *dq = up(q), *out = up(std::vector<float>(q.size()));
    if (!gqa_prompt_attn_128(dq, nh, nkv, pos, T, out, nullptr, q8)) std::exit(77);
    std::vector<float> got(q.size());
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::puts("FAIL launch");
        return 1;
    }
    double worst = 0;
    bool finite = true;
    for (float g : got) finite = finite && std::isfinite(g);
    for (int t : {0, 1, 31, 32, 33, 63, 64, 65, 127, T / 2, T - 2, T - 1}) {
        if (t < 0 || t >= T) continue;
        for (int h : {0, 1, nh / 2, nh - 1}) {
            const int kh = h / (nh / nkv);
            const std::vector<float> qr = rounded(&q[((size_t) t * nh + h) * HD]);
            const int64_t n = pos + t + 1;
            std::vector<double> p((size_t) n), w(HD);
            double mx = -1e300, sum = 0;
            for (int64_t c = 0; c < n; ++c) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += (double) qr[i] * k.at(((size_t) c * nkv + kh) * HD + i);
                mx = std::max(mx, p[c] = d / std::sqrt(128.0));
            }
            for (double& x : p) sum += x = std::exp(x - mx);
            for (int64_t c = 0; c < n; ++c)
                for (int i = 0; i < HD; ++i) w[i] += p[c] / sum * v.at(((size_t) c * nkv + kh) * HD + i);
            for (int i = 0; i < HD; ++i) worst = std::max(worst, std::abs(got[((size_t) t * nh + h) * HD + i] - w[i]));
        }
    }
    const bool ok = finite && worst <= 2e-2;   // gqa_attn_parity's bound for the 256-wide launch
    std::printf("%d heads on %d, %d rows at %lld: max abs %.3g on the int8-rounded queries: %s\n", nh, nkv, T, (long long) pos,
                worst, ok ? "ok" : "FAIL");
    if (bench) {
        GqaWindowSeg seg;
        seg.pos0 = pos; seg.T = T; seg.hi = seg.window = seg.cap = L; seg.causal = true; seg.q8 = q8;
        float* scr = nullptr;
        if (cudaMalloc(&scr, gqa_decode_scratch_floats(L, T, nh, HD) * 4) != cudaSuccess) return 1;
        const auto ms = [&](auto f) {
            f();
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 5; ++i) f();
            cudaDeviceSynchronize();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
        };
        const double a = ms([&] { gqa_window_attn_segs(dq, nh, nkv, HD, &seg, 1, scr, L, out, nullptr, false, nullptr); });
        const double b = ms([&] { gqa_prompt_attn_128(dq, nh, nkv, pos, T, out, nullptr, q8); });
        std::printf("  window kernel %.2f ms, prompt kernel %.2f ms\n", a, b);
        cudaFree(scr);
    }
    for (void* p : {(void*) q8.k, (void*) q8.v, (void*) q8.ks, (void*) q8.vs, (void*) dq, (void*) out}) cudaFree(p);
    return !ok;
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int fails = run(32, 8, 0, 9, false) + run(32, 8, 0, 300, false) + run(28, 4, 1000, 77, false) + run(32, 8, 0, 4096, bench) +
                run(32, 8, 8192, 4096, bench);
    std::puts(fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
