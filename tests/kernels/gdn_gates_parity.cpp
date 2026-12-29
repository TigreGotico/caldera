// tests/kernels/gdn_gates_parity.cpp - the part of the GDN window kernels that is built per block width, the gates alpha
// and beta: dec_gdn_gates against a double-precision CPU reference at every width and window size, and dec_gdn_rec's own
// gates against dec_gdn_gates bitwise. --bench times dec_gdn_gates. Exit 77 without a GPU.
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/gdn_window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

std::mt19937 rng(11);

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::puts("FAIL upload");
        std::exit(1);
    }
    return d;
}
std::vector<float> randn(size_t n, float sd) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}
float widen(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint16_t> randbf(size_t n, float sd) {
    const std::vector<float> f = randn(n, sd);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[i], 4);
        v[i] = (uint16_t) (u >> 16);
    }
    return v;
}

int run(int E, int hk, int hv, bool bench) {
    constexpr int SS = 128;
    const int T = kDecMaxT, C = 2 * hk * SS + hv * SS, VD = hv * SS;
    const std::vector<float> x = randn((size_t) T * E, 1.f), dt = randn(hv, 0.5f), sa = randn(hv, 0.5f);
    const std::vector<uint16_t> wa = randbf((size_t) hv * E, 0.02f), wb = randbf((size_t) hv * E, 0.02f);
    std::vector<double> ref(2 * (size_t) T * hv);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < hv; ++h) {
            double u = dt[h], v = 0;
            for (int i = 0; i < E; ++i) {
                u += (double) x[(size_t) t * E + i] * widen(wa[(size_t) h * E + i]);
                v += (double) x[(size_t) t * E + i] * widen(wb[(size_t) h * E + i]);
            }
            ref[(size_t) t * hv + h] = std::log1p(std::exp(u)) * sa[h];
            ref[(size_t) (T + t) * hv + h] = 1 / (1 + std::exp(-v));
        }
    DecRecArgs a;
    a.x = up(x); a.w_alpha = up(wa); a.w_beta = up(wb); a.dt = up(dt); a.ssm_a = up(sa);
    a.state = up(randn((size_t) SS * hv * SS + (size_t) C * 3, 0.05f));
    a.qkv = up(randn((size_t) T * C, 1.f)); a.conv_w = up(randn((size_t) C * 4, 0.5f));
    a.z = up(randn((size_t) T * VD, 1.f)); a.gamma = up(randn(SS, 1.f));
    a.C = C; a.n_embd = E; a.h_k = hk; a.h_v = hv; a.eps = 1e-6f;
    a.h = up(std::vector<float>((size_t) T * C)); a.gate = up(std::vector<float>((size_t) T * hv));
    a.beta = up(std::vector<float>((size_t) T * hv)); a.y = up(std::vector<float>((size_t) T * VD));
    a.o = up(std::vector<float>((size_t) T * VD)); a.yq = up(std::vector<uint8_t>((size_t) T * (VD / 32) * 36));
    float* gates = up(std::vector<float>(2 * (size_t) T * hv));
    cudaStream_t s;
    cudaStreamCreate(&s);
    int fails = 0;
    double worst = 0, worst_rel = 0;
    size_t differ = 0;
    std::vector<float> g(2 * (size_t) T * hv), al((size_t) T * hv), be((size_t) T * hv);
    for (int n = 1; n <= T; ++n) {
        dec_gdn_gates(a, n, gates, s);
        dec_gdn_rec(a, n, s);
        if (cudaStreamSynchronize(s) != cudaSuccess ||
            cudaMemcpy(g.data(), gates, 2 * (size_t) n * hv * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(al.data(), a.gate, (size_t) n * hv * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(be.data(), a.beta, (size_t) n * hv * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL n_embd %d: a launch failed at %d rows\n", E, n);
            return 1;
        }
        for (size_t i = 0; i < (size_t) n * hv; ++i)
            for (int k = 0; k < 2; ++k) {
                const float got = g[k * (size_t) n * hv + i];
                const double want = ref[k * (size_t) T * hv + i], e = std::abs(got - want);
                if (!(e <= 1e-5 * std::max(1.0, std::abs(want)))) ++fails;
                worst = std::max(worst, e);
                worst_rel = std::max(worst_rel, e / std::max(std::abs(want), 1e-6));
                differ += std::memcmp(&got, k ? &be[i] : &al[i], 4) != 0;
            }
    }
    std::printf("n_embd %d, %d value heads, 1-%d rows: max abs %.2e, max rel %.2e, %zu of the recurrence's gates differ: %s\n", E,
                hv, T, worst, worst_rel, differ, fails || differ ? "FAIL" : "ok");
    if (bench) {
        for (int i = 0; i < 20000; ++i) dec_gdn_gates(a, T, gates, s);   // the card's clock up
        cudaStreamSynchronize(s);
        for (int n : {1, 4, T}) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 500; ++i) dec_gdn_gates(a, n, gates, s);
            cudaStreamSynchronize(s);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500;
            std::printf("  %d rows: %.1f us, %.1f GFLOP/s\n", n, us, 4e-3 * n * hv * E / us);
        }
    }
    cudaStreamDestroy(s);
    for (const void* p : {(const void*) a.x, (const void*) a.w_alpha, (const void*) a.w_beta, (const void*) a.dt, (const void*) a.ssm_a,
                          (const void*) a.state, (const void*) a.qkv, (const void*) a.conv_w, (const void*) a.z, (const void*) a.gamma,
                          (const void*) a.h, (const void*) a.gate, (const void*) a.beta, (const void*) a.y, (const void*) a.o,
                          (const void*) a.yq, (const void*) gates})
        cudaFree(const_cast<void*>(p));
    return fails || differ;
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int fails = 0;
    fails += run(2048, 16, 32, bench);
    fails += run(2560, 16, 32, bench);
    fails += run(4096, 16, 32, bench);
    fails += run(5120, 16, 48, bench);
    std::puts(fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
