// Memory mapped again at an address range that was just given back: a fill by the compute queues has to land in the new
// pages, and the copy engine has to read it there. Needs a GPU with VMM; skips (77) without one.
#include "basalt/core/vmm.hpp"
#include "basalt/gpu/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace vmm = basalt::core::vmm;

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !vmm::supported()) {
        (void) cudaGetLastError();
        std::puts("no GPU with VMM: skipped");
        return 77;
    }
    constexpr int kParts = 8, kRounds = 200;
    const uint64_t g = vmm::granularity();
    // two ranges take turns, so a released page comes back under the other range's addresses
    uint8_t* va[2] = {vmm::reserve(kParts * g), vmm::reserve(kParts * g)};
    if (!va[0] || !va[1]) { std::puts("FAIL reserve"); return 1; }
    std::vector<uint8_t> all(g);
    int wrong = 0;
    // odd rounds map kept handles (map_handle), even ones new memory (map)
    unsigned long long kept[kParts] = {};
    for (auto& k : kept)
        if (!(k = vmm::create(g))) { std::puts("FAIL create"); return 1; }
    for (int r = 0; r < kRounds; ++r) {
        uint8_t* base = va[r % 2];
        unsigned long long h[kParts] = {};
        for (int i = 0; i < kParts; ++i) {
            const int v = (r * kParts + i) % 251 + 1;
            h[i] = r % 2 == 0 ? vmm::map(base + i * g, g) : vmm::map_handle(base + i * g, g, kept[i]) ? kept[i] : 0;
            if (!h[i] || cudaMemset(base + i * g, v, g) != cudaSuccess) {
                std::puts("FAIL map or fill");
                return 1;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { std::puts("FAIL synchronize"); return 1; }
        for (int i = 0; i < kParts; ++i) {
            const uint8_t v = (uint8_t) ((r * kParts + i) % 251 + 1);
            if (cudaMemcpy(all.data(), base + i * g, g, cudaMemcpyDeviceToHost) != cudaSuccess) { std::puts("FAIL read"); return 1; }
            wrong += std::any_of(all.begin(), all.end(), [&](uint8_t b) { return b != v; });
        }
        for (int i = kParts; i-- > 0;)
            if (!(r % 2 == 0 ? vmm::unmap(base + i * g, g, h[i]) : vmm::unmap_only(base + i * g, g))) { std::puts("FAIL unmap"); return 1; }
    }
    for (auto k : kept) vmm::release(k);
    vmm::release_range(va[0], kParts * g);
    vmm::release_range(va[1], kParts * g);
    std::printf("vmm_remap_test: %d of %d fills did not land in the new pages\n", wrong, kRounds * kParts);
    return wrong == 0 ? 0 : 1;
}
