// Exclusive prefix scan for contact_counts output. One CUDA thread serially scans
// all resident counts: correctness-first baseline, O(active) work and O(1) scratch.
// Replace with hierarchical scan only when measured workloads justify added scratch.
//
// Contract: counts[0..active) are fully initialized device-resident per-lane counts.
// On success, offsets[0] = 0, offsets[k] = sum(counts[0..k)), and offsets[active]
// is the total pair count. total receives that exact sum as u64 on every invocation.
// If total exceeds pair_capacity or UINT32_MAX, OR status bit 2 and do not write
// any offsets; total still reports required capacity, allowing caller to resize/retry.
// The uint64 total cannot overflow: active and each count are uint32.
using uint32_t = unsigned int;
using uint64_t = unsigned long long;

extern "C" __global__ void contact_pair_offsets(
    const uint32_t* counts,
    uint32_t* offsets,       // active + 1 elements; unchanged on overflow
    uint64_t* total,         // one element; exact sum, including overflow case
    uint32_t* status,        // OR-ed status: 2 = output capacity/offset overflow
    uint32_t active,
    uint32_t pair_capacity)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    uint64_t sum = 0ull;
    for (uint32_t i = 0u; i < active; ++i)
        sum += (uint64_t)counts[i];

    *total = sum;
    if (sum > (uint64_t)pair_capacity || sum > 0xffffffffull) {
        atomicOr(status, 2u);
        return;
    }

    uint32_t prefix = 0u;
    offsets[0] = 0u;
    for (uint32_t i = 0u; i < active; ++i) {
        prefix += counts[i];
        offsets[i + 1u] = prefix;
    }
}
