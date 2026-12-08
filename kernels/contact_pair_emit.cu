// Emit canonical overlap pairs from the same sorted IDs and 27 disjoint cell
// ranges consumed by contact_counts.ptx. Caller supplies exclusive-scan offsets
// of per-lane contact counts and a bounded pair buffer of pair_capacity entries.
// Output layout: pairs[2 * slot] = i, pairs[2 * slot + 1] = j, with i < j.
// status is an OR-ed u32 bitfield: 1=malformed range/ID/radius, 2=offset/count
// inconsistency or output-capacity overflow. On error output is scratch only.
using uint32_t = unsigned int;
using uint64_t = unsigned long long;

extern "C" __global__ void contact_pair_emit(
    const float* arena,       // Eight planes; xyz at 0..2, radius at 6.
    const uint32_t* ids,      // sorted dense IDs, padded to stride
    const uint32_t* ranges,   // starts[active*27], lengths[active*27]
    const uint32_t* valid,    // one validity flag per candidate range
    const uint32_t* offsets,  // exclusive scan with offsets[active] = total pair count
    uint32_t* pairs,          // interleaved canonical endpoint IDs
    uint32_t* status,         // device-resident OR status
    uint32_t cap,
    uint32_t active,
    uint32_t pair_capacity,
    float width)
{
    const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= active) return;

    if (!(width > 0.0f) || !isfinite(width)) {
        atomicOr(status, 1u);
        return;
    }
    const double half_width = (double)width * 0.5;
    const uint32_t i = ids[lane];
    if (i >= active) {
        atomicOr(status, 1u);
        return;
    }

    const double xi = (double)arena[i];
    const unsigned long long stride = cap;
    const double yi = (double)arena[stride + i];
    const double zi = (double)arena[2u * stride + i];
    const double ri = (double)arena[6u * stride + i];
    if (!(ri > 0.0) || ri > half_width) {
        atomicOr(status, 1u);
        return;
    }

    const uint32_t lane_begin = offsets[lane];
    const uint32_t lane_end = offsets[lane + 1u];
    if (lane_end < lane_begin || lane_end > pair_capacity) {
        atomicOr(status, 2u);
        return;
    }
    uint32_t emitted = 0;
    const uint32_t base = lane * 27u;
    for (uint32_t cell = 0; cell < 27u; ++cell) {
        const uint32_t q = base + cell;
        if (valid[q] == 0u) continue;

        const uint32_t start = ranges[q];
        const uint32_t length = ranges[active * 27u + q];
        if (start > active || length > active - start) {
            atomicOr(status, 1u);
            return;
        }
        uint32_t jpos = start;
        const uint32_t after_i = lane + 1u;
        if (jpos < after_i) jpos = after_i;
        const uint32_t end = start + length;
        for (; jpos < end; ++jpos) {
            const uint32_t j = ids[jpos];
            if (j >= active) {
                atomicOr(status, 1u);
                return;
            }
            const double dx = xi - (double)arena[j];
            const double dy = yi - (double)arena[stride + j];
            const double dz = zi - (double)arena[2u * stride + j];
            const double rj = (double)arena[6u * stride + j];
            if (!(rj > 0.0) || rj > half_width) {
                atomicOr(status, 1u);
                return;
            }
            const double sum = ri + rj;
            const double d2 = fma(dz, dz, fma(dy, dy, dx * dx));
            if (d2 < sum * sum) {
                if (emitted >= lane_end - lane_begin) {
                    atomicOr(status, 2u);
                    return;
                }
                const uint64_t slot = (uint64_t)lane_begin + emitted;
                const uint32_t lo = i < j ? i : j;
                const uint32_t hi = i < j ? j : i;
                pairs[2u * slot] = lo;
                pairs[2u * slot + 1u] = hi;
                ++emitted;
            }
        }
    }
    // Exclusive-scan sentinel provides each lane's exact expected span.
    const uint32_t begin = offsets[lane];
    const uint32_t finish = offsets[lane + 1u];
    if (finish < begin || finish > pair_capacity || emitted != finish - begin) {
        atomicOr(status, 2u);
    }
}
