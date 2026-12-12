// Called uniformly by a CTA. No host readback or extra selection kernel.
__device__ bool reuse_down_route(const int *ids, int jobs) {
    const int t = threadIdx.x;
    __shared__ int routes[64];
    if (t < 64) routes[t] = t < jobs ? ids[t] : -1;
    __syncthreads();
    const bool valid = t < jobs && t < 64 && routes[t] >= 0;
    bool first = valid;
    if (valid) for (int j = 0; j < t; ++j) first &= routes[j] != routes[t];
    const int count = __syncthreads_count(valid);
    const int unique = __syncthreads_count(first);
    // Require enough useful GPU work and at least 3x weight reuse to pay
    // for partial storage and the ordered merge. Sparse/unique routes fall back.
    return jobs >= 40 && count >= jobs / 2 && unique > 0 && count >= 3 * unique;
}
