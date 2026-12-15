#pragma once

namespace qwenedge::native {

enum class Pass {
    Prefill,
    Verify,
    Propose,
    ProposeScored,
    Inject,
    MtpSeed,
    MtpFirst,
    MtpNext,
    DraftVerify,
    VerifyKnown,
    MtpPropose,
    MtpChain,
    WarmPrefill,
    ProposeSubset,
    ProposeTree,
    ProposeTreeSubset,
    VerifyTree,
    CommitTree
};
struct PrefillShape {
    bool dense_first = false, long_prompt = false;
    // Absolute start only for Q8 groups that include a dense prefix.
    int dense_start = -1;
    int bank_rows = 0;
    bool final_layer_kv_only_prefix = false;
    bool operator==(const PrefillShape &) const = default;
};

} // namespace qwenedge::native
