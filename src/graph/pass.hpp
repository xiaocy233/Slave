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
    int bank_rows = 0;
    bool final_layer_kv_only_prefix = false;
    bool operator==(const PrefillShape &) const = default;
};

} // namespace qwenedge::native
