#pragma once
#include <algorithm>
#include <cstddef>
#include <span>

namespace slave::native {
// Splash's Qwen draft subset: English/code/Chinese and special tokens.
// Out-of-subset context restores the full draft head. Target scoring is unchanged.
struct DFlashVocabulary {
    static constexpr int vocabulary = 248320;
    static constexpr int leading = 148288;
    static constexpr int trailing = 248000;
    static constexpr int columns = leading + vocabulary - trailing;
    static constexpr int window = 64;
    static constexpr bool contains(int token) {
        return token >= 0 && token < vocabulary && (token < leading || token >= trailing);
    }
    static bool use_subset(std::span<const int> committed) {
        auto recent = committed.last(std::min<std::size_t>(committed.size(), window));
        return !recent.empty() && std::all_of(recent.begin(), recent.end(), contains);
    }
};
} // namespace slave::native
