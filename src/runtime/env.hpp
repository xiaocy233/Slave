#pragma once
#include <cstdlib>

namespace slave::native {
inline bool env_flag(const char *name, bool fallback = false) {
    const char *setting = std::getenv(name);
    return setting ? std::atoi(setting) != 0 : fallback;
}
}
