#pragma once
#include "model/model.hpp"

namespace slave::native {
#ifdef SLAVE_HAS_CUDA
bool supports_dense_q6();
bool dense_q6_weight(const Tensor *weight);
Tensor *dense_standard(ggml_context *, Tensor *weight, Tensor *q8, Tensor *live);
#endif
} // namespace slave::native
