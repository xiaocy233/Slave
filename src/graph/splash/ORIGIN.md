# Splash DFlash tree implementation

Source: https://github.com/incoai/splash
Local source commit: `fff7d4e0e6ad34ffb47ed743f824c5727e7915dd`
License: Apache-2.0 (LICENSE).

The copied host policy and ABI files retain upstream algorithms; local include paths are flattened.
`src/backend/metal/dflash_tree.metal` copies the selector and tree layout kernels from `runtime/metal/kernels/decode/sampling.metal`. Changes: draft logits omit the anchor row; selector hidden is FP32, matching Slave; identifiers retain upstream names. Target tree state handling is implemented separately for Slave layouts.

- `runtime/metal/abi/ExecutionGeometry.h` SHA256 `ed99fe61bce8ac34252cad1abe999027a19ae6d0d0782691501570df4654b77c`
- `runtime/metal/abi/VerifyTree.h` SHA256 `80227c4940b120ceba5dc6424ee9132b88f52b8b0074409a3c8efb77947c1011`
- `runtime/metal/abi/Sampling.h` SHA256 `d97c7b0b5444b620ce92cdea28e024bd7ea599ce655c226fef448b154731a471`
- `runtime/ops/LaneRows.hpp` SHA256 `11ea36febdeaf6e9844a882b752974f761a200965fd680770f8a773550d1fdb5`
- `runtime/model/VerifyBudget.hpp` SHA256 `36c4fe2c6509d7bea8f47108899ab696d42f0df1c1c472bcd7f2bd2132b3339e`
- `runtime/model/VerifyBudget.cpp` SHA256 `6b38d4408c6ded64327d1a94b4e6468bb023be4dfeab5942e63b84dc2a695404`
- `runtime/model/LookupProposals.hpp` SHA256 `a0364dadc90ef2ef7025d2370c6e9e1a2298662c7cd21c730468308cd6275e00`
- `runtime/model/LookupProposals.cpp` SHA256 `1c2e53def9d301745d3594e624f188a9159793a0d5a61369695c14da87af081b`
- `runtime/model/StepCosts.hpp` SHA256 `253e3560e2d840b2de57c9425a24f1cfe51009e059cb3857a0c0ca44afe4e2e8`
- `runtime/model/StepCosts.cpp` SHA256 `278f13aa314841e1ebd7c61be2ac9c434c1e13d6ac1229f0689e7aa5af0a24ed`
- `runtime/metal/kernels/decode/sampling.metal` SHA256 `4b227af8dd57e67ac741f31b02668aee75d45f6ca39c53f5ce30d28b2390821a`

## Additional DFlash execution adaptations (2026-12-10)

`src/model/dflash_affine.hpp` follows the BF16-to-AF4G64 quantizer and tiled plane packing. `src/backend/metal/dflash_mpp.metal` specializes the decode matrix traversal to one 16-row fragment, with BF16 input and FP32 output. `src/backend/metal/dflash_attention.metal` adapts split/reduce draft attention to Slave's FP16 token-major ring and FP32 query tensors; PV uses the token-major pattern from dense attention. This does not change the source GGUF file.

- `runtime/model/GgufPreparation.cpp` SHA256 `7c352256f46a71af794a618b81aeb0ca757930bc3fa0af52db80f7abe1a6cf65`
- `runtime/model/Bfloat16.hpp` SHA256 `948d6faad0caee521de9e2520928973a89d2596d0406124d54bedaff6416dae4`
- `runtime/metal/abi/QuantFormat.h` SHA256 `86a677d1f4d03f347c19dfd24e345c374636af7979930b66961c001dcb4c95aa`
- `runtime/metal/kernels/shared/gguf_repack.metal` SHA256 `2f07b44e81c963d3896407a314b2faab60e20a6ae9bdc22c797c56a1c5ede0d2`
- `runtime/metal/kernels/common/gguf_matrix_tile.h` SHA256 `02078aeb77fbb5dab2643ef1d2d3b11e8ec3c2bde70852c2e1933fdbe11a0c1d`
- `runtime/metal/kernels/common/gguf_staged.h` SHA256 `aac5c5a8345e166ed434d55fc8a4764c65d628455d4ceb1b5b99a069340296fe`
- `runtime/metal/kernels/decode/linear_gguf_matrix.metal` SHA256 `ef0dd7b989223c8c7240995aa2078ba00d5df7e4d7cc4033e2197628adff162f`
- `runtime/metal/kernels/decode/draft.metal` SHA256 `aafb0c0ff766313299650f4b6206dff1d6883ea363dd2f18332546616eac2db9`
- `runtime/metal/kernels/shared/dense_attention.metal` SHA256 `66bd04160f26fa0fd4890668c4f84141a629efdbe3384fdee0dbffb2fadbe7a0`

## Target projection and tree recurrence adaptations

`src/model/dense_planes.hpp` losslessly repacks Q8_0/Q6_K codes and scales into the same plane layout. Small matrix reads follow the shared four-column chunk traversal; large Prefill retains the existing GEMM after vector unpacking. `sm_gdn_tree_transform128` follows the backward-query identity in `gdn_decode_transform`, retaining Slave FP32 state, activations and compact delta records. It also transforms the keys to produce the delta records needed by Slave commits.

- `runtime/metal/kernels/decode/gdn.metal` SHA256 `f0eb16dc92f61cce68fa01a35167ae5606b225b9b0ce6da773d36247f530e381`
- `runtime/metal/kernels/common/moe_gguf_expert_tile.h` SHA256 `65d909ab03a66096af804504c57f62d543180865ab704b8e9e19d8d908c3d165`

## Expert plane cache

The QuantFormat/QuantTables/format-decoder headers below are copied under Apache-2.0. IQ3_S uses a compact 12+1-byte payload and 6-byte metadata unit, preserving all original codes/scales and the 110-byte native block size; this differs from upstream expanded IQ3_S. Kernels retain FP32 output and use half operands.
- `runtime/metal/abi/QuantFormat.h` SHA256 `86a677d1f4d03f347c19dfd24e345c374636af7979930b66961c001dcb4c95aa`
- `runtime/metal/abi/QuantTables.h` SHA256 `ad136b1119b63ec59470a447c08a286ca8d6a6f4d6fdc00c9cfce159a2cd449e`
- `runtime/metal/kernels/common/quant_formats.h` SHA256 `6316b5105d495bf7662037af1d3f5f992116c8ade3d9d16df24bd08350d1f64c`
- `runtime/metal/kernels/common/gguf_staged.h` SHA256 `aac5c5a8345e166ed434d55fc8a4764c65d628455d4ceb1b5b99a069340296fe`

## Expert slot replacement

SlotRecycler is copied without algorithm changes. Slave keeps its existing physical pools and Prefill floors; the integration pins in-flight prefetch and currently routed slots. Prefetch insertions enter the scan list and do not teach ghost frequency.
- `runtime/model/SlotRecycler.hpp` SHA256 `a78a362c61888e0b2da743fccad4f8be3e3d21a628bdcd46223217ae752d4dc2`
- `runtime/model/SlotRecycler.cpp` SHA256 `fbdb4f1e24480d53f990b3f3de07cfd3a3b21508aa0018e0dd20b6280d907d24`

CostLine integration adds `skipTiming`: a completed Slave cycle excluded from timing regression because its GGML graph was newly built still advances upstream's every-32-cycle exploration clock. Its samples, seed, fit, decay and exploration interval are unchanged.
