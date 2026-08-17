# NSC (Neural-SVD Cache) - Implementation Plan

Status: Proposed - **Phase 3**
Target backend: Vulkan (native Windows)
Target hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB VRAM) via eGPU
Design decisions: rank 64, basis update every 256 tokens, full replacement storage

## Roadmap context

This project is split into phases, each tracked in its own document and session:
- **Phase 1** - RDNA4/eGPU optimisation + compatibility
  (`docs/REAPPLY-rdna4-egpu.md`): device detection, eGPU memory handling, mul_mat_id
  tiles, gated_delta_net, profiling tooling. This is the baseline the R9700 runs on.
- **Phase 2** - FP8 and INT4 optimisation (`docs/fp8-int4-optimization-plan.md`).
- **Phase 3** - NSC KV cache compression (this document).

Each phase is self-contained. This plan builds on the Phase 1 baseline but does not
assume or depend on Phase 2.

## 1. Objective

Reduce KV cache memory usage in llama.cpp by compressing the key/value cache into a
low-rank subspace using Randomized SVD. The compressed cache is stored and
reconstructed on demand during attention, trading a small amount of quality for a
large reduction in memory footprint.

## 2. Background

The original approach used HIP/ROCm kernels to target the RDNA 3.5/4 architecture of
the R9700 eGPU. Running ROCm under WSL2 failed with `hsa_init Failed` because the
eGPU is not visible to the WSL2 kernel, and AMD's WSL ROCm support is unstable for
eGPU/Thunderbolt setups.

This plan pivots to the existing native Windows **Vulkan** backend
(`ggml/src/ggml-vulkan/`), which already works on this machine
(`build-x64-windows-vulkan-release`). Vulkan compute shaders (GLSL) compiled to SPIR-V
provide the same functionality as the previously drafted HIP kernels.

Runtime assumptions from the Phase 1 baseline (from `REAPPLY-rdna4-egpu.md`):
- R9700 detected as RDNA4 (`gfx1201`), pipeline config with subgroup size 32.
- Run with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` to avoid the TB-link BAR penalty.
- Use `--device` (all GPUs visible) or `GGML_VK_VISIBLE_DEVICES` (single device); not both.

These are prerequisites/environment, not part of the NSC change itself.

## 3. Algorithm

NSC compresses the KV cache in three stages. For a per-head state with full dimension
`d` and token count `n`:

1. **Random Projection** - project the key/value history through a fixed random matrix
   `R` of size `[rank, d]`:
   `P = R * K`  (P is `[rank, n]`)

2. **Modified Gram-Schmidt (MGS)** - orthogonalize the projected basis:
   `P = Q * R_factor`  -> `Q` is `[rank, n]`, orthonormal columns

3. **Low-rank Compress / Reconstruct**
   - Compress new tokens: `K_comp = Q^T * K_new`
   - Reconstruct during attention: `K_approx = Q * K_comp`
   - Same operations apply to the V cache.

The cache stores the low-rank factors `(Q, K_comp)` and `(Q, V_comp)` instead of the
full `(K, V)`.

## 4. Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| rank | 64 | ~4x reduction for 256-dim heads, good quality |
| basis update every | 256 tokens | balance of accuracy vs compute |
| integration | replace storage | store only compressed factors |
| dtype | F32 initially | correctness first; F16 as a later refinement (not Phase 2 FP8/INT4) |

## 5. Files to Create / Modify

### New GLSL compute shaders
| File | Purpose |
|------|---------|
| `ggml/src/ggml-vulkan/vulkan-shaders/nsc_project.comp` | Random projection `P = R * K` |
| `ggml/src/ggml-vulkan/vulkan-shaders/nsc_mgs.comp` | Gram-Schmidt orthogonalization `P -> Q` |
| `ggml/src/ggml-vulkan/vulkan-shaders/nsc_compress.comp` | Compress `Q^T*K` and reconstruct `Q*K_comp` (mode flag) |

### ggml backend changes
| File | Change |
|------|--------|
| `ggml/include/ggml.h` | Add `GGML_OP_NSC_PROJECT`, `GGML_OP_NSC_MGS`, `GGML_OP_NSC_COMPRESS` before `GGML_OP_COUNT` |
| `ggml/src/ggml.c` | Tensor creation / shape helpers for the new ops |
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | Register shaders via `string_to_spv()` |

### ggml-vulkan C++ backend
| File | Change |
|------|--------|
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Push-constant structs; pipeline members in `vk_device_struct`; pipeline creation; `ggml_vk_op_get_pipeline()` cases; `ggml_vk_nsc_*()` dispatch functions; `ggml_vk_build_graph()` switch cases; `ggml_backend_vk_device_supports_op()` cases |

### KV cache layer
| File | Change |
|------|--------|
| `src/llama-kv-cache-nsc.h` | New `llama_kv_cache_nsc` class implementing `llama_memory_i` |
| `src/llama-kv-cache-nsc.cpp` | Implementation |
| `src/llama.cpp` | Register cache type (e.g. `--kv-cache-type nsc`) |
| `src/CMakeLists.txt` | Add new source files |

## 6. Implementation Steps

### Step 1 - GLSL compute shaders
1. `nsc_project.comp`: one workgroup per head chunk; read `K[head, d, n]` and `R[rank, d]`,
   write `P[head, rank, n]`. Workgroup 8x8.
2. `nsc_mgs.comp`: block-level Gram-Schmidt using shared memory; read `P`, write `Q`.
3. `nsc_compress.comp`: mode 0 compress (`Q^T * K_new`), mode 1 reconstruct (`Q * K_comp`).

### Step 2 - backend integration
For each op, mirror the pattern of `GGML_OP_SSM_SCAN` / `GGML_OP_RWKV_WKV6`:
- push-constant struct, pipeline member, pipeline creation in device init,
- case in `ggml_vk_op_get_pipeline()`, dispatch function, case in `ggml_vk_build_graph()`,
- case in `ggml_backend_vk_device_supports_op()`.

### Step 3 - ggml op definitions
- Add enum values, tensor shapes, and CPU reference implementation (fallback).

### Step 4 - KV cache type
- Implement `llama_kv_cache_nsc` and register it with the factory.

### Step 5 - build
- Add files to `src/CMakeLists.txt`; rebuild the Vulkan release target.

### Step 6 - verify
- Build succeeded.
- Run a small model with `--kv-cache-type nsc`.
- Compare output/perplexity vs baseline full cache.
- Profile VRAM usage before/after.

## 7. Design Decisions

- **Rank 64**: balances ~4x KV reduction against reconstruction quality.
- **Update every 256 tokens**: avoids per-token RSVD overhead.
- **Replace storage**: keeps the cache uniform; reconstruction happens on demand in the
  flash-attention path.

## 8. Open Questions

- Where to trigger the subspace update in the llama graph (hook point in `llama_kv_cache`).
- How to pass the random projection matrix `R` (per-model constant vs synthesized on CPU).
- Whether to apply NSC per-head (recommended) or across heads.
- Whether to keep recently inserted tokens uncompressed (hybrid) if quality suffers.

## 9. Risks

- Reconstruction quality loss on long contexts.
- SPIR-V compile / runtime pipeline errors on the R9700 driver.
- F32 rank-64 basis may still be large for very deep models; F16 storage is a later
  Phase 3 refinement (separate from the Phase 2 FP8/INT4 work) and out of initial scope.
