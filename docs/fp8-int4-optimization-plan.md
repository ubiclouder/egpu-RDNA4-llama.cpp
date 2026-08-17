# FP8 and INT4 optimisation - Implementation Plan

Status: In progress - **Phase 2**
Target hardware: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB VRAM) via eGPU
Target backends: HIP/ROCm (native tensor-core kernels), Vulkan (deployment path)

## Roadmap context

This project is split into phases, each tracked in its own document and session:

- **Phase 1** - RDNA4/eGPU optimisation + compatibility (`docs/REAPPLY-rdna4-egpu.md`):
  device detection, eGPU memory handling, mul_mat_id tiles, gated_delta_net, profiling
  tooling. This is the baseline the R9700 runs on.
- **Phase 2** - FP8 and INT4 optimisation (this document).
- **Phase 3** - NSC (Neural-SVD Cache) KV compression (`docs/nsc-kv-cache-plan.md`).

Each phase is self-contained. Phase 2 does not depend on Phase 3, but its GPU kernels
share the Phase 1 hardware environment.

## 1. Objective

Add FP8 (E4M3) and native INT4 quantized types to llama.cpp and route them through the
R9700's tensor cores, using the published matrix throughput:

| precision | matrix TFLOPs/TOPs | with 2:4 sparsity |
|-----------|--------------------|-------------------|
| FP16      | 191                | 383               |
| FP8 (E4M3/E5M2) | 383         | 766               |
| INT8      | 383                | 766               |
| INT4      | 766                | 1531              |

Goals in priority order:

1. **FP8 E4M3** - 2x FP16 matrix throughput, ~50% VRAM, near-FP16 quality.
2. **Native INT4** - 4x FP16 throughput for the existing Q4 family (currently dequantized
   to INT8 before the tensor-core MMA).
3. **2:4 structured sparsity** - a further 2x on top of FP8/INT8/INT4, deferred to its own
   effort (see section 7).

## 2. Background / backend reality

Two backends are relevant, and they do not both work on this machine:

- **HIP/ROCm** (`ggml/src/ggml-cuda/`): the only backend with a mature FP8/INT4 tensor-core
  abstraction today (`AMD_WMMA_AVAILABLE`, `mma.cuh`). The type/quantization work in this
  session was written against it. **ROCm does not run on this eGPU** - under WSL2 it fails
  with `hsa_init Failed` (see `docs/nsc-kv-cache-plan.md` section 2). The R9700 is not
  visible to the WSL2 kernel over Thunderbolt/USB4.
- **Vulkan** (`ggml/src/ggml-vulkan/`): the native-Windows backend that actually runs on
  this machine (Phase 1 baseline). It exposes `KHR_coopmat` but the AMD proprietary driver
  does **not** expose `VK_NV_cooperative_matrix2` (Phase 1 section 1). Whether the driver
  exposes the FP8/INT4 cooperative-matrix type variants is an open question (section 9).

Consequence: the backend-agnostic parts of Phase 2 (the type, quantization, GGUF format,
CPU path) are complete and testable. The native tensor-core kernels are written against
HIP but cannot be validated on this hardware until either ROCm works on the eGPU or the
Vulkan cooperative-matrix path is confirmed to expose 8-bit/4-bit types.

## 3. FP8 format decision

FP8 comes in two OCP variants. Only one is needed for inference:

- **E4M3** (1 sign + 4 exp + 3 mantissa, range ~+/-448): high precision, used for weights
  and activations. This is the primary format.
- **E5M2** (1 sign + 5 exp + 2 mantissa, range ~+/-57300): wide range, only needed for the
  backward pass (gradients). llama.cpp is inference-only, so E5M2 buys nothing.

Decision: implement **E4M3 only**, with a per-32-block **E8M0** scale (power-of-2),
mirroring the existing `MXFP4`/`NVFP4` block-scaled design. `value = e4m3(qs[i]) * 2^(e-127)`.
E5M2 can be added later as a drop-in if a model is natively exported in E5M2.

## 4. What is done this session (FP8 foundation, backend-agnostic)

Branch `amd-rdna4-fp8-int4`, off the Phase 1 baseline. All changes are additive and do not
touch existing behaviour. Verified with the bundled clang 20 (`ROCm 6.4`) that the target
gfx12 WMMA builtins exist (section 6).

### 4.1 Core type

| File | Change |
|------|--------|
| `ggml/include/ggml.h` | `GGML_TYPE_F8_E4M3 = 43`, `GGML_TYPE_COUNT = 44`; `GGML_FTYPE_MOSTLY_F8_E4M3 = 29` |
| `ggml/src/ggml-common.h` | `block_f8_e4m3` (`uint8_t e; uint8_t qs[32]`), `QK_F8_E4M3 = 32`, `QR_F8_E4M3 = 1`, `QI_F8_E4M3 = 8` |
| `ggml/src/ggml-impl.h` | `ggml_e4m3_to_fp32`, `ggml_fp32_to_e4m3`, `ggml_fp32_to_e8m0` (OCP E4M3, max finite 448 = 0x7E, 0x7F = NaN) |
| `ggml/src/ggml.c` | `type_traits[]` entry + `quantize_f8_e4m3` dispatch + ftype -> wtype mapping |

### 4.2 Reference + CPU

| File | Change |
|------|--------|
| `ggml/src/ggml-quants.c` / `.h` | `quantize_row_f8_e4m3_ref`, `dequantize_row_f8_e4m3`, `quantize_f8_e4m3`, row-data validation |
| `ggml/src/ggml-cpu/quants.c` / `.h` | `quantize_row_f8_e4m3`, `ggml_vec_dot_f8_e4m3_q8_0_generic` |
| `ggml/src/ggml-cpu/arch-fallback.h` | generic -> plain rename in every arch section |
| `ggml/src/ggml-cpu/ggml-cpu.c` | `type_traits_cpu[]` entry (vec_dot against Q8_0) |

### 4.3 CUDA/HIP dequantize + conversion

| File | Change |
|------|--------|
| `ggml/src/ggml-cuda/common.cuh` | `ggml_cuda_type_traits<GGML_TYPE_F8_E4M3>`, `ggml_cuda_e4m3_to_fp32`, `ggml_cuda_fp32_to_e4m3` |
| `ggml/src/ggml-cuda/dequantize.cuh` | `dequantize_f8_e4m3` (block kernel) |
| `ggml/src/ggml-cuda/convert.cu` | to_fp16/bf16/fp32 (contiguous + non-contiguous) dispatch |
| `ggml/src/ggml-cuda/getrows.cu` | `get_rows_cuda_q<QK_F8_E4M3, QR_F8_E4M3, dequantize_f8_e4m3>` |

### 4.4 GGUF + conversion

| File | Change |
|------|--------|
| `gguf-py/gguf/constants.py` | `F8_E4M3 = 43`, `GGML_QUANT_SIZES` entry `(32, 1+32)` |
| `gguf-py/gguf/quants.py` | `F8E4M3` class (vectorized E4M3/E8M0 quantize/dequantize) |
| `include/llama.h` | `LLAMA_FTYPE_MOSTLY_F8_E4M3 = 42` |
| `src/llama-model-loader.cpp` | `llama_ftype_name` + type -> ftype guess mapping |

With this foundation, `F8_E4M3` is a working quantized type: CPU inference and GPU
inference via the dequantize + hipBLAS fallback (`ggml_cuda_mul_mat_cublas`) are correct,
giving the ~50% VRAM win immediately. It is intentionally **not** registered in
`ggml_cuda_should_use_mmq`, so it falls through to the safe dequantize path until the
native kernel lands.

## 5. Remaining work

### 5a. Native FP8 WMMA matmul (the 2x throughput)

This is the piece that uses the FP8 tensor cores. Model it on the existing INT8 MMQ path
(`ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma` in `ggml/src/ggml-cuda/mmq-vec-dot.cuh:142`).

| File | Change | Status |
|------|--------|--------|
| `ggml/src/ggml-cuda/mma.cuh` | FP8 `mma()` overload: `tile<16,16,float>` acc, `tile<16,8,int>` A/B (fp8 bytes packed in int32), calling the gfx12 builtin | done (compile-checked gfx1200) |
| `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | `ggml_cuda_mmq_vec_dot_f8_e4m3_q8_1` kernel (E8M0 scale applied post-MMA) | todo |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | SRAM tile load for fp8 (1 byte/elem layout) | todo |
| `ggml/src/ggml-cuda/mmq-config-rdna4.cuh` | tile config + SRAM layout | todo |
| `ggml/src/ggml-cuda/mmq.cu` | register in the type switch and `ggml_cuda_should_use_mmq` | todo |

**Hard dependency:** the `fp8_fp8` WMMA instruction takes two FP8 operands, so the
activations must also be quantized to FP8. This needs a `block_f8_e4m3_mmq` activation
block + `quantize_mmq_f8_e4m3_cuda` kernel, mirroring the Blackwell `block_fp4_mmq` /
`use_native_fp4` pattern in `mmq.cu`. The weight and activation sides land together; there
is no correct weight-only partial step.

The fragment layout (how 8 fp8 map to the 2x int32 WMMA operands) is the part that needs
hardware validation; it mirrors the `iu8` overload but with a `v8f` accumulator.

### 5b. Native INT4 for the Q4 family

Route `Q4_0`/`Q4_1` (later `Q4_K`) through packed-i4 MMA instead of dequantize-to-INT8.
Same touch points as 5a, using the verified `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12`
builtin. Expected: up to 2x over the current Q4 path (766 vs 383 TOPs), same footprint.

| File | Change | Status |
|------|--------|--------|
| `ggml/src/ggml-cuda/mma.cuh` | `mma_i4()` (dedicated name to avoid clashing with the two `iu8` `mma()` overloads): `tile<16,16,int>` acc, `tile<16,4,int>` A/B, scalar `int` operands | done (compile-checked gfx1200) |
| `ggml/src/ggml-cuda/quantize.cu` | 4-bit activation block + `quantize_mmq_q4_cuda` | todo |
| `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | `vec_dot_q4_0_q4_i4` kernel (iu4 WMMA + scales) | todo |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | pack Q4_0 nibbles XOR-8 into 8-per-int32 for iu4 | todo |
| `ggml/src/ggml-cuda/mmq-config-rdna4.cuh` | tile config + SRAM layout | todo |
| `ggml/src/ggml-cuda/mmq.cu` | `use_native_i4` dispatch (mirror `use_native_fp4`) | todo |

Notes:
- The `iu4` builtin signature is `(bool neg_a, int a, bool neg_b, int b, v8i acc, bool clamp)`;
  each scalar `int` packs 8 4-bit values (K=8), two calls cover K=16.
- Q4_0 nibbles are stored offset-by-8 (`value = nibble - 8`); the iu4 signed interpretation
  is two's-complement, so the nibbles must be XORed with `0x8` when packing into the operand.
- Like FP8, the `iu4` WMMA needs both operands 4-bit, so 4-bit activations are a hard
  dependency (a new `block_q4_mmq` + quantize kernel mirroring `block_fp4_mmq`).

### 5c. Vulkan deployment path (open)

Once 5a/5b kernels exist, they still need ROCm on the eGPU. The alternative is a Vulkan
cooperative-matrix path for FP8/INT4, which requires confirming the AMD Windows driver
exposes the 8-bit/4-bit `KHR_cooperative_matrix` type variants (blocked by the same
`VK_NV_cooperative_matrix2` gap noted in Phase 1).

## 6. Verified gfx12 builtins (clang 20, ROCm 6.4)

Probed with `--target=amdgcn-amd-amdhsa -mcpu=gfx1200`:

| builtin | present |
|---------|---------|
| `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` | yes |
| `__builtin_amdgcn_wmma_f32_16x16x16_bf8_bf8_w32_gfx12` | yes |
| `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` | yes |
| `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12` | yes |
| `__builtin_amdgcn_wmma_i32_16x16x32_i4_w32_gfx12` | no |

FP8 builtin signature: `(v2i a, v2i b, v8f acc) -> v8f` (3 args). INT4 is `iu4` (not `i4`).

## 7. 2:4 structured sparsity (deferred)

A separate, research-grade effort touching every layer: magnitude pruning to a 2:4 pattern
at conversion time, weight repacking + metadata, sparse MMA instructions, and
sparsity-aware MMQ layouts. It doubles FP8/INT8/INT4 again (383->766, 766->1531) at the
cost of a re-pruned model and quality risk. Not part of Phase 2a/2b; track separately.

## 8. Verification

- Build: `cmake -B build -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1200` (kernel path),
  plus the existing Vulkan release build for the deployment path.
- Correctness: `test-quantize-fns` (round-trip), `test-backend-ops` (matmul + quantize +
  dequantize vs CPU reference).
- Perf: `llama-bench` comparing F16 / Q8_0 / F8_E4M3 / Q4_0, expect FP8 ~2x matmul
  throughput and ~50% VRAM for the target 27-35B models on 32 GB.

## 9. Open questions

- Does ROCm work on the R9700 eGPU at all, or must the native kernels target Vulkan
  cooperative matrix? (Phase 3 already hit this wall for NSC.)
- Does the AMD Windows Vulkan driver expose FP8/INT4 cooperative-matrix types?
- FP8 fragment layout in SRAM for the WMMA instruction - needs a hardware smoke test to
  confirm the operand packing before the kernel is trusted.
- Whether `F8_E4M3` should also get an `MMVQ` (small-batch) kernel or only MMQ.
