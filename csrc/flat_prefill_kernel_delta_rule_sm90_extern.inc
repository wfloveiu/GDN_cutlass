/*
 * Copyright (c) 2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Extern template declarations to prevent implicit instantiation in the dispatcher.
// Explicit instantiations are in separate generated files for parallel compilation.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "cutlass/arch/arch.h"

namespace flat {

// clang-format off

// -----------------------------------------------------------------------
// Only declare extern templates for variants that are actually compiled.
// Currently: bf16, is_gva=true, needs_beta=true, needs_alpha=true, init_state=true.
// Add more declarations here if you add more VARIANTS in build.py.
// -----------------------------------------------------------------------

extern template void launch_delta_rule_prefill_kernel_gbai<true, true, true, true, cutlass::arch::Sm90, nv_bfloat16, nv_bfloat16, float>(
    cudaStream_t, nv_bfloat16*, float*, nv_bfloat16 const*, nv_bfloat16 const*, nv_bfloat16 const*,
    float const*, float const*, float const*, int64_t const*, uint8_t*, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int64_t, float, int32_t);

// Uncomment below to add more variants as needed:
// extern template void launch_delta_rule_prefill_kernel_gbai<true, true, true, false, cutlass::arch::Sm90, nv_bfloat16, nv_bfloat16, float>( ... );
// extern template void launch_delta_rule_prefill_kernel_gbai<true, true, true, true, cutlass::arch::Sm90, half, half, float>( ... );

// clang-format on

}  // namespace flat
