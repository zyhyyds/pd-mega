#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int WAVE_SIZE = 64;
constexpr int DECODE_BLOCK_SIZE = 256;
constexpr int MAX_HIDDEN_SIZE = 4096;
constexpr int SHARED_BLOCK_SIZE = 1024;
constexpr int SHARED_WAVES = SHARED_BLOCK_SIZE / WAVE_SIZE;  // 16

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float sum_wave(float value) {
#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_xor(value, offset, WAVE_SIZE);
    }
    return value;
}

__device__ __forceinline__ int sum_wave_int(int value) {
#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_xor(value, offset, WAVE_SIZE);
    }
    return value;
}

__device__ __forceinline__ float max_wave(float value) {
#pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor(value, offset, WAVE_SIZE));
    }
    return value;
}

__device__ __forceinline__ int8_t quantize_int8(float value) {
    int q = __float2int_rn(value);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    return static_cast<int8_t>(q);
}

// Every block in this grid must be able to reside on the device at once.
__device__ __forceinline__ void decode_grid_barrier(
    unsigned* arrivals, unsigned* generation, unsigned phase) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(arrivals, 1u) == gridDim.x - 1) {
            atomicExch(arrivals, 0u);
            __atomic_store_n(generation, phase, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(generation, __ATOMIC_ACQUIRE) < phase) {}
        }
    }
    __syncthreads();
}

// Single-token W8A8 MoE (weights int8 per-channel, activations dynamic int8 per token).
// One kernel launch covers x quantization, GEMM1+SwiGLU, activation quantization,
// GEMM2 and route-weighted combine. Phases are separated by 4 grid barriers.
__global__ void moe_megakernel(
    const uint16_t* input, const int* experts, const float* route_weights,
    const int8_t* gate_up, const float* gate_up_scale,
    const int8_t* down, const float* down_scale,
    uint16_t* output, float* act, float* routed,
    int8_t* xq, int8_t* actq, float* scales,
    unsigned* arrivals, unsigned* generation,
    int expert_count, int routes, int hidden, int intermediate, float limit,
    int phase_base) {
    __shared__ float s_max[8];
    __shared__ float s_xscale;
    __shared__ __align__(16) int8_t sxq[MAX_HIDDEN_SIZE];
    const int tid = threadIdx.x;
    const int lane = tid % WAVE_SIZE;
    const int wave_in_block = tid / WAVE_SIZE;
    const int nwaves_block = blockDim.x / WAVE_SIZE;
    const int wave = blockIdx.x * nwaves_block + wave_in_block;
    const int waves = gridDim.x * nwaves_block;

    // Phase 0: per-token symmetric INT8 quantization of the hidden input.
    // Each block quantizes the row into its own shared memory, avoiding a grid
    // barrier and global xq traffic before GEMM1.
    {
        float mx = 0.0f;
        for (int k = tid; k < hidden; k += blockDim.x) {
            mx = fmaxf(mx, fabsf(bf16_to_float(input[k])));
        }
        mx = max_wave(mx);
        if (lane == 0) s_max[wave_in_block] = mx;
        __syncthreads();
        if (tid == 0) {
            float maximum = 0.0f;
            for (int w = 0; w < nwaves_block; ++w) maximum = fmaxf(maximum, s_max[w]);
            s_xscale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
            if (blockIdx.x == 0) scales[0] = s_xscale;
        }
        __syncthreads();
        const float x_scale = s_xscale;
        for (int k = tid; k < hidden; k += blockDim.x) {
            sxq[k] = quantize_int8(bf16_to_float(input[k]) / x_scale);
        }
        __syncthreads();
    }

    // Phase 1: GEMM1 + SwiGLU using INT8 dot4 with 8x prefetched loads.
    const int* xq4 = reinterpret_cast<const int*>(sxq);
    for (int i = wave; i < routes * intermediate; i += waves) {
        const int route = i / intermediate;
        const int column = i % intermediate;
        const int expert = experts[route];
        if (expert < 0 || expert >= expert_count) {
            if (lane == 0) act[i] = 0.0f;
            continue;
        }
        const size_t gate_row = static_cast<size_t>(expert) * 2 * intermediate + column;
        const size_t up_row = gate_row + intermediate;
        const int* gate4 = reinterpret_cast<const int*>(gate_up + gate_row * hidden);
        const int* up4 = reinterpret_cast<const int*>(gate_up + up_row * hidden);
        int gate_acc = 0;
        int up_acc = 0;
        const int n4 = hidden / 4;
        int k4 = lane;
        for (; k4 + 7 * WAVE_SIZE < n4; k4 += 8 * WAVE_SIZE) {
            int xv[8], gv[8], uv[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int kk = k4 + u * WAVE_SIZE;
                xv[u] = xq4[kk];
                gv[u] = gate4[kk];
                uv[u] = up4[kk];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                gate_acc = __builtin_amdgcn_sdot4(gv[u], xv[u], gate_acc, 0);
                up_acc = __builtin_amdgcn_sdot4(uv[u], xv[u], up_acc, 0);
            }
        }
        for (; k4 < n4; k4 += WAVE_SIZE) {
            const int xv = xq4[k4];
            gate_acc = __builtin_amdgcn_sdot4(gate4[k4], xv, gate_acc, 0);
            up_acc = __builtin_amdgcn_sdot4(up4[k4], xv, up_acc, 0);
        }
        gate_acc = sum_wave_int(gate_acc);
        up_acc = sum_wave_int(up_acc);
        if (lane == 0) {
            const float x_scale = s_xscale;
            float gate = static_cast<float>(gate_acc) * gate_up_scale[gate_row] * x_scale;
            float up = static_cast<float>(up_acc) * gate_up_scale[up_row] * x_scale;
            gate = fminf(gate, limit);
            up = fminf(fmaxf(up, -limit), limit);
            act[i] = gate / (1.0f + expf(-gate)) * up;
        }
    }
    decode_grid_barrier(arrivals, generation, static_cast<unsigned>(phase_base + 1));

    // Phase 1.5: per-route symmetric INT8 quantization of SwiGLU activations.
    for (int route = blockIdx.x; route < routes; route += gridDim.x) {
        const float* arow = act + static_cast<size_t>(route) * intermediate;
        float mx = 0.0f;
        for (int k = tid; k < intermediate; k += blockDim.x) mx = fmaxf(mx, fabsf(arow[k]));
        mx = max_wave(mx);
        if (lane == 0) s_max[wave_in_block] = mx;
        __syncthreads();
        if (tid == 0) {
            float maximum = 0.0f;
            for (int w = 0; w < nwaves_block; ++w) maximum = fmaxf(maximum, s_max[w]);
            scales[1 + route] = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        }
        __syncthreads();
        const float a_scale = scales[1 + route];
        int8_t* aq = actq + static_cast<size_t>(route) * intermediate;
        for (int k = tid; k < intermediate; k += blockDim.x) {
            aq[k] = quantize_int8(arow[k] / a_scale);
        }
        __syncthreads();
    }
    decode_grid_barrier(arrivals, generation, static_cast<unsigned>(phase_base + 2));

    // Phase 2: GEMM2 using INT8 dot4 with 8x prefetched loads.
    for (int i = wave; i < routes * hidden; i += waves) {
        const int route = i / hidden;
        const int column = i % hidden;
        const int expert = experts[route];
        if (expert < 0 || expert >= expert_count) {
            if (lane == 0) routed[i] = 0.0f;
            continue;
        }
        const size_t row = static_cast<size_t>(expert) * hidden + column;
        const int* weight4 = reinterpret_cast<const int*>(down + row * intermediate);
        const int* act4 = reinterpret_cast<const int*>(
            actq + static_cast<size_t>(route) * intermediate);
        int acc = 0;
        const int n4 = intermediate / 4;
        int k4 = lane;
        for (; k4 + 7 * WAVE_SIZE < n4; k4 += 8 * WAVE_SIZE) {
            int wv[8], av[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int kk = k4 + u * WAVE_SIZE;
                wv[u] = weight4[kk];
                av[u] = act4[kk];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                acc = __builtin_amdgcn_sdot4(wv[u], av[u], acc, 0);
            }
        }
        for (; k4 < n4; k4 += WAVE_SIZE) {
            acc = __builtin_amdgcn_sdot4(weight4[k4], act4[k4], acc, 0);
        }
        acc = sum_wave_int(acc);
        if (lane == 0) {
            routed[i] = static_cast<float>(acc) * down_scale[row] * scales[1 + route];
        }
    }
    decode_grid_barrier(arrivals, generation, static_cast<unsigned>(phase_base + 3));

    // Phase 3: route-weighted combine to bf16 output.
    const int thread = blockIdx.x * blockDim.x + tid;
    const volatile float* contributions = routed;
    for (int column = thread; column < hidden; column += gridDim.x * blockDim.x) {
        float value = 0.0f;
        for (int route = 0; route < routes; ++route) {
            value += contributions[static_cast<size_t>(route) * hidden + column]
                * route_weights[route];
        }
        const auto bf16 = __float2bfloat16(value);
        __builtin_memcpy(output + column, &bf16, sizeof(uint16_t));
    }
}

// Dedicated shared-expert T=1 path: two bandwidth-bound kernels without grid
// barriers. Each block redundantly quantizes the single input row into shared
// memory, so no inter-block phase synchronization is needed.
// block = 1024 (16 waves, one wave per output column/row); larger blocks
// amortize the redundant input quantization, and 8x prefetched dot4 loads
// raise memory-level parallelism.
__global__ void __launch_bounds__(SHARED_BLOCK_SIZE) shared_expert_gemm1_kernel(
    const uint16_t* __restrict__ input,        // [hidden] bf16
    const int8_t* __restrict__ gate_up,        // [2*intermediate, hidden] int8
    const float* __restrict__ gate_up_scale,   // [2*intermediate] f32
    float* __restrict__ act,                   // [intermediate] f32
    int hidden, int intermediate, float limit) {
    __shared__ __align__(16) int8_t sxq[MAX_HIDDEN_SIZE];
    __shared__ float s_max[SHARED_WAVES];
    __shared__ float s_scale;
    const int tid = threadIdx.x;
    const int lane = tid % WAVE_SIZE;
    const int wave = tid / WAVE_SIZE;

    float mx = 0.0f;
    for (int k = tid; k < hidden; k += SHARED_BLOCK_SIZE) {
        mx = fmaxf(mx, fabsf(bf16_to_float(input[k])));
    }
    mx = max_wave(mx);
    if (lane == 0) s_max[wave] = mx;
    __syncthreads();
    if (tid == 0) {
        float maximum = 0.0f;
#pragma unroll
        for (int w = 0; w < SHARED_WAVES; ++w) maximum = fmaxf(maximum, s_max[w]);
        s_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    }
    __syncthreads();
    const float x_scale = s_scale;
    for (int k = tid; k < hidden; k += SHARED_BLOCK_SIZE) {
        sxq[k] = quantize_int8(bf16_to_float(input[k]) / x_scale);
    }
    __syncthreads();

    const int col = static_cast<int>(blockIdx.x) * SHARED_WAVES + wave;
    if (col >= intermediate) return;
    const int* sxq4 = reinterpret_cast<const int*>(sxq);
    const size_t gate_row = static_cast<size_t>(col);
    const size_t up_row = gate_row + intermediate;
    const int* gate4 = reinterpret_cast<const int*>(gate_up + gate_row * hidden);
    const int* up4 = reinterpret_cast<const int*>(gate_up + up_row * hidden);
    int gate_acc = 0;
    int up_acc = 0;
    const int n4 = hidden / 4;
    int k4 = lane;
    for (; k4 + 7 * WAVE_SIZE < n4; k4 += 8 * WAVE_SIZE) {
        int xv[8], gv[8], uv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int kk = k4 + u * WAVE_SIZE;
            xv[u] = sxq4[kk];
            gv[u] = gate4[kk];
            uv[u] = up4[kk];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            gate_acc = __builtin_amdgcn_sdot4(gv[u], xv[u], gate_acc, 0);
            up_acc = __builtin_amdgcn_sdot4(uv[u], xv[u], up_acc, 0);
        }
    }
    for (; k4 < n4; k4 += WAVE_SIZE) {
        const int xv = sxq4[k4];
        gate_acc = __builtin_amdgcn_sdot4(gate4[k4], xv, gate_acc, 0);
        up_acc = __builtin_amdgcn_sdot4(up4[k4], xv, up_acc, 0);
    }
    gate_acc = sum_wave_int(gate_acc);
    up_acc = sum_wave_int(up_acc);
    if (lane == 0) {
        float gate = static_cast<float>(gate_acc) * gate_up_scale[gate_row] * x_scale;
        float up = static_cast<float>(up_acc) * gate_up_scale[up_row] * x_scale;
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
        act[col] = gate / (1.0f + expf(-gate)) * up;
    }
}

// grid = ceil(hidden / SHARED_WAVES), block = 1024 (one wave per output row).
__global__ void __launch_bounds__(SHARED_BLOCK_SIZE) shared_expert_gemm2_kernel(
    const float* __restrict__ act,             // [intermediate] f32
    const int8_t* __restrict__ down,           // [hidden, intermediate] int8
    const float* __restrict__ down_scale,      // [hidden] f32
    uint16_t* __restrict__ output,             // [hidden] bf16
    int hidden, int intermediate,
    const uint16_t* __restrict__ residual) {   // optional [hidden] bf16 to add in place
    __shared__ __align__(16) int8_t saq[4096];
    __shared__ float s_max[SHARED_WAVES];
    __shared__ float s_scale;
    const int tid = threadIdx.x;
    const int lane = tid % WAVE_SIZE;
    const int wave = tid / WAVE_SIZE;

    float mx = 0.0f;
    for (int k = tid; k < intermediate; k += SHARED_BLOCK_SIZE) {
        mx = fmaxf(mx, fabsf(act[k]));
    }
    mx = max_wave(mx);
    if (lane == 0) s_max[wave] = mx;
    __syncthreads();
    if (tid == 0) {
        float maximum = 0.0f;
#pragma unroll
        for (int w = 0; w < SHARED_WAVES; ++w) maximum = fmaxf(maximum, s_max[w]);
        s_scale = maximum > 0.0f ? maximum / 127.0f : 1.0f;
    }
    __syncthreads();
    const float a_scale = s_scale;
    for (int k = tid; k < intermediate; k += SHARED_BLOCK_SIZE) {
        saq[k] = quantize_int8(act[k] / a_scale);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * SHARED_WAVES + wave;
    if (row >= hidden) return;
    const int* aq4 = reinterpret_cast<const int*>(saq);
    const int* weight4 = reinterpret_cast<const int*>(
        down + static_cast<size_t>(row) * intermediate);
    int acc = 0;
    const int n4 = intermediate / 4;
    int k4 = lane;
    for (; k4 + 7 * WAVE_SIZE < n4; k4 += 8 * WAVE_SIZE) {
        int wv[8], av[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int kk = k4 + u * WAVE_SIZE;
            wv[u] = weight4[kk];
            av[u] = aq4[kk];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc = __builtin_amdgcn_sdot4(wv[u], av[u], acc, 0);
        }
    }
    for (; k4 < n4; k4 += WAVE_SIZE) {
        acc = __builtin_amdgcn_sdot4(weight4[k4], aq4[k4], acc, 0);
    }
    acc = sum_wave_int(acc);
    if (lane == 0) {
        const float value = static_cast<float>(acc) * down_scale[row] * a_scale;
        float out_value = value;
        if (residual != nullptr) {
            const auto shared_bf16 = __float2bfloat16(value);
            uint16_t shared_bits;
            __builtin_memcpy(&shared_bits, &shared_bf16, sizeof(uint16_t));
            out_value = bf16_to_float(shared_bits) + bf16_to_float(residual[row]);
        }
        const auto bf16 = __float2bfloat16(out_value);
        __builtin_memcpy(output + row, &bf16, sizeof(uint16_t));
    }
}

// Fused T=1 TopK router post-processing: sqrt(softplus(logits)) -> bias -> top-k
// -> BF16-rounded normalization -> scaling. Replaces softplus/sqrt/add/topk/
// gather/div/mul PyTorch kernels with one small block. grid = 1, block = 256.
__device__ __forceinline__ uint16_t router_f2bf(float value) {
    uint32_t u;
    __builtin_memcpy(&u, &value, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

__device__ __forceinline__ float router_round_bf16(float value) {
    return bf16_to_float(router_f2bf(value));
}

__global__ void router_topk_kernel(
    const uint16_t* __restrict__ logits,  // [num_experts] bf16
    const void* __restrict__ bias,        // [num_experts] bf16 or f32
    int bias_is_bf16,
    int num_experts, int top_k, float scaling,
    float* __restrict__ weights_out,      // [top_k] f32
    int* __restrict__ indices_out) {      // [top_k] i32
    __shared__ float s_scores[256];
    __shared__ float s_wave_val[4];
    __shared__ int s_wave_idx[4];
    __shared__ int s_best_idx;
    __shared__ float s_selected[16];
    const int tid = threadIdx.x;
    const int lane = tid % WAVE_SIZE;
    const int wave = tid / WAVE_SIZE;
    float my_val = -1.0e30f;
    if (tid < num_experts) {
        const float x = bf16_to_float(logits[tid]);
        const float softplus = x > 20.0f ? x : logf(1.0f + expf(x));
        const float softplus_bf = router_round_bf16(softplus);
        const float score = router_round_bf16(sqrtf(softplus_bf));
        const float bias_value = bias_is_bf16
            ? bf16_to_float(static_cast<const uint16_t*>(bias)[tid])
            : static_cast<const float*>(bias)[tid];
        s_scores[tid] = score;
        my_val = bias_is_bf16
            ? router_round_bf16(score + bias_value)
            : score + bias_value;
    }
    __syncthreads();
    for (int k = 0; k < top_k; ++k) {
        float value = my_val;
        int index = tid;
#pragma unroll
        for (int off = WAVE_SIZE / 2; off > 0; off /= 2) {
            const float other_value = __shfl_xor(value, off, WAVE_SIZE);
            const int other_index = __shfl_xor(index, off, WAVE_SIZE);
            if (other_value > value || (other_value == value && other_index < index)) {
                value = other_value;
                index = other_index;
            }
        }
        if (lane == 0) {
            s_wave_val[wave] = value;
            s_wave_idx[wave] = index;
        }
        __syncthreads();
        if (tid == 0) {
            float best = -1.0e30f;
            int best_index = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_wave_val[w] > best
                    || (s_wave_val[w] == best && s_wave_idx[w] < best_index)) {
                    best = s_wave_val[w];
                    best_index = s_wave_idx[w];
                }
            }
            s_best_idx = best_index;
            indices_out[k] = best_index;
            s_selected[k] = s_scores[best_index];
        }
        __syncthreads();
        if (tid == s_best_idx) my_val = -1.0e30f;
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_selected[k];
        const float sum_bf = router_round_bf16(sum);
        const float denom = router_round_bf16(sum_bf + 1.0e-20f);
        for (int k = 0; k < top_k; ++k) {
            const float norm = router_round_bf16(s_selected[k] / denom);
            weights_out[k] = router_round_bf16(norm * scaling);
        }
    }
}
