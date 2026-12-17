#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int WAVE_SIZE = 64;
constexpr int DECODE_BLOCK_SIZE = 256;
constexpr int MAX_HIDDEN_SIZE = 4096;

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float decode_e4m3(uint8_t bits) {
    const unsigned magnitude = bits & 0x7fu;
    const unsigned exponent = magnitude >> 3;
    const unsigned mantissa = magnitude & 7u;
    const unsigned sign = static_cast<unsigned>(bits & 0x80u) << 24;
    if (exponent == 0) {
        const float value = static_cast<float>(mantissa) * (1.0f / 512.0f);
        return sign ? -value : value;
    }
    if (magnitude == 0x7f) {
        return __uint_as_float(0x7fc00000u | sign);
    }
    return __uint_as_float(sign | ((exponent + 120u) << 23) | (mantissa << 20));
}

__device__ __forceinline__ float sum_wave(float value) {
    #pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_xor(value, offset, WAVE_SIZE);
    }
    return value;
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

// Single-token MoE. Each route already names its expert, so no sorting or
// dispatch histogram is needed. The two barriers publish Act and Routed.
__global__ void moe_megakernel(
    const uint16_t* input, const int* experts, const float* route_weights,
    const uint8_t* gate_up, const float* gate_up_scale,
    const uint8_t* down, const float* down_scale,
    uint16_t* output, float* act, float* routed,
    unsigned* arrivals, unsigned* generation,
    int expert_count, int routes, int hidden, int intermediate, float limit) {
    __shared__ uint16_t input_row[MAX_HIDDEN_SIZE];
    const int lane = threadIdx.x % WAVE_SIZE;
    const int waves_per_block = blockDim.x / WAVE_SIZE;
    const int wave = blockIdx.x * waves_per_block + threadIdx.x / WAVE_SIZE;
    const int waves = gridDim.x * waves_per_block;

    for (int k = threadIdx.x; k < hidden; k += blockDim.x) {
        input_row[k] = input[k];
    }
    __syncthreads();

    for (int i = wave; i < routes * intermediate; i += waves) {
        const int route = i / intermediate;
        const int column = i % intermediate;
        const int expert = experts[route];
        if (expert < 0 || expert >= expert_count) {
            if (lane == 0) act[i] = 0.0f;
            continue;
        }
        const size_t row = static_cast<size_t>(expert) * 2 * intermediate + column;
        const uint8_t* gate_row = gate_up + row * hidden;
        const uint8_t* up_row = gate_row + static_cast<size_t>(intermediate) * hidden;
        float gate = 0.0f;
        float up = 0.0f;
        for (int k = lane; k < hidden; k += WAVE_SIZE) {
            const float x = bf16_to_float(input_row[k]);
            gate += x * decode_e4m3(gate_row[k]);
            up += x * decode_e4m3(up_row[k]);
        }
        gate = sum_wave(gate);
        up = sum_wave(up);
        if (lane == 0) {
            gate = fminf(gate * gate_up_scale[row], limit);
            up = fminf(fmaxf(up * gate_up_scale[row + intermediate], -limit), limit);
            act[i] = gate / (1.0f + expf(-gate)) * up;
        }
    }
    decode_grid_barrier(arrivals, generation, 1);

    for (int i = wave; i < routes * hidden; i += waves) {
        const int route = i / hidden;
        const int column = i % hidden;
        const int expert = experts[route];
        if (expert < 0 || expert >= expert_count) {
            if (lane == 0) routed[i] = 0.0f;
            continue;
        }
        const size_t row = static_cast<size_t>(expert) * hidden + column;
        const uint8_t* weights = down + row * intermediate;
        const volatile float* activation = act + static_cast<size_t>(route) * intermediate;
        float value = 0.0f;
        for (int k = lane; k < intermediate; k += WAVE_SIZE) {
            value += activation[k] * decode_e4m3(weights[k]);
        }
        value = sum_wave(value);
        if (lane == 0) routed[i] = value * down_scale[row];
    }
    decode_grid_barrier(arrivals, generation, 2);

    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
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
