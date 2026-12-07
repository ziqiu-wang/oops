#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace oops {
	void displayDenoised(const float3* result, uint32_t* display, int n, cudaStream_t stream);
}
