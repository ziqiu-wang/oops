#include "Denoise.h"
#include "Types.h"
#include <owl/owl_device.h>

// kernel for converting denoised float image into packed 8-bit pixels for display 

namespace oops {
	__global__ void toDisplay(const float3* result, uint32_t* display, int n) {
		int idx = blockIdx.x * blockDim.x + threadIdx.x;

		if (idx >= n) return; // n = number pixels

		float3 color = result[idx];
		display[idx] = owl::make_rgba(Vec3(sqrtf(color.x), sqrtf(color.y), sqrtf(color.z)));
	}

	void displayDenoised(const float3* result, uint32_t* display, int n, cudaStream_t stream) {
		int blockSize = 256;
		toDisplay << <(n + blockSize - 1) / blockSize, blockSize, 0, stream >> > (result, display, n);
	}
}