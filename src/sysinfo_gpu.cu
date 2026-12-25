#include "cuda_check.h"
#include "system_info.h"

#include <cuda_runtime.h>
#include <stdio.h>

static void print_gpu_info(void)
{
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);

    printf("\n========== GPU INFORMATION ==========\n");
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return;
    }

    printf("CUDA GPUs found       : %d\n", device_count);
    for (int device = 0; device < device_count; ++device) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

        printf("\n---------- GPU %d ----------\n", device);
        printf("GPU name              : %s\n", prop.name);
        printf("Compute capability    : %d.%d\n", prop.major, prop.minor);
        printf("Global memory         : %.2f GB\n",
               (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        printf("Shared memory / block : %.2f KB\n", (double)prop.sharedMemPerBlock / 1024.0);
        printf("Shared memory / SM    : %.2f KB\n",
               (double)prop.sharedMemPerMultiprocessor / 1024.0);
        printf("Registers / block     : %d\n", prop.regsPerBlock);
        printf("Registers / SM        : %d\n", prop.regsPerMultiprocessor);
        printf("Multiprocessors       : %d\n", prop.multiProcessorCount);
        printf("Warp size             : %d\n", prop.warpSize);
        printf("Max threads / block   : %d\n", prop.maxThreadsPerBlock);
        printf("Max threads / SM      : %d\n", prop.maxThreadsPerMultiProcessor);
        printf("Max block dimensions  : (%d, %d, %d)\n",
               prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("Max grid dimensions   : (%d, %d, %d)\n",
               prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        printf("Concurrent kernels    : %s\n", prop.concurrentKernels ? "Yes" : "No");
        printf("Unified addressing    : %s\n", prop.unifiedAddressing ? "Yes" : "No");
        printf("Can map host memory   : %s\n", prop.canMapHostMemory ? "Yes" : "No");
        printf("ECC enabled           : %s\n", prop.ECCEnabled ? "Yes" : "No");
    }
}

int main(void)
{
    print_host_system_info();
    print_gpu_info();
    printf("\n====================================\n");
    printf("         END OF REPORT              \n");
    printf("====================================\n");
    return 0;
}
