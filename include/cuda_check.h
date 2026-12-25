#ifndef CUDA_CHECK_H
#define CUDA_CHECK_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

static inline void cuda_check(cudaError_t err, const char *file, int line, const char *expr)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",
                file, line, expr, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(expr) cuda_check((expr), __FILE__, __LINE__, #expr)

static inline int cuda_select_device(void)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count < 1) {
        fprintf(stderr, "No CUDA-capable GPU is available: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    CUDA_CHECK(cudaSetDevice(0));
    return 0;
}

#endif /* CUDA_CHECK_H */
