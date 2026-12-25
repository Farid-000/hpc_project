#ifndef FD_KERNEL_CUH
#define FD_KERNEL_CUH

#include <math.h>

/*
 * One thread per sample. Boundary threads write NAN and do not read
 * out-of-range neighbors.
 */
__global__ void central_difference_kernel(const double *temperature,
                                          double *dtdt,
                                          int n,
                                          double h)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (i == 0 || i == n - 1) {
        dtdt[i] = nan("");
        return;
    }
    dtdt[i] = (temperature[i + 1] - temperature[i - 1]) / (2.0 * h);
}

/*
 * Range kernel for hybrid GPU slices.
 * padded[0] is the left neighbor of the first output sample.
 * padded[1 .. count] are the temperatures owned by this GPU slice.
 * padded[count + 1] is the right neighbor of the last output sample.
 */
__global__ void central_difference_range_kernel(const double *padded,
                                                double *dtdt,
                                                int count,
                                                int global_start,
                                                int global_n,
                                                double h)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const int global_i = global_start + i;
    if (global_i == 0 || global_i == global_n - 1) {
        dtdt[i] = nan("");
        return;
    }
    dtdt[i] = (padded[i + 2] - padded[i]) / (2.0 * h);
}

#endif /* FD_KERNEL_CUH */
