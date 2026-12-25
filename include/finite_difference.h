#ifndef FINITE_DIFFERENCE_H
#define FINITE_DIFFERENCE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Central finite difference for an interior sample i:
 *   dT/dt = (T[i+1] - T[i-1]) / (2 * h)
 *
 * Boundary policy, shared by every implementation:
 *   result[0]     = NAN
 *   result[n - 1] = NAN
 */
void central_difference(const double *temperature, double *dtdt, size_t n, double h);

/*
 * Local stencil used by MPI / hybrid ranks.
 * left_halo is T[global_start - 1] when has_left != 0.
 * right_halo is T[global_start + local_n] when has_right != 0.
 */
void central_difference_local(const double *local_temperature,
                              double *local_dtdt,
                              size_t local_n,
                              size_t global_start,
                              size_t global_n,
                              double left_halo,
                              int has_left,
                              double right_halo,
                              int has_right,
                              double h);

double central_difference_at(double previous, double next, double h);

#ifdef __cplusplus
}
#endif

#endif /* FINITE_DIFFERENCE_H */
