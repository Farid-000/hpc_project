#include "finite_difference.h"

#include <math.h>

double central_difference_at(double previous, double next, double h)
{
    return (next - previous) / (2.0 * h);
}

void central_difference(const double *temperature, double *dtdt, size_t n, double h)
{
    size_t i;

    if (n == 0) {
        return;
    }

    dtdt[0] = NAN;
    if (n == 1) {
        return;
    }

    for (i = 1; i + 1 < n; ++i) {
        dtdt[i] = central_difference_at(temperature[i - 1], temperature[i + 1], h);
    }

    dtdt[n - 1] = NAN;
}

void central_difference_local(const double *local_temperature,
                              double *local_dtdt,
                              size_t local_n,
                              size_t global_start,
                              size_t global_n,
                              double left_halo,
                              int has_left,
                              double right_halo,
                              int has_right,
                              double h)
{
    size_t i;

    for (i = 0; i < local_n; ++i) {
        const size_t global_i = global_start + i;
        double previous;
        double next;

        if (global_i == 0 || global_i + 1 == global_n) {
            local_dtdt[i] = NAN;
            continue;
        }

        if (i == 0) {
            previous = has_left ? left_halo : NAN;
        } else {
            previous = local_temperature[i - 1];
        }

        if (i + 1 == local_n) {
            next = has_right ? right_halo : NAN;
        } else {
            next = local_temperature[i + 1];
        }

        local_dtdt[i] = central_difference_at(previous, next, h);
    }
}
