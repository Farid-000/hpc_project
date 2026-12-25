#include "common.h"
#include "finite_difference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    const double temperature[] = {9.0, 8.2, 6.5, 9.8, 10.0, 8.6, 10.4, 11.6};
    const size_t n = sizeof(temperature) / sizeof(temperature[0]);
    double dtdt[8];
    int failures = 0;
    size_t i;

    central_difference(temperature, dtdt, n, TIME_STEP_HOURS);

    if (!isnan(dtdt[0]) || !isnan(dtdt[n - 1])) {
        fprintf(stderr, "FAIL: boundaries must be NAN\n");
        failures++;
    }

    /* (6.5 - 9.0) / 2 = -1.25 */
    if (!almost_equal(dtdt[1], -1.25, 1e-12, 1e-12)) {
        fprintf(stderr, "FAIL: dtdt[1] expected -1.25, got %.17g\n", dtdt[1]);
        failures++;
    }
    /* (9.8 - 8.2) / 2 = 0.8 */
    if (!almost_equal(dtdt[2], 0.8, 1e-12, 1e-12)) {
        fprintf(stderr, "FAIL: dtdt[2] expected 0.8, got %.17g\n", dtdt[2]);
        failures++;
    }

    for (i = 1; i + 1 < n; ++i) {
        const double expected = (temperature[i + 1] - temperature[i - 1]) / 2.0;
        if (!almost_equal(dtdt[i], expected, 1e-12, 1e-12)) {
            fprintf(stderr, "FAIL: interior index %zu mismatch\n", i);
            failures++;
        }
    }

    if (failures == 0) {
        printf("test_sequential: PASS\n");
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
