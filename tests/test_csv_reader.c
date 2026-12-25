#include "csv_reader.h"
#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(const char *message)
{
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

int main(void)
{
    TemperatureSeries series;
    int failures = 0;

    if (csv_load_series("datasets/cairo_weather.csv", 8, &series) != 0) {
        return fail("unable to load cairo dataset");
    }
    if (series.count != 8) {
        failures += fail("cairo N=8 count mismatch");
    }
    if (series.temperature_column != 2) {
        failures += fail("cairo temperature column should be 2");
    }
    if (fabs(series.temperatures[0] - 9.0) > 1e-12 ||
        fabs(series.temperatures[1] - 8.2) > 1e-12) {
        failures += fail("cairo leading temperatures mismatch");
    }
    if (series.timestamps[0] == NULL || strcmp(series.timestamps[0], "1940-01-01T00:00") != 0) {
        failures += fail("cairo timestamp was not preserved");
    }
    csv_free_series(&series);

    if (csv_load_series("datasets/open-meteo-30.05N31.30E28m.csv", 5, &series) != 0) {
        csv_free_series(&series);
        return fail("unable to load open-meteo dataset");
    }
    if (series.count != 5) {
        failures += fail("open-meteo N=5 count mismatch");
    }
    if (series.temperature_column != 1) {
        failures += fail("open-meteo temperature column should be 1");
    }
    if (fabs(series.temperatures[0] - 12.1) > 1e-12) {
        failures += fail("open-meteo first temperature mismatch");
    }
    if (series.skipped_meta < 3) {
        failures += fail("open-meteo metadata/header rows were not skipped");
    }
    csv_free_series(&series);

    if (csv_load_series("datasets/newyork_weather.csv", 4, &series) != 0) {
        return fail("unable to load newyork dataset");
    }
    if (fabs(series.temperatures[0] + 2.4) > 1e-12) {
        failures += fail("newyork first temperature mismatch");
    }
    csv_free_series(&series);

    if (csv_load_series("datasets/cairo_weather.csv", 100000000, &series) == 0) {
        csv_free_series(&series);
        failures += fail("oversized N should be rejected");
    }

    if (failures == 0) {
        printf("test_csv_reader: PASS\n");
        return EXIT_SUCCESS;
    }
    fprintf(stderr, "test_csv_reader: %d failure(s)\n", failures);
    return EXIT_FAILURE;
}
