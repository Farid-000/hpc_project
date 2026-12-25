#include "common.h"
#include "csv_reader.h"
#include "dataset.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(const char *message)
{
    fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

static int temperatures_equal(const TemperatureSeries *a, const TemperatureSeries *b)
{
    size_t i;

    if (a->count != b->count) {
        return 0;
    }
    for (i = 0; i < a->count; ++i) {
        if (a->temperatures[i] != b->temperatures[i]) {
            return 0;
        }
    }
    return 1;
}

static int all_in_range(const TemperatureSeries *series)
{
    size_t i;

    for (i = 0; i < series->count; ++i) {
        const double value = series->temperatures[i];
        if (!(value >= SYNTHETIC_TEMP_MIN_C && value <= SYNTHETIC_TEMP_MAX_C)) {
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    AppConfig cfg;
    TemperatureSeries csv_series;
    TemperatureSeries synthetic_a;
    TemperatureSeries synthetic_b;
    TemperatureSeries synthetic_c;
    TemperatureSeries loaded;
    int failures = 0;

    if (dataset_request_is_synthetic(0) ||
        dataset_request_is_synthetic(MAX_CSV_ELEMENTS) ||
        !dataset_request_is_synthetic(MAX_CSV_ELEMENTS + 1)) {
        failures += fail("synthetic threshold must be N > 2000000");
    }

    app_config_init(&cfg);
    cfg.max_elements = 8;
    cfg.dataset_path = "datasets/cairo_weather.csv";
    if (dataset_load_series(&cfg, &csv_series) != 0) {
        return fail("CSV path should load cairo N=8");
    }
    if (csv_series.synthetic || csv_series.count != 8) {
        failures += fail("cairo N=8 must come from the CSV reader");
    }
    if (fabs(csv_series.temperatures[0] - 9.0) > 1e-12) {
        failures += fail("cairo CSV first temperature mismatch");
    }
    csv_free_series(&csv_series);

    cfg.max_elements = MAX_CSV_ELEMENTS;
    cfg.dataset_path = "datasets/cairo_weather.csv";
    if (dataset_load_series(&cfg, &loaded) == 0) {
        csv_free_series(&loaded);
        failures += fail("N=2000000 must stay on the CSV path and reject oversized cairo requests");
    }

    cfg.max_elements = MAX_CSV_ELEMENTS;
    cfg.dataset_path = "datasets/newyork_weather.csv";
    if (dataset_load_series(&cfg, &loaded) != 0) {
        failures += fail("N=2000000 must read the New York CSV");
    } else {
        if (loaded.synthetic || loaded.count != MAX_CSV_ELEMENTS) {
            failures += fail("N=2000000 New York load must be a CSV series of 2000000");
        }
        if (fabs(loaded.temperatures[0] + 2.4) > 1e-12) {
            failures += fail("N=2000000 New York first temperature mismatch");
        }
        csv_free_series(&loaded);
    }

    if (dataset_generate_synthetic(MAX_CSV_ELEMENTS + 1, DEFAULT_RANDOM_SEED, &synthetic_a) != 0) {
        return fail("unable to generate synthetic N=2000001");
    }
    if (!synthetic_a.synthetic || synthetic_a.count != MAX_CSV_ELEMENTS + 1) {
        failures += fail("synthetic series metadata mismatch");
    }
    if (synthetic_a.random_seed != DEFAULT_RANDOM_SEED) {
        failures += fail("synthetic series did not record the seed");
    }
    if (!all_in_range(&synthetic_a)) {
        failures += fail("synthetic temperatures must lie in [15, 35]");
    }

    if (dataset_generate_synthetic(MAX_CSV_ELEMENTS + 1, DEFAULT_RANDOM_SEED, &synthetic_b) != 0) {
        csv_free_series(&synthetic_a);
        return fail("unable to regenerate synthetic series");
    }
    if (!temperatures_equal(&synthetic_a, &synthetic_b)) {
        failures += fail("identical seeds must reproduce the same synthetic series");
    }
    csv_free_series(&synthetic_b);

    if (dataset_generate_synthetic(MAX_CSV_ELEMENTS + 1, DEFAULT_RANDOM_SEED + 1, &synthetic_c) != 0) {
        csv_free_series(&synthetic_a);
        return fail("unable to generate synthetic series with a second seed");
    }
    if (temperatures_equal(&synthetic_a, &synthetic_c)) {
        failures += fail("different seeds should produce different synthetic series");
    }
    csv_free_series(&synthetic_c);

    cfg.max_elements = MAX_CSV_ELEMENTS + 1;
    cfg.dataset_path = "datasets/this_file_does_not_exist.csv";
    cfg.random_seed = DEFAULT_RANDOM_SEED;
    if (dataset_load_series(&cfg, &loaded) != 0) {
        csv_free_series(&synthetic_a);
        return fail("N>2000000 must generate data even if the CSV path is missing");
    }
    if (!loaded.synthetic || !temperatures_equal(&synthetic_a, &loaded)) {
        failures += fail("dispatcher must ignore the CSV path when N exceeds 2000000");
    }
    csv_free_series(&loaded);
    csv_free_series(&synthetic_a);

    if (failures == 0) {
        printf("test_dataset: PASS\n");
        return EXIT_SUCCESS;
    }
    fprintf(stderr, "test_dataset: %d failure(s)\n", failures);
    return EXIT_FAILURE;
}
