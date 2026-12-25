#define _POSIX_C_SOURCE 200809L

#include "dataset.h"
#include "common.h"
#include "csv_reader.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/*
 * SplitMix64: a fully specified 64-bit generator. libc rand() is avoided so
 * every binary, toolchain, and rank produces the same series for one seed.
 */
static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z;

    *state += 0x9E3779B97F4A7C15ULL;
    z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double unit_interval(uint64_t bits)
{
    /* Map the top 53 bits onto [0, 1] so generated temperatures include both ends. */
    return (double)(bits >> 11) / 9007199254740991.0;
}

int dataset_request_is_synthetic(size_t max_elements)
{
    return max_elements > MAX_CSV_ELEMENTS;
}

int dataset_generate_synthetic(size_t count,
                               unsigned long long seed,
                               TemperatureSeries *series)
{
    uint64_t state;
    size_t i;
    const double span = SYNTHETIC_TEMP_MAX_C - SYNTHETIC_TEMP_MIN_C;

    if (series == NULL) {
        return -1;
    }

    memset(series, 0, sizeof(*series));
    series->temperature_column = -1;
    series->timestamp_column = -1;
    series->synthetic = 1;
    series->random_seed = seed;
    strncpy(series->source_path, "synthetic", sizeof(series->source_path) - 1);

    if (count < (size_t)MIN_OBSERVATIONS) {
        fprintf(stderr,
                "Error: synthetic generation requires at least %d temperatures, got %zu.\n",
                MIN_OBSERVATIONS, count);
        return -1;
    }

    series->temperatures = (double *)xmalloc(count * sizeof(double));
    series->timestamps = NULL;
    series->count = count;

    state = (uint64_t)seed;
    for (i = 0; i < count; ++i) {
        const double unit = unit_interval(splitmix64(&state));
        series->temperatures[i] = SYNTHETIC_TEMP_MIN_C + span * unit;
    }

    return 0;
}

int dataset_load_series(const AppConfig *cfg, TemperatureSeries *series)
{
    if (cfg == NULL || series == NULL) {
        return -1;
    }

    if (dataset_request_is_synthetic(cfg->max_elements)) {
        return dataset_generate_synthetic(cfg->max_elements, cfg->random_seed, series);
    }

    return csv_load_series(cfg->dataset_path, cfg->max_elements, series);
}

void dataset_print_load_summary(const TemperatureSeries *series)
{
    if (series == NULL) {
        return;
    }

    if (series->synthetic) {
        printf("Data source: synthetic\n");
        printf("Valid observations: %zu\n", series->count);
        printf("Random seed: %llu\n", series->random_seed);
        printf("Synthetic temperature range: %.1f C to %.1f C\n",
               SYNTHETIC_TEMP_MIN_C, SYNTHETIC_TEMP_MAX_C);
        return;
    }

    printf("Data source: CSV\n");
    csv_print_load_summary(series);
}

const char *dataset_display_path(const AppConfig *cfg, const TemperatureSeries *series)
{
    if (series != NULL && series->synthetic) {
        return "synthetic";
    }
    if (cfg != NULL && cfg->dataset_path != NULL) {
        return cfg->dataset_path;
    }
    return DEFAULT_DATASET;
}
