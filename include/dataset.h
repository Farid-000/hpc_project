#ifndef DATASET_H
#define DATASET_H

#include "common.h"
#include "csv_reader.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Input selection shared by every implementation:
 *   N omitted or N <= MAX_CSV_ELEMENTS  -> read the selected CSV dataset
 *   N >  MAX_CSV_ELEMENTS              -> generate N synthetic temperatures
 *
 * Synthetic values are independent of the CSV files. They are produced by a
 * portable SplitMix64 generator so Sequential, MPI, OpenMP, CUDA, and Hybrid
 * consume the same series for a given N and seed.
 */
int dataset_request_is_synthetic(size_t max_elements);

int dataset_load_series(const AppConfig *cfg, TemperatureSeries *series);
int dataset_generate_synthetic(size_t count,
                               unsigned long long seed,
                               TemperatureSeries *series);

void dataset_print_load_summary(const TemperatureSeries *series);
const char *dataset_display_path(const AppConfig *cfg, const TemperatureSeries *series);

#ifdef __cplusplus
}
#endif

#endif /* DATASET_H */
