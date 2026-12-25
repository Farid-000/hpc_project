#ifndef CSV_READER_H
#define CSV_READER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Cleaning policy (applied identically by every implementation):
 *   - Metadata rows and header rows are skipped.
 *   - Empty lines are skipped.
 *   - Records with a missing, empty, or non-finite temperature are skipped.
 *   - Missing temperatures are never imputed or replaced with 0 / NaN.
 *   - Remaining valid observations keep their original file order.
 *
 * If interior observations were missing, skipping them would join
 * non-adjacent hours. The supplied datasets only contain trailing
 * missing temperatures, so the cleaned series remains uniformly hourly.
 */
typedef struct {
    double *temperatures;
    char **timestamps;
    size_t count;
    size_t skipped_missing;
    size_t skipped_invalid;
    size_t skipped_meta;
    int temperature_column;
    int timestamp_column;
    int synthetic;
    unsigned long long random_seed;
    char source_path[512];
} TemperatureSeries;

int csv_load_series(const char *path, size_t max_elements, TemperatureSeries *series);
void csv_free_series(TemperatureSeries *series);
void csv_print_load_summary(const TemperatureSeries *series);

#ifdef __cplusplus
}
#endif

#endif /* CSV_READER_H */
