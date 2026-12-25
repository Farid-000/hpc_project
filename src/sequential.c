#define _POSIX_C_SOURCE 200809L

#include "benchmark.h"
#include "common.h"
#include "csv_reader.h"
#include "dataset.h"
#include "finite_difference.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    AppConfig cfg;
    TemperatureSeries series;
    BenchmarkMetrics metrics;
    double *dtdt = NULL;
    double total_start;
    double total_end;
    double load_start;
    double load_end;
    double alloc_start;
    double alloc_end;
    double proc_start;
    double proc_end;

    if (app_config_parse(argc, argv, &cfg, argv[0], NULL) != 0) {
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        return EXIT_SUCCESS;
    }

    benchmark_metrics_init(&metrics);
    total_start = monotonic_seconds();

    load_start = monotonic_seconds();
    if (dataset_load_series(&cfg, &series) != 0) {
        return EXIT_FAILURE;
    }
    load_end = monotonic_seconds();

    alloc_start = monotonic_seconds();
    dtdt = (double *)xmalloc(series.count * sizeof(double));
    alloc_end = monotonic_seconds();

    proc_start = monotonic_seconds();
    central_difference(series.temperatures, dtdt, series.count, TIME_STEP_HOURS);
    proc_end = monotonic_seconds();

    total_end = monotonic_seconds();

    metrics.has_load = 1;
    metrics.has_allocation = 1;
    metrics.load_ms = seconds_to_ms(load_end - load_start);
    metrics.allocation_ms = seconds_to_ms(alloc_end - alloc_start);
    metrics.processing_ms = seconds_to_ms(proc_end - proc_start);
    metrics.total_ms = seconds_to_ms(total_end - total_start);

    print_run_header("Sequential C", dataset_display_path(&cfg, &series), series.count,
                     TIME_STEP_HOURS, 0, 0, 0, -1.0);
    dataset_print_load_summary(&series);
    print_benchmark_results(&metrics);
    print_preview_results(&series, dtdt, series.count);

    if (write_results_file(cfg.output_path, &series, dtdt, series.count) != 0) {
        free(dtdt);
        csv_free_series(&series);
        return EXIT_FAILURE;
    }

    free(dtdt);
    csv_free_series(&series);
    return EXIT_SUCCESS;
}
