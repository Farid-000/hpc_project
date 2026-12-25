#define _POSIX_C_SOURCE 200809L

#include "benchmark.h"
#include "common.h"
#include "csv_reader.h"
#include "dataset.h"
#include "finite_difference.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static void central_difference_omp(const double *temperature, double *dtdt, size_t n, double h)
{
    long long i;
    const long long n_signed = (long long)n;

    if (n == 0) {
        return;
    }

    /*
     * Static scheduling matches this uniform, independent stencil.
     * Each interior index reads two neighbors and writes one unique output,
     * so the loop needs no atomics or critical sections.
     */
#pragma omp parallel for schedule(static) default(none) \
    shared(temperature, dtdt, n_signed, h)
    for (i = 0; i < n_signed; ++i) {
        if (i == 0 || i == n_signed - 1) {
            dtdt[i] = NAN;
        } else {
            dtdt[i] = (temperature[i + 1] - temperature[i - 1]) / (2.0 * h);
        }
    }
}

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
    double proc_start;
    double proc_end;
    int threads;

    if (app_config_parse(argc, argv, &cfg, argv[0],
                         "OpenMP thread count is taken from OMP_NUM_THREADS.") != 0) {
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        return EXIT_SUCCESS;
    }

    omp_set_dynamic(0);
    threads = omp_get_max_threads();

    benchmark_metrics_init(&metrics);
    total_start = omp_get_wtime();

    load_start = omp_get_wtime();
    if (dataset_load_series(&cfg, &series) != 0) {
        return EXIT_FAILURE;
    }
    load_end = omp_get_wtime();

    dtdt = (double *)xmalloc(series.count * sizeof(double));

    proc_start = omp_get_wtime();
    central_difference_omp(series.temperatures, dtdt, series.count, TIME_STEP_HOURS);
    proc_end = omp_get_wtime();

    total_end = omp_get_wtime();

    metrics.has_load = 1;
    metrics.load_ms = seconds_to_ms(load_end - load_start);
    metrics.processing_ms = seconds_to_ms(proc_end - proc_start);
    metrics.total_ms = seconds_to_ms(total_end - total_start);

    print_run_header("OpenMP", dataset_display_path(&cfg, &series), series.count,
                     TIME_STEP_HOURS, 0, threads, 0, -1.0);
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
