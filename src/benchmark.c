#include "benchmark.h"
#include "common.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

void benchmark_metrics_init(BenchmarkMetrics *metrics)
{
    memset(metrics, 0, sizeof(*metrics));
}

void print_run_header(const char *implementation,
                      const char *dataset_path,
                      size_t n,
                      double h,
                      int mpi_processes,
                      int omp_threads,
                      int cuda_block_size,
                      double gpu_fraction)
{
    printf("========================================\n");
    printf("Temperature Monitoring & Analysis\n");
    printf("Implementation: %s\n", implementation);
    printf("Dataset: %s\n", dataset_path);
    printf("Number of elements: %zu\n", n);
    printf("Time step: %.1f hour\n", h);
    if (mpi_processes > 0) {
        printf("MPI processes: %d\n", mpi_processes);
    }
    if (omp_threads > 0) {
        printf("OpenMP threads: %d\n", omp_threads);
    }
    if (cuda_block_size > 0) {
        printf("CUDA block size: %d\n", cuda_block_size);
    }
    if (gpu_fraction >= 0.0) {
        printf("GPU fraction: %.2f\n", gpu_fraction);
    }
}

void print_benchmark_results(const BenchmarkMetrics *metrics)
{
    printf("Benchmark Results:\n");
    if (metrics->has_load) {
        printf("Dataset Load Time: %.6f ms\n", metrics->load_ms);
    }
    if (metrics->has_allocation) {
        printf("Allocation Time: %.6f ms\n", metrics->allocation_ms);
    }
    if (metrics->has_communication) {
        printf("Communication Time: %.6f ms\n", metrics->communication_ms);
    }
    if (metrics->has_omp) {
        printf("OpenMP CPU Processing Time: %.6f ms\n", metrics->omp_ms);
    }
    if (metrics->has_h2d) {
        printf("Host-to-Device Transfer Time: %.6f ms\n", metrics->h2d_ms);
    }
    if (metrics->has_kernel) {
        printf("CUDA Kernel Execution Time: %.6f ms\n", metrics->kernel_ms);
    }
    if (metrics->has_d2h) {
        printf("Device-to-Host Transfer Time: %.6f ms\n", metrics->d2h_ms);
    }
    printf("Processing Time: %.6f ms\n", metrics->processing_ms);
    printf("Total Execution Time: %.6f ms\n", metrics->total_ms);
}

static void print_dtdt_field(double value)
{
    if (isnan(value)) {
        printf("NAN");
    } else {
        printf("%.6f", value);
    }
}

void print_preview_results(const TemperatureSeries *series,
                           const double *dtdt,
                           size_t n)
{
    size_t i;
    size_t limit = n < PREVIEW_COUNT ? n : PREVIEW_COUNT;

    printf("First 8 Results:\n");
    printf("Index | Temperature | dT/dt\n");
    for (i = 0; i < limit; ++i) {
        printf("%zu | %.2f | ", i, series->temperatures[i]);
        print_dtdt_field(dtdt[i]);
        printf("\n");
    }
    printf("========================================\n");
}

int write_results_file(const char *path,
                       const TemperatureSeries *series,
                       const double *dtdt,
                       size_t n)
{
    FILE *file;
    size_t i;

    if (path == NULL) {
        return 0;
    }

    file = fopen(path, "w");
    if (file == NULL) {
        fprintf(stderr, "Error: cannot write results to '%s'.\n", path);
        return -1;
    }

    fprintf(file, "# count=%zu\n", n);
    fprintf(file, "# index temperature dTdt timestamp\n");
    for (i = 0; i < n; ++i) {
        const char *stamp = "";
        if (series != NULL && series->timestamps != NULL && series->timestamps[i] != NULL) {
            stamp = series->timestamps[i];
        }
        fprintf(file, "%zu %.17g ", i, series->temperatures[i]);
        if (isnan(dtdt[i])) {
            fprintf(file, "nan");
        } else {
            fprintf(file, "%.17g", dtdt[i]);
        }
        fprintf(file, " %s\n", stamp);
    }

    if (fclose(file) != 0) {
        fprintf(stderr, "Error: failed to close results file '%s'.\n", path);
        return -1;
    }
    return 0;
}
