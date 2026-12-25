#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "csv_reader.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double load_ms;
    double allocation_ms;
    double processing_ms;
    double communication_ms;
    double omp_ms;
    double h2d_ms;
    double kernel_ms;
    double d2h_ms;
    double total_ms;
    int has_load;
    int has_allocation;
    int has_communication;
    int has_omp;
    int has_h2d;
    int has_kernel;
    int has_d2h;
} BenchmarkMetrics;

void benchmark_metrics_init(BenchmarkMetrics *metrics);

void print_run_header(const char *implementation,
                      const char *dataset_path,
                      size_t n,
                      double h,
                      int mpi_processes,
                      int omp_threads,
                      int cuda_block_size,
                      double gpu_fraction);

void print_benchmark_results(const BenchmarkMetrics *metrics);
void print_preview_results(const TemperatureSeries *series,
                           const double *dtdt,
                           size_t n);

int write_results_file(const char *path,
                       const TemperatureSeries *series,
                       const double *dtdt,
                       size_t n);

#ifdef __cplusplus
}
#endif

#endif /* BENCHMARK_H */
