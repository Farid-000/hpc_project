#include "benchmark.h"
#include "common.h"
#include "csv_reader.h"
#include "cuda_check.h"
#include "dataset.h"
#include "fd_kernel.cuh"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    AppConfig cfg;
    TemperatureSeries series;
    BenchmarkMetrics metrics;
    double *h_result = NULL;
    double *d_temperature = NULL;
    double *d_result = NULL;
    cudaEvent_t kernel_start;
    cudaEvent_t kernel_stop;
    float kernel_ms = 0.0f;
    int block_size;
    int grid_size;
    double total_start;
    double total_end;
    double load_start;
    double load_end;
    double h2d_start;
    double h2d_end;
    double d2h_start;
    double d2h_end;
    size_t bytes;

    if (app_config_parse(argc, argv, &cfg, argv[0],
                         "Optional third positional argument or --block-size sets the CUDA block size.") != 0) {
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        return EXIT_SUCCESS;
    }

    if (cuda_select_device() != 0) {
        return EXIT_FAILURE;
    }

    block_size = cfg.cuda_block_size;
    benchmark_metrics_init(&metrics);
    total_start = monotonic_seconds();

    load_start = monotonic_seconds();
    if (dataset_load_series(&cfg, &series) != 0) {
        return EXIT_FAILURE;
    }
    load_end = monotonic_seconds();

    if (series.count > 2147483647U) {
        fprintf(stderr, "Error: dataset is too large for the CUDA path.\n");
        csv_free_series(&series);
        return EXIT_FAILURE;
    }

    h_result = (double *)xmalloc(series.count * sizeof(double));
    bytes = series.count * sizeof(double);

    CUDA_CHECK(cudaMalloc((void **)&d_temperature, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_result, bytes));
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    h2d_start = monotonic_seconds();
    CUDA_CHECK(cudaMemcpy(d_temperature, series.temperatures, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    h2d_end = monotonic_seconds();

    grid_size = (int)((series.count + (size_t)block_size - 1) / (size_t)block_size);

    CUDA_CHECK(cudaEventRecord(kernel_start, 0));
    central_difference_kernel<<<grid_size, block_size>>>(
        d_temperature, d_result, (int)series.count, TIME_STEP_HOURS);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop));

    d2h_start = monotonic_seconds();
    CUDA_CHECK(cudaMemcpy(h_result, d_result, bytes, cudaMemcpyDeviceToHost));
    d2h_end = monotonic_seconds();

    total_end = monotonic_seconds();

    metrics.has_load = 1;
    metrics.has_h2d = 1;
    metrics.has_kernel = 1;
    metrics.has_d2h = 1;
    metrics.load_ms = seconds_to_ms(load_end - load_start);
    metrics.h2d_ms = seconds_to_ms(h2d_end - h2d_start);
    metrics.kernel_ms = (double)kernel_ms;
    metrics.d2h_ms = seconds_to_ms(d2h_end - d2h_start);
    /* Processing time is kernel-only; transfers are reported separately. */
    metrics.processing_ms = metrics.kernel_ms;
    metrics.total_ms = seconds_to_ms(total_end - total_start);

    print_run_header("CUDA", dataset_display_path(&cfg, &series), series.count,
                     TIME_STEP_HOURS, 0, 0, block_size, -1.0);
    printf("CUDA grid size: %d\n", grid_size);
    dataset_print_load_summary(&series);
    print_benchmark_results(&metrics);
    print_preview_results(&series, h_result, series.count);

    if (write_results_file(cfg.output_path, &series, h_result, series.count) != 0) {
        CUDA_CHECK(cudaEventDestroy(kernel_start));
        CUDA_CHECK(cudaEventDestroy(kernel_stop));
        CUDA_CHECK(cudaFree(d_temperature));
        CUDA_CHECK(cudaFree(d_result));
        free(h_result);
        csv_free_series(&series);
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));
    CUDA_CHECK(cudaFree(d_temperature));
    CUDA_CHECK(cudaFree(d_result));
    free(h_result);
    csv_free_series(&series);
    CUDA_CHECK(cudaDeviceReset());
    return EXIT_SUCCESS;
}
