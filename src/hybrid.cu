#include "benchmark.h"
#include "common.h"
#include "csv_reader.h"
#include "cuda_check.h"
#include "dataset.h"
#include "fd_kernel.cuh"
#include "mpi_partition.h"

#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static void hybrid_cpu_slice(const double *local_temperature,
                             double *local_dtdt,
                             int cpu_count,
                             int local_count,
                             int global_start,
                             int global_n,
                             double left_halo,
                             int has_left,
                             double right_halo,
                             int has_right,
                             double h)
{
    int i;

    if (cpu_count <= 0) {
        return;
    }

#pragma omp parallel for schedule(static) default(none) \
    shared(local_temperature, local_dtdt, cpu_count, local_count, \
           global_start, global_n, left_halo, has_left, right_halo, has_right, h)
    for (i = 0; i < cpu_count; ++i) {
        const int global_i = global_start + i;
        double previous;
        double next;

        if (global_i == 0 || global_i == global_n - 1) {
            local_dtdt[i] = NAN;
            continue;
        }

        previous = (i == 0) ? (has_left ? left_halo : NAN)
                            : local_temperature[i - 1];

        if (i + 1 < local_count) {
            next = local_temperature[i + 1];
        } else {
            next = has_right ? right_halo : NAN;
        }

        local_dtdt[i] = (next - previous) / (2.0 * h);
    }
}

int main(int argc, char **argv)
{
    int rank = 0;
    int size = 1;
    int provided = 0;
    int err;
    int n = 0;
    int load_ok = 1;
    int cpu_count;
    int gpu_count;
    int block_size;
    int grid_size = 0;
    AppConfig cfg;
    TemperatureSeries series;
    MpiPartition part;
    BenchmarkMetrics metrics;
    double *result = NULL;
    double *local_temperature = NULL;
    double *local_dtdt = NULL;
    double *h_gpu_padded = NULL;
    double *h_gpu_result = NULL;
    double *d_gpu_padded = NULL;
    double *d_gpu_result = NULL;
    double left_halo = 0.0;
    double right_halo = 0.0;
    cudaEvent_t kernel_start = NULL;
    cudaEvent_t kernel_stop = NULL;
    float kernel_ms = 0.0f;
    double total_start;
    double load_time = 0.0;
    double comm_time = 0.0;
    double comm_start;
    double h2d_time = 0.0;
    double d2h_time = 0.0;
    double omp_time = 0.0;
    double proc_time = 0.0;
    double total_time = 0.0;
    double kernel_ms_d = 0.0;
    double max_load = 0.0, max_comm = 0.0, max_h2d = 0.0, max_d2h = 0.0;
    double max_omp = 0.0, max_kernel = 0.0, max_proc = 0.0, max_total = 0.0;
    int threads;
    int local_gpu_ok;
    int all_gpu_ok = 0;

    err = MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (err != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init_thread failed.\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (app_config_parse(argc, argv, &cfg, argv[0],
                         "Hybrid optional knobs: --gpu-fraction F and --block-size B.\n"
                         "OpenMP threads come from OMP_NUM_THREADS.") != 0) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        MPI_Finalize();
        return EXIT_SUCCESS;
    }

    omp_set_dynamic(0);
    threads = omp_get_max_threads();
    block_size = cfg.cuda_block_size;

    local_gpu_ok = (cuda_select_device() == 0) ? 1 : 0;
    MPI_Allreduce(&local_gpu_ok, &all_gpu_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_gpu_ok) {
        if (rank == 0) {
            fprintf(stderr, "Error: hybrid execution requires a CUDA device on every rank.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    total_start = MPI_Wtime();

    series.temperatures = NULL;
    series.timestamps = NULL;
    series.count = 0;

    if (rank == 0) {
        const double load_start = MPI_Wtime();
        if (dataset_load_series(&cfg, &series) != 0) {
            load_ok = 0;
        } else if (series.count > 2147483647U) {
            load_ok = 0;
        } else {
            n = (int)series.count;
            result = (double *)xmalloc(series.count * sizeof(double));
        }
        load_time = MPI_Wtime() - load_start;
    }

    MPI_Bcast(&load_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!load_ok) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    mpi_partition_create(n, rank, size, &part);

    local_temperature = (double *)xmalloc((size_t)(part.local_count > 0 ? part.local_count : 1) * sizeof(double));
    local_dtdt = (double *)xmalloc((size_t)(part.local_count > 0 ? part.local_count : 1) * sizeof(double));

    gpu_count = (int)((double)part.local_count * cfg.gpu_fraction + 0.5);
    if (gpu_count > part.local_count) {
        gpu_count = part.local_count;
    }
    if (gpu_count < 0) {
        gpu_count = 0;
    }
    cpu_count = part.local_count - gpu_count;

    comm_start = MPI_Wtime();
    err = MPI_Scatterv(rank == 0 ? series.temperatures : NULL,
                       part.counts, part.displs, MPI_DOUBLE,
                       local_temperature, part.local_count, MPI_DOUBLE,
                       0, MPI_COMM_WORLD);
    mpi_abort_on_error(err, rank, "MPI_Scatterv");
    comm_time += MPI_Wtime() - comm_start;

    comm_start = MPI_Wtime();
    mpi_exchange_halos(&part, local_temperature, &left_halo, &right_halo);
    comm_time += MPI_Wtime() - comm_start;

    if (gpu_count > 0) {
        int j;
        const size_t padded_n = (size_t)gpu_count + 2U;
        h_gpu_padded = (double *)xmalloc(padded_n * sizeof(double));
        h_gpu_result = (double *)xmalloc((size_t)gpu_count * sizeof(double));

        /* Left neighbor of the GPU slice. */
        if (cpu_count > 0) {
            h_gpu_padded[0] = local_temperature[cpu_count - 1];
        } else {
            h_gpu_padded[0] = (part.left_rank != MPI_PROC_NULL) ? left_halo : 0.0;
        }
        for (j = 0; j < gpu_count; ++j) {
            h_gpu_padded[j + 1] = local_temperature[cpu_count + j];
        }
        h_gpu_padded[gpu_count + 1] = (part.right_rank != MPI_PROC_NULL) ? right_halo : 0.0;

        CUDA_CHECK(cudaMalloc((void **)&d_gpu_padded, padded_n * sizeof(double)));
        CUDA_CHECK(cudaMalloc((void **)&d_gpu_result, (size_t)gpu_count * sizeof(double)));
        CUDA_CHECK(cudaEventCreate(&kernel_start));
        CUDA_CHECK(cudaEventCreate(&kernel_stop));

        {
            const double t0 = MPI_Wtime();
            CUDA_CHECK(cudaMemcpy(d_gpu_padded, h_gpu_padded, padded_n * sizeof(double),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            h2d_time = MPI_Wtime() - t0;
        }
    }

    {
        const double proc_start = MPI_Wtime();

        if (gpu_count > 0) {
            grid_size = (gpu_count + block_size - 1) / block_size;
            CUDA_CHECK(cudaEventRecord(kernel_start, 0));
            central_difference_range_kernel<<<grid_size, block_size>>>(
                d_gpu_padded, d_gpu_result, gpu_count,
                part.start_index + cpu_count, n, TIME_STEP_HOURS);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(kernel_stop, 0));
        }

        {
            const double omp_start = omp_get_wtime();
            hybrid_cpu_slice(local_temperature, local_dtdt, cpu_count, part.local_count,
                             part.start_index, n, left_halo,
                             part.left_rank != MPI_PROC_NULL,
                             right_halo, part.right_rank != MPI_PROC_NULL,
                             TIME_STEP_HOURS);
            omp_time = omp_get_wtime() - omp_start;
        }

        if (gpu_count > 0) {
            CUDA_CHECK(cudaEventSynchronize(kernel_stop));
            CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop));
            {
                const double t0 = MPI_Wtime();
                CUDA_CHECK(cudaMemcpy(h_gpu_result, d_gpu_result,
                                      (size_t)gpu_count * sizeof(double),
                                      cudaMemcpyDeviceToHost));
                d2h_time = MPI_Wtime() - t0;
            }
            for (int j = 0; j < gpu_count; ++j) {
                local_dtdt[cpu_count + j] = h_gpu_result[j];
            }
        }

        proc_time = MPI_Wtime() - proc_start;
    }

    comm_start = MPI_Wtime();
    err = MPI_Gatherv(local_dtdt, part.local_count, MPI_DOUBLE,
                      rank == 0 ? result : NULL,
                      part.counts, part.displs, MPI_DOUBLE,
                      0, MPI_COMM_WORLD);
    mpi_abort_on_error(err, rank, "MPI_Gatherv");
    comm_time += MPI_Wtime() - comm_start;

    total_time = MPI_Wtime() - total_start;
    kernel_ms_d = (double)kernel_ms;

    MPI_Reduce(&load_time, &max_load, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_time, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&h2d_time, &max_h2d, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&d2h_time, &max_d2h, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&omp_time, &max_omp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&kernel_ms_d, &max_kernel, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&proc_time, &max_proc, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int cpu_report = cpu_count;
        int gpu_report = gpu_count;
        benchmark_metrics_init(&metrics);
        metrics.has_load = 1;
        metrics.has_communication = 1;
        metrics.has_omp = 1;
        metrics.has_h2d = 1;
        metrics.has_kernel = 1;
        metrics.has_d2h = 1;
        metrics.load_ms = seconds_to_ms(max_load);
        metrics.communication_ms = seconds_to_ms(max_comm);
        metrics.omp_ms = seconds_to_ms(max_omp);
        metrics.h2d_ms = seconds_to_ms(max_h2d);
        metrics.kernel_ms = max_kernel;
        metrics.d2h_ms = seconds_to_ms(max_d2h);
        metrics.processing_ms = seconds_to_ms(max_proc);
        metrics.total_ms = seconds_to_ms(max_total);

        print_run_header("Hybrid MPI+OpenMP+CUDA", dataset_display_path(&cfg, &series),
                         series.count, TIME_STEP_HOURS, size, threads, block_size,
                         cfg.gpu_fraction);
        printf("Rank 0 CPU elements: %d\n", cpu_report);
        printf("Rank 0 GPU elements: %d\n", gpu_report);
        dataset_print_load_summary(&series);
        print_benchmark_results(&metrics);
        print_preview_results(&series, result, series.count);

        if (write_results_file(cfg.output_path, &series, result, series.count) != 0) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (gpu_count > 0) {
        CUDA_CHECK(cudaEventDestroy(kernel_start));
        CUDA_CHECK(cudaEventDestroy(kernel_stop));
        CUDA_CHECK(cudaFree(d_gpu_padded));
        CUDA_CHECK(cudaFree(d_gpu_result));
        free(h_gpu_padded);
        free(h_gpu_result);
    }

    free(local_temperature);
    free(local_dtdt);
    mpi_partition_free(&part);
    if (rank == 0) {
        free(result);
        csv_free_series(&series);
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}
