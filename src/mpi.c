#define _POSIX_C_SOURCE 200809L

#include "benchmark.h"
#include "common.h"
#include "csv_reader.h"
#include "dataset.h"
#include "finite_difference.h"
#include "mpi_partition.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    int rank = 0;
    int size = 1;
    int err;
    int n = 0;
    int load_ok = 1;
    AppConfig cfg;
    TemperatureSeries series;
    MpiPartition part;
    BenchmarkMetrics metrics;
    double *result = NULL;
    double *local_temperature = NULL;
    double *local_dtdt = NULL;
    double left_halo = 0.0;
    double right_halo = 0.0;
    double total_start;
    double load_start = 0.0;
    double load_end = 0.0;
    double comm_start;
    double comm_time = 0.0;
    double proc_start;
    double proc_time;
    double total_time;
    double max_proc = 0.0;
    double max_comm = 0.0;
    double max_total = 0.0;
    double max_load = 0.0;

    err = MPI_Init(&argc, &argv);
    if (err != MPI_SUCCESS) {
        fprintf(stderr, "MPI_Init failed.\n");
        return EXIT_FAILURE;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (app_config_parse(argc, argv, &cfg, argv[0], NULL) != 0) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        MPI_Finalize();
        return EXIT_SUCCESS;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    total_start = MPI_Wtime();

    series.temperatures = NULL;
    series.timestamps = NULL;
    series.count = 0;

    if (rank == 0) {
        load_start = MPI_Wtime();
        if (dataset_load_series(&cfg, &series) != 0) {
            load_ok = 0;
        } else if (series.count > 2147483647U) {
            fprintf(stderr, "Error: dataset is too large for the MPI path.\n");
            load_ok = 0;
        } else {
            n = (int)series.count;
            result = (double *)xmalloc(series.count * sizeof(double));
        }
        load_end = MPI_Wtime();
    }

    MPI_Bcast(&load_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!load_ok) {
        if (rank == 0) {
            csv_free_series(&series);
            free(result);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    mpi_partition_create(n, rank, size, &part);

    local_temperature = (double *)xmalloc((size_t)(part.local_count > 0 ? part.local_count : 1) * sizeof(double));
    local_dtdt = (double *)xmalloc((size_t)(part.local_count > 0 ? part.local_count : 1) * sizeof(double));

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

    proc_start = MPI_Wtime();
    central_difference_local(local_temperature, local_dtdt,
                             (size_t)part.local_count, (size_t)part.start_index, (size_t)n,
                             left_halo, part.left_rank != MPI_PROC_NULL,
                             right_halo, part.right_rank != MPI_PROC_NULL,
                             TIME_STEP_HOURS);
    proc_time = MPI_Wtime() - proc_start;

    comm_start = MPI_Wtime();
    err = MPI_Gatherv(local_dtdt, part.local_count, MPI_DOUBLE,
                      rank == 0 ? result : NULL,
                      part.counts, part.displs, MPI_DOUBLE,
                      0, MPI_COMM_WORLD);
    mpi_abort_on_error(err, rank, "MPI_Gatherv");
    comm_time += MPI_Wtime() - comm_start;

    total_time = MPI_Wtime() - total_start;

    MPI_Reduce(&proc_time, &max_proc, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_time, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    {
        double load_time = (rank == 0) ? (load_end - load_start) : 0.0;
        MPI_Reduce(&load_time, &max_load, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        benchmark_metrics_init(&metrics);
        metrics.has_load = 1;
        metrics.has_communication = 1;
        metrics.load_ms = seconds_to_ms(max_load);
        metrics.processing_ms = seconds_to_ms(max_proc);
        metrics.communication_ms = seconds_to_ms(max_comm);
        metrics.total_ms = seconds_to_ms(max_total);

        print_run_header("MPI", dataset_display_path(&cfg, &series), series.count,
                         TIME_STEP_HOURS, size, 0, 0, -1.0);
        dataset_print_load_summary(&series);
        print_benchmark_results(&metrics);
        print_preview_results(&series, result, series.count);

        if (write_results_file(cfg.output_path, &series, result, series.count) != 0) {
            free(local_temperature);
            free(local_dtdt);
            free(result);
            csv_free_series(&series);
            mpi_partition_free(&part);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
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
