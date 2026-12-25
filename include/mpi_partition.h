#ifndef MPI_PARTITION_H
#define MPI_PARTITION_H

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int rank;
    int size;
    int global_n;
    int local_count;
    int start_index;
    int left_rank;
    int right_rank;
    int *counts;
    int *displs;
} MpiPartition;

int mpi_partition_create(int global_n, int rank, int size, MpiPartition *part);
void mpi_partition_free(MpiPartition *part);

/*
 * Exchange one halo value with the nearest ranks that actually own data.
 * Empty ranks are skipped so uneven partitions and N < P stay deadlock-free.
 */
int mpi_exchange_halos(const MpiPartition *part,
                       const double *local_temperature,
                       double *left_halo,
                       double *right_halo);

void mpi_abort_on_error(int err, int rank, const char *what);

#ifdef __cplusplus
}
#endif

#endif /* MPI_PARTITION_H */
