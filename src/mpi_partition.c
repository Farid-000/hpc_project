#include "mpi_partition.h"
#include "common.h"

#include <stdio.h>
#include <stdlib.h>

void mpi_abort_on_error(int err, int rank, const char *what)
{
    if (err != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d: MPI error during %s (code %d).\n", rank, what, err);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
}

int mpi_partition_create(int global_n, int rank, int size, MpiPartition *part)
{
    int p;
    int base;
    int remainder;
    int left;
    int right;

    part->rank = rank;
    part->size = size;
    part->global_n = global_n;
    part->counts = (int *)xcalloc((size_t)size, sizeof(int));
    part->displs = (int *)xcalloc((size_t)size, sizeof(int));

    base = global_n / size;
    remainder = global_n % size;

    for (p = 0; p < size; ++p) {
        part->counts[p] = base + (p < remainder ? 1 : 0);
        part->displs[p] = (p * base) + (p < remainder ? p : remainder);
    }

    part->local_count = part->counts[rank];
    part->start_index = part->displs[rank];

    /* Neighbor ranks that actually own at least one sample. */
    left = MPI_PROC_NULL;
    for (p = rank - 1; p >= 0; --p) {
        if (part->counts[p] > 0) {
            left = p;
            break;
        }
    }

    right = MPI_PROC_NULL;
    for (p = rank + 1; p < size; ++p) {
        if (part->counts[p] > 0) {
            right = p;
            break;
        }
    }

    part->left_rank = left;
    part->right_rank = right;
    return 0;
}

void mpi_partition_free(MpiPartition *part)
{
    free(part->counts);
    free(part->displs);
    part->counts = NULL;
    part->displs = NULL;
}

int mpi_exchange_halos(const MpiPartition *part,
                       const double *local_temperature,
                       double *left_halo,
                       double *right_halo)
{
    double send_left = 0.0;
    double send_right = 0.0;
    int err;

    *left_halo = 0.0;
    *right_halo = 0.0;

    if (part->local_count <= 0) {
        return 0;
    }

    send_left = local_temperature[0];
    send_right = local_temperature[part->local_count - 1];

    /*
     * Rank order:
     *   1. send my first value left, receive the next rank's first value as right halo
     *   2. send my last value right, receive the previous rank's last value as left halo
     * Using Sendrecv on both directions avoids the classic left/right deadlock.
     */
    err = MPI_Sendrecv(&send_left, 1, MPI_DOUBLE, part->left_rank, 101,
                       right_halo, 1, MPI_DOUBLE, part->right_rank, 101,
                       MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    mpi_abort_on_error(err, part->rank, "halo exchange (left send / right recv)");

    err = MPI_Sendrecv(&send_right, 1, MPI_DOUBLE, part->right_rank, 202,
                       left_halo, 1, MPI_DOUBLE, part->left_rank, 202,
                       MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    mpi_abort_on_error(err, part->rank, "halo exchange (right send / left recv)");

    return 0;
}
