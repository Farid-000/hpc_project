# Temperature Monitoring & Analysis

Independent C/CUDA implementation of an HPC temperature-monitoring project. The programs compute the hourly rate of temperature change from weather time series using a central finite-difference stencil, then report the same numerical results under sequential, MPI, OpenMP, CUDA, and hybrid execution models.

This repository is a from-scratch rebuild. Shared parsing, timing, and reporting live in reusable modules so every implementation applies the same mathematical rules.

## Objectives

- Preserve the original scientific calculation and boundary policy.
- Provide five comparable implementations: Sequential, MPI, OpenMP, CUDA, and Hybrid MPI+OpenMP+CUDA.
- Make dataset size and dataset path runtime options instead of hardcoded `N`.
- Read CSV temperatures when `N` is 2,000,000 or less, and generate a shared synthetic series when `N` exceeds 2,000,000.
- Measure processing time separately from total execution time, plus communication and GPU transfer overhead where those costs exist.
- Validate every parallel result against the sequential reference.

## Mathematical method

For an interior sample `i`:

```text
dT/dt = (T[i+1] - T[i-1]) / (2 * h)
```

| Symbol | Meaning |
| --- | --- |
| `T[i]` | Temperature at the current hourly observation |
| `T[i-1]` | Temperature at the previous observation |
| `T[i+1]` | Temperature at the next observation |
| `h` | Time step, default **1.0 hour** |

The derivative unit is **°C/hour**.

The central difference is a second-order approximation of the first derivative. It uses one neighbor on each side of the current sample, so the first and last observations do not have a complete stencil.

### Boundary policy

Every implementation uses the same rule:

- index `0`: `NAN`
- index `N-1`: `NAN`
- interior indices: central finite difference

No one-sided difference is introduced at the ends.

## Implementations

### Sequential (`src/sequential.c`)

Reference implementation. Rank-free C code loads the temperature series through the shared dataset loader, allocates the result array, evaluates the stencil in a single loop, and prints timings plus the first eight results. Parallel programs are validated against this output.

### MPI (`src/mpi.c`)

Distributed-memory version:

1. Rank 0 reads the dataset.
2. `N` is broadcast.
3. Samples are partitioned with `MPI_Scatterv`, including uneven remainders.
4. Neighboring ranks that actually own data exchange one halo value with `MPI_Sendrecv`.
5. Each rank computes its local stencil.
6. Results return to rank 0 with `MPI_Gatherv`.

The partition does **not** assume that `N` is divisible by the process count. Empty ranks are skipped during halo exchange so `N < P` cannot deadlock. Reported MPI times are the maximum across ranks.

### OpenMP (`src/omp.c`)

Shared-memory version. After the same CSV load used by Sequential, a single `#pragma omp parallel for schedule(static)` evaluates the stencil. Static scheduling matches this uniform, independent loop. Thread count comes from `OMP_NUM_THREADS`. Dynamic team sizing is disabled.

### CUDA (`src/cuda.cu`)

GPU version:

1. Copy the cleaned temperature array host → device.
2. Launch one thread per sample.
3. Copy the derivative array device → host.

The kernel writes `NAN` at the two boundaries and does not read out-of-range neighbors. Grid size is computed from `N` and the block size. Kernel time is measured with CUDA events. Shared, constant, and texture memory are not used: the stencil is a streaming read of two neighbors, so those memories would add complexity without a justified benefit for this workload.

Default block size is 256 and can be changed with `--block-size`.

### Hybrid (`src/hybrid.cu`)

Each MPI rank receives a contiguous chunk, exchanges halos, then splits that chunk between:

- OpenMP on the CPU prefix
- CUDA on the GPU suffix

The default GPU fraction is `0.50`. Fractions `0.0` and `1.0` are valid and cover the empty-CPU / empty-GPU cases. The GPU slice is copied with one left neighbor and one right neighbor so the range kernel can evaluate the same central difference as the CPU path. CUDA work is launched first, the CPU slice runs concurrently with OpenMP, then the kernel is synchronized and the GPU results are copied back.

All MPI ranks currently share CUDA device 0, which matches a typical single-GPU workstation.

## Project structure

```text
.
├── datasets/
│   ├── cairo_weather.csv
│   └── newyork_weather.csv
├── include/
│   ├── common.h
│   ├── csv_reader.h
│   ├── dataset.h
│   ├── finite_difference.h
│   ├── benchmark.h
│   ├── system_info.h
│   ├── mpi_partition.h
│   ├── cuda_check.h
│   └── fd_kernel.cuh
├── src/
│   ├── common.c
│   ├── csv_reader.c
│   ├── dataset.c
│   ├── finite_difference.c
│   ├── benchmark.c
│   ├── system_info.c
│   ├── mpi_partition.c
│   ├── sequential.c
│   ├── mpi.c
│   ├── omp.c
│   ├── cuda.cu
│   ├── hybrid.cu
│   ├── sysinfo.c
│   └── sysinfo_gpu.cu
├── tests/
│   ├── test_csv_reader.c
│   ├── test_dataset.c
│   ├── test_sequential.c
│   ├── test_correctness.c
│   └── run_validation.sh
├── scripts/
│   ├── run_experiments.sh
│   └── experiment_utils.py
├── build/
│   ├── sequential
│   ├── mpi
│   ├── omp
│   ├── cuda
│   └── hybrid
├── results/
├── Makefile
└── README.md
```

## Datasets

| File | Structure | Notes |
| --- | --- | --- |
| `datasets/cairo_weather.csv` | `city,timestamp,temperature,flag` with no header | 761,664 rows; last 24 temperatures on 2026-11-20 are missing |
| `datasets/newyork_weather.csv` | same headerless layout | Four concatenated station series: Manhattan, Bronx, Staten Island, Far Rockaway. 99 trailing missing temperatures, 24/25 per station |

Default dataset for every program: `datasets/cairo_weather.csv`.

The New York file is processed in file order, matching the original project's flat-series treatment. Station boundaries are therefore adjacent samples in the derivative. That is a property of the source file, not a second mathematical formula.

### CSV cleaning policy

The shared reader (`src/csv_reader.c`):

- skips metadata, headers, and empty lines
- identifies the temperature column from a header containing `temp`/`temperature`, otherwise from the first numeric field after the timestamp
- preserves timestamps and original observation order
- **skips** records whose temperature is missing, empty, or non-finite
- never replaces a missing temperature with `0`, a neighbor value, or `NAN`
- requires at least three valid observations
- if `N` is given and `N <= 2000000`, keeps the first `N` valid observations and rejects a request larger than the cleaned series

The supplied files only contain trailing missing temperatures, so skipping them leaves a uniformly hourly series. If a future file had interior gaps, those rows would also be omitted rather than silently treated as valid temperatures; the hourly step `h = 1` would then be an approximation across the gap. That policy is intentional and is reported in the load summary (`Skipped missing temperatures`).

CSV parsing is unchanged. Every implementation still uses `src/csv_reader.c` for Cairo and New York files.

### Input selection and synthetic temperatures

The shared loader (`src/dataset.c`) chooses the input from the requested `N`:

| Requested `N` | Input |
| --- | --- |
| omitted | Entire cleaned CSV series, as before |
| `N <= 2000000` | First `N` valid temperatures from the selected CSV dataset |
| `N > 2000000` | `N` synthetic temperatures; Cairo and New York CSV files are not read |

Synthetic values are independent uniform samples in **[15 °C, 35 °C]**. The generator is a portable SplitMix64 sequence, so Sequential, MPI, OpenMP, CUDA, and Hybrid all consume the same series for a given `N` and seed.

The seed is fixed and configurable:

- default: `42`
- environment variable: `HPC_RANDOM_SEED`
- command-line override: `--seed S`

`--seed` and `HPC_RANDOM_SEED` affect only the synthetic path. CSV runs ignore them.

When `N` exceeds 2,000,000 the dataset path argument is accepted and ignored, so existing command lines keep working. The run header prints `Dataset: synthetic`.

## Command-line arguments

All programs accept:

```text
program [N] [dataset.csv] [options]
```

| Argument | Meaning |
| --- | --- |
| `N` | Optional. If omitted, process the entire cleaned CSV dataset. If `N <= 2000000`, process the first `N` valid CSV temperatures. If `N > 2000000`, generate `N` synthetic temperatures and skip the CSV files. |
| `dataset.csv` | Optional. Defaults to `datasets/cairo_weather.csv`. A path may also be given as the first positional argument when `N` is omitted. Ignored when `N > 2000000`. |
| `--output PATH` | Write the full result table used by the correctness tests. |
| `--block-size B` | CUDA / hybrid threads per block (`32..1024`). |
| `--gpu-fraction F` | Hybrid share of each MPI chunk assigned to the GPU (`0..1`). |
| `--seed S` | Unsigned seed for synthetic generation. Default `42`, or `HPC_RANDOM_SEED` when that variable is set. |
| `-h`, `--help` | Print usage. |

OpenMP thread count is taken from `OMP_NUM_THREADS`. MPI process count is taken from `mpirun -np`.

## Compilation

Requirements:

- `gcc` with C11 and OpenMP
- MPI (`mpicc` / `mpirun`), tested with Open MPI 4.1
- NVIDIA CUDA toolkit (`nvcc`) and a working GPU driver for CUDA and hybrid runs

```bash
make
make sequential
make mpi
make omp
make cuda
make hybrid
make sysinfo
make sysinfo_gpu
make test
make experiments
make clean
```

Each of the five implementations is linked to `build/<name>` and also copied to `./<name>` so existing commands such as `./sequential` and `make test` keep working.

Default CUDA architecture is `sm_120` (compute capability 12.0). Override it when building for another GPU:

```bash
make cuda hybrid sysinfo_gpu NVCC_ARCH="-arch=sm_86"
```

Compiler flags include `-O2 -Wall -Wextra -std=c11` for host C code. CUDA sources are compiled with `nvcc` and remain C-style CUDA C.

## Execution examples

Run from the project root so the default `datasets/` paths resolve.

### Sequential

```bash
./sequential
./sequential 1000
./sequential 1000 datasets/cairo_weather.csv
./sequential datasets/newyork_weather.csv
./sequential 2000001 --seed 42
```

### MPI

```bash
mpirun -np 4 ./mpi
mpirun -np 4 ./mpi 1000
mpirun -np 4 ./mpi 1000 datasets/cairo_weather.csv
mpirun -np 5 ./mpi 3 datasets/cairo_weather.csv
```

### OpenMP

```bash
./omp
OMP_NUM_THREADS=4 ./omp 1000
OMP_NUM_THREADS=4 ./omp 1000 datasets/cairo_weather.csv
```

### CUDA

```bash
./cuda
./cuda 1000
./cuda 1000 datasets/cairo_weather.csv
./cuda 1000 datasets/cairo_weather.csv --block-size 128
```

### Hybrid

```bash
mpirun -np 4 ./hybrid
mpirun -np 4 ./hybrid 1000
OMP_NUM_THREADS=4 mpirun -np 4 ./hybrid 1000 datasets/cairo_weather.csv
OMP_NUM_THREADS=2 mpirun -np 3 ./hybrid 1000 datasets/cairo_weather.csv --gpu-fraction 0.25
```

### System information

CPU and RAM, no CUDA dependency:

```bash
./sysinfo
```

CPU, RAM, and CUDA device properties:

```bash
./sysinfo_gpu
```

## Benchmarking methodology

Timers:

| Implementation | Clock |
| --- | --- |
| Sequential / CUDA host | `clock_gettime(CLOCK_MONOTONIC)` |
| OpenMP | `omp_get_wtime()` |
| MPI / hybrid | `MPI_Wtime()` after `MPI_Barrier` |
| CUDA kernel | CUDA events |

**Processing time** is the finite-difference work only:

- Sequential / OpenMP: stencil loop
- MPI: local stencil, reported as the max rank time
- CUDA: kernel time only
- Hybrid: overlapped OpenMP + CUDA wall time on each rank, reported as the max rank time

**Total execution time** covers the workflow through result collection: allocation, dataset load, communication, transfers, and computation. Printing is excluded. GPU work is synchronized before the final timestamp. MPI programs report the maximum rank time.

Implementation-specific metrics are printed only when they exist:

- MPI / hybrid: communication time (`Scatterv` + halo exchange + `Gatherv`)
- CUDA / hybrid: H2D, kernel, D2H
- Hybrid: OpenMP CPU time
- Sequential: optional load and allocation times

Times are displayed in milliseconds.

### Sample output

```text
Dataset: datasets/cairo_weather.csv
Number of elements: 1000
MPI processes: 4
Time step: 1.0 hour
Data source: CSV
Benchmark Results:
Processing Time: X.XXXXXX ms
Communication Time: X.XXXXXX ms
Total Execution Time: X.XXXXXX ms
First 8 Results:
Index | Temperature | dT/dt
0 | 9.00 | NAN
1 | 8.20 | -1.250000
...
========================================
```

For this stencil the arithmetic intensity is tiny, so end-to-end time on the CSV path is usually dominated by parsing rather than the derivative loop. Synthetic runs replace CSV I/O with generation of the same `N` values for every implementation. Total time and processing time still answer different questions.

A synthetic run prints `Dataset: synthetic`, `Data source: synthetic`, the seed, and the `[15, 35]` °C range.

## Automated experiments

Run the full benchmark campaign from the project root:

```bash
make experiments
```

This builds all five implementations, writes the compiled programs to `build/`, and executes `scripts/run_experiments.sh`. The same campaign can be started directly:

```bash
bash scripts/run_experiments.sh
```

The runner:

- tests Sequential, MPI, OpenMP, CUDA, and Hybrid
- uses both CSV datasets for sizes `N <= 2000000`, including the default sizes `1000` and `1000000`
- uses one shared synthetic series for sizes `N > 2000000`, including the default size `100000000`
- if a CSV-path `N` is larger than a cleaned dataset, the run uses every available observation from that file
- generates synthetic temperatures with seed `HPC_RANDOM_SEED` / `EXPERIMENT_RANDOM_SEED` (default `42`)
- sweeps MPI process counts `1 2 4 8`, OpenMP thread counts `1 2 4 8`, CUDA block sizes `64 128 256 512`, and Hybrid GPU fractions `0.00 0.25 0.50 0.75 1.00`
- also sweeps Hybrid MPI process counts, OpenMP threads, and CUDA block sizes on the largest configured size
- repeats every configuration 3 times
- checks MPI and CUDA availability before those experiments and records skipped/failed configurations instead of aborting the campaign
- writes one log per execution and CSV summaries with average and median times

Each campaign creates a new timestamped directory:

```text
results/experiment_YYYYMMDD_HHMMSS/
    benchmark_results.csv
    summary.csv
    configuration.txt
    logs/
```

`benchmark_results.csv` stores one row per execution, including configuration, status, parsed metrics, wall-clock time, and the log path. `summary.csv` groups repeats and reports average and median values for processing time, total time, and the implementation-specific metrics that were captured.

Override the default matrix with environment variables when a smaller campaign is needed:

```bash
EXPERIMENT_REPEATS=1 \
EXPERIMENT_SIZES="1000 1000000 2000001" \
EXPERIMENT_RANDOM_SEED=42 \
EXPERIMENT_MPI_PROCS="2 4" \
EXPERIMENT_OMP_THREADS="2 4" \
EXPERIMENT_CUDA_BLOCKS="128 256" \
EXPERIMENT_GPU_FRACTIONS="0.50 1.00" \
make experiments
```

`make test` is unchanged and still runs the correctness validation suite.

## Correctness validation

Sequential output is the reference. `make test` builds the programs and runs `tests/run_validation.sh`, which:

- checks the CSV reader, the synthetic loader, and the sequential stencil on a known Cairo prefix
- compares OpenMP, CUDA, MPI (`np = 2,3,4,5`) and hybrid against sequential dumps
- uses `N = 3, 8, 100, 1000, 10000, 100000` and the full cleaned dataset
- repeats the comparison on both CSV files
- checks the CSV path at the threshold with `N = 2000000` on New York, and rejects Cairo `N = 2000000` because that file is shorter
- checks the synthetic path with `N = 2000001`, including identical results across implementations, ignored CSV paths, and seed reproducibility
- sweeps OpenMP thread counts and CUDA block sizes
- checks hybrid `--gpu-fraction 0.0` and `1.0`

Comparison uses absolute and relative tolerances of `1e-12`. Two `NAN` values compare equal. The first and last derivatives must be `NAN`.

A single pair of dumps can be compared directly:

```bash
./sequential 1000 datasets/cairo_weather.csv --output results/ref.txt
mpirun -np 3 ./mpi 1000 datasets/cairo_weather.csv --output results/mpi.txt
./test_correctness results/ref.txt results/mpi.txt
```

## Performance metrics

| Metric | Meaning |
| --- | --- |
| Dataset Load Time | CSV parse and cleaning, or synthetic generation |
| Allocation Time | Sequential result-array allocation |
| Processing Time | Finite-difference work, as defined above |
| Communication Time | MPI distribution, halo exchange, and gather |
| OpenMP CPU Processing Time | Hybrid CPU slice |
| Host-to-Device Transfer Time | CUDA / hybrid input copy |
| CUDA Kernel Execution Time | Device stencil |
| Device-to-Host Transfer Time | CUDA / hybrid result copy |
| Total Execution Time | End-to-end workflow without printing |

Unavailable metrics are omitted rather than printed as zero.

## Known limitations

- The derivative kernel is memory-bandwidth light and very cheap; CSV I/O dominates default full-dataset runs. Synthetic runs with `N > 2000000` replace that I/O with in-memory generation.
- Requested `N` values above 2,000,000 never fall back to a shorter CSV file.
- Hybrid ranks share one GPU. Multi-process CUDA concurrency on a single laptop GPU can serialize kernel launches.
- New York observations from four stations are concatenated in file order. Derivatives at station joins mix unrelated series.
- MPI counts use 32-bit `int`. The included datasets fit comfortably.
- CUDA and hybrid binaries require a working NVIDIA driver at run time. Host-only tools (`sequential`, `omp`, `mpi`, `sysinfo`) do not.
- Default `nvcc` architecture is `sm_120`. Rebuild with `NVCC_ARCH` on older GPUs.
- Interior missing temperatures are skipped, not interpolated.

## Environment used for this rebuild

The implementation was compiled and executed on:

- Open MPI 4.1.6
- GCC 13.3 with OpenMP
- CUDA toolkit 13.2
- NVIDIA GeForce RTX 5050 Laptop GPU, compute capability 12.0

`make test` completed with matching sequential / OpenMP / MPI / CUDA / hybrid results for the configured cases, including uneven MPI partitions, full cleaned datasets, the `N = 2000000` CSV threshold, and the `N = 2000001` synthetic path.
