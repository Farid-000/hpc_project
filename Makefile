# Temperature Monitoring & Analysis — HPC build
# Shared C modules are compiled once per toolchain flavor and linked into each target.

CC       := gcc
MPICC    := mpicc
NVCC     := nvcc

CSTD     := -std=c11
WARN     := -Wall -Wextra
OPT      := -O2
INCLUDES := -Iinclude

CFLAGS   := $(OPT) $(WARN) $(CSTD) $(INCLUDES)
OMPFLAGS := $(CFLAGS) -fopenmp
LDFLAGS  := -lm

# Host code linked by nvcc is compiled as C++-compatible C. Keep the sources C-style.
NVCC_ARCH    ?= -arch=sm_120
NVCCFLAGS    := $(OPT) $(NVCC_ARCH) -Iinclude -Xcompiler "$(WARN),-O2"
NVCC_OMP     := $(NVCCFLAGS) -Xcompiler -fopenmp,-DOMPI_SKIP_MPICXX

MPI_COMPILE  := $(shell $(MPICC) -showme:compile)
MPI_LINK     := $(shell $(MPICC) -showme:link)

BUILD := build

COMMON_SRCS := src/common.c src/csv_reader.c src/finite_difference.c src/benchmark.c
HOST_SRCS   := $(COMMON_SRCS) src/system_info.c

COMMON_OBJS     := $(patsubst src/%.c,$(BUILD)/host/%.o,$(COMMON_SRCS))
OMP_COMMON_OBJS := $(patsubst src/%.c,$(BUILD)/omp/%.o,$(COMMON_SRCS))
MPI_COMMON_OBJS := $(patsubst src/%.c,$(BUILD)/mpi/%.o,$(COMMON_SRCS) src/mpi_partition.c)
CUDA_COMMON_OBJS:= $(patsubst src/%.c,$(BUILD)/cuda/%.o,$(COMMON_SRCS))
HYB_COMMON_OBJS := $(patsubst src/%.c,$(BUILD)/hybrid/%.o,$(COMMON_SRCS) src/mpi_partition.c)

.PHONY: all sequential mpi omp cuda hybrid sysinfo sysinfo_gpu test clean dirs

all: sequential mpi omp cuda hybrid sysinfo sysinfo_gpu

dirs:
	@mkdir -p $(BUILD)/host $(BUILD)/omp $(BUILD)/mpi $(BUILD)/cuda $(BUILD)/hybrid results

$(BUILD)/host/%.o: src/%.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/omp/%.o: src/%.c | dirs
	$(CC) $(OMPFLAGS) -c $< -o $@

$(BUILD)/mpi/%.o: src/%.c | dirs
	$(MPICC) $(CFLAGS) -c $< -o $@

$(BUILD)/cuda/%.o: src/%.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/hybrid/%.o: src/%.c | dirs
	$(MPICC) $(OMPFLAGS) -c $< -o $@

$(BUILD)/host/sequential.o: src/sequential.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/omp/omp.o: src/omp.c | dirs
	$(CC) $(OMPFLAGS) -c $< -o $@

$(BUILD)/mpi/mpi.o: src/mpi.c | dirs
	$(MPICC) $(CFLAGS) -c $< -o $@

$(BUILD)/cuda/cuda.o: src/cuda.cu | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/hybrid/hybrid.o: src/hybrid.cu | dirs
	$(NVCC) $(NVCC_OMP) $(MPI_COMPILE) -c $< -o $@

$(BUILD)/host/sysinfo.o: src/sysinfo.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/host/system_info.o: src/system_info.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/cuda/sysinfo_gpu.o: src/sysinfo_gpu.cu | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/cuda/system_info_gpu.o: src/system_info.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

sequential: $(COMMON_OBJS) $(BUILD)/host/sequential.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

omp: $(OMP_COMMON_OBJS) $(BUILD)/omp/omp.o
	$(CC) $(OMPFLAGS) $^ -o $@ $(LDFLAGS)

mpi: $(MPI_COMMON_OBJS) $(BUILD)/mpi/mpi.o
	$(MPICC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

cuda: $(CUDA_COMMON_OBJS) $(BUILD)/cuda/cuda.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

hybrid: $(HYB_COMMON_OBJS) $(BUILD)/hybrid/hybrid.o
	$(NVCC) $(NVCC_OMP) $^ -o $@ $(LDFLAGS) $(MPI_LINK)

sysinfo: $(BUILD)/host/system_info.o $(BUILD)/host/sysinfo.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

sysinfo_gpu: $(BUILD)/cuda/system_info_gpu.o $(BUILD)/cuda/sysinfo_gpu.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

test_csv_reader: $(COMMON_OBJS) tests/test_csv_reader.c
	$(CC) $(CFLAGS) tests/test_csv_reader.c $(COMMON_SRCS) -o $@ $(LDFLAGS)

test_sequential: $(BUILD)/host/common.o $(BUILD)/host/finite_difference.o tests/test_sequential.c
	$(CC) $(CFLAGS) tests/test_sequential.c src/common.c src/finite_difference.c -o $@ $(LDFLAGS)

test_correctness: $(BUILD)/host/common.o tests/test_correctness.c
	$(CC) $(CFLAGS) tests/test_correctness.c src/common.c -o $@ $(LDFLAGS)

test: sequential mpi omp cuda hybrid test_csv_reader test_sequential test_correctness
	bash tests/run_validation.sh

clean:
	rm -rf $(BUILD)
	rm -f sequential mpi omp cuda hybrid sysinfo sysinfo_gpu
	rm -f test_csv_reader test_sequential test_correctness
