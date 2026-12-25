# Temperature Monitoring & Analysis — HPC build
# Shared C modules are compiled once per toolchain flavor and linked into each target.
# Experiment binaries are installed in build/; root copies preserve existing run/test usage.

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
OBJ   := $(BUILD)/obj

COMMON_SRCS := src/common.c src/csv_reader.c src/dataset.c src/finite_difference.c src/benchmark.c
HOST_SRCS   := $(COMMON_SRCS) src/system_info.c

COMMON_OBJS     := $(patsubst src/%.c,$(OBJ)/host/%.o,$(COMMON_SRCS))
OMP_COMMON_OBJS := $(patsubst src/%.c,$(OBJ)/omp/%.o,$(COMMON_SRCS))
MPI_COMMON_OBJS := $(patsubst src/%.c,$(OBJ)/mpi/%.o,$(COMMON_SRCS) src/mpi_partition.c)
CUDA_COMMON_OBJS:= $(patsubst src/%.c,$(OBJ)/cuda/%.o,$(COMMON_SRCS))
HYB_COMMON_OBJS := $(patsubst src/%.c,$(OBJ)/hybrid/%.o,$(COMMON_SRCS) src/mpi_partition.c)

.PHONY: all sequential mpi omp cuda hybrid sysinfo sysinfo_gpu test experiments clean dirs

all: sequential mpi omp cuda hybrid sysinfo sysinfo_gpu

dirs:
	@mkdir -p $(OBJ)/host $(OBJ)/omp $(OBJ)/mpi $(OBJ)/cuda $(OBJ)/hybrid results

$(OBJ)/host/%.o: src/%.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/omp/%.o: src/%.c | dirs
	$(CC) $(OMPFLAGS) -c $< -o $@

$(OBJ)/mpi/%.o: src/%.c | dirs
	$(MPICC) $(CFLAGS) -c $< -o $@

$(OBJ)/cuda/%.o: src/%.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/hybrid/%.o: src/%.c | dirs
	$(MPICC) $(OMPFLAGS) -c $< -o $@

$(OBJ)/host/sequential.o: src/sequential.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/omp/omp.o: src/omp.c | dirs
	$(CC) $(OMPFLAGS) -c $< -o $@

$(OBJ)/mpi/mpi.o: src/mpi.c | dirs
	$(MPICC) $(CFLAGS) -c $< -o $@

$(OBJ)/cuda/cuda.o: src/cuda.cu | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ)/hybrid/hybrid.o: src/hybrid.cu | dirs
	$(NVCC) $(NVCC_OMP) $(MPI_COMPILE) -c $< -o $@

$(OBJ)/host/sysinfo.o: src/sysinfo.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/host/system_info.o: src/system_info.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/cuda/sysinfo_gpu.o: src/sysinfo_gpu.cu | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ)/cuda/system_info_gpu.o: src/system_info.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

sequential: $(COMMON_OBJS) $(OBJ)/host/sequential.o
	$(CC) $(CFLAGS) $^ -o $(BUILD)/$@ $(LDFLAGS)
	cp -f $(BUILD)/$@ $@

omp: $(OMP_COMMON_OBJS) $(OBJ)/omp/omp.o
	$(CC) $(OMPFLAGS) $^ -o $(BUILD)/$@ $(LDFLAGS)
	cp -f $(BUILD)/$@ $@

mpi: $(MPI_COMMON_OBJS) $(OBJ)/mpi/mpi.o
	$(MPICC) $(CFLAGS) $^ -o $(BUILD)/$@ $(LDFLAGS)
	cp -f $(BUILD)/$@ $@

cuda: $(CUDA_COMMON_OBJS) $(OBJ)/cuda/cuda.o
	$(NVCC) $(NVCCFLAGS) $^ -o $(BUILD)/$@ $(LDFLAGS)
	cp -f $(BUILD)/$@ $@

hybrid: $(HYB_COMMON_OBJS) $(OBJ)/hybrid/hybrid.o
	$(NVCC) $(NVCC_OMP) $^ -o $(BUILD)/$@ $(LDFLAGS) $(MPI_LINK)
	cp -f $(BUILD)/$@ $@

sysinfo: $(OBJ)/host/system_info.o $(OBJ)/host/sysinfo.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

sysinfo_gpu: $(OBJ)/cuda/system_info_gpu.o $(OBJ)/cuda/sysinfo_gpu.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

test_csv_reader: $(COMMON_OBJS) tests/test_csv_reader.c
	$(CC) $(CFLAGS) tests/test_csv_reader.c $(COMMON_SRCS) -o $@ $(LDFLAGS)

test_dataset: $(COMMON_OBJS) tests/test_dataset.c
	$(CC) $(CFLAGS) tests/test_dataset.c $(COMMON_SRCS) -o $@ $(LDFLAGS)

test_sequential: $(OBJ)/host/common.o $(OBJ)/host/finite_difference.o tests/test_sequential.c
	$(CC) $(CFLAGS) tests/test_sequential.c src/common.c src/finite_difference.c -o $@ $(LDFLAGS)

test_correctness: $(OBJ)/host/common.o tests/test_correctness.c
	$(CC) $(CFLAGS) tests/test_correctness.c src/common.c -o $@ $(LDFLAGS)

test: sequential mpi omp cuda hybrid test_csv_reader test_dataset test_sequential test_correctness
	bash tests/run_validation.sh

experiments:
	bash scripts/run_experiments.sh

clean:
	rm -rf $(BUILD)
	rm -f sequential mpi omp cuda hybrid sysinfo sysinfo_gpu
	rm -f test_csv_reader test_dataset test_sequential test_correctness
