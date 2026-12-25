#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p results

pass=0
fail=0

run_ok() {
    local name="$1"
    shift
    echo "---- $name ----"
    if "$@"; then
        pass=$((pass + 1))
    else
        echo "FAILED: $name"
        fail=$((fail + 1))
    fi
}

compare_case() {
    local label="$1"
    local n_arg="$2"
    local dataset="$3"
    local ref="results/ref_${label}.txt"
    local cand="results/cand_${label}.txt"

    local -a size_args=()
    if [[ -n "$n_arg" ]]; then
        size_args=("$n_arg")
    fi

    ./sequential "${size_args[@]}" "$dataset" --output "$ref" >/dev/null

    ./omp "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
    ./test_correctness "$ref" "$cand"

    if [[ -x ./cuda ]]; then
        if ./cuda "${size_args[@]}" "$dataset" --output "$cand" >/dev/null; then
            ./test_correctness "$ref" "$cand"
        else
            echo "CUDA execution failed for $label"
            return 1
        fi
    fi

    mpirun -np 2 ./mpi "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
    ./test_correctness "$ref" "$cand"
    mpirun -np 3 ./mpi "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
    ./test_correctness "$ref" "$cand"
    mpirun -np 4 ./mpi "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
    ./test_correctness "$ref" "$cand"
    mpirun -np 5 ./mpi "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
    ./test_correctness "$ref" "$cand"

    if [[ -x ./hybrid ]]; then
        OMP_NUM_THREADS=2 mpirun -np 2 ./hybrid "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
        ./test_correctness "$ref" "$cand"
        OMP_NUM_THREADS=4 mpirun -np 3 ./hybrid "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
        ./test_correctness "$ref" "$cand"
        OMP_NUM_THREADS=2 mpirun -np 4 ./hybrid "${size_args[@]}" "$dataset" --output "$cand" >/dev/null
        ./test_correctness "$ref" "$cand"
        OMP_NUM_THREADS=2 mpirun -np 5 ./hybrid "${size_args[@]}" "$dataset" --output "$cand" --gpu-fraction 0.0 >/dev/null
        ./test_correctness "$ref" "$cand"
        OMP_NUM_THREADS=2 mpirun -np 2 ./hybrid "${size_args[@]}" "$dataset" --output "$cand" --gpu-fraction 1.0 >/dev/null
        ./test_correctness "$ref" "$cand"
    fi
}

echo "Unit tests"
run_ok "csv_reader" ./test_csv_reader
run_ok "sequential_unit" ./test_sequential

echo "Default argument smoke tests"
run_ok "sequential_default" ./sequential
run_ok "omp_default" env OMP_NUM_THREADS=4 ./omp
run_ok "mpi_default" mpirun -np 4 ./mpi
if [[ -x ./cuda ]]; then
    run_ok "cuda_default" ./cuda
fi
if [[ -x ./hybrid ]]; then
    run_ok "hybrid_default" env OMP_NUM_THREADS=2 mpirun -np 4 ./hybrid
fi

DATASETS=(
    "datasets/cairo_weather.csv"
    "datasets/newyork_weather.csv"
    "datasets/open-meteo-30.05N31.30E28m.csv"
)
SIZES=(3 8 100 1000 10000 100000)

for dataset in "${DATASETS[@]}"; do
    base="$(basename "$dataset" .csv)"
    for n in "${SIZES[@]}"; do
        run_ok "${base}_N${n}" compare_case "${base}_N${n}" "$n" "$dataset"
    done
    run_ok "${base}_full" compare_case "${base}_full" "" "$dataset"
done

echo "OpenMP thread sweep"
for threads in 1 2 4 8; do
    ./sequential 10000 datasets/cairo_weather.csv --output results/ref_omp_threads.txt >/dev/null
    OMP_NUM_THREADS=$threads ./omp 10000 datasets/cairo_weather.csv --output results/cand_omp_threads.txt >/dev/null
    run_ok "omp_threads_${threads}" ./test_correctness results/ref_omp_threads.txt results/cand_omp_threads.txt
done

if [[ -x ./cuda ]]; then
    echo "CUDA block-size sweep"
    ./sequential 10000 datasets/cairo_weather.csv --output results/ref_cuda_block.txt >/dev/null
    for block in 64 128 256 512; do
        ./cuda 10000 datasets/cairo_weather.csv --block-size "$block" --output results/cand_cuda_block.txt >/dev/null
        run_ok "cuda_block_${block}" ./test_correctness results/ref_cuda_block.txt results/cand_cuda_block.txt
    done
fi

echo
echo "Validation summary: ${pass} passed, ${fail} failed"
if [[ "$fail" -ne 0 ]]; then
    exit 1
fi
