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
run_ok "dataset_loader" ./test_dataset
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
)
SIZES=(3 8 100 1000 10000 100000)

for dataset in "${DATASETS[@]}"; do
    base="$(basename "$dataset" .csv)"
    for n in "${SIZES[@]}"; do
        run_ok "${base}_N${n}" compare_case "${base}_N${n}" "$n" "$dataset"
    done
    run_ok "${base}_full" compare_case "${base}_full" "" "$dataset"
done

echo "CSV threshold: N = 2000000 still reads the selected dataset"
run_ok "newyork_N2000000" compare_case "newyork_N2000000" "2000000" "datasets/newyork_weather.csv"
run_ok "cairo_N2000000_rejected" bash -c '! ./sequential 2000000 datasets/cairo_weather.csv >/dev/null 2>&1'

echo "Synthetic threshold: N = 2000001 generates one shared series"
run_ok "synthetic_N2000001_cairo_path" compare_case "synthetic_N2000001_cairo" "2000001" "datasets/cairo_weather.csv"
run_ok "synthetic_N2000001_newyork_path" compare_case "synthetic_N2000001_newyork" "2000001" "datasets/newyork_weather.csv"
run_ok "synthetic_ignores_missing_csv" ./sequential 2000001 datasets/missing_weather.csv --output results/ref_synthetic_missing.txt
run_ok "synthetic_same_as_cairo_path" ./test_correctness results/ref_synthetic_N2000001_cairo.txt results/ref_synthetic_missing.txt
run_ok "synthetic_same_as_newyork_path" ./test_correctness results/ref_synthetic_N2000001_cairo.txt results/ref_synthetic_N2000001_newyork.txt

./sequential 2000001 datasets/cairo_weather.csv --seed 42 --output results/ref_synthetic_seed42_a.txt >/dev/null
./sequential 2000001 datasets/newyork_weather.csv --seed 42 --output results/ref_synthetic_seed42_b.txt >/dev/null
run_ok "synthetic_seed_reproducible" ./test_correctness results/ref_synthetic_seed42_a.txt results/ref_synthetic_seed42_b.txt

./sequential 2000001 datasets/cairo_weather.csv --seed 7 --output results/ref_synthetic_seed7.txt >/dev/null
if ./test_correctness results/ref_synthetic_seed42_a.txt results/ref_synthetic_seed7.txt >/dev/null 2>&1; then
    echo "FAILED: synthetic_seed_changes_series"
    fail=$((fail + 1))
else
    echo "---- synthetic_seed_changes_series ----"
    pass=$((pass + 1))
fi

first_synth="$(awk 'NR==3 { print $2; exit }' results/ref_synthetic_N2000001_cairo.txt)"
run_ok "synthetic_first_temp_in_range" awk -v t="$first_synth" 'BEGIN { exit !(t >= 15 && t <= 35) }'
first_csv="$(awk 'NR==3 { print $2; exit }' results/ref_newyork_N2000000.txt)"
run_ok "csv_threshold_keeps_newyork_value" awk -v t="$first_csv" 'BEGIN { exit !(t+0 == -2.4) }'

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
