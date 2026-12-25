#!/usr/bin/env bash
# Automated experiment campaign for Sequential, MPI, OpenMP, CUDA, and Hybrid.
# Individual configuration failures are recorded and the campaign continues.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

REPEATS="${EXPERIMENT_REPEATS:-3}"
TIMEOUT_SEC="${EXPERIMENT_TIMEOUT:-180}"
DATASETS_STR="${EXPERIMENT_DATASETS:-datasets/cairo_weather.csv datasets/newyork_weather.csv}"
SIZES_STR="${EXPERIMENT_SIZES:-1000 1000000 100000000}"
CSV_LIMIT=2000000
RANDOM_SEED="${EXPERIMENT_RANDOM_SEED:-42}"
export HPC_RANDOM_SEED="$RANDOM_SEED"
MPI_PROCS_STR="${EXPERIMENT_MPI_PROCS:-1 2 4 8}"
OMP_THREADS_STR="${EXPERIMENT_OMP_THREADS:-1 2 4 8}"
CUDA_BLOCKS_STR="${EXPERIMENT_CUDA_BLOCKS:-64 128 256 512}"
GPU_FRACTIONS_STR="${EXPERIMENT_GPU_FRACTIONS:-0.00 0.25 0.50 0.75 1.00}"
HYBRID_MPI="${EXPERIMENT_HYBRID_MPI:-4}"
HYBRID_THREADS="${EXPERIMENT_HYBRID_THREADS:-4}"
HYBRID_BLOCK="${EXPERIMENT_HYBRID_BLOCK:-256}"
HYBRID_FRACTION="${EXPERIMENT_HYBRID_FRACTION:-0.50}"

# Word-split the override strings into arrays.
# shellcheck disable=SC2206
DATASETS=($DATASETS_STR)
# shellcheck disable=SC2206
SIZES=($SIZES_STR)
# shellcheck disable=SC2206
MPI_PROCS=($MPI_PROCS_STR)
# shellcheck disable=SC2206
OMP_THREADS=($OMP_THREADS_STR)
# shellcheck disable=SC2206
CUDA_BLOCKS=($CUDA_BLOCKS_STR)
# shellcheck disable=SC2206
GPU_FRACTIONS=($GPU_FRACTIONS_STR)

STAMP="$(date +%Y%m%d_%H%M%S)"
CAMPAIGN_DIR="results/experiment_${STAMP}"
LOG_DIR="${CAMPAIGN_DIR}/logs"
RESULTS_CSV="${CAMPAIGN_DIR}/benchmark_results.csv"
SUMMARY_CSV="${CAMPAIGN_DIR}/summary.csv"
CONFIG_FILE="${CAMPAIGN_DIR}/configuration.txt"
UTILS="scripts/experiment_utils.py"

mkdir -p "$LOG_DIR" build

declare -A CLEANED_COUNT=()

HAVE_MPI=0
HAVE_CUDA=0
HAVE_HYBRID=0
MPI_REASON=""
CUDA_REASON=""
HYBRID_REASON=""
MPIRUN=(mpirun)

ok_count=0
fail_count=0
skip_count=0
run_index=0
total_runs=0

timestamp_now() {
    date +%Y-%m-%dT%H:%M:%S%z
}

log_msg() {
    printf '%s\n' "$*"
}

append_config() {
    printf '%s\n' "$*" >> "$CONFIG_FILE"
}

have_cmd() {
    command -v "$1" >/dev/null 2>&1
}

dataset_name() {
    local path="$1"
    local base
    if [[ "$path" == "synthetic" ]]; then
        printf 'synthetic'
        return
    fi
    base="$(basename "$path")"
    printf '%s' "${base%.csv}"
}

is_synthetic_size() {
    local size="$1"
    [[ "$size" != "full" && "$size" -gt "$CSV_LIMIT" ]]
}

size_args() {
    local size="$1"
    local dataset="$2"
    local available="${CLEANED_COUNT[$dataset]:-}"

    if [[ "$size" == "full" ]]; then
        return
    fi
    if is_synthetic_size "$size"; then
        printf '%s' "$size"
        return
    fi
    if [[ -n "$available" && "$size" -gt "$available" ]]; then
        printf '%s' "$available"
        return
    fi
    printf '%s' "$size"
}

command_dataset_path() {
    local dataset="$1"
    if [[ "$dataset" == "synthetic" ]]; then
        printf '%s' "datasets/cairo_weather.csv"
        return
    fi
    printf '%s' "$dataset"
}

largest_configured_size() {
    local size
    local largest=""
    for size in "${SIZES[@]}"; do
        if [[ "$size" == "full" ]]; then
            printf 'full'
            return
        fi
        if [[ -z "$largest" || "$size" -gt "$largest" ]]; then
            largest="$size"
        fi
    done
    printf '%s' "$largest"
}

measure_dataset_sizes() {
    local dataset
    local count
    for dataset in "${DATASETS[@]}"; do
        if [[ -f "$dataset" && -x build/sequential ]]; then
            count="$(build/sequential "$dataset" 2>/dev/null | awk '/^Number of elements:/ { print $4; exit }')"
            if [[ -n "$count" ]]; then
                CLEANED_COUNT["$dataset"]="$count"
            fi
        fi
    done
}

safe_token() {
    printf '%s' "$1" | tr '/: .' '____'
}

build_implementations() {
    log_msg "Building implementations..."
    local built=0

    if make sequential; then
        built=$((built + 1))
    else
        log_msg "ERROR: failed to build sequential"
    fi

    if have_cmd mpicc && make mpi; then
        built=$((built + 1))
    else
        log_msg "WARNING: MPI build skipped or failed (mpicc=$(have_cmd mpicc && echo yes || echo no))"
    fi

    if make omp; then
        built=$((built + 1))
    else
        log_msg "ERROR: failed to build omp"
    fi

    if have_cmd nvcc && make cuda; then
        built=$((built + 1))
    else
        log_msg "WARNING: CUDA build skipped or failed (nvcc=$(have_cmd nvcc && echo yes || echo no))"
    fi

    if have_cmd nvcc && have_cmd mpicc && make hybrid; then
        built=$((built + 1))
    else
        log_msg "WARNING: Hybrid build skipped or failed"
    fi

    make sysinfo >/dev/null 2>&1 || true
    if have_cmd nvcc; then
        make sysinfo_gpu >/dev/null 2>&1 || true
    fi

    if [[ ! -x build/sequential || ! -x build/omp ]]; then
        log_msg "ERROR: required host binaries are missing after the build."
        exit 1
    fi

    log_msg "Build finished (${built} implementation targets succeeded)."
}

probe_mpi() {
    if ! have_cmd mpirun; then
        MPI_REASON="mpirun was not found on PATH"
        return
    fi
    if [[ ! -x build/mpi ]]; then
        MPI_REASON="MPI executable build/mpi is missing"
        return
    fi
    if mpirun --oversubscribe -np 1 /bin/true >/dev/null 2>&1; then
        MPIRUN=(mpirun --oversubscribe)
    else
        MPIRUN=(mpirun)
    fi
    if "${MPIRUN[@]}" -np 1 build/mpi 3 datasets/cairo_weather.csv >/dev/null 2>&1; then
        HAVE_MPI=1
        MPI_REASON="available"
    else
        MPI_REASON="mpirun is present but a probe MPI execution failed"
    fi
}

probe_cuda() {
    if ! have_cmd nvidia-smi; then
        CUDA_REASON="nvidia-smi was not found on PATH"
        return
    fi
    if ! nvidia-smi -L >/dev/null 2>&1; then
        CUDA_REASON="NVIDIA driver is not available (nvidia-smi failed)"
        return
    fi
    if [[ ! -x build/cuda ]]; then
        CUDA_REASON="CUDA executable build/cuda is missing"
        return
    fi
    if build/cuda 3 datasets/cairo_weather.csv >/dev/null 2>&1; then
        HAVE_CUDA=1
        CUDA_REASON="available"
    else
        CUDA_REASON="CUDA binary exists but a probe GPU execution failed"
    fi
}

probe_hybrid() {
    if [[ "$HAVE_MPI" -ne 1 ]]; then
        HYBRID_REASON="MPI is unavailable: ${MPI_REASON}"
        return
    fi
    if [[ "$HAVE_CUDA" -ne 1 ]]; then
        HYBRID_REASON="CUDA is unavailable: ${CUDA_REASON}"
        return
    fi
    if [[ ! -x build/hybrid ]]; then
        HYBRID_REASON="Hybrid executable build/hybrid is missing"
        return
    fi
    if OMP_NUM_THREADS=2 "${MPIRUN[@]}" -np 2 build/hybrid 3 datasets/cairo_weather.csv >/dev/null 2>&1; then
        HAVE_HYBRID=1
        HYBRID_REASON="available"
    else
        HYBRID_REASON="Hybrid binary exists but a probe execution failed"
    fi
}

hybrid_largest_default_covered() {
    local largest
    local frac
    largest="$(largest_configured_size)"
    [[ -n "$largest" ]] || return 1
    for frac in "${GPU_FRACTIONS[@]}"; do
        if [[ "$frac" == "$HYBRID_FRACTION" ]]; then
            return 0
        fi
    done
    return 1
}

count_csv_sizes() {
    local size
    local count=0
    for size in "${SIZES[@]}"; do
        if ! is_synthetic_size "$size"; then
            count=$((count + 1))
        fi
    done
    printf '%s' "$count"
}

count_synthetic_sizes() {
    local size
    local count=0
    for size in "${SIZES[@]}"; do
        if is_synthetic_size "$size"; then
            count=$((count + 1))
        fi
    done
    printf '%s' "$count"
}

count_total_runs() {
    local n_ds=${#DATASETS[@]}
    local n_csv
    local n_syn
    local n_sz
    local n_mpi=${#MPI_PROCS[@]}
    local n_omp=${#OMP_THREADS[@]}
    local n_blk=${#CUDA_BLOCKS[@]}
    local n_frac=${#GPU_FRACTIONS[@]}
    local seq mpi omp cuda hybrid extra_mpi extra_omp extra_blk hybrid_extra=0
    local largest sweep_ds

    n_csv="$(count_csv_sizes)"
    n_syn="$(count_synthetic_sizes)"
    n_sz=$((n_ds * n_csv + n_syn))
    seq=$((n_sz * REPEATS))
    mpi=$((n_sz * n_mpi * REPEATS))
    omp=$((n_sz * n_omp * REPEATS))
    cuda=$((n_sz * n_blk * REPEATS))
    hybrid=$((n_sz * n_frac * REPEATS))
    extra_mpi=$n_mpi
    extra_omp=$n_omp
    extra_blk=$n_blk
    if [[ "${#SIZES[@]}" -gt 0 ]]; then
        if hybrid_largest_default_covered; then
            extra_mpi=$((n_mpi - 1))
            extra_omp=$((n_omp - 1))
            extra_blk=$((n_blk - 1))
        fi
        largest="$(largest_configured_size)"
        if is_synthetic_size "$largest"; then
            sweep_ds=1
        else
            sweep_ds=$n_ds
        fi
        hybrid_extra=$((sweep_ds * (extra_mpi + extra_omp + extra_blk) * REPEATS))
    fi
    total_runs=$((seq + mpi + omp + cuda + hybrid + hybrid_extra))
}

write_configuration() {
    {
        echo "Temperature Monitoring experiment campaign"
        echo "Started: $(timestamp_now)"
        echo "Campaign directory: ${CAMPAIGN_DIR}"
        echo "Hostname: $(hostname 2>/dev/null || echo unknown)"
        echo "Working directory: ${ROOT}"
        echo
        echo "Repeats: ${REPEATS}"
        echo "Timeout seconds: ${TIMEOUT_SEC}"
        echo "Datasets: ${DATASETS[*]}"
        echo "Sizes: ${SIZES[*]}"
        echo "CSV limit: N <= ${CSV_LIMIT} reads the selected CSV dataset."
        echo "Synthetic sizes: N > ${CSV_LIMIT} generate temperatures in [15, 35] C."
        echo "Synthetic random seed: ${HPC_RANDOM_SEED}"
        echo "If a CSV-path N exceeds a cleaned dataset, the run uses every available observation."
        local dataset
        for dataset in "${DATASETS[@]}"; do
            echo "Cleaned length $(dataset_name "$dataset"): ${CLEANED_COUNT[$dataset]:-unknown}"
        done
        echo "MPI process counts: ${MPI_PROCS[*]}"
        echo "OpenMP thread counts: ${OMP_THREADS[*]}"
        echo "CUDA block sizes: ${CUDA_BLOCKS[*]}"
        echo "Hybrid GPU fractions: ${GPU_FRACTIONS[*]}"
        echo "Hybrid default MPI processes: ${HYBRID_MPI}"
        echo "Hybrid default OpenMP threads: ${HYBRID_THREADS}"
        echo "Hybrid default CUDA block size: ${HYBRID_BLOCK}"
        echo "Hybrid MPI/OpenMP/CUDA-block sweeps: largest configured size ($(largest_configured_size))"
        echo
        echo "MPI status: ${MPI_REASON}"
        echo "CUDA status: ${CUDA_REASON}"
        echo "Hybrid status: ${HYBRID_REASON}"
        echo "mpirun command: ${MPIRUN[*]}"
        echo
        echo "Software:"
        echo "  gcc: $(gcc --version 2>/dev/null | head -n 1 || echo unavailable)"
        echo "  mpicc: $(mpicc --version 2>/dev/null | head -n 1 || echo unavailable)"
        echo "  mpirun: $(mpirun --version 2>/dev/null | head -n 1 || echo unavailable)"
        echo "  nvcc: $(nvcc --version 2>/dev/null | tail -n 1 || echo unavailable)"
        echo "  python3: $(python3 --version 2>/dev/null || echo unavailable)"
        echo
        echo "Hardware:"
        echo "  CPU cores: $(nproc 2>/dev/null || echo unknown)"
        if [[ -r /proc/cpuinfo ]]; then
            echo "  CPU model: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
        fi
        if have_cmd nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
            nvidia-smi -L | sed 's/^/  /'
        else
            echo "  GPU: unavailable"
        fi
        echo
        echo "Executables:"
        ls -l build/sequential build/mpi build/omp build/cuda build/hybrid 2>/dev/null | sed 's/^/  /' || true
        echo
        echo "Host system info:"
        if [[ -x ./sysinfo ]]; then
            ./sysinfo | sed 's/^/  /'
        fi
        echo
        echo "GPU system info:"
        if [[ -x ./sysinfo_gpu && "$HAVE_CUDA" -eq 1 ]]; then
            ./sysinfo_gpu | sed 's/^/  /'
        else
            echo "  skipped"
        fi
    } > "$CONFIG_FILE"
}

record_result() {
    python3 "$UTILS" record-run \
        --csv "$RESULTS_CSV" \
        --log "$1" \
        --log-file "$2" \
        --implementation "$3" \
        --dataset "$4" \
        --dataset-name "$5" \
        --n-requested "$6" \
        --mpi-processes "$7" \
        --omp-threads "$8" \
        --cuda-block-size "$9" \
        --gpu-fraction "${10}" \
        --repeat "${11}" \
        --exit-code "${12}" \
        --wall-clock-seconds "${13}" \
        --command "${14}" \
        --status "${15}" \
        --error-message "${16}"
}

run_one() {
    local impl="$1"
    local dataset="$2"
    local size="$3"
    local mpi_procs="$4"
    local omp_threads="$5"
    local block_size="$6"
    local gpu_fraction="$7"
    local repeat="$8"
    local availability="$9"
    local unavailable_reason="${10}"

    run_index=$((run_index + 1))

    local ds_name
    ds_name="$(dataset_name "$dataset")"
    local log_name
    log_name="$(printf '%s_%s_N%s_np%s_t%s_b%s_g%s_r%s.log' \
        "$impl" "$ds_name" "$size" "${mpi_procs:-na}" "${omp_threads:-na}" \
        "${block_size:-na}" "$(safe_token "${gpu_fraction:-na}")" "$repeat")"
    local log_path="${LOG_DIR}/${log_name}"
    local rel_log="logs/${log_name}"

    local -a cmd=()
    local n_arg
    local dataset_path
    n_arg="$(size_args "$size" "$dataset")"
    dataset_path="$(command_dataset_path "$dataset")"

    case "$impl" in
        sequential)
            cmd=(build/sequential)
            [[ -n "$n_arg" ]] && cmd+=("$n_arg")
            cmd+=("$dataset_path")
            ;;
        omp)
            cmd=(build/omp)
            [[ -n "$n_arg" ]] && cmd+=("$n_arg")
            cmd+=("$dataset_path")
            ;;
        mpi)
            cmd=("${MPIRUN[@]}" -np "$mpi_procs" build/mpi)
            [[ -n "$n_arg" ]] && cmd+=("$n_arg")
            cmd+=("$dataset_path")
            ;;
        cuda)
            cmd=(build/cuda)
            [[ -n "$n_arg" ]] && cmd+=("$n_arg")
            cmd+=("$dataset_path" --block-size "$block_size")
            ;;
        hybrid)
            cmd=("${MPIRUN[@]}" -np "$mpi_procs" build/hybrid)
            [[ -n "$n_arg" ]] && cmd+=("$n_arg")
            cmd+=("$dataset_path" --block-size "$block_size" --gpu-fraction "$gpu_fraction")
            ;;
        *)
            log_msg "Unknown implementation: $impl"
            return
            ;;
    esac

    local command_str="${cmd[*]}"
    if [[ "$impl" == "omp" || "$impl" == "hybrid" ]]; then
        command_str="OMP_NUM_THREADS=${omp_threads} OMP_DYNAMIC=FALSE ${command_str}"
    fi

    printf '[%d/%d] %s dataset=%s N=%s np=%s threads=%s block=%s gpu=%s repeat=%s\n' \
        "$run_index" "$total_runs" "$impl" "$ds_name" "$size" \
        "${mpi_procs:-na}" "${omp_threads:-na}" "${block_size:-na}" \
        "${gpu_fraction:-na}" "$repeat"

    if [[ "$availability" != "ok" ]]; then
        {
            echo "SKIPPED: ${unavailable_reason}"
            echo "Command: ${command_str}"
        } > "$log_path"
        record_result "$log_path" "$rel_log" "$impl" "$dataset" "$ds_name" "$size" \
            "$mpi_procs" "$omp_threads" "$block_size" "$gpu_fraction" "$repeat" \
            "0" "" "$command_str" "skipped" "$unavailable_reason"
        skip_count=$((skip_count + 1))
        return
    fi

    if ! is_synthetic_size "$size" && [[ ! -f "$dataset" ]]; then
        {
            echo "ERROR: dataset not found: ${dataset}"
            echo "Command: ${command_str}"
        } > "$log_path"
        record_result "$log_path" "$rel_log" "$impl" "$dataset" "$ds_name" "$size" \
            "$mpi_procs" "$omp_threads" "$block_size" "$gpu_fraction" "$repeat" \
            "1" "" "$command_str" "failed" "Dataset not found: ${dataset}"
        fail_count=$((fail_count + 1))
        return
    fi

    local start_ns end_ns wall rc
    start_ns="$(date +%s%N)"
    if [[ "$impl" == "omp" || "$impl" == "hybrid" ]]; then
        OMP_NUM_THREADS="$omp_threads" OMP_DYNAMIC=FALSE timeout "$TIMEOUT_SEC" "${cmd[@]}" >"$log_path" 2>&1
        rc=$?
    else
        timeout "$TIMEOUT_SEC" "${cmd[@]}" >"$log_path" 2>&1
        rc=$?
    fi
    end_ns="$(date +%s%N)"
    wall="$(awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.6f", (e - s) / 1000000000 }')"

    if [[ "$rc" -eq 124 ]]; then
        printf '\nERROR: timed out after %s seconds\n' "$TIMEOUT_SEC" >> "$log_path"
    fi
    if ! is_synthetic_size "$size" && [[ "$size" != "full" && -n "${CLEANED_COUNT[$dataset]:-}" && "$size" -gt "${CLEANED_COUNT[$dataset]}" ]]; then
        {
            printf 'NOTE: requested N=%s exceeds cleaned dataset length %s; ran with N=%s.\n' \
                "$size" "${CLEANED_COUNT[$dataset]}" "$n_arg"
            cat "$log_path"
        } > "${log_path}.tmp"
        mv "${log_path}.tmp" "$log_path"
    fi
    if is_synthetic_size "$size"; then
        {
            printf 'NOTE: requested N=%s exceeds %s; generated synthetic temperatures with seed %s.\n' \
                "$size" "$CSV_LIMIT" "$HPC_RANDOM_SEED"
            cat "$log_path"
        } > "${log_path}.tmp"
        mv "${log_path}.tmp" "$log_path"
    fi

    local status="ok"
    local error_message=""
    if [[ "$rc" -ne 0 ]]; then
        status="failed"
        error_message="Command failed with exit code ${rc}"
    fi

    record_result "$log_path" "$rel_log" "$impl" "$dataset" "$ds_name" "$size" \
        "$mpi_procs" "$omp_threads" "$block_size" "$gpu_fraction" "$repeat" \
        "$rc" "$wall" "$command_str" "$status" "$error_message"

    local recorded_status
    recorded_status="$(python3 - "$RESULTS_CSV" <<'PY'
import csv, sys
path = sys.argv[1]
with open(path, newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
print(rows[-1]["status"] if rows else "failed")
PY
)"
    case "$recorded_status" in
        ok) ok_count=$((ok_count + 1)) ;;
        skipped) skip_count=$((skip_count + 1)) ;;
        *) fail_count=$((fail_count + 1)) ;;
    esac
}

availability_for() {
    local impl="$1"
    case "$impl" in
        sequential|omp)
            if [[ -x "build/${impl}" ]]; then
                printf 'ok'
            else
                printf 'missing'
            fi
            ;;
        mpi)
            if [[ "$HAVE_MPI" -eq 1 ]]; then
                printf 'ok'
            else
                printf 'missing'
            fi
            ;;
        cuda)
            if [[ "$HAVE_CUDA" -eq 1 ]]; then
                printf 'ok'
            else
                printf 'missing'
            fi
            ;;
        hybrid)
            if [[ "$HAVE_HYBRID" -eq 1 ]]; then
                printf 'ok'
            else
                printf 'missing'
            fi
            ;;
    esac
}

reason_for() {
    local impl="$1"
    case "$impl" in
        sequential) printf 'Sequential executable build/sequential is missing' ;;
        omp) printf 'OpenMP executable build/omp is missing' ;;
        mpi) printf '%s' "$MPI_REASON" ;;
        cuda) printf '%s' "$CUDA_REASON" ;;
        hybrid) printf '%s' "$HYBRID_REASON" ;;
    esac
}

for_each_dataset_size() {
    local callback="$1"
    shift
    local dataset size

    for dataset in "${DATASETS[@]}"; do
        for size in "${SIZES[@]}"; do
            if is_synthetic_size "$size"; then
                continue
            fi
            "$callback" "$dataset" "$size" "$@"
        done
    done
    for size in "${SIZES[@]}"; do
        if is_synthetic_size "$size"; then
            "$callback" "synthetic" "$size" "$@"
        fi
    done
}

run_sequential_size() {
    local dataset="$1"
    local size="$2"
    local avail="$3"
    local reason="$4"
    local repeat
    for repeat in $(seq 1 "$REPEATS"); do
        run_one sequential "$dataset" "$size" "" "" "" "" "$repeat" "$avail" "$reason"
    done
}

run_omp_size() {
    local dataset="$1"
    local size="$2"
    local avail="$3"
    local reason="$4"
    local threads repeat
    for threads in "${OMP_THREADS[@]}"; do
        for repeat in $(seq 1 "$REPEATS"); do
            run_one omp "$dataset" "$size" "" "$threads" "" "" "$repeat" "$avail" "$reason"
        done
    done
}

run_mpi_size() {
    local dataset="$1"
    local size="$2"
    local avail="$3"
    local reason="$4"
    local procs repeat
    for procs in "${MPI_PROCS[@]}"; do
        for repeat in $(seq 1 "$REPEATS"); do
            run_one mpi "$dataset" "$size" "$procs" "" "" "" "$repeat" "$avail" "$reason"
        done
    done
}

run_cuda_size() {
    local dataset="$1"
    local size="$2"
    local avail="$3"
    local reason="$4"
    local block repeat
    for block in "${CUDA_BLOCKS[@]}"; do
        for repeat in $(seq 1 "$REPEATS"); do
            run_one cuda "$dataset" "$size" "" "" "$block" "" "$repeat" "$avail" "$reason"
        done
    done
}

run_hybrid_size() {
    local dataset="$1"
    local size="$2"
    local avail="$3"
    local reason="$4"
    local fraction repeat
    for fraction in "${GPU_FRACTIONS[@]}"; do
        for repeat in $(seq 1 "$REPEATS"); do
            run_one hybrid "$dataset" "$size" "$HYBRID_MPI" "$HYBRID_THREADS" \
                "$HYBRID_BLOCK" "$fraction" "$repeat" "$avail" "$reason"
        done
    done
}

run_campaign() {
    local avail reason
    local skip_default=0
    local sweep_size
    local -a sweep_datasets=()
    local dataset procs threads block repeat

    avail="$(availability_for sequential)"
    reason="$(reason_for sequential)"
    for_each_dataset_size run_sequential_size "$avail" "$reason"

    avail="$(availability_for omp)"
    reason="$(reason_for omp)"
    for_each_dataset_size run_omp_size "$avail" "$reason"

    avail="$(availability_for mpi)"
    reason="$(reason_for mpi)"
    for_each_dataset_size run_mpi_size "$avail" "$reason"

    avail="$(availability_for cuda)"
    reason="$(reason_for cuda)"
    for_each_dataset_size run_cuda_size "$avail" "$reason"

    avail="$(availability_for hybrid)"
    reason="$(reason_for hybrid)"
    for_each_dataset_size run_hybrid_size "$avail" "$reason"

    # Additional hybrid sweeps on the largest configured size.
    sweep_size="$(largest_configured_size)"
    if [[ -z "$sweep_size" ]]; then
        return
    fi
    if hybrid_largest_default_covered; then
        skip_default=1
    fi
    if is_synthetic_size "$sweep_size"; then
        sweep_datasets=("synthetic")
    else
        sweep_datasets=("${DATASETS[@]}")
    fi
    for dataset in "${sweep_datasets[@]}"; do
        for procs in "${MPI_PROCS[@]}"; do
            if [[ "$skip_default" -eq 1 && "$procs" == "$HYBRID_MPI" ]]; then
                continue
            fi
            for repeat in $(seq 1 "$REPEATS"); do
                run_one hybrid "$dataset" "$sweep_size" "$procs" "$HYBRID_THREADS" \
                    "$HYBRID_BLOCK" "$HYBRID_FRACTION" "$repeat" "$avail" "$reason"
            done
        done
        for threads in "${OMP_THREADS[@]}"; do
            if [[ "$skip_default" -eq 1 && "$threads" == "$HYBRID_THREADS" ]]; then
                continue
            fi
            for repeat in $(seq 1 "$REPEATS"); do
                run_one hybrid "$dataset" "$sweep_size" "$HYBRID_MPI" "$threads" \
                    "$HYBRID_BLOCK" "$HYBRID_FRACTION" "$repeat" "$avail" "$reason"
            done
        done
        for block in "${CUDA_BLOCKS[@]}"; do
            if [[ "$skip_default" -eq 1 && "$block" == "$HYBRID_BLOCK" ]]; then
                continue
            fi
            for repeat in $(seq 1 "$REPEATS"); do
                run_one hybrid "$dataset" "$sweep_size" "$HYBRID_MPI" "$HYBRID_THREADS" \
                    "$block" "$HYBRID_FRACTION" "$repeat" "$avail" "$reason"
            done
        done
    done
}

if ! have_cmd python3; then
    echo "ERROR: python3 is required to record benchmark CSV results."
    exit 1
fi

if ! have_cmd timeout; then
    echo "ERROR: timeout is required to bound experiment runtimes."
    exit 1
fi

log_msg "Campaign directory: ${CAMPAIGN_DIR}"
build_implementations
probe_mpi
probe_cuda
probe_hybrid
measure_dataset_sizes
count_total_runs
write_configuration

log_msg "MPI: ${MPI_REASON}"
log_msg "CUDA: ${CUDA_REASON}"
log_msg "Hybrid: ${HYBRID_REASON}"
log_msg "Scheduled runs: ${total_runs}"

python3 - "$RESULTS_CSV" <<'PY'
import csv, sys
from pathlib import Path
fields = [
    "implementation","dataset","dataset_name","n_requested","n_elements",
    "mpi_processes","omp_threads","cuda_block_size","gpu_fraction","repeat",
    "status","exit_code","error_message","wall_clock_seconds",
    "load_ms","allocation_ms","processing_ms","communication_ms","omp_ms",
    "h2d_ms","kernel_ms","d2h_ms","total_ms","command","log_file",
]
path = Path(sys.argv[1])
with path.open("w", newline="", encoding="utf-8") as handle:
    csv.DictWriter(handle, fieldnames=fields).writeheader()
PY

campaign_start="$(date +%s)"
run_campaign
campaign_end="$(date +%s)"

python3 "$UTILS" summarize --results-csv "$RESULTS_CSV" --summary-csv "$SUMMARY_CSV"

{
    echo
    echo "Finished: $(timestamp_now)"
    echo "Elapsed seconds: $((campaign_end - campaign_start))"
    echo "Scheduled runs: ${total_runs}"
    echo "Successful runs: ${ok_count}"
    echo "Failed runs: ${fail_count}"
    echo "Skipped runs: ${skip_count}"
    echo "Results CSV: ${RESULTS_CSV}"
    echo "Summary CSV: ${SUMMARY_CSV}"
} >> "$CONFIG_FILE"

log_msg
log_msg "Campaign complete."
log_msg "  Directory: ${CAMPAIGN_DIR}"
log_msg "  Successful: ${ok_count}"
log_msg "  Failed: ${fail_count}"
log_msg "  Skipped: ${skip_count}"
log_msg "  Results: ${RESULTS_CSV}"
log_msg "  Summary: ${SUMMARY_CSV}"

if [[ "$ok_count" -eq 0 ]]; then
    exit 1
fi
exit 0
