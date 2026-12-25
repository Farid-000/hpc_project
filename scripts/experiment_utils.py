#!/usr/bin/env python3
"""Parse experiment logs and write CSV benchmark summaries."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Optional


RESULT_FIELDS = [
    "implementation",
    "dataset",
    "dataset_name",
    "n_requested",
    "n_elements",
    "mpi_processes",
    "omp_threads",
    "cuda_block_size",
    "gpu_fraction",
    "repeat",
    "status",
    "exit_code",
    "error_message",
    "wall_clock_seconds",
    "load_ms",
    "allocation_ms",
    "processing_ms",
    "communication_ms",
    "omp_ms",
    "h2d_ms",
    "kernel_ms",
    "d2h_ms",
    "total_ms",
    "command",
    "log_file",
]

SUMMARY_GROUP_FIELDS = [
    "implementation",
    "dataset",
    "dataset_name",
    "n_requested",
    "mpi_processes",
    "omp_threads",
    "cuda_block_size",
    "gpu_fraction",
]

METRIC_FIELDS = [
    "load_ms",
    "allocation_ms",
    "processing_ms",
    "communication_ms",
    "omp_ms",
    "h2d_ms",
    "kernel_ms",
    "d2h_ms",
    "total_ms",
]

METRIC_PATTERNS = {
    "n_elements": re.compile(r"^Number of elements:\s+(\d+)\s*$", re.MULTILINE),
    "load_ms": re.compile(r"^Dataset Load Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "allocation_ms": re.compile(r"^Allocation Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "processing_ms": re.compile(r"^Processing Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "communication_ms": re.compile(r"^Communication Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "omp_ms": re.compile(r"^OpenMP CPU Processing Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "h2d_ms": re.compile(r"^Host-to-Device Transfer Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "kernel_ms": re.compile(r"^CUDA Kernel Execution Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "d2h_ms": re.compile(r"^Device-to-Host Transfer Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
    "total_ms": re.compile(r"^Total Execution Time:\s+([0-9.]+)\s+ms\s*$", re.MULTILINE),
}


def parse_log(text: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.search(text)
        if match:
            parsed[key] = match.group(1)
    return parsed


def extract_error(text: str, exit_code: int) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    interesting = [
        line
        for line in lines
        if line.lower().startswith("error")
        or "failed" in line.lower()
        or "cuda" in line.lower()
        or "mpi" in line.lower()
        or "cannot" in line.lower()
        or "timeout" in line.lower()
    ]
    if interesting:
        return interesting[-1][:500]
    if lines:
        return lines[-1][:500]
    if exit_code == 124:
        return "Timed out"
    return f"Exit code {exit_code}"


def to_float(value: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def median(values: List[float]) -> float:
    return float(statistics.median(values))


def mean(values: List[float]) -> float:
    return float(statistics.fmean(values))


def format_number(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def ensure_csv_header(path: Path, fields: Iterable[str]) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()


def record_run(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    log_path = Path(args.log)
    ensure_csv_header(csv_path, RESULT_FIELDS)

    log_text = ""
    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")

    parsed = parse_log(log_text)
    status = args.status
    error_message = args.error_message or ""
    exit_code = int(args.exit_code)

    if status == "ok":
        if exit_code != 0:
            status = "failed"
            error_message = error_message or extract_error(log_text, exit_code)
        elif "processing_ms" not in parsed or "total_ms" not in parsed:
            status = "failed"
            error_message = error_message or "Benchmark metrics were not found in the execution log."
    elif not error_message:
        error_message = extract_error(log_text, exit_code)

    row = {
        "implementation": args.implementation,
        "dataset": args.dataset,
        "dataset_name": args.dataset_name,
        "n_requested": args.n_requested,
        "n_elements": parsed.get("n_elements", ""),
        "mpi_processes": args.mpi_processes,
        "omp_threads": args.omp_threads,
        "cuda_block_size": args.cuda_block_size,
        "gpu_fraction": args.gpu_fraction,
        "repeat": args.repeat,
        "status": status,
        "exit_code": str(exit_code),
        "error_message": error_message,
        "wall_clock_seconds": args.wall_clock_seconds,
        "command": args.command,
        "log_file": args.log_file,
    }
    for metric in METRIC_FIELDS:
        row[metric] = parsed.get(metric, "")

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writerow(row)
    return 0


def load_rows(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(args: argparse.Namespace) -> int:
    rows = load_rows(Path(args.results_csv))
    groups: Dict[tuple, List[Dict[str, str]]] = {}
    for row in rows:
        key = tuple(row.get(field, "") for field in SUMMARY_GROUP_FIELDS)
        groups.setdefault(key, []).append(row)

    summary_fields = SUMMARY_GROUP_FIELDS + [
        "n_elements",
        "repeats",
        "successful_runs",
        "failed_runs",
        "skipped_runs",
        "status",
    ]
    for metric in METRIC_FIELDS:
        summary_fields.append(f"avg_{metric}")
        summary_fields.append(f"median_{metric}")

    output = Path(args.summary_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for key in sorted(groups):
            members = groups[key]
            summary = {field: value for field, value in zip(SUMMARY_GROUP_FIELDS, key)}
            successful = [row for row in members if row.get("status") == "ok"]
            failed = [row for row in members if row.get("status") == "failed"]
            skipped = [row for row in members if row.get("status") == "skipped"]
            n_elements = ""
            for row in successful:
                if row.get("n_elements"):
                    n_elements = row["n_elements"]
                    break
            summary["n_elements"] = n_elements
            summary["repeats"] = str(len(members))
            summary["successful_runs"] = str(len(successful))
            summary["failed_runs"] = str(len(failed))
            summary["skipped_runs"] = str(len(skipped))
            if successful and not failed and not skipped:
                summary["status"] = "ok"
            elif successful:
                summary["status"] = "partial"
            elif skipped and not failed:
                summary["status"] = "skipped"
            else:
                summary["status"] = "failed"

            for metric in METRIC_FIELDS:
                values = [
                    number
                    for number in (to_float(row.get(metric, "")) for row in successful)
                    if number is not None
                ]
                summary[f"avg_{metric}"] = format_number(mean(values) if values else None)
                summary[f"median_{metric}"] = format_number(median(values) if values else None)
            writer.writerow(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Experiment log parsing and CSV summaries")
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record-run", help="Parse one log and append a benchmark row")
    record.add_argument("--csv", required=True)
    record.add_argument("--log", required=True)
    record.add_argument("--log-file", required=True)
    record.add_argument("--implementation", required=True)
    record.add_argument("--dataset", required=True)
    record.add_argument("--dataset-name", required=True)
    record.add_argument("--n-requested", required=True)
    record.add_argument("--mpi-processes", default="")
    record.add_argument("--omp-threads", default="")
    record.add_argument("--cuda-block-size", default="")
    record.add_argument("--gpu-fraction", default="")
    record.add_argument("--repeat", required=True)
    record.add_argument("--exit-code", required=True)
    record.add_argument("--wall-clock-seconds", default="")
    record.add_argument("--command", default="")
    record.add_argument("--status", default="ok")
    record.add_argument("--error-message", default="")
    record.set_defaults(func=record_run)

    summary = sub.add_parser("summarize", help="Write average and median summary CSV")
    summary.add_argument("--results-csv", required=True)
    summary.add_argument("--summary-csv", required=True)
    summary.set_defaults(func=summarize)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
