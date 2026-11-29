"""Measure the BP preview's audit, column selection and evaluation workflows."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, sleep


MODES = ("five-models", "tensorflow", "pytorch")
SAMPLE_SECONDS = .05


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_workflow(csv, target, case, mode):
    from diy_automl.bp_evaluation import evaluate_selection
    from diy_automl.bp_neural import evaluate_neural_selection
    from diy_automl.bp_preview import projection_features, run_projection, save_audit
    from diy_automl.validation import validate

    started = perf_counter()
    audit = save_audit(csv, case / "audit", target)
    audited = perf_counter()
    features = projection_features(audit.profile)
    selection = run_projection(audit, features)
    projected = perf_counter()
    if mode == "five-models":
        folder, result = evaluate_selection(selection, case / "evaluation")
    else:
        folder, result = evaluate_neural_selection(selection, case / "evaluation", mode)
    evaluated = perf_counter()
    manifest = validate(folder)
    save_json(case / "workflow.json", {
        "rows": audit.profile["scan"]["valid_rows"], "features": len(features),
        "input_sha256": audit.profile["input_sha256"],
        "audit_seconds": audited - started, "projection_seconds": projected - audited,
        "evaluation_seconds": evaluated - projected, "workflow_seconds": evaluated - started,
        "report": str((folder / "bp_report.xlsx").relative_to(case)),
        "dependencies": manifest["dependencies"], "package_version": manifest["version"],
        "model": result["model"], "test_rows": result["test_rows"], "correct": result["correct"],
        "macro_f1": result["f1"], "f1_95pct": [result["f1_lower"], result["f1_upper"]],
    })


def measure_case(python, csv, target, case, mode, psutil):
    case.mkdir()
    log = case / "console.log"
    invocation = [str(python), str(Path(__file__).resolve()), "--worker", "--csv", str(csv),
                  "--target=" + target, "--output", str(case), "--mode", mode]
    peak_parent = peak_children = peak_total = samples = 0
    started = perf_counter()
    with log.open("wb") as stream, subprocess.Popen(
        invocation, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONUTF8": "1"},
    ) as process:
        root = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                parent_rss = root.memory_info().rss
                children = root.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            child_rss = 0
            for child in children:
                try:
                    child_rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            peak_parent = max(peak_parent, parent_rss)
            peak_children = max(peak_children, child_rss)
            peak_total = max(peak_total, parent_rss + child_rss)
            samples += 1
            sleep(SAMPLE_SECONDS)
        code = process.wait()
    elapsed = perf_counter() - started
    if code:
        raise RuntimeError(f"Evaluation exited with code {code}. See {log}")
    if samples == 0 or peak_total == 0:
        raise RuntimeError("Could not observe the evaluation process memory")
    result = json.loads((case / "workflow.json").read_text(encoding="utf-8"))
    return result | {"wall_seconds": elapsed, "samples": samples,
                     "peak_parent_rss_bytes": peak_parent, "peak_children_rss_bytes": peak_children,
                     "peak_tree_rss_bytes": peak_total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", default="target")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", action="append", choices=MODES,
                        help="Repeat to measure additional modes. Default: five-models.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="Python with UC_AutoMaiL and the selected extra installed")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    csv, output = args.csv.resolve(strict=True), args.output.resolve()
    if args.worker:
        run_workflow(csv, args.target, output, args.mode[0])
        return
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    modes = args.mode or ["five-models"]
    if len(modes) != len(set(modes)):
        parser.error("Pass each --mode once")
    try:
        import psutil
    except ImportError:
        parser.error("Install psutil in the Python environment that starts this script.")
    python = args.python.absolute()
    if not python.is_file():
        parser.error(f"Python executable not found: {python}")
    output.mkdir(parents=True, exist_ok=False)
    record = {"platform": platform.platform(), "architecture": platform.machine(),
              "physical_memory_bytes": psutil.virtual_memory().total, "psutil": psutil.__version__,
              "sample_interval_seconds": SAMPLE_SECONDS, "worker_python": str(python),
              "csv": str(csv), "target": args.target, "cases": []}
    failed = False
    for repeat in range(1, args.repeats + 1):
        for mode in modes:
            name = f"{mode}-{repeat}"
            try:
                measured = measure_case(python, csv, args.target, output / name, mode, psutil)
                result = {"case": name, "status": "passed", **measured}
                print(f"{name:18s} {measured['workflow_seconds']:6.2f} s  "
                      f"{measured['peak_tree_rss_bytes'] / 2**20:6.0f} MiB", flush=True)
            except (OSError, ValueError, RuntimeError, psutil.Error) as error:
                result = {"case": name, "status": "failed", "error": f"{type(error).__name__}: {error}"}
                failed = True
                print(f"{name}: {error}", file=sys.stderr, flush=True)
            record["cases"].append(result)
            save_json(output / "results.json", record)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
