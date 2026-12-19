"""Run one optional neural-network evaluation in a short-lived CPU process."""

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys

from .bp_evaluation import NEURAL_BACKEND_LABELS, training_blockers
from .deep_learning import DL_EXTRAS, DL_FRAMEWORK_MODULES, check_backend
from .workflow import run_csv

BP_NEURAL_EPOCHS = 30
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "-1", "KERAS_BACKEND": "tensorflow",
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
    "TF_CPP_MIN_LOG_LEVEL": "2", "PYTHONUTF8": "1",
}


def supported_partition(selection):
    settings = selection.audit.profile["settings"]
    return not (settings["id_column"] or settings["time_column"] or selection.group_identical)


def installed_backends():
    return [backend for backend in NEURAL_BACKEND_LABELS
            if all(find_spec(module) is not None for module in DL_FRAMEWORK_MODULES[backend])]


def install_command(backend):
    extra = DL_EXTRAS[backend]
    return f'python -m pip install "uc-automail[{extra}]"'


def evaluate_neural_selection(selection, output, backend):
    check_backend(backend)
    if not supported_partition(selection):
        raise ValueError("このニューラルネットでは行単位の分割を使います。IDや日付で分ける場合は5モデル比較をご利用ください。")
    profile = selection.audit.profile
    if training_blockers(profile):
        raise ValueError("抽出後の点検で、学習に必要な確認項目が見つかりました。")
    if backend not in installed_backends():
        raise ImportError(f"{NEURAL_BACKEND_LABELS[backend]} を使用するには追加のインストールが必要です。")
    command = [sys.executable, "-m", "diy_automl.bp_neural", "--csv", str(selection.csv),
               "--target=" + profile["settings"]["target"], "--output", str(output),
               "--input-sha256", profile["input_sha256"], "--backend", backend]
    process = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                             errors="replace", env={**os.environ, **CPU_ENV},
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    manifest_path = output / "manifest.json"
    if process.returncode:
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if detail := manifest.get("error"):
                raise RuntimeError(detail)
        lines = process.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"学習処理が終了しました（終了コード {process.returncode}）。")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return output, manifest["bp_summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--backend", required=True, choices=NEURAL_BACKEND_LABELS)
    args = parser.parse_args()
    if args.backend == "tensorflow":
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
    run_csv(args.csv, args.target, args.output, methods="dl", epochs=BP_NEURAL_EPOCHS,
            dl_backend=args.backend, expected_input_sha256=args.input_sha256, bp_summary=True)


if __name__ == "__main__":
    main()
