"""Compare the reference-size MLP on TensorFlow and PyTorch CPU."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from .data import load_csv
from .deep_learning import MissingDLDependency, prepare_data
from .dl_contract import HIDDEN_LAYERS, integer
from .metric_uncertainty import interval_rows, resample_indices, score_samples
from .pytorch_backend import BETAS, EPSILON, LEARNING_RATE, initial_weights
from .reporting import fail, file_sha256, save, source_hashes, summary, tensorflow_packages, write_json
from .sl_uncertainty_audit import parse_offsets
from .supervised import METRICS


EPOCH_COLUMNS = ("Training Loss", "Training Accuracy", "Validation Loss", "Validation Accuracy")
CROSSCHECK_BACKENDS = ("tensorflow", "pytorch")
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1", "TF_ENABLE_ONEDNN_OPTS": "0",
    "TF_CPP_MIN_LOG_LEVEL": "2", "KERAS_BACKEND": "tensorflow",
}


def make_plan(data, scenarios, split_seed, training_seeds, epochs, batch_size):
    prepared = prepare_data(data.X, data.y, split_seed)
    dimensions = (data.X.shape[1], *HIDDEN_LAYERS, len(data.classes))
    initial, orders = [], []
    for seed in training_seeds:
        rng = np.random.default_rng(seed)
        initial.append(initial_weights(dimensions, rng))
        orders.append(np.stack([rng.permutation(prepared.train) for _ in range(epochs)]))
    shifted = np.empty((len(scenarios), len(prepared.test), data.X.shape[1]), dtype="float32")
    for index, scenario in enumerate(scenarios):
        features = data.X[prepared.test].copy()
        features[:, data.feature_names.index(scenario["feature"])] += scenario["offset"]
        shifted[index] = (features - prepared.mean) / prepared.scale
    scaled = prepared.scaled.astype("float32")
    if not np.isfinite(shifted).all() or not np.isfinite(scaled).all():
        raise ValueError("Non-finite Float32 inputs to the DL comparison")
    return {
        **prepared.arrays(), "target": data.y.astype("int64", copy=False),
        "scaled": scaled, "shifted_test": shifted,
        "batch_orders": np.stack(orders), "batch_size": np.asarray(batch_size),
        "training_seeds": np.asarray(training_seeds),
        **{f"initial_weight_{k}": np.stack([case[k] for case in initial]) for k in range(8)},
    }


def identify(table, backend, seed):
    table.insert(0, "Training Seed", seed)
    table.insert(0, "Backend", backend)
    return table


def forward_comparison(seed, condition, tf_logits, torch_logits, tf_probabilities, torch_probabilities):
    return {
        "Training Seed": seed, "Shared Weights": condition,
        "Max Absolute Logit Difference": np.max(np.abs(tf_logits - torch_logits)),
        "Max Absolute Probability Difference": np.max(np.abs(tf_probabilities - torch_probabilities)),
        "Different Labels": np.count_nonzero(tf_logits.argmax(axis=1) != torch_logits.argmax(axis=1)),
    }


def report_tables(plan, result, manifest):
    truth = plan["target"][plan["test"]]
    classes = np.arange(len(manifest["classes"]))
    draws = resample_indices(truth, manifest["bootstrap_repeats"], manifest["bootstrap_seed"])
    confidence = manifest["confidence"]
    tables = {
        "Summary": summary([
            ("Test Rows", len(truth)),
            ("Training", "Shared initialization and batch order, native Adam implementations"),
            ("Test Intervals", "Fixed fitted model, fixed observed class counts, shared rows"),
            ("Backend Differences", "PyTorch minus TensorFlow, paired on final test rows"),
            ("Actual Systematic Bias", "Unmeasured. Offset scenarios show sensitivity to an assumed shift."),
        ]),
    }
    evidence = {"test_bootstrap_indices": draws, "truth": truth}
    score_rows, intervals, differences, history, numeric, offsets = [], [], [], [], [], []
    seed_differences, seed_delta_samples, trained_comparison = [], [], []
    tf_result, torch_result = (result[backend] for backend in CROSSCHECK_BACKENDS)
    for index, seed in enumerate(plan["training_seeds"].tolist()):
        scores, samples = [], []
        for backend in CROSSCHECK_BACKENDS:
            current = result[backend]
            predictions = current["test_logits"][index].argmax(axis=1)
            point, _, bootstrap, _, _ = score_samples(truth, predictions, classes, draws)
            scores.append(point)
            samples.append(bootstrap)
            evidence[f"{backend}_{seed}_predictions"] = predictions
            evidence[f"{backend}_{seed}_bootstrap_scores"] = bootstrap
            score_rows.append({"Backend": backend, "Training Seed": seed, **dict(zip(METRICS, point))})
            intervals.append(identify(interval_rows(point, bootstrap, METRICS, confidence), backend, seed))
            frame = pd.DataFrame(current["history"][index], columns=EPOCH_COLUMNS)
            frame.insert(0, "Epoch", np.arange(1, len(frame) + 1))
            history.append(identify(frame, backend, seed))
            for offset_index, scenario in enumerate(manifest["shifts"]):
                changed = current["shift_predictions"][index, offset_index]
                shifted, _, shifted_draws, _, _ = score_samples(truth, changed, classes, draws)
                effect = interval_rows(shifted - point, shifted_draws - bootstrap, METRICS, confidence)
                effect = effect.rename(columns={"Estimate": "Delta"})
                effect["Feature"] = scenario["feature"]
                effect["Assumed Offset"] = scenario["offset"]
                effect["Changed Predictions"] = np.count_nonzero(changed != predictions)
                offsets.append(identify(effect, backend, seed))
        delta, delta_samples = scores[1] - scores[0], samples[1] - samples[0]
        seed_differences.append(delta)
        seed_delta_samples.append(delta_samples)
        table = interval_rows(delta, delta_samples, METRICS, confidence).rename(columns={"Estimate": "PyTorch - TensorFlow"})
        table.insert(0, "Training Seed", seed)
        trained = forward_comparison(
            seed, "Independently Trained", tf_result["test_logits"][index], torch_result["test_logits"][index],
            tf_result["test_probabilities"][index], torch_result["test_probabilities"][index],
        )
        del trained["Shared Weights"]
        table["Different Labels"] = trained["Different Labels"]
        trained_comparison.append(trained)
        differences.append(table)
        numeric.extend([
            forward_comparison(
                seed, "Initial", tf_result["initial_logits"][index], torch_result["initial_logits"][index],
                tf_result["initial_probabilities"][index], torch_result["initial_probabilities"][index],
            ),
            forward_comparison(
                seed, "Trained TensorFlow", tf_result["test_logits"][index], torch_result["transferred_logits"][index],
                tf_result["test_probabilities"][index], torch_result["transferred_probabilities"][index],
            ),
        ])
    tables.update({
        "Test_Scores": pd.DataFrame(score_rows), "Test_Intervals": pd.concat(intervals, ignore_index=True),
        "Backend_Differences": pd.concat(differences, ignore_index=True),
        "Mean_Seed_Difference": interval_rows(
            np.mean(seed_differences, axis=0), np.mean(seed_delta_samples, axis=0), METRICS, confidence,
        ).rename(columns={"Estimate": "PyTorch - TensorFlow"}),
        "Forward_Parity": pd.DataFrame(numeric), "Trained_Comparison": pd.DataFrame(trained_comparison),
        "Epoch_History": pd.concat(history, ignore_index=True),
    })
    if offsets:
        tables["Offset_Scenarios"] = pd.concat(offsets, ignore_index=True)
    return tables, evidence


def compare_dl_backends_csv(csv, target, output, *, split_seed=42, training_seeds=(42, 43, 44),
                            epochs=100, batch_size=16, shift=()):
    """Compare CPU MLP training under shared conditions and save paired test evidence."""
    csv, output = Path(csv), Path(output)
    split_seed = integer(split_seed, "split_seed", maximum=2**32 - 1)
    epochs = integer(epochs, "epochs", minimum=1)
    batch_size = integer(batch_size, "batch_size", minimum=1)
    seeds = [integer(seed, "training_seed", maximum=2**32 - 1) for seed in training_seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide one or more distinct training seeds")
    try:
        dependencies = {name: version(name) for name in (*tensorflow_packages(), "torch")}
    except PackageNotFoundError as error:
        raise MissingDLDependency(
            'Run python -m pip install "uc-automail[dl-both]" to compare the two DL backends. '
            "TensorFlow 2.20.0 requires Python 3.12 or 3.13 for this package."
        ) from error
    dependencies.update({name: version(name) for name in ("numpy", "scikit-learn")})
    input_hash = file_sha256(csv)
    data = load_csv(csv, target)
    if file_sha256(csv) != input_hash:
        raise ValueError("Input CSV changed while reading")
    scenarios = parse_offsets(shift, data.feature_names)
    plan = make_plan(data, scenarios, split_seed, seeds, epochs, batch_size)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "stage": "preparation", "experiment": "dl_backend_crosscheck",
        "csv": str(csv.resolve()), "input_sha256": input_hash, "target": target, "classes": data.classes,
        "features": data.feature_names, "hidden_layers": HIDDEN_LAYERS, "dtype": "float32",
        "split_seed": split_seed, "training_seeds": seeds, "epochs": epochs, "batch_size": batch_size,
        "optimizer": {"name": "native Adam", "learning_rate": LEARNING_RATE, "betas": BETAS, "epsilon": EPSILON},
        "shifts": scenarios, "systematic_bias_status": "unmeasured", "cpu_environment": CPU_ENV,
        "bootstrap_repeats": 1000, "bootstrap_seed": 43, "confidence": .95,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": dependencies, "code_sha256": source_hashes(),
    }
    write_json(output / "manifest.json", manifest)
    try:
        plan_path = output / "plan.npz"
        np.savez_compressed(plan_path, **plan)
        result = {}
        for backend in CROSSCHECK_BACKENDS:
            manifest["stage"] = backend
            write_json(output / "manifest.json", manifest)
            worker_output = output / (backend + ".npz")
            command = [sys.executable, "-B", "-m", "diy_automl.dl_backend_worker",
                       backend, str(plan_path), str(worker_output)]
            if backend == "pytorch":
                command.extend(["--transferred", str(output / "tensorflow.npz")])
            subprocess.run(command, check=True, env={**os.environ, **CPU_ENV})
            with np.load(worker_output, allow_pickle=False) as saved:
                result[backend] = {name: saved[name] for name in saved.files}
        manifest["stage"] = "evaluation"
        tables, arrays = report_tables(plan, result, manifest)
        save(output, manifest, tables, arrays, finalize=False)
        for name in ("plan.npz", "tensorflow.npz", "pytorch.npz"):
            manifest["artifacts"][name] = file_sha256(output / name)
        trained = tables["Trained_Comparison"]
        manifest["classification_agreement"] = {
            "test_rows_per_seed": len(plan["test"]),
            "labels_match_for_all_seeds": bool(trained["Different Labels"].eq(0).all()),
            "different_labels_by_seed": dict(zip(trained["Training Seed"].astype(str), trained["Different Labels"])),
            "max_absolute_probability_difference": trained["Max Absolute Probability Difference"].max(),
        }
        manifest.update(status="completed", stage="completed")
        write_json(output / "manifest.json", manifest)
        return output
    except Exception as error:
        fail(output, manifest, error)
        raise
