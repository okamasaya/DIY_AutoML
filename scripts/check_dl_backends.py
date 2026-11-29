"""Check one UC_AutoMaiL installation profile and retain the run evidence."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

import uc_automail as uc_al
from diy_automl.bp_neural import installed_backends
from diy_automl.data import load_csv
from diy_automl.deep_learning import DL_EXTRAS, DL_FRAMEWORK_MODULES, fit_seed, prepare_data
from diy_automl.reporting import file_sha256, write_json
from diy_automl.validation import validate


PROFILES = {"core": (), "tensorflow": ("tensorflow",), "pytorch": ("pytorch",),
            "both": ("tensorflow", "pytorch")}
IRIS = Path(__file__).resolve().parents[1] / "data" / "reference" / "iris.csv"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_profile(profile, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    expected = PROFILES[profile]
    record = {"profile": profile, "status": "running", "platform": platform.platform(),
              "package": str(Path(uc_al.__file__).resolve()), "version": uc_al.__version__,
              "python": sys.version, "checks": {}}
    checks = record["checks"]
    try:
        pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True,
                                   encoding="utf-8", errors="replace")
        checks["pip_check"] = (pip_check.stdout + pip_check.stderr).strip()
        require(pip_check.returncode == 0, "pip check failed")
        modules = {module for names in DL_FRAMEWORK_MODULES.values() for module in names}
        installed = {module for module in modules if find_spec(module) is not None}
        required = {module for backend in expected for module in DL_FRAMEWORK_MODULES[backend]}
        require(installed == required, f"Expected modules {sorted(required)}, found {sorted(installed)}")
        require(tuple(installed_backends()) == expected, "BP reports the wrong available backends")
        checks["available_backends"] = list(expected)

        data = load_csv(IRIS, "target")
        fixed = prepare_data(data.X, data.y)
        for backend in DL_EXTRAS.keys() - set(expected):
            try:
                fit_seed(fixed, epochs=1, dl_backend=backend)
            except ImportError as error:
                require(f"[{DL_EXTRAS[backend]}]" in str(error), f"Missing installation hint for {backend}")
            else:
                raise ValueError(f"Expected missing-dependency error for {backend}")
        core = validate(uc_al.run_csv(IRIS, "target", output / "core", methods="sl"), 2)
        require(not (modules & sys.modules.keys()), "Core workflow loaded an optional training framework")
        checks["core"] = core["status"]

        for backend in expected:
            single = uc_al.run_csv(IRIS, "target", output / f"{backend}-single",
                                  methods="dl", dl_backend=backend, epochs=2)
            repeat = uc_al.repeat_deep_learning_csv(IRIS, "target", output / f"{backend}-repeat",
                                                    dl_backend=backend, training_seeds=(43, 42), epochs=2)
            first, repeated = validate(single, 2), validate(repeat, 5)
            require(first["dl_backend"] == repeated["dl_backend"] == backend, "Incorrect recorded backend")
            with np.load(single / "arrays.npz") as one, np.load(repeat / "arrays.npz") as many:
                np.testing.assert_array_equal(one["dl_predictions"], many["seed_42_predictions"])
            checks[backend] = {"status": "passed", "dependencies": first["dependencies"]}

        if profile == "both":
            path = uc_al.compare_dl_backends_csv(IRIS, "target", output / "paired", training_seeds=(42,), epochs=2)
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            require(manifest["status"] == "completed", "Backend comparison failed")
            for name, digest in manifest["artifacts"].items():
                require(file_sha256(path / name) == digest, f"Comparison hash differs: {name}")
            parity = pd.read_excel(path / "report.xlsx", sheet_name="Forward_Parity")
            require(len(parity) == 2, "Expected both shared-weight comparisons")
            gaps = parity["Max Absolute Probability Difference"].to_numpy()
            require(np.isfinite(gaps).all() and gaps.max() <= 1e-6, "Shared-weight forward parity exceeds 1e-6")
            checks["paired"] = manifest["classification_agreement"] | {"shared_weight_max_gap": float(gaps.max())}
        record["status"] = "passed"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "check.json", record)
    return output / "check.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(check_profile(args.profile, args.output))


if __name__ == "__main__":
    main()
