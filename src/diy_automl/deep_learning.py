"""Shared DL preparation and checked dispatch to the selected adapter."""
from importlib import import_module

import numpy as np

from .data import dl_indices, scale_train
from .dl_contract import (HISTORY_COLUMNS, MissingOptionalDependency, PreparedDL, TrainingFailure, integer,
                          preparation_fingerprint, require_unchanged_preparation,
                          validate_result)
from .tensorflow_backend import MODEL_CONFIG

DL_EXTRAS = {"tensorflow": "dl", "pytorch": "dl-torch"}
DL_BACKENDS = tuple(DL_EXTRAS)
DL_FRAMEWORK_MODULES = {"tensorflow": ("tensorflow", "keras"), "pytorch": ("torch",)}


class MissingDLDependency(MissingOptionalDependency):
    """An optional backend required by the requested workflow is unavailable."""


def check_backend(dl_backend):
    if dl_backend not in DL_BACKENDS:
        raise ValueError(f"Unknown DL backend {dl_backend!r}; choose from {', '.join(DL_BACKENDS)}")
    return dl_backend


def backend_adapter(dl_backend):
    check_backend(dl_backend)
    return import_module(f".{dl_backend}_backend", __package__)


def prepare_data(X, y, split_seed=42):
    split_seed = integer(split_seed, 'split_seed', maximum=2**32-1)
    train, validation, test = dl_indices(y, split_seed)
    scaled, scaler = scale_train(X, train)
    values = [scaled, np.array(y, copy=True), train, validation, test,
              scaler.mean_, scaler.scale_]
    for value in values:
        value.setflags(write=False)
    return PreparedDL(*values, split_seed)


def fit_seed(prepared, training_seed=42, epochs=100, batch_size=16, *, dl_backend="tensorflow"):
    fit = backend_adapter(dl_backend).fit_seed
    fingerprint=preparation_fingerprint(prepared)
    try:
        result = fit(prepared, training_seed, epochs, batch_size)
    except ModuleNotFoundError as error:
        require_unchanged_preparation(prepared,fingerprint)
        if error.name in DL_FRAMEWORK_MODULES[dl_backend]:
            supported_python = " TensorFlow 2.20.0 requires Python 3.12 or 3.13 for this package." if dl_backend == "tensorflow" else ""
            raise MissingDLDependency(
                f'Run python -m pip install "uc-automail[{DL_EXTRAS[dl_backend]}]" '
                f"to use the {dl_backend} DL backend.{supported_python}"
            ) from error
        raise
    except Exception:
        require_unchanged_preparation(prepared,fingerprint)
        raise
    require_unchanged_preparation(prepared,fingerprint)
    validate_result(prepared, result, training_seed, epochs, batch_size)
    return result


def run(X, y, seed=42, split_seed=None, training_seed=None, epochs=100, batch_size=16,
        *, dl_backend="tensorflow"):
    # Legacy seed supplies both defaults; explicit training_seed never changes indices.
    split_seed = seed if split_seed is None else split_seed
    training_seed = seed if training_seed is None else training_seed
    return fit_seed(prepare_data(X, y, split_seed), training_seed, epochs, batch_size,
                    dl_backend=dl_backend)
