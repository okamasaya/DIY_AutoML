import csv as csv_module
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from .data_profile import MISSING, parse_timestamp

@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list
    classes: list
    source: str
    groups: np.ndarray | None = None
    observation_days: np.ndarray | None = None
    clock: str | None = None
    observation_hours: np.ndarray | None = None

def load_csv(csv, target, *, target_as_text=False, group_column=None, time_column=None, encoding=None):
    with Path(csv).open(encoding=encoding or "utf-8-sig", newline="") as stream:
        header = next(csv_module.reader(stream), [])
    if len(header) != len(set(header)):
        duplicates = [repr(name) for name, count in Counter(header).items() if count > 1]
        raise ValueError("Duplicate CSV columns are not supported: " + ", ".join(duplicates))
    types = {target: str} if target_as_text else {}
    if group_column is not None:
        if group_column == target or group_column not in header:
            raise ValueError(f"Choose an existing group column distinct from the target; got {group_column!r}")
        types[group_column] = str
    if time_column is not None:
        if time_column in (target, group_column) or time_column not in header:
            raise ValueError(f"Choose an existing timestamp column distinct from the target and identifier; got {time_column!r}")
        types[time_column] = str
    options = {"engine": "python", "dtype": types} if types else {}
    frame = pd.read_csv(csv, encoding=encoding, **options)
    if not frame.columns.is_unique or target not in frame:
        raise ValueError(f"A unique target column is required; check {target!r}")
    excluded = [target]
    groups = None
    if group_column is not None:
        identifiers = frame[group_column]
        missing_ids = identifiers.isna() | identifiers.str.strip().isin(MISSING)
        if missing_ids.any():
            row = np.flatnonzero(missing_ids.to_numpy())[0] + 1
            raise ValueError(f"Group identifiers cannot be missing in column {group_column!r}, data row {row}")
        groups, _ = pd.factorize(identifiers, sort=False)
        excluded.append(group_column)
    observation_days, observation_hours, clock = None, None, None
    if time_column is not None:
        try:
            observation_days, observation_hours, clock = observation_dates(frame[time_column])
        except ValueError as error:
            raise ValueError(f"Timestamp column {time_column!r}: {error}") from error
        excluded.append(time_column)
    features = frame.drop(columns=excluded)
    if features.shape[1] == 0:
        raise ValueError("At least one feature and no missing values are required")
    missing = frame.isna()
    if missing.any().any():
        details = [f"{column!r} (data row {np.flatnonzero(missing[column].to_numpy())[0] + 1})"
                   for column in missing.columns[missing.any()]]
        raise ValueError("At least one feature and no missing values are required; missing values in "
                         + ", ".join(details))
    nonnumeric = [column for column in features if not pd.api.types.is_numeric_dtype(features[column])]
    if nonnumeric:
        details = []
        for column in nonnumeric:
            invalid = np.flatnonzero(pd.to_numeric(features[column], errors="coerce").isna().to_numpy())
            details.append(f"{column!r} (data row {invalid[0] + 1})" if invalid.size else repr(column))
        raise ValueError("Only numeric features are supported; check " + ", ".join(details))
    X = features.to_numpy(dtype=float)
    nonfinite = ~np.isfinite(X)
    if nonfinite.any():
        details = [f"{features.columns[index]!r} (data row {np.flatnonzero(nonfinite[:, index])[0] + 1})"
                   for index in np.flatnonzero(nonfinite.any(axis=0))]
        raise ValueError("Features must be finite; check " + ", ".join(details))
    encoder = LabelEncoder()
    labels = frame[target]
    if target_as_text:
        missing_target = labels.str.strip().isin(MISSING).to_numpy()
        if missing_target.any():
            row = np.flatnonzero(missing_target)[0] + 1
            raise ValueError(f"No missing target labels are allowed in column {target!r}, data row {row}")
    y = encoder.fit_transform(labels)
    if len(encoder.classes_) < 2:
        raise ValueError(f"At least two target classes are required in column {target!r}")
    return Dataset(X, y, list(features.columns), encoder.classes_.tolist(), str(Path(csv).resolve()),
                   groups=groups, observation_days=observation_days, clock=clock, observation_hours=observation_hours)


def observation_dates(values):
    days, hours, zones = [], [], set()
    for row, value in enumerate(values, start=1):
        if pd.isna(value) or value.strip() in MISSING:
            raise ValueError(f"Missing timestamp in data row {row}")
        try:
            point = date.fromisoformat(value.strip())
            hour, zone = -1, "local_unspecified"
        except ValueError:
            try:
                point, zone = parse_timestamp(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Expected an ISO 8601 timestamp in data row {row}") from exc
            hour = point.hour
        days.append(point.toordinal())
        hours.append(hour)
        zones.add(zone)
    if len(zones) != 1:
        raise ValueError("Supply observations using either offset-aware or local timestamps consistently")
    return np.asarray(days, dtype=np.int64), np.asarray(hours, dtype=np.int8), zones.pop()

def split_indices(y, seed=42):
    train, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=seed, stratify=y)
    return train, test

def dl_indices(y, split_seed=42):
    train_pool, test = split_indices(y, split_seed)
    train, validation = train_test_split(train_pool, test_size=.2, random_state=split_seed, stratify=y[train_pool])
    return train, validation, test

def scale_train(X, train):
    scaler = StandardScaler().fit(X[train])
    return scaler.transform(X), scaler
