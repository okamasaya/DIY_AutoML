"""Train the methods available to the BP desktop and write one comparison workbook."""

import csv
from dataclasses import dataclass
import json
from itertools import product
from math import isfinite
from pathlib import Path
import time

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from sklearn.base import clone
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import __version__, bp_reinforcement, clustering, supervised, tuning
from .bp_csv import bp_csv_encoding
from .bp_evaluation import BP_REPORT, CLASS_HEADERS, MODEL_LABELS, append_rows, summarize_evaluation, training_blockers
from .bp_preview import ISSUE_LABELS, preview_columns
from .bp_report_charts import holdout_chart, method_chart
from .data import load_csv, split_indices
from .data_audit import build_profile
from .data_profile import audit_settings
from .reporting import file_sha256
from .selection import bootstrap
from .sl_compute import limit_sl_threads


CLASSIFICATION = "classification"
CLUSTERING = "clustering"
REINFORCEMENT = "reinforcement"
ALL = "all"
MODE_LABELS = {CLASSIFICATION: "教師あり", CLUSTERING: "教師なし", REINFORCEMENT: "強化学習", ALL: "全部"}
DEPTH_LABELS = {"shallow": "浅く", "normal": "普通", "deep": "深く"}
METRICS = {CLASSIFICATION: "検証 macro F1", CLUSTERING: "シルエット係数", REINFORCEMENT: "平均割引報酬"}
SEED = 42
FEATURE_BLOCKERS = {
    "incomplete_input", "no_valid_rows", "row_width", "duplicate_header", "empty_header",
    "no_feature_columns", "missing_feature_values", "nonfinite_feature_values", "nonnumeric_feature_columns",
}
CLUSTER_LIMITS = {"shallow": 2, "normal": 4, "deep": 10}


@dataclass(frozen=True)
class Trial:
    parameters: dict
    score: float | None
    seconds: float
    note: str = ""


def best_trial(trials):
    return max((trial for trial in trials if trial.score is not None), key=lambda trial: trial.score, default=None)


@dataclass
class Comparison:
    mode: str
    methods: dict[str, list[Trial]]
    conditions: str = ""
    note: str = ""
    holdout: dict | None = None
    input_audit: dict | None = None

    @property
    def ranking(self):
        results = [(name, best_trial(trials)) for name, trials in self.methods.items()]
        return sorted(((name, trial) for name, trial in results if trial is not None),
                      key=lambda result: result[1].score, reverse=True)

    @property
    def winner(self):
        return next(iter(self.ranking), None)

    @property
    def status(self):
        if self.winner is None:
            return "評価できず"
        if self.note or any(best_trial(trials) is None for trials in self.methods.values()):
            return "一部完了"
        return "完了"


def model_label(name):
    return MODEL_LABELS.get(name, name)


def check_snapshot(source, digest):
    if file_sha256(source) != digest:
        raise ValueError("CSV が点検後に変更されました。比較を実行し直してください。")


def require_input(codes):
    if codes:
        messages = "、".join(ISSUE_LABELS.get(code, code) for code in codes)
        raise ValueError(f"CSV の確認が必要です。{messages}。")


def summarize_input_audit(profile):
    scan = profile["scan"]
    return {
        "scan_status": scan["status"],
        "valid_rows": scan["valid_rows"],
        "columns": scan["columns"],
        "missing_cells": sum(column["missing"] for column in profile["columns"]),
        "duplicate_rows": profile["duplicates"]["whole_rows"]["extra_rows"],
        "wrong_width_rows": scan["wrong_width_rows"],
        "issues": [(issue["code"], issue["count"]) for issue in profile["issues"]],
    }


def model_options(depth, estimator, space):
    base = estimator.get_params(deep=False)
    options = [base]
    if depth == "normal":
        for name, values in space.items():
            alternative = next((value for value in values if value != base[name]), base[name])
            if alternative != base[name]:
                options.append({**base, name: alternative})
    elif depth == "deep":
        for values in product(*space.values()):
            settings = {**base, **dict(zip(space, values))}
            if settings not in options:
                options.append(settings)
    return options


def evaluate_methods(result, options, scorer, progress):
    total = sum(len(values) for values in options.values())
    current = 0
    # Evaluate every default before spending any time on extra settings.
    for phase in (slice(0, 1), slice(1, None)):
        for name, settings in options.items():
            for parameters in settings[phase]:
                current += 1
                if progress:
                    progress(f"{MODE_LABELS[result.mode]}・{model_label(name)}  ({current}/{total})")
                start = time.perf_counter()
                try:
                    score, note = scorer(name, parameters)
                    if not isfinite(score):
                        raise ValueError("有限の評価スコアを計算できませんでした。")
                    outcome = Trial(parameters, float(score), time.perf_counter() - start, note)
                except Exception as error:
                    outcome = Trial(parameters, None, time.perf_counter() - start,
                                    f"{type(error).__name__}: {error}")
                result.methods[name].append(outcome)


def classify(result, source, target, digest, profile, models, depth, progress, *, encoding):
    require_input(training_blockers(profile))
    data = load_csv(source, target, target_as_text=True, encoding=encoding)
    check_snapshot(source, digest)
    train, test = split_indices(data.y, SEED)
    X, y = data.X[train], data.y[train]
    if np.bincount(y, minlength=len(data.classes)).min() < 5:
        raise ValueError("80/20 分割後に、各ラベルの学習データが5件以上必要です。")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    classes = np.arange(len(data.classes))
    result.conditions = f"層化80/20分割。学習側 {len(train):,}件で5分割検証、保留 {len(test):,}件。"

    options = {name: model_options(depth, model, space)
               for (name, model), space in zip(models.items(), tuning.search_spaces(), strict=True)}
    max_neighbors = min(len(fit) for fit, _ in folds)
    options["k-NN"] = [params for params in options["k-NN"] if params["n_neighbors"] <= max_neighbors]

    def estimator(name, params):
        return supervised.pipeline(clone(models[name]).set_params(**params))

    def score(name, params):
        scores, warnings = [], set()
        for fit, validation in folds:
            fitted = estimator(name, params)
            notice = tuning.fit_checked(fitted, X[fit], y[fit])
            if notice:
                warnings.add(notice)
            scores.append(supervised.metrics(y[validation], fitted.predict(X[validation]), classes)["F1"])
        return np.mean(scores), "\n".join(sorted(warnings))

    evaluate_methods(result, options, score, progress)
    if result.winner is None:
        return
    name, trial = result.winner
    if progress:
        progress("教師あり・選定モデルの保留評価")
    try:
        model = estimator(name, trial.parameters)
        tuning.fit_checked(model, X, y)
        truth, predictions = data.y[test], model.predict(data.X[test])
        test_scores = supervised.metrics(truth, predictions, classes)
        _, intervals = bootstrap(truth, predictions, classes=classes)
        result.holdout = summarize_evaluation(
            data, {"train": train, "test": test, "truth": truth, "predictions": predictions},
            test_scores, intervals,
            {"selected_model": name, "settings": {"seed": SEED, "confidence": .95, "bootstrap_repeats": 1000}},
        )
    except Exception as error:
        result.note = f"選定モデルの保留評価に失敗しました。{type(error).__name__}: {error}"


def cluster(result, source, target, digest, profile, depth, progress, *, encoding):
    require_input([issue["code"] for issue in profile["issues"] if issue["code"] in FEATURE_BLOCKERS])
    if profile["scan"]["valid_rows"] > 5000:
        raise ValueError("教師なし比較の入力は5,000行までです。")
    frame = pd.read_csv(source, encoding=encoding)
    if target is not None:
        frame = frame.drop(columns=target)
    X = frame.to_numpy(dtype=float)
    check_snapshot(source, digest)
    if len(X) < 3 or len(np.unique(X, axis=0)) < 2:
        raise ValueError("教師なし比較には3行以上と、異なる特徴量の組が2種類以上必要です。")
    if not np.isfinite(X).all():
        raise ValueError("特徴量は欠損のない有限の数値を指定してください。")
    X = StandardScaler().fit_transform(X)
    max_k = min(CLUSTER_LIMITS[depth], len(X) - 1)
    models = {(name, k): model for name, k, model in clustering.models(SEED, range(2, max_k + 1))}
    options = {name: [] for name in result.methods}
    for (name, k), model in models.items():
        options[name].append(model.get_params(deep=False))
    result.conditions = f"入力 {len(X):,}件を標準化し、同じデータ上の分かれ方を評価。"
    if target is not None:
        result.conditions += "特徴量には指定した正解列以外を使用。"

    def score(name, params):
        k = params.get("n_clusters", params.get("n_components"))
        model = models[name, k]
        labels = model.fit_predict(X)
        if not getattr(model, "converged_", True):
            raise ValueError("クラスタリングが収束しませんでした。")
        count = len(np.unique(labels))
        if not 1 < count < len(X):
            raise ValueError(f"シルエット係数を計算できません（クラスタ {count} 個）。")
        return silhouette_score(X, labels), f"クラスタ {count} 個"

    evaluate_methods(result, options, score, progress)


def reinforce(result, source, digest, depth, progress, *, encoding):
    environment = bp_reinforcement.read_environment(source, encoding=encoding)
    check_snapshot(source, digest)
    options = [{"episodes": 250, "learning_rate": .2, "epsilon": .15, "seed": SEED}]
    if depth in ("normal", "deep"):
        options.extend({"episodes": 500, "learning_rate": rate, "epsilon": epsilon, "seed": SEED}
                       for rate, epsilon in ((.1, .1), (.3, .2)))
    if depth == "deep":
        options.extend({"episodes": 1000, "learning_rate": rate, "epsilon": epsilon, "seed": SEED}
                       for rate, epsilon in product((.1, .3), (.05, .2)))
    horizon, discount = bp_reinforcement.HORIZON, bp_reinforcement.DISCOUNT
    result.conditions = (f"CSV のシミュレーション環境。開始状態 {len(environment):,} 種を同じ重みで平均。"
                         f"最大 {horizon} ステップ、割引率 {discount:g}。")

    def score(name, params):
        return bp_reinforcement.evaluate_method(environment, name, **params), ""

    evaluate_methods(result, dict.fromkeys(result.methods, options), score, progress)


def compare_csv(source, output, mode, target=None, depth="normal", *, environment_csv=None, progress=None,
                on_result=None):
    """Each selected mode contributes a result, even when its inputs are insufficient."""
    if mode not in MODE_LABELS or depth not in DEPTH_LABELS:
        raise ValueError("学習方法と探索の深さを選んでください。")
    requested = tuple(METRICS) if mode == ALL else (mode,)
    source, output = Path(source), Path(output)
    digest = file_sha256(source)
    encoding = bp_csv_encoding(source)
    header, header_error = preview_columns(source, encoding=encoding)
    if header_error or not header:
        raise ValueError("CSV の見出しを読み取れませんでした。")
    has_environment = set(bp_reinforcement.COLUMNS).issubset(header)
    environment = Path(environment_csv) if mode == ALL and environment_csv is not None else None
    if environment is None and REINFORCEMENT in requested and has_environment:
        environment = source
    environment_digest = None
    sl_models = dict(supervised.candidates(SEED))
    methods = {
        CLASSIFICATION: tuple(sl_models),
        CLUSTERING: tuple(name for name, _, _ in clustering.models(SEED, (2,))),
        REINFORCEMENT: bp_reinforcement.METHODS,
    }
    profile = input_audit = None
    results = []
    with limit_sl_threads({"cpu_threads": 1}):
        for key in requested:
            result = Comparison(key, {name: [] for name in methods[key]})
            if progress:
                progress(f"{MODE_LABELS[key]}の入力を点検しています…")
            try:
                if key == REINFORCEMENT:
                    if environment is None:
                        raise ValueError(bp_reinforcement.INPUT_HINT)
                    environment_digest = digest if environment == source else file_sha256(environment)
                    environment_encoding = encoding if environment == source else bp_csv_encoding(environment)
                    reinforce(result, environment, environment_digest, depth, progress, encoding=environment_encoding)
                else:
                    if mode == ALL and has_environment:
                        raise ValueError("この CSV は強化学習の環境として使用しました。表データの CSV が必要です。")
                    if key == CLASSIFICATION and not target:
                        raise ValueError("教師あり比較には正解列の指定が必要です。")
                    if profile is None:
                        profile = build_profile(source, audit_settings(source, target), digest, encoding=encoding)
                        input_audit = summarize_input_audit(profile)
                    result.input_audit = input_audit
                    if key == CLASSIFICATION:
                        classify(result, source, target, digest, profile, sl_models, depth, progress, encoding=encoding)
                    else:
                        cluster(result, source, target, digest, profile, depth, progress, encoding=encoding)
            except (ValueError, OSError, csv.Error) as error:
                result.note = str(error)
            results.append(result)
            if on_result:
                on_result(result)
    if progress:
        progress("全メソッドの結果を Excel に保存しています…")
    output.mkdir(parents=True, exist_ok=False)
    write_report(output / BP_REPORT, source, digest, target, depth, results, environment, environment_digest)
    return output


def write_report(path, source, digest, target, depth, results, environment, environment_digest):
    book = Workbook()
    overview = book.active
    overview.title = "まず読む"
    graphs = book.create_sheet("評価グラフ")
    graphs.sheet_view.showGridLines = False
    charts = []
    holdout_graph = None
    summary_rows = [("学習方法", "実行状態", "最良メソッド", "指標", "選定スコア",
                     "次点メソッド", "次点スコア", "次点との差", "評価条件", "備考")]
    trial_rows = [("学習方法", "メソッド", "設定", "実行状態", "指標", "スコア", "秒", "備考")]

    def parameters(trial):
        return json.dumps(trial.parameters, ensure_ascii=False, sort_keys=True)

    try:
        for result in results:
            mode, metric = MODE_LABELS[result.mode], METRICS[result.mode]
            ranked = dict(result.ranking)
            winner, runner_up = (list(ranked) + [None, None])[:2]
            delta = ranked[winner].score - ranked[runner_up].score if runner_up is not None else None
            summary_rows.append((mode, result.status, model_label(winner) if winner else None, metric,
                                 ranked[winner].score if winner else None, model_label(runner_up) if runner_up else None,
                                 ranked[runner_up].score if runner_up else None, delta, result.conditions, result.note))
            rows = [("メソッド", "実行状態", "指標", "最良スコア", "最良設定", "試行数", "所要秒", "備考")]
            for name in dict.fromkeys([*ranked, *result.methods]):
                trials = result.methods[name]
                best = best_trial(trials)
                failed = [trial.note for trial in trials if trial.score is None]
                if best is None:
                    state = "失敗" if trials else "未実行"
                else:
                    state = "一部失敗" if failed else "完了"
                notes = list(dict.fromkeys(failed))
                if best and best.note:
                    notes.insert(0, best.note)
                if not trials:
                    notes.append(result.note)
                rows.append((model_label(name), state, metric, best.score if best else None,
                             parameters(best) if best else None, len(trials),
                             sum(trial.seconds for trial in trials), "\n".join(notes)))
                for trial in trials:
                    trial_rows.append((mode, model_label(name), parameters(trial),
                                       "完了" if trial.score is not None else "失敗",
                                       metric, trial.score, trial.seconds, trial.note))
            sheet = book.create_sheet(mode)
            append_rows(sheet, rows, (26, 14, 24, 14, 58, 12, 12, 68))
            sheet.auto_filter.ref = sheet.dimensions
            if ranked:
                scores = [trial.score for trial in ranked.values()]
                chart = method_chart(sheet, scores, metric, bounded=result.mode != REINFORCEMENT)
                charts.append((f"{mode}のメソッド比較（{metric}）", chart))
            if holdout := result.holdout:
                holdout_sheet = book.create_sheet("保留評価")
                append_rows(holdout_sheet, [
                    ("評価項目", "結果"), ("モデル", holdout["model"]), ("評価した行", holdout["test_rows"]),
                    ("正解", holdout["correct"]), ("誤分類", holdout["incorrect"]),
                    ("macro F1", holdout["f1"]), ("95%区間の下端", holdout["f1_lower"]),
                    ("95%区間の上端", holdout["f1_upper"]),
                    ("学習側にも同じ入力があった評価行", holdout["test_rows_also_in_train"]),
                ], (40, 22))
                class_sheet = book.create_sheet("ラベル別")
                append_rows(class_sheet, [CLASS_HEADERS, *holdout["classes"]], (24, 16, 12, 12, 12))
                holdout_graph = holdout_chart(class_sheet, holdout_sheet)
        if holdout_graph is not None:
            charts.append(holdout_graph)
        for index, (heading, chart) in enumerate(charts):
            row = 1 + index * 19
            graphs.cell(row, 1, heading).font = Font(size=13, bold=True, color="234D85")
            graphs.row_dimensions[row].height = 22
            graphs.add_chart(chart, f"A{row + 1}")
        if not charts:
            graphs["A1"] = "実行状態と理由は「まず読む」で確認できます。"
        append_rows(overview, summary_rows, (16, 16, 26, 24, 14, 26, 14, 14, 63, 65))
        for row in range(2, overview.max_row + 1):
            for column in (5, 7):
                overview.cell(row, column).number_format = "0.000"
            gap = overview.cell(row, 8)
            gap.number_format = "0.000E+00" if gap.value and gap.value < .001 else "0.000"
        trials = book.create_sheet("探索明細")
        append_rows(trials, trial_rows, (16, 26, 58, 14, 24, 14, 12, 65))
        trials.auto_filter.ref = trials.dimensions
        append_rows(book.create_sheet("実行条件"), [
            ("項目", "設定"), ("CSV", str(source)), ("CSV SHA-256", digest), ("正解列", target),
            ("環境 CSV", str(environment) if environment is not None else None),
            ("環境 CSV SHA-256", environment_digest),
            ("探索の深さ", DEPTH_LABELS[depth]), ("シード", SEED), ("UC AutoMaiL", __version__),
        ], (23, 80))
        temporary = path.with_suffix(".tmp")
        try:
            book.save(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        book.close()
