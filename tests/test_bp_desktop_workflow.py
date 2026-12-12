from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
import pandas as pd
import pytest

from diy_automl.bp_analysis_export import make_analysis_archive
from diy_automl.bp_csv import bp_csv_encoding
from diy_automl.bp_desktop_workflow import (
    ALL, CLASSIFICATION, CLUSTERING, REINFORCEMENT, Comparison, compare_csv, evaluate_methods,
)


REFERENCE = Path(__file__).resolve().parent.parent / "data" / "reference"


def test_every_default_is_evaluated_before_extra_search():
    outcome = Comparison(CLASSIFICATION, {"first": [], "second": []})
    calls = []

    def score(name, parameters):
        calls.append((name, parameters["attempt"]))
        if name == "first" and parameters["attempt"] == 0:
            raise ValueError("default failed")
        return float(parameters["attempt"]), ""

    evaluate_methods(outcome, dict.fromkeys(outcome.methods, [{"attempt": 0}, {"attempt": 1}]), score, None)

    assert calls == [("first", 0), ("second", 0), ("first", 1), ("second", 1)]
    assert outcome.methods["first"][0].score is None
    assert "default failed" in outcome.methods["first"][0].note
    assert outcome.winner[0] == "first"


def test_all_on_iris_saves_each_method_and_a_separate_holdout(tmp_path):
    results = []
    directory = compare_csv(REFERENCE / "iris.csv", tmp_path / "comparison", ALL, "target", "normal",
                            on_result=results.append)

    classification, clustering, reinforcement = results
    assert [result.mode for result in results] == [CLASSIFICATION, CLUSTERING, REINFORCEMENT]
    assert len(classification.methods) == 5
    assert all(len(trials) > 1 for trials in classification.methods.values())
    assert classification.holdout["test_rows"] == 30
    assert classification.holdout["correct"] + classification.holdout["incorrect"] == 30
    assert len(clustering.methods) == 6 and all(len(trials) == 3 for trials in clustering.methods.values())
    assert "正解列以外" in clustering.conditions
    assert reinforcement.winner is None and "環境 CSV" in reinforcement.note

    workbook = load_workbook(directory / "bp_report.xlsx", read_only=True)
    try:
        assert workbook["教師あり"].max_row == 6
        assert workbook["教師なし"].max_row == 7
        assert workbook["強化学習"].max_row == 3
        assert workbook["まず読む"].max_row == 4
        assert ("評価した行", 30) in list(workbook["保留評価"].values)
        assert all(row[1] == "未実行" for row in list(workbook["強化学習"].values)[1:])
        trials = sum(len(trials) for result in results for trials in result.methods.values())
        assert workbook["探索明細"].max_row == trials + 1
    finally:
        workbook.close()

    with ZipFile(BytesIO(make_analysis_archive(results, "normal"))) as archive:
        summary = archive.read("evaluation-summary.md").decode("utf-8")
        assert "評価サマリー" in archive.read("ai-analysis-ja.txt").decode("utf-8")
        assert "evaluation summary" in archive.read("ai-analysis-en.txt").decode("utf-8")
    assert "| Rows with the expected number of cells | 150 |" in summary
    assert all(f"## {mode.title()}" in summary for mode in (CLASSIFICATION, CLUSTERING, REINFORCEMENT))
    assert "| Held-out rows | 30 |" in summary
    assert "| Majority-class baseline accuracy | 0.3333333333 |" in summary
    assert "(95%, 1,000 resamples)" in summary
    assert reinforcement.note not in summary


def test_shallow_reinforcement_evaluates_both_methods_in_the_environment(tmp_path):
    results = []
    compare_csv(REFERENCE / "bp_transition_example.csv", tmp_path / "comparison", REINFORCEMENT,
                depth="shallow", on_result=results.append)
    result, = results

    assert tuple(result.methods) == ("Q-learning", "SARSA")
    for trials in result.methods.values():
        trial, = trials
        assert trial.score == pytest.approx(1.9)
    assert "シミュレーション" in result.conditions


def test_reinforcement_input_error_is_reported_for_each_method(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text('state,action,next_state,reward\ns,a,done,1\ns,a,"unfinished', encoding="utf-8")
    directory = compare_csv(source, tmp_path / "comparison", REINFORCEMENT)

    workbook = load_workbook(directory / "bp_report.xlsx", read_only=True)
    try:
        rows = list(workbook["強化学習"].values)[1:]
        assert len(rows) == 2
        assert all(row[1] == "未実行" and row[-1] for row in rows)
    finally:
        workbook.close()


@pytest.mark.parametrize("encoding", ["utf-8", "cp932"])
def test_all_accepts_a_separate_environment_csv(tmp_path, encoding):
    results = []
    source, target = REFERENCE / "iris.csv", "target"
    environment = REFERENCE / "bp_transition_example.csv"
    if encoding == "cp932":
        data = pd.read_csv(source)
        data[target] = data[target].map({0: "花", 1: "葉", 2: "髙"})
        data.columns = ["がく片の長さ", "がく片の幅", "花びらの長さ", "花びらの幅", "種類"]
        source, target = tmp_path / "iris.csv", "種類"
        data.to_csv(source, index=False, encoding=encoding)
        transitions = environment.read_text(encoding="utf-8").replace("entry", "入口").replace("counter", "レジ").replace("done", "終了")
        environment = tmp_path / "environment.csv"
        environment.write_text(transitions, encoding=encoding)
    directory = compare_csv(source, tmp_path / "comparison", ALL, target, "shallow",
                            environment_csv=environment, on_result=results.append)

    assert len(results) == 3 and all(result.winner for result in results)
    assert all(len(trials) == 1 for result in results for trials in result.methods.values())
    workbook = load_workbook(directory / "bp_report.xlsx")
    try:
        charts = workbook["評価グラフ"]._charts
        assert len(charts) == 4
        for result, chart in zip(results, charts[:3]):
            points = chart.series[0].val.numRef.numCache.pt
            assert [point.v for point in points] == pytest.approx([trial.score for _, trial in result.ranking])
            assert chart.series[0].cat.strRef.strCache.ptCount == len(result.methods)
        assert [series.val.numRef.f for series in charts[3].series] == [
            "'ラベル別'!$C$2:$C$4", "'ラベル別'!$D$2:$D$4",
        ]
        for values, result in zip(list(workbook["まず読む"].values)[1:], results):
            best, runner_up = (trial.score for _, trial in result.ranking[:2])
            assert values[7] == pytest.approx(best - runner_up)
        metadata = dict(workbook["実行条件"].values)
        assert metadata["環境 CSV"] == str(environment)
        assert len(metadata["環境 CSV SHA-256"]) == 64
        assert all(row[1] == "完了" for row in list(workbook["まず読む"].values)[1:])
    finally:
        workbook.close()

    with ZipFile(BytesIO(make_analysis_archive(results, "shallow"))) as archive:
        summary = archive.read("evaluation-summary.md").decode("utf-8")
    assert str(tmp_path) not in summary
    assert environment.name not in summary
    if encoding == "cp932":
        assert all(text not in summary for text in ("花びら", "種類", "髙", "入口"))


def test_csv_encoding_checks_past_an_ascii_prefix_and_respects_utf8_bom(tmp_path):
    source = tmp_path / "series.csv"
    body = b"value,label\n" + b"0,a\n" * 70_000 + "1,髙\n".encode("cp932")
    source.write_bytes(body)
    assert bp_csv_encoding(source) == "cp932"

    source.write_bytes(b"\xef\xbb\xbf" + body)
    with pytest.raises(ValueError, match="文字コードを読み取れません"):
        bp_csv_encoding(source)
