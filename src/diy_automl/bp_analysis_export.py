"""Export aggregate results for review using a user-chosen assistant."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import __version__
from .bp_desktop_workflow import CLASSIFICATION, CLUSTERING, REINFORCEMENT, SEED


PROMPTS = Path(__file__).with_name("bp_prompts")
METRIC_NAMES = {
    CLASSIFICATION: "Mean validation macro F1 (5-fold cross-validation)",
    CLUSTERING: "Silhouette score on the input data",
    REINFORCEMENT: "Mean discounted reward in the simulation",
}


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(str(value) for value in values) + " |"

    return [row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)]


def format_score(value):
    return f"{value:.10g}"


def audit_lines(audit):
    rows = [
        ("Scan status", audit["scan_status"]),
        ("Rows with the expected number of cells", audit["valid_rows"]),
        ("Columns", audit["columns"]),
        ("Missing cells", audit["missing_cells"]),
        ("Extra duplicate rows (all columns match)", audit["duplicate_rows"]),
        ("Rows with the wrong number of cells", audit["wrong_width_rows"]),
    ]
    lines = ["", "## Tabular CSV audit", "", *table(("Check", "Result"), rows)]
    if audit["issues"]:
        lines.extend(["", *table(("Audit finding", "Count"), audit["issues"])])
    return lines


def comparison_lines(result):
    ranking = result.ranking
    lines = ["", f"## {result.mode.title()}", "", f"Metric — {METRIC_NAMES[result.mode]}."]
    if result.conditions:
        lines.append(f"Evaluation conditions — {result.conditions}")
    if ranking:
        name, best = ranking[0]
        lines.append(f"Selected method — {name} ({format_score(best.score)}).")
    else:
        lines.append("A selection score is unavailable for this evaluation.")
    if len(ranking) > 1:
        name, second = ranking[1]
        lines.append(f"Runner-up — {name} ({format_score(second.score)}), gap {format_score(best.score - second.score)}.")
    if result.note:
        lines.append("The local workbook records a run-level warning or failure.")

    ranked = dict(ranking)
    rows = []
    for name, trials in result.methods.items():
        best = ranked.get(name)
        failures = sum(trial.score is None for trial in trials)
        notes = sum(bool(trial.note) for trial in trials if trial.score is not None)
        rows.append((name, format_score(best.score) if best else "Unavailable", len(trials), failures, notes))
    lines.extend(["", *table(("Method", "Best score", "Tried", "Failed", "Scored with notes"), rows)])
    if result.holdout is not None:
        lines.extend(holdout_lines(result.holdout))
    elif result.mode == CLASSIFICATION:
        lines.extend(["", "Held-out evaluation is unavailable for this run."])
    return lines


def holdout_lines(holdout):
    rows = [
        ("Training rows", holdout["train_rows"]),
        ("Held-out rows", holdout["test_rows"]),
        ("Correct predictions", holdout["correct"]),
        ("Incorrect predictions", holdout["incorrect"]),
        ("Accuracy", format_score(holdout["correct"] / holdout["test_rows"])),
        ("Majority-class baseline accuracy", format_score(holdout["majority_correct"] / holdout["test_rows"])),
        ("Held-out rows with the same features as a training row", holdout["test_rows_also_in_train"]),
        ("Macro F1", format_score(holdout["f1"])),
    ]
    interval = "Unavailable"
    if holdout["f1_lower"] is not None and holdout["f1_upper"] is not None:
        interval = (f"[{format_score(holdout['f1_lower'])}, {format_score(holdout['f1_upper'])}] "
                    f"({holdout['confidence']:.0%}, {holdout['bootstrap_repeats']:,} resamples)")
    rows.append(("Macro F1 bootstrap interval", interval))
    classes = ((index, *counts) for index, (_, *counts) in enumerate(holdout["classes"], start=1))
    return ["", "### Held-out evaluation of the selected model", "",
            *table(("Measure", "Value"), rows), "",
            "The bootstrap resamples held-out rows within each true class with the fitted model fixed.", "",
            "Class numbers follow the row order in the workbook's per-class table.", "",
            *table(("Class number", "Held-out rows", "Correct", "False negatives", "False positives"), classes)]


def make_analysis_archive(results, depth):
    """Return an editable summary and both prompts, ready for the save dialog."""
    lines = ["# UC_AutoMaiL tabular evaluation summary", "",
             f"UC_AutoMaiL {__version__}. Search depth — {depth}. Workflow seed — {SEED}.",
             "Each learning mode uses its own metric and evaluation conditions."]
    audit = next((result.input_audit for result in results if result.input_audit is not None), None)
    if audit is not None:
        lines.extend(audit_lines(audit))
    for result in results:
        lines.extend(comparison_lines(result))
    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("evaluation-summary.md", "\n".join(lines) + "\n")
        for language in ("ja", "en"):
            name = f"ai-analysis-{language}.txt"
            archive.writestr(name, (PROMPTS / name).read_bytes())
    return payload.getvalue()
