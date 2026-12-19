import argparse
from datetime import datetime,timezone
from importlib import import_module
import json
import sys
from . import __version__
from .workflow import run_csv
from .selection_workflow import select_csv
from .clustering_repeat_workflow import repeat_clustering_csv
from .deep_learning import DL_BACKENDS
from .dl_contract import MissingOptionalDependency
from .deep_learning_repeat_workflow import repeat_deep_learning_csv
from .clustering_subsample_workflow import subsample_clustering_csv
from .tuning_workflow import tune_csv
from .excel_report import render_excel_report
from .uncertainty_workflow import evaluate_uncertainty
from .sl_ranking import rank_sl_csv
from .sl_uncertainty_audit import audit_sl_uncertainty
from .annealing_workflow import annealing_check_csv
from .data_audit import audit_data_csv, prepare_bp_csv
from .data_conversion import FORMATS, TYPE_MODES
from .data_extract import extract_data, extraction_settings, read_extraction_recipe
from .data_extract import OUTPUT_FORMATS as EXTRACTION_FORMATS
from .report_figures import CHART_MODES
from .run_progress import MODES as PROGRESS_MODES
from .sl_compute import sl_compute_settings
from .supervised import METRICS, TREE_MODELS, candidates, tree_depth_settings

_ON_DEMAND_HANDLERS = {
    "compare-dl-backends": (".dl_backend_comparison", "compare_dl_backends_csv"),
    "kalman-track": (".kalman_workflow", "kalman_track_csv"),
    "forecast-series": (".series_forecast_workflow", "forecast_series_csv"),
    "forecast-horizons": (".series_horizons_workflow", "forecast_horizons_csv"),
    "backtest-series": (".series_backtest_workflow", "backtest_series_csv"),
    "backtest-horizons": (".series_backtest_workflow", "backtest_horizons_csv"),
    "impute-series": (".series_imputation_workflow", "impute_series_csv"),
    "forecast-markov": (".series_markov_workflow", "forecast_markov_csv"),
    "prepare-root": (".root_prepare", "prepare_root_data"),
    "stream-classify": (".stream_classification", "stream_classify"),
    "transform-coordinates": (".physics.coordinate_csv", "transform_coordinates_csv"),
    "ekf-benchmark": (".ekf_benchmark", "run_ekf_benchmark"),
    "ukf-benchmark": (".ekf_benchmark", "run_ukf_benchmark"),
    "particle-benchmark": (".ekf_benchmark", "run_particle_benchmark"),
    "gnn-compare": (".graph_classification", "classify_graph_nodes"),
}

def add_supervised_options(parser):
    parser.add_argument("--tree-max-depth", type=int, metavar="N",
                        help="Set a shared depth limit for Decision Tree and each Random Forest tree")
    parser.add_argument("--decision-tree-max-depth", type=int, metavar="N",
                        help="Set the Decision Tree depth limit, overriding --tree-max-depth")
    parser.add_argument("--random-forest-max-depth", type=int, metavar="N",
                        help="Set the depth limit for each Random Forest tree, overriding --tree-max-depth")
    parser.add_argument("--cpu-threads", type=int, metavar="N",
                        help="Limit native BLAS/OpenMP pools during supervised fitting and prediction")
    parser.add_argument("--forest-jobs", type=int, metavar="N",
                        help="Set Random Forest worker count; use -1 for all joblib-visible CPUs")


def main():
    parser=argparse.ArgumentParser(description="UC_AutoMaiL model comparison and uncertainty evaluation")
    parser.add_argument("--version", action="version", version=f"UC_AutoMaiL {__version__}")
    sub=parser.add_subparsers(dest="command",required=True)
    workflows = (
        ("run", "Evaluate the selected supervised, clustering, or neural-network methods"),
        ("select", "Rank classifiers by cross-validation and evaluate the selected model on a holdout"),
        ("repeat-ul", "Measure clustering stability across random seeds"),
        ("repeat-dl", "Repeat neural-network training with different training seeds"),
        ("subsample-ul", "Measure clustering stability across subsamples"),
        ("tune", "Tune classifier hyperparameters and report held-out performance"),
    )
    for command, summary in workflows:
        p = sub.add_parser(command, help=summary, description=summary)
        p.add_argument("--csv",required=True); p.add_argument("--target",required=True)
        p.add_argument("--output",default=None)
        if command in ("run","select","tune"):
            p.add_argument("--seed",type=int,default=42)
            add_supervised_options(p)
        if command=="run":
            p.add_argument("--methods",nargs="+",choices=["sl","ul","dl"],default=["sl","ul","dl"])
            p.add_argument("--epochs",type=int,default=100)
            p.add_argument("--split-seed",type=int); p.add_argument("--training-seed",type=int)
            p.add_argument("--dl-backend", choices=DL_BACKENDS,
                           help="Framework for the dl method (default: tensorflow)")
        elif command in ("select","tune"):
            p.add_argument("--metric",choices=["Accuracy","Precision","Recall","F1"],default="F1")
            p.add_argument("--bootstrap-repeats",type=int,default=1000)
            p.add_argument("--progress", choices=PROGRESS_MODES, default="off",
                           help="Show progress on stderr, save a log and Excel sheet, or both")
            if command=="select":
                grouping=p.add_mutually_exclusive_group()
                grouping.add_argument("--group-column",help="Keep all rows with the same ID together and exclude this column from features")
                grouping.add_argument("--group-identical",action="store_true",help="Keep exactly matching numeric inputs together")
                grouping.add_argument("--time-column",help="Use ISO 8601 observation dates for chronological selection and holdout")
            if command=="tune":
                p.add_argument("--bootstrap-seed",type=int,default=43)
                p.add_argument("--confidence",type=float,default=.95)
        elif command=="repeat-dl":
            p.add_argument("--training-seeds",nargs="+",type=int,default=list(range(42,52)))
            p.add_argument("--split-seed",type=int,default=42)
            p.add_argument("--epochs",type=int,default=100)
            p.add_argument("--batch-size",type=int,default=16)
            p.add_argument("--dl-backend", choices=DL_BACKENDS, default="tensorflow")
        elif command=="subsample-ul":
            p.add_argument("--sample-seeds",nargs="+",type=int,default=list(range(42,52)))
            p.add_argument("--fraction",type=float,default=.8)
            p.add_argument("--model-seed",type=int,default=42)
            p.add_argument("--clusters",nargs="+",type=int,default=list(range(2,11)))
            p.add_argument("--min-overlap",type=int,default=10)
        else: p.add_argument("--seeds",nargs="+",type=int,default=list(range(42,52)))
    p = sub.add_parser("compare-dl-backends", help="Compare TensorFlow and PyTorch on shared CPU training inputs")
    p.add_argument("--csv", required=True)
    p.add_argument("--target", default="target")
    p.add_argument("--output", default=None)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--training-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shift", action="append", default=[], metavar="FEATURE=OFFSET")
    p=sub.add_parser("rank-sl",help="Rank the five fixed classifiers on shared repeated cross-validation")
    p.add_argument("--csv",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--output",default=None)
    p.add_argument("--seed",type=int,default=42,help="Seed for data partitions")
    p.add_argument("--model-seed",type=int,default=42,help="Fixed model seed across CV repeats")
    add_supervised_options(p)
    p.add_argument("--cv-repeats",type=int,default=5)
    p.add_argument("--metric",choices=METRICS,default="F1")
    p.add_argument("--comparison-fraction",type=float,default=0.0,
                   help="Share of the non-test pool reserved for a separate paired comparison")
    p.add_argument("--bootstrap-repeats",type=int,default=1000)
    p.add_argument("--bootstrap-seed",type=int,default=43)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--shift",action="append",default=[],metavar="FEATURE=OFFSET",
                   help="Hypothetical constant test input offset for the selected model, repeatable")
    p=sub.add_parser("annealing-check",help="Compare CPU simulated annealing and random feature subset search")
    p.add_argument("--csv",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--output",default=None)
    p.add_argument("--seed",type=int,default=42,help="Seed for data partitions")
    p.add_argument("--model",choices=[name for name, _ in candidates()],default="SVM")
    p.add_argument("--model-seed",type=int,default=42)
    add_supervised_options(p)
    p.add_argument("--cv-repeats",type=int,default=2)
    p.add_argument("--metric",choices=METRICS,default="F1")
    p.add_argument("--budget",type=int,default=32,help="Maximum distinct subsets per search arm")
    p.add_argument("--max-features",type=int,help="Maximum columns in searched subsets")
    p.add_argument("--search-seed",type=int,default=44)
    p.add_argument("--initial-temperature",type=float,default=.03)
    p.add_argument("--final-temperature",type=float,default=.002)
    p.add_argument("--exhaustive",action="store_true",help="Add an exhaustive check for a small subset space")
    p.add_argument("--bootstrap-repeats",type=int,default=1000)
    p.add_argument("--bootstrap-seed",type=int,default=43)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--shift",action="append",default=[],metavar="FEATURE=OFFSET",
                   help="Hypothetical constant test input offset, repeatable")
    p=sub.add_parser("audit-data",help="Inspect a CSV and record evaluation context before training")
    p.add_argument("--csv",required=True)
    p.add_argument("--output",default=None)
    p.add_argument("--target",help="Class label column")
    p.add_argument("--id-column",help="Identifier used to count groups")
    p.add_argument("--time-column",help="Timestamp column containing ISO 8601 values")
    p.add_argument("--prediction-goal",help="What will be predicted")
    p.add_argument("--prediction-time",help="When a prediction would be made")
    p.add_argument("--row-unit",help="What one input row represents")
    p.add_argument("--label-source",help="How the class labels were obtained")
    p.add_argument("--convert",action="append",choices=FORMATS,default=[],
                   help="Export to a binary format after auditing, repeatable")
    p.add_argument("--conversion-types",choices=TYPE_MODES,default="preserve",
                   help="Preserve CSV text or convert eligible numeric feature columns exactly")
    p=sub.add_parser("prepare-bp",help="Create a Japanese data audit and optionally save a compressed working copy")
    p.add_argument("--csv",required=True,help="Input CSV file")
    p.add_argument("--target",help="Column containing the reference labels")
    p.add_argument("--compress",action="store_true",help="Also save a compressed Parquet working copy")
    p.add_argument("--output",default=None,help="New directory for the audit results")
    p=sub.add_parser("bp-preview",help="Open the Japanese desktop preview for CSV selection and data auditing")
    p.add_argument("--csv",help="CSV file to select at startup")
    p.add_argument("--output-dir",default="runs/bp-preview",help="Parent directory for audit results")
    p = sub.add_parser("bp-desktop", help="Open the GUI edition (formerly BP) for model comparison and time-series analysis")
    p.add_argument("--csv", help="CSV file to load at startup")
    p.add_argument("--output-dir", help="Parent directory for evaluation results")
    p=sub.add_parser("extract-data",help="Select columns from a CSV, Parquet, DuckDB or ROOT file")
    p.add_argument("--source",required=True,help="Path to a .csv, .parquet, .duckdb or .root file")
    p.add_argument("--tree", help="TTree or TNtuple object path for a ROOT file, optionally including its cycle")
    columns = p.add_mutually_exclusive_group(required=True)
    columns.add_argument("--columns",nargs="+",metavar="COLUMN",help="Output columns in the requested order")
    columns.add_argument("--recipe",metavar="JSON",help="JSON file with columns and optional csv, parquet or duckdb format")
    p.add_argument("--output-format", choices=EXTRACTION_FORMATS, help="Format to write (default: CSV or the recipe format)")
    p.add_argument("--where",action="append",nargs=3,default=[],metavar=("COLUMN", "OP", "VALUE"),
                   help="Filter Parquet or DuckDB using eq, ne, lt, le, gt or ge. Repeat to apply all conditions.")
    p.add_argument("--limit",type=int,help="Maximum output rows in source order")
    p.add_argument("--output",default=None)
    p = sub.add_parser("prepare-root", help="Select entries and compute columns with ROOT RDataFrame")
    p.add_argument("--source", required=True, help="Path to an existing local ROOT file")
    p.add_argument("--tree", required=True, help="TTree or TNtuple object path and optional cycle")
    p.add_argument("--columns", required=True, nargs="+", metavar="COLUMN", help="Columns to save in the output TTree")
    p.add_argument("--define", dest="definitions", action="append", nargs=2, default=[], metavar=("COLUMN", "EXPRESSION"),
                   help="Define a column with a ROOT C++ expression before filtering. Repeat to add more columns.")
    p.add_argument("--filter", dest="filters", action="append", default=[], metavar="EXPRESSION",
                   help="Filter with a ROOT C++ expression. Repeat to require all filters.")
    p.add_argument("--output", default=None, help="New output directory for data.root and the manifest")
    p = sub.add_parser("stream-classify", help="Train and evaluate on batches from a Parquet or ROOT file")
    p.add_argument("--source", required=True, help="Path to a .parquet or .root file")
    p.add_argument("--target", required=True, help="Classification label column")
    p.add_argument("--features", required=True, nargs="+", metavar="COLUMN", help="Numeric feature columns")
    p.add_argument("--group-column", help="Keep rows with the same ID together in training or holdout")
    p.add_argument("--batch-rows", type=int, default=8192, help="Maximum rows per batch (default: 8192)")
    p.add_argument("--holdout-percent", type=int, default=20, help="Expected holdout share (default: 20%%)")
    p.add_argument("--seed", type=int, default=42, help="Split and model seed (default: 42)")
    p.add_argument("--epochs", type=int, default=3, help="Passes over training rows (default: 3)")
    p.add_argument("--tree", help="TTree or TNtuple path for a ROOT source, optionally including its cycle")
    p.add_argument("--rdataframe", action="store_true", help="Prepare a ROOT source with CERN PyROOT")
    p.add_argument("--define", dest="definitions", action="append", nargs=2, default=[], metavar=("COLUMN", "EXPRESSION"),
                   help="Add a derived column before filtering with RDataFrame")
    p.add_argument("--filter", dest="filters", action="append", default=[], metavar="EXPRESSION",
                   help="Select entries with RDataFrame")
    p.add_argument("--save-prepared", choices=("csv", "parquet", "root"),
                   help="Also save the selected data. ROOT output requires --rdataframe.")
    p.add_argument("--output", default=None, help="New output directory for the report and manifest")
    report_summary = "Build an Excel report from a saved evaluation"
    p = sub.add_parser("report", help=report_summary, description=report_summary)
    p.add_argument("--run",dest="source",required=True)
    p.add_argument("--output",default=None)
    p.add_argument("--csv",default=None)
    p.add_argument("--max-models",type=int,default=3)
    p.add_argument("--charts",choices=CHART_MODES,default="summary",help="Copy numerical results or add summary or detailed charts")
    p=sub.add_parser("uncertainty",help="Evaluate fixed-model metric sampling uncertainty from a saved classification run")
    p.add_argument("--run",dest="source",required=True)
    p.add_argument("--output",default=None)
    p.add_argument("--csv",default=None,help="Original hash-matching CSV if a historical run lacks target labels")
    p.add_argument("--bootstrap-repeats",type=int,default=1000)
    p.add_argument("--bootstrap-seed",type=int,default=43)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--resampling",choices=["stratified","ordinary"],default="stratified")
    p=sub.add_parser("audit-uncertainty",help="Audit statistical uncertainty, numerical effects and test input offsets")
    p.add_argument("--run",dest="source",required=True,help="Completed rank-sl output")
    p.add_argument("--csv",required=True,help="Original hash-matching CSV")
    p.add_argument("--output",default=None)
    p.add_argument("--shift",action="append",default=[],metavar="FEATURE=OFFSET",
                   help="Hypothetical constant test input offset, repeatable")
    p = sub.add_parser("kalman-track", help="Track one numeric series and evaluate one-step forecasts")
    p.add_argument("--csv", required=True)
    p.add_argument("--time-column", required=True, help="Strictly increasing numeric schedule")
    p.add_argument("--observation-column", required=True, help="Observed scalar value, blank if missing")
    p.add_argument("--observation-sd", required=True, type=float, help="Measurement standard deviation")
    p.add_argument("--process-noise", required=True, type=float, help="White acceleration noise spectral density")
    p.add_argument("--initial-rate", type=float, default=0.0)
    p.add_argument("--initial-rate-sd", type=float, default=1.0)
    p.add_argument("--acceleration-column", help="Known acceleration from this time to the next time")
    p.add_argument("--reference-column", help="Optional state reference used only for evaluation")
    p.add_argument("--pilot-rows", type=int, help="Number of initial scheduled rows used to choose a forecast method")
    p.add_argument("--min-rmse-gain", type=float, help="Required relative RMSE improvement over the last observation (0 to 1)")
    p.add_argument("--compact-report", action="store_true", help="Keep summary worksheets and save the full trace only in NPZ")
    p.add_argument("--output", default=None)
    for name, help_text in (
        ("forecast-series", "Select a model and forecast the next observation of one ordered series"),
        ("forecast-horizons", "Compare several forecast steps from common origins"),
        ("backtest-series", "Repeat selection and evaluation on nonoverlapping chronological holdouts"),
        ("backtest-horizons", "Compare forecast steps across nonoverlapping chronological holdouts"),
    ):
        p = sub.add_parser(name, help=help_text)
        if name == "forecast-horizons":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--csv")
            source.add_argument("--imputation-run", help="Verified output directory from impute-series")
        else:
            p.add_argument("--csv", required=True)
        p.add_argument("--time-column", required=name != "forecast-horizons")
        p.add_argument("--value-column", required=name != "forecast-horizons")
        if name.startswith("backtest-"):
            p.add_argument("--window-rows", type=int, required=True, help="Held-out observations in each window")
            p.add_argument("--windows", type=int, default=3)
        else:
            p.add_argument("--holdout-rows", type=int, help="Final observations to hold out (default: 20%% rounded up)")
        if name.endswith("-horizons"):
            p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5], help="Forecast steps (default: 1 3 5)")
            p.add_argument("--interval-method", choices=("empirical", "adaptive"), default="empirical",
                           help="Update empirical interval widths from completed paths when adaptive")
            p.add_argument("--selection-tolerance", type=float,
                           help="Optional relative RMSE tolerance for paired model-selection evidence (0 to 1)")
        p.add_argument("--models", metavar="MODEL", nargs="+",
                       help="Candidates: kalman, trend, ar, seasonal, ses, seasonal_drift, ar_anneal, ar_random, "
                            "moving_average, ma, arma, arima, sarima, ets, theta, croston, lag_gbr. "
                            "Use expanded alone for a wider search (requires the forecast extra).")
        p.add_argument("--season-length", type=int, help="Observations per seasonal cycle, e.g. 12 for monthly observations")
        p.add_argument("--ar-order", type=int, help="Order of the autoregression")
        p.add_argument("--transform", choices=("identity", "log"), default="identity")
        p.add_argument("--min-rmse-gain", type=float, default=.05)
        p.add_argument("--lag-max", type=int, help="Largest candidate lag for sparse AR")
        p.add_argument("--lag-budget", type=int, default=16, help="Distinct lag subsets per search")
        p.add_argument("--lag-seed", type=int, default=42)
        p.add_argument("--output", default=None)
    p = sub.add_parser("impute-series", help="Fill bounded gaps and compare imputation on historical observations")
    p.add_argument("--csv", required=True)
    p.add_argument("--time-column", required=True)
    p.add_argument("--value-column", required=True)
    p.add_argument("--method", default="linear", help="linear, pchip, or regression")
    p.add_argument("--max-gap", type=int, default=2, help="Maximum number of consecutive interior gaps to fill")
    schedule = p.add_mutually_exclusive_group()
    schedule.add_argument("--frequency", help="Expected ISO timestamp frequency, e.g. D, h, or MS")
    schedule.add_argument("--calendar", type=str.upper, choices=("XTKS",), help="Use Tokyo Stock Exchange daily sessions")
    p.add_argument("--season-length", type=int, help="Optional period in observation slots for regression")
    p.add_argument("--evaluation-rows", type=int, default=0, help="Compare imputation over this many recent target slots")
    p.add_argument("--gap-length", type=int, default=1, help="Consecutive observations to mask per evaluation origin")
    p.add_argument("--horizon", type=int, default=1, help="Forecast steps when comparing imputation methods")
    p.add_argument("--as-available", action="store_true", help="Freeze each repair when its next real observation arrives")
    p.add_argument("--output", default=None)
    p = sub.add_parser("forecast-markov", help="Forecast the probabilities of observed categorical states")
    p.add_argument("--csv", required=True)
    p.add_argument("--time-column", required=True)
    p.add_argument("--state-column", required=True)
    schedule = p.add_mutually_exclusive_group()
    schedule.add_argument("--frequency", help="Expected ISO timestamp frequency, e.g. D, h, or MS")
    schedule.add_argument("--calendar", type=str.upper, choices=("XTKS",), help="Use Tokyo Stock Exchange daily sessions")
    p.add_argument("--horizons", type=int, nargs="+", default=(1, 3, 5), help="Forecast steps (default: 1 3 5)")
    p.add_argument("--holdout-rows", type=int, help="Final observation slots to assess (default: 20%% rounded up)")
    p.add_argument("--output", default=None)
    p = sub.add_parser("transform-coordinates", help="Apply a rigid coordinate transform to three CSV columns")
    p.add_argument("--csv", required=True)
    p.add_argument("--columns", nargs=3, default=("x", "y", "z"), metavar=("X", "Y", "Z"))
    p.add_argument("--output-columns", nargs=3, metavar=("X", "Y", "Z"),
                   help="Names to append (default: add _transformed to the input column names)")
    p.add_argument("--source-frame", required=True)
    p.add_argument("--target-frame", required=True)
    p.add_argument("--unit", required=True, help="Shared coordinate unit, e.g. m (recorded without rescaling)")
    rotation = p.add_mutually_exclusive_group(required=True)
    rotation.add_argument("--quaternion", type=float, nargs=4, metavar="Q")
    rotation.add_argument("--rotation-matrix", type=float, nargs=9, metavar="R", help="3 by 3, in row order")
    p.add_argument("--quaternion-order", choices=("xyzw", "wxyz"), help="Component order (default: xyzw)")
    p.add_argument("--translation", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    p.add_argument("--kind", choices=("point", "vector"), default="point",
                   help="Points use rotation and translation. Vectors use rotation (default: point)")
    p.add_argument("--output", default=None, help="New output directory for the CSV and manifest")
    for name, help_text in (
        ("ekf-benchmark", "Evaluate the extended Kalman filter on two simulated nonlinear models"),
        ("ukf-benchmark", "Compare EKF and UKF on the same simulated nonlinear trajectories"),
        ("particle-benchmark", "Compare a bootstrap particle filter with EKF and UKF on shared trajectories"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--steps", type=int, default=50)
        p.add_argument("--trajectories", type=int, default=32, help="Independent trajectories per model")
        if name == "particle-benchmark":
            p.add_argument("--particles", type=int, default=256)
        p.add_argument("--output", default=None)
    p = sub.add_parser("gnn-compare", help="Compare GCN and logistic regression on labeled nodes of a known graph")
    p.add_argument("--nodes", required=True, help="Headerless TSV: node ID, numeric features, class label")
    p.add_argument("--edges", required=True, help="Headerless TSV of pairs of known node IDs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-per-class", type=int, default=20)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--hidden-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--output", default=None)
    args=vars(parser.parse_args()); command=args.pop("command")
    if command == "forecast-horizons":
        columns = (args["time_column"], args["value_column"])
        if args["csv"] is not None and not all(columns):
            sub.choices[command].error("--csv requires --time-column and --value-column")
        if args["imputation_run"] is not None and any(column is not None for column in columns):
            sub.choices[command].error("--imputation-run uses the time and value columns from its manifest")
    if command == "extract-data":
        recipe = args.pop("recipe")
        try:
            if recipe is not None:
                options = read_extraction_recipe(recipe)
                args["columns"] = options["columns"]
                args["output_format"] = args["output_format"] or options["output_format"]
            args["output_format"] = args["output_format"] or "csv"
            extraction_settings(args["source"], args["columns"], args["where"], args["limit"],
                                output_format=args["output_format"], tree=args["tree"])
        except (OSError, ValueError) as error:
            sub.choices[command].error(str(error))
    if "tree_max_depth" in args:
        individual_depths = (args.pop("decision_tree_max_depth"), args.pop("random_forest_max_depth"))
        overrides = {model: depth for model, depth in zip(TREE_MODELS, individual_depths) if depth is not None}
        try:
            args.update(tree_depth_settings(args["tree_max_depth"], overrides))
            args.update(sl_compute_settings(args["cpu_threads"], args["forest_jobs"]))
        except ValueError as error:
            parser.error(str(error))
    if command=="bp-preview":
        from .bp_preview import launch_preview

        try:
            launch_preview(**args)
        except RuntimeError as error:
            parser.exit(2, f"{error}\n")
        return
    if command == "bp-desktop":
        try:
            from .bp_desktop import launch_desktop
        except ModuleNotFoundError as error:
            if error.name == "PySide6":
                parser.exit(2, 'BP デスクトップを使うには、python -m pip install "uc-automail[bp-desktop]" を実行してください。\n')
            raise
        raise SystemExit(launch_desktop(**args))
    if args["output"] is None: args["output"]="runs/"+command+"-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    handlers={
        "run":run_csv,"select":select_csv,"repeat-ul":repeat_clustering_csv,
        "repeat-dl":repeat_deep_learning_csv,"subsample-ul":subsample_clustering_csv,
        "tune":tune_csv,"rank-sl":rank_sl_csv,"report":render_excel_report,
        "uncertainty":evaluate_uncertainty,"audit-uncertainty":audit_sl_uncertainty,
        "annealing-check":annealing_check_csv,"audit-data":audit_data_csv,"extract-data":extract_data,
        "prepare-bp":prepare_bp_csv,
    }
    if command in _ON_DEMAND_HANDLERS:
        module, function = _ON_DEMAND_HANDLERS[command]
        handler = getattr(import_module(module, __package__), function)
    else:
        handler = handlers[command]
    try:
        result = handler(**args)
    except (OSError, ValueError, MissingOptionalDependency) as error:
        sub.choices[command].exit(2, f"{sub.choices[command].prog}: error: {error}\n")
    except RuntimeError as error:
        if command not in ("transform-coordinates", "extract-data", "prepare-root", "stream-classify"):
            raise
        sub.choices[command].exit(2, f"{sub.choices[command].prog}: error: {error}\n")
    print(result, flush=True)
    if command in ("select", "forecast-series", "backtest-series"):
        manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
        for warning in (*manifest.get("data_warnings", ()), *manifest.get("interval_warnings", ())):
            context = f" ({warning['scope']}, {warning['model']})" if "scope" in warning else ""
            print(f"warning: {warning['code']}{context}: {warning['count']}. {warning['next_check']}",
                  file=sys.stderr)
    if (command == "audit-data" and args["convert"]) or (command == "prepare-bp" and args["compress"]):
        conversion = json.loads((result / "manifest.json").read_text(encoding="utf-8"))["conversion"]
        if conversion["status"] != "completed":
            parser.exit(2, f"Conversion {conversion['status']}: {conversion['reason']}\n")
