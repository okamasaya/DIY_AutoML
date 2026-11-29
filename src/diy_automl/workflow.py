from .data import load_csv
from .deep_learning import backend_adapter, check_backend
from .reporting import file_sha256, prepare,save,fail,summary,write_json
from .sl_compute import limit_sl_threads, sl_compute_settings, sl_compute_summary
from . import supervised,clustering

def run_csv(csv,target,output,methods=("sl","ul","dl"),seed=42,epochs=100,split_seed=None,training_seed=None,
            *, tree_max_depth=None, tree_max_depths=None, cpu_threads=None, forest_jobs=None,
            dl_backend=None, expected_input_sha256=None, bp_summary=False):
    if isinstance(methods,str): methods=(methods,)
    if not methods or set(methods)-{"sl","ul","dl"}: raise ValueError("Unknown methods")
    if bp_summary and tuple(methods) != ("dl",):
        raise ValueError("The BP neural-network report requires only the dl method")
    settings = dict(csv=str(csv),target=target,methods=list(methods),seed=seed,epochs=epochs,
                    split_seed=split_seed,training_seed=training_seed)
    if dl_backend is not None and "dl" not in methods:
        raise ValueError("DL backend selection requires the dl method")
    if "dl" in methods:
        dl_backend = check_backend("tensorflow" if dl_backend is None else dl_backend)
        settings.update(dl_backend=dl_backend, model=backend_adapter(dl_backend).MODEL_CONFIG)
    if bp_summary:
        settings.update(bp_summary=True, bootstrap_repeats=1000, bootstrap_seed=43, confidence=.95)
    depth_options = supervised.tree_depth_settings(tree_max_depth, tree_max_depths)
    compute_options = sl_compute_settings(cpu_threads, forest_jobs)
    if depth_options and "sl" not in methods:
        raise ValueError("Tree depth settings require the sl method")
    if compute_options and "sl" not in methods:
        raise ValueError("CPU settings require the sl method")
    settings.update(depth_options)
    settings.update(compute_options)
    model_options = supervised.sl_model_options(settings)
    out,m=prepare(output,2,settings)
    try:
        if expected_input_sha256 is not None and m["input_sha256"] != expected_input_sha256:
            raise ValueError("抽出CSVが点検後に変更されました。もう一度抽出と再点検を行ってください。")
        d=load_csv(csv,target,target_as_text=bp_summary)
        if expected_input_sha256 is not None and file_sha256(csv) != expected_input_sha256:
            raise ValueError("抽出CSVが読み取り中に変更されました。もう一度抽出と再点検を行ってください。")
        sheets={}; arrays={"features":d.X,"target":d.y}
        m.update(classes=d.classes,features=d.feature_names,
            protocol={"sl":"Exploratory fixed holdout; scaler fitted only on training samples",
                      "ul":"Full-data structural analysis; 54 candidates, no automatic selection",
                      "dl":"MLP32-16-8 relu/softmax; Adam .001; sparse categorical crossentropy; batch16; training-seeded shuffle; see model settings"},
            sl_models={name:repr(model.get_params()) for name,model in
                       supervised.candidates(seed, **model_options)})
        for method in methods:
            if method=="dl":
                from .deep_learning import run
                result,history,a=run(d.X,d.y,seed,split_seed,training_seed,epochs,dl_backend=dl_backend)
                sheets["DL_Result"]=result; sheets["DL_History"]=history
            else:
                if method=="sl":
                    with limit_sl_threads(settings):
                        result,a=supervised.run(d.X,d.y,seed,**model_options)
                else:
                    result,a=clustering.run(d.X,d.y,seed)
                sheets[f"{method.upper()}_Result"]=result
            arrays.update({f"{method}_{k}":v for k,v in a.items()})
        sheets["Summary"]=summary([("Purpose","Exploratory comparison; no combined SL/UL/DL ranking"),
                    ("UL uncertainty","Pointwise Silhouette SD/SE are not seed variability or confidence intervals"),
                    ("Data","Bundled datasets are development data, not unseen external validation"),
                    *supervised.tree_depth_summary(settings), *sl_compute_summary(settings)])
        if not bp_summary:
            return save(out,m,sheets,arrays)

        from .bp_evaluation import BP_REPORT, summarize_neural_evaluation, write_bp_report

        result = summarize_neural_evaluation(d, arrays, sheets["DL_Result"].iloc[0], m)
        save(out,m,sheets,arrays,finalize=False)
        write_bp_report(out, result, sheets)
        m["bp_summary"] = result
        m["artifacts"][BP_REPORT] = file_sha256(out / BP_REPORT)
        m["status"] = "completed"
        write_json(out / "manifest.json", m)
        return out
    except Exception as e: fail(out,m,e); raise
