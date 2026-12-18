"""Post-opening diagnostics for rounds 6/7 (not part of the fixed scoring).

1. Rate of p < 0.05 by condition for (a) duplicate-sensor consistency (GLS
   residual chi-square) and (b) the API's constraint p-value, exact and soft.
2. A007: does rescaling each constraint row first reproduce A005?
3. A018: standardized residual covariance eigenvalues versus the tolerance.
Usage: python diagnose.py <scoring_dir>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2
import uc_automail as uc

base = Path(sys.argv[1])
SENS = ("i_a_A", "i_b_A", "v_a_V", "v_b_V")


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


for n, tau in ((6, 0.18849063378945227), (7, 0.34765788728395314)):
    d = base / f"round{n}"
    ref = {r["trial_id"]: r for r in read(d / "reference.csv")}
    if n == 6:
        rows = read(d / "public/sensor_correlation.csv")
        prof = {None: [[float(r[s]) for s in SENS] for r in rows]}
    else:
        prof = json.loads((d / "public/correlation_profiles.json").read_text(encoding="utf-8"))
    acc = defaultdict(lambda: defaultdict(list))
    for row in read(d / "public/observations.csv"):
        idx = [k for k, s in enumerate(SENS) if row[s].strip()]
        y = np.array([float(row[SENS[k]]) for k in idx])
        sd = np.array([float(row["sd_" + SENS[k]]) for k in idx])
        H = np.array([(1.0, 0.0) if k < 2 else (0.0, 1.0) for k in idx])
        cf = cho_factor(np.array(prof[row.get("correlation_profile")])[np.ix_(idx, idx)], lower=True)
        W, z = H / sd[:, None], y / sd
        KW = cho_solve(cf, W)
        S = np.linalg.inv(W.T @ KW)
        S = (S + S.T) / 2
        x = S @ (KW.T @ z)
        a = acc[ref[row["trial_id"]]["condition"]]
        if len(idx) > 2:
            e = z - W @ x
            a["sensor"].append(chi2.sf(float(e @ cho_solve(cf, e)), len(idx) - 2))
        A = [[-float(row["r_nominal_ohm"]), 1.0]]
        a["exact"].append(uc.fit_linear_constraints(x, S, A, [0.0])["p_value"])
        a["soft"].append(uc.fit_linear_constraints(x, S, A, [0.0], constraint_covariance=[[tau**2]])["p_value"])
    print(f"round {n}: share with p<0.05   sensor(n)      exact   soft")
    for c in sorted(acc):
        a = acc[c]
        f = lambda k: np.mean(np.array(a[k]) < 0.05) if a[k] else float("nan")  # noqa: E731
        print(f"  {c:22s} n={len(a['exact']):4d}  {f('sensor'):.3f} ({len(a['sensor'])})   {f('exact'):.3f}   {f('soft'):.3f}")

cases = {c["case_id"]: c for c in json.loads((base / "round7/public/api_cases.json").read_text(encoding="utf-8-sig"))["cases"]}


def call(c, scale=False):
    A, b = np.array(c["constraint_matrix"], float), np.array(c["constraint_target"], float)
    if scale:
        m = np.abs(A).max(axis=1)
        A, b = A / m[:, None], b / m
    return uc.fit_linear_constraints(c["observations"], c["covariance"], A, b)


r5 = call(cases["A005"])
for k in ("A005", "A007", "A015", "A016"):
    r = call(cases[k], True)
    print(k, "prescaled max relative gap to A005:",
          max(float(np.max(np.abs(np.asarray(r[q]) / np.asarray(r5[q]) - 1))) for q in ("estimate", "covariance", "chi_square")))
c = cases["A018"]
M = np.array(c["constraint_matrix"]) @ np.linalg.cholesky(np.array(c["covariance"]))
s = M / np.linalg.norm(M, axis=1)[:, None]
ev = np.linalg.eigvalsh(s @ s.T)
sv = np.linalg.svd(s, compute_uv=False)
print("A018 eigenvalues", ev, "tolerance", 2 * np.finfo(float).eps * ev.max(), "squared singular values", sv**2)
