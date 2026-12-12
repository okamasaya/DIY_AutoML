"""Compare UC_AutoMaiL and SciPy with CERN ROOT on shared synthetic inputs."""

import argparse
from array import array
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import cho_solve, cholesky, lstsq

from uc_automail.physics import RigidTransform3D


RANK_CUTOFF = 1e-8


def xyz(vector):
    return [vector.X(), vector.Y(), vector.Z()]


def compare_genvector(root):
    coefficients = np.array([0.1, -0.3, 0.2, 0.9])
    translation = [-2., 0.5, 4.]
    transform = RigidTransform3D.from_quaternion(coefficients, translation)
    data = np.array([[1., -2., 3.], [0., 0., 0.], [-8., 3.2, 0.1], [2., 6., -4.]])
    from_matrix = transform.to_root()
    x, y, z, w = (coefficients / np.linalg.norm(coefficients)).tolist()
    quaternion = root.Math.Quaternion(w, x, y, z)
    from_quaternion = root.Math.Transform3D(
        root.Math.Rotation3D(quaternion), root.Math.XYZVector(*translation),
    )
    expected_points = transform.transform_points(data)
    expected_vectors = transform.transform_vectors(data)
    results = {}
    for name, backend in (("matrix", from_matrix), ("quaternion", from_quaternion)):
        points = np.array([xyz(backend(root.Math.XYZPoint(*row))) for row in data.tolist()])
        vectors = np.array([xyz(backend(root.Math.XYZVector(*row))) for row in data.tolist()])
        np.testing.assert_allclose(points, expected_points, rtol=0, atol=1e-12)
        np.testing.assert_allclose(vectors, expected_vectors, rtol=0, atol=1e-12)
        results[name] = {
            "max_point_absolute_difference": float(np.max(np.abs(points - expected_points))),
            "max_vector_absolute_difference": float(np.max(np.abs(vectors - expected_vectors))),
        }
    return {"positions": len(data), "vectors": len(data), "results": results}


def compare_svd(root, points, expected_rank):
    # A small rotation moves a point by angle x point. Add three translation columns.
    jacobian = np.cross(np.eye(3)[None, :, :], points[:, None, :]).transpose(0, 2, 1)
    translations = np.broadcast_to(np.eye(3), jacobian.shape)
    design = np.concatenate((jacobian, translations), axis=2).reshape(-1, 6)
    coefficients = [0.025, -0.012, 0.03, 0.05, -0.02, 0.01]
    measured = design @ coefficients + 1e-5 * np.cos(np.arange(len(design)))
    scipy_solution, _, scipy_rank, scipy_singular = lstsq(
        design, measured, cond=RANK_CUTOFF, lapack_driver="gelsd",
    )
    np_solution, _, np_rank, np_singular = np.linalg.lstsq(design, measured, rcond=RANK_CUTOFF)
    matrix = root.TMatrixD(*design.shape, array("d", design.ravel()))
    svd = root.TDecompSVD(matrix, RANK_CUTOFF)
    rhs = root.TVectorD(len(measured), array("d", measured))
    if not svd.Solve(rhs):
        raise RuntimeError("ROOT SVD solve failed")
    root_singular = np.array([svd.GetSig()[i] for i in range(design.shape[1])])
    root_rank = np.count_nonzero(root_singular > RANK_CUTOFF * root_singular[0])
    root_solution = np.array([rhs[i] for i in range(design.shape[1])])
    if not root_rank == scipy_rank == np_rank == expected_rank:
        raise ValueError(f"Rank mismatch: ROOT {root_rank}, SciPy {scipy_rank}, NumPy {np_rank}")
    np.testing.assert_allclose(root_singular, scipy_singular, rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(root_singular, np_singular, rtol=1e-8, atol=1e-13)
    fitted = [design @ solution for solution in (root_solution, scipy_solution, np_solution)]
    np.testing.assert_allclose(fitted[0], fitted[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fitted[0], fitted[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(root_solution, scipy_solution, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(root_solution, np_solution, rtol=1e-7, atol=1e-9)
    return {
        "rank": int(root_rank),
        "expected_parameters": design.shape[1],
        "condition_number": float(root_singular[0] / root_singular[-1]) if root_rank == design.shape[1] else None,
        "singular_values": root_singular.tolist(),
        "maximum_coefficient_difference_scipy": float(np.max(np.abs(root_solution - scipy_solution))),
        "rms_residual": {
            name: float(np.sqrt(np.mean((estimate - measured)**2)))
            for name, estimate in zip(("root", "scipy", "numpy"), fitted, strict=True)
        },
    }


def compare_cholesky(root):
    covariance = np.array([[0.09, 0.012, -0.006], [0.012, 0.16, 0.025], [-0.006, 0.025, 0.04]])
    residual = [0.04, -0.08, 0.02]
    factor = cholesky(covariance)
    reference = cho_solve((factor, False), residual)
    matrix = root.TMatrixDSym(3, array("d", covariance.ravel()))
    chol = root.TDecompChol(matrix)
    rhs = root.TVectorD(3, array("d", residual))
    if not chol.Solve(rhs):
        raise RuntimeError("ROOT Cholesky solve failed")
    solved = np.array([rhs[i] for i in range(3)])
    upper = chol.GetU()
    root_factor = np.array([[upper[i][j] for j in range(3)] for i in range(3)])
    np.testing.assert_allclose(root_factor, factor, rtol=0, atol=1e-12)
    np.testing.assert_allclose(solved, reference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(solved, np.linalg.solve(covariance, residual), rtol=0, atol=1e-12)
    return {
        "max_factor_absolute_difference": float(np.max(np.abs(root_factor - factor))),
        "max_solution_absolute_difference": float(np.max(np.abs(solved - reference))),
        "squared_mahalanobis_distance": float(solved @ residual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path to a new JSON report")
    args = parser.parse_args()
    try:
        import ROOT
    except ModuleNotFoundError as error:
        if error.name == "ROOT":
            parser.exit(2, "Run this comparison in an environment with PyROOT installed.\n")
        raise

    points = np.array([[-2., 0.3, 0.4], [-1., -0.6, 0.2], [0., 0., 2.], [1., -0.1, 0.3], [2., 0.8, -0.4]])
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "root": ROOT.gROOT.GetVersion(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "relative_rank_cutoff": RANK_CUTOFF,
        "genvector": compare_genvector(ROOT),
        "svd": {
            "three_dimensional": compare_svd(ROOT, points, 6),
            "nearly_collinear": compare_svd(ROOT, points * [1, 1e-4, 1e-4], 6),
            "collinear": compare_svd(ROOT, points * [1, 0, 0], 5),
        },
        "cholesky": compare_cholesky(ROOT),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
