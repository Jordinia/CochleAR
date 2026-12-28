"""Live G3 (Gaussian Process) and G2b (Normalized Elastic Net) model service.

Implements the exact 19-feature coherent v2 geometry specification, outer-fold
and full-OOF normalized conformal 80% upper bounds, held-out and ensemble prediction routes,
and a disabled drop-in slot for future GCAG checkpoint integration.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from webapp.neural_models import (
    N_TOTAL_PTS,
    UNET_SEEDS,
    NeuralEnsembleRunner,
    UNetEnsembleRunner,
    default_weights_dirs,
    discover_checkpoint_files,
    load_point_clouds_npz,
    load_unet_cubes_npz,
)

F_GEOM: list[str] = [
    "rx_gy",
    "min_dist_mm",
    "log_min_dist_mm",
    "dth_mean_mm",
    "dth_p10_mm",
    "dth_p90_mm",
    "dth_std_mm",
    "ovh_1mm",
    "ovh_2mm",
    "ovh_3mm",
    "ovh_5mm",
    "ovh_auc_10mm",
    "log_tv_vol_cc",
    "cochlea_vol_cc",
    "tv_elongation",
    "tv_extent_toward_coch_mm",
    "rel_ml_mm",
    "rel_ap_mm",
    "rel_si_mm",
]

TWIN_COLS: list[str] = [
    "min_dist_mm",
    "log_tv_vol_cc",
    "ovh_2mm",
    "tv_extent_toward_coch_mm",
]

ENET_L1_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
ENET_ALPHA_GRID = np.logspace(-3, 1, 30)
THRESHOLD_GY = 4.0
CONFORMAL_LEVEL = 0.80

PRESETS: list[dict[str, str]] = [
    {"patient_id": "VS-SEG-008", "tag": "Below 4 Gy, flagged"},
    {"patient_id": "VS-SEG-004", "tag": "Within both"},
    {"patient_id": "VS-SEG-003", "tag": "Above 4 Gy, expected"},
    {"patient_id": "VS-SEG-014", "tag": "Far tumor"},
    {"patient_id": "VS-SEG-030", "tag": "Large, lower dose"},
]

BENCHMARKS: list[dict[str, Any]] = [
    {"id": "gcag", "label": "GCAG", "mae_gy": 0.5723, "live": True},
    {"id": "pointnet", "label": "PointNet", "mae_gy": 0.5728, "live": True},
    {"id": "unet_dense", "label": "3D U-Net (dose map)", "mae_gy": 0.5991, "live": True},
    {"id": "g3_gp", "label": "G3 Gaussian Process", "mae_gy": 0.6241, "live": True},
    {"id": "g2b_enet", "label": "G2b Elastic Net (normalized by prescription)", "mae_gy": 0.6263, "live": True},
    {"id": "b0_median", "label": "B0 Fold median", "mae_gy": 0.7584, "live": False},
    {"id": "b1_dist_rx", "label": "B1 Distance + Rx", "mae_gy": 0.7936, "live": False},
]


def make_pipelines() -> tuple[GridSearchCV, Pipeline]:
    """Exact G2b and G3 pipelines matching the frozen v2 baseline contract."""
    enet = GridSearchCV(
        Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42)),
            ]
        ),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4,
        n_jobs=1,
        scoring="neg_mean_absolute_error",
    )
    gpr = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0, (0.1, 20.0))
                    * Matern(1.0, (0.1, 50.0), nu=1.5)
                    + WhiteKernel(0.3, (1e-3, 5.0)),
                    n_restarts_optimizer=5,
                    normalize_y=True,
                    random_state=42,
                ),
            ),
        ]
    )
    return enet, gpr


def fit_conformal_calibrator(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    gap_cal: np.ndarray,
    level: float = CONFORMAL_LEVEL,
) -> dict[str, Any]:
    """Fit normalized one-sided conformal upper-bound calibrator on residuals."""
    x_cal = np.arcsinh(gap_cal)[:, None]
    r = y_cal - pred_cal
    ridge = Ridge(alpha=1.0).fit(x_cal, np.log(np.abs(r) + 1e-6))
    s_raw = np.exp(ridge.predict(x_cal))
    floor = 0.25 * float(np.median(s_raw))
    s_cal = np.maximum(s_raw, floor)
    scores = np.sort(r / s_cal)
    k = int(math.ceil(level * (len(scores) + 1))) - 1
    q = float(scores[min(k, len(scores) - 1)])
    return {
        "ridge": ridge,
        "floor": floor,
        "scores": scores,
        "q": q,
        "level": level,
        "n_cal": int(len(scores)),
    }


def apply_conformal(
    pred_gy: float,
    gap_mm: float,
    cal: dict[str, Any],
    threshold_gy: float = THRESHOLD_GY,
) -> dict[str, float]:
    """Return distance-adaptive upper bound, error scale, and empirical tail score."""
    x = np.array([[math.asinh(gap_mm)]], dtype=float)
    sigma = float(max(math.exp(float(cal["ridge"].predict(x)[0])), cal["floor"]))
    ub = float(pred_gy + cal["q"] * sigma)
    scores = cal["scores"]
    need = (threshold_gy - pred_gy) / sigma
    p_gt = float(((scores > need).sum() + 0.5) / (len(scores) + 1))
    return {
        "upper_bound_gy": ub,
        "sigma_gy": sigma,
        "p_gt_4gy": p_gt,
    }


def build_model_bundle(csv_path: Path) -> dict[str, Any]:
    """Fit 5-fold G3/G2b models and outer/full conformal calibrators from v2 CSV."""
    df = pd.read_csv(csv_path).sort_values("patient").reset_index(drop=True)
    if len(df) != 142:
        raise ValueError(f"Expected 142 cohort rows in {csv_path}, got {len(df)}")

    X = df[F_GEOM].to_numpy(float)
    y = df["co_dmean_gy"].to_numpy(float)
    rx = df["rx_gy"].to_numpy(float)
    gap = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)

    enet_proto, gpr_proto = make_pipelines()
    models: dict[str, dict[int, Any]] = {"g3_gp": {}, "g2b_enet": {}}
    oof_preds: dict[str, np.ndarray] = {
        "g3_gp": np.full(len(df), np.nan, dtype=float),
        "g2b_enet": np.full(len(df), np.nan, dtype=float),
    }

    for f in range(5):
        tr, te = folds != f, folds == f
        gpr_f = clone(gpr_proto).fit(X[tr], y[tr])
        models["g3_gp"][f] = gpr_f
        oof_preds["g3_gp"][te] = np.maximum(0.0, gpr_f.predict(X[te]))

        enet_f = clone(enet_proto).fit(X[tr], y[tr] / rx[tr])
        models["g2b_enet"][f] = enet_f
        oof_preds["g2b_enet"][te] = np.maximum(0.0, enet_f.predict(X[te]) * rx[te])

    calibrators_outer: dict[str, dict[int, dict[str, Any]]] = {"g3_gp": {}, "g2b_enet": {}}
    calibrators_full: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    lab = y > THRESHOLD_GY

    for mid in ("g3_gp", "g2b_enet"):
        pred = oof_preds[mid]
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite OOF predictions in {mid}")
        ub_oof = np.empty(len(df), dtype=float)
        for f in range(5):
            cal_mask, te_mask = folds != f, folds == f
            cal = fit_conformal_calibrator(y[cal_mask], pred[cal_mask], gap[cal_mask])
            calibrators_outer[mid][f] = cal
            for idx in np.where(te_mask)[0]:
                ub_oof[idx] = apply_conformal(float(pred[idx]), float(gap[idx]), cal)["upper_bound_gy"]
        calibrators_full[mid] = fit_conformal_calibrator(y, pred, gap)
        fl = ub_oof > THRESHOLD_GY
        metrics[mid] = {
            "oof_mae_gy": float(np.mean(np.abs(pred - y))),
            "warning_caught": int((fl & lab).sum()),
            "warning_total_gt4": int(lab.sum()),
            "warning_flagged": int(fl.sum()),
            "cohort_n": int(len(df)),
        }

    twin_scaler = StandardScaler().fit(df[TWIN_COLS].to_numpy(float))
    twin_matrix = twin_scaler.transform(df[TWIN_COLS].to_numpy(float))

    cohort_records: list[dict[str, Any]] = []
    for i, row in df.iterrows():
        rec: dict[str, Any] = {
            "patient_id": str(row["patient"]),
            "fold": int(row["fold"]),
            "rx_gy": float(row["rx_gy"]),
            "planned_dmean_gy": float(row["co_dmean_gy"]),
            "exceed_4gy": bool(row["co_dmean_gy"] > THRESHOLD_GY),
            "min_dist_mm": float(row["min_dist_mm"]),
            "tv_vol_cc": float(row["tv_vol_cc"]),
            "laterality": str(row["laterality"]),
            "features": {c: float(row[c]) for c in F_GEOM},
            "oof": {
                "g3_gp": float(oof_preds["g3_gp"][i]),
                "g2b_enet": float(oof_preds["g2b_enet"][i]),
            },
        }
        cohort_records.append(rec)

    return {
        "feature_cols": F_GEOM,
        "twin_cols": TWIN_COLS,
        "models": models,
        "calibrators_outer": calibrators_outer,
        "calibrators_full": calibrators_full,
        "metrics": metrics,
        "twin_scaler": twin_scaler,
        "twin_matrix": twin_matrix,
        "cohort": cohort_records,
    }


def evaluate_plan(
    candidate_dose_gy: float,
    upper_bound_gy: float,
    threshold_gy: float = THRESHOLD_GY,
) -> dict[str, Any]:
    """Compare raw unrounded candidate dose against 4 Gy rule and anatomy upper bound."""
    dose = float(candidate_dose_gy)
    ub = float(upper_bound_gy)
    if not (math.isfinite(dose) and math.isfinite(ub)):
        raise ValueError("Candidate dose and upper bound must be finite numbers.")
    above_4gy = dose > threshold_gy
    above_bound = dose > ub

    if above_4gy and above_bound:
        state = "above_both"
        summary = "Above both references."
    elif above_bound:
        state = "above_bound_only"
        summary = "Above the historical upper bound and at or below the planning reference."
    elif above_4gy:
        state = "above_4gy_only"
        summary = "Above the planning reference and at or below the historical upper bound."
    else:
        state = "within_both"
        summary = "At or below both references."

    return {
        "candidate_dose_gy": dose,
        "threshold_gy": threshold_gy,
        "upper_bound_gy": ub,
        "state": state,
        "fixed_rule": {
            "triggered": bool(above_4gy),
            "label": "Above planning reference" if above_4gy else "At or below planning reference",
            "delta_gy": float(dose - threshold_gy),
        },
        "cochlear_rule": {
            "flagged": bool(above_bound),
            "label": "Above historical upper bound" if above_bound else "At or below historical upper bound",
            "delta_gy": float(dose - ub),
        },
        "summary": summary,
    }


class CochlearModelService:
    """In-memory inference wrapper serving G3 GP, G2b Elastic Net, GCAG, PointNet, and 3D U-Net."""

    def __init__(
        self,
        bundle: dict[str, Any],
        point_clouds: dict[str, np.ndarray] | None = None,
        unet_cubes: dict[str, dict[str, np.ndarray]] | None = None,
        weights_dirs: list[Path] | None = None,
    ) -> None:
        self.bundle = bundle
        self.cohort_by_id: dict[str, dict[str, Any]] = {
            r["patient_id"]: r for r in bundle["cohort"]
        }
        self.patient_ids: list[str] = [r["patient_id"] for r in bundle["cohort"]]
        self.point_clouds: dict[str, np.ndarray] = point_clouds or {}
        self.unet_cubes: dict[str, dict[str, np.ndarray]] = unet_cubes or {}
        self.neural_runners: dict[str, Any] = {}
        self.neural_calibrators_outer: dict[str, dict[int, dict[str, Any]]] = {}
        self.neural_calibrators_full: dict[str, dict[str, Any]] = {}
        self.neural_metrics: dict[str, dict[str, Any]] = {}

        dirs = weights_dirs if weights_dirs is not None else default_weights_dirs(Path(__file__).resolve().parent)
        self._load_neural_models(dirs)

    def _register_neural_oof(self, kind: str, runner: Any, oof: np.ndarray) -> None:
        cohort = self.bundle["cohort"]
        y = np.array([r["planned_dmean_gy"] for r in cohort], dtype=float)
        gap = np.array([r["min_dist_mm"] for r in cohort], dtype=float)
        folds = np.array([r["fold"] for r in cohort], dtype=int)
        lab = y > THRESHOLD_GY

        outer_cals: dict[int, dict[str, Any]] = {}
        ub_oof = np.empty(len(cohort), dtype=float)
        for f in range(5):
            cal_mask, te_mask = folds != f, folds == f
            cal = fit_conformal_calibrator(y[cal_mask], oof[cal_mask], gap[cal_mask])
            outer_cals[f] = cal
            for idx in np.where(te_mask)[0]:
                ub_oof[idx] = apply_conformal(float(oof[idx]), float(gap[idx]), cal)["upper_bound_gy"]
        full_cal = fit_conformal_calibrator(y, oof, gap)
        fl = ub_oof > THRESHOLD_GY
        self.neural_runners[kind] = runner
        self.neural_calibrators_outer[kind] = outer_cals
        self.neural_calibrators_full[kind] = full_cal
        self.neural_metrics[kind] = {
            "oof_mae_gy": float(np.mean(np.abs(oof - y))),
            "warning_caught": int((fl & lab).sum()),
            "warning_total_gt4": int(lab.sum()),
            "warning_flagged": int(fl.sum()),
            "cohort_n": int(len(cohort)),
            "device": runner.device_label,
        }

    def _load_neural_models(self, search_dirs: list[Path]) -> None:
        cohort = self.bundle["cohort"]
        if all(pid in self.point_clouds for pid in self.patient_ids):
            for kind in ("gcag", "pointnet"):
                ckpts = discover_checkpoint_files(kind, search_dirs)
                if ckpts is None:
                    continue
                runner = NeuralEnsembleRunner(kind, ckpts)
                oof = runner.predict_oof_all(cohort, self.point_clouds)
                self._register_neural_oof(kind, runner, oof)

        if all(pid in self.unet_cubes for pid in self.patient_ids):
            unet_ckpts = discover_checkpoint_files("unet_dense", search_dirs, seeds=UNET_SEEDS)
            if unet_ckpts is not None:
                runner = UNetEnsembleRunner(unet_ckpts)
                oof = runner.predict_oof_all(cohort, self.unet_cubes)
                self._register_neural_oof("unet_dense", runner, oof)

    @classmethod
    def load(
        cls,
        bundle_path: Path,
        point_clouds_path: Path | None = None,
        unet_cubes_path: Path | None = None,
        weights_dirs: list[Path] | None = None,
    ) -> "CochlearModelService":
        clouds = load_point_clouds_npz(point_clouds_path) if point_clouds_path is not None else {}
        cubes = load_unet_cubes_npz(unet_cubes_path) if unet_cubes_path is not None else {}
        return cls(joblib.load(bundle_path), point_clouds=clouds, unet_cubes=cubes, weights_dirs=weights_dirs)

    def default_model_id(self) -> str:
        return "gcag" if "gcag" in self.neural_runners else "g3_gp"

    def list_models(self) -> list[dict[str, Any]]:
        m = self.bundle["metrics"]
        items: list[dict[str, Any]] = []
        neural_meta = [
            ("gcag", "GCAG Cross-Attention Graph (3D pts + 19 geo)", "GCAG", 0.5723),
            ("pointnet", "PointNet (3D pts + 19 geo)", "PointNet", 0.5728),
            ("unet_dense", "3D U-Net Full Dose Map (64³ cube)", "3D U-Net", 0.5991),
        ]
        for kind, name, short_name, _ in neural_meta:
            if kind in self.neural_runners:
                nm = self.neural_metrics[kind]
                items.append(
                    {
                        "id": kind,
                        "name": name,
                        "short_name": short_name,
                        "available": True,
                        "device": nm["device"],
                        "oof_mae_gy": round(nm["oof_mae_gy"], 4),
                        "warning_caught": nm["warning_caught"],
                        "warning_flagged": nm["warning_flagged"],
                    }
                )
        items.extend([
            {
                "id": "g3_gp",
                "name": "G3 Gaussian Process (19 geo)",
                "short_name": "G3 GP",
                "available": True,
                "device": "CPU",
                "oof_mae_gy": round(m["g3_gp"]["oof_mae_gy"], 4),
                "warning_caught": m["g3_gp"]["warning_caught"],
                "warning_flagged": m["g3_gp"]["warning_flagged"],
            },
            {
                "id": "g2b_enet",
                "name": "G2b Normalized Elastic Net (19 geo)",
                "short_name": "G2b ENet",
                "available": True,
                "device": "CPU",
                "oof_mae_gy": round(m["g2b_enet"]["oof_mae_gy"], 4),
                "warning_caught": m["g2b_enet"]["warning_caught"],
                "warning_flagged": m["g2b_enet"]["warning_flagged"],
            },
        ])
        if "gcag" not in self.neural_runners:
            items.append(
                {
                    "id": "gcag",
                    "name": "GCAG Cross-Attention Graph (3D pts + 19 geo)",
                    "short_name": "GCAG",
                    "available": False,
                    "device": "CPU",
                    "oof_mae_gy": 0.5723,
                    "note": "Drop-in ready; place 25 gcag_f*_s*.pt files in webapp/artifacts/weights/",
                }
            )
        return items

    def _validate_model_id(self, model_id: str) -> str:
        if model_id in ("gcag", "pointnet", "unet_dense"):
            if model_id not in self.neural_runners:
                raise ValueError(
                    f"{model_id.upper()} checkpoints are not loaded yet. Place all 25 {model_id}_f*_s*.pt files in webapp/artifacts/weights/."
                )
            return model_id
        if model_id not in ("g3_gp", "g2b_enet"):
            raise ValueError(f"Unknown model_id: {model_id!r}")
        return model_id

    def _predict_single_model(self, model_obj: Any, model_id: str, x_row: np.ndarray, rx_val: float) -> float:
        raw = float(model_obj.predict(x_row)[0])
        if model_id == "g2b_enet":
            raw *= rx_val
        return float(max(0.0, raw))

    def find_twins(
        self,
        features: dict[str, float],
        exclude_patient: str | None = None,
        k: int = 3,
    ) -> list[dict[str, Any]]:
        vec = np.array([[float(features[c]) for c in TWIN_COLS]], dtype=float)
        z = self.bundle["twin_scaler"].transform(vec)[0]
        dists = np.linalg.norm(self.bundle["twin_matrix"] - z, axis=1)
        order = np.argsort(dists)
        twins: list[dict[str, Any]] = []
        for idx in order:
            rec = self.bundle["cohort"][int(idx)]
            if exclude_patient and rec["patient_id"] == exclude_patient:
                continue
            twins.append(
                {
                    "patient_id": rec["patient_id"],
                    "min_dist_mm": rec["min_dist_mm"],
                    "tv_vol_cc": rec["tv_vol_cc"],
                    "rx_gy": rec["rx_gy"],
                    "planned_dmean_gy": rec["planned_dmean_gy"],
                    "feature_dist": float(dists[int(idx)]),
                }
            )
            if len(twins) >= k:
                break
        return twins

    def predict_dose_map_for_case(self, patient_id: str, rx_override: float | None = None) -> dict[str, Any] | None:
        if "unet_dense" not in self.neural_runners or patient_id not in self.unet_cubes:
            return None
        if patient_id not in self.cohort_by_id:
            return None
        rec = self.cohort_by_id[patient_id]
        rx_val = float(rx_override) if rx_override is not None else float(rec["rx_gy"])
        use_oof = abs(rx_val - float(rec["rx_gy"])) < 1e-6
        cube = self.unet_cubes[patient_id]
        runner = self.neural_runners["unet_dense"]
        t0 = time.perf_counter()
        _, dose_map = runner.predict_one(
            cube, rx_val, fold=int(rec["fold"]) if use_oof else None, return_map=True
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if dose_map is None:
            return None
        return {
            "dose_map_zyx": dose_map,
            "cube_center_lps": cube["center"],
            "inference_ms": inference_ms,
            "device": runner.device_label,
        }

    def predict_dose_map_for_cube(self, cube: dict[str, np.ndarray] | None, rx_gy: float) -> dict[str, Any] | None:
        if "unet_dense" not in self.neural_runners or cube is None:
            return None
        runner = self.neural_runners["unet_dense"]
        t0 = time.perf_counter()
        _, dose_map = runner.predict_one(cube, float(rx_gy), fold=None, return_map=True)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if dose_map is None:
            return None
        return {
            "dose_map_zyx": dose_map,
            "cube_center_lps": cube["center"],
            "inference_ms": inference_ms,
            "device": runner.device_label,
        }

    def predict_case(
        self,
        patient_id: str,
        model_id: str = "g3_gp",
        rx_override: float | None = None,
        candidate_dose_gy: float | None = None,
        pre_plan_only: bool = False,
    ) -> dict[str, Any]:
        mid = self._validate_model_id(model_id)
        if patient_id not in self.cohort_by_id:
            raise ValueError(f"Unknown patient_id: {patient_id!r}")
        rec = self.cohort_by_id[patient_id]
        feats = dict(rec["features"])

        t0 = time.perf_counter()
        use_oof = rx_override is None or abs(float(rx_override) - rec["rx_gy"]) < 1e-6
        if not use_oof:
            rx_val = float(rx_override)
            if not (math.isfinite(rx_val) and 4.0 <= rx_val <= 30.0):
                raise ValueError("Prescription Rx must be between 4 and 30 Gy.")
            feats["rx_gy"] = rx_val
        rx_used = float(feats["rx_gy"])
        x_row = np.array([[feats[c] for c in F_GEOM]], dtype=float)

        dose_map_info: dict[str, Any] | None = None
        if mid == "unet_dense":
            cube = self.unet_cubes[patient_id]
            runner = self.neural_runners[mid]
            if use_oof:
                fold = rec["fold"]
                pred_gy, dose_map = runner.predict_one(cube, rx_used, fold=fold, return_map=True)
                cal = self.neural_calibrators_outer[mid][fold]
                provenance = {
                    "mode": "out_of_fold",
                    "fold": fold,
                    "device": runner.device_label,
                    "label": f"Held-out fold {fold} (5 seeds, n_cal={cal['n_cal']})",
                }
            else:
                pred_gy, dose_map = runner.predict_one(cube, rx_used, fold=None, return_map=True)
                cal = self.neural_calibrators_full[mid]
                provenance = {
                    "mode": "ensemble_5fold",
                    "fold": None,
                    "device": runner.device_label,
                    "label": f"5-fold × 5-seed ensemble (Rx override, n_cal={cal['n_cal']})",
                }
            if dose_map is not None:
                dose_map_info = {"dose_map_zyx": dose_map, "cube_center_lps": cube["center"]}
        elif mid in self.neural_runners:
            pts = self.point_clouds[patient_id]
            runner = self.neural_runners[mid]
            if use_oof:
                fold = rec["fold"]
                pred_gy = runner.predict_one(pts, feats, rx_used, fold=fold)
                cal = self.neural_calibrators_outer[mid][fold]
                provenance = {
                    "mode": "out_of_fold",
                    "fold": fold,
                    "device": runner.device_label,
                    "label": f"Held-out fold {fold} (5 seeds, n_cal={cal['n_cal']})",
                }
            else:
                pred_gy = runner.predict_one(pts, feats, rx_used, fold=None)
                cal = self.neural_calibrators_full[mid]
                provenance = {
                    "mode": "ensemble_5fold",
                    "fold": None,
                    "device": runner.device_label,
                    "label": f"5-fold × 5-seed ensemble (Rx override, n_cal={cal['n_cal']})",
                }
        elif use_oof:
            fold = rec["fold"]
            est = self.bundle["models"][mid][fold]
            pred_gy = self._predict_single_model(est, mid, x_row, rx_used)
            cal = self.bundle["calibrators_outer"][mid][fold]
            provenance = {
                "mode": "out_of_fold",
                "fold": fold,
                "device": "CPU",
                "label": f"Held-out fold {fold} (n_cal={cal['n_cal']})",
            }
        else:
            preds = [
                self._predict_single_model(self.bundle["models"][mid][f], mid, x_row, rx_used)
                for f in range(5)
            ]
            pred_gy = float(np.mean(preds))
            cal = self.bundle["calibrators_full"][mid]
            provenance = {
                "mode": "ensemble_5fold",
                "fold": None,
                "device": "CPU",
                "label": f"5-fold ensemble (Rx override, n_cal={cal['n_cal']})",
            }

        conf = apply_conformal(pred_gy, float(feats["min_dist_mm"]), cal)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        active_candidate: float | None
        candidate_source: str
        if pre_plan_only:
            active_candidate = None
            candidate_source = "none"
        elif candidate_dose_gy is not None:
            active_candidate = float(candidate_dose_gy)
            candidate_source = "manual"
        else:
            active_candidate = rec["planned_dmean_gy"]
            candidate_source = "recorded_plan"

        plan_eval = (
            evaluate_plan(active_candidate, conf["upper_bound_gy"])
            if active_candidate is not None
            else None
        )

        return {
            "source": "cohort",
            "patient_id": patient_id,
            "model_id": mid,
            "rx_gy": rx_used,
            "recorded_rx_gy": rec["rx_gy"],
            "recorded_dmean_gy": rec["planned_dmean_gy"],
            "tv_vol_cc": rec["tv_vol_cc"],
            "min_dist_mm": float(feats["min_dist_mm"]),
            "laterality": rec["laterality"],
            "features": feats,
            "prediction": {
                "expected_mean_gy": pred_gy,
                "upper_bound_gy": conf["upper_bound_gy"],
                "sigma_gy": conf["sigma_gy"],
                "p_gt_4gy": conf["p_gt_4gy"],
                "conformal_level": float(cal["level"]),
                "pre_plan_above_4gy": bool(conf["upper_bound_gy"] > THRESHOLD_GY),
                "inference_ms": round(inference_ms, 2),
                "provenance": provenance,
            },
            "candidate_source": candidate_source,
            "plan_evaluation": plan_eval,
            "twins": self.find_twins(feats, exclude_patient=patient_id, k=3),
            "_dose_map_info": dose_map_info,
        }

    def predict_features(
        self,
        features: dict[str, float],
        model_id: str = "g3_gp",
        candidate_dose_gy: float | None = None,
        tv_vol_cc: float | None = None,
        laterality: str = "Unknown",
        patient_id: str = "UPLOADED-DICOM",
        candidate_source: str = "none",
        point_cloud_mm: np.ndarray | None = None,
        unet_cube: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        mid = self._validate_model_id(model_id)
        feats: dict[str, float] = {}
        for col in F_GEOM:
            if col not in features:
                raise ValueError(f"Missing required feature: {col}")
            val = float(features[col])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature value for {col}: {val}")
            feats[col] = val

        rx_val = feats["rx_gy"]
        if not (4.0 <= rx_val <= 30.0):
            raise ValueError("Prescription Rx must be between 4 and 30 Gy.")

        t0 = time.perf_counter()
        dose_map_info: dict[str, Any] | None = None
        if mid == "unet_dense":
            if unet_cube is None:
                raise ValueError("3D U-Net requires a 64^3 cube extracted from RTSTRUCT.")
            runner = self.neural_runners[mid]
            pred_gy, dose_map = runner.predict_one(unet_cube, rx_val, fold=None, return_map=True)
            cal = self.neural_calibrators_full[mid]
            prov_label = f"5-fold × 5-seed ensemble (n_cal={cal['n_cal']})"
            prov_device = runner.device_label
            if dose_map is not None:
                dose_map_info = {"dose_map_zyx": dose_map, "cube_center_lps": unet_cube["center"]}
        elif mid in self.neural_runners:
            if point_cloud_mm is None or point_cloud_mm.shape != (N_TOTAL_PTS, 8):
                raise ValueError(f"{mid.upper()} requires a (320, 8) surface point cloud from RTSTRUCT.")
            runner = self.neural_runners[mid]
            pred_gy = runner.predict_one(point_cloud_mm, feats, rx_val, fold=None)
            cal = self.neural_calibrators_full[mid]
            prov_label = f"5-fold × 5-seed ensemble (n_cal={cal['n_cal']})"
            prov_device = runner.device_label
        else:
            x_row = np.array([[feats[c] for c in F_GEOM]], dtype=float)
            preds = [
                self._predict_single_model(self.bundle["models"][mid][f], mid, x_row, rx_val)
                for f in range(5)
            ]
            pred_gy = float(np.mean(preds))
            cal = self.bundle["calibrators_full"][mid]
            prov_label = f"5-fold ensemble (n_cal={cal['n_cal']})"
            prov_device = "CPU"
        conf = apply_conformal(pred_gy, float(feats["min_dist_mm"]), cal)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        plan_eval = (
            evaluate_plan(float(candidate_dose_gy), conf["upper_bound_gy"])
            if candidate_dose_gy is not None
            else None
        )
        vol = float(tv_vol_cc) if tv_vol_cc is not None else float(math.expm1(feats["log_tv_vol_cc"]))

        return {
            "source": "dicom_upload",
            "patient_id": patient_id,
            "model_id": mid,
            "rx_gy": rx_val,
            "recorded_rx_gy": None,
            "recorded_dmean_gy": float(candidate_dose_gy) if candidate_source == "rtdose" and candidate_dose_gy is not None else None,
            "tv_vol_cc": vol,
            "min_dist_mm": float(feats["min_dist_mm"]),
            "laterality": laterality,
            "features": feats,
            "prediction": {
                "expected_mean_gy": pred_gy,
                "upper_bound_gy": conf["upper_bound_gy"],
                "sigma_gy": conf["sigma_gy"],
                "p_gt_4gy": conf["p_gt_4gy"],
                "conformal_level": float(cal["level"]),
                "pre_plan_above_4gy": bool(conf["upper_bound_gy"] > THRESHOLD_GY),
                "inference_ms": round(inference_ms, 2),
                "provenance": {
                    "mode": "ensemble_5fold",
                    "fold": None,
                    "device": prov_device,
                    "label": prov_label,
                },
            },
            "candidate_source": candidate_source,
            "plan_evaluation": plan_eval,
            "twins": self.find_twins(feats, exclude_patient=patient_id, k=3),
            "_dose_map_info": dose_map_info,
        }
