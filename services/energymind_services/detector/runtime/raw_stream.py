"""The `raw_stream` runtime kind (v3 spec 5.3): the ML teammate's v3 detector scored from RAW readings.

`RawStreamSource.rows(start, end)` gives, per house, the teammate's own output rows for [start, end): their feature
code runs over the house's raw meter readings and the transformer meter's readings from `start - history` (28 days)
to `end`, exactly as their `detect_latest` does on a live buffer (tests/test_v3_bundle.py pins the equality), then
their model and thresholds decide. SHAP is computed for the non-normal rows only. Nothing here reads a label.

`V3Plugin` is the plugin the StreamDriver calls: `score(rows)` -> one VerdictV1 dict per row (a stub for normal rows,
which are never posted), `explain(rows, methods)` -> ExplanationArtifact dicts (SHAP from the row, LIME on demand).
The teammate's folder runs unchanged; their modules import each other by bare name, so the folder joins sys.path.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ...data.sources import read_timed_csv
from ..merge import merge_label, merge_row
from ..v3_verdict import folded_probs, to_verdict

FEATURE_PREFIX = "f::"           # the model's feature values ride along on each row (for LIME), out of the way of p_*
SHAP_LIMITS = ["TreeSHAP of the frozen model: what moved the model's score for this class, not a physical cause",
               "relative to the model's expected score (its bias term), not to a chosen reference house"]
LIME_LIMITS = ["a local linear surrogate around this step (2000 perturbed samples): a second opinion, not exact",
               "LIME cannot perturb missing values: features missing on this house are left out"]


def align_transformer(house: pd.DataFrame, trafo: pd.DataFrame) -> pd.DataFrame:
    """The transformer's readings on the house's own timestamps: a step the transformer file lacks is NaN, never a
    neighbouring step's reading."""
    t = trafo.set_index("timestamp").reindex(pd.DatetimeIndex(house["timestamp"]))
    return t.rename_axis("timestamp").reset_index()


def _naive(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
    out = df.copy()
    out.index = idx
    return out.rename_axis("timestamp").reset_index()


V3_MODULES = {"features": "energymind_features", "explain": "explain", "predict": "predict"}


class _Bundle:
    """The teammate's modules, loaded once from their folder. `modules` names them (v3's names by default; the v4
    bundle's are prefixed v4_ so both bundles can be loaded in one process). A features module that sets NEEDS_REFS
    takes the house's reference readings (v4: the check meter and roof sensor)."""

    def __init__(self, folder: Path, modules: dict | None = None):
        import importlib
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        names = {**V3_MODULES, **(modules or {})}
        self.features_mod, self.explain_mod, self.predict_mod = (importlib.import_module(names[k])
                                                                 for k in ("features", "explain", "predict"))
        predict = self.predict_mod
        self.needs_refs = bool(getattr(self.features_mod, "NEEDS_REFS", False))
        self.detector = predict.Detector()
        self.cfg = predict.CFG
        self.labels: list[str] = list(predict.LABELS)
        self.features: list[str] = list(self.cfg["features"])
        self.n_trees = int(self.cfg["n_trees_used"])
        self.folder = folder


class RawStreamSource:
    def __init__(self, measured, bundle: _Bundle, history_steps: int, pv_kwp: dict[str, float]):
        self.measured, self.b, self.history, self.pv_kwp = measured, bundle, int(history_steps), pv_kwp
        cfg = measured.cfg
        table = getattr(measured.source, "boundary_table", None)       # a database source holds the transformer itself
        if table is not None:
            self._trafo = _naive(table())
        else:
            rel = cfg["layout"].get("boundary_file")
            if not rel:
                raise ValueError("raw_stream needs the transformer meter: the dataset config declares no "
                                 "layout.boundary_file")
            self._trafo = _naive(read_timed_csv(Path(measured.root) / rel, cfg, measured.opened_files))
        self._houses: dict[str, pd.DataFrame] = {}
        self._refs: dict[str, pd.DataFrame] = {}
        self.report: list[str] = []

    def nodes(self) -> list[str]:
        return list(self.measured.nodes)

    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        t = self._trafo["timestamp"]
        if t.empty:                  # no transformer meter (an upload): the houses share one period (the upload validator)
            t = self._house(self.nodes()[0])["timestamp"]
        return pd.Timestamp(t.iloc[0]), pd.Timestamp(t.iloc[-1])

    def _house(self, node: str) -> pd.DataFrame:
        version = getattr(self.measured.source, "overlay_version", lambda: "")()
        if version != getattr(self, "_overlay_version", ""):       # an overlay was written: re-read the houses
            self._houses, self._overlay_version = {}, version
        if node not in self._houses:
            raw = self.measured.source.raw(node)
            raw = raw[[c for c in raw.columns if not self.measured.registry.is_unused(c)]]   # never app_*
            self._houses[node] = _naive(raw)
        return self._houses[node]

    def _references(self, node: str, window: pd.DataFrame) -> pd.DataFrame:
        """The house's reference readings on the window's own timestamps (a missing step is NaN, never shifted)."""
        if node not in self._refs:
            cfg = self.measured.cfg
            refs = getattr(self.measured.source, "references", None)    # a database source holds them in its readings
            if refs is not None:
                self._refs[node] = _naive(refs(node))
                return align_transformer(window, self._refs[node])
            rel = cfg["layout"].get("references_dir")
            if not rel:
                raise ValueError("this detector needs reference readings: the dataset config declares no "
                                 "layout.references_dir")
            self._refs[node] = _naive(read_timed_csv(Path(self.measured.root) / rel / f"{node}.csv", cfg,
                                                     self.measured.opened_files))
        return align_transformer(window, self._refs[node])

    def _one(self, node: str, a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame | None:
        house = self._house(node)
        t = house["timestamp"].to_numpy()
        i, j = int(t.searchsorted(a.to_datetime64(), "left")), int(t.searchsorted(b.to_datetime64(), "left"))
        if j <= i:
            return None
        if i < self.history:
            self.report.append(f"{node}: history shorter than 28 days before {a:%Y-%m-%d %H:%M} "
                               f"({i} of {self.history} steps): not scored")
            return None
        window = house.iloc[i - self.history:j].reset_index(drop=True)
        kw = {"refs": self._references(node, window)} if self.b.needs_refs else {}
        F = self.b.features_mod.build_single_house_features(window, align_transformer(window, self._trafo), node,
                                                            pv_kwp=self.pv_kwp.get(node), **kw)
        F = F.iloc[self.history:].reset_index(drop=True)
        return self._score(F)

    def _score(self, F: pd.DataFrame) -> pd.DataFrame:
        b = self.b
        X = b.detector._matrix(F)
        full = b.detector.predict_proba_full(X)
        out = b.predict_mod.combine(F[["timestamp", "house_id"]].reset_index(drop=True), full[:, 1:], b.detector.th)
        out["shap_top"], out["shap_items"], out["shap_exact"] = "", None, None
        out["shap_items"] = out["shap_items"].astype(object)
        rows = np.where(out["anomalies"].to_numpy() != "normal")[0]
        if len(rows):
            import xgboost as xgb
            C = b.explain_mod.shap_contributions(b.detector.model, X[rows], b.n_trees)
            margin = b.detector.model.predict(xgb.DMatrix(X[rows], missing=np.nan), output_margin=True,
                                              iteration_range=(0, b.n_trees))
            for k, r in enumerate(rows):
                cls = b.labels.index(out["primary_anomaly"].iat[r]) + 1
                items = b.explain_mod.top_shap(C[k, cls], X[r], b.features)
                out.at[r, "shap_items"] = items
                out.at[r, "shap_top"] = b.explain_mod.shap_text(items)
                out.at[r, "shap_exact"] = bool(abs(C[k, cls].sum() - margin[k, cls]) < 1e-3)
        feats = pd.DataFrame(X, columns=[FEATURE_PREFIX + f for f in b.features])
        return pd.concat([out, feats], axis=1)

    def rows(self, start, end, nodes: list[str] | None = None) -> pd.DataFrame:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        a, b = (a.tz_localize(None) if a.tz is not None else a), (b.tz_localize(None) if b.tz is not None else b)
        parts = [p for n in (nodes or self.nodes()) if (p := self._one(n, a, b)) is not None]
        if not parts:
            return pd.DataFrame(columns=["house_id", "timestamp"])
        out = pd.concat(parts, ignore_index=True)
        return out.sort_values(["timestamp", "house_id"], kind="stable").reset_index(drop=True)


class V3Plugin:
    def __init__(self, manifest: dict, tz: str, bundle: _Bundle, *, margin: float, pv_houses: set[str],
                 merge: dict | None = None):
        self.manifest, self.tz, self.b, self.folder = manifest, tz, bundle, bundle.folder
        # types reported as one (detector_runtime.yaml `merge`): applied to the model's OUTPUT, never to the model
        self.merge = {k: tuple(v) for k, v in (merge or {}).items()}
        self.info = getattr(bundle.predict_mod, "INFO", {})
        missing = [k for k in self.merge if k not in self.info]
        if missing:
            raise ValueError(f"detector_runtime merge: the bundle's labels.json has no entry for {', '.join(missing)}")
        self.margin, self.pv_houses = margin, pv_houses
        self.constant_run_id: str | None = manifest.get("constant_model_run_id")
        self.model_version = f"{manifest.get('model_version_prefix', 'xgb-v3')}-{bundle.cfg.get('framework_version', 'unknown')}"
        self.feature_columns: list[str] = []
        self.node_col, self.time_col = "house_id", "timestamp"
        self._lime = None

    def _merged(self, r: pd.Series) -> pd.Series:
        """The row with its active types reported under their merged names (the probabilities, the primary label SHAP
        and LIME explain, and the confidence stay the model's)."""
        return merge_row(r, self.info, self.merge) if self.merge and r["anomalies"] != "normal" else r

    def _verdict(self, r: pd.Series) -> dict:
        r = self._merged(r)
        if r["anomalies"] == "normal":
            ts = pd.Timestamp(r["timestamp"]).tz_localize(ZoneInfo(self.tz))
            probs = folded_probs(r)           # the model's own answer for a normal step too: shown on every house
            return {"label": "normal", "node_id": str(r["house_id"]), "start": ts.isoformat(),
                    "end": (ts + pd.Timedelta(minutes=15)).isoformat(), "model_version": self.model_version,
                    "probs": probs, "confidence": float(probs[0])}
        v = to_verdict(r, tz=ZoneInfo(self.tz), model_version=self.model_version,
                       run_id=self.constant_run_id or "run-1", shap=list(r["shap_items"] or []),
                       margin=self.margin, pv_houses=self.pv_houses)
        # the hash of the features the model scored: the agent attaches a late explanation to the verdict whose
        # content_hash equals the artifact's input_hash (contract: "hash of the features")
        v["content_hash"] = self._features_hash(r)
        return v

    def score(self, rows: pd.DataFrame) -> list[dict]:
        return [self._verdict(r) for _, r in rows.iterrows()]

    def _x(self, r: pd.Series) -> np.ndarray:
        return np.array([r[FEATURE_PREFIX + f] for f in self.b.features], dtype=float)

    def _features_hash(self, r: pd.Series) -> str:
        x = self._x(r)
        return "sha256:" + hashlib.sha256(
            json.dumps([None if not np.isfinite(e) else round(float(e), 6) for e in x]).encode()).hexdigest()

    def _artifact(self, r: pd.Series, v: dict, method: str, items: list[dict], fidelity, background: str,
                  limits: list[str]) -> dict:
        return {"artifact_id": f"X-{v['incident_id']}-{method}", "incident_id": v["incident_id"],
                "node_id": v["node_id"], "model_run_id": v["model_run_id"], "method": method,
                "method_version": f"{method}-{self.model_version}",
                "target": f"{merge_label(r['primary_anomaly'], self.merge)} ({v['label']})", "attributions": items,
                "background": background, "fidelity": fidelity, "stability": None, "limits": limits,
                "input_hash": self._features_hash(r),
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    def explain(self, rows: pd.DataFrame, methods: list[str]) -> list[dict]:
        out = []
        for _, r in rows.iterrows():
            if r["anomalies"] == "normal":
                continue
            v = self._verdict(r)
            if "shap" in methods:
                items = [{"feature": s["feature"], "contribution": float(s["shap"])} for s in (r["shap_items"] or [])]
                out.append(self._artifact(r, v, "shap", items, 1.0 if r["shap_exact"] else None,
                                          "the model's expected score (TreeSHAP bias)", SHAP_LIMITS))
            if "lime" in methods:
                if self._lime is None:
                    bg = pd.read_csv(self.folder / "model" / "lime_background.csv.gz").reindex(columns=self.b.features)
                    self._lime = self.b.explain_mod.LimeExplainer(bg.to_numpy(np.float32), self.b.features,
                                                                  ["normal"] + self.b.labels)
                cls = self.b.labels.index(r["primary_anomaly"]) + 1
                got = self._lime.explain(self._x(r), self.b.detector.predict_proba_full, cls)
                items = [{"feature": g["feature"], "contribution": float(g["weight"])} for g in got]
                out.append(self._artifact(r, v, "lime", items, None, "the teammate's training sample "
                                          "(model/lime_background.csv.gz)", LIME_LIMITS))
        return out


def open_raw_stream(manifest: dict, dcfg: dict, folder: Path, merge: dict | None = None):
    """(plugin, source) over the dataset config's measurement source, after the leakage gate (`leakage_gate`: refuse |
    warn; `skip` only for the audit command itself, which is what writes the gate's file)."""
    from ...data.feeder_data import FeederData
    from .gate import check_gate
    mode = manifest.get("leakage_gate", "refuse")
    gate = None if mode == "skip" else check_gate(folder, mode)
    measured = FeederData.load(dcfg)
    bundle = _Bundle(folder, manifest.get("modules"))
    inv = measured.inventory
    pv_kwp = {str(r.house_id): float(r.pv_kwp) for r in inv.itertuples() if bool(r.has_pv) and float(r.pv_kwp) > 0}
    plugin = V3Plugin(manifest, dcfg["grid"]["timezone"], bundle, margin=float(manifest["unresolved_margin"]),
                      pv_houses=set(pv_kwp), merge=merge)
    plugin.gate = gate
    return plugin, RawStreamSource(measured, bundle, int(manifest["history_steps"]), pv_kwp)


__all__ = ["FEATURE_PREFIX", "RawStreamSource", "V3Plugin", "align_transformer", "open_raw_stream"]
