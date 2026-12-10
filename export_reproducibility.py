"""Export existing trusted local checkpoints as portable CSVs and capture the active environment.
Run from the project root using the same Python environment that created the checkpoints.
"""
from pathlib import Path
import sys
import json
import platform
import subprocess
import hashlib
from importlib.metadata import version, PackageNotFoundError
import joblib
import pandas as pd


def export_project(root=None):
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent
    intermediate = root / "data" / "intermediate"
    out = root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    results = root / "results" / "10_feature_ablation" / "reproducibility"
    results.mkdir(parents=True, exist_ok=True)
    manifest = []

    def save(frame, name):
        path = out / (name + ".csv")
        frame.to_csv(path, index=False)
        manifest.append({"file": path.name, "rows": len(frame), "columns": len(frame.columns),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def load(name):
        path = intermediate / (name + ".joblib")
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run the corresponding notebook first.")
        return joblib.load(path)

    s = load("02_feature_engineering")
    save(s["snapshot_features"], "household_snapshots")
    save(s["windows"], "observation_windows")
    del s
    s = load("06_markov_chain")
    save(s["markov_features"], "enriched_household_snapshots")
    del s
    s = load("07_ml_preprocessing")
    for name, splits in s["model_data"].items():
        for split, d in splits.items():
            frame = d["keys"].reset_index(drop=True).copy()
            frame = pd.concat([frame, d["X"].reset_index(drop=True)], axis=1)
            frame["future_sales"] = d["y"].to_numpy()
            save(frame, f"{name.lower()}_{split}_features")
    for name, splits in s["prepared_data"].items():
        slug = name.lower().replace(" (no pca)", "_no_pca")
        prep = s["fitted_preprocessors"][name]
        if name.endswith("(no PCA)"):
            cols = prep.named_steps["columns"].get_feature_names_out().tolist()
        else:
            cols = [f"PC{i+1}" for i in range(splits["train"]["X"].shape[1])]
        for split, d in splits.items():
            frame = pd.concat([d["keys"].reset_index(drop=True), pd.DataFrame(d["X"], columns=cols)], axis=1)
            frame["future_sales"] = d["y"].to_numpy()
            frame["historical_spending_rate"] = d["historical_spending_rate"].to_numpy()
            save(frame, f"{slug}_{split}_model_ready")
    del s
    pd.DataFrame(manifest).to_csv(results / "dataset_manifest.csv", index=False)
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lifetimes", "joblib", "matplotlib", "jupyterlab", "ipykernel"]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": versions,
            "note": "Environment at export time; historical training versions are not inferred."}
    (results / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (results / "requirements-lock.txt").write_text(frozen, encoding="utf-8")
    print(f"Exported {len(manifest)} CSV files to {out}")
    print(f"Manifest and environment saved to {results}")

if __name__ == "__main__":
    export_project()
