from pathlib import Path
import joblib

# Resolve paths relative to this module, not the notebook working directory.
ROOT = Path(__file__).resolve().parents[1]

def project_paths(notebook):
    root = ROOT
    intermediate = root / "data" / "intermediate"
    results = root / "results" / notebook
    intermediate.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    return root, intermediate, results

def load_checkpoint(intermediate, notebook):
    path = intermediate / (notebook + ".joblib")
    if not path.exists():
        raise FileNotFoundError(f"Run {notebook}.ipynb first (missing {path}).")
    return joblib.load(path)
