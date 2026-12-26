import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
FOLD_OUTPUT = REPORTS_DIR / "loso-reproduction"
MODEL_PARAMS = {"n_estimators": 100, "max_depth": 15, "random_state": 42, "class_weight": "balanced"}
COUNT_FIELDS = ("tn", "fp", "fn", "tp")


def binary_metrics(tn, fp, fn, tp):
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "accuracy": ratio(tn + tp, tn + fp + fn + tp),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def archived_results():
    with (REPORTS_DIR / "loso_cv_sonuclari.csv").open(encoding="utf-8-sig", newline="") as file:
        folds = list(csv.DictReader(file))
    fold_accuracy = mean(float(row["Dogruluk"]) for row in folds)
    fold_f1 = mean(float(row["F1_Skor"]) for row in folds)
    print(f"Archived LOSO | {len(folds)} groups | mean accuracy {fold_accuracy:.2f}% | mean F1 {fold_f1:.2f}%")

    with (REPORTS_DIR / "stres_testi_sonuclari_hizli.csv").open(encoding="utf-8-sig", newline="") as file:
        outcomes = Counter(row["Sonuc"].lower() for row in csv.DictReader(file))
    if set(outcomes) - set(COUNT_FIELDS):
        raise ValueError("Unrecognized outcome in the archived stress test CSV.")
    stress = binary_metrics(**{name: outcomes[name] for name in COUNT_FIELDS})
    print(f"Archived file-level stress test | {sum(outcomes.values())} files | F1 {stress['f1']:.2%}")


def raw_data_digest(root, recordings):
    """Fingerprint the raw recordings without depending on their enclosing directory."""
    digest = hashlib.sha256()
    for path, _, _ in recordings:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def run_loso(features, labels, subjects, jobs):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if features.ndim != 2 or features.shape[1] != 28 or labels.ndim != 1 or subjects.ndim != 1:
        raise ValueError("Expected 28 features per window with one label and participant ID per window.")
    if not len(features) == len(labels) == len(subjects) or not np.isfinite(features).all():
        raise ValueError("Feature, label, and participant arrays must align and the features must be finite.")
    if set(np.unique(labels)) != {0, 1} or len(np.unique(subjects[labels == 1])) < 2:
        raise ValueError("LOSO requires both labels and fall windows from at least two participants.")

    splitter = LeaveOneGroupOut()
    fold_count = splitter.get_n_splits(groups=subjects)
    model = make_pipeline(StandardScaler(), RandomForestClassifier(**MODEL_PARAMS, n_jobs=jobs))
    folds = []
    for number, (train, test) in enumerate(splitter.split(features, labels, groups=subjects), 1):
        participant = str(subjects[test[0]])
        model.fit(features[train], labels[train])
        predictions = model.predict(features[test])
        counts = dict(zip(COUNT_FIELDS, confusion_matrix(labels[test], predictions, labels=[0, 1]).ravel().tolist()))
        folds.append({"participant": participant, "windows": len(test), **counts, **binary_metrics(**counts)})
        print(f"[{number}/{fold_count}] Evaluated {participant}", flush=True)

    return folds


def write_results(directory, folds, source):
    pooled_counts = {field: sum(fold[field] for fold in folds) for field in COUNT_FIELDS}
    fall_folds = [fold for fold in folds if fold["tp"] + fold["fn"] > 0]
    pooled = binary_metrics(**pooled_counts)
    summary = {
        "protocol": "participant-held-out-window-classifier",
        "source": source,
        "versions": {"python": platform.python_version(), **{
            package: version(package) for package in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        }},
        "random_forest": MODEL_PARAMS,
        "folds": len(folds),
        "folds_with_fall_windows": len(fall_folds),
        "windows": sum(fold["windows"] for fold in folds),
        "pooled": {**pooled_counts, **pooled},
        "mean_f1_folds_with_fall_windows": mean(fold["f1"] for fold in fall_folds),
    }

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "folds.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=folds[0].keys())
        writer.writeheader()
        writer.writerows(folds)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Pooled window F1: {pooled['f1']:.2%}")
    print(f"Mean participant F1 (participants with fall windows): {summary['mean_f1_folds_with_fall_windows']:.2%}")
    print(f"Wrote {directory / 'folds.csv'} and {directory / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description="Run the offline SisFall participant-held-out evaluation.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--dataset-dir", type=Path, help="Extracted directory containing raw SisFall recordings.")
    inputs.add_argument("--archived", action="store_true", help="Recalculate metrics from the committed CSVs.")
    parser.add_argument("--output-dir", type=Path, default=FOLD_OUTPUT)
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel Random Forest jobs (-1 uses all cores).")
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or a positive integer.")

    try:
        if args.archived:
            archived_results()
            return

        import numpy as np
        from preprocess import IMPACT_MARGIN, MIN_SAMPLES, WINDOW_SIZE, WINDOW_STEP, process_recordings, sisfall_recordings
        from utils import BUTTER_ORD, CUTOFF_HZ, FS_DEFAULT

        if args.dataset_dir:
            recordings, ambiguous = sisfall_recordings(args.dataset_dir)
            if len({path.name for path, _, _ in recordings}) != len(recordings):
                raise ValueError("The dataset directory contains duplicate SisFall recording names.")
            if ambiguous:
                print(f"Excluded {len(ambiguous)} files with conflicting participant IDs", flush=True)
            print(f"Preparing {len(recordings)} raw SisFall recordings", flush=True)
            source = {
                "kind": "raw-sisfall",
                "recordings": len(recordings),
                "recordings_sha256": raw_data_digest(args.dataset_dir, recordings),
                "excluded_conflicting_participant_ids": [path.relative_to(args.dataset_dir).as_posix() for path in ambiguous],
                "window_samples": WINDOW_SIZE,
                "window_step_samples": WINDOW_STEP,
                "impact_margin_samples": IMPACT_MARGIN,
                "min_recording_samples": MIN_SAMPLES,
                "sample_rate_hz": FS_DEFAULT,
                "filter_cutoff_hz": CUTOFF_HZ,
                "filter_order": BUTTER_ORD,
            }
            features, labels, subjects = process_recordings(recordings)
        else:
            features = np.load(DATA_DIR / "X_pencereli.npy")
            labels = np.load(DATA_DIR / "y_pencereli.npy")
            subjects = np.load(DATA_DIR / "kisi_id_pencereli.npy")
            if subjects.dtype.kind != "U" or not all(s.startswith(("SA", "SE")) for s in np.unique(subjects)):
                raise ValueError("Legacy numeric participant IDs can merge SA and SE subjects. Rerun with --dataset-dir.")
            source = {"kind": "preprocessed-windows"}

        print(f"Evaluating {len(features)} windows from {len(np.unique(subjects))} participants", flush=True)
        write_results(args.output_dir, run_loso(features, labels, subjects, args.jobs), source)
    except ImportError:
        parser.exit(1, "Install the evaluation dependencies with python -m pip install -r requirements-loso.txt\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nUse --dataset-dir to evaluate the raw SisFall recordings.\n")


if __name__ == "__main__":
    main()
