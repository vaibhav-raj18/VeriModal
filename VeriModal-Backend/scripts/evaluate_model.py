r"""Measure the visual model on LABELLED, HELD-OUT data you supply.

    # face crops (image-level metrics)
    python scripts/evaluate_model.py crops  D:\data\test_crops  --dataset "Celeb-DF v2 test crops"

    # whole videos (video-level metrics, uses the full detection pipeline)
    python scripts/evaluate_model.py videos D:\data\test_videos --dataset "my test videos"

Each data folder must contain two sub-folders named ``real`` and ``fake``.

Rules this script follows (do not work around them)
  * The decision threshold is fixed (default 0.5). It is never tuned here, and
    it must not be tuned on the same data you report. Choose any threshold on a
    separate VALIDATION split, then evaluate once on the untouched TEST split.
  * Test data must not overlap training data. Frames or crops of one source
    video must all be in the same split. The script cannot check this for you.
  * The report only describes the data you give it. It is not a claim about
    real-world performance, and published benchmark numbers are not yours.
  * --write-report is required to create models/evaluation_report.json; that
    file is what lifts the application's "unvalidated" cap, so it is never
    written implicitly.
"""

import argparse
import json
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from config import EVALUATION_REPORT_PATH, MODEL_PATH  # noqa: E402
from services.checkpoint_compat import file_fingerprint  # noqa: E402
from services.metrics import compute_metrics, roc_auc  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def collect(folder, suffixes):
    root = Path(folder)
    items = []
    for label, name in ((0, "real"), (1, "fake")):
        sub = root / name
        if not sub.is_dir():
            sys.exit(f"Missing folder: {sub}")
        files = sorted(p for p in sub.rglob("*") if p.suffix.lower() in suffixes)
        items += [(p, label) for p in files]
    if not items:
        sys.exit("No files found.")
    return items


def score_crops(items):
    import cv2
    from services.deepfake_classifier import predict_fake_probabilities

    labels, scores, skipped = [], [], 0
    batch, batch_labels = [], []

    def flush():
        scores.extend(predict_fake_probabilities(batch))
        labels.extend(batch_labels)
        batch.clear()
        batch_labels.clear()

    for index, (path, label) in enumerate(items, 1):
        image = cv2.imread(str(path))
        if image is None:
            skipped += 1
            continue
        batch.append(image)
        batch_labels.append(label)
        if len(batch) >= 32:
            flush()
            print(f"  scored {index}/{len(items)}", end="\r")
    if batch:
        flush()
    return labels, scores, skipped


def score_videos(items):
    """Video-level score = the application's own aggregation (worst track)."""
    import shutil
    from config import UPLOAD_FOLDER
    from services.analysis_pipeline import run_analysis
    from utils.file_utils import generate_video_id, delete_video_artifacts

    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    labels, scores, skipped, verdicts = [], [], 0, {}
    for index, (path, label) in enumerate(items, 1):
        video_id = generate_video_id()
        stored = UPLOAD_FOLDER / f"{video_id}_{path.name}"
        shutil.copy2(path, stored)
        try:
            result = run_analysis(video_id, original_filename=path.name)
            score = result["visual"].get("video_fake_score")
            verdict = result["fusion"]["verdict"]
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            if score is None:
                skipped += 1
            else:
                labels.append(label)
                scores.append(score / 100.0)
        except Exception as error:
            print(f"  skipped {path.name}: {error}")
            skipped += 1
        finally:
            delete_video_artifacts(video_id)
        print(f"  analysed {index}/{len(items)}", end="\r")
    return labels, scores, skipped, verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["crops", "videos"])
    parser.add_argument("folder")
    parser.add_argument("--dataset", required=True, help="name/description of the TEST data (recorded in the report)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--write-report", action="store_true", help=f"write {EVALUATION_REPORT_PATH.name}")
    args = parser.parse_args()

    from services.deepfake_classifier import try_load_classifier
    status = try_load_classifier()
    if status["state"] != "ready":
        sys.exit(f"Model unavailable ({status['state']}): {status['unavailable_reason']}")
    fingerprint = file_fingerprint(MODEL_PATH)
    print(f"Evaluating checkpoint {fingerprint['file']} (sha256 {fingerprint['sha256'][:16]}...)")
    print("Settings in use:", {k: v for k, v in status["settings"].items() if k != "sources"})

    suffixes = IMAGE_SUFFIXES if args.mode == "crops" else VIDEO_SUFFIXES
    items = collect(args.folder, suffixes)
    print(f"{len(items)} files ({sum(1 for _, l in items if l == 0)} real, {sum(1 for _, l in items if l == 1)} fake)")

    started = time.time()
    verdicts = None
    if args.mode == "crops":
        labels, scores, skipped = score_crops(items)
    else:
        labels, scores, skipped, verdicts = score_videos(items)
    print()

    metrics = compute_metrics(labels, scores, args.threshold)
    auc = metrics["roc_auc"]
    inverted_auc = None if auc is None else 1 - auc

    warning = None
    if auc is not None and auc < 0.4:
        warning = (f"ROC AUC is {auc:.3f} (below 0.5). Scores are ranked in the OPPOSITE order to the "
                   f"labels; with the class order flipped the AUC would be {inverted_auc:.3f}. "
                   "Check how classes were indexed in training (torchvision ImageFolder sorts "
                   "alphabetically: fake=0, real=1) and set VERIMODAL_FAKE_CLASS_INDEX=0 if so, "
                   "then re-run. This is a mapping check, not threshold tuning.")

    print(json.dumps(metrics, indent=2))
    print(f"\nSkipped (unreadable / no face): {skipped}")
    if verdicts:
        print("Application verdict counts:", verdicts)
    if warning:
        print("\nWARNING:", warning)
    if metrics["accuracy"] is not None:
        print(f"\nAccuracy {metrics['accuracy']:.1%} (project target: at least 90%). "
              "This number applies only to the data above.")

    report = {
        "dataset": args.dataset,
        "dataset_path": str(Path(args.folder).resolve()),
        "unit": "face crops" if args.mode == "crops" else "videos",
        "n_samples": metrics["n_samples"],
        "skipped": skipped,
        "metrics": metrics,
        "label_mapping_warning": warning,
        "verdict_counts": verdicts,
        "model_settings": {k: v for k, v in (status.get("settings") or {}).items() if k != "sources"},
        "model_settings_sources": (status.get("settings") or {}).get("sources"),
        "checkpoint": fingerprint,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_seconds": round(time.time() - started, 1),
        "notes": "Threshold fixed, not tuned. Held-out data must not overlap training data.",
    }
    out = Path(args.folder) / "evaluation_result.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull result saved to {out}")
    if args.write_report:
        EVALUATION_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Recorded as the application's evaluation report: {EVALUATION_REPORT_PATH}")
        print("It describes THIS checkpoint file and THESE settings only. Replacing the checkpoint or "
              "changing a preprocessing setting makes the application treat the model as unvalidated again.")
    else:
        print("Not recorded in the application (re-run with --write-report once you are satisfied "
              "the data is a proper held-out test set).")


if __name__ == "__main__":
    main()
