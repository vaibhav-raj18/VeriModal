r"""Validate the Xception checkpoint on YOUR machine (Windows/Linux/macOS).

    python scripts/validate_checkpoint.py
    python scripts/validate_checkpoint.py --images path\to\some\face_crops
    python scripts/validate_checkpoint.py --json checkpoint_report.json

What it checks
  1. The file exists and its size matches the Google Drive original.
  2. SHA-256 of the file (record it; compare with a second copy if you wish).
  3. The checkpoint loads safely (torch.load with weights_only=True).
  4. Where the weights live and which metadata the checkpoint stores.
  5. The weights fit timm's `legacy_xception` with 2 outputs (missing/unexpected keys).
  6. A forward pass works on CPU and gives finite, sane outputs.
  7. (--images) how predictions change with preprocessing / class-order choices.

What it cannot tell you
  Which preprocessing or class order is CORRECT. That needs labelled data:
  use scripts/evaluate_model.py on a held-out validation set. Step 7 only
  shows how sensitive the model is, so you know what to test.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from config import EXPECTED_CHECKPOINT_SIZE_BYTES, MODEL_PATH  # noqa: E402

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
report = {"checks": []}


def record(level, name, detail=""):
    report["checks"].append({"level": level.strip("[] "), "name": name, "detail": detail})
    print(f"{level} {name}" + (f" - {detail}" if detail else ""))


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(MODEL_PATH))
    parser.add_argument("--expected-size", type=int, default=EXPECTED_CHECKPOINT_SIZE_BYTES)
    parser.add_argument("--images", help="folder of face crops for the preprocessing sensitivity test")
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--json", help="write the report to this JSON file")
    args = parser.parse_args()

    path = Path(args.checkpoint)
    print(f"Checkpoint: {path}\n")

    # 1-2 ------------------------------------------------------------------
    if not path.exists():
        record(FAIL, "file exists", "not found. Copy xception_model.pt into VeriModal-Backend\\models\\")
        return finish(args, 1)
    size = path.stat().st_size
    report["size_bytes"] = size
    if size == args.expected_size:
        record(OK, "file size", f"{size:,} bytes matches the Google Drive original")
    else:
        record(WARN, "file size", f"{size:,} bytes; Drive original is {args.expected_size:,}. "
                                  "A smaller file means an incomplete download.")
    report["sha256"] = sha256_of(path)
    record(OK, "SHA-256", report["sha256"])

    # 3 --------------------------------------------------------------------
    try:
        import torch
        import timm
    except ImportError as error:
        record(FAIL, "imports", f"{error}. Install: pip install torch torchvision timm "
                                "--extra-index-url https://download.pytorch.org/whl/cpu")
        return finish(args, 1)
    record(OK, "imports", f"torch {torch.__version__}, timm {timm.__version__}, CUDA available: {torch.cuda.is_available()} (not used)")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        record(FAIL, "torch.load(weights_only=True)", f"{type(error).__name__}: {error}")
        return finish(args, 1)
    record(OK, "torch.load(weights_only=True)", f"top-level type {type(checkpoint).__name__}")

    # 4 --------------------------------------------------------------------
    from services.deepfake_classifier import _find_state_dict, _read_checkpoint_settings
    if isinstance(checkpoint, dict):
        listing = {str(k): (f"dict[{len(v)}]" if isinstance(v, dict) else type(v).__name__) for k, v in checkpoint.items()}
        report["top_level_keys"] = listing
        print("      top-level keys:", listing)
    try:
        state_dict, where = _find_state_dict(checkpoint)
    except ValueError as error:
        record(FAIL, "locate weights", str(error))
        return finish(args, 1)
    record(OK, "locate weights", f"{len(state_dict)} tensors under '{where}'")
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}

    settings, sources = _read_checkpoint_settings(checkpoint)
    report["settings"], report["settings_sources"] = settings, sources
    for key, value in settings.items():
        level = OK if not sources[key].startswith("default") else WARN
        record(level, f"setting {key}", f"{value}  <- {sources[key]}")
    if any(s.startswith("default") for s in sources.values()):
        print("      Settings marked 'default (unverified)' are NOT stored in the checkpoint.\n"
              "      They reproduce the original code's assumptions; confirm them against your\n"
              "      training notebook or with scripts/evaluate_model.py on labelled data.")

    # 5 --------------------------------------------------------------------
    fc = state_dict.get("fc.weight")
    if fc is None:
        record(FAIL, "classifier layer", "no 'fc.weight' in the state dict")
        return finish(args, 1)
    record(OK if fc.shape[0] == 2 else FAIL, "classifier outputs", f"fc.weight shape {tuple(fc.shape)} (expected 2 outputs)")
    model = timm.create_model("legacy_xception", pretrained=False, num_classes=2)
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys or result.unexpected_keys:
        record(FAIL, "architecture match", f"missing {list(result.missing_keys)[:5]}, unexpected {list(result.unexpected_keys)[:5]}")
        return finish(args, 1)
    record(OK, "architecture match", "all keys match timm legacy_xception(num_classes=2)")
    model.eval()

    # 6 --------------------------------------------------------------------
    import numpy as np
    torch.set_num_threads(2)
    size_px = settings["input_size"]
    with torch.inference_mode():
        out = model(torch.randn(2, 3, size_px, size_px))
    finite = bool(torch.isfinite(out).all())
    record(OK if finite and tuple(out.shape) == (2, 2) else FAIL, "forward pass (CPU)",
           f"output shape {tuple(out.shape)}, finite: {finite}")

    # 7 --------------------------------------------------------------------
    if args.images:
        import cv2
        from services.deepfake_classifier import preprocess_faces
        files = [p for p in sorted(Path(args.images).rglob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")][: args.max_images]
        if not files:
            record(WARN, "sensitivity test", f"no images found in {args.images}")
        else:
            crops = [cv2.imread(str(f)) for f in files]
            variants = []
            for size_try in sorted({size_px, 224, 299}):
                for name, mean, std in (("ImageNet", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                                        ("0.5/0.5", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])):
                    variants.append((f"{size_try}px {name}", {"input_size": size_try, "mean": mean, "std": std}))
            print("\n      Softmax output [p(class0), p(class1)] per image. This shows sensitivity,\n"
                  "      it does NOT identify the correct setting.\n")
            table = {}
            for label, cfg in variants:
                batch = torch.from_numpy(preprocess_faces(crops, cfg))
                with torch.inference_mode():
                    table[label] = torch.softmax(model(batch), dim=1).numpy()
            header = "image".ljust(28) + "".join(label.rjust(20) for label, _ in variants)
            print("      " + header)
            for index, file in enumerate(files):
                row = file.name[:26].ljust(28) + "".join(
                    f"[{table[l][index][0]:.2f} {table[l][index][1]:.2f}]".rjust(20) for l, _ in variants)
                print("      " + row)
            flips = sum(1 for i in range(len(files))
                        if len({int(table[l][i].argmax()) for l, _ in variants}) > 1)
            level = WARN if flips else OK
            record(level, "preprocessing sensitivity",
                   f"{flips}/{len(files)} images change predicted class depending on preprocessing")
            report["sensitivity"] = {l: v.tolist() for l, v in table.items()}

    print("\nNext: run scripts/evaluate_model.py on a labelled held-out set to measure accuracy "
          "and check the class order (AUC far below 0.5 suggests inverted labels).")
    return finish(args, 0)


def finish(args, code):
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.json}")
    failed = [c for c in report["checks"] if c["level"] == "FAIL"]
    print(f"\nResult: {'FAILED' if failed or code else 'completed'} "
          f"({len(failed)} failing check(s)).")
    return 1 if failed or code else 0


if __name__ == "__main__":
    sys.exit(main())
