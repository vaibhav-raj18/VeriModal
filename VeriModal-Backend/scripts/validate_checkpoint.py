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
  8. Preprocessing equals the repository's own torchvision pipeline.
  9. The application's own loader accepts the checkpoint.
 10. If onnxruntime is installed: the optional ONNX engine reproduces PyTorch's
     logits for this checkpoint (the cross-check that could not be run in the
     cloud environment where the engine was written).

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
        record(WARN, "imports", f"{error}. The authoritative PyTorch/timm checks (steps 3, 5, 6, 8, 10) "
                                "were NOT performed. Install: pip install torch torchvision timm "
                                "--index-url https://download.pytorch.org/whl/cpu")
        return static_checks_without_torch(path, args)
    record(OK, "imports", f"torch {torch.__version__}, timm {timm.__version__}, CUDA available: {torch.cuda.is_available()} (not used)")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        record(FAIL, "torch.load(weights_only=True)", f"{type(error).__name__}: {error}")
        return finish(args, 1)
    record(OK, "torch.load(weights_only=True)", f"top-level type {type(checkpoint).__name__}")

    # 4 --------------------------------------------------------------------
    from services.checkpoint_compat import (
        compare_shapes, locate_weights, shapes_of, strip_wrapper_prefix, summarize_checkpoint,
    )
    from services.deepfake_classifier import _read_checkpoint_settings
    info = summarize_checkpoint(checkpoint)
    report["checkpoint_info"] = info
    for key, value in (info.get("top_level_keys") or {}).items():
        print(f"      top-level entry: {key}: {value}")
    try:
        state_dict, where = locate_weights(checkpoint)
    except ValueError as error:
        record(FAIL, "locate weights", str(error))
        return finish(args, 1)
    record(OK, "locate weights", f"{info['tensor_count']} tensors under '{where}', "
                                 f"{info['parameter_count']:,} values, dtypes {info['dtypes']}")
    if info.get("other_entries"):
        record(OK, "extra training entries",
               f"{info['other_entries']} are present in the file (ignored; they are not needed for inference)")
    state_dict, prefix = strip_wrapper_prefix(state_dict)
    if prefix:
        record(OK, "wrapper prefix", f"'{prefix}' removed from every key")

    settings, sources = _read_checkpoint_settings(checkpoint)
    report["settings"], report["settings_sources"] = settings, sources
    for key, value in settings.items():
        level = OK if not sources[key].startswith("default") else WARN
        record(level, f"setting {key}", f"{value}  <- {sources[key]}")
    if any(s.startswith("default") for s in sources.values()):
        print("      Settings marked 'default (unverified)' are NOT stored in the checkpoint.\n"
              "      They reproduce what the repository's own scripts (test_xception.py,\n"
              "      compare_preprocessing.py) assume; confirm them with scripts/evaluate_model.py\n"
              "      on labelled data.")

    # 5 --------------------------------------------------------------------
    model = timm.create_model("legacy_xception", pretrained=False, num_classes=2)
    compat = compare_shapes(shapes_of(state_dict), shapes_of(model.state_dict()))
    report["compatibility"] = compat
    counts = compat["counts"]
    if not compat["compatible"]:
        record(FAIL, "architecture match", compat["message"])
        print(f"      missing {compat['missing'][:5]}\n      unexpected {compat['unexpected'][:5]}\n"
              f"      shape mismatches {compat['shape_mismatches'][:3]}")
        return finish(args, 1)
    record(OK, "architecture match",
           f"all {counts['expected']} tensors match timm legacy_xception(num_classes=2)")
    result = model.load_state_dict(state_dict, strict=False)
    leftover = [k for k in list(result.missing_keys) + list(result.unexpected_keys)
                if not k.endswith("num_batches_tracked")]
    if leftover:
        record(FAIL, "load_state_dict", f"leftover keys {leftover[:5]}")
        return finish(args, 1)
    non_finite = [n for n, t in model.state_dict().items()
                  if t.is_floating_point() and not bool(torch.isfinite(t).all())]
    record(OK if not non_finite else FAIL, "weights are finite",
           "no NaN/Inf found" if not non_finite else f"NaN/Inf in {non_finite[:3]}")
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

    # 6b -------------------------------------------------------------------
    onnx_parity(model, state_dict, settings, args.images)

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

    # 8 --------------------------------------------------------------------
    parity_check(settings, args.images)

    # 9 --------------------------------------------------------------------
    application_loader_check(args)

    print("\nNext: run scripts/evaluate_model.py on a labelled held-out set to measure accuracy "
          "and check the class order (AUC far below 0.5 suggests inverted labels).")
    return finish(args, 0)


def application_loader_check(args):
    if Path(args.checkpoint).resolve() == Path(MODEL_PATH).resolve():
        from services.deepfake_classifier import reset_classifier_cache, try_load_classifier
        reset_classifier_cache()
        status = try_load_classifier()
        record(OK if status["state"] == "ready" else FAIL, "application loader",
               f"state '{status['state']}', engine '{status.get('engine')}'"
               + (f": {status['unavailable_reason']}" if status["unavailable_reason"] else
                  " (the backend will use this checkpoint as is)"))
    else:
        record(WARN, "application loader", "skipped: --checkpoint is not the configured MODEL_PATH")


def static_checks_without_torch(path, args):
    """What can still be established without PyTorch: structure, shapes, finiteness, the app loader.

    The architecture comparison here is against VeriModal's own reference spec of
    timm's legacy_xception, NOT against timm itself - run this script again with
    PyTorch + timm installed for the authoritative answer.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import inspect_checkpoint

    try:
        info = inspect_checkpoint.inspect(path)
    except Exception as error:  # noqa: BLE001
        record(FAIL, "torch-free inspection", f"{type(error).__name__}: {error}")
        return finish(args, 1)
    report["inspection"] = info
    contents, arch, weights = info["contents"], info["architecture"], info["weights"]
    record(OK if not info["zip"]["first_bad_entry"] else FAIL, "zip container",
           f"{info['zip']['entries']} entries, CRC32 " + ("all OK" if not info["zip"]["first_bad_entry"]
                                                          else f"BAD: {info['zip']['first_bad_entry']}"))
    record(OK, "locate weights (safe reader)",
           f"{contents['tensor_count']} tensors under '{contents['weights_key']}', "
           f"{contents['parameter_count']:,} values, dtypes {contents['dtypes']}")
    record(OK if arch["compatible"] and arch["same_order"] else FAIL,
           "architecture match (reference spec, not timm)",
           f"{arch['counts']['checkpoint']} tensors vs {arch['counts']['expected']} expected; "
           f"same order: {arch['same_order']}" + ("" if arch["compatible"] else f" - {arch['message']}"))
    bad = len(weights["non_finite_tensors"]) + len(weights["negative_running_var"])
    record(OK if not bad else FAIL, "weights are finite",
           "no NaN/Inf, no negative batch-norm variance" if not bad else "NaN/Inf or negative running_var found")
    record(WARN, "settings", f"{', '.join(info.get('not_recorded', []))} are not stored in the checkpoint; "
                             "defaults from config.py are used and stay UNVERIFIED")
    application_loader_check(args)
    print("\nPyTorch/timm are not installed, so the authoritative load, the forward pass and the ONNX-vs-PyTorch\n"
          "cross-check did NOT run. Install them and re-run this script for those.")
    return finish(args, 0)


def onnx_parity(model, state_dict, settings, images_folder):
    """The optional ONNX engine must give the same logits as PyTorch for THIS checkpoint."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        record(WARN, "ONNX engine parity", "onnxruntime is not installed; the ONNX engine was not cross-checked "
                                           "(only needed if you want to use it: VERIMODAL_INFERENCE_ENGINE=onnx)")
        return
    import cv2
    import numpy as np
    import torch
    from services.deepfake_classifier import preprocess_faces
    from services.onnx_engine import OnnxXception

    size = settings["input_size"]
    try:
        engine = OnnxXception({n: t.detach().cpu().numpy() for n, t in state_dict.items()}, size, threads=2)
    except Exception as error:  # noqa: BLE001
        record(FAIL, "ONNX engine parity", f"the ONNX graph could not be built: {type(error).__name__}: {error}")
        return

    # Deterministic synthetic INPUT (never weights): this is a numerical comparison, not a prediction.
    batches = {"seeded noise": np.random.default_rng(0).standard_normal((3, 3, size, size)).astype("float32")}
    if images_folder:
        files = [f for f in sorted(Path(images_folder).rglob("*")) if f.suffix.lower() in (".jpg", ".jpeg", ".png")][:6]
        crops = [c for c in (cv2.imread(str(f)) for f in files) if c is not None]
        if crops:
            batches["your face crops"] = preprocess_faces(crops, settings)

    worst_logit = worst_prob = 0.0
    for label, batch in batches.items():
        with torch.inference_mode():
            reference = model(torch.from_numpy(batch)).numpy()
        ours = engine.logits(batch)
        scale = max(float(np.abs(reference).max()), 1.0)
        worst_logit = max(worst_logit, float(np.abs(reference - ours).max()) / scale)
        softmax = lambda z: np.exp(z - z.max(axis=1, keepdims=True)) / np.exp(z - z.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)
        worst_prob = max(worst_prob, float(np.abs(softmax(reference) - softmax(ours)).max()))
    passed = worst_logit < 1e-3 and worst_prob < 1e-3
    record(OK if passed else FAIL, "ONNX engine parity",
           f"max relative logit difference {worst_logit:.2e}, max probability difference {worst_prob:.2e} "
           f"over {', '.join(batches)} (limit 1e-3)"
           + ("" if passed else ". Do NOT use the ONNX engine for this checkpoint: "
                                "set VERIMODAL_INFERENCE_ENGINE=torch and report the problem."))
    report["onnx_parity"] = {"max_relative_logit_difference": worst_logit,
                             "max_probability_difference": worst_prob, "inputs": list(batches)}


def parity_check(settings, images_folder):
    """The backend's preprocessing must equal the repository's own torchvision pipeline."""
    try:
        from torchvision import transforms
    except ImportError:
        record(WARN, "preprocessing parity", "torchvision is not installed; skipped")
        return
    import cv2
    import numpy as np
    from PIL import Image
    from services.deepfake_classifier import preprocess_faces

    crops = []
    if images_folder:
        for f in sorted(Path(images_folder).rglob("*"))[:200]:
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                image = cv2.imread(str(f))
                if image is not None:
                    crops.append(image)
            if len(crops) >= 6:
                break
    if not crops:  # deterministic synthetic INPUT (not weights): shapes and arithmetic only
        rng = np.random.default_rng(0)
        crops = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((300, 260), (120, 90))]

    size = settings["input_size"]
    reference_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=settings["mean"], std=settings["std"]),
    ])
    ours = preprocess_faces(crops, settings)
    reference = np.stack([
        reference_transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))).numpy() for c in crops
    ])
    difference = float(np.abs(ours - reference).max())
    record(OK if difference < 1e-4 else FAIL, "preprocessing parity",
           f"max abs difference to torchvision Resize+ToTensor+Normalize (as in test_xception.py) "
           f"is {difference:.2e} over {len(crops)} image(s)")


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
