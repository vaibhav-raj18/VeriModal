"""ONNX engine: graph wiring checked against an independent NumPy implementation.

The weights here are RANDOM numbers used only to exercise the graph's
arithmetic (strides, padding, grouping, batch-norm order, residual adds). They
are not a model, produce no meaningful predictions, and are never used by the
application. The scaled-down architecture (channels divided by 16) keeps the
loops fast; the structure is identical to full Xception.
"""

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from services.onnx_engine import OnnxXception, build_onnx_model  # noqa: E402
from services.xception_reference import (  # noqa: E402
    FULL_XCEPTION,
    count_learnable_parameters,
    reference_state_shapes,
    xception,
)

SMALL = xception(scale=16)
SIZE = 75  # smallest convenient input that survives all five downsamplings


# ------------------------------------------------- the architecture spec --
def test_reference_spec_matches_published_parameter_counts():
    # 22,855,952 is the published size of Xception with a 1000-class head.
    assert count_learnable_parameters(reference_state_shapes(1000)) == 22_855_952
    assert count_learnable_parameters(reference_state_shapes(2)) == 20_811_050
    shapes = reference_state_shapes(2)
    assert len(shapes) == 276 and shapes["fc.weight"] == (2, 2048)
    assert sum(1 for k in shapes if k.endswith("num_batches_tracked")) == 40


def test_reference_names_follow_pytorch_module_registration_order():
    names = list(reference_state_shapes(2))
    assert names[:3] == ["conv1.weight", "bn1.weight", "bn1.bias"]
    assert "block1.rep.0.conv1.weight" in names        # first ReLU removed in block1
    assert "block2.rep.1.conv1.weight" in names        # ReLU at 0, separable conv at 1
    assert "block1.skip.weight" in names and "block4.skip.weight" not in names
    assert names[-2:] == ["fc.weight", "fc.bias"]


# ----------------------------------------------- independent numpy model --
def np_conv(x, w, stride=1, pad=0, groups=1):
    n, _c, h, wd = x.shape
    o, cg, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho, wo = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
    out = np.zeros((n, o, ho, wo), dtype=np.float64)
    og = o // groups
    for g in range(groups):
        xs, ws = xp[:, g * cg:(g + 1) * cg], w[g * og:(g + 1) * og]
        for i in range(kh):
            for j in range(kw):
                patch = xs[:, :, i:i + stride * (ho - 1) + 1:stride, j:j + stride * (wo - 1) + 1:stride]
                out[:, g * og:(g + 1) * og] += np.einsum("nchw,oc->nohw", patch, ws[:, :, i, j])
    return out


def np_bn(x, weights, prefix, eps=1e-5):
    g = lambda s: weights[f"{prefix}.{s}"].reshape(1, -1, 1, 1).astype(np.float64)  # noqa: E731
    return (x - g("running_mean")) / np.sqrt(g("running_var") + eps) * g("weight") + g("bias")


def np_maxpool(x, stride):
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    ho, wo = (x.shape[2] + 2 - 3) // stride + 1, (x.shape[3] + 2 - 3) // stride + 1
    out = np.full((x.shape[0], x.shape[1], ho, wo), -np.inf)
    for i in range(3):
        for j in range(3):
            out = np.maximum(out, xp[:, :, i:i + stride * (ho - 1) + 1:stride, j:j + stride * (wo - 1) + 1:stride])
    return out


def reference_forward(weights, x, arch):
    """Xception forward written layer by layer, the way a PyTorch Module would run it."""
    relu = lambda a: np.maximum(a, 0)  # noqa: E731
    x = relu(np_bn(np_conv(x, weights["conv1.weight"], stride=2), weights, "bn1"))
    x = relu(np_bn(np_conv(x, weights["conv2.weight"]), weights, "bn2"))
    for b in arch.blocks:
        rep = []  # rebuilt from the block definition, independently of block_layout()
        for i in range(b.reps):
            if b.grow_first:
                inc, outc = (b.in_channels if i == 0 else b.out_channels), b.out_channels
            else:
                inc, outc = b.in_channels, (b.in_channels if i < b.reps - 1 else b.out_channels)
            rep += [("relu",), ("sep", inc), ("bn",)]
        if not b.start_with_relu:
            rep = rep[1:]
        if b.stride != 1:
            rep.append(("pool",))
        y = x
        for index, layer in enumerate(rep):
            base = f"{b.name}.rep.{index}"
            if layer[0] == "relu":
                y = relu(y)
            elif layer[0] == "sep":
                y = np_conv(y, weights[f"{base}.conv1.weight"], pad=1, groups=layer[1])
                y = np_conv(y, weights[f"{base}.pointwise.weight"])
            elif layer[0] == "bn":
                y = np_bn(y, weights, base)
            else:
                y = np_maxpool(y, b.stride)
        if f"{b.name}.skip.weight" in weights:
            skip = np_bn(np_conv(x, weights[f"{b.name}.skip.weight"], stride=b.stride), weights, f"{b.name}.skipbn")
        else:
            skip = x
        x = y + skip
    for conv, bn in (("conv3", "bn3"), ("conv4", "bn4")):
        c = weights[f"{conv}.conv1.weight"].shape[0]
        x = np_conv(x, weights[f"{conv}.conv1.weight"], pad=1, groups=c)
        x = relu(np_bn(np_conv(x, weights[f"{conv}.pointwise.weight"]), weights, bn))
    x = x.mean(axis=(2, 3))
    return x @ weights["fc.weight"].T.astype(np.float64) + weights["fc.bias"].astype(np.float64)


def random_test_weights(arch, seed=0):
    """RANDOM numbers (test inputs for the graph's arithmetic; not a model)."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in reference_state_shapes(2, arch).items():
        if name.endswith("num_batches_tracked"):
            continue
        if name.endswith("running_var"):
            weights[name] = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        elif name.endswith(("running_mean", ".bias")):
            weights[name] = rng.normal(0, 0.1, shape).astype(np.float32)
        elif name.endswith("bn1.weight") or ".rep." in name and name.endswith(".weight") and len(shape) == 1:
            weights[name] = rng.uniform(0.8, 1.2, shape).astype(np.float32)
        else:
            fan = max(1, int(np.prod(shape[1:])))
            weights[name] = rng.normal(0, 1 / np.sqrt(fan), shape).astype(np.float32)
    return weights


@pytest.fixture(scope="module")
def small_engine():
    weights = random_test_weights(SMALL)
    return weights, OnnxXception(weights, SIZE, threads=1, arch=SMALL)


def test_graph_matches_an_independent_numpy_implementation(small_engine):
    weights, engine = small_engine
    x = np.random.default_rng(1).normal(0, 1, (2, 3, SIZE, SIZE)).astype(np.float32)
    expected = reference_forward(weights, x.astype(np.float64), SMALL)
    actual = engine.logits(x)
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
    # the comparison must not be vacuous: different inputs give different logits
    assert np.abs(actual[0] - actual[1]).max() > 1e-4


def test_batching_does_not_change_results(small_engine):
    _, engine = small_engine
    x = np.random.default_rng(2).normal(0, 1, (3, 3, SIZE, SIZE)).astype(np.float32)
    together = engine.logits(x)
    apart = np.concatenate([engine.logits(x[i:i + 1]) for i in range(3)])
    np.testing.assert_allclose(together, apart, rtol=1e-4, atol=1e-5)


def test_a_wrong_wiring_would_be_caught(small_engine):
    """Guard against a vacuous comparison: perturb one weight and the logits must move."""
    weights, engine = small_engine
    x = np.random.default_rng(3).normal(0, 1, (1, 3, SIZE, SIZE)).astype(np.float32)
    broken = dict(weights)
    broken["block5.rep.1.pointwise.weight"] = broken["block5.rep.1.pointwise.weight"] * 2
    other = OnnxXception(broken, SIZE, threads=1, arch=SMALL)
    assert np.abs(engine.logits(x) - other.logits(x)).max() > 1e-4


def test_build_rejects_missing_and_misshaped_tensors():
    weights = random_test_weights(SMALL)
    missing = dict(weights)
    del missing["block3.skip.weight"]
    with pytest.raises(KeyError, match="block3.skip.weight"):
        build_onnx_model(missing, SIZE, SMALL)
    wrong = dict(weights)
    wrong["fc.weight"] = np.zeros((1000, SMALL.conv4_out), dtype=np.float32)
    with pytest.raises(ValueError, match="fc.weight"):
        build_onnx_model(wrong, SIZE, SMALL)


def test_full_size_graph_builds_without_weights_data_errors():
    """The full architecture's graph serialises and loads (zero weights; no inference run)."""
    weights = {k: np.zeros(v, dtype=np.float32)
               for k, v in reference_state_shapes(2, FULL_XCEPTION).items()
               if not k.endswith("num_batches_tracked")}
    for k in list(weights):
        if k.endswith("running_var"):
            weights[k] += 1
    engine = OnnxXception(weights, 224, threads=1)
    out = engine.logits(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert out.shape == (1, 2) and np.isfinite(out).all()


# ------------------------------------- full size, real weights (optional) --
def test_full_size_graph_with_the_real_checkpoint_matches_numpy():
    """Real weights, real 224x224 input size, compared with an independent float64 forward pass.

    This checks the GRAPH ARITHMETIC at full size. It is not a comparison with
    PyTorch/timm (see scripts/validate_checkpoint.py for that) and says nothing
    about accuracy. Skipped when the checkpoint has not been reconstructed.
    """
    from pathlib import Path

    from services.checkpoint_compat import locate_weights
    from services.checkpoint_reader import load_tensors, read_checkpoint

    path = Path(__file__).resolve().parents[1] / "models" / "xception_model.pt"
    if not path.is_file():
        pytest.skip("models/xception_model.pt not present")
    obj, prefix = read_checkpoint(path)
    refs, _ = locate_weights(obj)
    weights = load_tensors(path, prefix, refs)
    x = np.random.default_rng(1).standard_normal((1, 3, 224, 224)).astype("float32")  # a test INPUT, not weights
    expected = reference_forward({k: v.astype(np.float64) if v.dtype.kind == "f" else v
                                  for k, v in weights.items()}, x.astype(np.float64), FULL_XCEPTION)
    got = OnnxXception(weights, 224, threads=2).logits(x)
    assert np.abs(expected - got).max() / max(np.abs(expected).max(), 1.0) < 1e-4
    assert expected.argmax(1).tolist() == got.argmax(1).tolist()
