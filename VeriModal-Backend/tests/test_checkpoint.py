"""Checkpoint handling, validation gate and resource helpers.

IMPORTANT - what these tests are and are not
--------------------------------------------
PyTorch and timm are not required to run them. The loader tests install tiny
*fake* ``torch`` and ``timm`` modules (numpy based) to exercise the loader's
decision logic: missing file, wrong class count, damaged file, NaN weights,
cached failures, reload on file change. They prove the application degrades
gracefully and reports the right reason. They say NOTHING about whether the
real xception_model.pt is compatible with the real timm ``legacy_xception``;
that is checked on a machine that has the file by
``scripts/validate_checkpoint.py``.
"""

import importlib.machinery
import json
import os
import sys
import time
import types

import numpy as np
import pytest

from services import checkpoint_compat as cc
from services import deepfake_classifier as dc
from services import model_validation as mv
from utils import resources

# ------------------------------------------------------------ fake torch --


class FakeTensor:
    """Minimal tensor stand-in: shape, dtype, is_floating_point."""

    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape = tuple(self.array.shape)
        self.dtype = self.array.dtype

    def is_floating_point(self):
        return np.issubdtype(self.array.dtype, np.floating)


class _Result:
    def __init__(self, missing, unexpected):
        self.missing_keys = missing
        self.unexpected_keys = unexpected


class FakeModel:
    """A tiny 'architecture' with the same naming scheme as the real one's head."""

    def __init__(self, output_is_finite=True):
        self._state = {
            "conv1.weight": FakeTensor(np.zeros((4, 3, 3, 3), dtype=np.float32)),
            "bn1.weight": FakeTensor(np.ones(4, dtype=np.float32)),
            "bn1.num_batches_tracked": FakeTensor(np.zeros((), dtype=np.int64)),
            "fc.weight": FakeTensor(np.zeros((2, 8), dtype=np.float32)),
            "fc.bias": FakeTensor(np.zeros(2, dtype=np.float32)),
        }
        self.output_is_finite = output_is_finite
        self.evaluated = False

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state, strict=False):
        missing = [k for k in self._state if k not in state]
        unexpected = [k for k in state if k not in self._state]
        for key in self._state:
            if key in state:
                self._state[key] = state[key]
        return _Result(missing, unexpected)

    def eval(self):
        self.evaluated = True
        return self

    def __call__(self, batch):
        value = 0.0 if self.output_is_finite else np.nan
        return FakeTensor(np.full((1, 2), value, dtype=np.float32))


class _All:
    def __init__(self, value):
        self.value = bool(value)

    def all(self):
        return self

    def __bool__(self):
        return self.value


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def good_state(prefix="", with_counter=True, head_outputs=2):
    state = {
        "conv1.weight": FakeTensor(np.ones((4, 3, 3, 3), dtype=np.float32)),
        "bn1.weight": FakeTensor(np.ones(4, dtype=np.float32)),
        "fc.weight": FakeTensor(np.ones((head_outputs, 8), dtype=np.float32)),
        "fc.bias": FakeTensor(np.zeros(head_outputs, dtype=np.float32)),
    }
    if with_counter:
        state["bn1.num_batches_tracked"] = FakeTensor(np.zeros((), dtype=np.int64))
    return {prefix + k: v for k, v in state.items()}


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


@pytest.fixture()
def fake_runtime(tmp_path, monkeypatch):
    """Fake torch+timm, a throw-away checkpoint path and a clean classifier cache."""
    box = types.SimpleNamespace(checkpoint=None, load_calls=0, load_error=None,
                                model_finite=True, path=tmp_path / "xception_model.pt")

    def fake_load(path, map_location=None, weights_only=None):
        assert weights_only is True, "the loader must never unpickle arbitrary objects"
        box.load_calls += 1
        if box.load_error is not None:
            raise box.load_error
        return box.checkpoint

    torch = _module(
        "torch",
        load=fake_load,
        set_num_threads=lambda n: None,
        set_num_interop_threads=lambda n: None,
        inference_mode=lambda: _NoGrad(),
        zeros=lambda *shape: FakeTensor(np.zeros(shape, dtype=np.float32)),
        isfinite=lambda tensor: _All(np.all(np.isfinite(tensor.array))),
    )
    timm = _module("timm", create_model=lambda name, pretrained, num_classes:
                   FakeModel(output_is_finite=box.model_finite))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "timm", timm)
    monkeypatch.setattr(dc, "MODEL_PATH", box.path)
    monkeypatch.setattr(mv, "EVALUATION_REPORT_PATH", tmp_path / "evaluation_report.json")
    dc.reset_classifier_cache()
    yield box
    dc.reset_classifier_cache()


def write_checkpoint(box, content=b"x" * 100):
    box.path.write_bytes(content)


# ---------------------------------------------------- checkpoint_compat ----
def test_locate_weights_prefers_model_state_and_ignores_optimizer_entries():
    state = good_state()
    checkpoint = {"model_state": state, "optimizer_state": {"state": {}}, "epoch": 3}
    found, where = cc.locate_weights(checkpoint)
    assert where == "model_state" and found is state


def test_locate_weights_rejects_non_tensor_dicts_and_lists_keys():
    with pytest.raises(ValueError, match="Top-level keys"):
        cc.locate_weights({"model_state": {"a": 1}, "epoch": 2})
    with pytest.raises(ValueError, match="not a dictionary"):
        cc.locate_weights([1, 2, 3])


def test_strip_wrapper_prefix_only_when_every_key_has_it():
    stripped, prefix = cc.strip_wrapper_prefix(good_state("module."))
    assert prefix == "module." and "conv1.weight" in stripped
    mixed = {**good_state("module."), "extra": FakeTensor(np.zeros(1))}
    untouched, prefix = cc.strip_wrapper_prefix(mixed)
    assert prefix is None and untouched is mixed


def test_compare_shapes_categories():
    expected = cc.shapes_of(FakeModel().state_dict())
    assert cc.compare_shapes(cc.shapes_of(good_state()), expected)["compatible"]

    wrong_head = cc.compare_shapes(cc.shapes_of(good_state(head_outputs=1000)), expected)
    assert wrong_head["category"] == "wrong_class_count" and not wrong_head["compatible"]
    assert "classifier layer" in wrong_head["message"]

    foreign = {f"blocks.{i}.weight": (3, 3) for i in range(40)}
    assert cc.compare_shapes(foreign, expected)["category"] == "different_architecture"

    partial = cc.shapes_of(good_state())
    partial["conv1.weight"] = (8, 3, 3, 3)
    assert cc.compare_shapes(partial, expected)["category"] == "partial_mismatch"


def test_compare_shapes_ignores_batch_norm_counters():
    expected = cc.shapes_of(FakeModel().state_dict())
    without = cc.shapes_of(good_state(with_counter=False))
    assert cc.compare_shapes(without, expected)["compatible"]


def test_summarize_checkpoint_reports_contents_without_a_model():
    checkpoint = {"model_state": good_state("module."), "optimizer_state": {"state": {}},
                  "class_to_idx": {"fake": 0, "real": 1}}
    info = cc.summarize_checkpoint(checkpoint)
    assert info["weights_key"] == "model_state" and info["stripped_prefix"] == "module."
    assert info["classifier_outputs"] == 2
    assert info["parameter_count"] == 4 * 3 * 3 * 3 + 4 + 2 * 8 + 2 + 1
    assert info["other_entries"] == ["optimizer_state"]
    assert cc.summarize_checkpoint(42) == {"top_level_type": "int"}


def test_fingerprint_is_cached_and_follows_file_changes(tmp_path):
    f = tmp_path / "w.pt"
    assert cc.file_fingerprint(f) is None and cc.file_signature(f) is None
    f.write_bytes(b"abc")
    first = cc.file_fingerprint(f)
    assert first["size_bytes"] == 3 and len(first["sha256"]) == 64
    assert cc.file_fingerprint(f) == first
    f.write_bytes(b"abcd")
    os.utime(f, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
    second = cc.file_fingerprint(f)
    assert second["sha256"] != first["sha256"] and second["size_bytes"] == 4


# --------------------------------------------------------------- resources --
def test_choose_batch_size_follows_memory_unless_configured():
    assert resources.choose_batch_size(0, None) == 4
    assert [resources.choose_batch_size(0, mb) for mb in (1000, 3000, 5000, 9000)] == [1, 2, 4, 8]
    assert resources.choose_batch_size(3, 100) == 3  # an explicit choice always wins


def test_memory_probes_return_numbers_on_this_platform():
    rss = resources.peak_rss_mb()
    ram = resources.available_ram_mb()
    assert rss is None or rss > 0
    assert ram is None or ram > 0


# ------------------------------------------------------ validation gate ----
def _report(tmp_path, monkeypatch, **overrides):
    report = {
        "dataset": "unit-test data", "unit": "face crops", "n_samples": 500,
        "metrics": {"accuracy": 0.93, "n_samples": 500},
        "label_mapping_warning": None,
        "checkpoint": {"file": "xception_model.pt", "size_bytes": 10, "sha256": "a" * 64},
        "model_settings": {"input_size": 224, "fake_class_index": 1, "engine": "torch",
                           "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    report.update(overrides)
    path = tmp_path / "evaluation_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(mv, "EVALUATION_REPORT_PATH", path)
    return report


def _info(**overrides):
    info = {
        "mode": "checkpoint",
        "fingerprint": {"sha256": "a" * 64},
        "settings": {"input_size": 224, "fake_class_index": 1, "engine": "torch",
                     "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    info.update(overrides)
    return info


def test_gate_without_report_is_unvalidated(tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "EVALUATION_REPORT_PATH", tmp_path / "missing.json")
    status = mv.get_validation_status(_info())
    assert status["validated"] is False and status["status"] == "unvalidated"


def test_gate_accepts_a_report_that_matches_the_model_in_use(tmp_path, monkeypatch):
    _report(tmp_path, monkeypatch)
    status = mv.get_validation_status(_info())
    assert status["validated"] is True and status["status"] == "validated"


@pytest.mark.parametrize("info_overrides, expected_text", [
    ({"fingerprint": {"sha256": "b" * 64}}, "different checkpoint"),
    ({"fingerprint": None}, "could not be identified"),
    ({"settings": {"input_size": 224, "fake_class_index": 0,
                   "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}, "fake_class_index differs"),
    ({"settings": {"input_size": 299, "fake_class_index": 1,
                   "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}, "input_size differs"),
    ({"settings": {"input_size": 224, "fake_class_index": 1,
                   "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}}, "mean differs"),
    ({"settings": {"input_size": 224, "fake_class_index": 1, "engine": "onnxruntime",
                   "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}, "engine differs"),
    ({"settings": None}, "has not been loaded"),
    ({"mode": "test-stub"}, "test stand-in"),
])
def test_gate_rejects_reports_that_do_not_describe_the_model_in_use(
        tmp_path, monkeypatch, info_overrides, expected_text):
    _report(tmp_path, monkeypatch)
    status = mv.get_validation_status(_info(**info_overrides))
    assert status["validated"] is False
    assert expected_text in status["reason"]


def test_gate_rejects_reports_that_do_not_name_their_checkpoint(tmp_path, monkeypatch):
    _report(tmp_path, monkeypatch, checkpoint=None)
    status = mv.get_validation_status(_info())
    assert not status["validated"] and "does not identify the checkpoint" in status["reason"]
    _report(tmp_path, monkeypatch, model_settings=None)
    assert "does not record the preprocessing settings" in mv.get_validation_status(_info())["reason"]


def test_gate_without_model_info_never_validates(tmp_path, monkeypatch):
    _report(tmp_path, monkeypatch)
    assert mv.get_validation_status()["validated"] is False


def test_gate_keeps_existing_accuracy_and_sample_rules(tmp_path, monkeypatch):
    _report(tmp_path, monkeypatch, metrics={"accuracy": 0.5}, n_samples=500)
    assert "below the" in mv.get_validation_status(_info())["reason"]
    _report(tmp_path, monkeypatch, n_samples=10, metrics={"accuracy": 0.99})
    assert "only 10 evaluation samples" in mv.get_validation_status(_info())["reason"]
    _report(tmp_path, monkeypatch, label_mapping_warning="inverted")
    assert "inverted class mapping" in mv.get_validation_status(_info())["reason"]


# ------------------------------------------------------------- the loader --
def test_missing_checkpoint_is_reported_not_raised_by_status(fake_runtime):
    status = dc.get_model_status()
    assert status["state"] == "checkpoint_missing" and status["available"] is False
    with pytest.raises(dc.ModelUnavailableError) as raised:
        dc.load_classifier()
    assert raised.value.code == "checkpoint_missing"
    assert dc.try_load_classifier()["state"] == "checkpoint_missing"  # never raises


def test_compatible_checkpoint_loads_and_reads_its_own_metadata(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {
        "model_state": good_state("module."),
        "optimizer_state": {"state": {}},
        "class_to_idx": {"fake": 0, "real": 1},
        "input_size": 299,
    }
    status = dc.try_load_classifier()
    assert status["state"] == "ready" and status["loaded"] and status["available"]
    assert status["settings"]["fake_class_index"] == 0
    assert status["settings"]["input_size"] == 299
    assert status["settings"]["sources"]["fake_class_index"] == "checkpoint['class_to_idx']"
    assert status["settings"]["sources"]["mean"].startswith("default")  # not stored: stays unverified
    assert status["checkpoint_info"]["other_entries"] == ["optimizer_state"]
    assert status["compatibility"]["compatible"] is True


def test_checkpoint_without_batch_norm_counters_still_loads(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": good_state(with_counter=False)}
    assert dc.try_load_classifier()["state"] == "ready"


def test_wrong_class_count_is_explained_and_not_retried(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": good_state(head_outputs=1000)}
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_incompatible" and status["available"] is False
    assert "classifier layer" in status["unavailable_reason"]
    assert status["compatibility"]["category"] == "wrong_class_count"
    calls = fake_runtime.load_calls
    for _ in range(3):
        with pytest.raises(dc.ModelUnavailableError):
            dc.load_classifier()
    assert fake_runtime.load_calls == calls, "a known-bad file must not be re-read on every request"


def test_replacing_the_checkpoint_clears_a_cached_failure(fake_runtime):
    write_checkpoint(fake_runtime, b"x" * 100)
    fake_runtime.checkpoint = {"model_state": good_state(head_outputs=1000)}
    assert dc.try_load_classifier()["state"] == "checkpoint_incompatible"

    write_checkpoint(fake_runtime, b"y" * 200)  # a different file
    fake_runtime.checkpoint = {"model_state": good_state()}
    assert dc.get_model_status()["state"] == "not_loaded"  # stale failure forgotten
    assert dc.try_load_classifier()["state"] == "ready"


def test_foreign_architecture_and_missing_weights(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": {f"blocks.{i}.w": FakeTensor(np.zeros(2)) for i in range(40)}}
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_incompatible"
    assert "different architecture" in status["unavailable_reason"]

    dc.reset_classifier_cache()
    fake_runtime.checkpoint = {"epoch": 3}
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_incompatible" and "No model weights" in status["unavailable_reason"]


def test_damaged_file_is_reported_as_unreadable(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.load_error = RuntimeError("PytorchStreamReader failed reading zip archive")
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_unreadable"
    assert "incomplete or damaged" in status["unavailable_reason"]


def test_transient_os_errors_are_retried(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.load_error = PermissionError("file is locked")
    assert dc.try_load_classifier()["state"] == "checkpoint_unreadable"
    first = fake_runtime.load_calls
    fake_runtime.load_error = None
    fake_runtime.checkpoint = {"model_state": good_state()}
    assert dc.try_load_classifier()["state"] == "ready"
    assert fake_runtime.load_calls == first + 1


def test_non_finite_weights_are_rejected(fake_runtime):
    write_checkpoint(fake_runtime)
    state = good_state()
    state["conv1.weight"] = FakeTensor(np.full((4, 3, 3, 3), np.nan, dtype=np.float32))
    fake_runtime.checkpoint = {"model_state": state}
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_invalid" and "NaN" in status["unavailable_reason"]


def test_failed_health_check_is_rejected(fake_runtime):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": good_state()}
    fake_runtime.model_finite = False
    status = dc.try_load_classifier()
    assert status["state"] == "checkpoint_invalid" and "health-check" in status["unavailable_reason"]


def test_missing_dependencies_are_not_cached(fake_runtime, monkeypatch):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": good_state()}
    monkeypatch.setattr(dc, "INFERENCE_ENGINE", "torch")
    monkeypatch.setitem(sys.modules, "timm", None)  # makes `import timm` raise ImportError
    monkeypatch.setattr(dc, "find_spec", lambda name: None if name == "timm" else object())
    assert dc.try_load_classifier()["state"] == "missing_dependencies"
    monkeypatch.setitem(sys.modules, "timm", _module(
        "timm", create_model=lambda name, pretrained, num_classes: FakeModel()))
    monkeypatch.setattr(dc, "find_spec", lambda name: object())
    assert dc.try_load_classifier()["state"] == "ready"


def test_idle_unload_frees_the_model_but_keeps_its_settings(fake_runtime, monkeypatch):
    write_checkpoint(fake_runtime)
    fake_runtime.checkpoint = {"model_state": good_state()}
    monkeypatch.setattr(dc, "MODEL_IDLE_UNLOAD_SECONDS", 5)
    assert dc.try_load_classifier()["loaded"]
    dc._state["last_used"] = time.monotonic() - 60
    status = dc.get_model_status()
    assert status["loaded"] is False and status["state"] == "not_loaded"
    assert status["settings"] is not None
    assert dc.try_load_classifier()["state"] == "ready"  # transparently reloaded


def test_stand_in_classifier_is_refused_unless_test_hooks_are_enabled(monkeypatch):
    monkeypatch.setattr(dc, "ENABLE_TEST_HOOKS", False)
    with pytest.raises(RuntimeError, match="disabled"):
        dc.set_classifier_override(lambda crops: [0.5] * len(crops))
    dc.set_classifier_override(None)  # clearing is always allowed
    assert dc.get_model_status()["mode"] == "checkpoint"


def test_stand_in_classifier_is_labelled_and_never_validated(fake_runtime, tmp_path, monkeypatch):
    _report(tmp_path, monkeypatch)
    dc.set_classifier_override(lambda crops: [0.5] * len(crops))
    status = dc.get_model_status()
    assert status["state"] == "test_stub" and status["mode"] == "test-stub"
    assert status["validation"]["validated"] is False
    assert "test stand-in" in status["validation"]["reason"]


def test_health_endpoint_exposes_the_model_state(client):
    body = client.get("/api/health").get_json()["visual_model"]
    assert body["state"] in {
        "missing_dependencies", "checkpoint_missing", "not_loaded", "ready", "loading",
        "checkpoint_unreadable", "checkpoint_incompatible", "checkpoint_invalid", "load_failed",
    }
    assert "loaded" in body and "validation_reason" in body
