"""Tests for the checkpoint recovery and inspection tools.

Everything here is built from SYNTHETIC data created inside the test:
  * a small RAR5 "stored" multi-volume archive writer, used to exercise
    scripts/reconstruct_checkpoint.py (the real archive is not needed);
  * a tiny PyTorch-format zip written by hand (no torch), used to exercise the
    allow-listed reader and scripts/inspect_checkpoint.py.
These tests prove the tools' logic; they say nothing about the real model.
"""

import collections
import hashlib
import io
import pickle
import struct
import sys
import types
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))

import reconstruct_checkpoint as rc  # noqa: E402
from services import checkpoint_reader as reader  # noqa: E402


# ------------------------------------------------------- RAR5 test writer --
def vint(value):
    out = bytearray()
    while True:
        low = value & 0x7F
        value >>= 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def block(kind, flags, specific=b"", data_size=None, extra=b""):
    """One RAR5 block header (bytes), without its data area."""
    body = vint(kind) + vint(flags)
    if extra:
        body += vint(len(extra))
    if data_size is not None:
        body += vint(data_size)
    body += specific + extra
    size = vint(len(body))
    return struct.pack("<I", zlib.crc32(size + body)) + size + body


def main_header(volume_index, multi=True):
    flags = (0x1 | (0x2 if volume_index else 0)) if multi else 0
    specific = vint(flags) + (vint(volume_index) if volume_index else b"")
    return block(1, 0, specific)


def file_header(name, piece, total_size, crc, method=0, from_prev=False, to_next=False, encrypted=False):
    header_flags = 0x2 | (0x8 if from_prev else 0) | (0x10 if to_next else 0)
    specific = (vint(0x4)                       # file flags: CRC present
                + vint(total_size) + vint(0)    # unpacked size, attributes
                + struct.pack("<I", crc)
                + vint(method << 7) + vint(1)   # compression info, host OS
                + vint(len(name)) + name.encode())
    extra = b""
    if encrypted:
        record = vint(0x01) + b"\x00" * 4       # type 1 = file encryption record
        extra = vint(len(record)) + record
    return block(2, header_flags | (0x1 if extra else 0), specific, data_size=len(piece), extra=extra)


def end_header(more):
    return block(5, 0, vint(0x1 if more else 0))


def write_archive(folder, data, piece_size, stem="model", name="model.pt", method=0, encrypted=False):
    """Write ``<stem>.partNN.rar`` volumes holding ``data`` split every ``piece_size`` bytes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pieces = [data[i:i + piece_size] for i in range(0, len(data), piece_size)] or [b""]
    whole_crc = zlib.crc32(data)
    paths = []
    for index, piece in enumerate(pieces):
        last = index == len(pieces) - 1
        crc = whole_crc if last else zlib.crc32(piece)
        raw = (rc.RAR5_SIGNATURE + main_header(index, multi=len(pieces) > 1)
               + file_header(name, piece, len(data), crc, method=method,
                             from_prev=index > 0, to_next=not last, encrypted=encrypted)
               + piece + end_header(more=not last))
        path = folder / f"{stem}.part{index + 1:02d}.rar"
        path.write_bytes(raw)
        paths.append(path)
    return paths


@pytest.fixture
def payload():
    return bytes(np.random.default_rng(7).integers(0, 256, 5000, dtype=np.uint8))


# --------------------------------------------------------------- volumes --
def test_discover_orders_volumes_numerically(tmp_path, payload):
    write_archive(tmp_path, payload * 3, 1500, stem="m")      # > 9 volumes -> part10 must sort after part09
    found = rc.discover_volumes(tmp_path)
    assert [p.name for p in found] == [f"m.part{i:02d}.rar" for i in range(1, len(found) + 1)]
    assert len(found) == 10


def test_discover_accepts_first_volume_path(tmp_path, payload):
    paths = write_archive(tmp_path, payload, 2000)
    assert rc.discover_volumes(paths[0]) == paths


def test_missing_middle_volume_is_reported(tmp_path, payload):
    paths = write_archive(tmp_path, payload, 1000)
    paths[2].unlink()
    with pytest.raises(rc.RarError, match=r"missing volume.*\[3\]"):
        rc.discover_volumes(tmp_path)


def test_missing_last_volume_is_reported(tmp_path, payload):
    paths = write_archive(tmp_path, payload, 1000)
    paths[-1].unlink()
    volumes = rc.discover_volumes(tmp_path)           # numbering has no gap ...
    with pytest.raises(rc.RarError, match="last volume.*missing"):   # ... but the archive says more follow
        rc.inspect_archive(volumes)


def test_duplicate_volume_number_is_reported(tmp_path, payload):
    paths = write_archive(tmp_path, payload, 1000)
    (tmp_path / "model.part3.rar").write_bytes(paths[2].read_bytes())   # same number, different spelling
    with pytest.raises(rc.RarError, match="duplicate"):
        rc.discover_volumes(tmp_path)


def test_two_archives_in_one_folder_are_refused(tmp_path, payload):
    write_archive(tmp_path, payload, 2000, stem="a")
    write_archive(tmp_path, payload, 2000, stem="b")
    with pytest.raises(rc.RarError, match="several archives"):
        rc.discover_volumes(tmp_path)


def test_folder_without_volumes(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(rc.RarError, match="no '\\*.partNN.rar' volumes"):
        rc.discover_volumes(tmp_path)


# ------------------------------------------------------------ extraction --
def test_multi_volume_roundtrip_matches_byte_for_byte(tmp_path, payload):
    paths = write_archive(tmp_path / "parts", payload, 1200)
    out = tmp_path / "out" / "model.pt"
    report = rc.extract(paths, out)
    assert out.read_bytes() == payload
    assert report["status"] == "reconstructed"
    assert report["size_bytes"] == len(payload)
    assert report["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["crc32"] == f"{zlib.crc32(payload):08x}" and report["crc32_verified_against_archive"]
    assert not list(out.parent.glob("*.partial"))


def test_naive_concatenation_would_be_wrong(tmp_path, payload):
    """Why a plain `copy /b` of the volumes is not acceptable."""
    paths = write_archive(tmp_path, payload, 1200)
    assert b"".join(p.read_bytes() for p in paths) != payload


def test_single_volume_archive(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 10_000)
    assert len(paths) == 1
    out = tmp_path / "model.pt"
    assert rc.extract(paths, out)["sha256"] == hashlib.sha256(payload).hexdigest()


def test_corrupted_data_byte_is_detected_and_nothing_is_installed(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    raw = bytearray(paths[1].read_bytes())
    raw[len(raw) // 2] ^= 0xFF                         # flip one bit inside volume 2's data
    paths[1].write_bytes(bytes(raw))
    out = tmp_path / "model.pt"
    with pytest.raises(rc.RarError, match="corrupted volume"):      # caught per volume, before the final check
        rc.extract(paths, out)
    assert not out.exists() and not list(tmp_path.glob("*.partial"))


def test_corrupted_last_piece_fails_the_whole_file_crc(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    raw = bytearray(paths[-1].read_bytes())
    # The last piece's data sits just before the end-of-archive block.
    raw[len(raw) - len(end_header(False)) - 1] ^= 0x01
    paths[-1].write_bytes(bytes(raw))
    with pytest.raises(rc.RarError, match="whole-file CRC32"):
        rc.extract(paths, tmp_path / "model.pt")


def test_damaged_header_is_detected(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    raw = bytearray(paths[0].read_bytes())
    raw[len(rc.RAR5_SIGNATURE) + 6] ^= 0x10            # inside the main header
    paths[0].write_bytes(bytes(raw))
    with pytest.raises(rc.RarError, match="header failed its CRC32"):
        rc.inspect_archive(paths)


def test_truncated_volume_is_detected(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    paths[1].write_bytes(paths[1].read_bytes()[:-30])
    with pytest.raises(rc.RarError):
        rc.inspect_archive(paths)


def test_not_a_rar_file(tmp_path):
    bad = tmp_path / "x.part01.rar"
    bad.write_bytes(b"PK\x03\x04 definitely a zip")
    with pytest.raises(rc.RarError, match="signature"):
        rc.parse_volume(bad)


def test_swapped_volumes_are_detected(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    a, b, tmp = paths[1], paths[2], tmp_path / "p" / "swap.tmp"
    a.rename(tmp); b.rename(a); tmp.rename(b)
    with pytest.raises(rc.RarError, match="volume number"):
        rc.inspect_archive(rc.discover_volumes(tmp_path / "p"))


def test_compressed_archive_is_refused_not_guessed(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 2000, method=3)
    with pytest.raises(rc.RarError, match="compressed.*WinRAR or 7-Zip"):
        rc.inspect_archive(paths)


def test_encrypted_archive_is_refused(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 2000, encrypted=True)
    with pytest.raises(rc.RarError, match="encrypted"):
        rc.inspect_archive(paths)


# ------------------------------------------------------ existing output --
def test_existing_identical_output_is_left_alone(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    out = tmp_path / "model.pt"
    out.write_bytes(payload)
    assert rc.extract(paths, out)["status"] == "already_present_identical"
    assert not list(tmp_path.glob("*.partial"))


def test_existing_different_output_is_never_overwritten_by_default(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    out = tmp_path / "model.pt"
    out.write_bytes(b"someone else's checkpoint")
    with pytest.raises(rc.RarError, match="DIFFERENT file"):
        rc.extract(paths, out)
    assert out.read_bytes() == b"someone else's checkpoint"
    assert not list(tmp_path.glob("*.partial"))


def test_replace_keeps_the_old_file(tmp_path, payload):
    paths = write_archive(tmp_path / "p", payload, 1200)
    out = tmp_path / "model.pt"
    out.write_bytes(b"old")
    report = rc.extract(paths, out, replace=True)
    kept = Path(report["previous_file_kept_as"])
    assert kept.read_bytes() == b"old" and out.read_bytes() == payload


# ---------------------------------------------------------------- zip check --
def test_zip_container_entries_are_verified(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("a/data.pkl", b"abc"); z.writestr("a/data/0", b"defg")
    info = rc.check_zip_container(good)
    assert info == {"is_zip": True, "entries": 2, "first_bad_entry": None}

    raw = bytearray(good.read_bytes())
    raw[raw.index(b"defg")] ^= 0xFF                       # corrupt stored data
    bad = tmp_path / "bad.zip"
    bad.write_bytes(bytes(raw))
    assert rc.check_zip_container(bad)["first_bad_entry"] == "a/data/0"
    assert rc.check_zip_container(tmp_path / "good.zip")["is_zip"]


def test_cli_list_writes_nothing_and_failure_returns_1(tmp_path, payload, capsys):
    write_archive(tmp_path / "p", payload, 1500)
    out = tmp_path / "out.pt"
    assert rc.main([str(tmp_path / "p"), str(out), "--list"]) == 0
    assert not out.exists()
    assert rc.main([str(tmp_path / "nothing-here"), str(out)]) == 1
    assert "[FAIL]" in capsys.readouterr().out


def test_cli_extracts_and_writes_json(tmp_path, payload, capsys):
    write_archive(tmp_path / "p", payload, 1500)
    out, report_file = tmp_path / "out.pt", tmp_path / "r.json"
    assert rc.main([str(tmp_path / "p"), str(out), "--json", str(report_file)]) == 0
    assert out.read_bytes() == payload and report_file.exists()


def test_real_archive_parts_are_complete_when_present():
    """Read-only check of the uploaded model_parts/ (skipped on a checkout without them)."""
    folder = BACKEND.parent / "model_parts"
    if not folder.is_dir() or not list(folder.glob("*.part*.rar")):
        pytest.skip("model_parts/ not present")
    volumes = rc.discover_volumes(folder)
    member, pieces = rc.inspect_archive(volumes)
    assert len(volumes) == 24 and member == "xception_model.pt"
    assert pieces[0][1].unpacked_size == 250_177_879


# =========================================================================
# Safe reader and inspect_checkpoint.py (synthetic torch-format files)
# =========================================================================
class _FakeTorch:
    """Registers just enough of ``torch`` for pickle to write torch-style GLOBAL opcodes."""

    def __init__(self, monkeypatch):
        torch = types.ModuleType("torch")
        utils = types.ModuleType("torch._utils")

        def _rebuild_tensor_v2(*args):
            raise AssertionError("never called when writing")

        _rebuild_tensor_v2.__module__ = "torch._utils"
        _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"   # pickle looks it up by this name
        utils._rebuild_tensor_v2 = _rebuild_tensor_v2
        for kind in ("FloatStorage", "LongStorage"):
            cls = type(kind, (), {"__module__": "torch"})
            setattr(torch, kind, cls)
        torch._utils = utils
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "torch._utils", utils)
        self.torch, self.rebuild = torch, _rebuild_tensor_v2


class _Storage:
    def __init__(self, key, kind, numel):
        self.key, self.kind, self.numel = key, kind, numel


class _TensorStub:
    def __init__(self, fake, storage, shape):
        self.fake, self.storage, self.shape = fake, storage, shape

    def __reduce__(self):
        stride, step = [], 1
        for dim in reversed(self.shape):
            stride.insert(0, step); step *= dim
        return (self.fake.rebuild, (self.storage, 0, tuple(self.shape), tuple(stride), False,
                                    collections.OrderedDict()))


class _TorchPickler(pickle.Pickler):
    def __init__(self, file, fake):
        super().__init__(file, protocol=2)
        self.fake = fake

    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            return ("storage", getattr(self.fake.torch, obj.kind), obj.key, "cpu", obj.numel)
        return None


def write_torch_zip(path, monkeypatch, state, extra=None):
    """Write ``{"model_state": state, **extra}`` in torch's zip layout. ``state`` maps name -> ndarray."""
    fake = _FakeTorch(monkeypatch)
    blobs, tensors = {}, collections.OrderedDict()
    for index, (name, array) in enumerate(state.items()):
        kind = "LongStorage" if array.dtype == np.int64 else "FloatStorage"
        blobs[str(index)] = np.ascontiguousarray(array).tobytes()
        tensors[name] = _TensorStub(fake, _Storage(str(index), kind, array.size), array.shape)
    document = {"model_state": tensors, **(extra or {})}
    buffer = io.BytesIO()
    _TorchPickler(buffer, fake).dump(document)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("ckpt/data.pkl", buffer.getvalue())
        for key, blob in blobs.items():
            archive.writestr(f"ckpt/data/{key}", blob)
        archive.writestr("ckpt/version", b"3\n")
    return document


def test_reader_roundtrip_values_and_shapes(tmp_path, monkeypatch):
    weights = {"a.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
               "a.num_batches_tracked": np.array(7, dtype=np.int64)}
    path = tmp_path / "t.pt"
    write_torch_zip(path, monkeypatch, weights, extra={"epoch": 3})
    obj, prefix = reader.read_checkpoint(path)
    assert prefix == "ckpt" and obj["epoch"] == 3
    refs = obj["model_state"]
    assert refs["a.weight"].shape == (3, 4) and refs["a.num_batches_tracked"].dtype == "int64"
    values = reader.load_tensors(path, prefix, refs)
    np.testing.assert_array_equal(values["a.weight"], weights["a.weight"])
    assert int(values["a.num_batches_tracked"]) == 7
    np.testing.assert_array_equal(reader.load_tensor(path, prefix, refs["a.weight"]), weights["a.weight"])
    assert {n for n, _ in reader.iter_tensors(obj)} == {"model_state.a.weight", "model_state.a.num_batches_tracked"}


def test_reader_refuses_executable_pickles(tmp_path):
    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo should-never-run",))

    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ckpt/data.pkl", pickle.dumps({"model_state": Evil()}, protocol=2))
    with pytest.raises(reader.CheckpointFormatError, match="allow-list"):
        reader.read_checkpoint(path)


def test_reader_rejects_non_zip_and_missing_pickle(tmp_path):
    legacy = tmp_path / "legacy.pt"
    legacy.write_bytes(b"\x80\x02}q\x00.")
    with pytest.raises(reader.CheckpointFormatError, match="legacy"):
        reader.read_checkpoint(legacy)
    empty = tmp_path / "empty.pt"
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("other.txt", b"x")
    with pytest.raises(reader.CheckpointFormatError, match="data.pkl"):
        reader.read_checkpoint(empty)


def _tiny_reference_state(rng, classes=2, finite=True):
    """A state dict with exactly the shapes the reference architecture expects."""
    from services.xception_reference import reference_state_shapes
    state = collections.OrderedDict()
    for name, shape in reference_state_shapes(num_classes=classes).items():
        if name.endswith("num_batches_tracked"):
            state[name] = np.array(5, dtype=np.int64)
        elif name.endswith("running_var"):
            state[name] = np.ones(shape, dtype=np.float32)
        else:
            state[name] = rng.standard_normal(shape).astype(np.float32) * 0.01
    if not finite:
        state["conv1.weight"].flat[0] = np.nan
    return state


@pytest.fixture(scope="module")
def inspect_module():
    import inspect_checkpoint
    return inspect_checkpoint


def test_inspect_accepts_a_matching_checkpoint(tmp_path, monkeypatch, inspect_module, capsys):
    path = tmp_path / "ok.pt"
    state = _tiny_reference_state(np.random.default_rng(1))
    write_torch_zip(path, monkeypatch, state, extra={"epoch": 2})
    assert inspect_module.main([str(path)]) == 0
    output = capsys.readouterr().out
    assert "MATCHES the Xception reference" in output and "same order: True" in output
    assert "class_to_idx" in output and "UNVERIFIED" in output       # honest about what is missing


def test_inspect_reports_the_class_count_it_finds(tmp_path, monkeypatch, inspect_module, capsys):
    path = tmp_path / "five.pt"
    state = _tiny_reference_state(np.random.default_rng(2))
    state["fc.weight"] = np.zeros((5, 2048), dtype=np.float32)
    state["fc.bias"] = np.zeros(5, dtype=np.float32)
    write_torch_zip(path, monkeypatch, state)
    report = inspect_module.inspect(path)
    assert report["expected_class_count"] == 5          # reported as found, never silently "fixed" to 2
    assert report["contents"]["classifier_outputs"] == 5
    assert report["architecture"]["compatible"]          # everything else matches a 5-class Xception


def test_inspect_flags_non_finite_weights(tmp_path, monkeypatch, inspect_module, capsys):
    path = tmp_path / "nan.pt"
    write_torch_zip(path, monkeypatch, _tiny_reference_state(np.random.default_rng(3), finite=False))
    assert inspect_module.main([str(path)]) == 1
    assert "NaN/Inf" in capsys.readouterr().out


def test_inspect_flags_a_different_architecture(tmp_path, monkeypatch, inspect_module, capsys):
    path = tmp_path / "other.pt"
    state = collections.OrderedDict(
        (f"layer{i}.weight", np.zeros((4, 4), dtype=np.float32)) for i in range(30))
    state["fc.weight"] = np.zeros((2, 8), dtype=np.float32)
    state["fc.bias"] = np.zeros(2, dtype=np.float32)
    write_torch_zip(path, monkeypatch, state)
    assert inspect_module.main([str(path)]) == 1
    assert "different architecture" in capsys.readouterr().out


def test_inspect_missing_or_garbage_file(tmp_path, inspect_module, capsys):
    assert inspect_module.main([str(tmp_path / "nope.pt")]) == 2
    garbage = tmp_path / "g.pt"
    garbage.write_bytes(b"not a checkpoint")
    assert inspect_module.main([str(garbage)]) == 2
