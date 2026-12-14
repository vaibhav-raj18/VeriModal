"""Read a PyTorch ``.pt`` checkpoint WITHOUT PyTorch, and without executing code.

A modern ``torch.save`` file is a ZIP archive: one pickle (``data.pkl``) that
describes the object, plus one raw file per tensor storage. This module
unpickles ``data.pkl`` with a strict allow-list (a handful of container and
tensor-rebuild functions; anything else is refused), so a hostile file cannot
run code, and returns lightweight tensor descriptions (shape, dtype, storage).
Tensor values can be read on demand as NumPy arrays.

Purpose: diagnostics (``scripts/inspect_checkpoint.py``) and tests on machines
that do not have PyTorch. The application itself loads checkpoints with
``torch.load(weights_only=True)``; this reader does not replace that.

Only the current zip-based format is supported. The legacy (pre-1.6) format
is refused with a clear message.
"""

import collections
import pickle
import zipfile
from math import prod
from pathlib import PurePosixPath

import numpy as np

_STORAGE_DTYPES = {
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
}


class CheckpointFormatError(ValueError):
    """The file is not a readable (zip-based) PyTorch checkpoint, or is unsafe."""


class StorageType:
    def __init__(self, name):
        self.name = name
        self.dtype = _STORAGE_DTYPES[name]


class TensorRef:
    """Description of one tensor inside the checkpoint (no data loaded)."""

    def __init__(self, storage_key, dtype, offset, shape, stride, numel_in_storage):
        self.storage_key = storage_key
        self.dtype = dtype
        self.offset = offset
        self.shape = tuple(int(d) for d in shape)
        self.stride = tuple(int(s) for s in stride)
        self.storage_numel = numel_in_storage

    @property
    def numel(self):
        return int(prod(self.shape)) if self.shape else 1

    def __repr__(self):
        return f"TensorRef(shape={self.shape}, dtype={self.dtype})"


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False,
                       backward_hooks=None, metadata=None):
    key, dtype, numel = storage
    return TensorRef(key, dtype, storage_offset, size, stride, numel)


def _rebuild_parameter(data, requires_grad, backward_hooks):
    return data


_ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): _rebuild_parameter,
    ("torch", "Size"): lambda *a: tuple(a[0]) if a and isinstance(a[0], (tuple, list)) else tuple(a),
}
for _name in _STORAGE_DTYPES:
    _ALLOWED_GLOBALS[("torch", _name)] = StorageType(_name)


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _ALLOWED_GLOBALS[(module, name)]
        except KeyError:
            raise CheckpointFormatError(
                f"refusing to load '{module}.{name}': not on the allow-list "
                "(this file may contain executable pickle content)"
            ) from None

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise CheckpointFormatError(f"unsupported persistent id {pid!r}")
        _tag, storage_type, key, _location, numel = pid[:5]
        if not isinstance(storage_type, StorageType):
            raise CheckpointFormatError("unsupported storage type")
        return (str(key), storage_type.dtype, int(numel))


def _find_pickle_member(names):
    candidates = [n for n in names if PurePosixPath(n).name == "data.pkl"]
    if not candidates:
        raise CheckpointFormatError("no data.pkl inside the archive; not a zip-based PyTorch checkpoint")
    return min(candidates, key=len)


def read_checkpoint(path):
    """Return ``(checkpoint_object, prefix)``.

    ``checkpoint_object`` is the unpickled structure with tensors replaced by
    :class:`TensorRef`. ``prefix`` is the archive folder (for reading data).
    """
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise CheckpointFormatError(
            "not a zip file: legacy (pre-1.6) checkpoints are not supported by this reader"
        ) from error
    with archive:
        member = _find_pickle_member(archive.namelist())
        prefix = str(PurePosixPath(member).parent)
        with archive.open(member) as handle:
            obj = _SafeUnpickler(handle).load()
    return obj, prefix


def load_tensor(path, prefix, ref):
    """Read one tensor's values as a NumPy array (bfloat16 is not supported)."""
    if ref.dtype == "bfloat16":
        raise CheckpointFormatError("bfloat16 tensors cannot be read without PyTorch")
    member = f"{prefix}/data/{ref.storage_key}" if prefix not in ("", ".") else f"data/{ref.storage_key}"
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(member)
    storage = np.frombuffer(raw, dtype=np.dtype(ref.dtype))
    if not ref.shape:
        return storage[ref.offset:ref.offset + 1].reshape(())
    strides_bytes = tuple(s * storage.itemsize for s in ref.stride)
    view = np.lib.stride_tricks.as_strided(
        storage[ref.offset:], shape=ref.shape, strides=strides_bytes, writeable=False)
    return np.array(view)


def load_tensors(path, prefix, refs):
    """Read several tensors with ONE pass over the archive: ``{name: ndarray}``."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name, ref in refs.items():
            if ref.dtype == "bfloat16":
                raise CheckpointFormatError("bfloat16 tensors cannot be read without PyTorch")
            member = f"{prefix}/data/{ref.storage_key}" if prefix not in ("", ".") else f"data/{ref.storage_key}"
            storage = np.frombuffer(archive.read(member), dtype=np.dtype(ref.dtype))
            if not ref.shape:
                result[name] = storage[ref.offset:ref.offset + 1].reshape(()).copy()
                continue
            strides_bytes = tuple(s * storage.itemsize for s in ref.stride)
            view = np.lib.stride_tricks.as_strided(
                storage[ref.offset:], shape=ref.shape, strides=strides_bytes, writeable=False)
            result[name] = np.array(view)
    return result


def iter_tensors(obj, _path=""):
    """Yield ``(dotted_path, TensorRef)`` for every tensor in a nested structure."""
    if isinstance(obj, TensorRef):
        yield _path, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from iter_tensors(value, f"{_path}.{key}" if _path else str(key))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from iter_tensors(value, f"{_path}[{i}]")
