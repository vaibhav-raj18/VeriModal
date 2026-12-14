"""The Xception architecture, as data (no PyTorch, no NumPy).

This is the network that ``timm``'s ``legacy_xception`` implements (the
"Cadene" Xception: entry flow with three downsampling blocks, a middle flow of
eight residual blocks, an exit flow, global average pooling and one linear
layer). It is written down here so that

* checkpoints can be checked tensor-by-tensor against the expected names and
  shapes on a machine that has no PyTorch (``reference_state_shapes``), and
* an ONNX graph can be built from the same description (``onnx_engine.py``).

The specification was written from the published architecture. It is NOT a
substitute for loading the checkpoint into ``timm`` itself: that remains the
authoritative compatibility check and is done by
``scripts/validate_checkpoint.py`` wherever PyTorch is installed.
"""

from collections import OrderedDict
from dataclasses import dataclass

BN_PARAMS = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")


@dataclass(frozen=True)
class Block:
    name: str
    in_channels: int
    out_channels: int
    reps: int
    stride: int
    start_with_relu: bool
    grow_first: bool


@dataclass(frozen=True)
class Architecture:
    stem1: int = 32          # conv1 output channels (3x3, stride 2, no padding)
    stem2: int = 64          # conv2 output channels (3x3, no padding)
    blocks: tuple = ()
    conv3_out: int = 1536    # separable conv after the blocks
    conv4_out: int = 2048    # separable conv; also the classifier's input size
    in_channels: int = 3
    bn_eps: float = 1e-5


def xception_blocks(scale=1):
    """The twelve residual blocks of Xception (``scale`` shrinks channels for tests)."""
    c = lambda n: max(1, n // scale)  # noqa: E731
    blocks = [
        Block("block1", c(64), c(128), 2, 2, False, True),
        Block("block2", c(128), c(256), 2, 2, True, True),
        Block("block3", c(256), c(728), 2, 2, True, True),
    ]
    blocks += [Block(f"block{i}", c(728), c(728), 3, 1, True, True) for i in range(4, 12)]
    blocks.append(Block("block12", c(728), c(1024), 2, 2, True, False))
    return tuple(blocks)


def xception(scale=1):
    return Architecture(
        stem1=max(1, 32 // scale), stem2=max(1, 64 // scale), blocks=xception_blocks(scale),
        conv3_out=max(1, 1536 // scale), conv4_out=max(1, 2048 // scale),
    )


FULL_XCEPTION = xception(1)


def block_layout(block):
    """Layers of a block's ``rep`` Sequential, in order: [(kind, in, out), ...].

    kind is "relu", "sep" (depthwise 3x3 + pointwise 1x1), "bn" or "pool".
    The index of an entry in this list is its index inside ``rep``, which is
    what appears in the parameter names (``block4.rep.1.conv1.weight``).
    """
    layers = []
    for i in range(block.reps):
        if block.grow_first:
            inc = block.in_channels if i == 0 else block.out_channels
            outc = block.out_channels
        else:
            inc = block.in_channels
            outc = block.in_channels if i < block.reps - 1 else block.out_channels
        layers += [("relu", inc, outc), ("sep", inc, outc), ("bn", outc, outc)]
    if not block.start_with_relu:
        layers = layers[1:]
    if block.stride != 1:
        layers.append(("pool", block.out_channels, block.out_channels))
    return layers


def has_skip(block):
    return block.out_channels != block.in_channels or block.stride != 1


def _bn_shapes(prefix, channels):
    shapes = OrderedDict()
    for p in BN_PARAMS:
        shapes[f"{prefix}.{p}"] = () if p == "num_batches_tracked" else (channels,)
    return shapes


def reference_state_shapes(num_classes=2, arch=FULL_XCEPTION):
    """Expected ``state_dict`` names -> shapes, in PyTorch registration order."""
    s = OrderedDict()
    s["conv1.weight"] = (arch.stem1, arch.in_channels, 3, 3)
    s.update(_bn_shapes("bn1", arch.stem1))
    s["conv2.weight"] = (arch.stem2, arch.stem1, 3, 3)
    s.update(_bn_shapes("bn2", arch.stem2))
    for block in arch.blocks:
        if has_skip(block):
            s[f"{block.name}.skip.weight"] = (block.out_channels, block.in_channels, 1, 1)
            s.update(_bn_shapes(f"{block.name}.skipbn", block.out_channels))
        for index, (kind, inc, outc) in enumerate(block_layout(block)):
            base = f"{block.name}.rep.{index}"
            if kind == "sep":
                s[f"{base}.conv1.weight"] = (inc, 1, 3, 3)
                s[f"{base}.pointwise.weight"] = (outc, inc, 1, 1)
            elif kind == "bn":
                s.update(_bn_shapes(base, outc))
    last = arch.blocks[-1].out_channels
    for conv, bn, inc, outc in (("conv3", "bn3", last, arch.conv3_out),
                                ("conv4", "bn4", arch.conv3_out, arch.conv4_out)):
        s[f"{conv}.conv1.weight"] = (inc, 1, 3, 3)
        s[f"{conv}.pointwise.weight"] = (outc, inc, 1, 1)
        s.update(_bn_shapes(bn, outc))
    s["fc.weight"] = (num_classes, arch.conv4_out)
    s["fc.bias"] = (num_classes,)
    return s


def count_learnable_parameters(shapes):
    """Values that are trained (excludes batch-norm running statistics and counters)."""
    total = 0
    for name, shape in shapes.items():
        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            continue
        n = 1
        for d in shape:
            n *= d
        total += n
    return total
