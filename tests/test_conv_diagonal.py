"""The diagonal (Halevi-Shoup) 1x1 conv kernel, with its baby-step/giant-step
split (``lower.lower_conv_diagonal``)."""

import numpy as np
import pytest

from assignment.gen.gen_conv2d import conv_window, diagonal_kernel
from backends.toy import Toy
from frontends.tensor import TensorTerm
from frontends.tensor_args import Conv2dArgs, Conv3dArgs
from ir.kernel import Kernel, KernelOp
from ir.kernel_cost import KernelCost
from ir.layout import Layout
from lower.lower import Lower
from tests.conftest import assert_results_equal
from tests.test_conv_direct import _he_ops
from tests.test_util import get_default_args
from util.layout_util import apply_layout, parse_layout
from util.window import bsgs_block, bsgs_split, window_keys


def _kernel(in_shape, c_out, layout, n, conv3d=False):
    """The diagonal kernel of a 1x1 conv over `layout`, and its inputs."""
    rng = np.random.default_rng(0)
    w_shape = (c_out, in_shape[0]) + (1,) * (len(in_shape) - 1)
    inputs = {"x": rng.normal(size=in_shape), "w": rng.normal(size=w_shape)}
    x = TensorTerm.Tensor("x", list(in_shape), True)
    w = TensorTerm.Tensor("w", list(w_shape), False)
    if conv3d:
        term = TensorTerm.conv3d(x, w, 1, "same")
        args = Conv3dArgs.from_term(term)
    else:
        term = TensorTerm.conv2d(x, w, 1, "same")
        args = Conv2dArgs.from_term(term)
    window = conv_window(args, in_shape, w_shape)
    parsed = parse_layout(layout, n, True)
    a_kernel = Kernel(KernelOp.TENSOR, [], Layout(x, [], parsed.get_dims(), n, True))
    return term, inputs, diagonal_kernel(term, window, a_kernel)


CASES = [
    # input shape, C_out, input layout, n
    # C outermost in the slots: its diagonals wrap, no giant step
    ((4, 8, 8), 8, "[0:4:1][1:8:1][2:8:1]", 256),
    # C innermost: a diagonal crosses into the next pixel's channels, so the
    # shifts span [-3, 3] and take giant steps
    ((4, 8, 8), 8, "[1:8:1][2:8:1][0:4:1]", 256),
    # fewer output channels than input channels
    ((8, 4, 4), 3, "[1:4:1][2:4:1][0:8:1]", 128),
    # the input channel split over ciphertexts and slots
    ((8, 4, 4), 8, "[0:2:4];[1:4:1][2:4:1][0:4:1]", 64),
    # a pad, as in the MoViNet block
    ((4, 6, 6), 8, "[1:2:1];pad([2:2:1][1:3:2][2:3:2], 32)[0:4:1]", 128),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_diagonal_kernel_computes_the_conv(case):
    in_shape, c_out, layout, n = CASES[case]
    term, inputs, kernel = _kernel(in_shape, c_out, layout, n)
    assert kernel is not None and kernel.op == KernelOp.CONV_DIAGONAL
    args = get_default_args()
    args.n = n
    args.backend = "toy"
    args.benchmark = "conv_diagonal"
    results = Toy(Lower(kernel).run(), inputs, args).run()
    expected = apply_layout(term.eval(inputs), kernel.layout)
    assert_results_equal(expected, results, "toy")


@pytest.mark.parametrize("case", range(len(CASES)))
def test_cost_counts_the_lowered_circuit(case):
    in_shape, c_out, layout, n = CASES[case]
    _, _, kernel = _kernel(in_shape, c_out, layout, n)
    lowered = Lower(kernel)
    lowered.lower()
    ops = KernelCost(kernel, "lan").ops()
    assert _he_ops({0: lowered.env[kernel]}) == {k: ops[k] for k in ("mul", "rot", "add")}


def test_output_channel_takes_the_input_channel_slots():
    _, _, kernel = _kernel((4, 8, 8), 8, "[1:8:1][2:8:1][0:4:1]", 256)
    assert kernel.layout.layout_str() == "[0:2:4];[1:8:1][2:8:1][0:4:1]"


def test_no_diagonal_for_a_3x3_conv():
    x = TensorTerm.Tensor("x", [4, 8, 8], True)
    w = TensorTerm.Tensor("w", [4, 4, 3, 3], False)
    term = TensorTerm.conv2d(x, w, 1, "same")
    window = conv_window(Conv2dArgs.from_term(term), (4, 8, 8), (4, 4, 3, 3))
    layout = Layout(x, [], parse_layout("[0:4:1][1:8:1][2:8:1]", 256, True).get_dims(), 256, True)
    assert diagonal_kernel(term, window, Kernel(KernelOp.TENSOR, [], layout)) is None


def test_bsgs_split_adds_up_to_the_shift():
    _, _, kernel = _kernel((4, 8, 8), 8, "[1:8:1][2:8:1][0:4:1]", 256)
    a_kernel, z_layout, window = kernel.cs
    keys = window_keys(window, a_kernel.layout, z_layout)
    for block in (1, 2, 4, 8, 256):
        baby, giant = bsgs_split(keys, 256, block)
        assert ((baby + giant) % 256 == keys[:, 2] % 256).all()
        assert (baby < block).all() and (giant % block == 0).all()


# the MoViNet block's 1x1 convs (tests/e2e/movinet/test_movinet_block.py) on
# the layout of ``BLOCK_EDWARD_LAYOUT``: the counts of the BSGS diagonal
# method, which match a hand-written implementation (132 and 46 rotations)
MOVINET = [
    # expand: [32, 5, 28, 28] -> 184
    (
        (32, 5, 28, 28),
        184,
        "[2:4:1];pad([3:4:1][2:7:4][3:7:4][1:5:1], 1024)[0:32:1]",
        16,
        {"mul": 1480, "rot": 132, "add": 1456},
    ),
    # project: [184, 5, 14, 14] -> 56
    (
        (184, 5, 14, 14),
        56,
        "[0:6:32];pad([3:2:1][2:2:1][2:7:2][3:7:2][1:5:1], 1024)[0:32:1]",
        4,
        {"mul": 692, "rot": 46, "add": 690},
    ),
]


@pytest.mark.parametrize("case", range(len(MOVINET)), ids=["expand", "project"])
def test_movinet_block_counts(case):
    in_shape, c_out, layout, block, ops = MOVINET[case]
    _, _, kernel = _kernel(in_shape, c_out, layout, 32768, conv3d=True)
    a_kernel, z_layout, window = kernel.cs
    assert bsgs_block(window, a_kernel.layout, z_layout) == block
    counted = KernelCost(kernel, "lan").ops()
    assert {k: counted[k] for k in ops} == ops
