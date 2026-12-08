"""Layouts that group pieces and pad them together: ``pad([..][..], N)``.

``pad([1:7:4][2:7:4][0:5:1], 256)`` holds its pieces like a layout does,
innermost last, in the first ``7 * 7 * 5 = 245`` of its 256 slots; the rest
are empty. A pad lies within one ciphertext and is one piece of extent 256 in
the layout around it.

The compile tests give the input a layout with a pad and check every kernel
against ``eval`` on the toy backend (``_run``).
"""

import numpy as np
import pytest

from benchmarks.e2e.movinet.movinet_a0 import _spatial_padding
from frontends.tensor import TensorTerm
from ir.dim import Dim, DimType, Pad, parse_dims, placed_pieces
from ir.he import HEOp, HETerm
from ir.kernel import KernelOp
from ir.layout import Layout
from ir.layout_utils import dimension_merging
from lower.lower_util import rotate_and_sum
from tests.e2e.movinet.test_movinet_block import SMALL, block_ir
from tests.test_conv_direct import _run
from util.layout_util import apply_layout, convert_layout_to_mask
from util.window import sum_steps


# ---------------------------------------------------------------------------
# the layout itself
# ---------------------------------------------------------------------------


def test_parse_and_print():
    text = "[1:4:1];pad([1:7:4][2:7:4][0:5:1], 256)[2:4:1]"
    layout = Layout.from_string(text, 1024, True)
    assert layout.layout_str() == text
    assert layout.num_ct() == 4
    (pad,) = [d for d in layout.slot_dims if isinstance(d, Pad)]
    assert (pad.extent, pad.filled) == (256, 245)


def test_pieces_in_a_pad_take_mixed_radix_positions():
    dims = parse_dims("[1:4:1]pad([1:7:4][2:7:4][0:5:1], 256)[2:4:1]")
    strides = [stride for _, stride in placed_pieces(dims)]
    assert strides == [1024, 140, 20, 4, 1]


def test_a_pad_does_not_fit():
    with pytest.raises(ValueError):
        Pad([Dim(0, 5), Dim(1, 7)], 32)
    with pytest.raises(ValueError):
        Pad([Dim(0, 5)], 6)


def test_a_pad_never_lies_on_ciphertexts():
    with pytest.raises(ValueError):
        Layout(None, [], parse_dims("pad([0:5:1], 8)[1:4:1]"), 4, True)


def test_merging_merges_inside_a_pad_only():
    layout = Layout.from_string(
        "[0:2:1]pad([1:7:4][2:2:14][2:7:2][0:5:1], 1024)[G:2][G:2]", 8192, True
    )
    merged = dimension_merging(layout)
    assert merged.layout_str() == "[0:2:1]pad([1:7:4][2:14:2][0:5:1], 1024)[G:4]"
    # the layout merged is unchanged
    assert "[2:2:14][2:7:2]" in layout.layout_str()


@pytest.mark.parametrize(
    "written,kept",
    [
        # innermost powers of two leave the pad, one after the other
        ("pad([1:3:1][2:2:1][0:4:1], 32)", "pad([1:3:1], 4)[2:2:1][0:4:1]"),
        ("pad([1:3:1][G:2], 8)", "pad([1:3:1], 4)[G:2]"),
        # a pad left without pieces is a gap, or nothing
        ("pad([2:4:1], 4)", "[2:4:1]"),
        ("pad([0:4:1], 8)", "[G:2][0:4:1]"),
        # an outermost power of two stays: moving it would move the padding
        ("pad([0:2:1][1:3:1], 8)", "pad([0:2:1][1:3:1], 8)"),
        ("pad([1:7:4][2:7:4][0:5:1], 256)", "pad([1:7:4][2:7:4][0:5:1], 256)"),
    ],
)
def test_innermost_powers_of_two_leave_the_pad(written, kept):
    n = Pad(parse_dims(written)[0].dims, parse_dims(written)[0].extent).extent
    assert Layout.from_string(written, n, True).layout_str() == kept


def test_moving_out_keeps_every_element_in_place():
    x = np.arange(3 * 2 * 4).reshape(3, 2, 4) + 1
    pad = Pad(parse_dims("[0:3:1][1:2:1][2:4:1]"), 32)
    moved = Layout(None, [], [pad], 32, True)
    assert moved.layout_str() == "pad([0:3:1], 4)[1:2:1][2:4:1]"
    # what the pad as written holds: its pieces, innermost last, then empty
    want = np.zeros(32)
    want[:24] = x.ravel()
    assert np.array_equal(apply_layout(x, moved)[0], want)


def test_merging_reaches_a_piece_that_left_a_pad():
    """``[0:2:2]`` leaves the pad next to ``[0:2:1]``: together ``[0:4:1]``."""
    layout = Layout.from_string("pad([1:3:1][0:2:2], 8)[0:2:1]", 16, True)
    assert dimension_merging(layout).layout_str() == "pad([1:3:1], 4)[0:4:1]"


def test_apply_layout_fills_a_pad_innermost_first():
    """The example: the ciphertext starts [0,0,0][1,0,0]..[4,0,0][0,0,4]."""
    x = np.arange(5 * 28 * 28).reshape(5, 28, 28)
    layout = Layout.from_string("pad([1:7:4][2:7:4][0:5:1], 256)[G:4]", 1024, True)
    ct = np.asarray(apply_layout(x, layout)[0]).reshape(256, 4)[:, 0]
    held = [np.unravel_index(int(v), x.shape) for v in ct[:6]]
    assert held == [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (0, 0, 4)]
    assert not ct[245:].any()


def test_pad_after_a_slot_piece_decodes_from_its_own_start():
    """A slot piece above a pad: its second copy starts again at [0,0,0]."""
    x = np.arange(5 * 7 * 7).reshape(5, 7, 7) + 1
    layout = Layout.from_string("[3:2:1]pad([1:7:1][2:7:1][0:5:1], 256)", 512, True)
    layout = Layout(
        None, [], [Dim(None, 2, 1, DimType.EMPTY)] + layout.slot_dims[1:], 512, True
    )
    ct = np.asarray(apply_layout(x, layout)[0])
    assert ct[0] == x[0, 0, 0] and ct[1] == x[1, 0, 0]
    assert not ct[256:].any()  # the gap's second position


def test_mask_clears_a_pads_empty_slots_and_gaps():
    layout = Layout.from_string("pad([1:3:1][G:5], 16)[0:2:1]", 32, True)
    mask = np.asarray(convert_layout_to_mask(layout)).reshape(16, 2)
    assert mask[0:15:5].all() and mask.sum() == 6


@pytest.mark.parametrize("extent", [2, 3, 5, 7, 12, 184])
@pytest.mark.parametrize("replicate", [False, True])
def test_rotate_and_sum_over_any_extent(extent, replicate):
    def evaluate(term, x):
        if term.op == HEOp.CS:
            return x
        if term.op == HEOp.ROT:
            return np.roll(evaluate(term.cs[0], x), -term.cs[1])
        return evaluate(term.cs[0], x) + evaluate(term.cs[1], x)

    x = np.random.default_rng(0).random(1024)
    term = rotate_and_sum(HETerm(HEOp.CS, [0], True), extent, 3, replicate)
    sign = -1 if replicate else 1
    want = sum(np.roll(x, -sign * i * 3) for i in range(extent))
    assert np.allclose(evaluate(term, x), want)
    rotations = {id(t) for t in term.post_order() if t.op == HEOp.ROT}
    assert len(rotations) == sum_steps(extent)


# ---------------------------------------------------------------------------
# operators over pad layouts, checked on the toy backend
# ---------------------------------------------------------------------------


def _conv1x1(layout, C=5, F=6, T=3, S=6, bias=False):
    rng = np.random.default_rng(0)
    inputs = {
        "x": rng.normal(size=(C, T, S, S)),
        "w": rng.normal(size=(F, C, 1, 1, 1)),
    }
    x = TensorTerm.Tensor("x", [C, T, S, S], True, layout)
    w = TensorTerm.Tensor("w", [F, C, 1, 1, 1], False)
    term = TensorTerm.conv3d(x, w, 1, "same")
    if bias:
        b = rng.normal(size=(F, 1, 1, 1))
        inputs["b"] = np.broadcast_to(b, (F, T, S, S)).copy()
        term = term + TensorTerm.Tensor("b", [F, T, S, S], False)
    return term, inputs


def _depthwise(layout, stride, C=4, T=3, S=12):
    rng = np.random.default_rng(0)
    inputs = {
        "x": rng.normal(size=(C, T, S, S)),
        "w": rng.normal(size=(1, 3, 3, 3, C)),
    }
    x = TensorTerm.Tensor("x", [C, T, S, S], True, layout)
    w = TensorTerm.Tensor("w", [1, 3, 3, 3, C], False)
    _, h_pad, w_pad = _spatial_padding(S, S, (3, 3, 3), stride)
    return TensorTerm.depthwise_conv3d(x, w, stride, ((2, 0), h_pad, w_pad)), inputs


def _kernel(kernel, op):
    return [k for k in kernel.post_order() if k.op == op]


@pytest.mark.parametrize(
    "layout,n",
    [
        # the input channel, 5, is summed inside the pad
        ("pad([1:3:1][2:6:1][3:6:1][0:5:1], 1024)", 1024),
        # slot pieces on both sides of the pad
        ("[2:2:1]pad([1:3:1][2:3:2][3:6:1][0:5:1], 512)[G:2]", 2048),
        # a slot piece above the pad (its second copy decodes from 0)
        ("[2:2:1][G:2]pad([1:3:1][2:3:2][3:6:1][0:5:1], 512)", 2048),
        ("[2:2:1]pad([1:3:1][2:3:2][3:6:1][0:5:1], 512)[G:2]", 1024),
    ],
)
def test_conv_sums_channels_in_a_pad(layout, n):
    term, inputs = _conv1x1(layout)
    _run(term, inputs, n)


def test_public_operand_takes_the_pad_layout():
    term, inputs = _conv1x1(
        "[2:2:1]pad([1:3:1][2:3:2][3:6:1][0:5:1], 512)[G:2]", bias=True
    )
    kernel = _run(term, inputs, 2048)
    (add,) = _kernel(kernel, KernelOp.ADD)
    assert add.layout.has_pads()


def test_strided_depthwise_keeps_the_pad_and_halves_the_residues():
    """The residues of H and W on ciphertexts: a stride 2 keeps the even ones."""
    layout = "[2:4:1][3:4:1];pad([2:3:4][3:3:4][1:3:1][0:4:1], 128)"
    term, inputs = _depthwise(layout, (1, 2, 2))
    kernel = _run(term, inputs, 128)
    (conv,) = _kernel(kernel, KernelOp.CONV_DIRECT)
    assert conv.cs[0].layout.num_ct() == 16
    assert conv.layout.num_ct() == 4
    assert conv.layout.layout_str() == (
        "[2:2:1][3:2:1];pad([2:3:2][3:3:2][1:3:1], 32)[0:4:1]"
    )


def test_strided_depthwise_frees_positions_inside_the_pad():
    term, inputs = _depthwise("pad([2:12:1][3:12:1][1:3:1][0:4:1], 2048)", (1, 2, 2))
    kernel = _run(term, inputs, 2048)
    (conv,) = _kernel(kernel, KernelOp.CONV_DIRECT)
    assert conv.layout.layout_str() == "pad([2:6:1][G:2][3:6:1][G:2][1:3:1], 512)[0:4:1]"


def test_depthwise_without_stride():
    term, inputs = _depthwise("[2:4:1];pad([2:3:4][3:12:1][1:3:1][0:4:1], 512)", (1, 1, 1))
    _run(term, inputs, 512)


def test_block_on_a_pad_layout():
    """Expand, depthwise with stride (1, 2, 2) and project, with biases.

    The conv outputs refill the gaps their input channels leave in the pad
    with their output channels (``compact_into_pads``)."""
    term, inputs = block_ir(SMALL)
    for t in term.post_order():
        if t.op.name == "TENSOR" and t.cs[0] == "x":
            t.layout = "[2:2:1][3:2:1];pad([2:3:2][3:3:2][1:3:1][0:4:1], 128)"
    kernel = _run(term, inputs, 128)
    expand, depthwise, project = [
        k
        for k in kernel.post_order()
        if k.op in (KernelOp.CONV_DIRECT, KernelOp.CONV_DIAGONAL)
    ]
    assert depthwise.cs[0].layout.num_ct() == 8
    assert depthwise.layout.num_ct() == 2
    assert kernel.layout.layout_str() == "pad([2:3:1][3:3:1][1:3:1], 32)[0:4:1]"


def test_ops_that_do_not_read_pads_say_so():
    x = TensorTerm.Tensor("x", [3, 8], True, "pad([0:3:1][1:8:1], 32)")
    with pytest.raises(NotImplementedError, match="pads"):
        _run(TensorTerm.sum(x, 1), {"x": np.ones((3, 8))}, 32)


# ---------------------------------------------------------------------------
# the e-graph rule that makes pads (``assignment.egraph.PadGroups``)
# ---------------------------------------------------------------------------


def _pad_groups(layout, shape, n):
    from assignment.egraph import PadGroups, Readers

    readers = Readers(conv_input=True, shape=shape)
    dims = Layout.from_string(layout, n, True).get_dims()
    return [
        Layout(None, [], [d.copy() for d in new], n, True).layout_str()
        for new in PadGroups().rewrite(list(dims), readers)
    ]


def test_pad_groups_shrinks_each_run_to_its_true_extents():
    """T = 3 and H = W = 6 under stride steps: the top pieces of T, H and W
    hold 3 of their 4 indices."""
    found = _pad_groups(
        "[2:2:1][3:2:1][1:4:1][2:4:2][3:4:2][0:4:1]", (4, 3, 6, 6), 1024
    )
    # all three, the freed slots outermost or right after the pad
    assert "[G:2][2:2:1][3:2:1]pad([1:3:1][2:3:2][3:3:2], 32)[0:4:1]" in found
    assert "[2:2:1][3:2:1]pad([1:3:1][2:3:2][3:3:2], 32)[G:2][0:4:1]" in found
    # two of them (9 of 16 slots frees none)
    assert "[2:2:1][3:2:1]pad([1:3:1][2:3:2], 16)[3:4:2][0:4:1]" in found
    assert "[2:2:1][3:2:1][1:4:1]pad([2:3:2][3:3:2], 16)[0:4:1]" in found
    assert len(found) == 4


def test_pad_groups_needs_two_dims_to_group():
    assert _pad_groups("[1:4:1][0:4:1][2:8:1]", (4, 3, 8), 128) == []
    assert _pad_groups("[0:4:1][2:8:1]", (4, 1, 8), 32) == []


def test_pad_groups_skips_copies_and_layouts_with_pads():
    assert _pad_groups("[1:4:1][R:2:1][2:8:1]", (1, 3, 6), 64) == []
    assert _pad_groups("pad([1:3:1][2:6:1], 32)", (1, 3, 6), 32) == []


def test_pad_groups_lowers_the_cost_of_the_small_block(monkeypatch):
    """The SMALL block's layout search with and without the rule."""
    import functools

    import assignment.assignment as assignment_module
    from assignment.assignment import LayoutAssignment
    from assignment.egraph import ChannelsInnermost, LayoutEGraph, StrideSteps
    from ir.kernel_cost import KernelCost
    from tests.e2e.movinet.test_movinet_block import EGRAPH
    from tests.test_util import get_default_args

    def search():
        term, _ = block_ir(SMALL)
        args = get_default_args()
        args.n = SMALL.n
        for name, value in EGRAPH.items():
            setattr(args, name, value)
        return KernelCost(LayoutAssignment(term, args).run(), "lan").total_cost()

    with_pads = search()
    monkeypatch.setattr(
        assignment_module,
        "LayoutEGraph",
        functools.partial(LayoutEGraph, rules=(ChannelsInnermost(), StrideSteps())),
    )
    without = search()
    # 955 against 1181; before the diagonal 1x1 kernel (CONV_DIAGONAL) made
    # the expand cheap without pads, 971 against 1736
    assert with_pads < without
