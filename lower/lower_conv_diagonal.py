"""Lower a CONV_DIAGONAL kernel: a convolution by the diagonal (Halevi-Shoup)
method, with a baby-step/giant-step split of its rotations.

The kernel's window is diagonal (``util.window.Window.diagonal``): the output
channel takes the input channel's slots, and a group ``(out ct, in ct,
shift)`` multiplies the input rotated by ``shift`` by one diagonal of the
filter. The input channel is summed by adding the groups, so there is no
rotate-and-sum and no mask.

Each shift is split as ``baby + giant`` (``util.window.bsgs_split``):

    out[ct] = sum_giant rot(sum_{groups with that giant}
                            roll(diagonal, giant) * rot(in, baby), giant)

The baby rotations of an input ciphertext are shared by every output
ciphertext, and the giant rotations are one per (output ciphertext, giant
step). The diagonal is rolled by the giant step so that the giant rotation
puts each weight back at its slot (``util.window.RolledWeights``).
"""

from frontends.tensor import TensorOp, TensorTerm
from ir.dim import Dim
from ir.he import HEOp, HETerm
from ir.layout import Layout
from lower.layout_cts import LayoutCiphertexts
from util.window import (
    GroupWeights,
    RolledWeights,
    bsgs_block,
    bsgs_split,
    window_keys,
)


def _rotate(term, amount, n, secret, label):
    amount = amount if amount <= n // 2 else amount - n
    return HETerm(HEOp.ROT, [term, amount], secret, label)


def _weights(filter_term, window, in_layout, z_layout, key, giant):
    """One group's diagonal, rolled by its giant step."""
    n = z_layout.n
    weights = RolledWeights(GroupWeights(window, in_layout, z_layout, key), giant)
    gather = TensorTerm(TensorOp.GATHER, [filter_term, weights])
    return HETerm.pack(Layout(gather, [], [Dim(0, n, 1)], n, False), "0 conv diagonal")


def lower_conv_diagonal(env, kernel):
    a_kernel, z_layout, window = kernel.cs
    in_layout = a_kernel.layout
    in_cts = env[a_kernel]
    filter_term = kernel.layout.term.cs[1]
    n = z_layout.n
    secret = kernel.layout.secret

    keys = window_keys(window, in_layout, z_layout)
    babies, giants = bsgs_split(keys, n, bsgs_block(window, in_layout, z_layout))

    # baby steps: rotations of the input, shared by every output ciphertext
    rotated = {}
    partial = {}
    for key, baby, giant in zip(keys, babies, giants):
        z_ct, in_ct, _ = (int(k) for k in key)
        baby, giant = int(baby), int(giant)
        source = in_cts[in_ct]
        if source.op == HEOp.ZERO_MASK:
            continue
        if baby:
            if (in_ct, baby) not in rotated:
                rotated[(in_ct, baby)] = _rotate(source, baby, n, secret, "diag baby")
            source = rotated[(in_ct, baby)]
        term = source * _weights(filter_term, window, in_layout, z_layout, key, giant)
        at = (z_ct, giant)
        partial[at] = term if at not in partial else partial[at] + term

    # giant steps: one rotation of each partial sum
    cts = {}
    for (z_ct, giant), term in sorted(partial.items(), key=lambda kv: kv[0]):
        if giant:
            term = _rotate(term, giant, n, secret, "diag giant")
        cts[z_ct] = term if z_ct not in cts else cts[z_ct] + term

    cts = {
        ct: cts[ct] if ct in cts else HETerm(HEOp.ZERO_MASK, [], False)
        for ct in range(kernel.layout.num_ct())
    }
    return LayoutCiphertexts(layout=kernel.layout, cts=cts)
