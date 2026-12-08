"""
A windowed operator (a convolution) as masked rotations between two layouts.

The operator's spec relates every element of an intermediate tensor ``Z`` to
the input elements it reads and the filter element that weights each one.
``Z`` holds the output labels and the labels the operator sums over that both
operands hold (the input channel), so ``Z[c_out, h_out, w_out, c_in]`` is the
sum over the taps of ``filter[c_out, c_in, kh, kw] * input[c_in, h, w]``.

Given a layout for the input and a layout for ``Z``, each related pair moves
an input slot to a ``Z`` slot between two ciphertexts. The pairs with the same
(``Z`` ciphertext, input ciphertext, slot shift) form one *group*: one rotation
of the input ciphertext and one multiply by a plaintext holding the pairs'
filter elements at their ``Z`` slots. A ``Z`` ciphertext is the sum of its
groups, and the output is ``Z`` summed over the labels the output drops.

A layout places each piece of each dim independently, so a pair's group is a
sum of one term per label. The groups are the sumset of the per-label terms,
which is how they are counted without enumerating the pairs.

Key functions:
- dim_positions: the position of each index of one dim under a layout
- position_indices: the tensor index held at each position of a layout
- window_keys: the groups of a window under two layouts
- window_mismatches: why a layout of ``Z`` is not aligned with the input
- window_ops: the HE operation counts of the kernel
- bsgs_block, diagonal_ops: the baby-step/giant-step split of a diagonal
  kernel (``Window.diagonal``) and its HE operation counts
- relayout_keys: the groups that move a tensor from one layout to another
- GroupWeights: the filter elements one group multiplies by
"""

import math
from dataclasses import dataclass

import numpy as np

from ir.dim import DimType, pad_held, piece_digits, placed_pieces
from ir.layout import Layout


@dataclass(frozen=True)
class Window:
    """A windowed operator's spec, true shapes and padding.

    Attributes:
        spec: the operator's spec (``assignment.alignment.conv_spec``)
        in_shape, filter_shape, out_shape: unpadded extents, in label order
        pads: the padding before each windowed axis, in relation order
        diagonal: ``Z`` is the output itself: the labels both operands hold
            and the output drops (the input channel) are summed by adding the
            groups, not held in ``Z`` and summed by a rotate-and-sum. This is
            the diagonal (Halevi-Shoup) method: the output channel takes the
            input channel's slots, and the group with shift ``d`` multiplies
            the input rotated by ``d`` by the filter's ``d``-th diagonal.
    """

    spec: object
    in_shape: tuple
    filter_shape: tuple
    out_shape: tuple
    pads: tuple
    diagonal: bool = False

    @property
    def shared(self):
        """The labels both operands hold and the output drops (the input
        channel)."""
        spec = self.spec
        return tuple(
            label for label in spec.lhs if label in spec.rhs and label not in spec.out
        )

    @property
    def z_labels(self):
        """The output labels, then (unless `diagonal`) the labels both
        operands hold and the output drops."""
        if self.diagonal:
            return tuple(self.spec.out)
        return tuple(self.spec.out) + self.shared

    @property
    def z_shape(self):
        return tuple(self.extent(label) for label in self.z_labels)

    @property
    def summed(self):
        """The dims of ``Z`` the output drops."""
        return tuple(range(len(self.spec.out), len(self.z_labels)))

    def extent(self, label):
        spec = self.spec
        if label in spec.out:
            return int(self.out_shape[spec.out.index(label)])
        if label in spec.lhs:
            return int(self.in_shape[spec.lhs.index(label)])
        return int(self.filter_shape[spec.rhs.index(label)])

    def pad(self, relation):
        return int(self.pads[self.spec.relations.index(relation)])

    def window_of(self, base):
        """The relation whose output label is `base`, if any."""
        for relation in self.spec.relations:
            if relation.base == base:
                return relation
        return None


def sum_steps(extent):
    """The rotations (and adds) of a rotate-and-sum over `extent` positions.

    It doubles ``floor(log2 extent)`` times and adds one rotated partial sum
    per further set bit of `extent` (``lower.lower_util.rotate_and_sum``):
    ``log2 extent`` for a power of two.
    """
    extent = int(extent)
    if extent <= 1:
        return 0
    return extent.bit_length() - 1 + bin(extent).count("1") - 1


def dim_positions(layout, dim, extent):
    """The (ciphertext, slot) each index of `dim` sits at under `layout`.

    A layout places an element at the sum of its dims' positions. Gap and
    replication pieces sit at 0, so this is the element's first copy.

    Returns:
        (ct, slot): two arrays of length `extent`, -1 where the layout does not
        hold the index
    """
    index = np.zeros(1, dtype=np.int64)
    ct = np.zeros(1, dtype=np.int64)
    slot = np.zeros(1, dtype=np.int64)
    for dims, in_ct in ((layout.ct_dims, True), (layout.slot_dims, False)):
        for piece, stride in placed_pieces(dims):
            if piece.dim != dim or piece.dim_type != DimType.FILL:
                continue
            digits = np.arange(piece.extent, dtype=np.int64)
            index = (index[:, None] + digits * piece.stride).ravel()
            ct = (ct[:, None] + digits * (stride if in_ct else 0)).ravel()
            slot = (slot[:, None] + digits * (0 if in_ct else stride)).ravel()
    out_ct = np.full(extent, -1, dtype=np.int64)
    out_slot = np.full(extent, -1, dtype=np.int64)
    # Written last to first, so the first copy of an index wins.
    keep = np.nonzero(index < extent)[0][::-1]
    out_ct[index[keep]] = ct[keep]
    out_slot[index[keep]] = slot[keep]
    return out_ct, out_slot


_INDEX_CACHE = {}


def _indices_at(layout, shape, positions):
    """The tensor index held at each of `positions` (``ct * n + slot``) of
    `layout`, -1 where it holds none (see ``position_indices``)."""
    n = int(layout.n)
    index = np.zeros((positions.shape[0], len(shape)), dtype=np.int32)
    held = np.ones(positions.shape[0], dtype=bool)
    for dims, coord in (
        (layout.ct_dims, positions // n),
        (layout.slot_dims, positions % n),
    ):
        for piece, digit in piece_digits(dims, coord):
            if piece.dim is None:
                held &= digit == 0
            else:
                index[:, piece.dim] += digit * piece.stride
        # a pad's slots past its pieces hold nothing
        held &= pad_held(dims, coord)
    held &= (index < np.asarray(shape, dtype=np.int64)).all(axis=1)
    index[~held] = -1
    return index


def position_indices(layout, shape):
    """The tensor index held at each position of `layout`.

    Returns:
        A ``(num_ct * n, len(shape))`` array, row ``ct * n + slot``. A row is
        -1 where the position holds no element (a gap, padding past `shape`)
        or holds a copy other than the first.
    """
    shape = tuple(int(s) for s in shape)
    key = (layout.layout_str(), int(layout.n), shape)
    if key in _INDEX_CACHE:
        return _INDEX_CACHE[key]
    n = int(layout.n)
    positions = np.arange(layout.num_ct() * n, dtype=np.int64)
    index = _indices_at(layout, shape, positions)
    # A table is a few MB per ciphertext; a kernel needs two at a time.
    if len(_INDEX_CACHE) >= 4:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = index
    return index


_CT_INDEX_CACHE = {}


def ct_position_indices(layout, shape, ct):
    """The rows of ``position_indices`` for one ciphertext: ``(n, len(shape))``.

    A layout over many ciphertexts (a conv's ``Z``) has a table far larger
    than the one ciphertext a group reads.
    """
    shape = tuple(int(s) for s in shape)
    ct = int(ct)
    key = (layout.layout_str(), int(layout.n), shape, ct)
    if key in _CT_INDEX_CACHE:
        return _CT_INDEX_CACHE[key]
    n = int(layout.n)
    positions = np.arange(ct * n, (ct + 1) * n, dtype=np.int64)
    index = _indices_at(layout, shape, positions)
    if len(_CT_INDEX_CACHE) >= 64:
        _CT_INDEX_CACHE.clear()
    _CT_INDEX_CACHE[key] = index
    return index


def _label_terms(window, in_layout, z_layout, z_dim):
    """One label's share of a pair's group: every (``Z`` ciphertext, input
    ciphertext, slot shift) its indices contribute."""
    spec = window.spec
    label = window.z_labels[z_dim]
    z_ct, z_slot = dim_positions(z_layout, z_dim, window.z_shape[z_dim])
    relation = window.window_of(label)
    if label in spec.lhs:
        # The input holds the label: the same index on both sides.
        lhs_dim = spec.lhs.index(label)
        in_ct, in_slot = dim_positions(in_layout, lhs_dim, window.in_shape[lhs_dim])
        z_at = np.arange(window.z_shape[z_dim])
        in_at = z_at
    elif relation is not None:
        # The label is a window's output: one input index per tap in range.
        lhs_dim = spec.lhs.index(relation.label)
        in_ct, in_slot = dim_positions(in_layout, lhs_dim, window.in_shape[lhs_dim])
        out = np.arange(window.z_shape[z_dim])[:, None]
        tap = np.arange(window.extent(relation.offset))[None, :]
        source = relation.stride * out + tap + relation.const - window.pad(relation)
        in_range = (source >= 0) & (source < window.in_shape[lhs_dim])
        z_at = np.broadcast_to(out, source.shape)[in_range]
        in_at = source[in_range]
    else:
        # Only the filter holds the label.
        if (z_ct < 0).any():
            raise ValueError(f"layout does not hold every index of {label}")
        return np.stack([z_ct, np.zeros_like(z_ct), -z_slot], axis=1)
    if (z_ct[z_at] < 0).any() or (in_ct[in_at] < 0).any():
        raise ValueError(f"layout does not hold every index of {label}")
    return np.stack([z_ct[z_at], in_ct[in_at], in_slot[in_at] - z_slot[z_at]], axis=1)


def _summed_terms(window, in_layout, label):
    """A label a diagonal window sums by adding groups: every index of it is
    read from wherever the input holds it, into the same ``Z`` position."""
    lhs_dim = window.spec.lhs.index(label)
    in_ct, in_slot = dim_positions(in_layout, lhs_dim, window.in_shape[lhs_dim])
    if (in_ct < 0).any():
        raise ValueError(f"layout does not hold every index of {label}")
    return np.stack([np.zeros_like(in_ct), in_ct, in_slot], axis=1)


def _unique_keys(keys, n, num_in_ct):
    keys[:, 2] %= n
    code = (keys[:, 0] * num_in_ct + keys[:, 1]) * n + keys[:, 2]
    code = np.unique(code)
    return np.stack(
        [code // (num_in_ct * n), (code // n) % num_in_ct, code % n], axis=1
    )


_KEY_CACHE = {}


def window_keys(window, in_layout, z_layout):
    """The groups of `window` under an input layout and a layout of ``Z``.

    Returns:
        A ``(groups, 3)`` array of (``Z`` ciphertext, input ciphertext, shift),
        sorted. ``Z`` slot ``s`` reads input slot ``(s + shift) mod n``.
    """
    key = (window, in_layout.layout_str(), z_layout.layout_str(), int(z_layout.n))
    if key in _KEY_CACHE:
        return _KEY_CACHE[key]
    spec = window.spec
    for label in spec.lhs:
        if label not in window.z_labels and spec.relation_of(label) is None:
            if window.diagonal and label in window.shared:
                continue
            raise NotImplementedError(
                f"input label {label} is neither kept nor windowed"
            )
    n = int(z_layout.n)
    num_in_ct = max(int(in_layout.num_ct()), 1)
    terms_per_label = [
        _label_terms(window, in_layout, z_layout, z_dim)
        for z_dim in range(len(window.z_labels))
    ]
    if window.diagonal:
        terms_per_label += [
            _summed_terms(window, in_layout, label) for label in window.shared
        ]
    keys = np.zeros((1, 3), dtype=np.int64)
    for terms in terms_per_label:
        terms = _unique_keys(terms, n, num_in_ct)
        keys = (keys[:, None, :] + terms[None, :, :]).reshape(-1, 3)
        keys = _unique_keys(keys, n, num_in_ct)
    if len(_KEY_CACHE) >= 4096:
        _KEY_CACHE.clear()
    _KEY_CACHE[key] = keys
    return keys


def window_mismatches(window, in_layout, z_layout):
    """Why ``Z`` is not aligned with the input; empty when it is.

    ``Z`` is aligned with the input when every index of ``Z`` sits at the slot
    of the input index the spec relates it to at tap 0:

    - a label both hold (``c_in``) sits where the same index of the input does
    - a window's output (``h_out``) sits where ``h = stride * h_out`` does

    so the rotations of the kernel are the taps' alone. Ciphertexts are picked,
    not rotated: there, distinct indices only have to stay on distinct
    ciphertexts. A label only the filter holds (``c_out``) has no input index
    and is free to sit anywhere.
    """
    spec = window.spec
    why = []
    for z_dim, label in enumerate(window.z_labels):
        relation = window.window_of(label)
        if label in spec.lhs:
            source, step, const = label, 1, 0
        elif relation is not None:
            source, step, const = relation.label, relation.stride, relation.const
        else:
            continue
        lhs_dim = spec.lhs.index(source)
        z_ct, z_slot = dim_positions(z_layout, z_dim, window.z_shape[z_dim])
        in_ct, in_slot = dim_positions(in_layout, lhs_dim, window.in_shape[lhs_dim])
        z_at = np.arange(window.z_shape[z_dim])
        in_at = step * z_at + const
        inside = (in_at >= 0) & (in_at < window.in_shape[lhs_dim])
        z_at, in_at = z_at[inside], in_at[inside]
        if (z_ct[z_at] < 0).any() or (in_ct[in_at] < 0).any():
            why.append(f"a layout does not hold every index of {label}")
            continue
        moved = np.nonzero(z_slot[z_at] != in_slot[in_at])[0]
        if moved.size:
            i = moved[0]
            why.append(
                f"{label}={z_at[i]} is at slot {z_slot[z_at[i]]} of Z and "
                f"{source}={in_at[i]} is at slot {in_slot[in_at[i]]} of the input"
            )
        pairs = np.unique(np.stack([z_ct[z_at], in_ct[in_at]], axis=1), axis=0)
        if not (
            np.unique(pairs[:, 0]).size == np.unique(pairs[:, 1]).size == len(pairs)
        ):
            why.append(f"{label} and {source} are split over ciphertexts differently")
    return tuple(why)


def summed_pieces(window, z_layout):
    """The pieces of ``Z`` the output sums away.

    Returns:
        (ct_pieces, slot_pieces): each a list of (piece position in its block,
        extent, position stride)
    """
    summed = set(window.summed)
    blocks = []
    for dims in (z_layout.ct_dims, z_layout.slot_dims):
        blocks.append(
            [
                (at, piece.extent, stride)
                for at, (piece, stride) in enumerate(placed_pieces(dims))
                if piece.dim in summed and piece.dim_type == DimType.FILL
            ]
        )
    return blocks[0], blocks[1]


def output_ct(window, z_layout, z_ct):
    """The output ciphertext each ``Z`` ciphertext is summed into."""
    z_ct = np.asarray(z_ct, dtype=np.int64)
    summed = {at for at, _, _ in summed_pieces(window, z_layout)[0]}
    out = np.zeros_like(z_ct)
    dims = z_layout.ct_dims
    for at, (piece, stride) in enumerate(placed_pieces(dims)):
        if at not in summed:
            out = out * piece.extent + (z_ct // stride) % piece.extent
    return out


def window_ops(window, in_layout, z_layout):
    """The HE operations of the kernel: ``{"mul", "rot", "add"}``.

    - one multiply per group, and one rotation per distinct (input ciphertext,
      nonzero shift): a rotated ciphertext is shared by every group reading it
    - one add per group beyond the first of its ``Z`` ciphertext, and per ``Z``
      ciphertext beyond the first of its output ciphertext
    - per output ciphertext, a rotate-and-sum over each summed slot piece, then
      one multiply by a mask that clears the slots the sum leaves behind
    """
    keys = window_keys(window, in_layout, z_layout)
    n = int(z_layout.n)
    z_cts = np.unique(keys[:, 0])
    out_cts = np.unique(output_ct(window, z_layout, z_cts)).shape[0]
    moved = keys[keys[:, 2] != 0]
    rotations = np.unique(moved[:, 1] * n + moved[:, 2]).shape[0]
    _, slot_pieces = summed_pieces(window, z_layout)
    steps = sum(sum_steps(extent) for _, extent, _ in slot_pieces)
    return {
        "mul": int(keys.shape[0]) + (out_cts if slot_pieces else 0),
        "rot": int(rotations) + out_cts * steps,
        "add": int(keys.shape[0]) - out_cts + out_cts * steps,
    }


def bsgs_split(keys, n, block):
    """Each group's shift as a baby step and a giant step.

    ``shift = baby + giant (mod n)``, with ``baby = shift mod block``: the
    input is rotated by the baby step and the giant step is applied to the
    sum of the products that share it, so one giant rotation per (``Z``
    ciphertext, giant step) replaces a rotation per group.

    Returns:
        (baby, giant): one each per row of `keys`, ``0 <= giant < n``
    """
    shift = keys[:, 2] % n
    baby = shift % block
    return baby, (shift - baby) % n


def bsgs_rotations(keys, n, block):
    """The rotations of a BSGS split: (baby, giant), the distinct nonzero
    (input ciphertext, baby step) and (``Z`` ciphertext, giant step)."""
    baby, giant = bsgs_split(keys, n, block)
    babies = np.unique(keys[baby != 0, 1] * n + baby[baby != 0]).shape[0]
    giants = np.unique(keys[giant != 0, 0] * n + giant[giant != 0]).shape[0]
    return int(babies), int(giants)


def bsgs_block(window, in_layout, z_layout):
    """The baby-step block with the fewest rotations, a power of two.

    ``block = n`` rotates only the input (the plain diagonal method) and
    ``block = 1`` only the sums. The smallest block wins a tie.
    """
    keys = window_keys(window, in_layout, z_layout)
    n = int(z_layout.n)
    best = None
    block = 1
    while block <= n:
        rotations = sum(bsgs_rotations(keys, n, block))
        if best is None or rotations < best[0]:
            best = (rotations, block)
        block *= 2
    return best[1]


def diagonal_ops(window, in_layout, z_layout):
    """The HE operations of a diagonal kernel: ``{"mul", "rot", "add"}``.

    - one multiply per group, by its rolled diagonal: nothing is left in the
      slots ``Z`` does not hold, so there is no mask
    - the baby and giant rotations of the best block (``bsgs_block``)
    - one add per group beyond the first of its ``Z`` ciphertext: products
      sum into their giant step's partial sum, and the partial sums into
      the ciphertext
    """
    keys = window_keys(window, in_layout, z_layout)
    n = int(z_layout.n)
    babies, giants = bsgs_rotations(keys, n, bsgs_block(window, in_layout, z_layout))
    z_cts = np.unique(keys[:, 0]).shape[0]
    return {
        "mul": int(keys.shape[0]),
        "rot": babies + giants,
        "add": int(keys.shape[0]) - int(z_cts),
    }


class RolledWeights:
    """A group's plaintext rolled by its giant step.

    The product is summed with others and the sum rotated by `giant`, so
    the weight for ``Z`` slot ``s`` sits at slot ``s - giant``.
    """

    def __init__(self, weights, giant):
        self.weights = weights
        self.giant = int(giant)

    def __repr__(self):
        return f"{self.weights!r} rolled {self.giant}"

    def vector(self, source):
        return np.roll(self.weights.vector(source), self.giant)


class GroupWeights:
    """The plaintext of one group.

    Slot ``s`` of ``Z`` ciphertext `z_ct` reads slot ``(s + shift) mod n`` of
    input ciphertext `in_ct`. Where the two slots hold a ``Z`` element and an
    input element the operator relates, the plaintext holds the filter element
    that weights the pair, and 0 elsewhere.
    """

    def __init__(self, window, in_layout, z_layout, key):
        self.window = window
        self.in_layout = in_layout
        self.z_layout = z_layout
        self.z_ct, self.in_ct, self.shift = (int(k) for k in key)
        self.n = int(z_layout.n)

    def __repr__(self):
        w = self.window
        return (
            f"weights[{w.spec} {w.in_shape} {w.filter_shape} pad {w.pads} "
            f"{self.in_layout.layout_str()} -> {self.z_layout.layout_str()} "
            f"ct {self.z_ct} <- ct {self.in_ct} << {self.shift}]"
        )

    def entries(self):
        """The slots the plaintext fills and the filter index at each.

        Returns:
            (slots, index): `index` is one array per filter dim
        """
        window = self.window
        spec = window.spec
        z = ct_position_indices(self.z_layout, window.z_shape, self.z_ct)
        x = ct_position_indices(self.in_layout, window.in_shape, self.in_ct)
        x = np.roll(x, -self.shift, axis=0)

        related = (z[:, 0] >= 0) & (x[:, 0] >= 0)
        values = {label: z[:, i] for i, label in enumerate(window.z_labels)}
        for lhs_dim, label in enumerate(spec.lhs):
            if label in values:
                related &= x[:, lhs_dim] == values[label]
                continue
            relation = spec.relation_of(label)
            if relation is None:
                # a diagonal window's summed label: any index the input holds
                values[label] = x[:, lhs_dim]
                continue
            tap = (
                x[:, lhs_dim]
                - relation.stride * values[relation.base]
                - relation.const
                + window.pad(relation)
            )
            related &= (tap >= 0) & (tap < window.extent(relation.offset))
            values[relation.offset] = tap
        index = tuple(values[label][related] for label in spec.rhs)
        return np.nonzero(related)[0], index

    def vector(self, source):
        """The plaintext: `source`'s elements at the slots this group fills."""
        slots, index = self.entries()
        out = np.zeros(self.n, dtype=np.float64)
        # The filter in the spec's shape: a depthwise filter drops its unit axis.
        source = np.asarray(source, dtype=np.float64).reshape(self.window.filter_shape)
        out[slots] = source[index]
        return out


def plaintext_period(code):
    """The smallest power-of-two period of a plaintext.

    A plaintext with period ``p`` is ``n / p`` copies of its first ``p``
    slots, so it compresses to ``p`` slots.

    Args:
        code: one value per slot; equal values are equal weights
    """
    # A period p (a power of two) divides every larger power of two up to n,
    # so halve while the plaintext repeats: one compare settles the many
    # that do not compress.
    period = code.shape[0]
    while period > 1:
        half = period // 2
        if not np.array_equal(code[:half], code[half:period]):
            break
        period = half
    return period


def _free_ct_digits(window, z_layout):
    """The ``Z`` ciphertext pieces whose digit does not change a group's
    pattern of weights, as (position stride, extent).

    A label of ``Z`` that the input does not hold and no window reads (a
    conv's output channel) only picks which filter elements a group holds.
    When the label lies wholly on ciphertexts, within its true extent, it is
    one value per ``Z`` ciphertext and always held: the groups of two
    ciphertexts that differ only in it hold different weights at the same
    slots, so their plaintexts have the same period.
    """
    spec = window.spec
    bases = {relation.base for relation in spec.relations}
    free = []
    for dim, label in enumerate(window.z_labels):
        if label in spec.lhs or label in bases:
            continue
        if any(d.dim == dim for d in z_layout.pieces()[len(z_layout.ct_dims) :]):
            continue  # in slots
        pieces = [d for d in z_layout.ct_dims if d.dim == dim]
        reach = sum((d.extent - 1) * d.stride for d in pieces) + 1
        if pieces and reach <= window.z_shape[dim]:
            free.append(dim)
    dims = z_layout.ct_dims
    return [
        (int(stride), int(piece.extent))
        for piece, stride in placed_pieces(dims)
        if piece.dim in free and piece.dim_type == DimType.FILL
    ]


_PERIOD_CACHE = {}


def plaintext_periods(window, in_layout, z_layout):
    """The period of each group's plaintext, one per row of ``window_keys``.

    Two slots hold the same weight when they hold the same filter element,
    and a slot no pair fills holds 0. The weights themselves are not read: two
    filter elements are taken to differ.
    """
    key = (window, in_layout.layout_str(), z_layout.layout_str(), int(z_layout.n))
    if key in _PERIOD_CACHE:
        return _PERIOD_CACHE[key]
    keys = window_keys(window, in_layout, z_layout)
    n = int(z_layout.n)
    # Groups whose Z ciphertexts differ only in free digits have the same
    # pattern of weights, so the same period: compute it once per class.
    classes = keys.copy()
    for stride, extent in _free_ct_digits(window, z_layout):
        classes[:, 0] -= (classes[:, 0] // stride) % extent * stride
    classes, inverse = np.unique(classes, axis=0, return_inverse=True)
    periods = np.empty(classes.shape[0], dtype=np.int64)
    for i, group in enumerate(classes):
        slots, index = GroupWeights(window, in_layout, z_layout, group).entries()
        code = np.zeros(n, dtype=np.int64)
        code[slots] = np.ravel_multi_index(index, window.filter_shape) + 1
        periods[i] = plaintext_period(code)
    periods = periods[inverse.reshape(-1)]
    if len(_PERIOD_CACHE) >= 4096:
        _PERIOD_CACHE.clear()
    _PERIOD_CACHE[key] = periods
    return periods


def layout_shape(layout):
    """The extent of each dim a layout holds, padding included."""
    shape = {}
    for piece in layout.pieces():
        if piece.dim is not None:
            shape[piece.dim] = (
                shape.get(piece.dim, 1) + (piece.extent - 1) * piece.stride
            )
    return tuple(shape.get(dim, 1) for dim in range(max(shape, default=-1) + 1))


def conversion_layouts(kernel):
    """The layouts a CONVERSION kernel moves between, when it is a relayout.

    A relayout takes each element from its place in one layout to its place
    in the other. It covers layouts without rolls; a rolled conversion keeps
    its own lowering.

    Returns:
        (source, target), or None
    """
    from_dims, _, child = kernel.cs
    target = kernel.layout
    if target.rolls or child.layout.rolls:
        return None
    source = Layout(child.layout.term, [], list(from_dims), target.n, target.secret)
    if source.num_ct() != child.layout.num_ct():
        return None
    return source, target


def copy_pieces(layout):
    """The replicated pieces of a layout.

    Returns:
        (ct_pieces, slot_pieces), each a list of (extent, position stride)
    """
    found = []
    for dims in (layout.ct_dims, layout.slot_dims):
        found.append(
            [
                (int(piece.extent), int(stride))
                for piece, stride in placed_pieces(dims)
                if piece.dim is None and piece.dim_type == DimType.FILL
            ]
        )
    return tuple(found)


def first_copy_ct(layout, ct):
    """The ciphertext holding the first copy of what ciphertext `ct` holds."""
    for extent, stride in copy_pieces(layout)[0]:
        ct -= (ct // stride) % extent * stride
    return ct


_RELAYOUT_CACHE = {}


def relayout_keys(in_layout, out_layout):
    """The groups that move a tensor from one layout to another.

    The identity as a window: each element moves from its first copy in
    `in_layout` to its first copy in `out_layout`. The output's other copies
    are made from the first (``copy_pieces``).

    Returns:
        A ``(groups, 3)`` array of (output ciphertext, input ciphertext, shift)
    """
    n = int(out_layout.n)
    key = (in_layout.layout_str(), out_layout.layout_str(), n)
    if key in _RELAYOUT_CACHE:
        return _RELAYOUT_CACHE[key]
    num_in_ct = max(int(in_layout.num_ct()), 1)
    keys = np.zeros((1, 3), dtype=np.int64)
    for dim, extent in enumerate(layout_shape(out_layout)):
        out_ct, out_slot = dim_positions(out_layout, dim, extent)
        in_ct, in_slot = dim_positions(in_layout, dim, extent)
        both = (out_ct >= 0) & (in_ct >= 0)
        terms = np.stack([out_ct, in_ct, in_slot - out_slot], axis=1)[both]
        terms = _unique_keys(terms, n, num_in_ct)
        keys = (keys[:, None, :] + terms[None, :, :]).reshape(-1, 3)
        keys = _unique_keys(keys, n, num_in_ct)
    if len(_RELAYOUT_CACHE) >= 4096:
        _RELAYOUT_CACHE.clear()
    _RELAYOUT_CACHE[key] = keys
    return keys


def relayout_mask(in_layout, out_layout, key):
    """The slots one relayout group writes: 1 where the output slot and the
    input slot it reads hold the same element."""
    n = int(out_layout.n)
    out_ct, in_ct, shift = (int(k) for k in key)
    shape = layout_shape(out_layout)
    out = position_indices(out_layout, shape)[out_ct * n : (out_ct + 1) * n]
    source = position_indices(in_layout, shape)[in_ct * n : (in_ct + 1) * n]
    source = np.roll(source, -shift, axis=0)
    return ((out[:, 0] >= 0) & (out == source).all(axis=1)).astype(int).tolist()


def masked_groups(in_layout, out_layout, zero_gaps):
    """Which relayout groups need their mask, one bool per group.

    A mask keeps the slots a group moves and clears the rest of the rotated
    ciphertext. When the input's free slots are zero (`zero_gaps`) and an
    input ciphertext moves whole, in one group, there is nothing to clear.
    Copies in the input's slots are never free: they are always masked off.
    """
    keys = relayout_keys(in_layout, out_layout)
    if not zero_gaps or copy_pieces(in_layout)[1]:
        return np.ones(keys.shape[0], dtype=bool)
    groups = np.bincount(keys[:, 1], minlength=max(int(in_layout.num_ct()), 1))
    return groups[keys[:, 1]] > 1


def relayout_ops(in_layout, out_layout, zero_gaps=False):
    """The HE operations of a relayout: a rotation and a mask per group (see
    ``masked_groups``), then a rotate-and-add per doubling of each copy the
    output holds in slots."""
    keys = relayout_keys(in_layout, out_layout)
    n = int(out_layout.n)
    moved = keys[keys[:, 2] != 0]
    written = int(np.unique(keys[:, 0]).shape[0])
    doublings = written * sum(
        int(math.ceil(math.log2(extent))) for extent, _ in copy_pieces(out_layout)[1]
    )
    return {
        "mul": int(masked_groups(in_layout, out_layout, zero_gaps).sum()),
        "rot": int(np.unique(moved[:, 1] * n + moved[:, 2]).shape[0]) + doublings,
        "add": int(keys.shape[0]) - written + doublings,
    }
