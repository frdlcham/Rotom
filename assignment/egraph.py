"""An e-graph over the layouts of each term, grown by rewrite rules.

Not really a complete e-graph: it does not merge classes and it is not necessarily complete

Every layout of a term holds the same tensor, so a term is one e-class: its
e-nodes are the kernels that produce the tensor, each in its own layout. The
layout search already keeps, per term and layout, the cheapest kernel found
(``LayoutAssignment.kernels``), and its extraction picks one layout per term
under a cost that counts shared terms once. 
This module adds rewrite rules that add e-nodes to a class.

A rule maps a layout of a term to other layouts of the same term. The e-node
that holds the term in the new layout is:

- for an encoded input (a TENSOR), the input encoded in the new layout, which
  costs nothing more (*encode in place*)
- for a relayout of a relayout, one relayout from the first source (*fuse
  relayouts*)
- otherwise a CONVERSION of the kernel that produced the old layout

Rules fire on the secret inputs (where they are free) and on the input of
every convolution (where they cost a relayout), and only where a convolution
downstream gains from them (``Readers``). The cost model decides what is kept:
with a plaintext slot price (``ir.kernel_cost.set_plaintext_slot_price``), a
plaintext that compresses to fewer slots is cheaper.

The rules, from hand-optimized MoViNet layouts:

- ``ChannelsInnermost``: a convolution's filter plaintexts are periodic, with
  a period as small as the number of weights they hold, when the input
  channels are innermost. All channels innermost is the most compressible;
  part of them, ``2^k`` innermost, is offered too. A depthwise convolution
  cannot compress its filters, so it does not fire the rule, but it carries
  the channel to the convolution after it.
- ``StrideSteps``: a convolution with stride ``s`` on an axis reads every
  ``s``-th element, so putting the elements of each residue mod ``s``
  together (``[d:s:1] ... [d:e/s:s]``) lets one rotation move a whole
  residue. Strides are taken to be powers of two.

- ``PadGroups``: a dim whose extent is not a power of two is padded to one,
  and the slots past its extent are empty. Grouping some of those dims (and
  the pieces between them) in one ``pad([..], N)`` pads their product once
  instead of each on its own: ``[1:4:1][2:4:2][3:4:2]`` over T = 3, H = W = 6
  (with ``[2:2:1][3:2:1]`` outside) is ``pad([1:3:1][2:3:2][3:3:2], 32)``, 27
  slots of 32 instead of 64. Fewer slots means fewer ciphertexts, or slots a
  convolution's output can refill (``gen_compaction.compact_into_pads``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from frontends.tensor import TensorOp, TensorTerm
from frontends.tensor_args import Conv2dArgs, Conv3dArgs
from ir.dim import Dim, DimType, Pad, has_pads
from ir.kernel import Kernel, KernelOp
from ir.layout import Layout
from ir.layout_utils import dimension_merging

CHANNEL = 0

# ops that keep every index where it is
_ELEMENTWISE = {
    TensorOp.ADD,
    TensorOp.SUB,
    TensorOp.MUL,
    TensorOp.POLY_CALL,
    TensorOp.HARD_SWISH,
    TensorOp.RESCALE,
    TensorOp.CAST,
}
_CONVS = {TensorOp.CONV2D: Conv2dArgs, TensorOp.CONV3D: Conv3dArgs}


def _is_power_of_2(x: int) -> bool:
    return x >= 1 and (x & (x - 1)) == 0


@dataclass
class Readers:
    """The convolutions downstream of a term that its layout matters to.

    Attributes:
        compressing: a non-depthwise convolution reads the term's channels as
            its input channels, through elementwise ops and depthwise
            convolutions (which keep the channel)
        strides: ``{dim: {stride}}``, the strides > 1 of the convolutions that
            read the term's spatial dims, through elementwise ops and stride-1
            convolutions (which keep each spatial index)
        conv_input: the term is the input of a convolution
        shape: the term's true (unpadded) extent per dim
    """

    compressing: bool = False
    strides: Dict[int, set] = field(default_factory=dict)
    conv_input: bool = False
    shape: Tuple[int, ...] = ()


def _conv_args(term):
    cls = _CONVS.get(term.op)
    return cls.from_term(term) if cls else None


def find_readers(comp) -> Dict[TensorTerm, Readers]:
    """The ``Readers`` of every term of `comp`."""
    consumers: Dict[TensorTerm, List[TensorTerm]] = {}
    for term in comp.post_order():
        operands = term.cs[0] if term.op == TensorOp.CONCAT else term.cs
        for operand in operands:
            if isinstance(operand, TensorTerm):
                consumers.setdefault(operand, []).append(term)

    readers: Dict[TensorTerm, Readers] = {}
    # parents before children, so a term's consumers are done first
    for term in reversed(list(comp.post_order())):
        found = Readers()
        for consumer in consumers.get(term, []):
            args = _conv_args(consumer)
            if args is not None:
                if consumer.cs[0] is not term:
                    continue  # the filter
                found.conv_input = True
                below = readers[consumer]
                if args.depthwise:
                    found.compressing |= below.compressing
                else:
                    found.compressing = True
                for axis, stride in enumerate(args.strides):
                    if stride > 1:
                        found.strides.setdefault(axis + 1, set()).add(stride)
                if all(s == 1 for s in args.strides):
                    for dim, strides in below.strides.items():
                        found.strides.setdefault(dim, set()).update(strides)
            elif consumer.op in _ELEMENTWISE:
                below = readers[consumer]
                found.compressing |= below.compressing
                for dim, strides in below.strides.items():
                    found.strides.setdefault(dim, set()).update(strides)
        readers[term] = found
    return readers


# ---------------------------------------------------------------------------
# rules: a layout's dims -> other dims of the same tensor
# ---------------------------------------------------------------------------


class Rule:
    """A layout rewrite. ``rewrite`` gives the dims of each new layout."""

    name = "rule"

    def fires(self, readers: Readers) -> bool:
        raise NotImplementedError

    def rewrite(self, dims: List[Dim], readers: Readers) -> Iterable[List[Dim]]:
        raise NotImplementedError


class ChannelsInnermost(Rule):
    """The low ``2^k`` channels gathered in one innermost piece ``[c:2^k:1]``.

    The low channels are the chain of channel pieces from stride 1 up, each
    starting where the one before ends (``[c:4:1]``, ``[c:2:4]``, ``[c:4:8]``),
    wherever they are in the layout, across a pad or the ciphertexts. The
    pieces wholly below ``2^k`` move innermost, the one that straddles it keeps
    its top in place: ``[c:4:8];[c:2:4]pad(..)[c:4:1]`` -> ``[c:4:8];pad(..)
    [c:8:1]`` for ``k = 3``. ``k`` runs up to the whole chain, skipping the
    ``2^k`` the innermost piece already holds.
    """

    name = "channels-innermost"

    def fires(self, readers):
        return readers.compressing

    def rewrite(self, dims, readers):
        chain = []  # the low channel pieces, by stride
        stride = 1
        while True:
            at = next(
                (
                    i
                    for i, piece in enumerate(dims)
                    if piece.dim == CHANNEL
                    and piece.dim_type == DimType.FILL
                    and piece.stride == stride
                    and piece.extent >= 2
                    and _is_power_of_2(piece.extent)
                ),
                None,
            )
            if at is None:
                break
            chain.append(at)
            stride *= dims[at].extent
        if not chain:
            return
        last = dims[-1]
        held = last.extent if last.dim == CHANNEL and last.stride == 1 else 1
        for k in range(1, int(math.log2(stride)) + 1):
            inner = 2**k
            if inner <= held:
                continue  # already innermost
            rest = []
            for at, piece in enumerate(dims):
                if at in chain:
                    top = piece.stride * piece.extent
                    if top <= inner:
                        continue  # wholly in the innermost piece
                    if piece.stride < inner:
                        rest.append(Dim(CHANNEL, top // inner, inner))
                        continue
                rest.append(piece)
            yield rest + [Dim(CHANNEL, inner, 1)]


class StrideSteps(Rule):
    """``[d:e:1]`` -> ``[d:s:1] ... [d:e/s:s]`` for a stride ``s`` on ``d``.

    The residue piece ``[d:s:1]`` goes right before the rest of ``d`` (each
    residue's elements next to each other) or outermost (each residue in its
    own block of slots or ciphertexts).
    """

    name = "stride-steps"

    def fires(self, readers):
        return bool(readers.strides)

    def rewrite(self, dims, readers):
        for dim, strides in sorted(readers.strides.items()):
            for stride in sorted(strides):
                if not _is_power_of_2(stride):
                    continue
                for at, piece in enumerate(dims):
                    if (
                        piece.dim != dim
                        or piece.stride != 1
                        or piece.extent <= stride
                        or not _is_power_of_2(piece.extent)
                    ):
                        continue
                    steps = Dim(dim, piece.extent // stride, stride)
                    residue = Dim(dim, stride, 1)
                    before, after = list(dims[:at]), list(dims[at + 1 :])
                    yield before + [residue, steps] + after
                    if at > 0:
                        yield [residue] + before + [steps] + after


class PadGroups(Rule):
    """Pieces of dims whose true extent is not a power of two, and the pieces
    between them, grouped in one pad at their true extents.

    A dim's top piece (its largest stride ``s``) holds ``ceil(true / s)``
    indices of its ``extent``: ``[2:4:2]`` over H = 6 holds 3. Each run of
    the layout from one such piece to another, at least two of them, becomes
    ``pad([..], N)``: those pieces shrink to what they hold, the gaps in the
    run go, the other pieces stay, and ``N`` is the product rounded up to a
    power of two. The slots the run frees are a gap either right after the
    pad, so the pieces outside it stay where they were, or outermost in the
    slots (``Layout`` puts them there), so outer pieces move down, maybe off
    the ciphertexts.

    A layout that already has a pad is left alone.
    """

    name = "pad-groups"

    def fires(self, readers):
        return readers.conv_input and any(
            not _is_power_of_2(extent) for extent in readers.shape
        )

    def rewrite(self, dims, readers):
        if has_pads(dims):
            return
        held = self._held(dims, readers.shape)
        shrunk = sorted(held)
        for i, start in enumerate(shrunk):
            for end in shrunk[i + 1 :]:
                run = dims[start : end + 1]
                if any(p.dim is None and p.dim_type == DimType.FILL for p in run):
                    continue  # a pad holds no copies
                pieces = [
                    Dim(p.dim, held[start + at], p.stride) if start + at in held
                    else p.copy()
                    for at, p in enumerate(run)
                    if p.dim_type != DimType.EMPTY
                ]
                filled = math.prod(p.extent for p in pieces)
                pad = Pad(pieces, 1 << (filled - 1).bit_length())
                freed = math.prod(p.extent for p in run) // pad.extent
                before, after = list(dims[:start]), list(dims[end + 1 :])
                yield before + [pad] + after
                if freed > 1:
                    gap = Dim(None, freed, 1, DimType.EMPTY)
                    yield before + [pad, gap] + after

    @staticmethod
    def _held(dims, shape):
        """``{at: extent}``: the top pieces that hold fewer indices than
        their extent, and how many they hold."""
        top = {}
        for at, piece in enumerate(dims):
            if piece.dim_type != DimType.FILL or not isinstance(piece.dim, int):
                continue
            if piece.dim >= len(shape):
                continue
            if piece.dim not in top or piece.stride > dims[top[piece.dim]].stride:
                top[piece.dim] = at
        held = {}
        for dim, at in top.items():
            piece = dims[at]
            count = -(-shape[dim] // piece.stride)
            if count < piece.extent:
                held[at] = count
        return held


RULES: Tuple[Rule, ...] = (ChannelsInnermost(), StrideSteps(), PadGroups())


# ---------------------------------------------------------------------------
# the e-graph
# ---------------------------------------------------------------------------


@dataclass
class EGraphStats:
    """How much each rule added, per term."""

    added: Dict[str, int] = field(default_factory=dict)

    def count(self, rule: Rule, term) -> None:
        key = f"{rule.name} @ {term.op.name}"
        self.added[key] = self.added.get(key, 0) + 1


class LayoutEGraph:
    """Rewrites the layouts of a term into new e-nodes of its class.

    Args:
        comp: the program; its readers decide where rules fire
        rules: the rules to apply
        max_rounds: rounds of rewriting per term (rules apply to the layouts
            the previous round added)
        max_sources: the cheapest this many layouts of an intermediate term are
            rewritten (an encoded input's layouts are all rewritten)
        max_new: at most this many new layouts per term
    """

    def __init__(
        self,
        comp,
        shapes: Optional[Dict] = None,
        rules: Tuple[Rule, ...] = RULES,
        max_rounds: int = 5,
        max_sources: int = 4,
        max_new: int = 2048,
    ):
        self.readers = find_readers(comp)
        for term, readers in self.readers.items():
            readers.shape = tuple((shapes or {}).get(term, ()))
        self.rules = rules
        self.max_rounds = max_rounds
        self.max_sources = max_sources
        self.max_new = max_new
        self.stats = EGraphStats()

    def fires_on(self, term, secret: bool) -> bool:
        readers = self.readers.get(term)
        if readers is None or not secret:
            return False
        if term.op != TensorOp.TENSOR and not readers.conv_input:
            return False
        return any(rule.fires(readers) for rule in self.rules)

    def saturate(self, term, nodes: Dict[Layout, Kernel], costs: Dict[Layout, float]):
        """The new e-nodes of `term`'s class.

        Args:
            nodes: the class so far: the kernel kept for each (merged) layout
            costs: the cost of each of those kernels

        Returns:
            list of kernels, each holding `term` in a layout the class lacked
        """
        readers = self.readers[term]
        seen = set(nodes)
        sources = sorted(nodes, key=lambda layout: (costs[layout], layout.layout_str()))
        if term.op != TensorOp.TENSOR:
            sources = sources[: self.max_sources]
        frontier = [nodes[layout] for layout in sources if not layout.rolls]
        added: List[Kernel] = []
        for _ in range(self.max_rounds):
            next_frontier = []
            for kernel in frontier:
                for rule in self.rules:
                    if not rule.fires(readers):
                        continue
                    for dims in rule.rewrite(list(kernel.layout.get_dims()), readers):
                        node = self._node(term, kernel, dims)
                        if node is None:
                            continue
                        key = dimension_merging(node.layout)
                        if key in seen:
                            continue
                        seen.add(key)
                        added.append(node)
                        next_frontier.append(node)
                        self.stats.count(rule, term)
                        if len(added) >= self.max_new:
                            return added
            frontier = next_frontier
            if not frontier:
                break
        return added

    @staticmethod
    def _node(term, kernel: Kernel, dims: List[Dim]) -> Optional[Kernel]:
        """The e-node holding `term` in `dims`, made from `kernel`."""
        old = kernel.layout
        try:
            layout = Layout(term, [], [d.copy() for d in dims], old.n, old.secret)
        except (AssertionError, ValueError):
            return None
        layout.ct_dims = sorted(layout.ct_dims, key=lambda d: (d.dim is None, d.dim, d.stride))
        # encode in place
        if kernel.op == KernelOp.TENSOR:
            return Kernel(KernelOp.TENSOR, [], layout)
        # fuse relayouts
        if kernel.op == KernelOp.CONVERSION and _relayout_of(term, kernel):
            kernel = kernel.cs[2]
        source = kernel.layout
        if source.rolls or any(d.dim_type == DimType.EMPTY for d in source.ct_dims):
            return None
        new = tuple(layout.get_dims())
        return Kernel(KernelOp.CONVERSION, [tuple(source.get_dims()), new, kernel], layout)


def _relayout_of(term, kernel: Kernel) -> bool:
    """True when `kernel` is a relayout this module made (of `term` itself)."""
    child = kernel.cs[2]
    return isinstance(child, Kernel) and child.layout.term is term and child.op != KernelOp.CS
