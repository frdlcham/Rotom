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

Grouping dims before padding them to a power of two is not a rule yet: a
layout pads each dim on its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from frontends.tensor import TensorOp, TensorTerm
from frontends.tensor_args import Conv2dArgs, Conv3dArgs
from ir.dim import Dim, DimType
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
    """

    compressing: bool = False
    strides: Dict[int, set] = field(default_factory=dict)
    conv_input: bool = False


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
    """``[c:e:1]`` -> ``[c:e/2^k:2^k] ... [c:2^k:1]``, the low channels last.

    ``k`` runs up to all of the piece (``2^k = e``: every channel innermost).
    It does not fire again on a layout whose innermost piece is a channel.
    """

    name = "channels-innermost"

    def fires(self, readers):
        return readers.compressing

    def rewrite(self, dims, readers):
        if dims and dims[-1].dim == CHANNEL:
            return
        for at, piece in enumerate(dims):
            if (
                piece.dim != CHANNEL
                or piece.stride != 1
                or piece.extent < 2
                or not _is_power_of_2(piece.extent)
            ):
                continue
            for k in range(1, int(math.log2(piece.extent)) + 1):
                inner = 2**k
                rest = [d for i, d in enumerate(dims) if i != at]
                if inner < piece.extent:
                    outer = Dim(CHANNEL, piece.extent // inner, inner)
                    rest = list(dims[:at]) + [outer] + list(dims[at + 1 :])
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


RULES: Tuple[Rule, ...] = (ChannelsInnermost(), StrideSteps())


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
        rules: Tuple[Rule, ...] = RULES,
        max_rounds: int = 3,
        max_sources: int = 4,
        max_new: int = 256,
    ):
        self.readers = find_readers(comp)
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
        except AssertionError:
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
