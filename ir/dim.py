"""
Dimension representation.

Dimensions are used to track tensor dimensions, their extents, strides, and
types. They are fundamental to representing how tensor data is packed into HE vectors.

Key Concepts:

- Dimension extent: The range of values a dimension can take
- Dimension stride: The step size when indexing through a dimension
- Dimension type: Whether a dimension is filled with data or empty (zeroed)
"""

import math
import re
from enum import Enum

from frontends.tensor import *


class DimType(Enum):
    """
    Enumeration defining dimension types for tensor layouts.

    Dimensions can be either filled with actual data or empty (zero-filled).
    This distinction is important for optimization and memory management
    in homomorphic encryption contexts.

    Attributes:
        FILL: Dimension contains actual tensor data
        EMPTY: Dimension is zero-filled (used for padding)
    """

    FILL = 0  # filled dimension
    EMPTY = 1  # zero-filled dimension
    PAD = 2  # a group of pieces padded together (``Pad``)


class Dim:
    """
    Represents a tensor dimension with extent, stride, and type.

    Attributes:
        dim: The tensor dimension index this Dim represents
        extent: The range of values this dimension can take (must be power of 2)
        stride: The step size when indexing through this dimension (must be power of 2)
        dim_type: Whether this dimension is FILL or EMPTY
    """

    def __init__(self, dim, extent, stride=1, dim_type=DimType.FILL):
        """
        Create a dimension.

        Args:
            dim: Tensor dimension index to map to
            extent: Range of indexing (must be a power of 2)
            stride: Step size taken when indexing from [0, extent) (must be power of 2)
            dim_type: Type of dimension (FILL for data, EMPTY for zero-filled)

        Raises:
            AssertionError: If extent or stride are not powers of 2, or stride <= 0
        """
        self.dim = dim
        self.extent = extent
        self.stride = stride
        self.dim_type = dim_type

        if self.dim_type == DimType.EMPTY:
            assert self.dim is None
        assert self.stride > 0

    def __deepcopy__(self, memo):
        """A copy of the dimension. Its fields are immutable, so they are
        shared; the layout search copies dimensions millions of times."""
        dim = Dim.__new__(Dim)
        dim.__dict__.update(self.__dict__)
        memo[id(self)] = dim
        return dim

    def __hash__(self):
        """Hash the dimension"""
        return hash(str(self))

    def __eq__(self, other):
        """Check if two dimensions are equal"""
        return hash(self) == hash(other)

    def __lt__(self, other):
        """Compare two dimensions"""
        return self.stride < other.stride

    def parse(string_repr):
        """Parser function to transform a string-represented Dimension
        into a Dimension object.

        Supported forms (with brackets included in string_repr):
        - "[i]"           -> Dim(None, i, 1, FILL)
        - "[G:n]"         -> Dim(None, n, 1, EMPTY)
        - "[i:n:s]"       -> Dim(i, n, s, FILL)
        - "[R:n]"         -> Dim(None, n, 1, FILL)      (replication, stride 1)
        - "[R:n:s]"       -> Dim(None, n, s, FILL)      (replication, explicit stride)
        """
        terms = string_repr.replace("[", "").replace("]", "").split(":")

        # Single extent, no dim index
        if len(terms) == 1:
            return Dim(None, int(terms[0]), 1, dim_type=DimType.FILL)

        # Gap / empty dimension
        if len(terms) == 2 and terms[0] == "G":
            return Dim(None, int(terms[1]), 1, dim_type=DimType.EMPTY)

        # Replication dimension with implicit stride 1: [R:n]
        if len(terms) == 2 and terms[0] == "R":
            return Dim(None, int(terms[1]), 1, dim_type=DimType.FILL)

        # Three-term forms
        if len(terms) == 3:
            # Replication dimension with explicit stride: [R:n:s]
            if terms[0] == "R":
                return Dim(None, int(terms[1]), int(terms[2]), dim_type=DimType.FILL)
            # Regular filled dimension: [i:n:s]
            return Dim(
                int(terms[0]), int(terms[1]), int(terms[2]), dim_type=DimType.FILL
            )

        raise NotImplementedError(string_repr)

    def __repr__(self):
        """String representation of the dimension"""
        match self.dim_type:
            case DimType.FILL:
                if self.dim is None:
                    return f"[R:{self.extent}:{self.stride}]"
                else:
                    return f"[{self.dim}:{self.extent}:{self.stride}]"
            case DimType.EMPTY:
                return f"[G:{self.extent}]"

    def copy(self):
        """Copy the dimension"""
        return Dim(
            self.dim,
            self.extent,
            self.stride,
            self.dim_type,
        )


#: the ``dim`` of a ``Pad``: neither a tensor dim nor None (a gap or a copy),
#: so code that does not know pads fails on one instead of misreading it
PAD_DIM = "pad"


class Pad:
    """Pieces grouped together and padded to a power of two, as one slot piece.

    ``pad([1:7:4][2:7:4][0:5:1], 256)`` holds its pieces like a layout does,
    innermost last, but their extents need not be powers of two: they take
    the first ``7 * 7 * 5 = 245`` of its 256 slots, and the other 11 are
    empty. The pad itself is a piece of extent 256 in the layout around it.
    A pad lies within one ciphertext: it is never a ciphertext piece.

    Attributes:
        dims: the pieces, outermost first: tensor dims or gaps, not copies
        extent: the slots the pad takes, a power of two
        filled: the slots its pieces take, the product of their extents
    """

    dim = PAD_DIM
    stride = 1
    dim_type = DimType.PAD

    def __init__(self, dims, extent):
        self.dims = list(dims)
        self.extent = int(extent)
        if not self.dims:
            raise ValueError("a pad holds at least one piece")
        for piece in self.dims:
            if isinstance(piece, Pad):
                raise ValueError("pads do not nest")
            if piece.dim is None and piece.dim_type == DimType.FILL:
                raise ValueError(f"a pad holds no copies: {piece}")
            if piece.extent < 1 or piece.stride < 1:
                raise ValueError(f"bad piece in a pad: {piece}")
        if self.extent < 1 or not math.log2(self.extent).is_integer():
            raise ValueError(f"a pad's extent is a power of two: {self.extent}")
        if self.filled > self.extent:
            raise ValueError(f"{self.filled} slots do not fit in a pad of {self.extent}")

    @property
    def filled(self):
        filled = 1
        for piece in self.dims:
            filled *= piece.extent
        return filled

    def __deepcopy__(self, memo):
        pad = Pad.__new__(Pad)
        pad.dims = [piece.copy() for piece in self.dims]
        pad.extent = self.extent
        memo[id(self)] = pad
        return pad

    def copy(self):
        return Pad([piece.copy() for piece in self.dims], self.extent)

    def __repr__(self):
        return f"pad({''.join(str(piece) for piece in self.dims)}, {self.extent})"

    def __hash__(self):
        return hash(str(self))

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __lt__(self, other):
        return self.stride < other.stride


def normalize_pads(dims):
    """`dims` with each pad's innermost power-of-two pieces moved after it.

    ``pad([rest][d:e:s], N)`` and ``pad([rest], N / e)[d:e:s]`` place every
    element at the same position when ``e`` is a power of two: ``d`` steps by
    1 and ``rest`` by ``e`` either way, and the empty positions are those
    where ``rest`` is past its pieces. The second is the one kept, repeatedly,
    so a layout has one spelling. A pad left with no pieces is a gap of what
    is left of its extent, or nothing (``pad([2:4:1], 4)`` is ``[2:4:1]``).
    """
    out = []
    for dim in dims:
        if not isinstance(dim, Pad):
            out.append(dim)
            continue
        pieces = list(dim.dims)
        extent = dim.extent
        moved = []
        while pieces and _is_power_of_2(pieces[-1].extent):
            piece = pieces.pop()
            moved.insert(0, piece)
            extent //= piece.extent
        if pieces:
            out.append(Pad(pieces, extent) if moved else dim)
        elif extent > 1:
            out.append(Dim(None, extent, 1, DimType.EMPTY))
        out += moved
    return out


def _is_power_of_2(x):
    return x >= 1 and not x & (x - 1)


def placed_pieces(dims):
    """Each piece of `dims` and its position stride, a pad's pieces in place
    of the pad.

    A layout places an index at the sum of its pieces' digits times their
    position strides: within a ciphertext's slots, or across ciphertexts.
    Inside a pad, a piece's stride is the product of the extents after it in
    the pad, times the pad's own stride.

    Returns:
        list of (piece, position stride), outermost first
    """
    out = []
    stride = 1
    for dim in reversed(dims):
        if isinstance(dim, Pad):
            inner = stride
            for piece in reversed(dim.dims):
                out.append((piece, inner))
                inner *= piece.extent
        else:
            out.append((dim, stride))
        stride *= dim.extent
    return out[::-1]


def pad_spans(dims):
    """Each pad of `dims` and its position stride.

    A position whose digit of a pad, ``(position // stride) % pad.extent``, is
    ``pad.filled`` or more holds nothing.

    Returns:
        list of (pad, position stride)
    """
    out = []
    stride = 1
    for dim in reversed(dims):
        if isinstance(dim, Pad):
            out.append((dim, stride))
        stride *= dim.extent
    return out


def piece_digits(dims, coord):
    """The digit of each piece at positions `coord` (an integer array).

    Outside a pad, a digit is ``(coord // stride) % extent``. A pad's pieces
    are read off the position within the pad, ``(coord // stride) % extent``
    of the pad: their strides do not divide the strides outside it.

    Returns:
        list of (piece, digits), a pad's pieces in place of the pad
    """
    out = []
    stride = 1
    for dim in reversed(dims):
        if isinstance(dim, Pad):
            offset = (coord // stride) % dim.extent
            inner = 1
            for piece in reversed(dim.dims):
                out.append((piece, (offset // inner) % piece.extent))
                inner *= piece.extent
        else:
            out.append((dim, (coord // stride) % dim.extent))
        stride *= dim.extent
    return out[::-1]


def pad_held(dims, coord):
    """False at the positions `coord` that lie in a pad's empty slots."""
    held = True
    for pad, stride in pad_spans(dims):
        held = held & ((coord // stride) % pad.extent < pad.filled)
    return held


def flat_pieces(dims):
    """The pieces of `dims`, a pad's pieces in place of the pad."""
    return [piece for piece, _ in placed_pieces(dims)]


def has_pads(dims):
    return any(isinstance(dim, Pad) for dim in dims)


_TOKEN = re.compile(r"pad\(\s*((?:\[[^\]]*\]\s*)+),\s*(\d+)\s*\)|\[[^\]]*\]")


def parse_dims(text):
    """The pieces written in `text`: ``[i:n:s]``, ``[G:n]``, ``[R:n]``, ... and
    ``pad([..][..], N)``, in order."""
    dims = []
    for match in _TOKEN.finditer(text):
        if match.group(1) is not None:
            inner = re.findall(r"\[[^\]]*\]", match.group(1))
            dims.append(Pad([Dim.parse(piece) for piece in inner], int(match.group(2))))
        else:
            dims.append(Dim.parse(match.group(0)))
    return dims
