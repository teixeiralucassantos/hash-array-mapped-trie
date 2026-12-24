"""Hash array mapped trie (HAMT) - built from scratch - the
persistent (immutable) map underlying Clojure's and Scala's
default map/set: every "update" returns a brand-new map sharing
almost all of its structure with the old one (path copying),
rather than mutating anything, in O(log n) time and space.

## A trie over a key's hash, five bits at a time

A key's hash is split into 5-bit chunks (giving a branching factor
of 32). At each level, the next 5 bits of the hash pick one of 32
possible child slots. Since most slots at most levels are empty, a
**bitmap** (one bit per possible child) plus a compact array
holding only the children that actually exist represents a
32-way branch in far less space than a real 32-element array -
the "array mapped" half of the name. The trie's effective depth is
only O(log32 n), so get/put/delete are all O(log n) in practice.

## Persistence via path copying

Updating a key never mutates an existing node. Instead, every node
from the root down to the changed leaf is copied (with the one
changed child slot updated), while every *sibling* subtree along
the way is shared, unchanged, between the old and new trie. This
is what makes "modify" cheap: a put/delete touches O(log n) nodes,
not the whole structure, and the old map remains fully valid and
usable after a "change" to it.

## Known simplification: collisions beyond the hash's bit width

Once the trie is deeper than the key's hash actually has bits for,
different keys would otherwise collide forever on bit index 0.
This implementation caps the depth and, past that cap, stores
every key landing there as a flat list inside a "collision node" -
correct, but O(k) for the few keys that fall into one, rather than
every real-world HAMT's secondary hashing scheme for that case.
"""

from __future__ import annotations

__all__ = ["HAMT"]

_BITS = 5
_MASK = (1 << _BITS) - 1
_MAX_DEPTH = 13  # 13 * 5 = 65 bits, comfortably covering Python's hash width

_MISSING = object()


class _Leaf:
    __slots__ = ("key", "value")

    def __init__(self, key, value) -> None:
        self.key = key
        self.value = value


class _Collision:
    __slots__ = ("entries",)

    def __init__(self, entries: tuple) -> None:
        self.entries = entries


class _Internal:
    __slots__ = ("bitmap", "children")

    def __init__(self, bitmap: int, children: tuple) -> None:
        self.bitmap = bitmap
        self.children = children


def _bit_index(key_hash: int, depth: int) -> int:
    shift = depth * _BITS if depth < _MAX_DEPTH else 0
    return (key_hash >> shift) & _MASK


def _assoc(node, key, key_hash: int, value, depth: int):
    if node is None:
        return _Leaf(key, value)

    if isinstance(node, _Leaf):
        if node.key == key:
            return _Leaf(key, value)
        if depth >= _MAX_DEPTH:
            return _Collision(((node.key, node.value), (key, value)))
        # Replace the single leaf with a fresh internal node at
        # this depth, then assoc both keys into it in turn - this
        # naturally builds whatever chain of internal nodes is
        # needed until the two keys' hashes diverge into different
        # bit-index slots, since each assoc call routes by the
        # actual bits of its own key's hash at each depth.
        empty_internal = _Internal(0, ())
        with_existing = _assoc(empty_internal, node.key, hash(node.key), node.value, depth)
        return _assoc(with_existing, key, key_hash, value, depth)

    if isinstance(node, _Collision):
        entries = node.entries
        for i, (existing_key, _existing_value) in enumerate(entries):
            if existing_key == key:
                return _Collision(entries[:i] + ((key, value),) + entries[i + 1 :])
        return _Collision(entries + ((key, value),))

    bit = 1 << _bit_index(key_hash, depth)
    index = (node.bitmap & (bit - 1)).bit_count()

    if node.bitmap & bit:
        new_child = _assoc(node.children[index], key, key_hash, value, depth + 1)
        new_children = node.children[:index] + (new_child,) + node.children[index + 1 :]
        return _Internal(node.bitmap, new_children)

    new_children = node.children[:index] + (_Leaf(key, value),) + node.children[index:]
    return _Internal(node.bitmap | bit, new_children)


def _assoc_into_fresh_internal(existing_leaf, existing_key, existing_hash, new_key, new_hash, new_value, depth):
    # existing_leaf is just the single-leaf trie built so far for
    # the pre-existing key; grow it to also contain the new key by
    # replaying the standard assoc from this depth, which naturally
    # builds whatever chain of internal nodes is needed until the
    # two keys' hashes diverge.
    return _assoc(existing_leaf, new_key, new_hash, new_value, depth)


def _get(node, key, key_hash: int, depth: int, default):
    if node is None:
        return default

    if isinstance(node, _Leaf):
        return node.value if node.key == key else default

    if isinstance(node, _Collision):
        for existing_key, existing_value in node.entries:
            if existing_key == key:
                return existing_value
        return default

    bit = 1 << _bit_index(key_hash, depth)
    if not (node.bitmap & bit):
        return default

    index = (node.bitmap & (bit - 1)).bit_count()
    return _get(node.children[index], key, key_hash, depth + 1, default)


def _dissoc(node, key, key_hash: int, depth: int):
    if node is None:
        return node, False

    if isinstance(node, _Leaf):
        if node.key == key:
            return None, True
        return node, False

    if isinstance(node, _Collision):
        entries = node.entries
        for i, (existing_key, _existing_value) in enumerate(entries):
            if existing_key == key:
                remaining = entries[:i] + entries[i + 1 :]
                if len(remaining) == 1:
                    return _Leaf(*remaining[0]), True
                return _Collision(remaining), True
        return node, False

    bit = 1 << _bit_index(key_hash, depth)
    if not (node.bitmap & bit):
        return node, False

    index = (node.bitmap & (bit - 1)).bit_count()
    new_child, removed = _dissoc(node.children[index], key, key_hash, depth + 1)
    if not removed:
        return node, False

    if new_child is None:
        new_bitmap = node.bitmap & ~bit
        if new_bitmap == 0:
            return None, True
        new_children = node.children[:index] + node.children[index + 1 :]
        return _Internal(new_bitmap, new_children), True

    new_children = node.children[:index] + (new_child,) + node.children[index + 1 :]
    return _Internal(node.bitmap, new_children), True


def _iter_entries(node):
    if node is None:
        return
    if isinstance(node, _Leaf):
        yield node.key, node.value
        return
    if isinstance(node, _Collision):
        yield from node.entries
        return
    for child in node.children:
        yield from _iter_entries(child)


class HAMT:
    """A persistent (immutable) key-value map: every mutating-
    looking method returns a new `HAMT`, leaving `self` untouched."""

    def __init__(self, _root=None, _size: int = 0) -> None:
        self._root = _root
        self._size = _size

    def __len__(self) -> int:
        return self._size

    def get(self, key, default=None):
        return _get(self._root, key, hash(key), 0, default)

    def __contains__(self, key) -> bool:
        return _get(self._root, key, hash(key), 0, _MISSING) is not _MISSING

    def __getitem__(self, key):
        value = _get(self._root, key, hash(key), 0, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def put(self, key, value) -> "HAMT":
        is_new_key = _get(self._root, key, hash(key), 0, _MISSING) is _MISSING
        new_root = _assoc(self._root, key, hash(key), value, 0)
        return HAMT(new_root, self._size + (1 if is_new_key else 0))

    def delete(self, key) -> "HAMT":
        new_root, removed = _dissoc(self._root, key, hash(key), 0)
        if not removed:
            return self
        return HAMT(new_root, self._size - 1)

    def items(self):
        yield from _iter_entries(self._root)

    def keys(self):
        for key, _value in self.items():
            yield key

    def values(self):
        for _key, value in self.items():
            yield value
