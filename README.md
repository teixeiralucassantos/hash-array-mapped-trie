# hash-array-mapped-trie

A hash array mapped trie (HAMT) - built entirely from scratch -
the persistent (immutable) map underlying Clojure's and Scala's
default map/set: every "update" returns a brand-new map sharing
almost all of its structure with the old one (path copying),
rather than mutating anything, in O(log n) time and space.

## Decisions worth knowing

- **A trie over a key's hash, five bits at a time**: each level
  uses the next 5 bits of the hash to pick one of 32 child slots.
  A bitmap (one bit per possible child) plus a compact array
  holding only the children that actually exist represents that
  32-way branch far more compactly than a real 32-element array -
  the "array mapped" half of the name.
- **Persistence via path copying**: updating a key copies only the
  O(log n) nodes from the root down to the changed leaf, updating
  one child slot per level; every sibling subtree is shared,
  unchanged, between the old and new trie - the old map stays
  fully valid and usable after a "change" to it.
- **Collisions past the hash's bit width**: once the trie is
  deeper than the key's hash actually has bits for, this
  implementation caps the depth and stores every key landing there
  as a flat list inside a "collision node" - correct, but O(k) for
  the handful of keys that fall into one, rather than a real-world
  HAMT's secondary hashing scheme for that case.

## Usage

```python
from hash_array_mapped_trie import HAMT

config_v1 = HAMT().put("retries", 3)
config_v2 = config_v1.put("retries", 5)   # a new trie
config_v1.get("retries")                   # still 3 - v1 is untouched
config_v2.get("retries")                   # 5
```

## Tests

`pytest` (10 tests) plus an end-to-end demo: an undo-friendly
configuration-store scenario with several saved versions, and
1,000 puts checked against a plain dict with 20 earlier snapshots
verified to still report their own correct state.

- `test_many_random_operation_sequences_match_a_plain_dict` is the
  strongest available correctness check - matching get, contains,
  items and len against a plain dict across many random sequences,
  while also confirming 20 randomly sampled earlier versions each
  still report exactly the state they had when captured, which is
  exactly what path copying must preserve.

## Known limitations

- No `update`/merge of two tries beyond repeated single-key puts.
- The collision-node fallback past the hash's bit width is O(k)
  rather than using a secondary hash, an acceptable simplification
  since it only applies to the vanishingly rare case of two keys
  sharing every bit of their hash.
