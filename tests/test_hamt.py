import random

import pytest

from hash_array_mapped_trie import HAMT


class TestHAMT:
    def test_an_empty_trie_has_no_entries(self):
        trie = HAMT()
        assert len(trie) == 0
        assert trie.get("missing") is None

    def test_put_returns_a_new_trie_leaving_the_original_untouched(self):
        empty = HAMT()
        one = empty.put("a", 1)
        assert len(empty) == 0
        assert len(one) == 1
        assert one.get("a") == 1
        assert empty.get("a") is None

    def test_putting_an_existing_key_updates_its_value_without_growing(self):
        trie = HAMT().put("a", 1)
        updated = trie.put("a", 2)
        assert updated.get("a") == 2
        assert len(updated) == 1

    def test_delete_returns_a_new_trie_without_the_key(self):
        trie = HAMT().put("a", 1).put("b", 2)
        after = trie.delete("a")
        assert "a" not in after
        assert after.get("b") == 2
        assert len(after) == 1
        # the original trie is untouched
        assert "a" in trie

    def test_deleting_a_missing_key_returns_an_equivalent_trie(self):
        trie = HAMT().put("a", 1)
        after = trie.delete("missing")
        assert len(after) == 1
        assert after.get("a") == 1

    def test_item_protocol_and_contains(self):
        trie = HAMT().put("a", 1)
        assert trie["a"] == 1
        assert "a" in trie
        assert "missing" not in trie
        with pytest.raises(KeyError):
            trie["missing"]

    def test_items_reflects_every_live_entry(self):
        trie = HAMT().put("a", 1).put("b", 2).put("c", 3).delete("b")
        assert dict(trie.items()) == {"a": 1, "c": 3}

    def test_many_keys_still_resolve_correctly(self):
        trie = HAMT()
        for i in range(500):
            trie = trie.put(f"key-{i}", i)
        assert len(trie) == 500
        assert all(trie.get(f"key-{i}") == i for i in range(500))

    def test_earlier_versions_survive_later_puts_and_deletes(self):
        """The core persistence property: an older handle to the
        trie must keep reporting its own state even after many
        further puts and deletes build on top of it."""
        v0 = HAMT()
        v1 = v0.put("a", 1)
        v2 = v1.put("b", 2)
        v3 = v2.delete("a")

        assert len(v0) == 0
        assert dict(v1.items()) == {"a": 1}
        assert dict(v2.items()) == {"a": 1, "b": 2}
        assert dict(v3.items()) == {"b": 2}


class TestRandomStressAgainstDictReference:
    def test_many_random_operation_sequences_match_a_plain_dict(self):
        """The core correctness property: get, contains, items and
        len must always match a plain dict reference, and every
        earlier version captured during the sequence must still
        report exactly the state it had when captured - exactly
        what path copying must preserve."""
        rng = random.Random(0)
        for _ in range(100):
            reference = {}
            trie = HAMT()
            history = [(trie, dict(reference))]
            keys = [f"k{i}" for i in range(rng.randint(1, 60))]

            for _ in range(300):
                key = rng.choice(keys)
                op = rng.choice(["put", "delete", "get", "contains"])
                if op == "put":
                    value = rng.randint(0, 10000)
                    trie = trie.put(key, value)
                    reference[key] = value
                    history.append((trie, dict(reference)))
                elif op == "delete":
                    trie = trie.delete(key)
                    reference.pop(key, None)
                    history.append((trie, dict(reference)))
                elif op == "get":
                    sentinel = object()
                    assert trie.get(key, sentinel) == reference.get(key, sentinel)
                else:
                    assert (key in trie) == (key in reference)

            assert len(trie) == len(reference)
            assert dict(trie.items()) == reference

            for snapshot_trie, snapshot_ref in rng.sample(history, min(20, len(history))):
                assert dict(snapshot_trie.items()) == snapshot_ref
