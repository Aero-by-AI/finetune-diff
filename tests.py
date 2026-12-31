"""Tests without network: invented files, cut in blocks and stored in groups like the Hub does.
    python tests.py"""
import random
import unittest

import numpy as np

import finetune_diff as fd


class FakeRepo:
    def __init__(self, data):
        self.data = data

    def read(self, file, start, size):
        assert start >= 0 and start + size <= len(self.data), "read outside the file"
        return self.data[start:start + size]


def store(blocks, groups, rng, reuse):
    """Runs of a file: takes a known block from an old group, or writes a new group, as an uploader may do."""
    runs, at, new = [], 0, f"g{len(groups)}"
    groups[new] = []
    for block in blocks:
        old = [(g, i) for g, inside in groups.items() for i, b in enumerate(inside) if b == block] if rng.random() < reuse else []
        if old:
            group, i = rng.choice(old)
        else:
            groups[new].append(block)
            group, i = new, len(groups[new]) - 1
        if runs and runs[-1][0] == group and runs[-1][2] == i:
            runs[-1] = (group, runs[-1][1], i + 1, runs[-1][3], runs[-1][4] + len(block))
        else:
            runs.append((group, i, i + 1, at, len(block)))
        at += len(block)
    return runs


class Proof(unittest.TestCase):
    def test_never_calls_a_changed_tensor_identical(self):
        seen = {"identical": 0, "changed": 0, "not proven": 0}
        for seed in range(1500):
            rng = random.Random(seed)
            blocks = [rng.randbytes(2 * rng.randint(40, 400)) for _ in range(rng.randint(3, 30))]
            if rng.random() < 0.3:   # repeated content and constant stretches
                blocks += [blocks[0], bytes(600), bytes(600)] + blocks[:3]
            tuned = list(blocks)
            for _ in range(rng.choice([0, 1, 1, 2, 5])):
                i = rng.randrange(len(tuned))
                tuned[i] = rng.randbytes(len(tuned[i]))
            if rng.random() < 0.2:   # blocks that trade places: the same content somewhere else
                i, j = rng.randrange(len(tuned)), rng.randrange(len(tuned))
                tuned[i], tuned[j] = tuned[j], tuned[i]
            groups = {}
            runs_a = store(blocks, groups, rng, 0.9)
            runs_b = store(tuned, groups, rng, rng.choice([1, 0.9, 0.5]))
            a, b = b"".join(blocks), b"".join(tuned)
            base, other = FakeRepo(a), FakeRepo(b)
            fixed, loose = fd.match_runs(runs_a, runs_b)
            for here, there, size in fixed:
                self.assertEqual(b[here:here + size], a[there:there + size], seed)
            cuts = sorted({0, len(a), *(2 * rng.randrange(len(a) // 2) for _ in range(4))})
            places = [(s, s, e - s) for s, e in zip(cuts, cuts[1:])]
            for run in loose:
                fixed += fd.pin_run(base, other, "a", "b", run, places)
            for s, _, size in places:
                one = ("a", "BF16", (size // 2,), s, size)
                got = fd.compare_tensor(base, other, one, one, fixed, False)["result"]
                seen[got] += 1
                self.assertEqual(got, "identical" if a[s:s + size] == b[s:s + size] else "changed", seed)
        self.assertGreater(min(seen["identical"], seen["changed"]), 500)

    def test_the_map_alone_proves_an_untouched_middle(self):
        blocks = [bytes([i]) * 100 for i in range(10)]
        groups = {}
        rng = random.Random(1)
        runs_a = store(blocks, groups, rng, 1)
        tuned = blocks[:4] + [b"x" * 100] + blocks[5:]
        fixed, _ = fd.match_runs(runs_a, store(tuned, groups, rng, 1))
        self.assertEqual(fd.gaps(fd.same_places(fixed, 0, 0, 1000), 1000), [(400, 500)])

    def test_a_small_change_in_a_big_tensor_is_not_called_identical(self):
        a = np.random.default_rng(1).integers(0, 255, 8 << 20, np.uint8).tobytes()
        b = bytearray(a)
        b[1234567] ^= 1
        one = ("f", "BF16", (4 << 20,), 0, len(a))
        base, tuned = FakeRepo(a), FakeRepo(bytes(b))
        self.assertEqual(fd.compare_tensor(base, tuned, one, one, [], False)["result"], "not proven")
        self.assertEqual(fd.compare_tensor(base, tuned, one, one, [], True)["result"], "changed")


class Numbers(unittest.TestCase):
    def test_bf16_and_the_size_of_a_change(self):
        a = np.array([1.0, -2.0, 0.5, 4.0], "<f4")
        raw = (a.view("<u4") >> 16).astype("<u2").tobytes()
        self.assertEqual(fd.numbers(raw, "BF16").tolist(), a.tolist())
        more = ((a * 1.5).view("<u4") >> 16).astype("<u2").tobytes()
        one = ("f", "BF16", (4,), 0, 8)
        got = fd.compare_tensor(FakeRepo(raw), FakeRepo(more), one, one, [], False)
        self.assertAlmostEqual(got["change"], 0.5)

    def test_converting_the_format_is_not_a_change(self):
        a = np.random.default_rng(2).normal(size=4096).astype("<f4")
        half = a.astype("<f2")
        one, two = ("f", "F32", (4096,), 0, a.nbytes), ("f", "F16", (4096,), 0, half.nbytes)
        base = FakeRepo(a.tobytes())
        self.assertEqual(fd.compare_tensor(base, FakeRepo(half.tobytes()), one, two, [], False)["result"], "not proven")
        moved = (a * 1.05).astype("<f2")
        self.assertEqual(fd.compare_tensor(base, FakeRepo(moved.tobytes()), one, two, [], False)["result"], "changed")


class Base(unittest.TestCase):
    def test_an_update_of_the_base_is_not_blamed_on_the_fine_tune(self):
        """Seen for real: Qwen4-35B-A3B got new MTP weights four days after its release."""
        class Version(FakeRepo):
            def __init__(self, name, edits):
                data = np.random.default_rng(5).integers(0, 255, 3000, np.uint8)
                for at in edits:
                    data[at:at + 1000] ^= 1
                super().__init__(data.tobytes())
                self.name = self.commit = name
                self.kept, self.files = {}, {"model.safetensors": {}}

            weights = lambda self: ({f"t{i}": "f" for i in range(3)}, [])
            sha256 = lambda self, file: self.name
            header = lambda self, file: {f"t{i}": ("BF16", (500,), i * 1000, 1000) for i in range(3)}
            blocks = lambda self, file: None
            batches = fd.Repo.batches
            fetch = lambda self, file, start, size: self.data[start:start + size]

        old, now, tuned = Version("old", []), Version("now", [1000]), Version("tuned", [0])
        tensors = fd.compare(now, tuned)["tensors"]
        self.assertEqual([tensors[f"t{i}"]["result"] for i in range(3)], ["changed", "changed", "identical"])
        keep, fd.older_versions = fd.older_versions, lambda base: [(old, "2026-12-03")]
        try:
            fd.blame_the_base(now, tuned, tensors, False, lambda *_: None)
        finally:
            fd.older_versions = keep
        self.assertEqual([tensors[f"t{i}"]["result"] for i in range(3)], ["changed", "older base", "identical"])


class Names(unittest.TestCase):
    def test_addresses(self):
        for text in ("a/b", "https://huggingface.co/a/b", "https://huggingface.co/a/b/", "hf.co/a/b"):
            self.assertEqual(fd.clean_name(text if "hf.co" not in text else "https://" + text), "a/b")
        self.assertEqual(fd.clean_name("https://huggingface.co/a/b/tree/main"), "a/b@main")
        for text in ("b", "a/b/c", "a/b?x=1", "../x y"):
            self.assertRaises(fd.Problem, fd.clean_name, text)

    def test_same_tensor_under_two_names(self):
        self.assertEqual(fd.short("model.language_model.layers.3.mlp.gate.weight"), fd.short("model.layers.3.mlp.gate.weight"))
        self.assertEqual(fd.family("layers.12.mlp.gate.weight"), ("mlp.gate", 12))
        self.assertEqual(fd.ranges([1, 2, 3, 7, 9, 10]), "1-3, 7, 9-10")


if __name__ == "__main__":
    unittest.main()
