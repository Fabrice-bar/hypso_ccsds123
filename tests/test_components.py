"""Offline tests for scene inputs, tile accounting and separation of train and test."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from hypso_scene.data import load_cube, load_mask
from hypso_scene.tiles import CLASSES, folds, groups, pairs, partition


def options(**changes):
    defaults = dict(
        tile=4,
        purity=0.95,
        saturation_dn=35013,
        max_saturated=0,
        train_per_class=2,
        split_seed=5,
        gap=1,
        mode="pooled",
        images=None,
        masks=None,
        five=False,
        pairs=None,
        skip_unlabeled=False,
    )
    return SimpleNamespace(**{**defaults, **changes})


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_csv_and_numpy_cube(self):
        cube = np.arange(24, dtype=">u2").reshape(2, 3, 4)
        cube[0, 0, 0] = 65535
        np.save(self.root / "dn.npy", np.asfortranarray(cube))
        labels = np.array([[0, 2, 255], [0, 1, 1]], dtype=np.uint8)
        np.save(self.root / "labels.npy", labels)
        index = self.root / "pairs.csv"
        index.write_text("scene,cube,mask\nsite,dn.npy,labels.npy\n", encoding="utf8")
        ((name, image, mask),) = pairs(options(pairs=index))
        self.assertEqual(name, "site")
        loaded = load_cube(image)
        np.testing.assert_array_equal(loaded, cube)
        self.assertTrue(loaded.flags.c_contiguous)
        self.assertEqual(loaded.dtype, np.uint16)
        np.testing.assert_array_equal(load_mask(mask, loaded.shape[:2]), labels)
        with self.assertRaises(ValueError):
            load_mask(mask, (3, 2))
        with self.assertRaises(ValueError):
            pairs(options(pairs=index, mode="loo"))
        with index.open("a") as f:
            f.write("other,dn.npy,labels.npy\n")
        with self.assertRaises(ValueError):
            pairs(options(pairs=index))

    def test_capture_pairing(self):
        sub = self.root / "labels"
        sub.mkdir()
        key = "site_2022-10-26T12-00-00Z"
        image = self.root / (key + "-l1a.nc")
        image.touch()
        (sub / "site_2022-10-27T12-00-00Z-slc-labels.bin").touch()
        args = options(images=[self.root])
        with self.assertRaises(ValueError):
            pairs(args)
        mask = sub / (key + "-slc-labels.bin")
        mask.touch()
        self.assertEqual(pairs(args), [(key, image.resolve(), mask.resolve())])
        (self.root / mask.name).touch()
        with self.assertRaises(ValueError):
            pairs(args)

    def test_binary_orientation_and_class_mapping(self):
        path = self.root / "mask.bin"
        original = np.array([[0, 0, 2], [1, 255, 2]], dtype=np.uint8)
        original.tofile(path)
        np.testing.assert_array_equal(load_mask(path, (2, 3)), original)
        # Codes 1/2/3 with unmatched zero, stored across-track first.
        (original.T + 1).tofile(path)
        with self.assertRaises(ValueError):
            load_mask(path, (2, 3))
        converted = load_mask(path, (2, 3), codes=(1, 2, 3), layout="xy")
        np.testing.assert_array_equal(converted, original)
        for kwargs in (dict(layout="zz"), dict(codes=(0, 0, 2))):
            with self.assertRaises(ValueError):
                load_mask(path, (2, 3), **kwargs)
        with self.assertRaises(ValueError):
            load_mask(path, (2, 4))

    def test_invalid_cube(self):
        image = self.root / "dn.npy"
        for shape, dtype in [((4, 3), "u2"), ((0, 2, 3), "u2"), ((4, 3, 2), "f4")]:
            np.save(image, np.zeros(shape, dtype=dtype))
            with self.assertRaises(ValueError):
                load_cube(image)


class Tiles(unittest.TestCase):
    def test_edges_and_singleton_remainders(self):
        for height, width in ((17, 14), (15, 17), (16, 16)):
            cube = np.zeros((height, width, 3), np.uint16)
            mask = np.zeros((height, width), np.uint8)
            tiles = partition(cube, mask, "s", options())
            coverage = np.zeros(mask.shape, np.uint16)
            for t in tiles:
                y, x, h, w = (t[k] for k in ("y", "x", "h", "w"))
                coverage[y : y + h, x : x + w] += 1
                self.assertGreaterEqual(min(h, w), 2)
                self.assertEqual(t["samples"], h * w * 3)
                if h != 4 or w != 4:
                    self.assertEqual((t["split"], t["actual"], t["chosen"]), ("edge", "mixed", False))
            np.testing.assert_array_equal(coverage, np.ones_like(coverage))
            self.assertEqual(sum(t["samples"] for t in tiles), cube.size)

    def test_purity_and_saturation_boundaries(self):
        cube = np.zeros((4, 16, 3), np.uint16)
        mask = np.repeat(np.array([[0, 1, 2, 2]], dtype=np.uint8), 4, axis=1).repeat(4, axis=0)
        mask[0, 0] = 255
        mask[0, 4:6] = 0
        cube[0, 8, 2] = 35012
        cube[0, 12, :] = 35013
        a = options(mode="loo", purity=15 / 16)
        tiles = partition(cube, mask, "s", a)
        self.assertEqual([t["actual"] for t in tiles], ["water", "mixed", "cloud", "mixed"])
        self.assertEqual(tiles[3]["label"], "cloud")
        self.assertEqual(tiles[3]["saturated"], 1 / 16)
        a.max_saturated = 1 / 16
        self.assertEqual(partition(cube, mask, "s", a)[3]["actual"], "cloud")

    def test_pooled_guard_and_training_selection(self):
        a = options(gap=2)
        cube = np.zeros((36, 36, 3), np.uint16)
        y, x = np.indices(cube.shape[:2])
        mask = ((y // a.tile + x // a.tile) % 3).astype(np.uint8)
        scenes = {s: partition(cube, mask, s, a) for s in ("a", "b")}
        self.assertEqual(list(folds(scenes, a)), [("pooled", ["a", "b"], ["a", "b"])])
        for name, tiles in scenes.items():
            self.assertEqual(tiles, partition(cube, mask, name, a))
            self.assertEqual({t["split"] for t in tiles}, {"train", "guard", "test"})
            train = [t for t in tiles if t["split"] == "train"]
            test = [t for t in tiles if t["split"] == "test"]
            self.assertTrue(all(t["split"] == "train" for t in tiles if t["chosen"]))
            closest = min(max(abs(u["y"] - v["y"]), abs(u["x"] - v["x"])) for u in train for v in test)
            self.assertGreaterEqual(closest, (a.gap + 1) * a.tile)
        data = groups(scenes, list(scenes))
        for key in ("global",) + CLASSES:
            for s in scenes:
                weighted = [(t, w) for t, w in data[key] if t["scene"] == s]
                self.assertAlmostEqual(sum(w for t, w in weighted), 1.0)
                self.assertTrue(all(t["split"] == "train" and t["chosen"] for t, w in weighted))
                if key != "global":
                    self.assertEqual(len(weighted), a.train_per_class)
                    self.assertTrue(all(t["actual"] == key for t, w in weighted))

    def test_leave_one_image_out(self):
        a = options(mode="loo")
        cube = np.zeros((12, 12, 3), np.uint16)
        scenes = {s: partition(cube, np.full((12, 12), i, np.uint8), s, a) for i, s in enumerate(CLASSES)}
        runs = list(folds(scenes, a))
        self.assertEqual(len(runs), 3)
        for held, train, test in runs:
            self.assertEqual(test, [held])
            self.assertEqual(set(train), set(scenes) - {held})
            data = groups(scenes, train)
            self.assertNotIn(held, data)
            self.assertEqual({t["scene"] for t, _ in data["global"]}, set(train))
            self.assertTrue(all(t["split"] == "pool" for t in scenes[held]))


if __name__ == "__main__":
    unittest.main()
