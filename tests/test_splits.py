import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('splitter', ROOT / 'tools/prepare_pathmnist_splits.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.src = cls.root / 'fixture.npz'
        arrays = {}
        for split, n in [('train', 1100), ('val', 3), ('test', 4)]:
            y = np.repeat(np.arange(9), n)
            x = np.empty((len(y), 4, 4, 3), dtype=np.uint8)
            x[..., 0] = (np.arange(len(y)) % 256)[:, None, None]
            x[..., 1] = y[:, None, None]
            x[..., 2] = {'train': 10, 'val': 20, 'test': 30}[split]
            arrays[split + '_images'] = x
            arrays[split + '_labels'] = y[:, None]
        cls.arrays = arrays
        np.savez_compressed(cls.src, **arrays)
        cls.out = mod.generate(cls.src, cls.root / 'default', image_size=4)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def read_condition(self, name):
        return json.loads((self.out / 'manifests/conditions' / f'{name}.json').read_text())

    def test_counts_and_nesting_all_classes(self):
        files = list((self.out / 'manifests/conditions').glob('*.json'))
        self.assertEqual(len(files), 51)
        base = self.read_condition('balanced_1000')['train_indices_by_class']
        all_pool = [i for ids in base.values() for i in ids]
        self.assertEqual(len(set(all_pool)), 9000)
        y = self.arrays['train_labels'].ravel()
        for c in range(9):
            previous = set(base[str(c)])
            self.assertTrue(np.all(y[base[str(c)]] == c))
            for n in mod.BUDGETS:
                r = self.read_condition(f'{mod.CLASSES[c].lower()}_{n:04d}')
                current = set(r['train_indices_by_class'][str(c)])
                self.assertEqual(len(current), n)
                self.assertTrue(current <= previous)
                for other in range(9):
                    if other != c:
                        self.assertEqual(r['train_indices_by_class'][str(other)], base[str(other)])
                previous = current
        for n in mod.BUDGETS:
            self.assertEqual(self.read_condition(f'all_{n:04d}')['class_counts'], [n] * 9)

    def test_seeds(self):
        labels = self.arrays['train_labels'].ravel()
        a = mod.make_pools(labels, 11, 11)
        b = mod.make_pools(labels, 11, 11)
        self.assertEqual(a, b)
        c = mod.make_pools(labels, 11, 22)
        d = mod.make_pools(labels, 22, 11)
        for key in a:
            self.assertEqual(set(a[key]), set(c[key]))
            self.assertNotEqual(a[key][:10], c[key][:10])
            self.assertNotEqual(set(a[key]), set(d[key]))

    def test_multiple_sparse_and_mixed(self):
        cfgs = mod.make_conditions(groups=['ADI,TUM'], mixed=['LYM=200,TUM=10'], include_defaults=False)
        self.assertEqual(len(cfgs), 7)
        self.assertIn((50, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 50), cfgs)
        self.assertIn((1000, 1000, 1000, 200, 1000, 1000, 1000, 1000, 10), cfgs)
        with self.assertRaises(ValueError):
            mod.make_conditions(mixed=['TUM=2'])

    def test_evaluation_unchanged(self):
        e = json.loads((self.out / 'manifests/evaluation.json').read_text())
        for split in ('val', 'test'):
            selected = sorted(i for ids in e[split]['indices_by_class'].values() for i in ids)
            self.assertEqual(selected, list(range(len(self.arrays[split + '_labels']))))

    def test_failures_preserve_output(self):
        with self.assertRaises(FileExistsError):
            mod.generate(self.src, self.out, image_size=4)
        with self.assertRaises(ValueError):
            mod.make_pools(np.repeat(np.arange(9), 999), 11, 11)
        bad = self.root / 'bad_size'
        with self.assertRaises(ValueError):
            mod.generate(self.src, bad, image_size=224)
        self.assertFalse(bad.exists())

    def test_export_pixels_hardlinks_and_loader(self):
        out = mod.generate(self.src, self.root / 'png', include_defaults=False,
                           mixed=['ADI=50,TUM=10'], export_png=True,
                           folder_mode='hardlink', image_size=4)
        cfg = json.loads((out / 'manifests/conditions/sparse_c0n0050_c8n0010.json').read_text())
        i = cfg['train_indices_by_class']['8'][0]
        pool = mod.pool_path(out, 'train', 8, i)
        link = out / 'conditions/sparse_c0n0050_c8n0010/train/08_TUM' / pool.name
        np.testing.assert_array_equal(np.asarray(Image.open(pool)), self.arrays['train_images'][i])
        self.assertEqual(pool.stat().st_ino, link.stat().st_ino)
        for split in ('val', 'test'):
            p = mod.pool_path(out, split, 0, 0)
            np.testing.assert_array_equal(np.asarray(Image.open(p)), self.arrays[split + '_images'][0])
            folder = out / 'conditions/sparse_c0n0050_c8n0010' / split
            self.assertEqual(len(list(folder.rglob('*.png'))), len(self.arrays[split + '_labels']))
        loader_spec = importlib.util.spec_from_file_location('manifest_loader', ROOT / 'code/pathmnist_manifest_dataset.py')
        loader = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(loader)
        ds = loader.PathMNISTManifestDataset(out, 'sparse_c0n0050_c8n0010')
        self.assertEqual(len(ds), 7060)
        self.assertEqual(ds.targets.count(8), 10)
        image, label = ds[0]
        self.assertEqual(image.size, (4, 4))
        self.assertEqual(label, 0)
        self.assertEqual(len(loader.PathMNISTManifestDataset(out, split='test')), 36)

if __name__ == '__main__':
    unittest.main()

