"""Common loader for PNG pool + manifests produced by prepare_pathmnist_splits.py.

Add this file's directory to your import path, then use PathMNISTManifestDataset.
No hidden augmentation/normalization: pass an explicit torchvision transform.
"""
import json
from pathlib import Path
from PIL import Image


class PathMNISTManifestDataset:
    """Map-style dataset (__len__/__getitem__) accepted by PyTorch DataLoader.

    No torch import is needed just to inspect samples or validate the split.
    """
    def __init__(self, root, condition='balanced_1000', split='train', transform=None):
        self.root, self.transform = Path(root), transform
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test')
        if Path(condition).name != condition:
            raise ValueError('condition must be a plain condition name')
        metadata = json.loads((self.root / 'metadata.json').read_text())
        if metadata['schema'] != 'pathmnist_nested_splits_v1':
            raise ValueError('Unsupported manifest schema')
        if not metadata['export_png']:
            raise ValueError('This dataset has manifests only; generate with --export-png')
        names = metadata['class_names']
        if split == 'train':
            record = json.loads((self.root / 'manifests' / 'conditions' / f'{condition}.json').read_text())
            indices = record['train_indices_by_class']
        else:
            record = json.loads((self.root / 'manifests' / 'evaluation.json').read_text())
            indices = record[split]['indices_by_class']
        self.samples = []
        for c in range(9):
            for i in indices[str(c)]:
                path = self.root / 'pool' / split / f'{c:02d}_{names[c]}' / f'{i:08d}.png'
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.samples.append((path, c))
        self.targets = [c for _, c in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label
