#!/usr/bin/env python3
"""Build reproducible, nested PathMNIST subsets from the official NPZ.

Default: one 9x1000 baseline + 45 single-sparse + 5 all-sparse conditions.
No downloads, training, normalization, or stochastic augmentation are performed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile
import numpy as np

CLASSES = ('ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM')
BUDGETS = (500, 200, 100, 50, 10)
ALLOWED = (1000,) + BUDGETS
VERSION = 1


def class_id(text):
    text = text.strip().upper()
    i = int(text) if text.isdigit() else CLASSES.index(text)
    if not 0 <= i < 9:
        raise ValueError(f'Class must be 0..8 or one of {CLASSES}: {text}')
    return i


def make_conditions(groups=(), mixed=(), include_defaults=True):
    configs = {(1000,) * 9}
    chosen = [(c,) for c in range(9)] + [tuple(range(9))] if include_defaults else []
    for group in groups:
        ids = tuple(range(9)) if group.lower() == 'all' else tuple(class_id(x) for x in group.split(','))
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate class in --group')
        chosen.append(ids)
    for ids in chosen:
        for n in BUDGETS:
            cfg = [1000] * 9
            for c in ids:
                cfg[c] = n
            configs.add(tuple(cfg))
    for condition in mixed:
        cfg, seen = [1000] * 9, set()
        for part in condition.split(','):
            key, val = part.split('=')
            c, n = class_id(key), int(val)
            if c in seen or n not in ALLOWED:
                raise ValueError('Duplicate class or unsupported budget in --condition')
            cfg[c] = n
            seen.add(c)
        configs.add(tuple(cfg))
    return sorted(configs, reverse=True)


def condition_name(counts):
    sparse = [c for c, n in enumerate(counts) if n != 1000]
    if not sparse:
        return 'balanced_1000'
    if len(sparse) == 1:
        c = sparse[0]
        return f'{CLASSES[c].lower()}_{counts[c]:04d}'
    if len(sparse) == 9 and len(set(counts)) == 1:
        return f'all_{counts[0]:04d}'
    return 'sparse_' + '_'.join(f'c{c}n{counts[c]:04d}' for c in sparse)


def make_pools(labels, pool_seed, subset_seed):
    """pool_seed fixes membership; subset_seed only orders the fixed 1000."""
    pools = {}
    for c in range(9):
        candidates = np.flatnonzero(labels == c)
        if len(candidates) < 1000:
            raise ValueError(f'{CLASSES[c]} has {len(candidates)} training images; need 1000.')
        pool_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([pool_seed, c, 0])))
        selected = pool_rng.permutation(candidates)[:1000]
        sub_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([subset_seed, c, 1])))
        pools[str(c)] = sub_rng.permutation(selected).tolist()
    return pools


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f'Unsupported NPY header version: {version}')


def inspect_source(source, image_size):
    labels = {}
    with np.load(source, allow_pickle=False) as data, zipfile.ZipFile(source) as archive:
        for split in ('train', 'val', 'test'):
            y = data[f'{split}_labels']
            if not (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1)):
                raise ValueError(f'{split}: expected single-label classification labels')
            if not np.issubdtype(y.dtype, np.integer):
                raise ValueError(f'{split}: labels must be integers')
            y = y.reshape(-1).astype(np.int64)
            if not len(y) or np.any((y < 0) | (y > 8)):
                raise ValueError(f'{split}: empty or invalid labels')
            with archive.open(f'{split}_images.npy') as stream:
                shape, fortran, dtype = npy_header(stream)
            if shape != (len(y), image_size, image_size, 3) or dtype != np.dtype('uint8'):
                raise ValueError(f'{split}: expected uint8 ({len(y)}, {image_size}, {image_size}, 3); got {shape}, {dtype}')
            if fortran:
                raise ValueError('Expected C-contiguous source images, as in standard NPZ arrays.')
            labels[split] = y
    return labels


def pool_path(root, split, c, index):
    return root / 'pool' / split / f'{c:02d}_{CLASSES[c]}' / f'{index:08d}.png'


def export_pool(source, root, labels, pools):
    """Stream NPY rows inside NPZ: never load the entire 224px training array."""
    from PIL import Image
    with zipfile.ZipFile(source) as archive:
        for split in ('train', 'val', 'test'):
            selected = set(i for ids in pools.values() for i in ids) if split == 'train' else set(range(len(labels[split])))
            for c in range(9):
                (root / 'pool' / split / f'{c:02d}_{CLASSES[c]}').mkdir(parents=True, exist_ok=True)
            with archive.open(f'{split}_images.npy') as stream:
                shape, _, dtype = npy_header(stream)
                row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
                for i in range(shape[0]):
                    raw = stream.read(row_bytes)
                    if len(raw) != row_bytes:
                        raise ValueError(f'Truncated {split}_images at row {i}')
                    if i in selected:
                        arr = np.frombuffer(raw, dtype=dtype).reshape(shape[1:])
                        Image.fromarray(arr).save(pool_path(root, split, int(labels[split][i]), i))
            print(f'Exported {split}: {len(selected)} PNGs', flush=True)


def folder_export(root, manifests, evaluation, mode):
    for manifest in manifests:
        name = manifest['condition']
        for split in ('train', 'val', 'test'):
            by_class = manifest['train_indices_by_class'] if split == 'train' else evaluation[split]['indices_by_class']
            for key, indices in by_class.items():
                c = int(key)
                dest = root / 'conditions' / name / split / f'{c:02d}_{CLASSES[c]}'
                dest.mkdir(parents=True, exist_ok=True)
                for i in indices:
                    src = pool_path(root, split, c, i)
                    target = dest / src.name
                    if mode == 'hardlink':
                        try:
                            os.link(src, target)
                        except OSError as exc:
                            raise OSError('Hard links unavailable; use --folder-mode copy (much more disk space), or none with the manifest loader.') from exc
                    else:
                        shutil.copy2(src, target)


def generate(source, output, pool_seed=11, subset_seed=11, groups=(), mixed=(),
             include_defaults=True, export_png=False, folder_mode='none', image_size=224):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    if pool_seed < 0 or subset_seed < 0:
        raise ValueError('Seeds must be nonnegative')
    if folder_mode not in ('none', 'hardlink', 'copy'):
        raise ValueError('Invalid folder mode')
    if folder_mode != 'none' and not export_png:
        raise ValueError('--folder-mode requires --export-png')
    configs = make_conditions(groups, mixed, include_defaults)
    labels = inspect_source(source, image_size)
    pools = make_pools(labels['train'], pool_seed, subset_seed)
    print('Hashing source NPZ (one sequential read)...', flush=True)
    digest = sha256(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.pathmnist-build-', dir=output.parent))
    try:
        evaluation = {}
        for split in ('val', 'test'):
            evaluation[split] = {'indices_by_class': {str(c): np.flatnonzero(labels[split] == c).tolist() for c in range(9)},
                                 'n_samples': len(labels[split])}
        write_json(staging / 'manifests' / 'evaluation.json', evaluation)
        write_json(staging / 'manifests' / 'class_pools.json', pools)
        metadata = dict(schema='pathmnist_nested_splits_v1', generator_version=VERSION,
                        source_sha256=digest, image_size=image_size, class_names=list(CLASSES),
                        pool_seed=pool_seed, subset_seed=subset_seed, baseline_per_class=1000,
                        budgets=list(ALLOWED), numpy_version=np.__version__, rng='PCG64/SeedSequence',
                        source_counts={s: np.bincount(y, minlength=9).tolist() for s, y in labels.items()},
                        export_png=export_png, folder_mode=folder_mode)
        write_json(staging / 'metadata.json', metadata)
        manifests = []
        with (staging / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['condition', *CLASSES, 'total_train'])
            for counts in configs:
                name = condition_name(counts)
                m = dict(condition=name, class_counts=list(counts), n_train=sum(counts),
                         train_indices_by_class={str(c): pools[str(c)][:n] for c, n in enumerate(counts)})
                write_json(staging / 'manifests' / 'conditions' / f'{name}.json', m)
                manifests.append(m)
                writer.writerow([name, *counts, sum(counts)])
        if export_png:
            export_pool(source, staging, labels, pools)
            if folder_mode != 'none':
                folder_export(staging, manifests, evaluation, folder_mode)
        (staging / '.gitignore').write_text('pool/\nconditions/\n*.npz\n', encoding='utf-8')
        os.rename(staging, output)
        print(f'Created {len(manifests)} conditions at {output}', flush=True)
        return output
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--npz', required=True, type=Path, help='Official pathmnist_224.npz')
    p.add_argument('--out', required=True, type=Path, help='New output directory; never overwritten')
    p.add_argument('--pool-seed', type=int, default=11, help='Select the fixed 1000/class candidate pool')
    p.add_argument('--subset-seed', type=int, default=11, help='Order samples inside the fixed pool')
    p.add_argument('--group', action='append', default=[], help='Sparse classes sharing a budget, e.g. ADI,TUM or 0,8; repeatable')
    p.add_argument('--condition', action='append', default=[], help='Mixed budgets, e.g. ADI=50,TUM=10; repeatable')
    p.add_argument('--no-default-conditions', action='store_true', help='Only baseline plus explicitly requested conditions')
    p.add_argument('--export-png', action='store_true', help='Export the 9000 train pool and all val/test PNGs once')
    p.add_argument('--folder-mode', choices=['none', 'hardlink', 'copy'], default='none', help='Optional legacy conditions/<condition>/<split>/<class> folders')
    p.add_argument('--image-size', type=int, default=224, help='Expected source size; no resizing (default 224)')
    a = p.parse_args()
    try:
        generate(a.npz, a.out, a.pool_seed, a.subset_seed, a.group, a.condition,
                 not a.no_default_conditions, a.export_png, a.folder_mode, a.image_size)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        p.exit(1, f'Error: {exc}\n')

if __name__ == '__main__':
    main()
