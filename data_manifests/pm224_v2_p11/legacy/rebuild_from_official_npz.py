"""Create a pixel-preserving, reproducible PathMNIST-224 TUM scarcity dataset.

Usage: python build_pathmnist.py --source pathmnist_224.npz --out DATASET
Requires numpy and Pillow. On Seraph, run only on an allocated compute node,
and put --source and --out under /local_datasets.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from PIL import Image

CLASSES = [
    ('00_ADI', 'adipose'), ('01_BACK', 'background'), ('02_DEB', 'debris'),
    ('03_LYM', 'lymphocytes'), ('04_MUC', 'mucus'), ('05_MUS', 'smooth muscle'),
    ('06_NORM', 'normal colon mucosa'), ('07_STR', 'cancer-associated stroma'),
    ('08_TUM', 'colorectal adenocarcinoma epithelium'),
]
COUNTS = {
    'train': [9366,9509,10360,10401,8006,12182,7886,9401,12885],
    'val': [1041,1057,1152,1156,890,1354,877,1045,1432],
    'test': [1338,847,339,634,1035,592,741,421,1233],
}
BUDGETS = [1000, 500, 200, 100, 50]
FIELDS = ['path','split','source_index','class_id','class_name','selection_rank','pixel_sha256']

def dump_csv(path, rows, fields=FIELDS):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def relative_link(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())

def save_png(out, split, idx, cls, rank, pixels):
    rel = Path('pool') / split / CLASSES[cls][0] / f'{split}_{idx:06d}.png'
    path = out / rel
    Image.fromarray(pixels).save(path, format='PNG', compress_level=3)
    with Image.open(path) as image:
        decoded = np.asarray(image)
        if image.mode != 'RGB' or image.size != (224,224) or not np.array_equal(decoded,pixels):
            raise RuntimeError(f'PNG round-trip failed: {path}')
    return dict(path=rel.as_posix(), split=split, source_index=idx, class_id=cls,
                class_name=CLASSES[cls][1], selection_rank=rank,
                pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit('Output already exists; use a new output directory.')
    print('Verifying official source MD5...', flush=True)
    digest = hashlib.md5()
    with args.source.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            digest.update(b)
    if digest.hexdigest() != '2c51a510bcdc9cf8ddb2af93af1eadec':
        raise SystemExit('Source MD5 differs from the official PathMNIST-224 release.')
    out.mkdir(parents=True)
    (out/'manifests').mkdir()
    for split in COUNTS:
        for name, _ in CLASSES:
            (out/'pool'/split/name).mkdir(parents=True)
    labels, selected, ranks = {}, {}, {}
    with zipfile.ZipFile(args.source) as z:
        for split in COUNTS:
            with z.open(f'{split}_labels.npy') as f:
                labels[split] = np.load(f,allow_pickle=False).reshape(-1)
            actual = np.bincount(labels[split],minlength=9).tolist()
            if actual != COUNTS[split]:
                raise RuntimeError(f'Unexpected label counts for {split}: {actual}')
        for cls in range(9):
            candidates = np.flatnonzero(labels['train']==cls)
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([args.seed,cls])))
            chosen = rng.permutation(candidates)[:1000]
            selected[cls] = chosen.tolist()
            ranks.update({int(idx):rank+1 for rank,idx in enumerate(chosen)})
        selected_train = set(ranks)
        all_rows = {}
        for split in COUNTS:
            rows = []
            started = time.monotonic()
            with z.open(f'{split}_images.npy') as stream, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                version = np.lib.format.read_magic(stream)
                if version == (1,0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2,0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise RuntimeError(f'Unexpected NPY version {version}')
                if shape != (len(labels[split]),224,224,3) or fortran or dtype != np.dtype('uint8'):
                    raise RuntimeError(f'Unexpected NPY layout: {shape}, {fortran}, {dtype}')
                for lo in range(0,shape[0],128):
                    n = min(128,shape[0]-lo)
                    data = stream.read(n*224*224*3)
                    if len(data) != n*224*224*3:
                        raise RuntimeError('Unexpected end of image data')
                    block = np.frombuffer(data,dtype=np.uint8).reshape(n,224,224,3)
                    futures = []
                    for j, pixels in enumerate(block):
                        idx = lo+j
                        if split == 'train' and idx not in selected_train:
                            continue
                        futures.append(pool.submit(save_png,out,split,idx,int(labels[split][idx]),ranks.get(idx,'') if split=='train' else '',pixels))
                    rows.extend(f.result() for f in futures)
                    if lo % 4096 == 0:
                        print(f'{split}: scanned {lo+n}/{shape[0]}; saved {len(rows)}; {time.monotonic()-started:.0f}s',flush=True)
                if stream.read(1):
                    raise RuntimeError('Unexpected trailing array data')
            rows.sort(key=lambda r:r['source_index'])
            all_rows[split] = rows
            dump_csv(out/'manifests'/f'{split}_pool.csv',rows)
    conditions = []
    for budget in BUDGETS:
        name = 'balanced_1000' if budget==1000 else f'tum_{budget:04d}'
        dest = out/'conditions'/name
        train = dest/'train'
        train.mkdir(parents=True)
        chosen_tum = set(selected[8][:budget])
        condition_rows = [r for r in all_rows['train'] if r['class_id']!=8 or r['source_index'] in chosen_tum]
        for cls,(folder,_) in enumerate(CLASSES):
            target = out/'pool'/'train'/folder
            if cls != 8 or budget == 1000:
                relative_link(target,train/folder)
            else:
                (train/folder).mkdir()
                for idx in selected[8][:budget]:
                    relative_link(target/f'train_{idx:06d}.png',train/folder/f'train_{idx:06d}.png')
        relative_link(out/'pool'/'val',dest/'val')
        relative_link(out/'pool'/'test',dest/'test')
        dump_csv(out/'manifests'/f'{name}_train.csv',condition_rows)
        conditions.append({'name':name,'train_count':8000+budget,'class_counts':[1000]*8+[budget],'val_count':10004,'test_count':7180})
    manifest = {
        'dataset':'PathMNIST-224','source_url':'https://zenodo.org/records/10519652/files/pathmnist_224.npz?download=1',
        'source_md5':digest.hexdigest(),'license':'CC BY 4.0','size':[224,224],'channels':3,
        'seed':args.seed,'rng':'NumPy PCG64 with SeedSequence([seed, class_id])',
        'numpy_version':np.__version__,'protected_class_id':8,'protected_class':'TUM',
        'sampling':'Uniform random permutation per class without replacement; use first 1000. TUM budgets are prefixes of that same permutation.',
        'splits':'Official train/val/test membership preserved. All official validation and test images retained.',
        'classes':[{'id':i,'folder':c[0],'name':c[1]} for i,c in enumerate(CLASSES)],
        'official_class_counts':COUNTS,'unique_image_count':26184,'conditions':conditions,
    }
    (out/'dataset_config.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'selection_indices.json').write_text(json.dumps({str(c):v for c,v in selected.items()},indent=2)+'\n',encoding='utf-8')
    print('Verifying condition counts, links and nested subsets...',flush=True)
    for condition in conditions:
        path = out/'conditions'/condition['name']
        for split,expected in [('train',condition['class_counts']),('val',COUNTS['val']),('test',COUNTS['test'])]:
            observed=[]
            for folder,_ in CLASSES:
                files=list((path/split/folder).glob('*.png'))
                if not all(p.is_file() and p.resolve().is_relative_to(out) for p in files):
                    raise RuntimeError('Broken or external symbolic link')
                observed.append(len(files))
            if observed != expected:
                raise RuntimeError(f'Counts differ: {condition["name"]} {split} {observed}')
    if len(list((out/'pool').rglob('*.png'))) != 26184:
        raise RuntimeError('Incorrect pool count')
    for small,large in zip(reversed(BUDGETS[1:]),reversed(BUDGETS[:-1])):
        if not set(selected[8][:small]).issubset(selected[8][:large]):
            raise RuntimeError('Nested subset check failed')
    report={'status':'passed','source_md5_verified':True,'official_label_counts_verified':True,
            'all_26184_png_pixels_verified_against_source':True,'all_condition_counts_verified':True,
            'all_links_resolve_inside_dataset':True,'nested_TUM_subsets_verified':True,
            'split_identity':'Original split name plus original index retained; no movement between splits.',
            'note':'Distinct source IDs are preserved. This does not claim patient-level disjointness between the official training and validation sets.'}
    (out/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('DONE '+str(out),flush=True)

if __name__=='__main__':
    main()
