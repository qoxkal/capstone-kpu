from pathlib import Path
import csv, hashlib, json
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
config=json.loads((root/'dataset_config.json').read_text())
for split in ['train','val','test']:
    with (root/'manifests'/f'{split}_pool.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        p=root/row['path']
        with Image.open(p) as im:
            assert im.mode=='RGB' and im.size==(224,224), str(p)
            assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==row['pixel_sha256'],str(p)
    print(split, len(rows), 'PNG files verified',flush=True)
for c in config['conditions']:
    for split in ['train','val','test']:
        counts=[]
        for cls in config['classes']:
            files=list((root/'conditions'/c['name']/split/cls['folder']).glob('*.png'))
            assert all(p.is_file() and p.resolve().is_relative_to(root) for p in files)
            counts.append(len(files))
        expected=c['class_counts'] if split=='train' else config['official_class_counts'][split]
        assert counts==expected,(c['name'],split,counts)
    print(c['name'], 'links and counts verified',flush=True)
print('ALL CHECKS PASSED')
