"""Read-only validation analysis; standard library plus repository schema validator."""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import sys

p = argparse.ArgumentParser()
p.add_argument('--repo', required=True)
p.add_argument('--b-root', required=True)
p.add_argument('--c-root', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
sys.path.insert(0, str(Path(a.repo) / 'code'))
from v2.results import validate_run

SEEDS = (11, 22, 33, 44, 55)
VERSIONS = {'mixintra2_v2': (2, 4, 10, 20), 'mixintra3_v2': (2, 4), 'mixintra4_v2': (2, 4)}
METRICS = ('tum_f1', 'tum_recall', 'macro_f1', 'non_tum_macro_f1')
sources, invalid, records = [], [], {}
uids = set()
for kind, root in [('B', a.b_root), ('C', a.c_root)]:
    for f in sorted(Path(root).rglob('run.json')):
        content = f.read_bytes()
        r = json.loads(content)
        errors = validate_run(r)
        if errors:
            raise ValueError((f.name, errors))
        assert r['run_uid'] not in uids, 'Duplicate run UID'
        uids.add(r['run_uid'])
        t, pr = r['treatment'], r['protocol']
        assert r['owner'] == 'cheolmin' and r['method'] == 'ce' and r['cond'] == 'tum_0050'
        assert r['data']['subset_id'] == 'r101' and pr['protocol_id'] == 'P2'
        assert not t['mixup']['enabled'] and not r['assessments']
        assert r['provenance']['code_dirty'] is False
        assert t['sample_source'] == ('orig' if kind == 'B' else 'gen')
        key = (t.get('gen_version') if kind == 'C' else 'B', t['exposure'], r['seed'])
        assert key not in records, ('Duplicate condition', key)
        sources.append(dict(kind=kind, run_id=r['run_id'], sha256=hashlib.sha256(content).hexdigest(), status=r['status']))
        if r['status'] == 'trained':
            assert [pr[k] for k in ('total_updates','successful_updates','attempted_steps','skipped_steps')] == [4200,4200,4200,0]
            assert pr['checkpoints']['last']['update'] == 4200
            hist = r['validation']['history']
            assert r['validation']['role'] == 'val_select' and hist[-1]['update'] == 4200
            assert sum(h['update'] == 4200 for h in hist) == 1
            m = hist[-1]['val_select']
            assert m['sample_order_hash'] == r['data']['eval_manifest_hashes']['val_select']
            assert all(math.isfinite(m[k]) and 0 <= m[k] <= 1 for k in METRICS)
        else:
            assert key == ('mixintra4_v2',2,11) and r['status'] == 'invalid_amp_skip'
            m = None
            invalid.append(dict(version=key[0],exposure=key[1],seed=key[2],run_id=r['run_id'],status=r['status'],successful_updates=pr['successful_updates'],attempted_steps=pr['attempted_steps'],skipped_steps=pr['skipped_steps']))
        records[key] = (r,m)

expected = {('B',k,s) for k in (2,4,10,20) for s in SEEDS} | {(v,k,s) for v,ks in VERSIONS.items() for k in ks for s in SEEDS}
assert set(records) == expected, ('Missing or extra conditions', expected ^ set(records))
assert len(invalid) == 1

def stats(xs):
    return dict(n=len(xs),mean=statistics.mean(xs),sd=statistics.stdev(xs))

pairs, groups = [], []
for v, ks in VERSIONS.items():
    for k in ks:
        group = []
        for s in SEEDS:
            cr, cm = records[(v,k,s)]
            br, bm = records[('B',k,s)]
            if cm is None:
                continue
            checks = {'data':cr['data']==br['data']}
            for f in ('protocol_hash','seed_policy','total_updates'):
                checks['protocol.'+f] = cr['protocol'][f] == br['protocol'][f]
            for f in ('plan_hash','loss_params','weight_basis','mixup','exposure'):
                checks['treatment.'+f] = cr['treatment'][f] == br['treatment'][f]
            for f in ('item_trace_digest','augment_trace_digest','mixup_trace_digest'):
                checks['exposure.'+f] = cr['exposure'][f] == br['exposure'][f]
            for f in ('initial_state_hash','weights_sha256','code_revision','python','torch','numpy','cuda','cudnn','amp','deterministic'):
                checks['provenance.'+f] = cr['provenance'][f] == br['provenance'][f]
            assert all(checks.values()), (v,k,s,[f for f,ok in checks.items() if not ok])
            row = dict(version=v,exposure=k,seed=s,b_run_id=br['run_id'],c_run_id=cr['run_id'],
                       b_gpu=br['provenance']['device'],c_gpu=cr['provenance']['device'],checks=checks,
                       b={m:bm[m] for m in METRICS},c={m:cm[m] for m in METRICS},delta_pp={m:100*(cm[m]-bm[m]) for m in METRICS})
            pairs.append(row)
            group.append(row)
        groups.append(dict(version=v,exposure=k,seeds=[r['seed'] for r in group],n=len(group),
                           same_gpu_pairs=sum(r['b_gpu']==r['c_gpu'] for r in group),
                           b={m:stats([100*r['b'][m] for r in group]) for m in METRICS},
                           c={m:stats([100*r['c'][m] for r in group]) for m in METRICS},
                           delta_pp={m:stats([r['delta_pp'][m] for r in group]) for m in METRICS}))
report = dict(scope='Exploratory val_select, last@4200. No test evaluation or confirmatory significance claim.',
              units='per-seed b/c: 0..1; group b/c: percent; differences: percentage points; SD: sample n-1',
              validation=dict(records=60,trained=59,invalid=1,valid_pairs=len(pairs),schema='PASS',pair_checks='PASS',
                              checkpoint_bytes='Not available locally; not rehashed in this analysis'),
              invalid=invalid,groups=groups,pairs=pairs,sources=sources)
out = Path(a.out)
out.mkdir(parents=True,exist_ok=True)
(out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
lines = ['# TUM 내부 Mixup과 B 대조군 검증 비교','',
         'val_select의 last@4200만 비교했습니다. test 평가와 유의성 검정은 수행하지 않았습니다.', '',
         '60개 JSON의 스키마와 식별자를 검증했습니다. B 20건과 C 39건은 정상 완료이며 C 1건은 invalid_amp_skip으로 제외했습니다.',
         '원본 파일은 변경하지 않았습니다. checkpoint 실물은 내려받지 않았으므로 이번 로컬 분석에서 해시를 재검증하지 않았습니다.', '',
         '데이터, 프로토콜, seed, 계획, 손실, 초기 가중치, 샘플 및 증강 순서와 라이브러리 버전을 39쌍에서 확인했습니다. GPU 모델 차이는 아래에 표시합니다.', '',
         '## 동일 seed 비교 요약','',
         '점수는 %, 차이는 C−B의 %p입니다. 평균 ± 표본 표준편차입니다. B 평균도 해당 C와 짝지어진 seed만 사용합니다.','',
         '| 생성본 | k | 쌍 수 | B TUM F1 | C TUM F1 | Δ TUM F1 | Δ Recall | Δ Macro-F1 | Δ 비TUM Macro-F1 | 동일 GPU 쌍 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for g in groups:
    fmt=lambda x:f"{x['mean']:.3f} ± {x['sd']:.3f}"
    lines.append('| '+' | '.join([g['version'],str(g['exposure']),str(g['n']),fmt(g['b']['tum_f1']),fmt(g['c']['tum_f1'])]+[fmt(g['delta_pp'][m]) for m in METRICS]+[str(g['same_gpu_pairs'])])+' |')
lines += ['', '## Seed별 비교','', '| 생성본 | k | seed | B TUM F1 (%) | C TUM F1 (%) | Δ TUM F1 (%p) | Δ Recall (%p) | Δ Macro-F1 (%p) | Δ 비TUM Macro-F1 (%p) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in pairs:
    lines.append('| '+' | '.join([r['version'],str(r['exposure']),str(r['seed']),f"{100*r['b']['tum_f1']:.3f}",f"{100*r['c']['tum_f1']:.3f}"]+[f"{r['delta_pp'][m]:+.3f}" for m in METRICS])+' |')
lines += ['', '## 해석과 제한','',
          '- mixintra4_v2 ×2 seed 11은 AMP skip으로 제외했습니다. 해당 조건은 4쌍이며 다른 조건은 5쌍입니다.',
          '- 동일 B run을 여러 생성본 비교에 재사용합니다. 39쌍을 독립된 39회 실험으로 합산하면 안 됩니다.',
          '- GPU 모델이 다른 쌍이 있으므로 환경 차이가 완전히 제거된 비교는 아닙니다.',
          '- 여러 조건의 검증 성능을 이미 확인한 탐색 분석입니다. 가장 큰 차이를 확정적 우월성이나 test 성능으로 해석하지 않습니다.',
          '- test 평가 대상과 비교 규칙은 test 결과를 보기 전에 별도로 고정해야 합니다.',
          '- 비교별 세부 검사 결과, GPU 모델, 원본 SHA256은 comparison.json에 기록했습니다.', '']
(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'validation':report['validation'],'groups':[{ 'version':g['version'],'k':g['exposure'],'n':g['n'],'delta_f1':g['delta_pp']['tum_f1'],'same_gpu':g['same_gpu_pairs']} for g in groups]},ensure_ascii=False,indent=2))
