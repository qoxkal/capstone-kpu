"""학습 없이 schema 2 레코드를 만드는 도우미 (수집·선택·통계·대시보드 테스트용, 임시 폴더에만 씀)."""
import copy
import os

import numpy as np
import v2_fixtures  # noqa: F401  (code/ 경로 설정)

from v2.ids import sha256_json, treatment_label
from v2.metrics import compute_metrics
from v2.results import add_assessment, finalize_identity, write_run

DV = "pm224_v2_p11"
PHASH = {"P2": "a" * 64, "P2-cos": "b" * 64}


def base_record(owner="hyeona", method="ce", cond="tum_0050", subset="r101", seed=11, source="orig", k=1, mixup=False,
                protocol="P2", val_tum_f1=0.8, val_non=0.95, code="c1", weight_basis=None, gen="g1"):
    sub = "pool1000" if cond == "balanced_1000" else subset
    plan = sha256_json([cond, sub, k])
    rec = dict(
        schema=2, record_kind="run", status="trained", run_uid=None, run_id=None, experiment_key=None, owner=owner,
        method=method, cond=cond, scientific_condition="pool1000" if cond == "balanced_1000" else cond, seed=seed,
        data=dict(data_version=DV, pool_manifest_hash="p" * 64, subset_id=sub, condition_manifest_hash=sha256_json([cond, sub]),
                  val_roles_hash="v" * 64, eval_manifest_hashes=dict(val_select="1" * 64, val_cal="2" * 64,
                                                                    val_feedback="3" * 64, test="4" * 64)),
        treatment=dict(label=treatment_label(source, k, mixup), sample_source=source, exposure=k, plan_hash=plan,
                       mixup=dict(enabled=mixup), loss_params={}, weight_basis=weight_basis,
                       gen_version=gen if source == "gen" else None,
                       gen_manifest_hash=("e" * 64) if source == "gen" else None,
                       gen_binding_hash=("f" * 64) if source == "gen" else None),
        protocol=dict(protocol_id=protocol, protocol_hash=PHASH[protocol], budget_type="updates", total_updates=4200,
                      successful_updates=4200, attempted_steps=4200, skipped_steps=0,
                      checkpoints=dict(best=dict(update=2800), last=dict(update=4200)),
                      seed_policy=dict(seed=seed)),
        provenance=dict(code_revision=code, dirty_diff_hash=None),
        validation=dict(history=[dict(update=4200, val_select=dict(tum_f1=val_tum_f1, non_tum_macro_f1=val_non,
                                                                    macro_f1=0.9, acc=0.9))], best_update=4200),
        exposure={}, artifacts={}, assessments=[],
        config=dict(opt="adamw", lr=0.0003, wd=0.0001, sched="cosine_warmup", aug="flip_rot", batch_size=64,
                    total_updates=4200, ckpt_rule="best_val_select_macro_f1"))
    return finalize_identity(rec)


def test_logits(tum_recall, seed, n_per=20):
    """TUM recall이 대략 tum_recall이 되는 test logits (비TUM은 정답)."""
    rng = np.random.default_rng(seed)
    y = np.arange(9).repeat(n_per)
    pred = y.copy()
    tum = np.where(y == 8)[0]
    miss = rng.choice(tum, size=int(round((1 - tum_recall) * len(tum))), replace=False)
    pred[miss] = 6
    z = np.zeros((len(y), 9))
    z[np.arange(len(y)), pred] = 4.0
    return z, y


def write_evaluated(root, rec, tum_recall, eval_seed, artifacts_root=None, checkpoint="last", postprocess="raw"):
    path = write_run(root, copy.deepcopy(rec))
    z, y = test_logits(tum_recall, eval_seed)
    ids = [f"{DV}:test:{i}" for i in range(len(y))]
    m = compute_metrics(z, y, sample_ids=ids)
    pa = None
    if artifacts_root:
        d = os.path.join(artifacts_root, rec["run_id"])
        os.makedirs(d, exist_ok=True)
        name = f"eval_{checkpoint}_{postprocess}.npz"
        np.savez(os.path.join(d, name), effective_logits=z, postprocessed_logits=z, labels=y, sample_ids=np.asarray(ids))
        from v2.ids import sha256_file
        pa = dict(name=name, sha256=sha256_file(os.path.join(d, name)))
    a = dict(checkpoint=checkpoint, postprocess=postprocess, split="test", eval_manifest_hash="4" * 64,
             sample_order_hash=m["sample_order_hash"], metrics=m, calibration=None, lock=dict(scope="test"),
             private_artifact=pa, created="2026-10-29 00:00:00")
    return path, add_assessment(path, a)
