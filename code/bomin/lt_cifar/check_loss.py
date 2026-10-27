"""구현 일치 검사 (GPU 노드에서 실행: 공식 코드가 torch.cuda를 직접 쓴다).

같은 logits·라벨·클래스 수를 넣고 loss 값과 logits gradient를 비교한다.
  1) 공식 LDAMLoss(.orig_losses.py, 수정 전 원본)  vs  이 폴더의 losses.py(최신 PyTorch 호환 수정본)
  2) 공식 LDAMLoss  vs  캡스톤 PathMNIST 실험의 LDAMLoss(../losses/ldam.py)   (DRW 가중치 포함)
  3) 이 폴더의 ARCELoss  vs  캡스톤 ARCELoss(../losses/arce.py)  (gamma 갱신 결과)
사용: python check_loss.py
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_official():
    """공식 losses.py를 그대로 불러 실행해 본다. 최신 PyTorch에서 uint8 마스크 때문에 실패하면
    그 한 줄(dtype=torch.uint8 -> torch.bool)만 바꾼 버전을 쓴다."""
    src = open(os.path.join(HERE, ".orig_losses.py")).read()
    for patched in (False, True):
        code = src.replace("dtype=torch.uint8", "dtype=torch.bool") if patched else src
        m = type(sys)("off_losses")
        exec(compile(code, "official_losses.py", "exec"), m.__dict__)
        try:
            x = torch.rand(4, 3, device="cuda"); y = torch.tensor([0, 1, 2, 0], device="cuda")
            m.LDAMLoss([10, 5, 2], max_m=0.5, s=30)(x, y)
            print("공식 losses.py:", "원본 그대로 실행됨" if not patched
                  else "원본은 최신 PyTorch에서 실행 실패 -> uint8 마스크 한 줄만 bool로 바꿔 비교")
            return m
        except Exception as e:
            if patched:
                raise
            print("  (원본 실행 오류:", type(e).__name__, str(e).splitlines()[0][:80], ")")


def compare(tag, f_a, f_b, x, y):
    xa = x.clone().requires_grad_(True)
    xb = x.clone().requires_grad_(True)
    la, lb = f_a(xa, y), f_b(xb, y)
    la.backward(); lb.backward()
    dl = abs(la.item() - lb.item())
    dg = (xa.grad - xb.grad).abs().max().item()
    ok = dl < 1e-4 and dg < 1e-5        # float32 계산 순서 차이 정도만 허용
    print(f"[{'OK ' if ok else 'DIFF'}] {tag}: loss {la.item():.6f} vs {lb.item():.6f} (차이 {dl:.2e}), grad 최대차 {dg:.2e}")
    return ok


def main():
    assert torch.cuda.is_available(), "GPU 노드에서 실행하세요 (공식 코드가 torch.cuda 사용)"
    dev = torch.device("cuda")
    off = load_official()
    new = load("new_losses", os.path.join(HERE, "losses.py"))
    cap_ldam = load("cap_ldam", os.path.join(HERE, "..", "losses", "ldam.py"))
    cap_arce = load("cap_arce", os.path.join(HERE, "..", "losses", "arce.py"))

    torch.manual_seed(0)
    all_ok = True
    for cls in ([5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50],   # CIFAR-10-LT 100배
                [1000] * 8 + [50]):                                     # PathMNIST TUM 50
        C = len(cls)
        x = (torch.rand(128, C, device=dev) * 2 - 1)                   # cosine 범위 logits
        y = torch.randint(0, C, (128,), device=dev)
        o = off.LDAMLoss(cls, max_m=0.5, s=30)
        n = new.LDAMLoss(cls, max_m=0.5, s=30)
        all_ok &= compare(f"공식 vs 수정본 LDAM (C={C})", o, n, x, y)
        c = cap_ldam.LDAMLoss(cls, max_m=0.5, s=30, use_drw=True).to(dev)
        all_ok &= compare(f"공식 vs 캡스톤 LDAM (C={C})", o, c, x, y)
        # DRW 가중치 (공식 cifar_train.py와 같은 식) 적용 후 비교
        beta = 0.9999
        w = (1 - beta) / (1 - np.power(beta, cls)); w = w / w.sum() * C
        o_w = off.LDAMLoss(cls, max_m=0.5, s=30, weight=torch.cuda.FloatTensor(w))
        c.enable_drw()
        all_ok &= compare(f"공식 vs 캡스톤 LDAM-DRW (C={C})", o_w, c, x, y)

        # ARCE: 같은 F1 기록을 넣었을 때 gamma가 같은지
        a_new = new.ARCELoss(cls, total_epochs=30)
        a_cap = cap_arce.ARCELoss(cls, total_evals=30)
        rng = np.random.RandomState(0)
        worst = 0.0
        for e in range(30):
            f1 = np.clip(rng.uniform(0.0, 1.0, C) if e < 3 else rng.uniform(0.6, 1.0, C), 0, 1)
            if e == 0:
                f1[-1] = 0.0                                             # F1=0 처리도 확인
            a_new.update(f1.tolist())
            a_cap.update({"f1_per_class": f1.tolist()})
            worst = max(worst, (a_new.gamma - a_cap.gamma.cpu()).abs().max().item())
        ok = worst < 1e-6
        all_ok &= ok
        print(f"[{'OK ' if ok else 'DIFF'}] lt_cifar vs 캡스톤 ARCE gamma (C={C}): 30 epoch 동안 최대차 {worst:.2e}")
    print("\n결과:", "모두 일치" if all_ok else "불일치 있음 -> 위 DIFF 줄 확인")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
