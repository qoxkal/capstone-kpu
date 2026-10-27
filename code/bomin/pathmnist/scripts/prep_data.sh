#!/usr/bin/bash
# 노드 로컬(/local_datasets/$USER)에 PathMNIST-224 TUM 데이터를 준비한다. (GPU 노드에서만 실행, master 금지)
# 필요: NAS에 tar 7개 + SHA256SUMS.txt  ->  /data/$USER/pathmnist_tar/
# 같은 노드에서 여러 job이 동시에 풀지 않도록 mkdir 락을 쓴다.
# 이미 수동으로 풀어서 검증까지 끝냈다면:  touch /local_datasets/$USER/pathmnist224_TUM_seed11/.ready
SRC=/data/$USER/pathmnist_tar
LOCAL=/local_datasets/$USER
ROOT=$LOCAL/pathmnist224_TUM_seed11
LOCK=$LOCAL/.prep_lock

mkdir -p $LOCAL
until mkdir $LOCK 2>/dev/null; do echo "[prep] 다른 job이 준비 중... 대기"; sleep 15; done
if [ ! -f $ROOT/.ready ]; then
  echo "[prep] $(hostname): 데이터 복사/해제 시작"
  df -h $LOCAL | tail -1
  cp $SRC/pathmnist224_TUM_seed11_part*.tar $SRC/SHA256SUMS.txt $LOCAL/ || { rmdir $LOCK; exit 1; }
  ( cd $LOCAL && sha256sum -c SHA256SUMS.txt && for a in pathmnist224_TUM_seed11_part*.tar; do tar -xf "$a"; done ) \
    && touch $ROOT/.ready && rm -f $LOCAL/pathmnist224_TUM_seed11_part*.tar \
    || { echo "[prep] 실패"; rmdir $LOCK; exit 1; }
fi
rmdir $LOCK
echo "[prep] 준비 완료: $ROOT"
