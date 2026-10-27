#!/usr/bin/bash
# 노드 로컬(/local_datasets/$USER/cifar)에 CIFAR-10을 준비한다 (GPU 노드에서 실행, master 금지).
# 필요: PC에서 받은 cifar-10-python.tar.gz 를 NAS에 -> /data/$USER/cifar/cifar-10-python.tar.gz
SRC=/data/$USER/cifar/cifar-10-python.tar.gz
LOCAL=/local_datasets/$USER/cifar
LOCK=/local_datasets/$USER/.prep_cifar_lock
mkdir -p $LOCAL
until mkdir $LOCK 2>/dev/null; do echo "[prep] 다른 job이 준비 중... 대기"; sleep 10; done
if [ ! -f $LOCAL/.ready ]; then
  echo "[prep] $(hostname): CIFAR-10 복사/해제"
  cp $SRC $LOCAL/ || { rmdir $LOCK; exit 1; }
  ( cd $LOCAL && echo "c58f30108f718f92721af3b95e74349a  cifar-10-python.tar.gz" | md5sum -c - \
      && tar -xzf cifar-10-python.tar.gz ) && touch $LOCAL/.ready \
    || { echo "[prep] 실패"; rmdir $LOCK; exit 1; }
fi
rmdir $LOCK
echo "[prep] 준비 완료: $LOCAL"
