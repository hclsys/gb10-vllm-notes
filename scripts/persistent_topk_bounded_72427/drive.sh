#!/bin/bash
S=$1; V=~/code/gb10_bi_sweep/261107_0746_vllm_nightly_env_ff05baf8b/venv
echo "case | rows | vis | cols | k | base A1/A2 us | pr B1/B2 us | speedup | exact"
while read name rows vis cols k; do
  r=(); ex=()
  for arm in base pr pr base; do
    o=$(timeout 300 taskset -c 5-9,15-19 $V/bin/python $S/tcase.py $S $arm $rows $vis $cols $k 2>&1 | grep '^RES' || echo "RES FAIL FAIL")
    set -- $o; r+=($2); ex+=($3)
  done
  sp=$(python3 -c "a=($( [ ${r[0]} = FAIL ] && echo 0 || echo ${r[0]})+$( [ ${r[3]} = FAIL ] && echo 0 || echo ${r[3]}))/2; b=($( [ ${r[1]} = FAIL ] && echo 0 || echo ${r[1]})+$( [ ${r[2]} = FAIL ] && echo 0 || echo ${r[2]}))/2; print(f'{a/b:.2f}x' if b else 'n/a')")
  echo "$name | $rows | $vis | $cols | $k | ${r[0]}/${r[3]} | ${r[1]}/${r[2]} | $sp | ${ex[0]}/${ex[1]}/${ex[2]}/${ex[3]}"
done <<'CASES'
QSA_dec 3 5000 139392 512
QSA_dec 24 5000 139392 512
QSA_dec 60 5000 139392 512
QSA_dec 128 5000 139392 512
QSA_dec 192 5000 139392 512
QSA_dec 192 24000 139392 512
QSA_dec 384 24000 139392 512
QSA_dec 3 65536 139392 512
QSA_dec 8 96000 139392 512
QSA_dec 1 139392 139392 512
QSA_pre 512 20000 139392 512
QSA_pre 4096 20000 139392 512
QSA_pre 4608 96000 139392 512
DSA_dec 32 32768 65536 2048
DSA_dec 4 65536 65536 2048
DSA_pre 1024 32768 65536 2048
CASES
