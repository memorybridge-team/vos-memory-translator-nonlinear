#!/bin/bash
# GPU 1 only, one process at a time. Waits for the PUMaVOS oracle process ($1), finishes its missing cases,
# then: mask training data -> two fine-tuning arms -> J&F (PUMaVOS: arms; M3-VOS: arms + oracles).
T=/workspace/translator-structure-20261113; C=$T/jf/code
log(){ echo "[$(date "+%F %T")] $*" >> $T/logs/main.log; }
. /workspace/cmmt-design-review-20261104/env.sh
export PYTHONPATH=$C:/workspace/translator-refactor-20261112/e2e:$T/source/src:$CMMT_SAM2_ROOT:/workspace/cmmt-design-review-20261104/pylibs:/workspace/cmmt-design-review-20261104/code
export REVIEW_ROOT=/workspace/cmmt-design-review-20261104 CUDA_VISIBLE_DEVICES=1 STRUCT_OUT=$T/unseen
FTT=/workspace/translator-refactor-20261112/e2e/runs/e2e_tf_tgt/paired_translators.pt
cd $REVIEW_ROOT
log "main start, waiting for pid $1"
while kill -0 $1 2>/dev/null; do sleep 30; done
[ -f $C/struct_eval.py.next ] && mv $C/struct_eval.py.next $C/struct_eval.py
jf(){ # ds tag N extra-args...
  local ds=$1 tag=$2 N=$3; shift 3
  if [ $ds = pumavos ]; then X="--fractions 0.25,0.5,0.75"; else X="--max-videos 81 --fractions 0.5"; fi
  for a in 1 2 3 4 5 6; do
    have=$(ls $T/unseen/$tag/cases 2>/dev/null | wc -l); [ "$have" -ge $N ] && break
    log "jf $tag attempt $a have $have"
    REVIEW_GPU_FRACTION=0.92 python $C/struct_eval.py --dataset $ds --tag $tag "$@" $X >> $T/logs/$tag.log 2>&1
    sleep 15
  done
  log "jf $tag done: $(ls $T/unseen/$tag/cases | wc -l)/$N"
}
jf pumavos diag_pumavos 26 --method rm=reenc --method oc=target,ftt,target,ftt --method ftt=ftt
log "data gen"
for a in 1 2 3; do
  python $C/gen_mask_data.py --out $T/data/mask_fit --cases 2500 >> $T/logs/gen.log 2>&1 && break; sleep 15
done
log "data gen end: $(ls $T/data/mask_fit | grep -c pt) cases"
[ -f $T/STOP_AFTER_GEN ] && { log "stop flag"; exit 0; }
for arm in mask plain; do
  for a in 1 2 3; do
    [ -f $T/runs/e2e_$arm/paired_translators.pt ] && break
    log "train $arm attempt $a"
    python $C/train_e2e_mask.py --out $T/runs/e2e_$arm --data $T/data/mask_fit --init $FTT --arm $arm --updates 8000 >> $T/logs/train_$arm.log 2>&1
    sleep 15
  done
done
log "train end: $(ls $T/runs/*/paired_translators.pt 2>/dev/null | tr "\n" " ")"
export MODEL_MK_PATH=$T/runs/e2e_mask/paired_translators.pt MODEL_MK_KIND=mask_transformer MODEL_PL_PATH=$T/runs/e2e_plain/paired_translators.pt MODEL_PL_KIND=transformer
jf pumavos arms_pumavos 26 --method mk=model:mk --method pl=model:pl
jf m3vos arms_m3vos 110 --method mk=model:mk --method pl=model:pl --method rm=reenc --method oc=target,ftt,target,ftt
log "main end"; touch $T/MAIN_DONE
