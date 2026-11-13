#!/bin/bash
# NOT RUN (2026-11-13: the user asked for design only). Exact steps to train and evaluate the three
# candidates later on gpu-server, GPU 1 only, one process at a time. Launch detached:
#   setsid nohup bash /workspace/translator-structure-20261113/jf/code/run_later.sh < /dev/null > /workspace/translator-structure-20261113/logs/run_later.out 2>&1 &
# Every step writes a new folder and skips work that already exists. Evaluator OOM on long videos: the jf()
# loop reruns missing cases in a fresh process until PUMaVOS has 26 case files and M3-VOS 110.
set -u
T=/workspace/translator-structure-20261113; C=$T/jf/code
SBTF=/workspace/translator-refactor-20261112/runs/sb-tf/train/paired_translators.pt          # tf (MSE)
FTT=/workspace/translator-refactor-20261112/e2e/runs/e2e_tf_tgt/paired_translators.pt        # ftt (best)
log(){ echo "[$(date "+%F %T")] $*" >> $T/logs/run_later.log; }
. /workspace/cmmt-design-review-20261104/env.sh
export PYTHONPATH=$C:/workspace/translator-refactor-20261112/e2e:$T/source/src:$CMMT_SAM2_ROOT:/workspace/cmmt-design-review-20261104/pylibs:/workspace/cmmt-design-review-20261104/code
export REVIEW_ROOT=/workspace/cmmt-design-review-20261104 CUDA_VISIBLE_DEVICES=1 STRUCT_OUT=$T/unseen
cd $REVIEW_ROOT
jf(){ local ds=$1 tag=$2 N=$3; shift 3
  if [ $ds = pumavos ]; then X="--fractions 0.25,0.5,0.75"; else X="--max-videos 81 --fractions 0.5"; fi
  for a in 1 2 3 4 5 6; do
    have=$(ls $T/unseen/$tag/cases 2>/dev/null | wc -l); [ "$have" -ge $N ] && break
    log "jf $tag attempt $a have $have"
    REVIEW_GPU_FRACTION=0.92 python $C/struct_eval.py --dataset $ds --tag $tag "$@" $X >> $T/logs/$tag.log 2>&1; sleep 15
  done; log "jf $tag: $(ls $T/unseen/$tag/cases | wc -l)/$N"; }

# --- Candidate 1: per-channel contrast gain (closed form, fit split only; CPU is enough) ---
for name in tf ftt; do
  init=$SBTF; [ $name = ftt ] && init=$FTT
  [ -f $T/runs/cg_$name/paired_translators.pt ] || CUDA_VISIBLE_DEVICES="" python $C/fit_contrast_gain.py --init $init --kind transformer \
      --data $REVIEW_ROOT/data/fit --records 20000 --out $T/runs/cg_$name/paired_translators.pt >> $T/logs/cg_$name.log 2>&1
done
export MODEL_CGTF_PATH=$T/runs/cg_tf/paired_translators.pt MODEL_CGTF_KIND=contrast_gain
export MODEL_CGFT_PATH=$T/runs/cg_ftt/paired_translators.pt MODEL_CGFT_KIND=contrast_gain
# --- Candidates 1 and 3 together (no training): gain, promotion, both ---
M1="--method cgtf=model:cgtf --method cgft=model:cgft --method pftt=promote:ftt"
M2="--method pcgtf=promote:model:cgtf --method pcgft=promote:model:cgft"
jf pumavos c13a_pumavos 26 $M1
jf pumavos c13b_pumavos 26 $M2
jf m3vos c13a_m3vos 110 $M1
jf m3vos c13b_m3vos 110 $M2
# --- Candidate 2: mask path (needs new data with Small's stored masks, then two fine-tuning arms) ---
for a in 1 2 3; do python $C/gen_mask_data.py --out $T/data/mask_fit --cases 2500 >> $T/logs/gen.log 2>&1 && break; sleep 15; done
for arm in mask plain; do
  [ -f $T/runs/e2e_$arm/paired_translators.pt ] || python $C/train_e2e_mask.py --out $T/runs/e2e_$arm --data $T/data/mask_fit \
      --init $FTT --arm $arm --updates 8000 >> $T/logs/train_$arm.log 2>&1
done
export MODEL_MK_PATH=$T/runs/e2e_mask/paired_translators.pt MODEL_MK_KIND=mask_transformer
export MODEL_PL_PATH=$T/runs/e2e_plain/paired_translators.pt MODEL_PL_KIND=transformer
M3="--method mk=model:mk --method pl=model:pl --method pmk=promote:model:mk"
jf pumavos c2_pumavos 26 $M3
jf m3vos c2_m3vos 110 $M3
# --- Oracle bounds (past RGB; diagnostics only) on M3-VOS; PUMaVOS has 7 of 26 cases in diag_pumavos ---
jf pumavos diag_pumavos 26 --method rm=reenc --method oc=target,ftt,target,ftt --method ftt=ftt
jf m3vos diag_m3vos 110 --method rm=reenc --method oc=target,ftt,target,ftt
# --- Paired, video-bootstrapped summary against ftt, Base+ alone and Small alone ---
python3 $T/sum_struct.py c13a_pumavos,c13b_pumavos,c2_pumavos,diag_pumavos c13a_m3vos,c13b_m3vos,c2_m3vos,diag_m3vos > $T/summary_later.txt
log "done"; touch $T/LATER_DONE
