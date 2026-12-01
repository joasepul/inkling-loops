#!/bin/bash
# v4 run definitions. Usage: ./v4_runs.sh <run>   (logs/<run>.log, results/<run>, ckpt/<run>)
# Shared recipe: orig base; loop control + LoRA r64 + adapter 256; text P ~ U[3,8], supervised at passes 3..P
# (--readout_min 3) with 0.3 CE + 0.7 KL (--alpha 0.3) to the released model at K=3;
# depth-aligned binding chains n<=12 (1 hop/pass) every 4th step; no-CoT arithmetic every 6th; tbptt 6; 400 steps.
# Fits on a single 44 GB A40 (~31 GB peak VRAM).
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON="${PYTHON:-python3}"
COMMON="--repo thinkingmachines/Inkling-2-Mini --data mix --mix_path data/mix_v1.pt --lora_rank 64 --adapter_dim 256
        --lr 1e-4 --lora_lr 2e-4 --lam 1.0 --wdecay 0 --tbptt 6 --p_dist uniform --pmin 3 --pmax 8 --readout_min 3
        --alpha 0.3 --step_every 4 --step_bs 6 --step_nmin 1 --step_nmax 12 --step_align --step_extra 2
        --step_n_eval 30 --arith_every 6 --steps 400 --eval_every 100 --eval_kmax 12"
case $1 in
  v4a_s0)    ARGS="$COMMON --seed 0";;                                       # text mix only
  v4d_s0)    ARGS="$COMMON --contract 0.1 --seed 0";;                         # v4a + contraction penalty (no traces)
  v4b_s0)    ARGS="$COMMON --trace_path data/traces_k3.pt --trace_frac 0.5 --trace_correct_only --seed 0";;  # + own CoT traces
  v4c_s0)    ARGS="$COMMON --trace_path data/traces_k3.pt --trace_frac 0.5 --trace_correct_only --contract 0.1 --seed 0";;
  smoke)     ARGS="$COMMON --steps 6 --eval_every 1000 --eval_kmax 4 --n_eval 2 --step_n_eval 2 --arith_n_eval 4 --seed 0";;
  *) echo "unknown run $1"; exit 1;;
esac
"$PYTHON" train.py --run "$1" $ARGS > "logs/$1.log" 2>&1
