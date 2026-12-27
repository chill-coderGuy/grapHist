# E4 handoff to Person B

Use the reviewed integration SHA containing both scripts. Work from the repository root with the staged checkpoint, normalization JSON and exactly the three approved training shards. Confirm 76,959 clean graphs and 37 exclusions. Keep E6 closed. The commands below supersede older notebook cells.

## Return these checks before launch approval

Use the same GPU, environment and data for all three resume calls. Use fresh output directories. Keep the cosine horizon at two epochs throughout.

```bash
T=src/train/train_phase1.py
R=/tmp/e4_resume_check
common=(--arm armB --objective sce_adj --seed 42 --epochs 2 --batch_size 32 --max_graphs 100 --lr 1e-4 --save_dir "$R")
python "$T" --exp RES_STRAIGHT "${common[@]}"
python "$T" --exp RES_SPLIT "${common[@]}" --stop_after_epochs 1
python "$T" --exp RES_SPLIT "${common[@]}" --resume "$R/RES_SPLIT_armB_seed42_latest_resume.pt"
```

Send both epoch-1 SCE and adjacency losses and their absolute differences (target agreement to four decimals), LR, epoch and update counters. Confirm 4+4 attempts and identical scheduler position. A changed horizon must be rejected. Use the rolling checkpoint for resume.

The longer diagnostic uses the pilot LR. Send the last five epochs, minimum adjacency BCE and maximum cosine margin. The handoff targets are BCE below about 0.45 and margin above +0.40.

```bash
python "$T" --exp OVERFIT2 --arm armB --objective sce_adj --seed 0 --epochs 60 --batch_size 16 --lr 3e-4 --w_edge 3 --edge_mask_rate 0 --max_graphs 100 --amp --save_dir /tmp/overfit2
```

## Production after explicit clearance

Use this Bash template once per arm and seed. Set ARM to armA or armB, SEED to 0, 1 or 2 and OUT to a persistent output directory. Run one process per assigned GPU at a time.

```bash
case "$ARM" in
  armA) OBJ=sce ;;
  armB) OBJ=sce_adj ;;
  *) exit 1 ;;
esac
python src/train/train_phase1.py --exp E4 --arm "$ARM" --objective "$OBJ" --seed "$SEED" \
  --init_ckpt ./checkpoints/graphist.pt --epochs 10 --batch_size 128 \
  --lr 1e-4 --head_lr 1e-2 --weight_decay 1e-4 --w_edge 3.0 \
  --edge_mask_rate 0 --grad_clip 2 --amp --save_dir "$OUT"
```

Expect 602 attempts per epoch and 6,020 per run. Sum the three per-epoch update fields across history. Report skips and any A/B mismatch before interpreting outcomes. Keep the six final checkpoints, logs, SHA and resume states through verification. For both seed-zero final files use `python eval_suite.py --ckpt "$OUT/E4_${ARM}_seed0.pt" --out "$OUT/E4_${ARM}_seed0_fast_eval.json" --fast`. Send both JSONs to A. Apply the locked protocol to the full paired runs.
