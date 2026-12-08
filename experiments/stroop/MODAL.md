# Run Q2 Stroop phase 2b on Modal

Run these commands from the repository root in Bash with the project Python environment active. Use a Modal 1.6.x client. Modal GPU and CPU time both cost money.

## Deploy and stage the inputs

```sh
python -m pip install 'modal==1.6.4'
modal deploy experiments/stroop/modal_app.py
python -m experiments.stroop.modal_submit spawn prefetch
```

Prefetch caches the pinned Qwen2-VL snapshot in `q2-stroop-models`. Wait for it to succeed before the first GPU call. The paths below are relative to the root of `q2-stroop-work`, which the app mounts at `/work`. Set `REFERENCE_DIR` to a local directory containing the three archived manifests in the indicated subdirectories.

```sh
modal volume put q2-stroop-work data/generic_text/c4_validation_00000.txt /data/generic_text/c4_validation_00000.txt
modal volume put q2-stroop-work runs/q2_stroop/sae_phase2 /runs/q2_stroop/sae_phase2
modal volume put q2-stroop-work "$REFERENCE_DIR/stroop_sae_train/manifest.json" /reference/stroop_sae_train/manifest.json
modal volume put q2-stroop-work "$REFERENCE_DIR/stroop_dev/manifest.json" /reference/stroop_dev/manifest.json
modal volume put q2-stroop-work "$REFERENCE_DIR/visual_binding_g200/manifest.json" /reference/visual_binding_g200/manifest.json
```

The phase 2 upload should place the `<name>_s<seed>` checkpoint directories directly under `/runs/q2_stroop/sae_phase2`.

```sh
python -m experiments.stroop.modal_submit spawn prepare_data
python -m experiments.stroop.modal_submit status
modal app logs q2-stroop
```

The CPU preparation call generates missing datasets and prints JSON comparisons for the uploaded reference manifests. The Stroop dev reference used matplotlib 3.8.0 and the SAE training reference used 3.10.9. Preparation ignores the dataset ID and the matplotlib version in the comparison and still requires matching image hashes. Check for a successful call before starting collection.

Use `status` to check the call IDs saved in `.agent_work/junqi/modal_calls.jsonl`. Pass `--ledger PATH` to `spawn` and `status` to use another file. The GPU runner also streams log lines to Modal and saves them under `/work/logs`.

## Collect shape scenes and Stroop residuals

Use one writer per output directory and wait for writers to finish before spawning any readers of their outputs. First collect layer 6 of the shape-scene run, then collect Stroop, generic C4 and the matched shape residuals.

```sh
python -m experiments.stroop.modal_submit spawn run_stage --stage shape --env \
  SHAPE_DATA=data/visual_binding/seed20261115_g200 \
  SHAPE_COLLECTION=runs/sae_analysis/qwen2vl7b_seed20261115_g200/collection
```

```sh
python -m experiments.stroop.modal_submit spawn run_stage --stage collect --env \
  OUT=runs/q2_stroop/sae_collect_m1 PER_WORD_FONT=10 GENERIC_LAYERS=21,24 \
  C4_TEXT=data/generic_text/c4_validation_00000.txt \
  SHAPE_DATA=data/visual_binding/seed20261115_g200 \
  SHAPE_COLLECTION=runs/sae_analysis/qwen2vl7b_seed20261115_g200/collection
```

On Burst, layer 21 came from the Q1 run in `runs/q1_v2/generic`. Modal collects layers 21 and 24 together in one `collect_generic_text` run with the same C4 text file, seed 20261130, 256-token chunks and 400,000-token cap. The Modal layer 21 file is a regenerated input with those settings. A byte-for-byte copy would require transferring the original Q1 output.

Collection identity hashes every `experiments/stroop/*.py` file. Adding `modal_app.py` and `modal_submit.py` changes that identity and is compatible with a fresh start because no Modal collection exists yet. After the first collection starts, any edit to those Python files, including either Modal module, breaks resume and requires a new collection directory.

## Calibrate splice recovery on phase 2 SAEs

```sh
python -m experiments.stroop.modal_submit spawn run_stage --stage splice --env \
  SAE_ROOT=runs/q2_stroop/sae_phase2 OUT=runs/q2_stroop/splice_phase2
```

## Run the width pilots

The loop submits six calls, one for each SAE and width. Each writes a separate seed directory within its width root. Wait for both training calls at a width before starting splice or summary there.

```sh
for width in 4096 16384 28672; do
  for sae in a12 c24; do
    python -m experiments.stroop.modal_submit spawn run_stage --stage train --env \
      "SAE=$sae" "WIDTH=$width" SEEDS=0 SUMMARY=0 "SAE_ROOT=runs/q2_stroop/pilot_w$width" \
      LR_WARMUP=300 LR_DECAY_FRAC=0.3 BALANCE=1 EVAL_EVERY=500 PER_WORD_FONT=10 \
      COLLECT=runs/q2_stroop/sae_collect_m1 GENERIC_L21=runs/q2_stroop/generic/layer_21.npy
  done
done
```

```sh
for width in 4096 16384 28672; do
  python -m experiments.stroop.modal_submit spawn run_stage --stage splice --env \
    "SAE_ROOT=runs/q2_stroop/pilot_w$width" NAMES=a12,c24 SEEDS=0
done
```

Wait for the splice calls before submitting summaries that read their results.

```sh
for width in 4096 16384 28672; do
  python -m experiments.stroop.modal_submit spawn run_stage --stage summary --env \
    "SAE_ROOT=runs/q2_stroop/pilot_w$width" COLLECT=runs/q2_stroop/sae_collect_m1 \
    "SPLICE=runs/q2_stroop/pilot_w$width/splice/splice_summary.json"
done
```

## Run main training and summary

Set `A12_WIDTH` and `C24_WIDTH` to the widths selected from the pilot results. The commands use the script's default width of 4096 for a6 and c21. Run one call per SAE and seed with `CONCURRENT=1` and `SUMMARY=0`. Separate containers avoid the host-RAM failures seen on Burst. Each call writes only its own seed output and log. The script's `flock` cannot serialize summaries across containers, so submit the summary as its own stage after all training calls succeed.

```sh
for sae in a6 a12 c21 c24; do
  case "$sae" in
    a12) width=${A12_WIDTH:?Set A12_WIDTH from the pilots} ;;
    c24) width=${C24_WIDTH:?Set C24_WIDTH from the pilots} ;;
    *) width=4096 ;;
  esac
  for seed in 0 1 2; do
    python -m experiments.stroop.modal_submit spawn run_stage --stage train --env \
      "SAE=$sae" "SEEDS=$seed" "WIDTH=$width" CONCURRENT=1 SUMMARY=0 \
      SAE_ROOT=runs/q2_stroop/sae_phase2b LR_WARMUP=300 LR_DECAY_FRAC=0.3 BALANCE=1 \
      EVAL_EVERY=500 PER_WORD_FONT=10 COLLECT=runs/q2_stroop/sae_collect_m1 \
      GENERIC_L21=runs/q2_stroop/generic/layer_21.npy
  done
done
```

```sh
python -m experiments.stroop.modal_submit spawn run_stage --stage summary --env \
  SAE_ROOT=runs/q2_stroop/sae_phase2b COLLECT=runs/q2_stroop/sae_collect_m1
```
