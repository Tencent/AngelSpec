# Hy4.1 flash DFly2.1

Use the [BF16 checkpoint](https://huggingface.co/tencent/Hy4.1-flash), **not INT4**.
The [recipe](../../configs/vllm_hy_v4_1_flash_dfly21.yaml) trains a new drafter
with attention initialized from the target. It does not resume the embedded drafter.
All seven slots predict tokens, starting at the anchor. Serving adds a verification
token for a block size of eight.

## Install on both nodes

Run from the repository root on both nodes (Linux x86-64, CUDA 13).
The pinned environment includes the CUDA 12 runtime for extensions linked to `libcudart.so.12`.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r examples/hy-v4-1-flash-dfly21/requirements-cu13.txt -e '.[vllm,tilelang]'
uv pip check
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Start a [Ray cluster](../../docs/advanced_features/multi_node.md) in this environment:
one node for TP8 inference, one for eight FSDP ranks. Both nodes must see the same
model and run directories. Leave `VLLM_PLUGINS` unset or include `angelspec_eagle3`.

## Check the target and train

```bash
export HY41_FLASH_TARGET_MODEL=/shared/models/Hy4.1-flash
export ANGELSPEC_RUN_DIR=/shared/runs/hy41-smoke
export RAY_ADDRESS=auto
python -m pytest -q -rs tests/test_hy41_flash_dfly21.py tests/test_vllm_pp_hidden_states.py
./examples/hy-v4-1-flash-dfly21/run.sh
```

Check that the three `test_released_*` tests ran. By default, training uses
`examples/data/sample_conversations.jsonl` for two steps. For your own JSONL,
set `HY41_FLASH_TRAIN_DATA` to a shared file with a `conversations` field.
Use a fresh directory for a longer run:

```bash
export ANGELSPEC_RUN_DIR=/shared/runs/hy41-20
./examples/hy-v4-1-flash-dfly21/run.sh training.num_train_steps=20
```

## Optional: verify hidden-state capture

On one idle 8-GPU node, probe the five iHC pre-gates and the final activation
before RMSNorm (index 42, included automatically). No Mooncake server is needed.

```bash
(
  set -e
  for mode in native capture compare; do
    python scripts/hy_v4_flash_capture_parity.py "$mode" \
      --model "$HY41_FLASH_TARGET_MODEL" --out "$ANGELSPEC_RUN_DIR/parity-text" \
      --probe-layer 25 29 33 37 41
  done
)
```

Repeat with `--image /path/to/image.png` and a different output directory for
the image case. `PARITY_OK` requires matching input tokens, finite captures,
relative error below 1% at **each** probed layer and mean absolute log-probability
error below 0.05. Native-versus-capture comparisons cover the dense prefix;
the final pre-norm reconstruction checks the entire prompt.

## Export and serve

Use a new output directory. The exporter replaces the built-in drafter and
links unchanged target shards, so keep the source checkpoint in place.

```bash
export SERVED="$ANGELSPEC_RUN_DIR/served"
python tools/export_dfly_to_target.py --target "$HY41_FLASH_TARGET_MODEL" \
  --draft "$ANGELSPEC_RUN_DIR/dfly21/hf_final" --out "$SERVED" --bf16 --block-size 8
```

Run each mode in a separate process on the same eight GPUs. The script disables
plugins, compares greedy token IDs and reports accepted and drafted token counts.
Greedy outputs can match even with zero accepted tokens. This checks integration,
not draft quality or throughput.

```bash
python scripts/hy_v4_flash_dfly_verify.py baseline --model "$HY41_FLASH_TARGET_MODEL" \
  --out "$ANGELSPEC_RUN_DIR/verify"
python scripts/hy_v4_flash_dfly_verify.py dfly --model "$SERVED" \
  --out "$ANGELSPEC_RUN_DIR/verify"
```

```bash
VLLM_PLUGINS='' vllm serve "$SERVED" --tensor-parallel-size 8 \
  --enable-expert-parallel --attention-backend FLASHMLA_SPARSE \
  --max-model-len 4096 --enforce-eager \
  --speculative-config '{"method":"dfly","num_speculative_tokens":7}'
```
