# Deploy the Hy4-flash DFly2 MoE drafter with vLLM

This plugin serves [AngelSlim/Hy4-flash-DFly2-B6](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)
with [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) and proposes five tokens per step.

## Why use this plugin?

The vLLM version below supports the Hy4-flash target, but its built-in `dfly` method expects
dense draft layers stored in the target checkpoint. DFly2-B6 instead ships as a separate
checkpoint with three mixture-of-experts (MoE) layers and uses an additional attention-based
correction within each draft block. The plugin registers `hy4_dfly2` to load those layers and
apply that correction without converting the weights or modifying vLLM.

## Install

Use an environment with vLLM built from
[`main` at `b562dec`](https://github.com/vllm-project/vllm/commit/b562deca652a00a41e5066dd986ac2e5dec30a9e).
From the AngelSpec repository root, install the plugin in that same environment:

```bash
python -m pip install ./tools/patches/vllm/hy4_dfly2_plugin
```

## Serve and send a request

Start the server with tensor parallelism (TP8):

```bash
vllm serve tencent/Hy4-flash \
    --served-model-name hy4-flash \
    --tensor-parallel-size 8 \
    --max-model-len 32768 \
    --attention-backend FLASHMLA_SPARSE \
    --safetensors-load-strategy prefetch \
    --speculative-config '{"method":"hy4_dfly2","model":"AngelSlim/Hy4-flash-DFly2-B6"}'
```

To use downloaded weights, replace `tencent/Hy4-flash` with the local target directory
and the `model` value inside `--speculative-config` with the local drafter directory.
Once the server is ready, send a request from another terminal:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"hy4-flash","messages":[{"role":"user","content":"Hello!"}],"temperature":0,"max_tokens":64}'
```
