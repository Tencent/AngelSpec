"""Compare greedy tokens with and without DFly2.1 and report draft acceptance."""

import argparse
import json
import os
from pathlib import Path

PROMPTS = (
    "中国的首都是哪里？请只回答城市名。",
    "Write a Python function that returns the square of an integer.",
    "Continue the sequence with the next six integers: 1, 1, 2, 3, 5, 8, 13.",
    "请用一句话解释光合作用。",
)


def counters(llm):
    values = {"num_drafts": 0, "num_draft_tokens": 0, "num_accepted_tokens": 0}
    for metric in llm.get_metrics():
        name = metric.name.removeprefix("vllm:spec_decode_").removesuffix("_total")
        if name in values:
            values[name] += metric.value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "dfly"])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Reuse another run's baseline.json")
    parser.add_argument("--tp", default=8, type=int)
    parser.add_argument("--max-tokens", default=32, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = args.reference or args.out / "baseline.json"
    reference = None
    spec = None
    if args.mode == "dfly":
        reference = json.loads(baseline.read_text())
        config = json.loads((args.model / "config.json").read_text())
        if config.get("dfly_block_size") != 8 or config.get("dfly_mtp_fusion") != "fuse012":
            parser.error("expected a Hy4.1 DFly2.1 checkpoint with serving block size 8")
        spec = {"method": "dfly", "num_speculative_tokens": 7}

    os.environ["VLLM_PLUGINS"] = ""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=args.tp,
        enable_expert_parallel=True,
        dtype="bfloat16",
        attention_backend="FLASHMLA_SPARSE",
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        gpu_memory_utilization=0.85,
        speculative_config=spec,
        disable_log_stats=False,
        seed=0,
    )
    before = counters(llm)
    answers = llm.chat(
        [[{"role": "user", "content": text}] for text in PROMPTS],
        sampling_params=SamplingParams(temperature=0, max_tokens=args.max_tokens),
        chat_template_kwargs={"reasoning_effort": "no_think"},
        use_tqdm=False,
    )
    metrics = {k: v - before[k] for k, v in counters(llm).items()}
    samples = [
        {"prompt": list(out.prompt_token_ids), "generated": list(out.outputs[0].token_ids)}
        for out in answers
    ]
    if len(samples) != len(PROMPTS) or not all(s["generated"] for s in samples):
        raise RuntimeError("Missing or empty generation")
    result = {"samples": samples, "metrics": metrics}
    if reference is not None:
        n = metrics["num_draft_tokens"]
        accepted = metrics["num_accepted_tokens"]
        if metrics["num_drafts"] <= 0 or n <= 0 or not 0 <= accepted <= n:
            raise RuntimeError(f"No valid DFly decoding counters: {metrics}")
        result["acceptance"] = accepted / n
        result["exact_match"] = samples == reference["samples"]
    (args.out / f"{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "samples"})
    if result.get("exact_match") is False:
        raise SystemExit("Greedy token mismatch; compare baseline.json and dfly.json")


if __name__ == "__main__":
    main()
