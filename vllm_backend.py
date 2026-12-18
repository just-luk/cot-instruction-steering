"""vLLM execution primitives for comparison experiments."""
from __future__ import annotations

import nnsight
import torch


def _prompts(inputs):
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    if ids.ndim != 2 or mask.shape != ids.shape:
        raise ValueError("Expected equally shaped two-dimensional input IDs and attention mask")
    prompts = []
    for row, row_mask in zip(ids, mask):
        tokens = row[row_mask.bool()].tolist()
        if not tokens:
            raise ValueError("Cannot run an empty prompt")
        prompts.append({"prompt_token_ids": tokens})
    return prompts


def answer_logits(model, inputs, letter_ids, remote=False):
    """Score each unpadded prompt, preserving the original row order."""
    prompts = _prompts(inputs)
    with model.trace(temperature=0.0, max_tokens=1) as tracer:
        scores = nnsight.save([None] * len(prompts))
        for i, prompt in enumerate(prompts):
            with tracer.invoke(prompt):
                scores[i] = model.logits[0, letter_ids].detach().float().cpu()
    if any(score is None for score in scores):
        raise RuntimeError("vLLM did not return every requested answer score")
    return torch.stack(scores)


def _collect_states(model, sequences, starts, layers, gemma):
    with model.trace(temperature=0.0, max_tokens=1) as tracer:
        states = nnsight.save([None] * len(sequences))
        norms = nnsight.save([None] * len(sequences))
        for i, sequence in enumerate(sequences):
            with tracer.invoke({"prompt_token_ids": sequence}):
                row_states, row_norms = [], []
                for layer in layers:
                    block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                    hidden, residual = block.output
                    stream = (hidden + residual)[starts[i]:].detach().float()
                    row_states.append(stream.mean(0).cpu())
                    row_norms.append(stream.norm(dim=-1).mean().cpu())
                states[i] = torch.stack(row_states)
                norms[i] = torch.stack(row_norms)
    if any(value is None for value in states) or any(value is None for value in norms):
        raise RuntimeError("vLLM did not return every requested activation")
    return states, norms


def collect_ab_vectors(model, with_instruction, without_instruction, instructed_thinking,
                       baseline_thinking, layers, gemma=False, remote=False, include_target=False):
    sequences = [with_instruction, without_instruction,
                 with_instruction + instructed_thinking, without_instruction + baseline_thinking]
    starts = [len(with_instruction) - 1, len(without_instruction) - 1,
              len(with_instruction), len(without_instruction)]
    if any(start < 0 or start >= len(sequence) for start, sequence in zip(starts, sequences)):
        raise ValueError("Vector extraction requires nonempty prompt and thinking tokens")
    states, norms = _collect_states(model, sequences, starts, layers, gemma)
    values = (states[0] - states[1], states[2] - states[3], norms[3])
    return (*values, states[2]) if include_target else values


def collect_prompt_contrast(model, instructed, baseline, layers, gemma=False, remote=False):
    first = [item["prompt_token_ids"] for item in _prompts(instructed)]
    second = [item["prompt_token_ids"] for item in _prompts(baseline)]
    if not first or len(first) != len(second):
        raise ValueError("Prompt contrasts require equally sized nonempty batches")
    sequences = first + second
    states, _ = _collect_states(model, sequences, [len(row) - 1 for row in sequences], layers, gemma)
    return torch.stack(states[:len(first)]).mean(0) - torch.stack(states[len(first):]).mean(0)


def generate_ids(model, inputs, vec, layer, prompt, win, seed, generation_kwargs, remote=False,
                 gemma=False, steering="add", strength=1.0, adaptive=None):
    """Generate a batch with a shared steering vector."""
    if steering not in ("add", "adaptive", "erase"):
        raise ValueError(f"Unknown steering method: {steering}")
    if vec is not None and vec.ndim == 2:
        if vec.shape[0] != inputs["input_ids"].shape[0]:
            raise ValueError("Expected one steering vector per input")
        rows = [generate_ids(model, {key: value[i:i + 1] for key, value in inputs.items()},
                             vec[i], layer, prompt, win, seed + i, generation_kwargs,
                             gemma=gemma, steering=steering, strength=strength, adaptive=adaptive)
                for i in range(len(vec))]
        width = max(row.shape[1] for row in rows)
        pad = generation_kwargs["pad_token_id"]
        return torch.cat([torch.nn.functional.pad(row, (0, width - row.shape[1]), value=pad) for row in rows])
    if vec is not None and vec.ndim != 1:
        raise ValueError("Expected a one-dimensional steering vector")
    if steering == "adaptive":
        if vec is None or adaptive is None:
            raise ValueError("Adaptive steering requires a vector and feedback settings")
        if (adaptive["direction"].ndim != 1 or adaptive["direction"].shape != vec.shape or
                not torch.isfinite(adaptive["direction"]).all() or
                not torch.isfinite(torch.tensor(adaptive["target"])) or
                not torch.isfinite(torch.tensor(adaptive["width"])) or adaptive["width"] <= 0):
            raise ValueError("Invalid adaptive steering feedback settings")
    prompts = _prompts(inputs)
    options = dict(generation_kwargs)
    max_tokens = options.pop("max_new_tokens")
    if not options.pop("do_sample"):
        options["temperature"] = 0.0
    stops = options.pop("eos_token_id")
    pad_id = options.pop("pad_token_id")
    if "streamer" in options:
        raise ValueError("vLLM does not support the Transformers token streamer")
    options.update(max_tokens=max_tokens, stop_token_ids=stops, seed=seed)

    edit = None
    if vec is not None:
        block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
        with model.edit() as (tracer, edit):
            for step in tracer.all():
                output = block.output
                hidden, residual = output
                delta = vec.to(device=hidden.device, dtype=hidden.dtype)
                if step == 0:
                    if prompt:
                        target = hidden
                        residual_target = residual
                    elif win[0] == 0 < win[1]:
                        target = hidden[-1:]
                        residual_target = residual[-1:]
                    else:
                        target = None
                elif win[0] <= step < win[1]:
                    target = hidden
                    residual_target = residual
                else:
                    target = None
                if target is not None:
                    if steering == "add":
                        target[:] += delta
                    elif steering == "adaptive":
                        direction = adaptive["direction"].to(device=hidden.device, dtype=torch.float32)
                        projection = ((target.float() + residual_target.float()) * direction).sum(-1, keepdim=True)
                        gate = ((adaptive["target"] - projection) / adaptive["width"]).clamp(0, 1)
                        target[:] += delta * gate.to(dtype=hidden.dtype)
                    else:
                        stream = target + residual_target
                        target[:] -= strength * (stream * delta).sum(-1, keepdim=True) * delta
    try:
        results = model.generate(prompts, **options)
    finally:
        if edit is not None:
            edit.clear()
    if len(results) != len(prompts):
        raise RuntimeError("vLLM did not return every requested generation")
    tokens = [list(result.outputs[0].token_ids) for result in results]
    width = max(map(len, tokens))
    generated = torch.tensor([row + [pad_id] * (width - len(row)) for row in tokens], dtype=torch.long)
    return torch.cat((inputs["input_ids"], generated), dim=1)


def generate_ids_grouped(model, jobs, layer, prompt, win, generation_kwargs, remote=False, **options):
    return [generate_ids(model, inputs, vec, layer, prompt, win, seed, generation_kwargs, **options)
            for inputs, vec, seed in jobs]


def answer_logits_grouped(model, batches, letter_ids, remote=False):
    return [answer_logits(model, batch, letter_ids) for batch in batches]


def collect_ab_vectors_grouped(model, questions, layers, gemma=False, remote=False):
    return [collect_ab_vectors(model, *question, layers, gemma=gemma, include_target=True)
            for question in questions]


def collect_prompt_contrasts_grouped(model, instructed_batches, baseline, layers, gemma=False, remote=False):
    return [collect_prompt_contrast(model, instructed, baseline, layers, gemma=gemma)
            for instructed in instructed_batches]
