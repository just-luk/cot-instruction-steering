"""nnsight execution for the Qwen3 steering experiment."""
from __future__ import annotations

import torch
import nnsight


def collect_vectors(model, with_instruction, without_instruction, instructed_thinking,
                    baseline_thinking, lowercase_thinking, layers, remote: bool | str = True):
    """Collect per-question vector contributions in one NDIF session."""
    with model.session(remote=remote):
        with model.trace(with_instruction, logits_to_keep=1):
            instructed_prompt = []
            for layer in layers:
                instructed_prompt.append(model.model.layers[layer].output[0, -1].detach().float())
            instructed_prompt = torch.stack(instructed_prompt)
        with model.trace(without_instruction, logits_to_keep=1):
            baseline_prompt = []
            for layer in layers:
                baseline_prompt.append(model.model.layers[layer].output[0, -1].detach().float())
            baseline_prompt = torch.stack(baseline_prompt)
        with model.trace(with_instruction + instructed_thinking, logits_to_keep=1):
            instructed_states = []
            for layer in layers:
                hidden = model.model.layers[layer].output[0, len(with_instruction):].detach().float()
                instructed_states.append(hidden.mean(0))
            instructed_states = torch.stack(instructed_states)
        with model.trace(without_instruction + baseline_thinking, logits_to_keep=1):
            baseline_states = []
            norms = []
            for layer in layers:
                hidden = model.model.layers[layer].output[0, len(without_instruction):].detach().float()
                baseline_states.append(hidden.mean(0))
                norms.append(hidden.norm(dim=-1).mean())
            baseline_states = torch.stack(baseline_states)
            norms = torch.stack(norms)
        with model.trace(without_instruction + lowercase_thinking, logits_to_keep=1):
            lowercase_states = []
            for layer in layers:
                hidden = model.model.layers[layer].output[0, len(without_instruction):].detach().float()
                lowercase_states.append(hidden.mean(0))
            lowercase_states = torch.stack(lowercase_states)
        a = (instructed_prompt - baseline_prompt).detach().cpu().save()
        b = (instructed_states - baseline_states).detach().cpu().save()
        c = (lowercase_states - baseline_states).detach().cpu().save()
        norm = norms.detach().cpu().save()
    return a, b, c, norm


def generate_ids(model, inputs, vec, layer, prompt, win, seed, generation_kwargs, remote: bool | str = True,
                 gemma=False, steering="add", strength=1.0, adaptive=None):
    """Generate with steering on the prefill and selected decoding steps."""
    if steering not in ("add", "adaptive", "erase"):
        raise ValueError(f"Unknown steering method: {steering}")
    if steering == "adaptive":
        if vec is None or adaptive is None:
            raise ValueError("Adaptive steering requires a vector and feedback settings")
        if (adaptive["direction"].ndim != 1 or adaptive["direction"].shape[0] != vec.shape[-1] or
                not torch.isfinite(adaptive["direction"]).all() or
                not torch.isfinite(torch.tensor(adaptive["target"])) or
                not torch.isfinite(torch.tensor(adaptive["width"])) or adaptive["width"] <= 0):
            raise ValueError("Invalid adaptive steering feedback settings")
    with model.generate(**generation_kwargs, remote=remote) as tracer:
        with tracer.invoke(inputs):
            torch.manual_seed(seed)
            if vec is not None:
                for step in tracer.all():
                    block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                    hidden = block.output
                    delta = vec.to(device=hidden.device, dtype=hidden.dtype)
                    if delta.ndim == 2:
                        delta = delta[:, None, :]
                    if step == 0:
                        if prompt:
                            target = hidden
                        elif win[0] == 0 < win[1]:
                            target = hidden[:, -1:, :]
                        else:
                            target = None
                    elif win[0] <= step < win[1]:
                        target = hidden
                    else:
                        target = None
                    if target is not None:
                        if steering == "add":
                            target[:] += delta
                        elif steering == "adaptive":
                            direction = adaptive["direction"].to(device=hidden.device, dtype=torch.float32)
                            projection = (target.float() * direction).sum(dim=-1, keepdim=True)
                            gate = ((adaptive["target"] - projection) / adaptive["width"]).clamp(0, 1)
                            target[:] += delta * gate.to(dtype=hidden.dtype)
                        elif steering == "erase":
                            target[:] -= strength * (target * delta).sum(dim=-1, keepdim=True) * delta
        with tracer.invoke():
            generated = tracer.result.cpu().save()
    return generated


def collect_ab_vectors(model, with_instruction, without_instruction, instructed_thinking,
                       baseline_thinking, layers, gemma=False, remote: bool | str = True,
                       include_target=False):
    """Collect instruction and in-reasoning contrasts for one paired question."""
    with model.session(remote=remote):
        with model.trace(with_instruction, logits_to_keep=1):
            instructed_prompt = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                instructed_prompt.append(block.output[0, -1].detach().float().cpu())
            instructed_prompt = torch.stack(instructed_prompt)
        with model.trace(without_instruction, logits_to_keep=1):
            baseline_prompt = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                baseline_prompt.append(block.output[0, -1].detach().float().cpu())
            baseline_prompt = torch.stack(baseline_prompt)
        with model.trace(with_instruction + instructed_thinking, logits_to_keep=1):
            instructed_states = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                instructed_states.append(block.output[0, len(with_instruction):].detach().float().mean(0).cpu())
            instructed_states = torch.stack(instructed_states)
        with model.trace(without_instruction + baseline_thinking, logits_to_keep=1):
            baseline_states = []
            norms = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                hidden = block.output[0, len(without_instruction):].detach().float()
                baseline_states.append(hidden.mean(0).cpu())
                norms.append(hidden.norm(dim=-1).mean().cpu())
            baseline_states = torch.stack(baseline_states)
            norms = torch.stack(norms)
        a = (instructed_prompt - baseline_prompt).detach().cpu().save()
        b = (instructed_states - baseline_states).detach().cpu().save()
        norm = norms.detach().cpu().save()
        target = instructed_states.detach().cpu().save()
    if include_target:
        return a, b, norm, target
    return a, b, norm


def collect_prompt_contrast(model, instructed, baseline, layers, gemma=False, remote: bool | str = True):
    """Average prompt-end contrasts over the same donor questions."""
    with model.session(remote=remote):
        with model.trace(instructed, logits_to_keep=1):
            instructed_states = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                instructed_states.append(block.output[:, -1].detach().float().mean(0).cpu())
            instructed_states = torch.stack(instructed_states)
        with model.trace(baseline, logits_to_keep=1):
            baseline_states = []
            for layer in layers:
                block = model.model.language_model.layers[layer] if gemma else model.model.layers[layer]
                baseline_states.append(block.output[:, -1].detach().float().mean(0).cpu())
            baseline_states = torch.stack(baseline_states)
        difference = (instructed_states - baseline_states).detach().cpu().save()
    return difference


def answer_logits(model, inputs, letter_ids, remote: bool | str = True):
    """Download only the logits needed for forced-choice answer scoring."""
    with model.trace(inputs, logits_to_keep=1, remote=remote):
        logits = model.output.logits[:, -1, letter_ids].float().detach().cpu().save()
    return logits


def generate_ids_grouped(model, jobs, layer, prompt, win, generation_kwargs, remote: bool | str = True,
                         gemma=False, steering="add", strength=1.0, adaptive=None):
    """Run independent generation batches in one session, preserving each batch's seed."""
    with model.session(remote=remote):
        outputs = nnsight.save([])
        for inputs, vec, seed in jobs:
            output = generate_ids(model, inputs, vec, layer, prompt, win, seed, generation_kwargs,
                                  remote=False, gemma=gemma, steering=steering, strength=strength,
                                  adaptive=adaptive)
            outputs.append(output)
    return outputs


def answer_logits_grouped(model, batches, letter_ids, remote: bool | str = True):
    """Score independent batches in one session."""
    with model.session(remote=remote):
        outputs = nnsight.save([])
        for inputs in batches:
            output = answer_logits(model, inputs, letter_ids, remote=False)
            outputs.append(output)
    return outputs


def collect_ab_vectors_grouped(model, questions, layers, gemma=False, remote: bool | str = True):
    """Collect independent vector contributions in one session."""
    with model.session(remote=remote):
        outputs = nnsight.save([])
        for instructed_prompt, baseline_prompt, instructed_thinking, baseline_thinking in questions:
            output = collect_ab_vectors(model, instructed_prompt, baseline_prompt, instructed_thinking,
                                        baseline_thinking, layers, gemma=gemma, remote=False, include_target=True)
            outputs.append(output)
    return outputs


def collect_prompt_contrasts_grouped(model, instructed_batches, baseline, layers, gemma=False,
                                     remote: bool | str = True):
    """Collect independent keyword contrasts in one session."""
    with model.session(remote=remote):
        outputs = nnsight.save([])
        for instructed in instructed_batches:
            output = collect_prompt_contrast(model, instructed, baseline, layers, gemma=gemma, remote=False)
            outputs.append(output)
    return outputs
