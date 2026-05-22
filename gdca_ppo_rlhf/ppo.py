from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor


KLPenaltyMode = Literal["reward", "explicit", "none"]
KLEstimator = Literal["sample", "schulman"]
GateRegularization = Literal["cap", "square"]


@dataclass
class PPOConfig:
    beta: float = 0.05
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gate_coef: float = 0.1
    gate_lambda_max: float = 0.1
    gate_regularization: GateRegularization = "cap"
    kl_mode: KLPenaltyMode = "reward"
    kl_estimator: KLEstimator = "schulman"
    max_grad_norm: float = 1.0
    normalize_advantages: bool = True


@dataclass
class RolloutBatch:
    input_ids: Tensor
    attention_mask: Tensor
    prompt_lengths: Tensor
    response_lengths: Tensor
    old_logprobs: Tensor
    ref_logprobs: Tensor
    rewards: Tensor
    advantages: Tensor
    returns: Tensor
    mask: Tensor
    prompts: list[str]
    responses: list[str]
    rm_rewards: Tensor


def masked_mean(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mask_f = mask.to(dtype=values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp_min(eps)


def gather_response_stats(
    logits: Tensor,
    values: Tensor,
    input_ids: Tensor,
    prompt_lengths: Tensor,
    response_lengths: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:

    batch_size = input_ids.shape[0]
    max_response_len = int(response_lengths.max().item())
    device = input_ids.device

    selected_logprobs = logits.new_zeros((batch_size, max_response_len))
    selected_values = values.new_zeros((batch_size, max_response_len))
    entropies = logits.new_zeros((batch_size, max_response_len))
    mask = torch.zeros((batch_size, max_response_len), dtype=torch.bool, device=device)

    for row in range(batch_size):
        prompt_len = int(prompt_lengths[row].item())
        response_len = int(response_lengths[row].item())
        if prompt_len < 1:
            raise ValueError("Each prompt must contain at least one token.")
        if response_len < 1:
            continue

        pred_pos = torch.arange(prompt_len - 1, prompt_len + response_len - 1, device=device)
        target_pos = pred_pos + 1
        row_logprobs = F.log_softmax(logits[row, pred_pos, :], dim=-1)
        target_ids = input_ids[row, target_pos]
        selected_logprobs[row, :response_len] = row_logprobs.gather(-1, target_ids[:, None]).squeeze(-1)
        selected_values[row, :response_len] = values[row, pred_pos]
        probs = row_logprobs.exp()
        entropies[row, :response_len] = -(probs * row_logprobs).sum(dim=-1)
        mask[row, :response_len] = True

    return selected_logprobs, selected_values, entropies, mask


def gather_response_logprobs(
    logits: Tensor,
    input_ids: Tensor,
    prompt_lengths: Tensor,
    response_lengths: Tensor,
) -> tuple[Tensor, Tensor]:
    dummy_values = logits.new_zeros(logits.shape[:2])
    logprobs, _, _, mask = gather_response_stats(
        logits=logits,
        values=dummy_values,
        input_ids=input_ids,
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
    )
    return logprobs, mask


def build_kl_penalized_rewards(
    rm_rewards: Tensor,
    logprobs: Tensor,
    ref_logprobs: Tensor,
    response_lengths: Tensor,
    beta: float,
    mask: Tensor,
) -> Tensor:
    rewards = -beta * (logprobs - ref_logprobs)
    rewards = rewards * mask.to(rewards.dtype)
    for row in range(rewards.shape[0]):
        response_len = int(response_lengths[row].item())
        if response_len > 0:
            rewards[row, response_len - 1] = rewards[row, response_len - 1] + rm_rewards[row]
    return rewards


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    mask: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(rewards.shape[0], dtype=rewards.dtype, device=rewards.device)

    for t in reversed(range(rewards.shape[1])):
        valid = mask[:, t].to(rewards.dtype)
        if t + 1 < rewards.shape[1]:
            next_valid = mask[:, t + 1].to(rewards.dtype)
            next_value = values[:, t + 1] * next_valid
        else:
            next_valid = torch.zeros_like(valid)
            next_value = torch.zeros_like(valid)

        delta = rewards[:, t] + gamma * next_value - values[:, t]
        last_advantage = delta + gamma * gae_lambda * next_valid * last_advantage
        last_advantage = last_advantage * valid
        advantages[:, t] = last_advantage

    returns = advantages + values
    return advantages, returns


def normalize_masked(values: Tensor, mask: Tensor, eps: float = 1e-8) -> Tensor:
    mean = masked_mean(values, mask)
    variance = masked_mean((values - mean).square(), mask)
    return torch.where(mask, (values - mean) / torch.sqrt(variance + eps), torch.zeros_like(values))


def ppo_losses(
    logprobs: Tensor,
    old_logprobs: Tensor,
    ref_logprobs: Tensor,
    values: Tensor,
    returns: Tensor,
    advantages: Tensor,
    entropy: Tensor,
    mask: Tensor,
    config: PPOConfig,
) -> dict[str, Tensor]:
    ratio = torch.exp(logprobs - old_logprobs)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - config.clip_range, 1.0 + config.clip_range) * advantages
    policy_loss = -masked_mean(torch.minimum(unclipped, clipped), mask)

    value_loss = masked_mean((values - returns).square(), mask)
    entropy_mean = masked_mean(entropy, mask)

    if config.kl_estimator == "schulman":
        ref_to_policy = torch.exp(ref_logprobs - logprobs)
        kl_loss = masked_mean(ref_to_policy - torch.log(ref_to_policy.clamp_min(1e-8)) - 1.0, mask)
    elif config.kl_estimator == "sample":
        kl_loss = masked_mean(logprobs - ref_logprobs, mask)

    approx_kl = masked_mean(old_logprobs - logprobs, mask)
    clip_fraction = masked_mean((torch.abs(ratio - 1.0) > config.clip_range).to(logprobs.dtype), mask)

    return {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
        "kl_loss": kl_loss,
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }
