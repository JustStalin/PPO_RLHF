from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

from .modeling import GDCAPPOActorCritic
from .ppo import (
    PPOConfig,
    RolloutBatch,
    build_kl_penalized_rewards,
    compute_gae,
    gather_response_logprobs,
    gather_response_stats,
    normalize_masked,
    ppo_losses,
)


RewardCallable = Callable[[Sequence[str], Sequence[str], torch.device | str | None], Tensor]


class SimpleGDCAPPOTrainer:

    def __init__(
        self,
        model: GDCAPPOActorCritic,
        tokenizer: PreTrainedTokenizerBase,
        reward_model: RewardCallable,
        config: Optional[PPOConfig] = None,
        reference_model: Optional[PreTrainedModel] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.config = config if config is not None else PPOConfig()
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.reference_model = reference_model if reference_model is not None else self._load_reference_from_policy()
        self.reference_model.to(self.device)
        self.reference_model.eval()
        for parameter in self.reference_model.parameters():
            parameter.requires_grad_(False)

        self.optimizer = optimizer if optimizer is not None else torch.optim.AdamW(self.model.parameters(), lr=1e-5)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if getattr(self.model.policy.config, "pad_token_id", None) is None:
            self.model.policy.config.pad_token_id = self.tokenizer.pad_token_id

    def generate_rollout(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        **generate_kwargs: Any,
    ) -> RolloutBatch:
        self.model.eval()
        sequences: list[Tensor] = []
        prompt_lengths: list[int] = []
        response_lengths: list[int] = []
        responses: list[str] = []

        with torch.no_grad():
            for prompt in prompts:
                encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.device)
                prompt_len = int(encoded["input_ids"].shape[1])
                generated = self.model.policy.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    **generate_kwargs,
                )[0]
                response_ids = generated[prompt_len:]
                if response_ids.numel() == 0:
                    response_ids = torch.tensor([self.tokenizer.eos_token_id], dtype=generated.dtype, device=self.device)
                    generated = torch.cat([generated, response_ids], dim=0)

                sequences.append(generated)
                prompt_lengths.append(prompt_len)
                response_lengths.append(int(response_ids.numel()))
                responses.append(self.tokenizer.decode(response_ids, skip_special_tokens=True))

        input_ids, attention_mask = self._pad_sequences(sequences)
        prompt_lengths_t = torch.tensor(prompt_lengths, dtype=torch.long, device=self.device)
        response_lengths_t = torch.tensor(response_lengths, dtype=torch.long, device=self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            old_logprobs, rollout_values, _, mask = gather_response_stats(
                logits=outputs.logits,
                values=outputs.values,
                input_ids=input_ids,
                prompt_lengths=prompt_lengths_t,
                response_lengths=response_lengths_t,
            )
            ref_outputs = self.reference_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            ref_logprobs, _ = gather_response_logprobs(
                logits=ref_outputs.logits,
                input_ids=input_ids,
                prompt_lengths=prompt_lengths_t,
                response_lengths=response_lengths_t,
            )

            rm_rewards = self.reward_model(prompts, responses, self.device)
            if self.config.kl_mode == "reward":
                token_rewards = build_kl_penalized_rewards(
                    rm_rewards=rm_rewards,
                    logprobs=old_logprobs,
                    ref_logprobs=ref_logprobs,
                    response_lengths=response_lengths_t,
                    beta=self.config.beta,
                    mask=mask,
                )
            else:
                token_rewards = torch.zeros_like(old_logprobs)
                for row, response_len in enumerate(response_lengths):
                    token_rewards[row, response_len - 1] = rm_rewards[row]

            advantages, returns = compute_gae(
                rewards=token_rewards,
                values=rollout_values,
                mask=mask,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )
            if self.config.normalize_advantages:
                advantages = normalize_masked(advantages, mask)

        return RolloutBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_lengths=prompt_lengths_t,
            response_lengths=response_lengths_t,
            old_logprobs=old_logprobs.detach(),
            ref_logprobs=ref_logprobs.detach(),
            rewards=token_rewards.detach(),
            advantages=advantages.detach(),
            returns=returns.detach(),
            mask=mask,
            prompts=list(prompts),
            responses=responses,
            rm_rewards=rm_rewards.detach(),
        )

    def ppo_update(self, batch: RolloutBatch, epochs: int = 1) -> dict[str, float]:
        self.model.train()
        final_stats: dict[str, float] = {}

        for _ in range(epochs):
            outputs = self.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
            logprobs, values, entropy, mask = gather_response_stats(
                logits=outputs.logits,
                values=outputs.values,
                input_ids=batch.input_ids,
                prompt_lengths=batch.prompt_lengths,
                response_lengths=batch.response_lengths,
            )
            losses = ppo_losses(
                logprobs=logprobs,
                old_logprobs=batch.old_logprobs,
                ref_logprobs=batch.ref_logprobs,
                values=values,
                returns=batch.returns,
                advantages=batch.advantages,
                entropy=entropy,
                mask=mask,
                config=self.config,
            )
            gate_loss = self.model.gate_loss(
                mode=self.config.gate_regularization,
                lambda_max=self.config.gate_lambda_max,
            )
            total_loss = (
                losses["policy_loss"]
                + self.config.value_coef * losses["value_loss"]
                - self.config.entropy_coef * losses["entropy"]
                + self.config.gate_coef * gate_loss
            )
            if self.config.kl_mode == "explicit":
                total_loss = total_loss + self.config.beta * losses["kl_loss"]

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            grad_norm = clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            final_stats = {
                "loss/total": float(total_loss.detach().cpu()),
                "loss/policy": float(losses["policy_loss"].detach().cpu()),
                "loss/value": float(losses["value_loss"].detach().cpu()),
                "loss/kl": float(losses["kl_loss"].detach().cpu()),
                "loss/gate": float(gate_loss.detach().cpu()),
                "policy/entropy": float(losses["entropy"].detach().cpu()),
                "policy/approx_kl_old": float(losses["approx_kl"].detach().cpu()),
                "policy/clip_fraction": float(losses["clip_fraction"].detach().cpu()),
                "reward/rm_mean": float(batch.rm_rewards.mean().detach().cpu()),
                "reward/token_mean": float(batch.rewards[batch.mask].mean().detach().cpu()),
                "critic/gate_lambda": float(self.model.gate_lambda.detach().cpu()),
                "grad/norm": float(grad_norm.detach().cpu() if isinstance(grad_norm, Tensor) else grad_norm),
            }

        return final_stats

    def fit_step(self, prompts: Sequence[str], max_new_tokens: int = 32, ppo_epochs: int = 1, **generate_kwargs: Any) -> dict[str, float]:
        rollout = self.generate_rollout(prompts=prompts, max_new_tokens=max_new_tokens, **generate_kwargs)
        stats = self.ppo_update(rollout, epochs=ppo_epochs)
        stats["sample/response"] = rollout.responses[0] if rollout.responses else ""
        return stats

    def _load_reference_from_policy(self) -> PreTrainedModel:
        name_or_path = getattr(self.model.policy.config, "_name_or_path", None)
        return AutoModelForCausalLM.from_pretrained(name_or_path)

    def _pad_sequences(self, sequences: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
        max_len = max(int(sequence.numel()) for sequence in sequences)
        input_ids = torch.full(
            (len(sequences), max_len),
            fill_value=self.tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, sequence in enumerate(sequences):
            length = int(sequence.numel())
            input_ids[row, :length] = sequence
            attention_mask[row, :length] = 1
        return input_ids, attention_mask
