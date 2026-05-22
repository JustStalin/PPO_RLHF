from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, PreTrainedModel


@dataclass
class GDCAOutput:
    logits: Tensor
    values: Tensor
    hidden_states: Tensor


class CriticAdapter(nn.Module):

    def __init__(self, hidden_size: int, adapter_size: int, activation: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_size, adapter_size)
        self.activation = activation if activation is not None else nn.GELU()
        self.up = nn.Linear(adapter_size, hidden_size)

        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + self.up(self.activation(self.down(hidden)))


class GDCAPPOActorCritic(nn.Module):
    def __init__(
        self,
        policy_model: PreTrainedModel,
        adapter_size: int = 64,
        gate_init: float = -4.595,
    ) -> None:
        super().__init__()
        self.policy = policy_model
        hidden_size = self._infer_hidden_size(policy_model.config)
        self.critic_adapter = CriticAdapter(hidden_size=hidden_size, adapter_size=adapter_size)
        self.value_head = nn.Linear(hidden_size, 1)
        self.gate_alpha = nn.Parameter(torch.tensor(float(gate_init)))

        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        adapter_size: int = 64,
        gate_init: float = -4.595,
        **from_pretrained_kwargs: Any,
    ) -> "GDCAPPOActorCritic":
        policy = AutoModelForCausalLM.from_pretrained(model_name_or_path, **from_pretrained_kwargs)
        return cls(policy_model=policy, adapter_size=adapter_size, gate_init=gate_init)

    @property
    def gate_lambda(self) -> Tensor:
        return torch.sigmoid(self.gate_alpha)

    def gate_loss(self, mode: str = "cap", lambda_max: float = 0.1) -> Tensor:
        lam = self.gate_lambda
        if mode == "square":
            return lam.square()
        if mode == "cap":
            return torch.relu(lam - lambda_max).square()

    def forward(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None, **kwargs: Any) -> GDCAOutput:
        outputs = self.policy(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
        hidden = outputs.hidden_states[-1]
        gated_hidden = self.gate_lambda * hidden + (1.0 - self.gate_lambda) * hidden.detach()
        critic_hidden = self.critic_adapter(gated_hidden)
        values = self.value_head(critic_hidden).squeeze(-1)
        return GDCAOutput(logits=outputs.logits, values=values, hidden_states=hidden)

    @staticmethod
    def _infer_hidden_size(config: Any) -> int:
        for attr in ("hidden_size", "n_embd", "d_model"):
            value = getattr(config, attr, None)
            if value is not None:
                return int(value)
