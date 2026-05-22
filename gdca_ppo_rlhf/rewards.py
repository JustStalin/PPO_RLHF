from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


class HeuristicRewardModel:

    def __init__(
        self,
        positive_keywords: Iterable[str] = (),
        length_weight: float = 0.02,
        max_length_reward: float = 1.0,
    ) -> None:
        self.positive_keywords = tuple(keyword.lower() for keyword in positive_keywords)
        self.length_weight = length_weight
        self.max_length_reward = max_length_reward

    def __call__(self, prompts: Sequence[str], responses: Sequence[str], device: torch.device | str | None = None) -> Tensor:
        scores: list[float] = []
        for response in responses:
            text = response.strip()
            words = text.lower().split()
            length_score = min(len(words) * self.length_weight, self.max_length_reward)
            keyword_score = sum(1.0 for keyword in self.positive_keywords if keyword in text.lower())
            punctuation_score = 0.1 if text.endswith((".", "!", "?")) else 0.0
            scores.append(float(length_score + keyword_score + punctuation_score))
        return torch.tensor(scores, dtype=torch.float32, device=device)


class FrozenSequenceClassificationRewardModel:

    def __init__(
        self,
        model_name_or_path: str,
        device: torch.device | str | None = None,
        max_length: int = 512,
        **from_pretrained_kwargs,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, **from_pretrained_kwargs)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_length = max_length
        self.model.to(self.device)

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def __call__(self, prompts: Sequence[str], responses: Sequence[str], device: torch.device | str | None = None) -> Tensor:
        texts = [prompt + response for prompt, response in zip(prompts, responses)]
        batch = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        logits = self.model(**batch).logits
        if logits.shape[-1] == 1:
            rewards = logits[:, 0]
        else:
            rewards = logits[:, -1]
        target_device = torch.device(device) if device is not None else self.device
        return rewards.to(target_device)


class FrozenCausalLMRewardModel:


    def __init__(
        self,
        model_name_or_path: str,
        device: torch.device | str | None = None,
        max_length: int = 512,
        labels: Sequence[str] = (" terrible", " bad", " okay", " good", " excellent"),
        label_scores: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
        judge_temperature: float = 1.0,
        prompt_template: str | None = None,
        **from_pretrained_kwargs,
    ) -> None:

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **from_pretrained_kwargs)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_length = max_length
        self.labels = tuple(labels)
        self.label_scores = torch.tensor(label_scores, dtype=torch.float32, device=self.device)
        self.judge_temperature = judge_temperature
        self.prompt_template = prompt_template or (
            "You are a strict reward model for RLHF.\n"
            "Rate the assistant answer using exactly one rating label.\n\n"
            "User prompt:\n{prompt}\n\n"
            "Assistant answer:\n{response}\n\n"
            "Rating labels: terrible, bad, okay, good, excellent.\n"
            "Rating:"
        )

        self.model.to(self.device)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if getattr(self.model.config, "pad_token_id", None) is None and self.tokenizer.pad_token_id is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

    @torch.no_grad()
    def __call__(self, prompts: Sequence[str], responses: Sequence[str], device: torch.device | str | None = None) -> Tensor:
        rewards: list[Tensor] = []
        for prompt, response in zip(prompts, responses):
            judge_prompt = self.prompt_template.format(prompt=prompt, response=response)
            label_logprobs = torch.stack(
                [self._label_logprob(judge_prompt=judge_prompt, label=label) for label in self.labels]
            )
            label_probs = F.softmax(label_logprobs / self.judge_temperature, dim=0)
            rewards.append((label_probs * self.label_scores).sum())

        target_device = torch.device(device) if device is not None else self.device
        return torch.stack(rewards).to(target_device)

    def _label_logprob(self, judge_prompt: str, label: str) -> Tensor:
        prompt_ids = self.tokenizer(
            judge_prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max(1, self.max_length - 8),
        )["input_ids"]
        label_ids = self.tokenizer(label, add_special_tokens=False)["input_ids"]

        available_prompt_len = max(1, self.max_length - len(label_ids))
        prompt_ids = prompt_ids[-available_prompt_len:]
        input_ids = torch.tensor([prompt_ids + label_ids], dtype=torch.long, device=self.device)
        label_start = len(prompt_ids)

        outputs = self.model(input_ids=input_ids, return_dict=True)
        logits = outputs.logits[0, label_start - 1 : input_ids.shape[1] - 1, :]
        targets = input_ids[0, label_start:]
        token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        return token_logprobs.mean()
