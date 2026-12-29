"""Adapter for loading pretrained Hugging Face causal LMs (e.g., GPT-2, BioGPT) + LoRA."""

from __future__ import annotations

from pathlib import Path

import torch

from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.model.hf_adapter")


class HFLMAdapter:
    """Uniform inference/perplexity interface for pretrained HF models and LoRA adapters."""

    def __init__(
        self,
        model_name_or_path: str,
        adapter_path: str | Path | None = None,
        device: str = "cpu",
        precision: str = "fp16",
        revision: str = "main",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name_or_path
        self.revision = revision
        self.device = device
        self.dtype = (
            torch.float16
            if (device.startswith("cuda") and precision == "fp16")
            else (torch.bfloat16 if (device.startswith("cuda") and precision == "bf16") else torch.float32)
        )

        logger.info(
            "Loading HF tokenizer & model: %s@%s (%s, %s)",
            model_name_or_path, revision, device, self.dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            revision=revision,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            revision=revision,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        if adapter_path is not None:
            from peft import PeftModel

            logger.info("Applying LoRA adapter from %s", adapter_path)
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))

        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.3,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> tuple[str, int]:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].size(1)

        do_sample = temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        out = self.model.generate(**inputs, **gen_kwargs)
        new_ids = out[0, prompt_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return text, int(new_ids.numel())
