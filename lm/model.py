"""
LanguageModel — Qwen2.5-0.5B-Instruct with int4 quantization + LoRA support.

Why Qwen2.5-0.5B-Instruct
--------------------------
- Only sub-1B model with production-grade native tool calling (<tool_call>)
- Instruction-tuned on ~18T tokens (Qwen2.5 base)
- SDPA attention (torch.nn.functional.scaled_dot_product_attention) enabled
  by default in transformers ≥ 4.36 when attn_implementation="sdpa"

Memory footprint (int4 nf4 + double quant)
------------------------------------------
  494M params × 0.5 bytes/param (4-bit) × 1.15 overhead ≈ 284 MB
  KV-cache (1024 tokens, 24 layers, 8 heads, d=64, fp16) ≈ 200 MB
  Activations (batch=1) ≈ 30 MB
  Total active: ~514 MB — well within 6 GB

Tool calling format (Qwen2.5)
-----------------------------
  Assistant emits:
    <tool_call>{"name": "fn_name", "arguments": {…}}</tool_call>
  Tool result re-injected via <tool_response> role message.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)


class LanguageModel:
    DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        load_in_4bit: bool = True,
        lora_checkpoint: Optional[str | Path] = None,
    ) -> None:
        self.device = device
        self.model_id = model_id

        bnb_config = None
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,  # nested quant saves ~50 MB
            )

        logger.info("Loading tokenizer %s …", model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            padding_side="left",
            truncation_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info("Loading model %s (%s) …", model_id, "int4" if load_in_4bit else "fp16")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",          # places all layers on cuda:0
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        self.model.eval()

        if lora_checkpoint:
            logger.info("Applying LoRA checkpoint: %s", lora_checkpoint)
            self.model = PeftModel.from_pretrained(self.model, str(lora_checkpoint))
            self.model.eval()

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def build_messages(
        self,
        user_text: str,
        tools: List[dict],
        history: Optional[List[dict]] = None,
        tool_results: Optional[List[dict]] = None,
    ) -> List[dict]:
        """
        Build the messages list for apply_chat_template.

        Each tool in `tools` must have keys: name, description, parameters
        (parameters as a JSON-schema dict).

        tool_results (if any) are injected AFTER the user turn so the LM
        can incorporate them (used during mid-utterance re-injection).
        """
        system_content = self._build_system(tools)
        messages: List[dict] = [{"role": "system", "content": system_content}]

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_text})

        if tool_results:
            for tr in tool_results:
                messages.append({
                    "role": "tool",
                    "content": json.dumps(tr, ensure_ascii=False),
                })

        return messages

    def messages_to_ids(self, messages: List[dict]) -> torch.Tensor:
        """Tokenize messages → [1, seq_len] tensor on self.device."""
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        return ids.to(self.device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_system(tools: List[dict]) -> str:
        if not tools:
            return (
                "You are a helpful voice assistant. "
                "Respond concisely — your answer will be spoken aloud."
            )

        tool_block = "\n\n".join(
            f"### `{t['name']}`\n"
            f"Description: {t['description']}\n"
            f"Parameters (JSON Schema):\n```json\n{json.dumps(t['parameters'], indent=2)}\n```"
            for t in tools
        )
        return (
            "You are a helpful voice assistant with access to the following tools.\n\n"
            "# Available Tools\n\n"
            f"{tool_block}\n\n"
            "When you need to call a tool, output:\n"
            "<tool_call>{\"name\": \"<name>\", \"arguments\": {…}}</tool_call>\n\n"
            "After receiving the tool result (in <tool_response>), continue your response naturally.\n"
            "Respond concisely — your answer will be spoken aloud."
        )
