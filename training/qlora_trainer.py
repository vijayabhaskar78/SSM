"""
QLoRATrainer — fine-tune Qwen2.5-0.5B-Instruct with QLoRA on local hardware.

Memory profile (RTX 4050, 6 GB VRAM)
--------------------------------------
  Base model (int4):            ~285 MB
  LoRA adapters (r=16):          ~22 MB
  Optimizer (AdamW-8bit, LoRA):  ~44 MB
  Gradient checkpointing saves ~60% activation memory
  Batch 4 × seq 2048 activations (with ckpt): ~900 MB
  ──────────────────────────────────────────
  Total:                        ~1.25 GB → well within 6 GB

Data format
-----------
  Expects JSONL where each line is a conversation:
    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
  Multi-turn and tool-call examples are both supported as long as they
  follow the Qwen2.5 chat template format.

Training strategy
-----------------
  Only assistant tokens are included in the loss (user/system tokens are
  masked with -100). This matches the SFT objective: teach the model WHAT
  to say, not to memorize the prompt.

  We train all linear projections (q/k/v/o + gate/up/down in MLP).
  This is more aggressive than targeting only attention but justified at
  0.5B scale where adapter capacity matters more than overfitting risk.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

logger = logging.getLogger(__name__)


class QLoRATrainer:
    def __init__(self, cfg: dict) -> None:
        """
        cfg: the full config dict from model_config.yaml
        """
        self._cfg = cfg
        self._lm_cfg = cfg["lm"]
        self._train_cfg = cfg["training"]
        self.model = None
        self.tokenizer = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Load base model with int4 quant + attach LoRA adapters."""
        model_id = self._lm_cfg["model_id"]
        train_cfg = self._train_cfg

        logger.info("Loading base model for training: %s", model_id)

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, padding_side="right"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )

        # Required before adding LoRA to a quantized model
        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=train_cfg["gradient_checkpointing"],
        )

        lora_cfg = LoraConfig(
            r=train_cfg["lora_r"],
            lora_alpha=train_cfg["lora_alpha"],
            lora_dropout=train_cfg["lora_dropout"],
            target_modules=train_cfg["lora_target_modules"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        self.model = get_peft_model(base, lora_cfg)
        self.model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def load_dataset(self, jsonl_path: str) -> Dataset:
        """
        Load and tokenize a JSONL conversation dataset.

        Each example is tokenized with the Qwen2.5 chat template.
        Assistant turns are kept in the loss; other turns are masked (-100).
        """
        logger.info("Loading dataset from %s", jsonl_path)
        raw = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))

        tokenized = [self._tokenize_example(ex) for ex in raw]
        # Filter examples that are too long
        max_len = self._train_cfg["max_seq_length"]
        tokenized = [t for t in tokenized if t is not None and len(t["input_ids"]) <= max_len]
        logger.info("Loaded %d examples (after length filter)", len(tokenized))

        return Dataset.from_list(tokenized)

    def _tokenize_example(self, example: dict) -> Optional[Dict]:
        messages: List[dict] = example["messages"]
        tokenizer = self.tokenizer
        max_len = self._train_cfg["max_seq_length"]

        # Apply Qwen2.5 chat template without the final generation prompt
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        full_ids = tokenizer(
            full_text,
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        ).input_ids[0].tolist()

        # Build labels: mask everything except assistant turns
        labels = self._mask_non_assistant(messages, full_ids)

        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}

    def _mask_non_assistant(self, messages: List[dict], input_ids: List[int]) -> List[int]:
        """
        Set label = -100 for all tokens that are NOT part of an assistant turn.

        Strategy: tokenize each assistant turn individually, find its position
        in input_ids via sliding window, unmask those positions.
        This is approximate but reliable for Qwen2.5 templates which use
        consistent delimiters (<|im_start|>assistant … <|im_end|>).
        """
        labels = [-100] * len(input_ids)

        for msg in messages:
            if msg["role"] != "assistant":
                continue
            # Tokenize just the assistant content
            content_ids = self.tokenizer.encode(msg["content"], add_special_tokens=False)
            if not content_ids:
                continue
            # Find first occurrence in input_ids
            n, m = len(input_ids), len(content_ids)
            for i in range(n - m + 1):
                if input_ids[i : i + m] == content_ids:
                    for j in range(i, i + m):
                        labels[j] = input_ids[j]
                    break

        return labels

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        dataset: Dataset,
        output_dir: str = "./checkpoints",
        eval_dataset: Optional[Dataset] = None,
    ) -> None:
        if self.model is None:
            raise RuntimeError("Call setup() before train()")

        tc = self._train_cfg
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(output_path),
            num_train_epochs=tc["num_epochs"],
            per_device_train_batch_size=tc["batch_size"],
            gradient_accumulation_steps=tc["gradient_accumulation_steps"],
            learning_rate=tc["learning_rate"],
            warmup_ratio=tc["warmup_ratio"],
            fp16=tc["fp16"],
            bf16=tc["bf16"],
            gradient_checkpointing=tc["gradient_checkpointing"],
            logging_steps=tc["logging_steps"],
            save_steps=tc["save_steps"],
            save_total_limit=3,
            evaluation_strategy="steps" if eval_dataset else "no",
            eval_steps=tc["save_steps"] if eval_dataset else None,
            load_best_model_at_end=eval_dataset is not None,
            report_to="none",         # disable wandb/tensorboard by default
            dataloader_num_workers=0, # avoid fork issues on GPU machines
            optim="paged_adamw_8bit", # 8-bit AdamW reduces optimizer VRAM ~4×
            remove_unused_columns=False,
        )

        data_collator = DataCollatorForSeq2Seq(
            self.tokenizer,
            model=self.model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        logger.info("Starting QLoRA training …")
        trainer.train()

        # Save only the LoRA adapter weights (~22 MB)
        adapter_dir = output_path / "final_adapter"
        self.model.save_pretrained(str(adapter_dir))
        self.tokenizer.save_pretrained(str(adapter_dir))
        logger.info("Adapter saved to %s", adapter_dir)

    # ------------------------------------------------------------------
    # Distillation loss (optional research hook)
    # ------------------------------------------------------------------

    @staticmethod
    def kl_distillation_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float = 4.0,
    ) -> torch.Tensor:
        """
        KL-divergence distillation loss (Hinton et al., 2015).
        Use this to distil a larger teacher into the student during training.

        student_logits, teacher_logits: [batch, seq, vocab]
        """
        T = temperature
        p_teacher = torch.softmax(teacher_logits / T, dim=-1)
        log_p_student = torch.log_softmax(student_logits / T, dim=-1)
        kl = torch.nn.functional.kl_div(log_p_student, p_teacher, reduction="batchmean")
        return kl * (T ** 2)  # scale back (standard practice)
