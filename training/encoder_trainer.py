"""
EncoderTrainer — full training loop for the StreamingConformerEncoder.

Features
--------
- CTC loss with blank=0
- Mixed precision (torch.cuda.amp) — FP16 forward, FP32 master weights
- Gradient accumulation for effective large-batch training on 6 GB VRAM
- Gradient clipping (norm 1.0) for stability with CTC
- Cosine LR schedule with linear warm-up
- Periodic checkpoint save / resume
- Validation CER (character error rate) via greedy decode
- SpecAugment (time + frequency masking) applied in-trainer on log-mel

Memory estimate (6 GB VRAM, default config)
-------------------------------------------
  Model weights (FP16)       :  ~197 MB
  Gradient master copies (FP32): ~394 MB  (optimiser state ×2 for Adam)
  Activations (grad-ckpt ON) :  ~600 MB
  KV cache (not used in train):    0 MB
  Dynamic batch (250 s audio) :  ~512 MB
  ────────────────────────────────────────
  Total                      : ~1.7 GB  → comfortable in 6 GB
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from asr.encoder.config import EncoderConfig
from asr.encoder.ctc_head import CTCHead, greedy_decode
from asr.encoder.feature_extractor import LogMelExtractor
from asr.encoder.streaming_encoder import StreamingConformerEncoder

logger = logging.getLogger(__name__)


# ── Trainer Config ────────────────────────────────────────────────────────────

@dataclass
class TrainerConfig:
    # Paths
    output_dir: str = "checkpoints/encoder"
    resume_from: Optional[str] = None  # path to a checkpoint to resume

    # Optimisation
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    max_grad_norm: float = 1.0
    num_epochs: int = 30
    gradient_accumulation_steps: int = 4   # effective batch = dataloader_batch × 4

    # LR schedule
    warmup_epochs: float = 2.0             # linear warm-up
    min_lr: float = 1e-5

    # Mixed precision
    use_amp: bool = True                   # FP16 forward, FP32 master weights

    # Gradient checkpointing
    gradient_checkpointing: bool = True    # ~40% memory reduction

    # SpecAugment (applied to log-mel, in-trainer)
    spec_aug_freq_mask_param: int = 27     # max freq bins masked per mask
    spec_aug_time_mask_param: int = 100    # max time frames masked per mask
    spec_aug_num_freq_masks: int = 2
    spec_aug_num_time_masks: int = 2

    # Logging / checkpointing
    log_every_steps: int = 50
    save_every_epochs: int = 5
    val_every_epochs: int = 1


# ── SpecAugment ───────────────────────────────────────────────────────────────

def apply_spec_augment(
    log_mel: torch.Tensor,
    freq_mask_param: int = 27,
    time_mask_param: int = 100,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """
    In-place SpecAugment on a log-mel batch.

    Args:
        log_mel : (B, T, F)
    Returns:
        log_mel : (B, T, F)  — with masked regions zeroed
    """
    B, T, F = log_mel.shape
    x = log_mel.clone()

    for _ in range(num_freq_masks):
        f = torch.randint(0, freq_mask_param + 1, (1,)).item()
        f0 = torch.randint(0, max(1, F - f), (1,)).item()
        x[:, :, f0: f0 + f] = 0.0

    for _ in range(num_time_masks):
        t = torch.randint(0, min(time_mask_param + 1, T), (1,)).item()
        t0 = torch.randint(0, max(1, T - t), (1,)).item()
        x[:, t0: t0 + t, :] = 0.0

    return x


# ── Trainer ───────────────────────────────────────────────────────────────────

class EncoderTrainer:
    """
    Self-contained trainer for the StreamingConformerEncoder.

    Usage
    -----
        enc_cfg = EncoderConfig()
        tr_cfg  = TrainerConfig(output_dir="checkpoints/encoder")
        trainer = EncoderTrainer(enc_cfg, tr_cfg, train_loader, val_loader)
        trainer.train()
    """

    def __init__(
        self,
        enc_cfg: EncoderConfig,
        tr_cfg: TrainerConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[str] = None,
    ) -> None:
        self.enc_cfg = enc_cfg
        self.tr_cfg = tr_cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # ── Build models ──────────────────────────────────────────────────
        self.feature_extractor = LogMelExtractor(enc_cfg).to(self.device)
        self.encoder = StreamingConformerEncoder(enc_cfg).to(self.device)
        self.ctc_head = CTCHead(enc_cfg.hidden_dim, enc_cfg.vocab_size).to(self.device)

        if tr_cfg.gradient_checkpointing:
            self.encoder.enable_gradient_checkpointing()

        logger.info(
            "Encoder params: %s M  |  CTC head params: %s K",
            f"{self.encoder.param_count() / 1e6:.1f}",
            f"{sum(p.numel() for p in self.ctc_head.parameters()) / 1e3:.1f}",
        )

        # ── Optimiser ────────────────────────────────────────────────────
        all_params = (
            list(self.encoder.parameters())
            + list(self.ctc_head.parameters())
        )
        self.optimiser = AdamW(
            all_params,
            lr=tr_cfg.learning_rate,
            weight_decay=tr_cfg.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9,
        )

        # ── LR Schedule: linear warm-up → cosine decay ───────────────────
        warmup_steps = max(
            1, int(tr_cfg.warmup_epochs * len(train_loader) / tr_cfg.gradient_accumulation_steps)
        )
        total_steps = int(
            tr_cfg.num_epochs * len(train_loader) / tr_cfg.gradient_accumulation_steps
        )
        warmup_sched = LinearLR(self.optimiser, start_factor=0.01, total_iters=warmup_steps)
        cosine_sched = CosineAnnealingLR(
            self.optimiser,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=tr_cfg.min_lr,
        )
        self.scheduler = SequentialLR(
            self.optimiser,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )

        # ── AMP ──────────────────────────────────────────────────────────
        self.scaler = GradScaler(enabled=tr_cfg.use_amp)

        # ── State ────────────────────────────────────────────────────────
        self.global_step = 0
        self.epoch = 0
        self.best_cer = float("inf")

        Path(tr_cfg.output_dir).mkdir(parents=True, exist_ok=True)

        if tr_cfg.resume_from:
            self._load_checkpoint(tr_cfg.resume_from)

    # ── Public API ────────────────────────────────────────────────────────────

    def train(self) -> None:
        """Run the full training loop."""
        logger.info(
            "Starting training: %d epochs, device=%s, amp=%s",
            self.tr_cfg.num_epochs, self.device, self.tr_cfg.use_amp,
        )
        for epoch in range(self.epoch, self.tr_cfg.num_epochs):
            self.epoch = epoch
            train_loss = self._train_epoch()
            logger.info("Epoch %d  train_loss=%.4f", epoch + 1, train_loss)

            if self.val_loader and (epoch + 1) % self.tr_cfg.val_every_epochs == 0:
                cer = self._validate()
                logger.info("Epoch %d  val_CER=%.4f", epoch + 1, cer)
                if cer < self.best_cer:
                    self.best_cer = cer
                    self._save_checkpoint("best")

            if (epoch + 1) % self.tr_cfg.save_every_epochs == 0:
                self._save_checkpoint(f"epoch_{epoch+1:04d}")

        self._save_checkpoint("final")
        logger.info("Training complete. Best CER: %.4f", self.best_cer)

    # ── Training epoch ────────────────────────────────────────────────────────

    def _train_epoch(self) -> float:
        self.encoder.train()
        self.ctc_head.train()
        self.feature_extractor.eval()  # feature extractor has no trainable params

        total_loss = 0.0
        num_updates = 0
        accum_loss = torch.tensor(0.0, device=self.device)
        t0 = time.perf_counter()

        for step, batch in enumerate(self.train_loader):
            waveform = batch["waveform"].to(self.device)            # (B, T_wav)
            wav_lengths = batch["waveform_lengths"].to(self.device)  # (B,)
            labels = batch["labels"].to(self.device)                 # (B, S)
            label_lengths = batch["label_lengths"].to(self.device)   # (B,)

            # ── Feature extraction (no grad) ─────────────────────────────
            with torch.no_grad():
                log_mel = self.feature_extractor(waveform)           # (B, T_mel, 80)

            # ── SpecAugment (training only) ───────────────────────────────
            log_mel = apply_spec_augment(
                log_mel,
                freq_mask_param=self.tr_cfg.spec_aug_freq_mask_param,
                time_mask_param=self.tr_cfg.spec_aug_time_mask_param,
                num_freq_masks=self.tr_cfg.spec_aug_num_freq_masks,
                num_time_masks=self.tr_cfg.spec_aug_num_time_masks,
            )

            # ── Forward pass ─────────────────────────────────────────────
            mel_lengths = (wav_lengths / self.enc_cfg.hop_length).long()

            with autocast(enabled=self.tr_cfg.use_amp):
                embeddings, out_lengths = self.encoder(log_mel, mel_lengths)
                # Replace None labels (padding) with 0 for CTC
                ctc_targets = labels.clamp(min=0)
                loss = self.ctc_head.compute_loss(
                    embeddings, ctc_targets, out_lengths, label_lengths
                )
                loss = loss / self.tr_cfg.gradient_accumulation_steps

            # ── Backward ─────────────────────────────────────────────────
            self.scaler.scale(loss).backward()
            accum_loss += loss.detach()

            if (step + 1) % self.tr_cfg.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimiser)
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.ctc_head.parameters()),
                    self.tr_cfg.max_grad_norm,
                )
                self.scaler.step(self.optimiser)
                self.scaler.update()
                self.optimiser.zero_grad(set_to_none=True)
                self.scheduler.step()

                total_loss += accum_loss.item() * self.tr_cfg.gradient_accumulation_steps
                accum_loss.zero_()
                num_updates += 1
                self.global_step += 1

                if self.global_step % self.tr_cfg.log_every_steps == 0:
                    elapsed = time.perf_counter() - t0
                    lr = self.optimiser.param_groups[0]["lr"]
                    logger.info(
                        "step=%d  loss=%.4f  lr=%.2e  %.1f s/log",
                        self.global_step,
                        total_loss / num_updates,
                        lr,
                        elapsed,
                    )
                    t0 = time.perf_counter()

        return total_loss / max(num_updates, 1)

    # ── Validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _validate(self) -> float:
        """Greedy-decode the validation set; return mean CER."""
        self.encoder.eval()
        self.ctc_head.eval()

        total_chars = 0
        total_edits = 0

        for batch in self.val_loader:
            waveform = batch["waveform"].to(self.device)
            wav_lengths = batch["waveform_lengths"].to(self.device)
            labels = batch["labels"].to(self.device)
            label_lengths = batch["label_lengths"].to(self.device)

            with autocast(enabled=self.tr_cfg.use_amp):
                log_mel = self.feature_extractor(waveform)
                mel_lengths = (wav_lengths / self.enc_cfg.hop_length).long()
                embeddings, out_lengths = self.encoder(log_mel, mel_lengths)
                log_probs = self.ctc_head(embeddings)  # (T, B, V)

            hyps = greedy_decode(log_probs.float())
            refs = self._decode_labels(labels, label_lengths)

            for h, r in zip(hyps, refs):
                total_chars += len(r)
                total_edits += _char_edit_distance(h, r)

        return total_edits / max(total_chars, 1)

    @staticmethod
    def _decode_labels(labels: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        from asr.encoder.ctc_head import CHAR_VOCAB
        results = []
        for b in range(labels.shape[0]):
            ids = labels[b, : lengths[b]].tolist()
            chars = []
            for idx in ids:
                token = CHAR_VOCAB[idx] if 0 <= idx < len(CHAR_VOCAB) else ""
                chars.append(" " if token == "<space>" else token)
            results.append("".join(chars))
        return results

    # ── Checkpointing ─────────────────────────────────────────────────────────

    def _save_checkpoint(self, tag: str) -> None:
        path = Path(self.tr_cfg.output_dir) / f"encoder_{tag}.pt"
        torch.save(
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "best_cer": self.best_cer,
                "encoder_state": self.encoder.state_dict(),
                "ctc_head_state": self.ctc_head.state_dict(),
                "feature_extractor_state": self.feature_extractor.state_dict(),
                "optimiser_state": self.optimiser.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "scaler_state": self.scaler.state_dict(),
                "enc_cfg": self.enc_cfg,
            },
            path,
        )
        logger.info("Checkpoint saved → %s", path)

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder_state"])
        self.ctc_head.load_state_dict(ckpt["ctc_head_state"])
        self.feature_extractor.load_state_dict(ckpt["feature_extractor_state"])
        self.optimiser.load_state_dict(ckpt["optimiser_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.epoch = ckpt["epoch"] + 1
        self.global_step = ckpt["global_step"]
        self.best_cer = ckpt.get("best_cer", float("inf"))
        logger.info("Resumed from %s (epoch %d, step %d)", path, self.epoch, self.global_step)


# ── Edit distance (char-level CER) ───────────────────────────────────────────

def _char_edit_distance(hyp: str, ref: str) -> int:
    """Standard Levenshtein edit distance between two strings."""
    m, n = len(hyp), len(ref)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = (
                prev if hyp[i - 1] == ref[j - 1]
                else 1 + min(prev, dp[j], dp[j - 1])
            )
            prev = temp
    return dp[n]
