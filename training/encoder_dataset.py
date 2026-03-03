"""
Encoder pretraining dataset.

Supports
--------
- LibriSpeech (via torchaudio) out of the box.
- Any directory of audio files + transcript .txt sidecar files.
- A DynamicBatch sampler that groups similar-length sequences to minimise
  padding waste (critical at 6 GB VRAM).

Data format for custom data
---------------------------
  <root>/
    utterance_001.wav
    utterance_001.txt      ← one-line transcript, lowercase ASCII
    utterance_002.flac
    utterance_002.txt
    ...

Recommended dataset sizes for MVP
-----------------------------------
  Stage          Dataset            Hours    Expected CER (char error rate)
  ────────────── ─────────────────  ───────  ──────────────────────────────
  Sanity check   LibriSpeech dev    ~5 h     trains in ~1 h; ~25% CER
  MVP            LibriSpeech 100h   100 h    ~10–12% CER after 30 epochs
  Production     LibriSpeech 960h   960 h    ~5–7% CER; comparable to industry
  Strong         + CommonVoice      ~2000 h  ~3–5% CER; robust to accents
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from asr.encoder.ctc_head import text_to_ids

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000  # model is fixed at 16 kHz


# ── Sample dataclass ─────────────────────────────────────────────────────────

@dataclass
class SpeechSample:
    waveform: Tensor        # (samples,) float32, resampled to 16 kHz
    sample_rate: int
    transcript: str         # raw transcript, will be char-tokenised
    speaker_id: str = ""
    duration_sec: float = 0.0


# ── Collate ───────────────────────────────────────────────────────────────────

def collate_speech_batch(samples: List[SpeechSample]) -> Dict[str, Tensor]:
    """
    Pad waveforms and labels to the longest in the batch.

    Returns dict with keys:
      waveform        : (B, T_max)
      waveform_lengths: (B,)
      labels          : (B, S_max)  — padded with -1
      label_lengths   : (B,)
    """
    # Sort by descending length (helps CTC loss + packing)
    samples = sorted(samples, key=lambda s: s.waveform.shape[0], reverse=True)

    waveforms = [s.waveform for s in samples]
    label_ids = [torch.tensor(text_to_ids(s.transcript), dtype=torch.long) for s in samples]

    wav_lengths = torch.tensor([w.shape[0] for w in waveforms], dtype=torch.long)
    lbl_lengths = torch.tensor([l.shape[0] for l in label_ids], dtype=torch.long)

    waveform_padded = torch.zeros(len(samples), wav_lengths[0])
    for i, w in enumerate(waveforms):
        waveform_padded[i, : w.shape[0]] = w

    label_padded = torch.full((len(samples), lbl_lengths.max().item()), -1, dtype=torch.long)
    for i, l in enumerate(label_ids):
        label_padded[i, : l.shape[0]] = l

    return {
        "waveform": waveform_padded,
        "waveform_lengths": wav_lengths,
        "labels": label_padded,
        "label_lengths": lbl_lengths,
    }


# ── Base Dataset ──────────────────────────────────────────────────────────────

class SpeechDataset(Dataset):
    """
    Generic speech dataset.  Subclass and implement `_load_samples`.
    """

    def __init__(
        self,
        max_duration_sec: float = 20.0,
        min_duration_sec: float = 0.5,
        augment: bool = False,
    ) -> None:
        self.max_duration_sec = max_duration_sec
        self.min_duration_sec = min_duration_sec
        self.augment = augment
        self._samples: List[SpeechSample] = []

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> SpeechSample:
        s = self._samples[idx]
        if self.augment:
            s = self._apply_augmentation(s)
        return s

    def _apply_augmentation(self, s: SpeechSample) -> SpeechSample:
        """Basic speed perturbation (±10%) for data augmentation."""
        try:
            import torchaudio.functional as AF
            factor = random.uniform(0.9, 1.1)
            new_rate = int(s.sample_rate * factor)
            wav = AF.resample(s.waveform.unsqueeze(0), new_rate, SAMPLE_RATE).squeeze(0)
            return SpeechSample(
                waveform=wav,
                sample_rate=SAMPLE_RATE,
                transcript=s.transcript,
                speaker_id=s.speaker_id,
                duration_sec=wav.shape[0] / SAMPLE_RATE,
            )
        except Exception:
            return s

    def _filter_by_duration(self) -> None:
        before = len(self._samples)
        self._samples = [
            s for s in self._samples
            if self.min_duration_sec <= s.duration_sec <= self.max_duration_sec
        ]
        logger.info("Duration filter: %d → %d samples", before, len(self._samples))

    def durations(self) -> List[float]:
        return [s.duration_sec for s in self._samples]


# ── LibriSpeech Dataset ───────────────────────────────────────────────────────

class LibriSpeechDataset(SpeechDataset):
    """
    Wraps torchaudio.datasets.LIBRISPEECH.

    Args
    ----
    root   : Directory where LibriSpeech data is (or will be) downloaded.
    split  : One of 'train-clean-100', 'train-clean-360', 'train-other-500',
             'dev-clean', 'dev-other', 'test-clean', 'test-other'.
    download: Whether to download if not already present.

    Recommended splits for MVP
    --------------------------
    - Train: 'train-clean-100' (100 h, ~28k utterances, ~6 GB compressed)
    - Val:   'dev-clean'       (~5 h, fast validation loop)
    """

    def __init__(
        self,
        root: str,
        split: str = "train-clean-100",
        download: bool = False,
        max_duration_sec: float = 20.0,
        min_duration_sec: float = 0.5,
        augment: bool = False,
    ) -> None:
        super().__init__(max_duration_sec, min_duration_sec, augment)

        try:
            import torchaudio
            import torchaudio.functional as AF
        except ImportError as e:
            raise ImportError("torchaudio is required for LibriSpeechDataset") from e

        raw = torchaudio.datasets.LIBRISPEECH(root=root, url=split, download=download)
        logger.info("Loading LibriSpeech [%s] — %d utterances …", split, len(raw))

        for wav, sr, transcript, speaker_id, *_ in raw:
            # wav: (1, T) → (T,); resample to 16 kHz if needed
            wav = wav.squeeze(0)
            if sr != SAMPLE_RATE:
                wav = AF.resample(wav, sr, SAMPLE_RATE)

            dur = wav.shape[0] / SAMPLE_RATE
            self._samples.append(SpeechSample(
                waveform=wav,
                sample_rate=SAMPLE_RATE,
                transcript=transcript.lower(),
                speaker_id=str(speaker_id),
                duration_sec=dur,
            ))

        self._filter_by_duration()
        total_hours = sum(self.durations()) / 3600
        logger.info(
            "LibriSpeechDataset [%s] ready: %d samples, %.1f hours",
            split, len(self._samples), total_hours,
        )


# ── Custom Directory Dataset ──────────────────────────────────────────────────

class AudioDirectoryDataset(SpeechDataset):
    """
    Loads audio + sidecar .txt transcripts from a flat directory.

    Expects:
        <root>/foo.wav  +  <root>/foo.txt
        <root>/bar.flac +  <root>/bar.txt
        ...
    """

    AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg"}

    def __init__(
        self,
        root: str,
        max_duration_sec: float = 20.0,
        min_duration_sec: float = 0.5,
        augment: bool = False,
    ) -> None:
        super().__init__(max_duration_sec, min_duration_sec, augment)

        try:
            import torchaudio
            import torchaudio.functional as AF
        except ImportError as e:
            raise ImportError("torchaudio is required") from e

        root_path = Path(root)
        audio_files = sorted(
            p for p in root_path.iterdir()
            if p.suffix.lower() in self.AUDIO_EXTS
        )
        logger.info("Scanning %s — found %d audio files", root, len(audio_files))

        loaded = 0
        for audio_path in audio_files:
            txt_path = audio_path.with_suffix(".txt")
            if not txt_path.exists():
                continue
            transcript = txt_path.read_text().strip().lower()
            if not transcript:
                continue

            try:
                wav, sr = torchaudio.load(audio_path)
                wav = wav.mean(dim=0)  # stereo → mono
                if sr != SAMPLE_RATE:
                    wav = AF.resample(wav, sr, SAMPLE_RATE)
                dur = wav.shape[0] / SAMPLE_RATE
                self._samples.append(SpeechSample(
                    waveform=wav,
                    sample_rate=SAMPLE_RATE,
                    transcript=transcript,
                    duration_sec=dur,
                ))
                loaded += 1
            except Exception as exc:
                logger.warning("Failed to load %s: %s", audio_path, exc)

        self._filter_by_duration()
        logger.info("AudioDirectoryDataset: %d / %d files loaded", len(self._samples), loaded)


# ── Dynamic Batch Sampler ─────────────────────────────────────────────────────

class DynamicBatchSampler(Sampler):
    """
    Groups samples into batches such that total_frames ≤ max_frames_per_batch.

    Benefits
    --------
    - Minimises padding waste: long utterances get small batches, short ones
      get large batches — GPU utilisation stays high throughout.
    - Prevents OOM: no single batch exceeds the VRAM frame budget.

    Recommended `max_frames_per_batch` for 6 GB VRAM:
        ~4_000_000  (4M samples @ 16 kHz ≈ 250 s of audio per batch step)
    """

    def __init__(
        self,
        dataset: SpeechDataset,
        max_frames_per_batch: int = 4_000_000,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.max_frames = max_frames_per_batch
        self.shuffle = shuffle
        self.drop_last = drop_last

        # Pre-compute sample lengths in frames
        self._lengths = [
            int(s.duration_sec * SAMPLE_RATE)
            for s in dataset._samples
        ]

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        # Sort within a window to group similar lengths
        window = 1000
        sorted_indices = []
        for i in range(0, len(indices), window):
            chunk = indices[i: i + window]
            chunk.sort(key=lambda x: self._lengths[x])
            sorted_indices.extend(chunk)

        batch: List[int] = []
        max_len_in_batch = 0

        for idx in sorted_indices:
            candidate_max = max(max_len_in_batch, self._lengths[idx])
            # Estimated total frames = batch_size × max_len (pessimistic but safe)
            if batch and (len(batch) + 1) * candidate_max > self.max_frames:
                yield batch
                batch = [idx]
                max_len_in_batch = self._lengths[idx]
            else:
                batch.append(idx)
                max_len_in_batch = candidate_max

        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        # Approximate
        avg_len = sum(self._lengths) / max(len(self._lengths), 1)
        avg_batch = self.max_frames / max(avg_len, 1)
        return max(1, int(len(self.dataset) / avg_batch))


def make_dataloader(
    dataset: SpeechDataset,
    max_frames_per_batch: int = 4_000_000,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """Convenience wrapper with DynamicBatchSampler."""
    sampler = DynamicBatchSampler(dataset, max_frames_per_batch, shuffle=shuffle)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_speech_batch,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
