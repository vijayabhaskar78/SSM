"""
main.py — local microphone / speaker entry point.

Usage
-----
  # Run the full pipeline (mic → speaker)
  python main.py

  # Use a custom config
  python main.py --config config/model_config.yaml

  # Fine-tune on your own data
  python main.py --mode train --data path/to/data.jsonl --output ./checkpoints

  # Register example tools before running (import side-effects)
  python main.py --tools-module tools.examples
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import logging
import signal
import sys
from pathlib import Path

from config import load_config
from pipeline import PipelineOrchestrator
from training import QLoRATrainer


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Speech-to-Speech Reasoning Pipeline")
    p.add_argument("--config", default=None, help="Path to model_config.yaml")
    p.add_argument(
        "--mode",
        choices=["run", "train"],
        default="run",
        help="'run' = live pipeline; 'train' = QLoRA fine-tuning",
    )
    # Training-specific
    p.add_argument("--data", default=None, help="JSONL training data (--mode train)")
    p.add_argument("--output", default="./checkpoints", help="Checkpoint output dir")
    p.add_argument("--eval-data", default=None, help="Optional evaluation JSONL")
    # Tool import
    p.add_argument(
        "--tools-module",
        default=None,
        help="Python module path to import for tool registration (e.g. tools.examples)",
    )
    p.add_argument("--log-level", default="INFO")
    return p


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet noisy libraries
    for lib in ("transformers", "peft", "bitsandbytes", "urllib3"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def _load_tools(module_path: str | None) -> None:
    if module_path:
        try:
            importlib.import_module(module_path)
            logging.getLogger(__name__).info("Loaded tools from %s", module_path)
        except ImportError as exc:
            logging.getLogger(__name__).error("Could not import tools module %s: %s", module_path, exc)
            sys.exit(1)


# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    orchestrator = PipelineOrchestrator(config_path=args.config)
    orchestrator.load()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _sigint_handler(*_):
        logging.getLogger(__name__).info("Interrupt received — shutting down …")
        orchestrator.request_shutdown()

    signal.signal(signal.SIGINT, _sigint_handler)
    signal.signal(signal.SIGTERM, _sigint_handler)

    try:
        loop.run_until_complete(orchestrator.run())
    finally:
        loop.close()


# ---------------------------------------------------------------------------
# Train mode
# ---------------------------------------------------------------------------

def run_training(args: argparse.Namespace) -> None:
    if not args.data:
        print("Error: --data is required for --mode train", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(args.config)
    trainer = QLoRATrainer(cfg)
    trainer.setup()

    dataset = trainer.load_dataset(args.data)
    eval_dataset = trainer.load_dataset(args.eval_data) if args.eval_data else None

    trainer.train(dataset, output_dir=args.output, eval_dataset=eval_dataset)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    _setup_logging(args.log_level)
    _load_tools(args.tools_module)

    if args.mode == "run":
        run_pipeline(args)
    elif args.mode == "train":
        run_training(args)


if __name__ == "__main__":
    main()
