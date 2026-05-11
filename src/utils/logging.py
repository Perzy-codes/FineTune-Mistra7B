"""Logging utilities: structured stdout + W&B init."""

import logging
import os
import sys
from typing import Optional


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(h)
    logger.propagate = False
    return logger


def init_wandb(cfg: dict, run_kind: str) -> None:
    if cfg.get("training", {}).get("report_to") != "wandb":
        return
    if not os.getenv("WANDB_API_KEY"):
        print(f"[wandb] WANDB_API_KEY not set, skipping {run_kind} init")
        return
    try:
        import wandb

        wb = cfg.get("wandb", {})
        wandb.init(
            project=wb.get("project", f"fintune-mistral-{run_kind}"),
            name=wb.get("run_name", f"{run_kind}-run"),
            config=cfg,
            reinit=True,
        )
    except Exception as e:
        print(f"[wandb] init failed: {e}")
