from __future__ import annotations

import argparse

from nas.train.supernet_trainer import train_supernet
from nas.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    train_supernet(cfg)


if __name__ == "__main__":
    main()

