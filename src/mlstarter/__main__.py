"""CLI: python -m mlstarter {fetch,eda,train,predict,all}."""
from __future__ import annotations

import argparse

from . import data, eda, predict, train
from .config import load_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlstarter",
        description="EDA -> обучение -> инференс на табличных данных",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="путь к YAML-конфигу",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="скачать или сгенерировать данные")
    fetch.add_argument("--force", action="store_true")

    sub.add_parser("eda", help="построить EDA-отчёт")
    sub.add_parser("train", help="обучить и сохранить модель")

    pred = sub.add_parser("predict", help="предсказания по CSV")
    pred.add_argument("--input", default=None)
    pred.add_argument("--output", default="predictions.csv")

    every = sub.add_parser("all", help="fetch + eda + train")
    every.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "fetch":
        data.ensure_data(cfg, force=args.force)
    elif args.command == "eda":
        report = eda.run(cfg)
        print(f"[eda] report: {report}")
    elif args.command == "train":
        train.run(cfg)
    elif args.command == "predict":
        predict.run(cfg, args.input or cfg.raw_path, args.output)
    elif args.command == "all":
        data.ensure_data(cfg, force=args.force)
        report = eda.run(cfg)
        print(f"[eda] report: {report}")
        train.run(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
