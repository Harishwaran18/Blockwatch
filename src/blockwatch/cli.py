"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np


def _cmd_generate(args) -> int:
    from .config import DatasetConfig, RenderConfig
    from .data.dataset import generate_dataset

    cfg = DatasetConfig.from_dict(
        json.loads(Path(args.config).read_text()) if args.config else None
    )
    if args.episodes is not None or args.seed is not None:
        sc = cfg.scenario
        cfg = DatasetConfig(
            root=args.root or cfg.root,
            name=cfg.name,
            splits=cfg.splits,
            physics=cfg.physics,
            scenario=type(sc)(
                n_episodes=args.episodes or sc.n_episodes,
                seed=args.seed if args.seed is not None else sc.seed,
                duration_ms=sc.duration_ms,
                crossing_prob=sc.crossing_prob,
                vehicle_prob=sc.vehicle_prob,
                parallel_prob=sc.parallel_prob,
                no_blocker_prob=sc.no_blocker_prob,
                n_beams=sc.n_beams,
                sector_deg=sc.sector_deg,
            ),
            labels=cfg.labels,
            render=RenderConfig(
                enabled=cfg.render.enabled and not args.no_render,
                height=cfg.render.height,
                width=cfg.render.width,
                frame_period_ms=cfg.render.frame_period_ms,
                fusion_frames=cfg.render.fusion_frames,
                fusion_frame_stride_ms=cfg.render.fusion_frame_stride_ms,
            ),
        )
    root = args.root or cfg.root
    ds = generate_dataset(cfg, root=root, overwrite=args.overwrite, progress=True)
    print(json.dumps(ds.summary(), indent=2))
    print(f"dataset written to {ds.root}")
    return 0


def _cmd_train(args) -> int:
    from .config import TrainConfig
    from .data.dataset import GeneratedDataset
    from .train import train_model

    ds = GeneratedDataset.load(args.dataset)
    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, seeds=(args.seed,))
    res = train_model(ds, args.arch, seed=args.seed, cfg=cfg, out_dir=args.out, verbose=True)
    print(json.dumps({"checkpoint": str(res.checkpoint), "val": res.val_metrics}, indent=2))
    return 0


def _cmd_evaluate(args) -> int:
    from .data.dataset import GeneratedDataset
    from .evaluate import evaluate_split, load_checkpoint

    ds = GeneratedDataset.load(args.dataset)
    model, payload = load_checkpoint(args.checkpoint)
    out = {}
    for lead in args.lead:
        ev = evaluate_split(
            model, ds, args.split, lead_ms=lead, threshold=payload["threshold"], stride=args.stride
        )
        out[str(lead)] = {k: v for k, v in ev.items() if k not in ("scores", "labels")}
    print(json.dumps(out, indent=2))
    return 0


def _cmd_benchmark(args) -> int:
    from .benchmark import run_benchmark

    run_benchmark(
        dataset_root=args.dataset,
        out_dir=args.out,
        quick=args.quick,
        force=args.force,
        archs=tuple(args.archs),
        seeds=tuple(args.seeds),
    )
    print("benchmark written to BENCHMARK.md and runs/")
    return 0


def _cmd_reel(args) -> int:
    from .data.dataset import GeneratedDataset
    from .evaluate import load_checkpoint
    from .render import make_reel

    ds = GeneratedDataset.load(args.dataset)
    model, _ = load_checkpoint(args.checkpoint)
    out = make_reel(ds, model, out_dir=args.out, k=args.k, lead_ms=args.lead)
    (Path(args.out) / "reel.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


def _cmd_deepsense(args) -> int:
    from .adapters.deepsense import (
        DeepSenseAdapter,
        load_deepsense_scenario,
        write_deepsense_fixture,
    )
    from .evaluate import load_checkpoint

    model, payload = load_checkpoint(args.checkpoint)

    class _Proxy:
        history_samples = int(payload["history_samples"])
        threshold = float(payload["threshold"])

        def predict_proba(self, windows, lead_ms=100.0):
            import torch

            x = torch.from_numpy(np.asarray(windows, dtype=np.float32))
            lead = torch.full((x.shape[0],), float(lead_ms))
            with torch.no_grad():
                logits, _ = model(x, lead)
            return torch.sigmoid(logits).numpy()

    if args.fixture:
        root = Path(args.root or "runs/deepsense_fixture")
        write_deepsense_fixture(root, n_scenarios=2, seed=0)
        print(f"wrote synthetic DeepSense-format fixture to {root} (NOT real data)")
        scen_dirs = sorted(root.glob("scenario*"))
    else:
        if not args.root:
            raise SystemExit("--root is required unless --fixture is given")
        scen_dirs = [Path(args.root)]

    rows = []
    for scen_dir in scen_dirs:
        scen = load_deepsense_scenario(scen_dir, onset_db=args.onset_db)
        adapter = DeepSenseAdapter(scen, _Proxy(), lead_ms=args.lead)
        row = adapter.evaluate(target_fpr=None if args.frozen_threshold else args.target_fpr)
        rows.append(row)
        print(json.dumps(row, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2) + "\n")
    return 0


def _cmd_verify(args) -> int:
    from .audit import verify_labels
    from .data.dataset import GeneratedDataset

    ds = GeneratedDataset.load(args.dataset)
    result = verify_labels(ds, n_events=args.n, out_csv=args.out)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rows"},
            indent=2,
        )
    )
    return 0


def _cmd_doctor(args) -> int:
    import torch

    import blockwatch

    info = {
        "blockwatch": blockwatch.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "cuda": torch.cuda.is_available(),
        "carla": _safe(
            lambda: __import__("blockwatch.adapters.carla_adapter", fromlist=["x"]).is_available()
        ),
        "sionna": _safe(
            lambda: __import__("blockwatch.adapters.sionna_adapter", fromlist=["x"]).is_available()
        ),
        "checkpoints": sorted(
            p.name for p in (Path(blockwatch.__file__).parent / "checkpoints").glob("*.pt")
        )
        if (Path(blockwatch.__file__).parent / "checkpoints").exists()
        else [],
    }
    print(json.dumps(info, indent=2))
    return 0


def _safe(fn):
    try:
        return fn()
    except Exception as exc:  # pragma: no cover
        return f"error: {exc}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blockwatch",
        description="Proactive 28 GHz mmWave blockage prediction and beam-failure avoidance.",
    )
    parser.add_argument("--version", action="version", version="blockwatch 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate a paired sensor+RF dataset")
    p.add_argument("--root", default=None)
    p.add_argument("--config", default=None, help="JSON config file")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("train", help="train one model")
    p.add_argument("--dataset", required=True)
    p.add_argument("--arch", default="tcn", choices=["tcn", "gru", "fusion"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--out", default="runs/models")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint")
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--lead", type=float, nargs="+", default=[50, 100, 200])
    p.add_argument("--stride", type=int, default=4)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("benchmark", help="run the full benchmark")
    p.add_argument("--dataset", default="data/blockwatch_v1")
    p.add_argument("--out", default="runs/benchmark")
    p.add_argument("--archs", nargs="+", default=["tcn", "gru", "fusion"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_cmd_benchmark)

    p = sub.add_parser("reel", help="render the qualitative reel")
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="artifacts/reel")
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--lead", type=float, default=100.0)
    p.set_defaults(func=_cmd_reel)

    p = sub.add_parser("deepsense-eval", help="evaluate on DeepSense 6G (or fixture)")
    p.add_argument("--root", default=None)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lead", type=float, default=100.0)
    p.add_argument("--onset-db", type=float, default=10.0)
    p.add_argument("--target-fpr", type=float, default=1e-2)
    p.add_argument("--frozen-threshold", action="store_true")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_deepsense)

    p = sub.add_parser("verify-labels", help="audit labels against geometry")
    p.add_argument("--dataset", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", default="artifacts/label_audit.csv")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("doctor", help="print environment diagnostics")
    p.set_defaults(func=_cmd_doctor)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
