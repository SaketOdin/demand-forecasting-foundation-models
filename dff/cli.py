"""Command-line interface: ``dff <command>``. JSON/Markdown goes to stdout, logs to stderr."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from dff.config import Settings, get_settings
from dff.data.synthetic import SyntheticConfig, generate
from dff.evaluation.report import to_markdown
from dff.observability import configure_logging


def _settings(args: argparse.Namespace) -> Settings:
    s = get_settings()
    if getattr(args, "work_dir", None):
        s = s.model_copy(update={"work_dir": Path(args.work_dir)})
    return s


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _load_panel(s: Settings, dataset: str, max_series: int | None, seed: int) -> pd.DataFrame:
    if dataset == "public":
        p = s.work_dir / "data" / "public.parquet"
        if not p.exists():
            sys.exit("public dataset not downloaded: run `dff download-public` first")
        panel = pd.read_parquet(p)
    else:
        if not s.data_path.exists():
            sys.exit("no synthetic panel: run `dff generate` first")
        panel = pd.read_parquet(s.data_path)
    if max_series:
        ids = sorted(panel["unique_id"].unique())
        if max_series < len(ids):
            import numpy as np

            keep = set(np.random.default_rng(seed).choice(ids, size=max_series, replace=False))
            panel = panel[panel["unique_id"].isin(keep)]
    return panel


def cmd_generate(args: argparse.Namespace) -> int:
    s = _settings(args)
    cfg = SyntheticConfig(seed=args.seed, n_stores=args.stores, skus_per_category=args.skus, n_days=args.days,
                          structural_break=args.structural_break)
    panel = generate(cfg)
    s.data_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(s.data_path, index=False)
    print(json.dumps({"path": str(s.data_path), "rows": len(panel), "series": int(panel["unique_id"].nunique()),
                      "archetypes": panel.drop_duplicates("unique_id")["archetype"].value_counts().to_dict(),
                      "start": str(panel["ds"].min().date()), "end": str(panel["ds"].max().date())}, indent=2))
    return 0


def cmd_download_public(args: argparse.Namespace) -> int:
    from dff.data.public import download, load_car_parts

    s = _settings(args)
    raw = download(s.work_dir / "raw")
    panel = load_car_parts(raw, n_series=args.n_series, seed=args.seed)
    out = s.work_dir / "data" / "public.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    print(json.dumps({"path": str(out), "series": int(panel["unique_id"].nunique()), "rows": len(panel)}, indent=2))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from dff.pipeline import backtest

    s = _settings(args)
    panel = _load_panel(s, args.dataset, args.max_series, args.seed)
    _, rep = backtest(panel, args.models, n_origins=args.origins, horizon=args.horizon, seed=args.seed,
                      holding_cost_rate=s.holding_cost_rate, stockout_cost_rate=s.stockout_cost_rate,
                      chronos_model_id=s.chronos_model_id)
    rep["dataset"] = args.dataset
    title = (f"{args.dataset} dataset, seed {args.seed}, horizon {rep['horizon']}, {args.origins} origins "
             f"({rep['hardware']})")
    md = to_markdown(rep, title)
    tag = args.tag or args.dataset
    _write_json(s.reports_dir / f"backtest_{tag}.json", rep)
    (s.reports_dir / f"backtest_{tag}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_reconcile(args: argparse.Namespace) -> int:
    from dff.evaluation.backtest import BacktestConfig, cutoffs
    from dff.evaluation.reconcile import evaluate
    from dff.models import make_model
    from dff.pipeline import spec_for

    s = _settings(args)
    panel = _load_panel(s, "synthetic", None, args.seed)
    spec = spec_for(panel)
    cfg = BacktestConfig(horizon=spec.horizon, n_origins=args.origins)
    table = evaluate(panel, make_model(args.model, spec), cutoffs(panel, cfg, spec), cfg.horizon, spec)
    md = "| level | " + " | ".join(table.columns) + " |\n|---|" + "---|" * len(table.columns) + "\n"
    for level, row in table.iterrows():
        md += f"| {level} | " + " | ".join(f"{100 * v:.1f}%" for v in row) + " |\n"
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "reconciliation.md").write_text(md, encoding="utf-8")
    print(f"WAPE by hierarchy level ({args.model} base forecasts, {args.origins} origins, seed {args.seed}):\n")
    print(md)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from dff.pipeline import quality_gate

    res = quality_gate(seed=args.seed, min_improvement=args.min_improvement, extra_models=args.extra or ())
    print(json.dumps({"passed": res.passed, "mase": res.mase, "min_improvement": res.margin,
                      "message": res.message}, indent=2))
    return 0 if res.passed else 1


def cmd_train(args: argparse.Namespace) -> int:
    from dff.pipeline import train_and_register
    from dff.registry.artifacts import LocalArtifactStore

    s = _settings(args)
    panel = _load_panel(s, args.dataset, None, args.seed)
    version, meta = train_and_register(panel, LocalArtifactStore(s.artifacts_dir), args.model, seed=args.seed,
                                       dataset=args.dataset, horizon=args.horizon)
    print(json.dumps({"model": args.model, "version": version, **meta}, indent=2, default=str))
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    from dff.container import build_container

    s = _settings(args)
    c = build_container(s)
    if not c.ready:
        sys.exit("no trained artifact or data: run `dff generate` and `dff train` first")
    ids = args.series or c.service.series_ids()
    fc, _ = c.service.forecast(ids, args.horizon, args.quantiles, log=not args.no_log)
    fc.insert(0, "model_version", c.service.model_version)
    fc.insert(0, "model", c.service.model_name)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        fc.to_parquet(out, index=False)
    else:
        fc.to_csv(out, index=False)
    print(json.dumps({"path": str(out), "series": len(ids), "rows": len(fc), "model": c.service.model_name,
                      "version": c.service.model_version}, indent=2))
    return 0


def cmd_monitor_demo(args: argparse.Namespace) -> int:
    from dff.pipeline import monitor_replay

    rep, timeline = monitor_replay(seed=args.seed, weeks=args.weeks)
    out = {"reference_wape": rep.reference_wape, "timeline": timeline}
    s = _settings(args)
    _write_json(s.reports_dir / "monitor_replay.json", {**out, "final": rep.as_dict()})
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_narrative(args: argparse.Namespace) -> int:
    from dff.container import build_container

    s = _settings(args)
    c = build_container(s)
    drivers, note = c.service.narrative(args.series, args.horizon)
    print(json.dumps({"narrative": note.text, "provider": note.provider, "degraded": note.degraded,
                      "drivers": drivers}, indent=2, default=str))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("dff.serving.api:create_app", factory=True, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dff", description=__doc__)
    p.add_argument("--work-dir", default=None, help="override DFF_WORK_DIR")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write the seeded synthetic retail panel")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--stores", type=int, default=3)
    g.add_argument("--skus", type=int, default=5, help="SKUs per category")
    g.add_argument("--days", type=int, default=730)
    g.add_argument("--structural-break", action="store_true")
    g.set_defaults(fn=cmd_generate)

    d = sub.add_parser("download-public", help="download Monash Car Parts (no account) into the work dir")
    d.add_argument("--n-series", type=int, default=300)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_download_public)

    b = sub.add_parser("backtest", help="rolling-origin backtest and report")
    b.add_argument("--dataset", choices=["synthetic", "public"], default="synthetic")
    b.add_argument("--models", nargs="+", default=["seasonal_naive", "ets", "lightgbm"])
    b.add_argument("--origins", type=int, default=3)
    b.add_argument("--horizon", type=int, default=None)
    b.add_argument("--max-series", type=int, default=None)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--tag", default=None, help="report file suffix")
    b.set_defaults(fn=cmd_backtest)

    r = sub.add_parser("reconcile", help="hierarchical reconciliation report (synthetic data)")
    r.add_argument("--model", default="ets")
    r.add_argument("--origins", type=int, default=2)
    r.add_argument("--seed", type=int, default=7)
    r.set_defaults(fn=cmd_reconcile)

    q = sub.add_parser("gate", help="CI quality gate: tiny fixed-seed backtest vs seasonal-naive")
    q.add_argument("--seed", type=int, default=7)
    q.add_argument("--min-improvement", type=float, default=0.05)
    q.add_argument("--extra", nargs="*", help="extra models to report (not gated)")
    q.set_defaults(fn=cmd_gate)

    t = sub.add_parser("train", help="fit on the full panel and save a versioned artifact")
    t.add_argument("--model", default="lightgbm")
    t.add_argument("--dataset", choices=["synthetic", "public"], default="synthetic")
    t.add_argument("--horizon", type=int, default=56)
    t.add_argument("--seed", type=int, default=7)
    t.set_defaults(fn=cmd_train)

    f = sub.add_parser("forecast", help="batch forecast with the served artifact")
    f.add_argument("--horizon", type=int, default=28)
    f.add_argument("--quantiles", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    f.add_argument("--series", nargs="*", default=None)
    f.add_argument("--out", default=".dff/forecasts/batch.csv")
    f.add_argument("--no-log", action="store_true", help="do not log to the accuracy monitor")
    f.set_defaults(fn=cmd_forecast)

    m = sub.add_parser("monitor-demo", help="replay weekly forecasts over a structural break")
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--weeks", type=int, default=16)
    m.set_defaults(fn=cmd_monitor_demo)

    n = sub.add_parser("narrative", help="plain-English forecast narrative for one series")
    n.add_argument("series")
    n.add_argument("--horizon", type=int, default=28)
    n.set_defaults(fn=cmd_narrative)

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(get_settings().env)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
