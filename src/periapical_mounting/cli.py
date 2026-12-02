"""Command line: python -m periapical_mounting <command>.

Commands that read results/ run on a CPU without images. Commands that need the radiographs or
trained weights say so in their help text. Heavy dependencies are imported inside each command.
"""
import argparse
import sys
from pathlib import Path


def _csv(value: str) -> list[str]:
    return [v for v in value.split(",") if v]


def _add_grouped_flag(parser):
    parser.add_argument("--val-grouped", dest="val_grouped", action=argparse.BooleanOptionalAction, default=None,
                        help="held-out runs: draw the internal validation set by group (default: value in the config)")


def cmd_split(args):
    from periapical_mounting import paths
    from periapical_mounting.config import load_config
    from periapical_mounting.splits import make_split

    cfg = load_config(args.config)
    out = Path(args.out) if args.out else paths.splits_dir()
    summary = make_split(Path(args.manifest) if args.manifest else paths.manifest_path(), out, cfg, paths.neardup_path())
    print(f"{summary['n_total']} images: {summary['n_cv']} cross-validation pool, {summary['n_test']} held out, "
          f"{summary['neardup_pairs_merged']} near-duplicate pairs merged; written to {out}")


def cmd_train(args):
    from periapical_mounting import paths
    from periapical_mounting.config import load_config
    from periapical_mounting.train import RunSpec, run

    cfg = load_config(args.config)
    folder = "runs" if args.mode == "cv" else args.test_subdir
    rid = args.run_id or (f"{args.arch}__{args.aug}__fold{args.fold}__seed{args.seed}" if args.mode == "cv"
                          else f"{args.arch}__{args.aug}__seed{args.seed}")
    spec = RunSpec(args.mode, args.arch, args.aug, rid, paths.experiments_dir() / folder / rid, args.fold,
                   args.seed, args.batch, args.lr, args.epochs, args.patience, args.val_grouped)
    result = run(cfg, spec)
    print(f"{rid}: val macro-F1 {result['best_val_macro_f1']:.4f}"
          + (f", held-out macro-F1 {result['test_metrics']['macro_f1']:.4f}" if "test_metrics" in result else ""))


def cmd_run_matrix(args):
    from periapical_mounting.config import load_config
    from periapical_mounting.matrix import run_matrix

    cfg = load_config(args.config)
    modes = ["cv", "test"] if args.only == "all" else [args.only]
    overrides = {k: v for k, v in (("lr", args.lr), ("epochs", args.epochs), ("patience", args.patience),
                                   ("val_grouped", args.val_grouped)) if v is not None}
    run_matrix(cfg, _csv(args.archs) or list(cfg.models), _csv(args.augs), [int(s) for s in _csv(args.seeds)] or cfg.seeds,
               modes, args.max_runs, overrides, args.test_subdir)


def cmd_aggregate(args):
    from periapical_mounting import paths
    from periapical_mounting.aggregate import aggregate_cv
    from periapical_mounting.config import load_config

    aggregate_cv(load_config(args.config), paths.experiments_dir() / "runs", Path(args.out) if args.out else paths.results_dir() / "cv")


def cmd_export_results(args):
    from periapical_mounting import paths
    from periapical_mounting.aggregate import export_heldout, export_runs, neutral_tables

    out = Path(args.out) if args.out else paths.results_dir()
    exp = paths.experiments_dir()
    ids = neutral_tables(paths.splits_dir(), args.task, out)
    for spec in args.variant:
        variant, _, subdir = spec.partition("=")
        n = export_runs(exp / subdir, variant, out, ids)
        if subdir != "runs":
            export_heldout(exp / subdir, paths.splits_dir(), variant, out, ids)
        print(f"exported {n} runs of {variant} from {exp / subdir}")


def cmd_probabilities(args):
    from periapical_mounting import paths
    from periapical_mounting.probabilities import compute

    root = Path(args.root) if args.root else paths.data_root()
    n = compute(Path(args.rows), root, Path(args.checkpoint) if args.checkpoint else paths.checkpoint_path(),
                Path(args.out), args.arch, args.config)
    print(f"{n} images written to {args.out}")


def cmd_check_env(_args):
    import importlib

    from periapical_mounting import paths

    ok = True
    for name in ("torch", "torchvision", "timm", "numpy", "PIL", "sklearn", "scipy", "pandas", "matplotlib", "yaml"):
        try:
            module = importlib.import_module(name)
            print(f"ok   {name} {getattr(module, '__version__', '')}")
        except ImportError as exc:
            print(f"MISSING {name}: {exc}")
            ok = False
    try:
        import torch

        print(f"cuda available: {torch.cuda.is_available()}")
    except ImportError:
        pass
    for label, getter in (("DATA_ROOT", paths.data_root), ("MANIFEST_CSV", paths.manifest_path)):
        try:
            path = getter()
            print(f"{'ok  ' if path.exists() else 'MISSING'} {label} {path}")
            ok = ok and path.exists()
        except SystemExit as exc:
            print(f"MISSING {label}: {exc}")
            ok = False
    return 0 if ok else 1


def cmd_gradcam(args):
    from periapical_mounting import gradcam

    print(gradcam.run(Path(args.run_dir), args.n, args.config))


def cmd_cv_selection(_args):
    from periapical_mounting import selection

    print(selection.report())


def cmd_heldout(_args):
    from periapical_mounting import heldout

    print(heldout.run())


def cmd_pilot_agreement(args):
    from periapical_mounting import pilot

    p = pilot.load_pilot(args.variant)
    print(pilot.pilot_report(p, out_dir=Path(args.out_dir) if args.out_dir else None))
    print("\nCluster-bootstrap intervals over readers, per-image vs joint:")
    for r in pilot.agreement_table(p):
        print(f"{r['reference']:18s} {r['mode']:9s} agreement {100 * r['agreement']:.1f}% "
              f"({100 * r['agree_lo']:.1f} to {100 * r['agree_hi']:.1f}) kappa {r['kappa']:.3f} "
              f"({r['kappa_lo']:.3f} to {r['kappa_hi']:.3f})")
    print("\nPer-slot agreement with reader-cluster intervals (descriptive):")
    print("slot,n,per_image,per_image_lo,per_image_hi,joint,joint_lo,joint_hi")
    for r in pilot.slot_intervals(p):
        print(f"{r['slot']},{r['n']}," + ",".join(f"{r[k]:.6f}" for k in (
            "per_image", "per_image_lo", "per_image_hi", "joint", "joint_lo", "joint_hi")))


def cmd_joint_assignment(args):
    from periapical_mounting import joint

    print(joint.run(args.variant))


def cmd_sensitivity(args):
    from periapical_mounting import sensitivity

    print(sensitivity.run(args.variant))


def cmd_onnx_parity(_args):
    from periapical_mounting import serving

    print(serving.onnx_parity())


def cmd_latency(args):
    from periapical_mounting import serving

    print(serving.latency(args.repeats, args.threads))


def cmd_figures(_args):
    from periapical_mounting import figures

    print(figures.run())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="periapical_mounting", description=__doc__.strip().splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, func, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(func=func)
        return p

    p = add("split", cmd_split, "build the grouped split from a manifest (needs your manifest, not images)")
    p.add_argument("--config", default="region")
    p.add_argument("--manifest")
    p.add_argument("--out")

    p = add("train", cmd_train, "train one cross-validation fold or held-out run (needs images and a GPU)")
    p.add_argument("--config", default="region")
    p.add_argument("--mode", choices=["cv", "test"], required=True)
    p.add_argument("--arch", required=True)
    p.add_argument("--aug", choices=["aug", "noaug"], required=True)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id")
    p.add_argument("--batch", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--test-subdir", default="test", help="folder under EXPERIMENTS_DIR for held-out runs")
    _add_grouped_flag(p)

    p = add("run-matrix", cmd_run_matrix, "run a resumable grid of backbones, settings, folds and seeds")
    p.add_argument("--config", default="region")
    p.add_argument("--archs", default="")
    p.add_argument("--augs", default="noaug")
    p.add_argument("--seeds", default="")
    p.add_argument("--only", choices=["cv", "test", "all"], default="cv")
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--max-runs", type=int, default=0)
    p.add_argument("--test-subdir", default="test")
    _add_grouped_flag(p)

    p = add("aggregate", cmd_aggregate, "collect cross-validation runs into results/cv tables")
    p.add_argument("--config", default="region")
    p.add_argument("--out")

    p = add("export-results", cmd_export_results, "export held-out runs with neutral ids into results/")
    p.add_argument("--task", default="region", choices=["region", "quality"])
    p.add_argument("--variant", action="append", required=True, metavar="NAME=SUBDIR",
                   help="for example region_cv=runs, region=test or region_val_grouped=test_grouped (runs = cross-validation)")
    p.add_argument("--out")

    p = add("probabilities", cmd_probabilities, "softmax probabilities of a checkpoint for listed images (needs images)")
    p.add_argument("--rows", required=True, help="CSV with image_id and path columns")
    p.add_argument("--root")
    p.add_argument("--checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="convnext_tiny")
    p.add_argument("--config", default="region")

    add("check-env", cmd_check_env, "check packages, paths and the data layout")

    p = add("gradcam", cmd_gradcam, "Grad-CAM overlays of a held-out run (needs images and the pytorch-grad-cam package)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--config", default="region")

    add("cv-selection", cmd_cv_selection, "backbone selection statistics on the cross-validation (from results/)")
    add("heldout", cmd_heldout, "held-out macro-F1, group bootstrap and error structure (from results/)")

    p = add("pilot-agreement", cmd_pilot_agreement, "blind-pilot agreement, kappa and per-slot analysis (from results/)")
    p.add_argument("--variant", default="seed0", choices=["seed0", "val_grouped"])
    p.add_argument("--out-dir")

    p = add("joint-assignment", cmd_joint_assignment, "joint slot assignment on the pilot and on held-out pseudo-series (from results/)")
    p.add_argument("--variant", default="seed0", choices=["seed0", "val_grouped"])

    p = add("sensitivity", cmd_sensitivity, "repeated-radiograph and subset sensitivity of the pilot gain (from results/)")
    p.add_argument("--variant", default="seed0", choices=["seed0", "val_grouped"])

    add("onnx-parity", cmd_onnx_parity, "ONNX against PyTorch on the held-out set (needs images, checkpoint, ONNX file)")
    p = add("latency", cmd_latency, "CPU latency of the serving path per pilot series (needs pilot images and ONNX file)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)

    add("figures", cmd_figures, "draw the confusion-matrix and pilot figures (from results/)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
