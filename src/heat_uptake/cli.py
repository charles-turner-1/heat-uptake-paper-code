"""Command-line entry point used by the pixi tasks (`heat-uptake --help`)."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

from heat_uptake import config

FIGURES = ("fig01", "fig02_03", "fig04", "fig05_06", "fig07")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="heat-uptake", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download and verify GLODAPv2.2023")

    build = sub.add_parser("build-store", help="decompose, fit trends and write the Zarr store")
    build.add_argument(
        "--products", nargs="+", default=list(config.PRODUCTS), choices=config.PRODUCTS
    )
    build.add_argument("--workers", type=int, default=None)
    build.add_argument("--no-example-cell", action="store_true")

    fig = sub.add_parser("figure", help="make one paper figure")
    fig.add_argument("name", choices=FIGURES)

    sub.add_parser("numbers", help="Table 1 and every number quoted in the text")

    cmp_ = sub.add_parser("compare", help="column heating against published estimates (alpha_T)")
    cmp_.add_argument("--workers", type=int, default=None)

    beta = sub.add_parser("beta", help="checks of the beta_T and beta_S approximations")
    beta.add_argument("--workers", type=int, default=None)

    pub = sub.add_parser("publish-store", help="copy the local store to Arraylake")
    pub.add_argument("--repo", default=config.ARRAYLAKE_REPO)
    pub.add_argument("--tag", default=None, help="tag the commit, e.g. paper-v1")
    pub.add_argument("--groups", nargs="+", default=None)

    args = parser.parse_args(argv)
    if args.command == "download":
        from heat_uptake.inputs import download_glodap

        print(download_glodap())
    elif args.command == "build-store":
        from heat_uptake.store import build_store

        build_store(args.products, workers=args.workers, example_cell=not args.no_example_cell)
    elif args.command == "figure":
        module = importlib.import_module(f"heat_uptake.figures.{args.name}")
        for path in module.main(config.figures_dir()):
            print(path)
    elif args.command == "numbers":
        from heat_uptake.numbers import main as numbers_main

        for path in numbers_main(config.output_dir()):
            print(path)
    elif args.command == "beta":
        from heat_uptake.beta_checks import main as beta_main

        for path in beta_main(config.output_dir(), workers=args.workers):
            print(path)
    elif args.command == "compare":
        from heat_uptake.compare import main as compare_main

        for path in compare_main(config.output_dir(), workers=args.workers):
            print(path)
    elif args.command == "publish-store":
        from heat_uptake.remote import GROUPS, publish

        snapshot = publish(args.repo, groups=tuple(args.groups or GROUPS), tag=args.tag)
        print(f"{args.repo}: committed {snapshot}" + (f", tagged {args.tag}" if args.tag else ""))


if __name__ == "__main__":
    main()
