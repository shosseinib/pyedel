"""Assemble a fresh static site from retained, independently built Sphinx releases."""

import argparse
import json
import re
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="directory of retained HTML builds")
    parser.add_argument("stable", help="release to serve directly at the site root")
    parser.add_argument("output", type=Path, help="new site directory")
    args = parser.parse_args()
    archive = args.archive.resolve()
    output = args.output.resolve()
    if output.is_relative_to(archive) or output.exists() or args.output.is_symlink():
        parser.error("output must be a new directory outside the archive")

    builds = {}
    for build in archive.iterdir():
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", build.name):
            parser.error(f"unexpected archive entry: {build.name}")
        if build.is_symlink() or any(path.is_symlink() for path in build.rglob("*")):
            parser.error(f"archive contains a symbolic link: {build.name}")
        index = build / "index.html"
        if not index.is_file() or (
            f'data-pyedel-release="{build.name}"'
            not in index.read_text(encoding="utf-8")
        ):
            parser.error(f"missing HTML release marker for {build.name}")
        if any((build / name).exists() for name in ("versions", "versions.json")):
            parser.error(f"expected a standalone Sphinx build for {build.name}")
        builds[build.name] = build

    if args.stable not in builds:
        parser.error("the chosen stable release must exist in the archive")
    ordered = sorted(
        builds, key=lambda value: tuple(map(int, value.split("."))), reverse=True
    )

    def ignore_private_build_files(_directory: str, names: list[str]) -> list[str]:
        return [name for name in names if name in {".buildinfo", ".doctrees"}]

    shutil.copytree(builds[args.stable], output, ignore=ignore_private_build_files)
    for release in ordered:
        shutil.copytree(
            builds[release],
            output / "versions" / release,
            ignore=ignore_private_build_files,
        )
    (output / "versions.json").write_text(
        json.dumps({"stable": args.stable, "versions": ordered}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / ".nojekyll").touch()


if __name__ == "__main__":
    main()
