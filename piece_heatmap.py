"""Create an interactive heatmap of the positions used in one full corpus traversal."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from variant import load_config


ROOT = Path(__file__).resolve().parent


def collector_path(explicit):
    if explicit is not None:
        return explicit.resolve(strict=True)
    name = "piece-heatmap-count.exe" if os.name == "nt" else "piece-heatmap-count"
    for directory in (ROOT, ROOT / "build", ROOT / "build" / "Release",
                      ROOT / "build" / "RelWithDebInfo"):
        path = directory / name
        if path.is_file():
            return path
    raise ValueError("Build the piece-heatmap-count target or give its path with --collector.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--variant-config", type=Path, required=True, help="Trainer variant.json")
    parser.add_argument("--output", type=Path, required=True, help="New HTML report")
    parser.add_argument("--collector", type=Path, help="Path to piece-heatmap-count")
    parser.add_argument("--record-bytes", type=int, default=72, help="Raw .bin record width (default: 72)")
    parser.add_argument("--raw-packedsfen", action="store_true",
                        help="Interpret a raw .bin as PackedSfen, including 136-byte datagen records")
    parser.add_argument("--piece-names", help="Comma-separated labels in trainer piece-type order")
    parser.add_argument("--ckpt-delta-library", type=Path, help="FSF decompressor DLL or shared library")
    parser.add_argument("--ckpt-delta-variant", help="Variant name for checkpoint-delta BINZ")
    parser.add_argument("--ckpt-delta-config", type=Path, help="FSF variant INI for checkpoint-delta BINZ")
    args = parser.parse_args()
    if bool(args.ckpt_delta_library) != bool(args.ckpt_delta_variant):
        parser.error("--ckpt-delta-library and --ckpt-delta-variant must be supplied together")
    if args.ckpt_delta_config is not None and args.ckpt_delta_library is None:
        parser.error("--ckpt-delta-config requires --ckpt-delta-library")
    if args.raw_packedsfen and args.corpus.suffix.lower() != ".bin":
        parser.error("--raw-packedsfen requires a .bin corpus")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        config = load_config(args.variant_config)
        names = [f"Type {i + 1}" for i in range(config.PIECE_TYPES)]
        if args.piece_names is not None:
            labels = [label.strip() for label in args.piece_names.split(",")]
            if len(labels) != config.PIECE_TYPES or not all(labels):
                parser.error(f"--piece-names requires {config.PIECE_TYPES} nonempty labels")
            names = [f"{i + 1}. {label}" for i, label in enumerate(labels)]
        command = [str(collector_path(args.collector)), str(args.corpus.resolve(strict=True))]
        command.extend(map(str, (config.FILES, config.RANKS, config.PIECE_TYPES, config.PIECE_COUNT,
                                 config.KING_SQUARES, int(config.USE_POCKETS), args.record_bytes,
                                 int(args.raw_packedsfen))))
        if args.ckpt_delta_library is not None:
            command.extend((str(args.ckpt_delta_library.resolve(strict=True)), args.ckpt_delta_variant,
                            str(args.ckpt_delta_config.resolve(strict=True)) if args.ckpt_delta_config else ""))
        template = (ROOT / "tools" / "piece_heatmap.html").read_text(encoding="utf-8")
        print(f"Scanning {args.corpus.name} …", flush=True)
        counts = json.loads(subprocess.check_output(command, encoding="utf-8"))
        dataset = counts | {"files": config.FILES, "ranks": config.RANKS, "pieces": names,
                            "corpus": args.corpus.name}
        # Protect the script element even if a user-supplied label contains markup.
        data = json.dumps(dataset, separators=(",", ":")).replace("<", "\\u003c")
        with args.output.open("x", encoding="utf-8") as output:
            output.write(template.replace("<!--DATA-->", data, 1))
        print(f"Wrote {args.output} with {counts['positions']:,} positions")
        return 0
    except subprocess.CalledProcessError:
        return 1
    except (OSError, ValueError) as error:
        print(f"piece_heatmap.py: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
