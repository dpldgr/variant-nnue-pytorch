"""Check seeded PRP batch parity and optionally time the native loader."""

import argparse
import hashlib
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nnue_dataset
import variant


def scan(path, args, config, digest=None):
    start = perf_counter()
    provider = nnue_dataset.PrpSparseBatchProvider(
        args.feature, path, args.batch_size, config=config, num_workers=args.workers,
        seed=args.seed, prp_mode="buffered", prp_block_size=args.prp_block_size,
        prp_buffer_blocks=args.prp_buffer_blocks,
    )
    records = batches = 0
    try:
        for batch in provider:
            rows = len(batch[7])
            records += rows
            batches += 1
            if digest is not None:
                digest.update(struct.pack("<Q", rows))
                for tensor in batch:
                    digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    finally:
        provider.close()
    return records, batches, perf_counter() - start


def benchmark(paths, args, config, expected):
    repeats = args.benchmark_repeats or 1
    timings = [[] for _ in paths]
    order = list(range(len(paths)))
    for round_index in range(repeats):
        shift = round_index % len(paths)
        round_order = order[shift:] + order[:shift]
        if (round_index // len(paths)) % 2:
            round_order.reverse()
        for index in round_order:
            records, batches, seconds = scan(paths[index], args, config)
            if (records, batches) != expected:
                raise RuntimeError(f"{paths[index]}: unexpected record or batch count during timing")
            timings[index].append(seconds)
        completed = round_index + 1
        if repeats > 1 and (completed % 5 == 0 or completed == repeats):
            print(f"Timed {completed}/{repeats} rounds.", flush=True)

    for path, samples in zip(paths, timings):
        seconds = median(samples)
        rate = expected[0] / seconds
        if repeats == 1:
            print(f"{path.name}: {seconds:.3f} s, {rate:,.0f} records/s", flush=True)
        else:
            paired_change = median(100 * (run / baseline - 1)
                                   for run, baseline in zip(samples, timings[0]))
            print(f"{path.name}: median {seconds:.3f} s, {rate:,.0f} records/s, "
                  f"range {min(samples):.3f}–{max(samples):.3f} s, "
                  f"paired elapsed-time change vs {paths[0].name} {paired_change:+.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="original .dtx file")
    parser.add_argument("datasets", type=Path, nargs="+", help="matching .dtxz files")
    parser.add_argument("--variant-config", type=Path, required=True)
    parser.add_argument("--feature", default="HalfKAv2^")
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prp-block-size", type=int, default=16384)
    parser.add_argument("--prp-buffer-blocks", type=int, default=64)
    parser.add_argument("--benchmark", action="store_true", help="time a second pass over the warm files without hashing")
    parser.add_argument("--benchmark-repeats", type=int,
                        help="time this many warm passes per file in rotating order")
    args = parser.parse_args()
    if args.benchmark_repeats is not None and args.benchmark_repeats < 1:
        parser.error("--benchmark-repeats must be positive")
    torch.set_num_threads(1)
    config = variant.load_config(args.variant_config)
    expected_count = nnue_dataset.training_data_record_count(args.reference, config=config)
    expected = None
    paths = [args.reference, *args.datasets]
    for path in paths:
        digest = hashlib.sha256()
        records, batches, _ = scan(path, args, config, digest)
        actual = records, batches, digest.hexdigest()
        print(f"{path.name}: {records:,} records, {batches:,} batches, SHA-256 {actual[2]}", flush=True)
        if records != expected_count:
            parser.exit(1, f"{path}: expected {expected_count:,} records\n")
        if expected is None:
            expected = actual
        elif actual != expected:
            parser.exit(1, f"{path}: batches differ from {args.reference}\n")
    print("PASS: all batches match.", flush=True)

    if args.benchmark or args.benchmark_repeats is not None:
        try:
            benchmark(paths, args, config, expected[:2])
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
