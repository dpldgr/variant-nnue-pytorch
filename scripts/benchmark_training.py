"""Time full training epochs on equivalent datasets with the regular NNUE model."""

import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
import model
import nnue_dataset
import variant


class TimedEpochs(pl.Callback):
    def __init__(self, path, loader, device, records, writer, stream):
        self.path = path
        self.loader = loader
        self.device = device
        self.expected = records
        self.writer = writer
        self.stream = stream
        self.times = []

    def on_train_epoch_start(self, trainer, pl_module):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.records = 0
        self.start = perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.records += batch[0].shape[0]

    def on_train_epoch_end(self, trainer, pl_module):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = perf_counter() - self.start
        if self.records != self.expected:
            raise RuntimeError(f"{self.path}: read {self.records:,} of {self.expected:,} positions")
        if self.writer is None:
            return
        self.times.append(seconds)
        epoch = trainer.current_epoch + 1
        loss = trainer.callback_metrics["train_loss_epoch"].item()
        self.writer.writerow((self.path.name, epoch, self.records, seconds, self.records / seconds, loss, self.loader))
        self.stream.flush()
        print(f"{self.path.name} epoch {epoch}/{trainer.max_epochs}: {seconds:.3f} s, loss {loss:.8g}", flush=True)


def run_epochs(args, dataset, feature_set, device, epochs, timing):
    pl.seed_everything(args.seed)
    net = model.NNUE(feature_set=feature_set)
    trainer = pl.Trainer(
        accelerator=device.type, devices=[device.index or 0] if device.type == "cuda" else 1,
        max_epochs=epochs, callbacks=[timing], logger=False, enable_checkpointing=False,
        enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0,
    )
    trainer.fit(net, DataLoader(dataset, batch_size=None))


def make_dataset(args, path, loader, feature_set, device, config):
    options = dict(num_workers=args.num_workers, device=device, config=config)
    if loader == "sequential":
        dataset = nnue_dataset.SparseBatchDataset(feature_set.name, str(path), args.batch_size, cyclic=False, **options)
        return dataset, nnue_dataset.training_data_record_count(path, config=config)
    dataset = nnue_dataset.PrpBatchDataset(feature_set.name, str(path), args.batch_size, seed=args.seed, **options)
    return dataset, dataset.record_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+", help="Equivalent files, starting with the warm-up source")
    parser.add_argument("--output", type=Path, required=True, help="New CSV file for per-epoch results")
    parser.add_argument("--variant-config", type=Path, help="Defaults to the trainer's standard-chess variant.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loaders", nargs="+", choices=("sequential", "prp"),
                        help="One loader per input file, in the same order (default: PRP for every input)")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.num_workers, args.batch_size) < 1:
        parser.error("Epoch, thread, worker and batch counts must be positive")
    loaders = args.loaders or ["prp"] * len(args.datasets)
    if len(loaders) != len(args.datasets):
        parser.error("--loaders needs one entry per input file")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Use --device cpu or select an available CUDA device")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    config = variant.load_config(args.variant_config) if args.variant_config else variant.default_config()
    feature_set = features.get_feature_set_from_name("HalfKAv2^", config)
    datasets, counts = zip(*(make_dataset(args, path, loader, feature_set, device, config)
                            for path, loader in zip(args.datasets, loaders)))
    records = counts[0]
    if any(count != records for count in counts):
        parser.error("Timing inputs must contain the same number of positions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "epoch", "records", "seconds", "positions_per_second", "loss", "loader"))
        warmup = TimedEpochs(args.datasets[0], loaders[0], device, records, None, None)
        print(f"One untimed warm-up epoch on {args.datasets[0].name} ({loaders[0]})", flush=True)
        run_epochs(args, datasets[0], feature_set, device, 1, warmup)
        if loaders[0] == "prp":
            datasets[0].next_epoch = 0
        for path, loader, dataset in zip(args.datasets, loaders, datasets):
            timing = TimedEpochs(path, loader, device, records, writer, stream)
            print(f"Timing {args.epochs} epochs on {path.name} ({loader}, {records:,} positions per epoch)", flush=True)
            run_epochs(args, dataset, feature_set, device, args.epochs, timing)
            total = sum(timing.times)
            print(f"{path.name}: {total:.3f} s total, {median(timing.times):.3f} s median epoch, "
                  f"{records * args.epochs / total:,.0f} positions/s", flush=True)
    print(f"Timing CSV: {args.output}")


if __name__ == "__main__":
    main()
