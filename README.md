# Variant NNUE trainer

This is the chess variant NNUE training code for [Fairy-Stockfish](https://github.com/ianfab/Fairy-Stockfish). See the documentation in the [wiki](https://github.com/fairy-stockfish/variant-nnue-pytorch/wiki) for more details on the training process and [join our discord](https://discord.gg/FYUGgmCFB4) to ask questions. This project is derived from the [trainer for standard chess](https://github.com/glinscott/nnue-pytorch) used for official Stockfish.

# Setup

A [CUDA capable GPU](https://developer.nvidia.com/cuda-gpus) is strongly recommended.
Note: you don't need to download the CUDA Toolkit

Training on CPU only is also possible (see below), but much slower. In that case CuPy is not required,
and you can use requirements-CPU.txt instead of requirements.txt.

#### Package dependencies

At least Python 3.9 needed.

```
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

PyTorch with CUDA 11.8 will be automatically installed, along with the matching CuPy version
If your GPU is CUDA 12.8 capable you can use requirements-CUDA128.txt instead of requirements.txt

#### Build the fast DataLoader
On this branch, install the prebuilt library for your platform beside
`nnue_dataset.py`; no per-variant compilation is needed. The commands below are
for development builds and require a C++17 compiler and CMake.

Windows:
```
compile_data_loader.bat
```

Linux/Mac:
```
sh compile_data_loader.bat
```

# Runtime variant configuration

The `generic_data_loader` branch uses one prebuilt native library and a JSON
configuration instead of rebuilding the library for each variant. Install the
matching Windows DLL, Linux `.so` or macOS `.dylib` beside `nnue_dataset.py`.
CMake/compiler tools are needed only for development builds.

```sh
python train.py train.bin val.bin --variant-config configs/metal-chess.json --data-loader prp
```

The default is `variant.json`; new checkpoints retain their configuration.
Existing loader options and NNUE file format are preserved. See
[generic loader usage, conversion and development notes](docs/generic_loader.md).
Do not overwrite the new runtime `variant.py` module with generated constants.

# Train a network

```
source env/bin/activate
python train.py train_data.bin val_data.bin
```

## Resuming from a checkpoint
```
python train.py --resume_from_checkpoint <path> ...
```

## Checkpoint selection

By default, keep the **10 checkpoints with the lowest epoch training loss**,
plus `last.ckpt` for resuming. The `train_loss_epoch` metric averages losses over
all positions in the epoch, weighting partial batches by their actual size.
The existing `train_loss` step curve is retained. Validation can be disabled
(`--limit_val_batches 0`) without affecting checkpoint selection.

Use `--every-n-epochs N` to set the checkpoint interval (default `1`).
For example, `--every-n-epochs 2 --save-top-k -1` keeps checkpoints from epochs
2, 4, 6, and so on. `--save-top-k` controls how many scheduled checkpoints to
keep. Setting either option to `0` keeps only `last.ckpt`, which is updated
at the end of every epoch. These settings apply to both loaders and all score targets.

## Score targets

`--score-target` selects how the training score is converted to the evaluation
target. It is independent of `--data-loader`, and works with both readers:

```bash
python train.py train_data.bin val_data.bin --data-loader prp \
    --score-target linear-invlog --score-target-scale 64 \
    --no-smart-fen-skipping --random-fen-skipping 0
```

New runs default to `sigmoid`, the unchanged `sigmoid(score / 410)` expression.
The other modes expect game-theoretic records: a draw is score 0, and a decisive
score is signed `(32000 - DTM)`, with DTM in plies. Scores outside +/-32000 are
treated as terminal results (DTM 0). They are not centipawn target mappings.

For all DTM modes, the winning target starts at 1 and approaches 0.6; the losing
target is its complement, starting at 0 and approaching 0.4. Draws stay at 0.5.
Shorter wins and longer survival therefore remain preferable under the existing
engine evaluation convention. The prediction sigmoid, MSE loss, `--lambda`
result blending, NNUE architecture and exported format are unchanged.

Let `x = DTM / T`, with `--score-target-scale T` defaulting to **64 plies**.
These are the report's curves, scaled to the same initial winning-target slope
of `-0.2/T`:

| Mode | Winning target |
|---|---|
| `sigmoid` | Existing `sigmoid(score / 410)`; T is unused |
| `tanh` | `1 - 0.4*tanh(x/2)` |
| `a-law` | `1 - 0.4*C_A(z)`; bounded-input A-law below |
| `mu-law` | `1 - 0.4*C_mu(z)`; bounded-input mu-law below |
| `linear-invlog` | `1 - 0.2*x` for x <= 1, then `0.6 + 0.2/(1+log(x))` |
| `linear-exp` | `1 - 0.2*x` for x <= 1, then `0.6 + 0.2*exp(-(x-1))` |
| `linear-recip` | `1 - 0.2*x` for x <= 1, then `0.6 + 0.2/x` |

The A-law mode uses `A = 87.6`, `z = x/(x + 2*A/(1+log(A)))`, and
`C_A(z) = A*z/(1+log(A))` for z <= 1/A, otherwise
`C_A(z) = (1+log(A*z))/(1+log(A))`. The mu-law mode uses `mu = 255`,
`z = x/(x + 2*mu/log(1+mu))`, and `C_mu(z) = log(1+mu*z)/log(1+mu)`.
These bounded-input adaptations do not require a maximum DTM for normalization.
The three `linear-*` curves have matching values and slopes at x=1. A-law is
exactly linear in its initial z interval, approximately linear in DTM.

Each DTM mapping is precomputed once on initialization into a 65,536-entry,
float32 lookup table (256 KiB) covering the current signed-16-bit score format.
The buffer moves to the training device with the model and is not part of the
learned weights or checkpoint state_dict. Training batches perform only lookup;
the default sigmoid keeps its original expression. The continuous curve code
is separate from this record-format adapter for future score representations.

Checkpoints and `.pt` models retain the chosen mapping and scale. Omit the flags
when resuming to inherit them, or pass flags explicitly to change the objective.
Legacy checkpoints with no target settings default to sigmoid unless overridden.
An inference-only `.nnue` does not store training-target settings.

Only Python changed for this feature; no data-loader library rebuild is needed.
Run `python -m unittest discover -s tests -p test_score_targets.py -v` for the
target, loss, checkpoint and serialization tests.

## Training record size

`--record-bytes N` sets the width of headerless `.bin` records, from **7 through
144**, with a default of **72**. It applies to both training and validation
files, with either `--data-loader` mode. BINZ reads its record type and width from each frame header.
Rebuild the existing data-loader library to enable the new sizes.

```bash
python train.py metal-3p-7.bin metal-3p-7.bin --data-loader prp \
    --record-bytes 7 --no-smart-fen-skipping --random-fen-skipping 0
```

- **72 bytes** keeps the existing `PackedSfenValue` layout and default reader.
- **Other sizes** use the compact tablebase profile in
  [`lib/compact_training_record.h`](lib/compact_training_record.h). It stores
  placement, side to move, signed 16-bit score and WDL. There are two explicit
  Kings, no hands, castling or en-passant rights, and no game history. Decoding
  supplies zero move/rule50 and placeholder game ply/fullmove 1.

The compact encoder chooses sparse square/type fields or an occupancy bitmap
per record, whichever supports the placement at the selected width. With an
8x8/five-non-King-type schema, 7 bytes hold up to four pieces including Kings;
on 4x3 the same width holds six pieces. Capacity depends on the **configured**
geometry and piece types, not only the selected material. A width that cannot
hold the position is rejected, rather than truncating data. Existing 8-byte
exports with at most 64 cells/eight non-King types remain byte compatible.

Use the matching Fairy-Stockfish exporter, for example:

```text
mate-table pieces {K,N,k} export metal-3p-7.bin entrysize 7
```

Files remain headerless. Select the actual record width explicitly, and compile
`variant.h` for the same board geometry, dense piece-type ordering and sufficient
`PIECE_COUNT`. There is no format autodetection. Do not mix widths or schemas in
one file; changing the width requires decoding/re-encoding, not padding or
truncating existing records. The 72-byte option always means the original
format, not a 72-byte compact record. For headerless `.bin`, `--record-bytes 136`
selects compact records. The BINZ trainer reader decodes 72-byte and 136-byte
PackedSfen records for both king-anchored and kingless variants. The
[`binz-convert`](docs/binz.md) tool accepts record widths from 1 through 255 bytes.
BINZ also supports FSF checkpoint replay. See [BINZ training and tooling](docs/binz.md).
DTXZ stores compressed mate-distance records.

PRP checkpoints retain the width for reference. A lossless conversion preserving
the record count and order can resume with a different `--record-bytes`; supply
the new width explicitly. Existing PRP checkpoints remain compatible. The
backend owns byte offsets and decoding; the permutation still operates only on
logical record indices, allowing other storage formats to be added later.

## Training record order

`--data-loader sequential` is the default and preserves the existing reader,
cyclic batching, filtering options and `--epoch-size` behavior (20,000,000 by
default). Validation continues to use that sequential pipeline in both modes.

To shuffle records as they are read, without rewriting the dataset:

```bash
python train.py train_data.bin val_data.bin --data-loader prp
```

Rebuild or install the **ABI 2** generic data-loader library after updating;
there is no additional library. PRP now defaults to buffered disk access:

- Divide the file into contiguous blocks of **16,384 records**.
- Select **64 blocks** with an outer PRP and bulk-read them in file order.
- Apply an inner PRP across all actual records in that buffer, mixing positions
  across blocks before forming training batches.

At 72 bytes/record this uses a 72 MiB raw-record buffer. Adjust it with
`--prp-block-size N` (records/block) and `--prp-buffer-blocks N`. This is separate
from `--batch-size`; smaller records use proportionally less buffer memory.
The short last disk block is shuffled normally and only its actual records are
read. Training batches span buffer boundaries; only the epoch's final batch can
be short. Buffers are reused, with no decoded board allocation per record.

This is a hierarchical shuffle: records mix across a selected group rather than
the entire dataset at once. Groups and their permutations change each epoch.
Use `--prp-mode global` to reproduce the original global per-record PRP for
comparison, or `--prp-mode buffered` to select bulk reads explicitly.

Both modes use six-round Feistel permutations with cycle walking and visit every
source record exactly once per epoch. `--seed` and the epoch determine the order.
Feature workers may finish out of order, but their batches are delivered in
permutation order, independent of `--num-workers`.

One PRP epoch is one complete dataset traversal. The final batch can be smaller;
it never wraps into the next epoch. Omit `--epoch-size` for automatic counting,
or supply the actual record count. Other values are rejected in PRP mode.
Filtering/skipping remain available and run after record selection: skipped
records are visited but not trained on. PRP defaults to no smart skipping and
random skipping of 0; sequential retains smart skipping and random skipping of
3. Use `--smart-fen-skipping` or `--random-fen-skipping N` to opt into skipping
with PRP. These settings also apply to the sequential validation reader.
Trainer limits such as `--limit_train_batches` can deliberately interrupt a
traversal.

PRP epochs are finite iterable datasets whose batch count depends on filtering;
the trainer may therefore display an unknown batch total. Fractional batch limits
that require a known total are not supported by Lightning for this loader; use
an integer batch limit for debugging. This first implementation supports a single
trainer process (CPU or GPU), with native worker threads for feature extraction.

Epoch-boundary checkpoints save the next permutation epoch and its configuration.
Resume with the same dataset contents, seed, batch size, features and filtering
settings. Omitted PRP mode/block/buffer options inherit checkpoint settings;
old checkpoints inherit their original `global` mode. To switch an existing run
to bulk reads, explicitly add `--prp-mode buffered`. Explicit block/buffer changes
also apply from the next complete epoch. `--num-workers` may change.
Mid-epoch checkpoints are rejected on resume
instead of silently skipping the remainder. A sequential checkpoint has no PRP
state; `--resume-from-model` can initialize weights for a new PRP run instead.

Record ordering uses logical indices through `IndexedTrainingDataSource`.
The initial `.bin` backend owns file sizing, fixed-width offsets and decoding,
using the selected record width and runtime variant schema. Future variable-size
or compressed backends can implement indexed lookup without changing the PRP,
epoch or batching layers. Malformed, empty and unsupported files are rejected.

Native and Python regression tests:

```bash
cmake -S . -B build -DBUILD_PRP_TESTS=ON
cmake --build build --parallel 2 --target install
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests -p 'test_prp_*.py' -v
python -m unittest discover -s tests -p test_record_bytes.py -v
```

## Training on GPU
```
python train.py --gpus 1 ...
```

## Training on CPU
```
python train.py --accelerator cpu --batch-size 1024 --threads 8 ...
```
Without a GPU (or without CuPy) the feature transformer falls back to a pure PyTorch implementation.

`scripts/cpu_smoke_test.sh <path to variant-nnue-tools stockfish>` runs the whole workflow (data generation, CPU training,
serialization, loading the net in the engine) on a tiny data set in about a minute. CI runs it on every push.
## Feature set selection
By default the trainer uses a factorized HalfKAv2 feature set (named "HalfKAv2^")
If you wish to change the feature set used then you can use the `--features=NAME` option. For the list of available features see `--help`
The default is:
```
python train.py ... --features="HalfKAv2^"
```

# Logging

```
pip install tensorboard
tensorboard --logdir=logs
```
Then, go to http://localhost:6006/


### DTX distance training files

The generic loader supports `.dtx` files exported by `mate-table`, using the
file header to determine the fixed stride. Existing `.bin` encoding and
`--record-bytes` behaviour are unchanged. See [DTX format and usage](docs/dtx-format.md).

## Quick Starter

Use `--features A` to train Quick Starter. It uses two 256-channel perspectives
with a shared transformer and eight direct output heads by default on this
branch. The standard FSF on-board piece-count selector picks the head. Use
`--quick-heads 1` in `train.py` to train the original single-head network.
Board features include both colours of every piece type. Hands use one active
feature per copy in hand.

The default activation is SCReLU. Pass `--activation crelu` to test CReLU.
The checkpoint records the activation and head count, and the exporter
preserves both. Existing Quick Starter checkpoints without a head count are
treated as single-head models. Export
with the same variant JSON used for training:

```sh
python serialize.py checkpoint.ckpt borderlands-quick.nnue \
    --features A --variant-config variant.json
```

Load eight-head models with an engine built from `rtbbdg_nnue_a_8h`. Use the
variant name as the filename prefix, as with the existing NNUE models.

## Training-position heatmap

`piece_heatmap.py` writes a self-contained HTML report with filters for piece type,
colour and on-board piece count. Each retained record contributes once, the same
positions used in a full PRP epoch with smart and random skipping disabled. Each
square shows the fraction of the selected positions occupied by that piece and
colour. Pockets are excluded from the piece-count filter.

Build the `piece-heatmap-count` target and pass the same variant JSON used for
training.

```sh
cmake -S . -B build
cmake --build build --target piece-heatmap-count --config Release
python piece_heatmap.py corpus.binz --variant-config variant.json --output heatmap.html
```

For checkpoint-delta BINZ, also pass the same `--ckpt-delta-library`,
`--ckpt-delta-variant`, and optional `--ckpt-delta-config` used for training.
Raw `.bin` files use the trainer's record layout and `--record-bytes` (default
72). Add `--raw-packedsfen --record-bytes 136` for 136-byte raw PackedSfen
output. Use `--collector` if the native executable is in a different directory.
Variant JSON provides numeric piece IDs. Supply `--piece-names` as a
comma-separated list in trainer piece-type order to label them.
