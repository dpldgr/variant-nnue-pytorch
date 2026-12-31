# BINZ v0.9.2

`binz-convert` compresses headerless, fixed-width `.bin` records without changing their bytes or order. Set the input record width with `--record-bytes N`, from 1 through 255 bytes. The converter records that width in the BINZ frame header. The input size must be a multiple of the record width.

```powershell
.\binz-convert.exe .\input.bin .\output.binz
```

The defaults are 16,384 records per batch, 72 bytes per record, and zstd level 19. Use `--record-bytes 136` for PackedSfen from a `largedata=yes` build. Set the block size with `--block-records N` and compression with `--level N`. Negative levels are supported down to −128. The output path must be new.

The trainer currently decodes the 72-byte and 136-byte PackedSfen layouts, both for king-anchored and kingless variants. Training with another record layout requires a decoder for that layout.

Build from the source checkout with `cmake --build <build-directory> --target binz-convert` after configuring CMake.

## Train from BINZ

The generic loader reads fixed-width PackedSfen (type `0x0001`) and FSF checkpoint replay (type `0x0002`). Use `--data-loader prp --prp-mode buffered` for the block and position permutations. The buffered loader tops up its shuffle window across short physical blocks and emits the remaining positions at the end of each epoch.

Replay requires FSF variant rules matching datagen. The library build must accommodate
the variant's files, ranks, and piece types. Its internal square stride can differ from datagen's.

```sh
cmake -S . -B build -DFSF_REPLAY_SOURCE=/path/to/variant-nnue-tools
cmake --build build --config Release --target training_data_loader binz_replay
```

Use `-DFSF_REPLAY_LARGEBOARDS=ON` for variants that require the larger board. Put the rebuilt training data loader beside `nnue_dataset.py`. In `train.py` pass `--replay-library PATH --replay-variant NAME` and, for a custom variant, `--replay-config PATH`. In the pipeline, `--binz-record-type replay --replay-library PATH` selects replay and passes the generation's variant and INI to the trainer. The pipeline's default record type is `packedsfen`.

The reader always checks the header and index CRC-32C. Pass `--binz-verify-checksum` to check Zstd payload checksums during training. To check the container, every block's payload checksum and its record count ahead of training, build and run `binz-validate CORPUS.binz`.

## Time standard-chess training

Place the BINZ-capable loader beside `nnue_dataset.py`, and run from the trainer root with the standard-chess `variant.json`.

```powershell
python .\scripts\benchmark_training.py ..\chess.bin ..\chess.019.binz `
    --epochs 2 --device cuda --threads 4 --num-workers 4 `
    --output .\runs\chess-binz-timing\training-timing.csv
```

The benchmark uses the regular NNUE model, sigmoid score targets and buffered PRP with a shared seed. It reads every position once per epoch and reports training time and loss. The first source supplies one untimed warm-up. Both measured runs start with fresh model and optimizer state. The benchmark skips validation and checkpoint writes.

To compare the existing sequential loader on raw BIN against buffered PRP on BINZ, pass one loader per file in the same order:

```powershell
python .\scripts\benchmark_training.py ..\chess.bin ..\chess.019.binz `
    --loaders sequential prp --epochs 20 --device cuda --threads 4 --num-workers 4 `
    --output .\runs\chess-sequential-vs-prp\training-timing.csv
```

In sequential mode the benchmark reopens the finite source at the start of each epoch. The native reader walks records in file order, and with multiple feature workers the existing sequential loader may deliver neighboring batches in worker completion order. The CSV identifies the loader used for each run.

## Frame structure

All multibyte integers are little-endian. Files may contain bytewise-concatenated frames.

| Header offset | Bytes | Value |
| ---: | ---: | --- |
| 0 | 4 | Magic `FD 08 79 93` |
| 4 | 2 | Unsigned record type |
| 6 | 8 | Unsigned retained position count |
| 14 | 4 | Unsigned maximum retained positions per block |
| 18 | 1 | PackedSfen record bytes or replay ID widths |
| 19 | 1 | Signed Zstd compression level |

The 20-byte header is followed by one 8-byte frame-relative offset per block and an 8-byte offset to the trailer. The header and index are followed by their 4-byte CRC-32C. Each indexed payload is an independent Zstd frame containing its content size and checksum. The BINZ frame ends with `EB 69 B8 7E`.

### Checkpoint replay moves

For replay, the high nibble of byte 18 gives the square ID width minus one,
and the low nibble gives the piece ID width minus one. A zero width byte
identifies the retired development format containing native FSF moves.

The decompressed block starts with a little-endian 32-bit move count.
The move stream follows and uses consecutive bits, least significant bit
first. An 8-bit tag gives the move kind in bits 0–3 and the presence of
piece and auxiliary fields in bits 4 and 5. Bits 6 and 7 are clear.
The kinds from 0 through 10 are normal, en passant, castling, promotion,
drop, piece promotion, piece demotion, pass, wall drop, Cambodian king
leap, and Cambodian fers leap.

Squares use variant-local rank-major order and are stored origin first.
Castling stores the castler origin followed by the rook origin. A pass
has no fields, a drop has only a destination, and a wall drop has only a
wall square. Piece IDs use the lexicographic order of the variant's white
piece symbols. An auxiliary field stores a pocket piece ID on a drop
or a gate or wall square on other moves. The stream pads its final
byte with zero bits. The exclusion bitmap, game-start bitmap, retained
scores, outcomes, and optional FEN checkpoint follow in that order.

## Compare PackedSfen with checkpoint-delta decompression

In Fairy-Stockfish, run `generate_training_data` with `data_format dual`.
This produces `NAME.bin` and `NAME.binz` in the same run from the same
retained positions. The extra search settings are the same as for regular
datagen. Leave `save_every` at its default for one output pair and use a
fresh `output_file_name`. Dual mode requires a single-board variant, startpos,
and pieces and positions that fit the build's PackedSfen record size.

For example, after loading the variant and selecting `metal-chess-ext`:

```text
generate_training_data depth 2 count 32768 seed 42 data_format dual output_file_name metal-dual block-size 4096 zstd-level 1
```

Build the comparison tool with `cmake --build build --target binz-compare`.
Pass the fields from the variant JSON in the order shown by the tool's usage,
followed by the matching FSF decompressor library, variant name, and INI:

```text
binz-compare metal-dual.bin metal-dual.binz 72 8 8 6 32 1 0 fsf-12x10-p64.dll metal-chess-ext metal-chess.ini
```

Use `72` for an engine built with `largedata=no` and `136` with
`largedata=yes`. For a paired training run, use the 72-byte build where
PackedSfen fits. The trainer's raw `.bin` input uses the compact record
decoder at width 136. To train from the 136-byte PackedSfen output, first
wrap it using `binz-convert --record-bytes 136`.

The utility checks every record in order. It compares the decoded pieces,
hands, king squares, side to move, ply, score, and outcome. The first differing
record identifies the field and the BINZ block. The PackedSfen PV move and
the moves stored for decompression serve different purposes and are excluded
from the comparison.
