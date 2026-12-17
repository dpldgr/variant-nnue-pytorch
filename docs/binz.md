# BINZ converter

`binz-convert` compresses headerless, fixed-width `.bin` records without changing their bytes or order. Set the input record width with `--record-bytes N`, from 1 through 255 bytes. The converter records that width in the BINZ footer. The input size must be a multiple of the record width.

```powershell
.\binz-convert.exe .\input.bin .\output.binz
```

The defaults are 16,384 records per batch, 72 bytes per record, and zstd level 19. Use `--record-bytes 136` for PackedSfen from a `largedata=yes` build. Set the block size with `--block-records N` and compression with `--level N`. Negative levels are supported down to −128. The output path must be new.

The trainer currently decodes the 72-byte and 136-byte PackedSfen layouts, both for king-anchored and kingless variants. Training with another record layout requires a decoder for that layout.

Build from the source checkout with `cmake --build <build-directory> --target binz-convert` after configuring CMake.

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

## BINZ version 1

The file consists of batch payloads, an offset table, and a 19-byte footer. All multibyte integers are little-endian.

| Footer offset | Bytes | Value |
| ---: | ---: | --- |
| 0 | 4 | ASCII `BINZ` |
| 4 | 1 | Version `1` |
| 5 | 8 | Unsigned record count |
| 13 | 4 | Unsigned records per batch |
| 17 | 1 | Unsigned bytes per record |
| 18 | 1 | Signed zstd compression level |

The number of batches is the record count divided by records per batch, rounded up. The offset table has one unsigned 8-byte offset per batch, followed by the end of the payload area. Offsets are relative to the start of the file. The first offset is zero. An empty input has just the zero end offset.

For each batch, the difference between consecutive offsets is its stored size. Its decoded size follows from the record count, batch size and record width. If the sizes match, the payload is raw. A smaller payload is the sequence of standard zstd blocks from a single frame, including their 3-byte block headers. Each frame is compressed without a dictionary or checksum. To decode, prepend a standard single-segment zstd frame prefix with the decoded batch size as its frame content size. Batches are independent and the short final batch uses its actual decoded size.
