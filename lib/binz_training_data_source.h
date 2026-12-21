#pragma once
#include "binz_frame.h"
#include "binz_replay_library.h"
#include "binz_replay_wire.h"
#include "indexed_data_source.h"
#include <cstring>
#include <fstream>
#include <limits>
#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#undef ZSTD_STATIC_LINKING_ONLY

namespace training_data {
class BinzTrainingDataSource final : public IndexedTrainingDataSource {
    struct Frame {
        Index count, block_size, block_count;
        unsigned type, width;
        Index observed_records = 0, observed_blocks = 0;
    };
    struct Block {
        Index offset, length;
        std::size_t frame;
        Index count = 0;
    };
    struct ReplayFields {
        std::size_t moves, count;
        const std::uint8_t *excluded, *starts, *scores, *results, *fen;
    };

    std::ifstream file;
    VariantPtr cfg;
    BinzOptions options;
    std::vector<Frame> frames;
    std::vector<Block> blocks;
    Index total = 0, cached = std::numeric_limits<Index>::max();
    std::vector<Index> record_starts;
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> codec{ZSTD_createDCtx(), ZSTD_freeDCtx};
    std::unique_ptr<ReplayLibrary> replay;
    std::vector<std::uint8_t> stored, decoded;
    std::vector<std::uint16_t> replay_rows;
    std::vector<bin::TrainingDataEntry> entries;
    std::unique_ptr<bin::BatchStorage> packed_rows, buffered_rows;
    std::vector<bin::TrainingDataEntry> buffered;
    bin::BatchStorage single;

    static std::size_t zstd(std::size_t result) {
        if (ZSTD_isError(result))
            throw std::runtime_error(std::string("BINZ Zstd: ") + ZSTD_getErrorName(result));
        return result;
    }

    void read(Index at, std::uint8_t *bytes, std::size_t size) {
        if (size > std::uint64_t(std::numeric_limits<std::streamsize>::max()))
            throw std::length_error("BINZ read exceeds stream size");
        file.seekg(std::streamoff(at));
        if (!file.read(reinterpret_cast<char *>(bytes), std::streamsize(size)))
            throw std::runtime_error("Truncated BINZ frame");
    }

    void load_index(Index length) {
        for (Index offset = 0; offset < length;) {
            if (length - offset < 36)
                throw std::runtime_error("Truncated BINZ v0.9.1 frame");
            std::array<std::uint8_t, binz::header_size> header;
            read(offset, header.data(), header.size());
            if (!std::equal(binz::magic.begin(), binz::magic.end(), header.begin()))
                throw std::runtime_error("Expected BINZ v0.9.1 frame magic");
            const auto type = unsigned(binz::get(header.data() + 4, 2));
            const auto count = binz::get(header.data() + 6, 8);
            const auto block_size = binz::get(header.data() + 14, 4);
            const auto width = unsigned(header[18]);
            if (!block_size || count > std::numeric_limits<Index>::max() - total)
                throw std::runtime_error("Invalid BINZ frame position count");
            if (type == binz::replay && !width)
                throw std::runtime_error("Native replay records must be regenerated with portable datagen");
            if ((type == binz::packedsfen && !width) || (type != binz::packedsfen && type != binz::replay))
                throw std::runtime_error("Unsupported BINZ record type or width");
            std::array<std::uint8_t, 8> word;
            read(offset + header.size(), word.data(), word.size());
            const auto first_payload = binz::get(word.data(), 8);
            if (first_payload < 32 || first_payload > length - offset - 4 || (first_payload - 32) % 8)
                throw std::runtime_error("Invalid BINZ index extent");
            const auto n = (first_payload - 32) / 8;
            if (n > count || n < count / block_size + (count % block_size != 0)
                || n > blocks.max_size() - blocks.size() || (!n && first_payload != 32))
                throw std::runtime_error("Invalid BINZ block count");
            if (first_payload - header.size() > std::numeric_limits<std::size_t>::max())
                throw std::length_error("BINZ index exceeds addressable memory");
            std::vector<std::uint8_t> index(std::size_t(first_payload - header.size()));
            read(offset + header.size(), index.data(), index.size());
            const auto crc = binz::crc32c(binz::crc32c(0xffffffffu, header.data(), header.size()),
                                         index.data(), index.size() - 4) ^ 0xffffffffu;
            if (crc != binz::get(index.data() + index.size() - 4, 4))
                throw std::runtime_error("BINZ header/index CRC-32C mismatch");
            const auto end = binz::get(index.data() + 8 * n, 8);
            if (end < first_payload || end > length - offset - 4)
                throw std::runtime_error("Invalid BINZ trailer offset");
            std::array<std::uint8_t, 4> marker;
            read(offset + end, marker.data(), marker.size());
            if (marker != binz::trailer)
                throw std::runtime_error("Invalid BINZ trailer");
            Index previous = first_payload;
            for (Index i = 0; i < n; ++i) {
                const auto next = binz::get(index.data() + 8 * (i + 1), 8);
                if (next <= previous || next > end)
                    throw std::runtime_error("Invalid BINZ block offsets");
                blocks.push_back({offset + previous, next - previous, frames.size()});
                previous = next;
            }
            frames.push_back({count, block_size, n, type, width});
            total += count;
            offset += end + marker.size();
        }
        if (!total)
            throw std::runtime_error("Training dataset is empty");
    }

    static bool bit(const std::uint8_t *bits, std::size_t i) {
        return (bits[i / 8] >> (i % 8)) & 1u;
    }

    ReplayFields replay_fields(const Frame &frame) const {
        if (decoded.size() < 4)
            throw std::runtime_error("Truncated BINZ replay block");
        const auto moves = std::size_t(binz::get(decoded.data(), 4));
        if (!moves || moves > decoded.size() - 4)
            throw std::runtime_error("Invalid BINZ replay move count");
        const auto mask_size = (moves + 7) / 8;
        const binz_wire::Widths widths(frame.width);
        const auto end = decoded.data() + decoded.size();
        binz_wire::Reader reader(decoded.data() + 4, decoded.size() - 4);
        for (std::size_t i = 0; i < moves; ++i) {
            unsigned tag;
            if (!reader.get(8, tag) || !binz_wire::valid_tag(tag) ||
                !reader.skip(binz_wire::payload_bits(tag, widths)))
                throw std::runtime_error("Invalid BINZ portable move stream");
        }
        const auto excluded = reader.end();
        if (!excluded || 2 * mask_size > std::size_t(end - excluded))
            throw std::runtime_error("Truncated BINZ replay bitmaps or invalid padding");
        const auto starts = excluded + mask_size;
        const auto scores = starts + mask_size;
        std::size_t count = 0, segments = !bit(starts, 0);
        for (std::size_t i = 0; i < moves; ++i) {
            count += !bit(excluded, i);
            segments += bit(starts, i);
        }
        const auto remaining = std::size_t(decoded.data() + decoded.size() - scores);
        if (!count || count > frame.block_size || count > remaining / 2 || segments > remaining - 2 * count)
            throw std::runtime_error("Invalid BINZ replay labels");
        const auto results = scores + 2 * count;
        const auto fen = results + segments;
        if ((fen == decoded.data() + decoded.size()) != bit(starts, 0) ||
            std::find(fen, static_cast<const std::uint8_t *>(decoded.data()) + decoded.size(), 0) !=
                decoded.data() + decoded.size())
            throw std::runtime_error("Invalid BINZ FEN checkpoint");
        for (auto result = results; result != fen; ++result)
            if (*result != 0 && *result != 1 && *result != 255)
                throw std::runtime_error("Invalid BINZ replay outcome");
        return {moves, count, excluded, starts, scores, results, fen};
    }

    void decompress(Index i) {
        cached = std::numeric_limits<Index>::max();
        const auto &block = blocks.at(std::size_t(i));
        if (block.length > stored.max_size())
            throw std::length_error("BINZ compressed block exceeds addressable memory");
        stored.resize(std::size_t(block.length));
        read(block.offset, stored.data(), stored.size());
        ZSTD_frameHeader frame_header{};
        const auto header_status = zstd(ZSTD_getFrameHeader(&frame_header, stored.data(), stored.size()));
        auto size = ZSTD_getFrameContentSize(stored.data(), stored.size());
        const auto &frame = frames[block.frame];
        if (header_status || !frame_header.checksumFlag || size == ZSTD_CONTENTSIZE_ERROR ||
            size == ZSTD_CONTENTSIZE_UNKNOWN || !size || size > decoded.max_size() ||
            zstd(ZSTD_findFrameCompressedSize(stored.data(), stored.size())) != stored.size() ||
            (frame.type == binz::packedsfen && (size % frame.width || size / frame.width > frame.block_size)))
            throw std::runtime_error("Invalid BINZ Zstd frame");
        decoded.resize(std::size_t(size));
        if (zstd(ZSTD_decompressDCtx(codec.get(), decoded.data(), decoded.size(), stored.data(), stored.size())) != size)
            throw std::runtime_error("Wrong BINZ decoded size");
    }

    void note_count(Index i, Index count) {
        auto &block = blocks[std::size_t(i)];
        auto &frame = frames[block.frame];
        if (block.count) {
            if (block.count != count)
                throw std::runtime_error("BINZ block position count changed");
            return;
        }
        if (!count || count > frame.block_size || count > frame.count - frame.observed_records)
            throw std::runtime_error("Invalid BINZ retained-position count");
        block.count = count;
        frame.observed_records += count;
        if (++frame.observed_blocks == frame.block_count && frame.observed_records != frame.count)
            throw std::runtime_error("BINZ frame position count does not match its blocks");
    }

    void materialize(Index i) {
        if (cached == i)
            return;
        decompress(i);
        const auto &frame = frames[blocks[std::size_t(i)].frame];
        if (frame.type == binz::packedsfen) {
            if (frame.width != 72 && frame.width != 136)
                throw std::runtime_error("Unsupported PackedSfen record width for training");
            if (cfg->squares > 128 || (cfg->squares == 128 && cfg->KING_SQUARES == 1) ||
                cfg->PIECE_TYPES - unsigned(cfg->KING_SQUARES > 1) > 16)
                throw std::runtime_error("PackedSfen schema exceeds coordinate/type capacity");
            const auto count = decoded.size() / frame.width;
            note_count(i, count);
            packed_rows = std::make_unique<bin::BatchStorage>(cfg, unsigned(count));
            entries.resize(count);
            for (std::size_t j = 0; j < count; ++j) {
                auto &entry = entries[j];
                entry = packed_rows->entry(unsigned(j));
                bin::decode_packed(decoded.data() + j * frame.width, frame.width - 8, entry);
            }
        } else {
            const auto parts = replay_fields(frame);
            note_count(i, parts.count);
            if (!replay) {
                if (options.replay_library.empty() || options.variant.empty())
                    throw std::runtime_error("BINZ replay requires a matching FSF replay library and variant");
                replay = std::make_unique<ReplayLibrary>(options, *cfg);
            }
            const auto stride = cfg->row_size + 2;
            if (parts.count > replay_rows.max_size() / stride)
                throw std::length_error("BINZ replay rows exceed addressable memory");
            replay_rows.resize(parts.count * stride);
            const std::string fen(parts.fen, static_cast<const std::uint8_t *>(decoded.data()) + decoded.size());
            const auto move_start = decoded.data() + 4;
            replay->decode(fen, frame.width, move_start, std::size_t(parts.excluded - move_start),
                           parts.moves, parts.excluded, parts.starts, replay_rows, parts.count);
            entries.resize(parts.count);
            std::size_t emitted = 0, segment = bit(parts.starts, 0) ? 0 : 1;
            for (std::size_t j = 0; j < parts.moves; ++j) {
                segment += bit(parts.starts, j);
                if (bit(parts.excluded, j))
                    continue;
                auto &entry = entries[emitted];
                auto row = replay_rows.data() + emitted * stride;
                entry.pos.config = cfg.get();
                entry.pos.board = row;
                entry.pos.hands = row + cfg->squares;
                entry.pos.kings = {cfg->squares, cfg->squares};
                entry.pos.count = 0;
                entry.pos.turn = chess::Color(row[cfg->row_size + 1]);
                for (unsigned sq = 0; sq < cfg->squares; ++sq) {
                    const auto piece = row[sq];
                    if (piece != chess::NoPiece) {
                        if (piece >= cfg->colored_types)
                            throw std::runtime_error("Invalid FSF replay piece");
                        ++entry.pos.count;
                        if (chess::type_of(piece) == cfg->king_type)
                            entry.pos.kings[unsigned(chess::color_of(piece))] = sq;
                    }
                }
                entry.ply = row[cfg->row_size];
                entry.move = 0;
                entry.score = std::int16_t(binz::get(parts.scores + 2 * emitted, 2));
                const auto result = std::int8_t(parts.results[segment - 1]);
                entry.result = entry.pos.turn == chess::Color::White ? result : -result;
                bin::validate_entry(entry);
                ++emitted;
            }
        }
        cached = i;
    }

    void index_positions() {
        if (!record_starts.empty())
            return;
        std::vector<Index> starts{0};
        for (Index i = 0; i < blocks.size(); ++i) {
            auto &block = blocks[std::size_t(i)];
            if (!block.count) {
                decompress(i);
                const auto &frame = frames[block.frame];
                note_count(i, frame.type == binz::packedsfen ? decoded.size() / frame.width :
                                                               replay_fields(frame).count);
            }
            starts.push_back(starts.back() + block.count);
        }
        record_starts = std::move(starts);
    }

public:
    BinzTrainingDataSource(const std::string &name, VariantPtr config, BinzOptions settings)
        : file(std::filesystem::u8path(name), std::ios::binary | std::ios::ate), cfg(std::move(config)),
          options(std::move(settings)), single(cfg, 1) {
        const auto length = file.tellg();
        if (length < 0)
            throw std::runtime_error("Cannot open BINZ corpus: " + name);
        if (!codec)
            throw std::bad_alloc();
        zstd(ZSTD_DCtx_setParameter(codec.get(), ZSTD_d_forceIgnoreChecksum,
                                   options.verify_checksums ? ZSTD_d_validateChecksum : ZSTD_d_ignoreChecksum));
        load_index(Index(length));
    }

    void validate() { index_positions(); }

    Index record_count() const override { return total; }
    VariantPtr config() const override { return cfg; }
    Index physical_block_count() const override { return blocks.size(); }

    const std::vector<bin::TrainingDataEntry> &read_block(Index index) override {
        materialize(index);
        return entries;
    }

    bin::TrainingDataEntry read_record(Index i) override {
        auto entry = single.entry(0);
        read_into(i, entry);
        return entry;
    }

    void read_into(Index i, bin::TrainingDataEntry &entry) override {
        if (i >= total)
            throw std::out_of_range("Position outside BINZ corpus");
        index_positions();
        const auto block = std::upper_bound(record_starts.begin(), record_starts.end(), i) - record_starts.begin() - 1;
        materialize(block);
        bin::copy_entry(entries[std::size_t(i - record_starts[block])], entry);
    }

    Index buffer_ranges(const std::vector<Range> &ranges) override {
        Index count = 0;
        for (const auto &range : ranges) {
            if (range.start > total || range.count > total - range.start || range.count > total - count)
                throw std::out_of_range("Buffered range outside BINZ corpus");
            count += range.count;
        }
        if (count > std::numeric_limits<unsigned>::max())
            throw std::length_error("BINZ buffer exceeds row capacity");
        buffered_rows = std::make_unique<bin::BatchStorage>(cfg, unsigned(count));
        buffered.resize(std::size_t(count));
        unsigned j = 0;
        for (const auto &range : ranges)
            for (Index i = 0; i < range.count; ++i) {
                buffered[j] = buffered_rows->entry(j);
                read_into(range.start + i, buffered[j]);
                ++j;
            }
        return count;
    }

    void read_buffered_into(Index i, bin::TrainingDataEntry &entry) override {
        bin::copy_entry(buffered.at(std::size_t(i)), entry);
    }
};
} // namespace training_data
