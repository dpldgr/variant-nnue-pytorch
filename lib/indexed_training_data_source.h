#pragma once
#include "nnue_training_data_formats.h"
#include "compact_training_record.h"
#include "dtx_training_record.h"
#include <cctype>
#include <array>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <zstd.h>

namespace training_data {
class IndexedTrainingDataSource {
  public:
    using Index = std::uint64_t;
    struct Range {
        Index start, count;
    };
    virtual Index record_count() const = 0;
    virtual bool legacy_packed() const { return false; }
    virtual VariantPtr config() const { return nullptr; }
    // Convenience view is valid until the next read. Batch readers supply
    // their own stable row storage through read_into().
    virtual bin::TrainingDataEntry read_record(Index index) = 0;
    virtual void read_into(Index index, bin::TrainingDataEntry &entry) { entry = read_record(index); }
    // Storage owns the buffered representation. These indices are logical
    // records; permutations and future backends need not know byte offsets.
    virtual Index buffer_ranges(const std::vector<Range> &) {
        throw std::runtime_error("Training-data backend does not support bulk reads");
    }
    virtual void read_buffered_into(Index, bin::TrainingDataEntry &) {
        throw std::runtime_error("Training-data backend does not support buffered records");
    }
    virtual ~IndexedTrainingDataSource() = default;
};
// Indexed lossless batches with a raw fallback. Payload offsets are relative
// to data_start and the offset table ends at data_end.
class ZstdIndexedBatches {
  public:
    using Index = IndexedTrainingDataSource::Index;
    enum class Format { Binz, Dtxz };

    ZstdIndexedBatches(std::ifstream &file, Index data_start, Index data_end, Index records,
                       unsigned record_bytes, Index batch_records, int level, Format format)
        : m_file(file), m_offset(data_start), m_count(records), m_block_records(batch_records),
          m_bytes(record_bytes), m_compression_level(level), m_reconstruct_header(format == Format::Dtxz),
          m_format(m_reconstruct_header ? "DTXZ" : "BINZ") {
        open_block_index(data_end);
    }

    void read_records(Index start, Index count, std::uint8_t *destination) {
        while (count) {
            const auto block = start / m_block_records, within = start % m_block_records;
            const auto available = block_records(block);
            const auto take = std::min(count, available - within);
            if (m_cached_block != block && !within && take == available) {
                read_block(block, destination);
            } else {
                if (m_cached_block != block) {
                    m_cached_records.resize(std::size_t(available) * m_bytes);
                    read_block(block, m_cached_records.data());
                    m_cached_block = block;
                }
                std::memcpy(destination, m_cached_records.data() + within * m_bytes,
                            std::size_t(take) * m_bytes);
            }
            destination += std::size_t(take) * m_bytes;
            start += take;
            count -= take;
        }
    }

  private:
    Index block_records(Index block) const {
        return std::min(m_block_records, m_count - block * m_block_records);
    }

    void open_block_index(Index data_end) {
        if (!m_block_records || !m_count || data_end < m_offset)
            throw std::runtime_error(std::string("Invalid ") + m_format + " batch metadata");
        if (m_reconstruct_header && m_block_records > (128u * 1024) / m_bytes)
            throw std::runtime_error("DTXZ block exceeds the 128 KiB zstd block limit");
        const Index blocks = 1 + (m_count - 1) / m_block_records;
        const Index remaining = data_end - m_offset;
        if (blocks >= remaining / 8 || blocks >= m_offsets.max_size())
            throw std::runtime_error(std::string("Invalid ") + m_format + " index length");
        const Index index_size = (blocks + 1) * 8;
        const Index payload_size = remaining - index_size;
        m_file.seekg(std::streamoff(data_end - index_size));
        m_offsets.resize(std::size_t(blocks + 1));
        std::array<std::uint8_t, 8> bytes{};
        for (auto &offset : m_offsets) {
            if (!m_file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
                throw std::runtime_error(std::string("Truncated ") + m_format + " index");
            offset = DtxTrainingRecord::get(bytes.data(), bytes.size());
        }
        if (m_offsets.front() != 0 || m_offsets.back() != payload_size)
            throw std::runtime_error(std::string("Invalid ") + m_format + " index endpoints");
        for (Index i = 0; i < blocks; ++i) {
            const auto start = m_offsets[i], end = m_offsets[i + 1];
            if (end <= start || end > payload_size || end - start > block_records(i) * m_bytes)
                throw std::runtime_error(std::string("Invalid ") + m_format + " block offsets");
            if (block_records(i) > Index(std::numeric_limits<std::streamsize>::max()) / m_bytes
                || block_records(i) > (Index(m_frame.max_size()) - 16) / m_bytes)
                throw std::length_error(std::string(m_format) + " batch exceeds addressable memory");
        }
        m_zstd.reset(ZSTD_createDCtx());
        if (!m_zstd)
            throw std::bad_alloc();
    }

    void read_block(Index block, std::uint8_t *destination) {
        const auto stored = std::size_t(m_offsets[block + 1] - m_offsets[block]);
        const auto decoded = std::size_t(block_records(block)) * m_bytes;
        m_file.seekg(std::streamoff(m_offset + m_offsets[block]));
        if (stored == decoded) {
            if (!m_file.read(reinterpret_cast<char *>(destination), std::streamsize(stored)))
                throw std::runtime_error(std::string("Truncated raw ") + m_format + " block");
            return;
        }

        // BINZ preserves the standard block headers. DTXZ also elides its
        // single, final compressed block header.
        const unsigned size_bytes = decoded < 256 ? 1 : decoded < 65792 ? 2
                                                  : decoded <= std::numeric_limits<std::uint32_t>::max() ? 4 : 8;
        const unsigned frame_prefix = 5 + size_bytes;
        const unsigned prefix = frame_prefix + (m_reconstruct_header ? 3 : 0);
        m_frame.resize(prefix + stored);
        DtxTrainingRecord::put(m_frame.data(), 0xFD2FB528, 4);
        constexpr std::array<std::uint8_t, 9> descriptors{0, 0x20, 0x60, 0, 0xA0, 0, 0, 0, 0xE0};
        m_frame[4] = descriptors[size_bytes];
        DtxTrainingRecord::put(m_frame.data() + 5, decoded - (size_bytes == 2 ? 256 : 0), size_bytes);
        if (m_reconstruct_header)
            DtxTrainingRecord::put(m_frame.data() + frame_prefix, (stored << 3) | 5, 3);
        if (!m_file.read(reinterpret_cast<char *>(m_frame.data() + prefix), std::streamsize(stored)))
            throw std::runtime_error(std::string("Truncated compressed ") + m_format + " block");
        const auto result = ZSTD_decompressDCtx(m_zstd.get(), destination, decoded, m_frame.data(), m_frame.size());
        if (ZSTD_isError(result) || result != decoded)
            throw std::runtime_error(std::string("Invalid ") + m_format + " block " + std::to_string(block)
                                     + " (compression level " + std::to_string(m_compression_level) + "): "
                                     + (ZSTD_isError(result) ? ZSTD_getErrorName(result) : "decoded size mismatch"));
    }

    std::ifstream &m_file;
    Index m_offset, m_count, m_block_records, m_cached_block = std::numeric_limits<Index>::max();
    unsigned m_bytes;
    int m_compression_level;
    bool m_reconstruct_header;
    const char *m_format;
    std::vector<Index> m_offsets;
    std::vector<std::uint8_t> m_frame, m_cached_records;
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> m_zstd{nullptr, ZSTD_freeDCtx};
};
class BinIndexedTrainingDataSource final : public IndexedTrainingDataSource {
  public:
    BinIndexedTrainingDataSource(const std::string &filename, unsigned bytes = 72,
                                 VariantPtr cfg = default_variant(), bool compressed = false)
        : m_file(std::filesystem::u8path(filename), std::ios::binary | std::ios::ate),
          m_config(std::move(cfg)), m_bytes(bytes), m_single(m_config, 1) {
        if (!m_file)
            throw std::runtime_error("Cannot open training data: " + filename);
        const auto size = m_file.tellg();
        if (size < 0)
            throw std::runtime_error("Cannot determine training data size: " + filename);
        const auto length = static_cast<Index>(size);
        Index batch_records = 0;
        int level = 0;
        constexpr unsigned footer_size = 19;
        if (compressed) {
            std::array<std::uint8_t, footer_size> footer;
            if (length < footer.size())
                throw std::runtime_error("Truncated BINZ footer");
            m_file.seekg(std::streamoff(length - footer.size()));
            if (!m_file.read(reinterpret_cast<char *>(footer.data()), footer.size()))
                throw std::runtime_error("Truncated BINZ footer");
            if (std::memcmp(footer.data(), "BINZ", 4) || footer[4] != 1)
                throw std::runtime_error("Invalid BINZ magic or version");
            m_count = DtxTrainingRecord::get(footer.data() + 5, 8);
            batch_records = DtxTrainingRecord::get(footer.data() + 13, 4);
            m_bytes = footer[17];
            level = int(footer[18]) - (footer[18] >= 128 ? 256 : 0);
            if (!m_bytes)
                throw std::runtime_error("Invalid BINZ footer: record width is zero");
            if (m_bytes != 72 && m_bytes != 136)
                throw std::invalid_argument("Trainer cannot decode " + std::to_string(m_bytes)
                                            + "-byte BINZ records (supported PackedSfen widths: 72 and 136 bytes)");
        } else if (m_bytes < 7 || m_bytes > 144)
            throw std::invalid_argument("record bytes must be 7..144");
        // Both supported BINZ layouts use PackedSfen for either king schema.
        if (compressed || m_bytes == 72)
            m_packed_position_bytes = m_bytes - 8;
        std::string error;
        if (legacy_packed()) {
            if (m_config->squares > 128 || (m_config->squares == 128 && m_config->KING_SQUARES == 1) ||
                m_config->PIECE_TYPES - unsigned(m_config->KING_SQUARES > 1) > 16)
                throw std::invalid_argument("PackedSfen schema exceeds coordinate/type capacity");
        } else if (m_config->KING_SQUARES == 1 ||
                   !m_codec.reset(m_config->squares, m_config->king_type, m_bytes, error))
            throw std::runtime_error(error.empty() ? "Compact records require two NNUE Kings" : error);
        if (!compressed) {
            if (length % m_bytes)
                throw std::runtime_error(
                    "Incomplete .bin record (check --record-bytes and variant configuration): " + filename);
            m_count = length / m_bytes;
        }
        if (!m_count)
            throw std::runtime_error("Training dataset is empty: " + filename);
        if (compressed)
            m_batches = std::make_unique<ZstdIndexedBatches>(
                m_file, 0, length - footer_size, m_count, m_bytes, batch_records, level, ZstdIndexedBatches::Format::Binz);
    }
    Index record_count() const override { return m_count; }
    bool legacy_packed() const override { return m_packed_position_bytes != 0; }
    VariantPtr config() const override { return m_config; }
    bin::TrainingDataEntry read_record(Index i) override {
        auto entry = m_single.entry(0);
        read_into(i, entry);
        return entry;
    }
    void read_into(Index index, bin::TrainingDataEntry &entry) override {
        if (index >= m_count)
            throw std::out_of_range("Record index outside training dataset");
        read_records(index, 1, m_buffer.data());
        decode_into(m_buffer.data(), entry);
    }
    Index buffer_ranges(const std::vector<Range> &ranges) override {
        Index count = 0;
        for (const auto &range : ranges) {
            if (range.start > m_count || range.count > m_count - range.start || range.count > m_count - count)
                throw std::out_of_range("Buffered range outside training dataset");
            count += range.count;
        }
        if (count > std::numeric_limits<std::size_t>::max() / m_bytes ||
            count > Index(std::numeric_limits<std::streamsize>::max()) / m_bytes)
            throw std::length_error("PRP buffer exceeds addressable memory");
        m_records.resize(std::size_t(count) * m_bytes);
        std::size_t offset = 0;
        for (const auto &range : ranges) {
            if (!range.count)
                continue;
            read_records(range.start, range.count, m_records.data() + offset);
            offset += std::size_t(range.count) * m_bytes;
        }
        m_buffered_count = count;
        return count;
    }
    void read_buffered_into(Index index, bin::TrainingDataEntry &entry) override {
        if (index >= m_buffered_count)
            throw std::out_of_range("Record index outside PRP buffer");
        decode_into(m_records.data() + std::size_t(index) * m_bytes, entry);
    }

  private:
    void read_records(Index start, Index count, std::uint8_t *destination) {
        if (m_batches) {
            m_batches->read_records(start, count, destination);
            return;
        }
        if (start != m_next || !start)
            m_file.seekg(std::streamoff(start * m_bytes));
        if (!m_file.read(reinterpret_cast<char *>(destination), std::streamsize(count * m_bytes)))
            throw std::runtime_error("Failed to read indexed training records");
        m_next = start + count;
    }

    void decode_into(const std::uint8_t *record, bin::TrainingDataEntry &entry) {
        if (legacy_packed()) {
            bin::decode_packed(record, m_packed_position_bytes, entry);
            return;
        }
        std::string error;
        if (!m_codec.decode(record, m_entry, error))
            throw std::runtime_error("Invalid compact record: " + error);
        entry.pos.clear();
        entry.pos.turn = chess::Color(m_entry.turn);
        for (unsigned c = 0; c < 2; ++c)
            entry.pos.place(chess::make_piece(m_config->king_type, chess::Color(c)), m_entry.kings[c]);
        for (const auto &p : m_entry.pieces)
            entry.pos.place(chess::make_piece(p.type, chess::Color(p.color)), p.square);
        entry.score = m_entry.score;
        entry.result = m_entry.result;
        entry.move = 0;
        entry.ply = 1;
        bin::validate_entry(entry);
    }

  private:
    std::ifstream m_file;
    VariantPtr m_config;
    unsigned m_bytes;
    unsigned m_packed_position_bytes = 0;
    Index m_count = 0, m_next = 0, m_buffered_count = 0;
    bin::BatchStorage m_single;
    std::array<std::uint8_t, 144> m_buffer;
    std::vector<std::uint8_t> m_records;
    CompactTrainingRecord::Codec m_codec;
    CompactTrainingRecord::Entry m_entry;
    std::unique_ptr<ZstdIndexedBatches> m_batches;
};
// Both containers expose the same logical records to the permutations.
class DtxIndexedTrainingDataSource final : public IndexedTrainingDataSource {
  public:
    DtxIndexedTrainingDataSource(const std::string &filename, VariantPtr cfg, bool compressed = false)
        : m_file(std::filesystem::u8path(filename), std::ios::binary | std::ios::ate),
          m_config(std::move(cfg)), m_single(m_config, 1) {
        if (!m_file)
            throw std::runtime_error("Cannot open DTX data: " + filename);
        auto end = m_file.tellg();
        if (end < 0)
            throw std::runtime_error("Cannot determine DTX file size");
        std::array<std::uint8_t, DtxTrainingRecord::PrefixBytes> prefix{};
        m_file.seekg(0);
        if (!m_file.read(reinterpret_cast<char *>(prefix.data()), prefix.size()))
            throw std::runtime_error("Truncated DTX header");
        Index batch_records = 0;
        int compression_level = 0;
        if (compressed) {
            if (std::memcmp(prefix.data(), "DTXZ99\r\n", 8))
                throw std::runtime_error("Invalid DTXZ magic");
            std::memcpy(prefix.data(), DtxTrainingRecord::Magic, 8);
            batch_records = DtxTrainingRecord::get(prefix.data() + 48, 4);
            compression_level = int(prefix[56]) - (prefix[56] >= 128 ? 256 : 0);
            if (!batch_records)
                throw std::runtime_error("DTXZ records per block must be positive");
        }
        std::string error;
        unsigned length;
        if (!DtxTrainingRecord::Header::prefix(prefix.data(), prefix.size(), length, error))
            throw std::runtime_error(error);
        if (Index(end) < length)
            throw std::runtime_error("Truncated DTX header metadata");
        std::vector<std::uint8_t> bytes(length);
        m_file.seekg(0);
        if (!m_file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
            throw std::runtime_error("Truncated DTX metadata");
        if (compressed) {
            // Only these container fields differ from the existing DTX schema.
            std::memcpy(bytes.data(), DtxTrainingRecord::Magic, 8);
            std::fill_n(bytes.data() + 48, 4, 0);
            bytes[56] = 0;
        }
        if (!DtxTrainingRecord::Header::decode(bytes.data(), bytes.size(), m_header, error))
            throw std::runtime_error(error);
        if (m_header.metric != DtxTrainingRecord::Mate)
            throw std::runtime_error("This Trainer currently supports only mate-distance DTX labels");
        if (m_config->KING_SQUARES == 1 || m_header.files != m_config->FILES ||
            m_header.ranks != m_config->RANKS || m_header.types() != m_config->king_type)
            throw std::runtime_error(
                "DTX header does not match the configured variant dimensions or type count");
        if (!m_header.records)
            throw std::runtime_error("Training dataset is empty: " + filename);
        if (!m_codec.reset(m_header, error))
            throw std::runtime_error(error);
        m_offset = length;
        m_count = m_header.records;
        m_bytes = m_header.recordBytes;
        if (compressed)
            m_batches = std::make_unique<ZstdIndexedBatches>(
                m_file, m_offset, Index(end), m_count, m_bytes, batch_records, compression_level,
                ZstdIndexedBatches::Format::Dtxz);
        else {
            Index expected;
            if (!m_header.fileSize(length, expected, error) || expected != Index(end))
                throw std::runtime_error(error.empty() ? "DTX payload length does not match header record count"
                                                       : error);
        }
        m_buffer.resize(m_bytes);
        m_entry.pieces.reserve(m_header.slots());
    }
    Index record_count() const override { return m_count; }
    VariantPtr config() const override { return m_config; }
    bin::TrainingDataEntry read_record(Index index) override {
        auto entry = m_single.entry(0);
        read_into(index, entry);
        return entry;
    }
    void read_into(Index index, bin::TrainingDataEntry &entry) override {
        if (index >= m_count)
            throw std::out_of_range("Record index outside DTX dataset");
        read_records(index, 1, m_buffer.data());
        decode_into(m_buffer.data(), entry);
    }
    Index buffer_ranges(const std::vector<Range> &ranges) override {
        Index count = 0;
        for (const auto &r : ranges) {
            if (r.start > m_count || r.count > m_count - r.start || r.count > m_count - count)
                throw std::out_of_range("Buffered range outside DTX dataset");
            count += r.count;
        }
        if (count > std::numeric_limits<std::size_t>::max() / m_bytes ||
            count > Index(std::numeric_limits<std::streamsize>::max()) / m_bytes)
            throw std::length_error("DTX buffer exceeds addressable memory");
        m_records.resize(std::size_t(count) * m_bytes);
        std::size_t offset = 0;
        for (const auto &r : ranges) {
            if (!r.count)
                continue;
            read_records(r.start, r.count, m_records.data() + offset);
            offset += std::size_t(r.count) * m_bytes;
        }
        m_buffered = count;
        return count;
    }
    void read_buffered_into(Index index, bin::TrainingDataEntry &entry) override {
        if (index >= m_buffered)
            throw std::out_of_range("Record index outside DTX buffer");
        decode_into(m_records.data() + std::size_t(index) * m_bytes, entry);
    }

  private:
    void read_records(Index start, Index count, std::uint8_t *destination) {
        if (m_batches) {
            m_batches->read_records(start, count, destination);
            return;
        }
        if (start != m_next || !start)
            m_file.seekg(std::streamoff(m_offset + start * m_bytes));
        if (!m_file.read(reinterpret_cast<char *>(destination), std::streamsize(count * m_bytes)))
            throw std::runtime_error("Failed to read indexed DTX records");
        m_next = start + count;
    }

    void decode_into(const std::uint8_t *bytes, bin::TrainingDataEntry &e) {
        std::string error;
        if (!m_codec.decode(bytes, m_entry, error))
            throw std::runtime_error("Invalid DTX record: " + error);
        e.pos.clear();
        e.pos.turn = chess::Color(m_entry.turn);
        for (unsigned color = 0; color < 2; ++color)
            e.pos.place(chess::make_piece(m_config->king_type, chess::Color(color)), m_entry.kings[color]);
        for (auto p : m_entry.pieces)
            e.pos.place(chess::make_piece(p.type, chess::Color(p.color)), p.square);
        e.score = m_entry.score;
        e.result = m_entry.result;
        e.move = 0;
        e.ply = 1;
        bin::validate_entry(e);
    }
    std::ifstream m_file;
    VariantPtr m_config;
    bin::BatchStorage m_single;
    DtxTrainingRecord::Header m_header;
    DtxTrainingRecord::Codec m_codec;
    DtxTrainingRecord::Entry m_entry;
    Index m_offset = 0, m_count = 0, m_next = 0, m_buffered = 0;
    unsigned m_bytes = 0;
    std::vector<std::uint8_t> m_buffer, m_records;
    std::unique_ptr<ZstdIndexedBatches> m_batches;
};

inline std::unique_ptr<IndexedTrainingDataSource>
open_indexed_training_data_source(const std::string &filename, unsigned bytes = 72,
                                  VariantPtr cfg = default_variant()) {
    std::string ext = std::filesystem::path(filename).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".dtx" || ext == ".dtxz")
        return std::make_unique<DtxIndexedTrainingDataSource>(filename, std::move(cfg), ext == ".dtxz");
    if (ext == ".bin" || ext == ".binz")
        return std::make_unique<BinIndexedTrainingDataSource>(filename, bytes, std::move(cfg), ext == ".binz");
    throw std::invalid_argument("No indexed training-data backend for: " + filename);
}
} // namespace training_data
