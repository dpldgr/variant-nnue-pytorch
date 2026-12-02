#include "../lib/dtx_training_record.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dtx = DtxTrainingRecord;

namespace {

constexpr unsigned BlockRecords = 16384;
constexpr unsigned WideBytes = 8;

std::size_t check_zstd(std::size_t result) {
    if (ZSTD_isError(result))
        throw std::runtime_error(ZSTD_getErrorName(result));
    return result;
}

int parse_level(const std::string &text) {
    int level = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), level);
    const int min_level = std::max(-128, ZSTD_minCLevel());
    const int max_level = std::min(127, ZSTD_maxCLevel());
    if (result.ec != std::errc() || result.ptr != text.data() + text.size()
        || level < min_level || level > max_level)
        throw std::invalid_argument("Compression level must be an integer from "
                                    + std::to_string(min_level) + " through " + std::to_string(max_level));
    return level == 0 ? ZSTD_CLEVEL_DEFAULT : level;
}

void read(std::istream &file, std::uint8_t *buffer, std::size_t bytes) {
    if (!file.read(reinterpret_cast<char *>(buffer), std::streamsize(bytes)))
        throw std::runtime_error("Truncated DTX input");
}

void write(std::FILE *file, const std::uint8_t *buffer, std::size_t bytes) {
    if (std::fwrite(buffer, 1, bytes, file) != bytes)
        throw std::runtime_error("Failed to write DTXZ output");
}

unsigned widen_support(unsigned slot) {
    const auto square = slot & 63;
    const auto type = (slot >> 6) & 7;
    const auto colour = (slot >> 9) & 1;
    return square | (type << 8) | (colour << 15);
}

void widen(const std::uint8_t *source, std::uint8_t *output, unsigned records) {
    for (unsigned i = 0; i < records; ++i, source += 6, output += WideBytes) {
        const auto pieces = unsigned(dtx::get(source, 4));
        if (source[5] >> 4)
            throw std::runtime_error("Nonzero padding in six-byte DTX record");
        output[0] = pieces & 63;
        output[1] = (pieces >> 6) & 63;
        dtx::put(output + 2, widen_support(pieces >> 12), 2);
        dtx::put(output + 4, widen_support(pieces >> 22), 2);
        output[6] = source[4];
        output[7] = source[5];
    }
}

void convert(const fs::path &input, const fs::path &output, int level) {
    std::ifstream source(input, std::ios::binary | std::ios::ate);
    if (!source)
        throw std::runtime_error("Cannot open DTX input");
    const auto source_size = source.tellg();
    source.seekg(0);
    std::array<std::uint8_t, dtx::PrefixBytes> prefix{};
    read(source, prefix.data(), prefix.size());
    std::string error;
    unsigned length = 0;
    if (!dtx::Header::prefix(prefix.data(), prefix.size(), length, error))
        throw std::runtime_error(error);
    std::vector<std::uint8_t> header(length);
    std::copy(prefix.begin(), prefix.end(), header.begin());
    read(source, header.data() + prefix.size(), length - prefix.size());
    dtx::Header schema;
    if (!dtx::Header::decode(header.data(), header.size(), schema, error))
        throw std::runtime_error(error);
    std::uint64_t expected_size = 0;
    if (!schema.fileSize(length, expected_size, error) || source_size < 0
        || expected_size != std::uint64_t(source_size))
        throw std::runtime_error("DTX file length disagrees with the record count");
    const bool packed = schema.recordBytes == 6 && schema.squareBits == 6 && schema.typeBits == 3;
    const bool wide = schema.recordBytes == WideBytes && schema.squareBits == 8 && schema.typeBits == 7;
    if ((!packed && !wide) || schema.maxPieces != 4 || schema.dtmBits != 11 || schema.metric != dtx::Mate)
        throw std::runtime_error("Expected the six-byte or eight-byte four-piece DTX mate layout");
    if (!schema.records)
        throw std::runtime_error("DTX training data is empty");

    std::memcpy(header.data(), "DTXZ99\r\n", 8);
    dtx::put(header.data() + 16, WideBytes, 4);
    header[28] = 8;
    header[29] = 7;
    dtx::put(header.data() + 48, BlockRecords, 4);
    header[56] = std::uint8_t(level);

    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> codec(ZSTD_createCCtx(), ZSTD_freeCCtx);
    if (!codec)
        throw std::bad_alloc();
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_compressionLevel, level));
#ifdef ZSTD_c_blockSplitterLevel
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_blockSplitterLevel, 1));
#endif
#ifdef ZSTD_c_splitAfterSequences
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_splitAfterSequences, ZSTD_ps_disable));
#elif defined(ZSTD_c_useBlockSplitter)
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_useBlockSplitter, 2));
#endif
    std::vector<std::uint8_t> input_block(BlockRecords * schema.recordBytes);
    std::vector<std::uint8_t> widened(BlockRecords * WideBytes);
    std::vector<std::uint8_t> frame(ZSTD_compressBound(widened.size()));
    std::vector<std::uint64_t> offsets{0};
    const auto blocks = 1 + (schema.records - 1) / BlockRecords;
    if (blocks >= offsets.max_size())
        throw std::runtime_error("DTXZ index is too large");
    offsets.reserve(std::size_t(blocks + 1));

    if (fs::exists(output))
        throw std::runtime_error("The output file already exists");
    fs::path temporary = output;
    temporary += ".tmp";
#ifdef _WIN32
    std::FILE *handle = _wfopen(temporary.c_str(), L"wbx");
#else
    std::FILE *handle = std::fopen(temporary.c_str(), "wbx");
#endif
    if (!handle)
        throw std::runtime_error("Cannot create the temporary output file");
    const auto close_file = [](std::FILE *file) { std::fclose(file); };
    std::unique_ptr<std::FILE, decltype(close_file)> destination(handle, close_file);
    try {
        write(destination.get(), header.data(), header.size());
        for (std::uint64_t start = 0; start < schema.records;) {
            const auto rows = unsigned(std::min<std::uint64_t>(BlockRecords, schema.records - start));
            read(source, input_block.data(), rows * schema.recordBytes);
            if (packed)
                widen(input_block.data(), widened.data(), rows);
            const std::uint8_t *payload = packed ? widened.data() : input_block.data();
            std::size_t stored = rows * WideBytes;
            const auto compressed = check_zstd(ZSTD_compress2(
                codec.get(), frame.data(), frame.size(), payload, stored));
            const auto prefix_size = check_zstd(ZSTD_frameHeaderSize(frame.data(), compressed));
            if (compressed > prefix_size + 3) {
                const auto body = compressed - prefix_size - 3;
                // A final compressed zstd block can be stored by itself. Equal
                // compressed and decoded lengths identify the raw fallback.
                if (body < stored && dtx::get(frame.data() + prefix_size, 3) == ((body << 3) | 5)) {
                    payload = frame.data() + prefix_size + 3;
                    stored = body;
                }
            }
            write(destination.get(), payload, stored);
            offsets.push_back(offsets.back() + stored);
            start += rows;
            if ((offsets.size() - 1) % 256 == 0)
                std::cout << offsets.size() - 1 << '/' << blocks << " blocks written\n" << std::flush;
        }
        for (const auto offset : offsets) {
            std::array<std::uint8_t, 8> entry{};
            dtx::put(entry.data(), offset, entry.size());
            write(destination.get(), entry.data(), entry.size());
        }
        if (std::fclose(destination.release()))
            throw std::runtime_error("Failed to close DTXZ output");
        if (fs::exists(output))
            throw std::runtime_error("The output file appeared during conversion");
        fs::rename(temporary, output);
    } catch (...) {
        destination.reset();
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
    std::cout << schema.records << " records, " << blocks << " blocks, zstd level " << level
              << ", " << length + offsets.back() + 8 * offsets.size() << " bytes\n";
}

void usage(std::ostream &out) {
    out << "Usage: dtxz-convert INPUT.dtx OUTPUT.dtxz [--level N]\n"
        << "The default zstd level is 3. Negative levels are accepted.\n";
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    if (argc == 2 && fs::path(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    if (argc != 3 && (argc != 5 || fs::path(argv[3]) != "--level")) {
        usage(std::cerr);
        return 2;
    }
    try {
        const int level = argc == 5 ? parse_level(fs::path(argv[4]).string()) : ZSTD_CLEVEL_DEFAULT;
        convert(fs::path(argv[1]), fs::path(argv[2]), level);
    } catch (const std::exception &error) {
        std::cerr << "dtxz-convert: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
