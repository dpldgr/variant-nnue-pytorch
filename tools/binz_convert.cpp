#include "converter_output.h"
#include "../lib/binz_frame.h"

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Options {
    std::uint32_t block_records = 16384;
    std::uint8_t record_bytes = 72;
    int level = 19;
};

std::int64_t parse_integer(const fs::path &argument, std::int64_t minimum, std::int64_t maximum,
                           const char *option) {
    const auto text = argument.string();
    std::int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size()
        || value < minimum || value > maximum)
        throw std::invalid_argument(std::string(option) + " must be an integer from "
                                    + std::to_string(minimum) + " through " + std::to_string(maximum));
    return value;
}

std::size_t check_zstd(std::size_t result) {
    if (ZSTD_isError(result))
        throw std::runtime_error(ZSTD_getErrorName(result));
    return result;
}

namespace binz = training_data::binz;

void convert(const fs::path &input, const fs::path &output, const Options &options) {
    std::ifstream source(input, std::ios::binary | std::ios::ate);
    if (!source)
        throw std::runtime_error("Cannot open BIN input");
    const auto end = source.tellg();
    if (end < 0 || !source.seekg(0))
        throw std::runtime_error("Cannot determine BIN input size");
    const auto source_size = std::uint64_t(end);
    if (source_size % options.record_bytes)
        throw std::runtime_error("BIN file size is not a multiple of the record width");

    const auto records = source_size / options.record_bytes;
    const auto blocks = records / options.block_records + (records % options.block_records != 0);
    const auto block_bytes = std::min<std::uint64_t>(records, options.block_records) * options.record_bytes;
    std::vector<std::uint64_t> offsets;
    if (blocks >= offsets.max_size() || blocks > (std::numeric_limits<std::uint64_t>::max() - 32) / 8)
        throw std::runtime_error("BINZ index is too large");
    offsets.reserve(std::size_t(blocks + 1));
    offsets.push_back(32 + blocks * 8);
    if (block_bytes > std::vector<std::uint8_t>().max_size()
        || block_bytes > std::uint64_t(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("BINZ batch size is too large");

    training_tools::OutputFile destination(output);
    destination.seek(offsets.front());
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(block_bytes));
    std::vector<std::uint8_t> frame(check_zstd(ZSTD_compressBound(raw.size())));
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> codec(ZSTD_createCCtx(), ZSTD_freeCCtx);
    if (!codec)
        throw std::bad_alloc();
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_compressionLevel, options.level));
    check_zstd(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_checksumFlag, 1));

    for (auto remaining = source_size; remaining != 0;) {
        const auto decoded = std::size_t(std::min(remaining, block_bytes));
        if (!source.read(reinterpret_cast<char *>(raw.data()), std::streamsize(decoded)))
            throw std::runtime_error("Truncated BIN input");
        const auto frame_size = check_zstd(ZSTD_compress2(codec.get(), frame.data(), frame.size(),
                                                         raw.data(), decoded));
        destination.write(frame.data(), frame_size);
        if (frame_size > std::numeric_limits<std::uint64_t>::max() - offsets.back())
            throw std::length_error("BINZ block offset overflow");
        offsets.push_back(offsets.back() + frame_size);
        remaining -= decoded;
        if ((offsets.size() - 1) % 256 == 0)
            std::cout << offsets.size() - 1 << '/' << blocks << " batches written\n" << std::flush;
    }
    if (source.peek() != std::char_traits<char>::eof() || source.bad())
        throw std::runtime_error("BIN input changed size or failed during conversion");

    destination.write(binz::trailer.data(), binz::trailer.size());
    destination.seek(0);
    std::array<std::uint8_t, binz::header_size> header{};
    std::copy(binz::magic.begin(), binz::magic.end(), header.begin());
    binz::put(header.data() + 4, binz::packedsfen, 2);
    binz::put(header.data() + 6, records, 8);
    binz::put(header.data() + 14, options.block_records, 4);
    header[18] = options.record_bytes;
    header[19] = std::uint8_t(options.level);
    auto crc = binz::crc32c(0xffffffffu, header.data(), header.size());
    destination.write(header.data(), header.size());
    for (const auto offset : offsets) {
        std::array<std::uint8_t, 8> entry;
        binz::put(entry.data(), offset, entry.size());
        crc = binz::crc32c(crc, entry.data(), entry.size());
        destination.write(entry.data(), entry.size());
    }
    std::array<std::uint8_t, 4> checksum;
    binz::put(checksum.data(), crc ^ 0xffffffffu, checksum.size());
    destination.write(checksum.data(), checksum.size());
    destination.publish();

    std::cout << records << " records, " << blocks << " blocks, zstd level " << options.level
              << ", " << source_size << " input bytes, "
              << offsets.back() + binz::trailer.size() << " output bytes\n";
}

void usage(std::ostream &out) {
    out << "Usage: binz-convert INPUT.bin OUTPUT.binz [--level N] [--block-records N] [--record-bytes N]\n"
        << "Defaults: zstd level 19, 16384 records per batch, 72 bytes per record.\n"
        << "Record widths from 1 through 255 bytes are accepted.\n"
        << "Negative levels are accepted. Level 0 selects zstd's default level.\n";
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
    if (argc < 3 || argc % 2 == 0) {
        usage(std::cerr);
        return 2;
    }
    try {
        Options options;
        for (int i = 3; i < argc; i += 2) {
            const fs::path option = argv[i];
            if (option == "--level") {
                options.level = int(parse_integer(argv[i + 1], std::max(-128, ZSTD_minCLevel()),
                                                  std::min(127, ZSTD_maxCLevel()), "--level"));
                if (options.level == 0)
                    options.level = ZSTD_CLEVEL_DEFAULT;
            } else if (option == "--block-records") {
                options.block_records = std::uint32_t(parse_integer(
                    argv[i + 1], 1, std::numeric_limits<std::uint32_t>::max(), "--block-records"));
            } else if (option == "--record-bytes") {
                options.record_bytes = std::uint8_t(parse_integer(argv[i + 1], 1, 255, "--record-bytes"));
            } else {
                throw std::invalid_argument("Unknown option: " + option.string());
            }
        }
        convert(fs::path(argv[1]), fs::path(argv[2]), options);
    } catch (const std::exception &error) {
        std::cerr << "binz-convert: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
