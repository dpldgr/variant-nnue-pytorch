#include "../lib/dtx_training_record.h"
#include "converter_output.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dtx = DtxTrainingRecord;

namespace {

constexpr unsigned PackedBytes = 72;

void put_bits(std::uint8_t *output, unsigned bit, unsigned value, unsigned width) {
    while (width) {
        const unsigned shift = bit % 8;
        const unsigned chunk = std::min(width, 8 - shift);
        output[bit / 8] |= std::uint8_t((value & ((1u << chunk) - 1)) << shift);
        bit += chunk;
        value >>= chunk;
        width -= chunk;
    }
}

// Match the engine's 72-byte mate-table export. PackedSfen scans from the
// top rank and omits the King squares from its board stream.
void pack(const dtx::Header &header, const dtx::Entry &entry, std::uint8_t *output) {
    std::fill_n(output, PackedBytes, 0);
    put_bits(output, 0, entry.turn, 1);
    put_bits(output, 1, entry.kings[0], 7);
    put_bits(output, 8, entry.kings[1], 7);
    const auto scan = [&](unsigned square) {
        return (header.ranks - 1 - square / header.files) * header.files + square % header.files;
    };
    const auto white_king = scan(entry.kings[0]);
    const auto black_king = scan(entry.kings[1]);
    for (const auto &piece : entry.pieces) {
        const auto square = scan(piece.square);
        unsigned bit = 15 + square - unsigned(white_king < square) - unsigned(black_king < square);
        for (const auto &other : entry.pieces)
            bit += 5 * unsigned(scan(other.square) < square);
        const unsigned code = (2 * piece.type + 1) | (unsigned(piece.color) << 5);
        put_bits(output, bit, code, 6);
    }
    // Empty hands, no castling or en passant, and a zero halfmove clock.
    const unsigned fullmove = 15 + header.cells() - 2 + 5 * unsigned(entry.pieces.size())
                             + 10 * unsigned(header.symbols.size()) + 4 + 1 + 6;
    put_bits(output, fullmove, 1, 16);
    dtx::put(output + 64, std::uint16_t(entry.score), 2);
    output[68] = 1; // Placeholder game ply, matching the engine export.
    output[70] = std::uint8_t(entry.result);
}

dtx::Header read_header(std::ifstream &file) {
    const auto length = file.tellg();
    if (length < 0 || !file.seekg(0))
        throw std::runtime_error("Cannot determine DTX input size");
    std::array<std::uint8_t, dtx::PrefixBytes> prefix;
    if (!file.read(reinterpret_cast<char *>(prefix.data()), prefix.size()))
        throw std::runtime_error("Truncated DTX prefix");
    std::string error;
    unsigned header_size = 0;
    if (!dtx::Header::prefix(prefix.data(), prefix.size(), header_size, error))
        throw std::runtime_error(error);
    std::vector<std::uint8_t> bytes(header_size);
    std::copy(prefix.begin(), prefix.end(), bytes.begin());
    if (!file.read(reinterpret_cast<char *>(bytes.data() + prefix.size()), header_size - prefix.size()))
        throw std::runtime_error("Truncated DTX header");
    dtx::Header header;
    if (!dtx::Header::decode(bytes.data(), bytes.size(), header, error))
        throw std::runtime_error(error);
    std::uint64_t expected = 0;
    if (!header.fileSize(header_size, expected, error) || expected != std::uint64_t(length))
        throw std::runtime_error("DTX file length disagrees with the record count");
    if (header.metric != dtx::Mate || !header.records)
        throw std::runtime_error("Expected a nonempty DTX mate-distance corpus");
    const auto position_bits = header.cells() + 41 + 5 * header.slots() + 10 * header.symbols.size();
    if (header.cells() > 128 || header.types() > 16 || position_bits > 512)
        throw std::runtime_error("DTX schema exceeds the 72-byte PackedSfen limits");
    return header;
}

void convert(const fs::path &input, const fs::path &output) {
    std::ifstream file(input, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open DTX input");
    const auto header = read_header(file);
    dtx::Codec codec;
    std::string error;
    if (!codec.reset(header, error))
        throw std::runtime_error(error);
    dtx::Entry entry;
    entry.pieces.reserve(header.slots());
    const auto batch_records = std::min(16384u, (1u << 20) / header.recordBytes);
    std::vector<std::uint8_t> source(batch_records * header.recordBytes);
    std::vector<std::uint8_t> packed(batch_records * PackedBytes);
    training_tools::OutputFile destination(output);

    for (std::uint64_t start = 0; start < header.records;) {
        const auto count = unsigned(std::min<std::uint64_t>(batch_records, header.records - start));
        if (!file.read(reinterpret_cast<char *>(source.data()), count * header.recordBytes))
            throw std::runtime_error("Truncated DTX record data");
        for (unsigned i = 0; i < count; ++i) {
            if (!codec.decode(source.data() + i * header.recordBytes, entry, error))
                throw std::runtime_error("Invalid DTX record " + std::to_string(start + i + 1) + ": " + error);
            pack(header, entry, packed.data() + i * PackedBytes);
        }
        destination.write(packed.data(), count * PackedBytes);
        const auto previous = start;
        start += count;
        if (start / 4194304 != previous / 4194304)
            std::cout << start << '/' << header.records << " records written\n" << std::flush;
    }
    if (file.peek() != std::char_traits<char>::eof() || file.bad())
        throw std::runtime_error("DTX input changed size or failed during conversion");
    destination.publish();
    std::cout << header.records << " records, " << PackedBytes << " bytes per record\n";
}

void usage(std::ostream &out) {
    out << "Usage: dtx-to-bin INPUT.dtx OUTPUT.bin\n"
        << "Convert DTX mate-distance records to the headerless 72-byte PackedSfen format.\n";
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
    if (argc != 3) {
        usage(std::cerr);
        return 2;
    }
    try {
        convert(fs::path(argv[1]), fs::path(argv[2]));
    } catch (const std::exception &error) {
        std::cerr << "dtx-to-bin: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
