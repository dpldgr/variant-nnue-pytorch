#include "../lib/binz_training_data_source.h"

#include <charconv>
#include <iostream>
#include <string_view>

namespace {

unsigned number(std::string_view text) {
    unsigned value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("Expected an unsigned decimal integer");
    return value;
}

void compare(const std::string& packed_path, const std::string& delta_path,
             unsigned width, training_data::VariantPtr config,
             const std::string& library, const std::string& variant,
             const std::string& ini) {
    using namespace training_data;
    if (width != 72 && width != 136)
        throw std::invalid_argument("PackedSfen record width must be 72 or 136");
    std::ifstream packed(std::filesystem::u8path(packed_path), std::ios::binary | std::ios::ate);
    const auto length = packed.tellg();
    if (length < 0 || !packed.seekg(0))
        throw std::runtime_error("Cannot open PackedSfen file");
    BinzTrainingDataSource delta(delta_path, config, BinzOptions{true, library, variant, ini});
    if (std::uint64_t(length) % width || std::uint64_t(length) / width != delta.record_count())
        throw std::runtime_error("PackedSfen and BINZ position counts differ");
    std::array<std::uint8_t, 136> bytes{};
    bin::BatchStorage storage(config, 1);
    auto expected = storage.entry(0);
    std::uint64_t index = 0;
    for (std::uint64_t block = 0; block < delta.physical_block_count(); ++block) {
        for (const auto& actual : delta.read_block(block)) {
            const auto check = [&](const char* field, auto a, auto b) {
                if (a != b)
                    throw std::runtime_error("Record " + std::to_string(index + 1)
                        + ", BINZ block " + std::to_string(block + 1) + ", " + field
                        + ": PackedSfen=" + std::to_string(a) + ", BINZ=" + std::to_string(b));
            };
            if (!packed.read(reinterpret_cast<char*>(bytes.data()), width))
                throw std::runtime_error("Truncated PackedSfen at record " + std::to_string(index + 1));
            bin::decode_packed(bytes.data(), width - 8, expected);
            check("side to move", unsigned(expected.pos.turn), unsigned(actual.pos.turn));
            check("ply", expected.ply, actual.ply);
            check("score", expected.score, actual.score);
            check("outcome", expected.result, actual.result);
            check("piece count", expected.pos.count, actual.pos.count);
            check("white king square", expected.pos.kings[0], actual.pos.kings[0]);
            check("black king square", expected.pos.kings[1], actual.pos.kings[1]);
            for (unsigned square = 0; square < config->squares; ++square)
                if (expected.pos.board[square] != actual.pos.board[square])
                    check(("board square " + std::to_string(square)).c_str(),
                          expected.pos.board[square], actual.pos.board[square]);
            for (unsigned piece = 0; piece < config->colored_types; ++piece)
                if (expected.pos.hands[piece] != actual.pos.hands[piece])
                    check(("hand piece " + std::to_string(piece)).c_str(),
                          expected.pos.hands[piece], actual.pos.hands[piece]);
            ++index;
        }
    }
    if (index != delta.record_count() || packed.peek() != std::char_traits<char>::eof() || packed.bad())
        throw std::runtime_error("Decoded position counts differ");
    std::cout << index << " identical positions and labels across "
              << delta.physical_block_count() << " BINZ blocks\n";
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    if (argc != 12 && argc != 13) {
        std::cerr << "Usage: binz-compare PACKED.bin DELTA.binz RECORD_BYTES "
                     "FILES RANKS PIECE_TYPES PIECE_COUNT KING_SQUARES USE_POCKETS "
                     "DECOMPRESSOR VARIANT [VARIANT.ini]\n";
        return 2;
    }
    try {
        const auto arg = [&](int i) { return std::filesystem::path(argv[i]).u8string(); };
        auto config = std::make_shared<const training_data::VariantConfig>(
            number(arg(4)), number(arg(5)), number(arg(6)), number(arg(7)), number(arg(8)), number(arg(9)));
        compare(arg(1), arg(2), number(arg(3)), config, arg(10), arg(11), argc == 13 ? arg(12) : "");
    } catch (const std::exception& error) {
        std::cerr << "binz-compare: " << error.what() << '\n';
        return 1;
    }
}
