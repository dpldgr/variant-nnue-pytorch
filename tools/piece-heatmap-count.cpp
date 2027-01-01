#include "../lib/indexed_training_data_source.h"

#include <charconv>
#include <iostream>

namespace {

using Count = std::uint64_t;

unsigned number(std::string_view arg) {
    unsigned value = 0;
    const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    if (result.ec != std::errc{} || result.ptr != arg.data() + arg.size())
        throw std::invalid_argument("Expected an unsigned decimal integer");
    return value;
}

struct PieceCountGroup {
    Count positions = 0;
    std::vector<std::vector<Count>> by_piece;
};

class Heatmap {
public:
    explicit Heatmap(const training_data::VariantConfig& config)
        : squares(config.squares), colored_types(2 * config.PIECE_TYPES),
          groups(std::min(config.squares, config.PIECE_COUNT) + 1) {}

    void add(const chess::Position& pos) {
        auto& group = groups.at(pos.pieceCount());
        if (group.by_piece.empty())
            group.by_piece.resize(colored_types);
        ++group.positions;
        ++positions;
        for (unsigned square = 0; square < squares; ++square) {
            const auto piece = pos.pieceAt(square);
            if (piece == chess::NoPiece)
                continue;
            auto& distribution = group.by_piece.at(piece);
            if (distribution.empty())
                distribution.resize(squares);
            ++distribution[square];
        }
    }

    void write(std::ostream& out) const {
        out << "{\"positions\":" << positions << ",\"groups\":[";
        const char* group_separator = "";
        for (unsigned count = 0; count < groups.size(); ++count) {
            const auto& group = groups[count];
            if (!group.positions)
                continue;
            out << group_separator << '[' << count << ',' << group.positions << ",[";
            group_separator = ",";
            const char* piece_separator = "";
            for (unsigned piece = 0; piece < group.by_piece.size(); ++piece) {
                const auto& cells = group.by_piece[piece];
                if (cells.empty())
                    continue;
                out << piece_separator << '[' << piece;
                piece_separator = ",";
                for (unsigned square = 0; square < cells.size(); ++square)
                    if (cells[square])
                        out << ',' << square << ',' << cells[square];
                out << ']';
            }
            out << "]]";
        }
        out << "]}\n";
    }

    Count positions = 0;

private:
    unsigned squares;
    unsigned colored_types;
    std::vector<PieceCountGroup> groups;
};

void scan_source(training_data::IndexedTrainingDataSource& reader, Heatmap& heatmap) {
    if (const auto blocks = reader.physical_block_count()) {
        for (Count block = 0; block < blocks; ++block)
            for (const auto& entry : reader.read_block(block))
                heatmap.add(entry.pos);
    } else {
        for (Count i = 0; i < reader.record_count(); ++i)
            heatmap.add(reader.read_record(i).pos);
    }
    if (heatmap.positions != reader.record_count())
        throw std::runtime_error("Decoded position count differs from the corpus index");
}

void scan_packed(const std::string& path, unsigned width, training_data::VariantPtr config,
                 Heatmap& heatmap) {
    if (width != 72 && width != 136)
        throw std::invalid_argument("Raw PackedSfen requires 72- or 136-byte records");
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open training data: " + path);
    bin::BatchStorage storage(std::move(config), 1);
    auto entry = storage.entry(0);
    const auto& cfg = *entry.pos.config;
    if (cfg.squares > 128 || (cfg.squares == 128 && cfg.KING_SQUARES == 1)
        || cfg.PIECE_TYPES - unsigned(cfg.KING_SQUARES > 1) > 16)
        throw std::invalid_argument("PackedSfen schema exceeds coordinate/type capacity");
    std::array<std::uint8_t, 136> bytes{};
    while (file.read(reinterpret_cast<char*>(bytes.data()), width)) {
        bin::decode_packed(bytes.data(), width - 8, entry);
        heatmap.add(entry.pos);
    }
    if (!file.eof() || file.gcount())
        throw std::runtime_error("Incomplete PackedSfen record or read error (check --record-bytes)");
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    if (argc != 10 && argc != 13) {
        std::cerr << "Usage: piece-heatmap-count CORPUS FILES RANKS PIECE_TYPES PIECE_COUNT "
                     "KING_SQUARES USE_POCKETS RECORD_BYTES RAW_PACKED "
                     "[DECODER VARIANT VARIANT_INI]\n";
        return 2;
    }
    try {
        const auto arg = [&](int i) { return std::filesystem::path(argv[i]).u8string(); };
        const auto config = std::make_shared<const training_data::VariantConfig>(
            number(arg(2)), number(arg(3)), number(arg(4)), number(arg(5)), number(arg(6)), number(arg(7)));
        const auto width = number(arg(8));
        const auto raw_packed = number(arg(9));
        const auto path = arg(1);
        Heatmap heatmap(*config);
        if (raw_packed) {
            auto extension = std::filesystem::u8path(path).extension().u8string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
            if (extension != ".bin")
                throw std::invalid_argument("Raw PackedSfen mode requires a .bin file");
            scan_packed(path, width, config, heatmap);
        } else {
            training_data::BinzOptions options;
            options.verify_checksums = true;
            if (argc == 13) {
                options.replay_library = arg(10);
                options.variant = arg(11);
                options.variant_config = arg(12);
            }
            scan_source(*training_data::open_indexed_training_data_source(path, width, config, options), heatmap);
        }
        if (!heatmap.positions)
            throw std::runtime_error("Training dataset is empty");
        heatmap.write(std::cout);
        if (!std::cout)
            throw std::runtime_error("Could not write histogram");
    } catch (const std::exception& error) {
        std::cerr << "piece-heatmap-count: " << error.what() << '\n';
        return 1;
    }
}
