#include "bitboard.h"
#include "binz_replay_move.h"
#include "endgame.h"
#include "evaluate.h"
#include "misc.h"
#include "piece.h"
#include "position.h"
#include "psqt.h"
#include "uci.h"
#include "variant.h"
#include "../lib/binz_replay_api.h"

#include <cstdio>
#include <limits>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define REPLAY_EXPORT __declspec(dllexport)
#else
#define REPLAY_EXPORT __attribute__((visibility("default")))
#endif

namespace {
using namespace Stockfish;
constexpr auto empty_piece = std::numeric_limits<std::uint16_t>::max();

struct Engine {
    std::mutex mutex;
    std::string config, variant;
    bool ready = false;

    const Variant *get(const char *name, const char *path) {
        if (!ready) {
            if (*path && !std::ifstream(std::filesystem::u8path(path)))
                throw std::invalid_argument("Cannot read FSF replay variant configuration");
            static char executable[] = "binz_replay";
            static char *argv[] = {executable, nullptr};
            pieceMap.init();
            variants.init();
            CommandLine::init(1, argv);
            UCI::init(Options);
            Bitboards::init();
            Position::init();
            Bitbases::init();
            Endgames::init();
            // Replay uses threadless positions. Joining a search worker during
            // Windows DLL detach can deadlock under the loader lock.
            UCI::setoption("Use NNUE", "false");
            ready = true;
            config = path;
            if (!config.empty())
                UCI::setoption("VariantPath", config);
        }
        if (config != path || (!variant.empty() && variant != name))
            throw std::invalid_argument("An FSF replay library instance uses one variant configuration");
        const auto found = variants.find(name);
        if (found == variants.end() || found->second->twoBoards)
            throw std::invalid_argument("FSF replay needs a supported single-board variant");
        variant = name;
        UCI::init_variant(found->second);
        PSQT::init(found->second);
        return found->second;
    }

    ~Engine() {
        if (ready) {
            variants.clear_all();
            pieceMap.clear_all();
        }
    }
};
Engine &engine() {
    static Engine instance;
    return instance;
}

struct Replay {
    const Variant *rules;
    unsigned files, ranks, types, king_squares;
    std::array<std::uint16_t, PIECE_NB> ids{};
    std::vector<StateInfo, AlignedAllocator<StateInfo>> states;
    Tools::ReplayMoveCodec move_codec;

    Replay(const Variant *v, unsigned f, unsigned r, unsigned t, unsigned k)
        : rules(v), files(f), ranks(r), types(t), king_squares(k), move_codec(*v) {
        StateInfo state;
        Position pos;
        pos.set(rules, rules->startFen, false, &state, nullptr);
        if (unsigned(pos.files()) != files || unsigned(pos.ranks()) != ranks ||
            unsigned(popcount(pos.piece_types())) != types || bool(pos.nnue_king()) != (king_squares > 1))
            throw std::invalid_argument("FSF build or variant does not match the trainer configuration");

        ids.fill(empty_piece);
        for (auto pieces = pos.piece_types(); pieces;) {
            const auto type = pop_lsb(pieces);
            // The PackedSfen codec places the reference king at the end.
            const unsigned id = type == pos.nnue_king() ? types - 1 : rules->pieceIndex[type];
            for (Color color : Colors)
                ids[make_piece(color, type)] = 2 * id + unsigned(color);
        }
    }

    void emit(const Position &pos, std::uint16_t *row) const {
        for (unsigned rank = 0; rank < ranks; ++rank)
            for (unsigned file = 0; file < files; ++file)
                *row++ = ids[pos.piece_on(make_square(File(file), Rank(rank)))];
        const auto coloured_types = 2 * (types + unsigned(king_squares == 1));
        std::fill_n(row, coloured_types, 0);
        for (auto pieces = pos.piece_types(); pieces;) {
            auto type = pop_lsb(pieces);
            for (Color color : Colors)
                row[ids[make_piece(color, type)]] = pos.count_in_hand(color, type);
        }
        const auto ply = pos.game_ply();
        if (ply < 0 || ply > std::numeric_limits<std::uint16_t>::max())
            throw std::runtime_error("FSF replay ply exceeds trainer capacity");
        row[coloured_types] = std::uint16_t(ply);
        row[coloured_types + 1] = pos.side_to_move();
    }

    template<class NextMove>
    void decode(const char *checkpoint, NextMove next_move, std::size_t count,
                const std::uint8_t *excluded, const std::uint8_t *starts, std::uint16_t *rows,
                std::size_t expected) {
        const auto bit = [](const std::uint8_t *flags, std::size_t i) { return (flags[i / 8] >> (i % 8)) & 1u; };
        if (!count || (!bit(starts, 0) && !*checkpoint))
            throw std::runtime_error("Missing replay starting position");
        // The undo chain only needs to hold one contiguous game segment.
        std::size_t longest = 0, first = 0;
        for (std::size_t i = 1; i < count; ++i) {
            if (bit(starts, i)) {
                longest = std::max(longest, i - first);
                first = i;
            }
        }
        states.resize(std::max(longest, count - first) + 1);
        Position pos;
        std::size_t ply = 0;
        if (*checkpoint) {
            pos.set(rules, checkpoint, false, &states[0], nullptr);
            if (pos.fen() != checkpoint)
                throw std::runtime_error("FSF cannot restore the replay checkpoint");
        }
        const auto stride = files * ranks + 2 * (types + unsigned(king_squares == 1)) + 2;
        std::size_t actual = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (bit(starts, i)) {
                ply = 0;
                pos.set(rules, rules->startFen, false, &states[0], nullptr);
            }
            if (!bit(excluded, i)) {
                if (actual == expected)
                    throw std::runtime_error("Replay emits more positions than expected");
                emit(pos, rows + stride * actual++);
            }
            const auto move = next_move(pos, i);
            if (!is_ok(move) || !pos.pseudo_legal(move) || !pos.legal(move))
                throw std::runtime_error("Invalid played move " + std::to_string(std::uint64_t(move)) +
                                         " at block move " + std::to_string(i) + ": " + pos.fen());
            pos.do_move(move, states[++ply]);
        }
        if (actual != expected)
            throw std::runtime_error("Replay position count mismatch");
    }
};
} // namespace

extern "C" {
REPLAY_EXPORT unsigned binz_replay_abi() { return training_data::replay_abi; }

REPLAY_EXPORT void *binz_replay_open(const char *name, const char *path, unsigned files, unsigned ranks,
                                    unsigned types, unsigned kings, char *error, std::size_t capacity) {
    try {
        const std::lock_guard lock(engine().mutex);
        return new Replay(engine().get(name, path), files, ranks, types, kings);
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
        return nullptr;
    }
}

REPLAY_EXPORT void binz_replay_close(void *ctx) { delete static_cast<Replay *>(ctx); }

REPLAY_EXPORT bool binz_replay_decode(void *ctx, const char *fen, unsigned descriptor,
    const std::uint8_t *moves, std::size_t size, std::size_t count, const std::uint8_t *excluded,
    const std::uint8_t *starts, std::uint16_t *rows, std::size_t expected,
    char *error, std::size_t capacity) {
    try {
        const std::lock_guard lock(engine().mutex);
        auto *replay = static_cast<Replay *>(ctx);
        const binz_wire::Widths fields(descriptor);
        if (!descriptor || descriptor > 255 || !replay->move_codec.supports(fields))
            throw std::runtime_error("Invalid portable replay ID widths");
        binz_wire::Reader reader(moves, size);
        replay->decode(fen, [&](const Position& pos, std::size_t i) {
            Move move;
            if (!replay->move_codec.decode(reader, fields, pos, move))
                throw std::runtime_error("Invalid portable delta at block move " + std::to_string(i));
            return move;
        }, count, excluded, starts, rows, expected);
        if (reader.end() != moves + size)
            throw std::runtime_error("Invalid portable replay move stream length");
        return true;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
        return false;
    }
}
}
