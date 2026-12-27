#pragma once

#include "../lib/binz_replay_wire.h"
#include "position.h"
#include "variant.h"

#include <array>
#include <string>
#include <utility>

namespace Stockfish::Tools {

class ReplayMoveCodec {
    unsigned files, ranks;
    std::array<unsigned, PIECE_TYPE_NB> piece_ids{};
    std::vector<PieceType> native_pieces;
    unsigned descriptor;

    template<class Rules>
    static auto symbol(const Rules& rules, Piece piece, int) -> decltype(rules.pieceToSymbol[piece]) {
        return rules.pieceToSymbol[piece];
    }

    template<class Rules>
    static std::string symbol(const Rules& rules, Piece piece, long) {
        return std::string(1, rules.pieceToChar[piece]);
    }

    unsigned square_id(Square square) const {
        if (unsigned(file_of(square)) >= files || unsigned(rank_of(square)) >= ranks)
            return files * ranks;
        return unsigned(rank_of(square)) * files + unsigned(file_of(square));
    }

    Square native_square(unsigned id) const {
        return make_square(File(id % files), Rank(id / files));
    }

public:
    explicit ReplayMoveCodec(const Variant& rules)
        : files(unsigned(rules.maxFile) + 1), ranks(unsigned(rules.maxRank) + 1) {
        std::vector<std::pair<std::string, PieceType>> pieces;
        for (auto types = rules.pieceTypes; types;) {
            const auto type = pop_lsb(types);
            pieces.emplace_back(symbol(rules, make_piece(WHITE, type), 0), type);
        }
        std::sort(pieces.begin(), pieces.end());
        for (const auto& entry : pieces) {
            piece_ids[entry.second] = native_pieces.size();
            native_pieces.push_back(entry.second);
        }
        const auto square_bits = std::max(2u, binz_wire::bit_width(files * ranks - 1));
        descriptor = ((square_bits - 1) << 4)
                   | (binz_wire::bit_width(unsigned(native_pieces.size() - 1)) - 1);
    }

    unsigned widths() const { return descriptor; }

    static unsigned classify(const Position& pos, Move move) {
        using namespace binz_wire;
        const auto native = type_of(move);
        if (native != SPECIAL)
            return unsigned(native) >> (2 * SQUARE_BITS);
        if (from_sq(move) != to_sq(move))
            return type_of(pos.piece_on(from_sq(move))) == KING ? cambodian_king : cambodian_fers;
        return pos.wall_or_move() ? drop_wall : pass;
    }

    bool encode(Move move, unsigned kind, bool wall, binz_wire::Writer& writer) const {
        using namespace binz_wire;
        const auto fields = Widths(descriptor);
        if (kind > cambodian_fers)
            return false;
        if (kind == pass) {
            writer.put(kind, 8);
            return true;
        }
        const auto from = square_fields(kind) == 2 ? square_id(from_sq(move)) : 0;
        const auto to = square_id(kind == drop_wall ? gating_square(move) : to_sq(move));
        const auto piece = kind == drop ? dropped_piece_type(move) : gating_type(move);
        const bool auxiliary = kind == drop ? in_hand_piece_type(move) != piece
                             : kind != drop_wall && (wall || is_gating(move));
        const auto extra = !auxiliary ? 0 : kind == drop ? piece_ids[in_hand_piece_type(move)]
                                                       : square_id(gating_square(move));
        if (from >= files * ranks || to >= files * ranks ||
            (auxiliary && kind != drop && extra >= files * ranks))
            return false;
        const unsigned tag = kind | (piece ? piece_flag : 0) | (auxiliary ? auxiliary_flag : 0);
        if (!valid_tag(tag))
            return false;
        writer.put(tag, 8);
        if (square_fields(kind) == 2)
            writer.put(from, fields.square);
        writer.put(to, fields.square);
        if (piece)
            writer.put(piece_ids[piece], fields.piece);
        if (auxiliary)
            writer.put(extra, kind == drop ? fields.piece : fields.square);
        return true;
    }

    bool supports(binz_wire::Widths fields) const {
        return files * ranks <= (1u << fields.square) && native_pieces.size() <= (1u << fields.piece);
    }

    bool decode(binz_wire::Reader& reader, binz_wire::Widths fields, const Position& pos, Move& move) const {
        using namespace binz_wire;
        unsigned tag;
        if (!reader.get(8, tag) || !valid_tag(tag))
            return false;
        const auto kind = tag & kind_mask;
        // This adapter targets the legacy FSF tools tree. Lion replay needs the runtime-geometry DLL.
        if (kind == lion)
            return false;
        const auto our_pieces = pos.pieces(pos.side_to_move());
        if (kind == pass || kind == drop_wall) {
            if (!our_pieces)
                return false;
            const auto kings = pos.pieces(pos.side_to_move(), KING);
            const auto anchor = kind == pass && kings ? lsb(kings) : lsb(our_pieces);
            unsigned target = 0;
            if (kind == drop_wall && (!reader.get(fields.square, target) || target >= files * ranks))
                return false;
            move = kind == pass ? make<SPECIAL>(anchor, anchor)
                                : make_gating<SPECIAL>(anchor, anchor, NO_PIECE_TYPE, native_square(target));
            return true;
        }

        unsigned from = 0, to, piece = 0, extra = 0;
        if ((square_fields(kind) == 2 && (!reader.get(fields.square, from) || from >= files * ranks)) ||
            !reader.get(fields.square, to) || to >= files * ranks ||
            ((tag & piece_flag) && (!reader.get(fields.piece, piece) || piece >= native_pieces.size())) ||
            ((tag & auxiliary_flag) && (!reader.get(kind == drop ? fields.piece : fields.square, extra) ||
                 extra >= (kind == drop ? native_pieces.size() : files * ranks))))
            return false;
        if (kind == drop) {
            move = make_drop(native_square(to), native_pieces[(tag & auxiliary_flag) ? extra : piece],
                             native_pieces[piece]);
            return true;
        }

        const auto origin = native_square(from);
        const auto destination = native_square(to);
        if ((kind == cambodian_king && type_of(pos.piece_on(origin)) != KING) ||
            (kind == cambodian_fers && type_of(pos.piece_on(origin)) != FERS))
            return false;
        const unsigned native_kind = kind >= cambodian_king ? 7 : kind;
        const PieceType pt = tag & piece_flag ? native_pieces[piece] : NO_PIECE_TYPE;
        const unsigned auxiliary_square = tag & auxiliary_flag ? unsigned(native_square(extra)) : 0;
        const auto word = (std::uint64_t(auxiliary_square) << (2 * SQUARE_BITS + MOVE_TYPE_BITS + PIECE_TYPE_BITS))
                        | (std::uint64_t(pt) << (2 * SQUARE_BITS + MOVE_TYPE_BITS))
                        | (std::uint64_t(native_kind) << (2 * SQUARE_BITS))
                        | (std::uint64_t(origin) << SQUARE_BITS) | std::uint64_t(destination);
        move = Move(word);
        return true;
    }
};

} // namespace Stockfish::Tools
