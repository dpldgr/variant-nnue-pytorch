#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace binz_wire {

enum Kind : unsigned {
    normal, en_passant, castle, promotion, drop, piece_promotion, piece_demotion,
    pass, drop_wall, cambodian_king, cambodian_fers, lion
};
constexpr unsigned kind_mask = 15;
constexpr unsigned piece_flag = 16;
constexpr unsigned auxiliary_flag = 32;
constexpr unsigned lion_square_bits = 8;

struct Widths {
    unsigned square, piece;
    explicit Widths(unsigned descriptor) : square((descriptor >> 4) + 1), piece((descriptor & 15) + 1) {}
};

inline unsigned bit_width(unsigned max_id) {
    unsigned bits = 1;
    while (max_id >>= 1)
        ++bits;
    return bits;
}

inline bool valid_tag(unsigned tag) {
    const auto kind = tag & kind_mask;
    const bool piece = tag & piece_flag, auxiliary = tag & auxiliary_flag;
    if ((tag & 0xc0) || kind > lion)
        return false;
    if (kind == pass || kind == drop_wall || kind == lion)
        return !piece && !auxiliary;
    if (kind == drop || kind == promotion)
        return piece;
    return !piece || ((kind == normal || kind == castle) && auxiliary);
}

inline unsigned square_fields(unsigned kind) {
    if (kind == lion)
        return 3;
    return kind == pass ? 0 : (kind == drop || kind == drop_wall) ? 1 : 2;
}

inline unsigned payload_bits(unsigned tag, Widths widths) {
    const auto kind = tag & kind_mask;
    return square_fields(kind) * (kind == lion ? lion_square_bits : widths.square)
         + ((tag & piece_flag) ? widths.piece : 0)
         + ((tag & auxiliary_flag) ? (kind == drop ? widths.piece : widths.square) : 0);
}

class Writer {
    std::vector<std::uint8_t> buffer;
    unsigned used = 0;

public:
    void put(unsigned value, unsigned width) {
        while (width) {
            if (!used)
                buffer.push_back(0);
            const unsigned chunk = std::min(width, 8 - used);
            buffer.back() |= (value & ((1u << chunk) - 1)) << used;
            used = (used + chunk) % 8;
            value >>= chunk;
            width -= chunk;
        }
    }

    const std::vector<std::uint8_t>& bytes() const { return buffer; }
    void clear() { buffer.clear(); used = 0; }
};

class Reader {
    const std::uint8_t* data;
    std::size_t remaining;
    unsigned offset = 0;

public:
    Reader(const std::uint8_t* source, std::size_t size) : data(source), remaining(size) {}

    bool get(unsigned width, unsigned& value) {
        value = 0;
        unsigned shift = 0;
        while (width) {
            if (!remaining)
                return false;
            const unsigned chunk = std::min(width, 8 - offset);
            value |= unsigned((*data >> offset) & ((1u << chunk) - 1)) << shift;
            offset += chunk;
            shift += chunk;
            width -= chunk;
            if (offset == 8) {
                offset = 0;
                ++data;
                --remaining;
            }
        }
        return true;
    }

    bool skip(unsigned width) {
        const unsigned bytes = (offset + width) / 8;
        const unsigned tail = (offset + width) % 8;
        if (bytes > remaining || (bytes == remaining && tail))
            return false;
        data += bytes;
        remaining -= bytes;
        offset = tail;
        return true;
    }

    // Only the last byte of the move stream can contain padding.
    const std::uint8_t* end() const {
        if (offset && (*data >> offset))
            return nullptr;
        return data + (offset != 0);
    }
};

} // namespace binz_wire
