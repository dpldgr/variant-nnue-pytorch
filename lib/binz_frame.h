#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace training_data::binz {
inline constexpr std::array<std::uint8_t, 4> magic{0x79, 0x11, 0xae, 0xd8};
inline constexpr std::array<std::uint8_t, 4> trailer{0xca, 0x19, 0xa5, 0x47};
inline constexpr unsigned header_size = 20;
inline constexpr unsigned packedsfen = 1;
inline constexpr unsigned replay = 2;

inline std::uint64_t get(const std::uint8_t *p, unsigned size) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < size; ++i)
        value |= std::uint64_t(p[i]) << (8 * i);
    return value;
}

inline void put(std::uint8_t *p, std::uint64_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i)
        p[i] = std::uint8_t(value >> (8 * i));
}

constexpr auto crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto crc = i;
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0x82f63b78u : 0);
        table[i] = crc;
    }
    return table;
}

inline std::uint32_t crc32c(std::uint32_t crc, const std::uint8_t *data, std::size_t size) {
    static constexpr auto table = crc_table();
    for (std::size_t i = 0; i < size; ++i)
        crc = table[(crc ^ data[i]) & 255] ^ (crc >> 8);
    return crc;
}
} // namespace training_data::binz
