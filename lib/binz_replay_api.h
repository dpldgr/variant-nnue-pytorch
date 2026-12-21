#pragma once
#include <cstddef>
#include <cstdint>

// In-memory ABI between the trainer and the matching FSF build. A decoded row
// contains squares board codes, coloured_types pocket counts, then ply and turn.
// Piece codes use the trainer's dense type/color numbering.
namespace training_data {
constexpr unsigned replay_abi = 2;
using ReplayVersion = unsigned (*)();
using ReplayOpen = void *(*)(const char *, const char *, unsigned, unsigned, unsigned, unsigned,
                             char *, std::size_t);
using ReplayClose = void (*)(void *);
using ReplayDecode = bool (*)(void *, const char *, unsigned, const std::uint8_t *, std::size_t, std::size_t,
                              const std::uint8_t *, const std::uint8_t *, std::uint16_t *,
                              std::size_t, char *, std::size_t);
}
