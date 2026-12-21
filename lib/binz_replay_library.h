#pragma once
#include "binz_replay_api.h"
#include "variant_config.h"
#include <array>
#include <filesystem>
#include <memory>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace training_data {
struct BinzOptions {
    bool verify_checksums = false;
    std::string replay_library, variant, variant_config;
};

class ReplayLibrary {
#ifdef _WIN32
    using Handle = HMODULE;
    struct CloseLibrary { void operator()(HINSTANCE h) const { FreeLibrary(h); } };
#else
    using Handle = void *;
    struct CloseLibrary { void operator()(void *h) const { dlclose(h); } };
#endif
    std::unique_ptr<std::remove_pointer_t<Handle>, CloseLibrary> library;
    ReplayDecode decode_fn;
    std::unique_ptr<void, ReplayClose> context;

    static Handle open(const std::string &path) {
#ifdef _WIN32
        auto handle = LoadLibraryW(std::filesystem::u8path(path).c_str());
#else
        auto handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        if (!handle)
            throw std::runtime_error("Cannot load FSF replay library: " + path);
        return handle;
    }

    template <typename F> F find(const char *name) {
#ifdef _WIN32
        auto address = GetProcAddress(library.get(), name);
#else
        auto address = dlsym(library.get(), name);
#endif
        if (!address)
            throw std::runtime_error("FSF replay library is missing symbol: " + std::string(name));
        return reinterpret_cast<F>(address);
    }

public:
    ReplayLibrary(const BinzOptions &options, const VariantConfig &config)
        : library(open(options.replay_library)), decode_fn(find<ReplayDecode>("binz_replay_decode")),
          context(nullptr, find<ReplayClose>("binz_replay_close")) {
        if (find<ReplayVersion>("binz_replay_abi")() != replay_abi)
            throw std::runtime_error("Incompatible FSF replay library ABI");
        const auto create = find<ReplayOpen>("binz_replay_open");
        std::array<char, 512> error{};
        context.reset(create(options.variant.c_str(), options.variant_config.c_str(),
                             config.FILES, config.RANKS, config.PIECE_TYPES, config.KING_SQUARES,
                             error.data(), error.size()));
        if (!context)
            throw std::runtime_error(error.data());
    }

    void decode(const std::string &fen, unsigned descriptor, const std::uint8_t *moves,
                std::size_t size, std::size_t move_count,
                const std::uint8_t *excluded, const std::uint8_t *starts,
                std::vector<std::uint16_t> &rows, std::size_t count) {
        std::array<char, 512> error{};
        if (!decode_fn(context.get(), fen.c_str(), descriptor, moves, size, move_count,
                       excluded, starts, rows.data(), count, error.data(), error.size()))
            throw std::runtime_error(error.data());
    }
};
} // namespace training_data
