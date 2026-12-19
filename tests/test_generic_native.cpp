// Native ABI/ownership/error checks; also run standalone under ASan/UBSan.
#include "../training_data_loader.cpp"
#include <chrono>
#include <filesystem>

static void check(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
struct TestFile {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("fsf-generic-" +
         std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count()) + ".bin");
    ~TestFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

static void check_packed_binz(unsigned width, bool has_kings) {
    TestFile file;
    file.path.replace_extension(".binz");
    constexpr unsigned squares = 90;
    constexpr unsigned types = 15;
    std::vector<std::uint8_t> raw(width);
    unsigned bit = 0;
    const auto put_bits = [&](unsigned value, unsigned bits) {
        for (unsigned i = 0; i < bits; ++i, ++bit)
            raw[bit / 8] |= ((value >> i) & 1) << (bit % 8);
    };
    put_bits(1, 1);
    put_bits(has_kings ? 0 : squares, 7);
    put_bits(has_kings ? squares - 1 : squares, 7);
    for (unsigned square = 0; square < squares; ++square) {
        if (has_kings && (square == 0 || square == squares - 1))
            continue;
        put_bits(square < 46 ? 1 : 0, square < 46 ? 6 : 1);
    }
    for (unsigned pocket = 0; pocket < 2 * types; ++pocket)
        put_bits(pocket == 2 * types - (has_kings ? 2 : 1) ? 2 : 0, width == 136 ? 7 : 5);
    put_bits(0, 28);
    check(width == 136 ? bit > 512 : bit <= 512, "unexpected PackedSfen fixture size");
    DtxTrainingRecord::put(raw.data() + width - 8, std::uint16_t(-123), 2);
    DtxTrainingRecord::put(raw.data() + width - 6, 456, 2);
    DtxTrainingRecord::put(raw.data() + width - 4, 789, 2);
    raw[width - 2] = 255;
    std::vector<std::uint8_t> frame(ZSTD_compressBound(width));
    auto codec = std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)>(ZSTD_createCCtx(), ZSTD_freeCCtx);
    check(codec && !ZSTD_isError(ZSTD_CCtx_setParameter(codec.get(), ZSTD_c_checksumFlag, 1)),
          "Cannot enable Zstd checksum");
    const auto size = ZSTD_compress2(codec.get(), frame.data(), frame.size(), raw.data(), raw.size());
    check(!ZSTD_isError(size), "Fixture compression failed");
    constexpr unsigned payload = binz::header_size + 16 + 4;
    std::array<std::uint8_t, payload> prefix{};
    std::copy(binz::magic.begin(), binz::magic.end(), prefix.begin());
    binz::put(prefix.data() + 4, binz::packedsfen, 2);
    binz::put(prefix.data() + 6, 1, 8);
    binz::put(prefix.data() + 14, 1, 4);
    prefix[18] = width;
    prefix[19] = 1;
    binz::put(prefix.data() + 20, payload, 8);
    binz::put(prefix.data() + 28, payload + size, 8);
    binz::put(prefix.data() + 36, binz::crc32c(0xffffffffu, prefix.data(), 36) ^ 0xffffffffu, 4);
    std::ofstream output(file.path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(prefix.data()), prefix.size());
    output.write(reinterpret_cast<const char *>(frame.data()), size);
    output.write(reinterpret_cast<const char *>(binz::trailer.data()), binz::trailer.size());
    output.close();

    auto cfg = std::make_shared<const VariantConfig>(9, 10, types, 49, has_kings ? squares : 1, 1);
    BinzOptions options;
    options.verify_checksums = true;
    auto source = open_indexed_training_data_source(file.path.u8string(), 72, cfg, options);
    check(source->record_count() == 1 && source->physical_block_count() == 1, "BINZ header did not select PackedSfen");
    check(source->buffer_ranges({{0, 1}}) == 1, "Could not buffer largedata record");
    bin::BatchStorage storage(cfg, 1);
    auto entry = storage.entry(0);
    source->read_buffered_into(0, entry);
    check(entry.pos.pieceCount() == 46 + unsigned(has_kings) && entry.pos.sideToMove() == chess::Color::Black &&
          entry.pos.getHandCount(chess::make_piece(types - (has_kings ? 2 : 1), chess::Color::Black)) == 2 &&
          entry.pos.kingSquare(chess::Color::White) == (has_kings ? 0 : squares) &&
          entry.pos.kingSquare(chess::Color::Black) == (has_kings ? squares - 1 : squares),
          "PackedSfen position mismatch");
    check(entry.score == -123 && entry.move == 456 && entry.ply == 789 && entry.result == -1,
          "largedata metadata mismatch");
}

int main() {
    try {
        check_packed_binz(72, true);
        check_packed_binz(136, true);
        check_packed_binz(136, false);
        TestFile file;
        CompactTrainingRecord::Codec codec;
        CompactTrainingRecord::Entry input;
        input.kings = {0, 63};
        input.pieces = {{1, 4, 0}};
        input.score = 31999;
        input.result = 1;
        std::uint8_t bytes[8];
        std::string error;
        check(codec.reset(64, 5, 8, error) && codec.encode(input, bytes, error), "fixture encode failed");
        std::ofstream out(file.path, std::ios::binary);
        out.write(reinterpret_cast<char *>(bytes), 8);
        out.close();
        auto name = file.path.u8string();
        for (unsigned iteration = 0; iteration < 30; ++iteration) {
            auto *ctx = create_variant_context(8, 8, 6, 32, 64, 0);
            check(ctx, "context failed");
            auto *stream = iteration % 2
                ? create_buffered_prp_batch_stream(ctx, "HalfKAv2^", 4, name.c_str(), 2, false, 0,
                                                    17, 3, 8, 17, 3)
                : create_generic_batch_stream(ctx, "HalfKAv2^", 4, name.c_str(), 2, false, false, 0,
                                                17, 3, 8, true);
            check(stream, "stream failed");
            destroy_variant_context(ctx);
            unsigned count = 0;
            while (auto *batch = fetch_next_generic_batch(stream)) {
                check(batch->size == 1 && batch->num_inputs == 45824 && batch->max_active_features == 64,
                      "batch dimensions changed");
                check(batch->score[0] == 31999 && batch->outcome[0] == 1, "targets changed");
                check(batch->num_active_white_features == 6 && batch->num_active_black_features == 6,
                      "features changed");
                ++count;
                destroy_sparse_batch(batch);
            }
            check(count == 1 && !*get_prp_last_error(), "finite epoch failed");
            destroy_sparse_batch_stream(stream);
        }
        // Forces feature construction to throw after allocating its arrays.
        auto *ctx = create_variant_context(8, 8, 6, 32, 9, 0);
        auto *stream = create_generic_batch_stream(ctx, "HalfKAv2^", 4, name.c_str(), 2, false, false, 0, 17,
                                                   3, 8, true);
        check(stream, "error stream creation failed");
        check(!fetch_next_generic_batch(stream) && *get_prp_last_error(), "worker error did not reach ABI");
        destroy_variant_context(ctx);
        destroy_sparse_batch_stream(stream);
        check(!create_variant_context(0, 8, 6, 32, 64, 0), "invalid context accepted");
        std::cout << "Generic native ABI, context lifetime, batch ownership and worker errors passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
