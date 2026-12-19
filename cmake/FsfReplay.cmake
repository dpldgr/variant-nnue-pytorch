set(FSF_REPLAY_SOURCE "" CACHE PATH "Root of the Fairy-Stockfish checkout used for datagen")
option(FSF_REPLAY_LARGEBOARDS "Match a Fairy-Stockfish largeboards=yes datagen build" OFF)
option(FSF_REPLAY_LARGEDATA "Match a Fairy-Stockfish largedata=yes datagen build" OFF)
if(FSF_REPLAY_SOURCE)
    set(fsf_src "${FSF_REPLAY_SOURCE}/src")
    if(NOT EXISTS "${fsf_src}/position.h")
        message(FATAL_ERROR "FSF_REPLAY_SOURCE must point to a Fairy-Stockfish checkout")
    endif()
    set(fsf_sources
        benchmark.cpp bitbase.cpp bitboard.cpp endgame.cpp evaluate.cpp material.cpp misc.cpp
        movegen.cpp movepick.cpp pawns.cpp position.cpp psqt.cpp search.cpp thread.cpp timeman.cpp
        tt.cpp uci.cpp ucioption.cpp tune.cpp syzygy/tbprobe.cpp partner.cpp parser.cpp piece.cpp
        variant.cpp nnue/features/half_ka_v2_variants.cpp nnue/evaluate_nnue.cpp
        nnue/features/half_ka_v2.cpp tools/validate_training_data.cpp tools/sfen_packer.cpp
        tools/sfen_stream.cpp tools/training_data_generator.cpp tools/training_data_generator_nonpv.cpp
        tools/puzzle_generator.cpp tools/opening_book.cpp tools/convert.cpp tools/transform.cpp tools/stats.cpp)
    list(TRANSFORM fsf_sources PREPEND "${fsf_src}/")
    add_library(binz_replay SHARED tools/fsf_replay.cpp tools/fsf_replay_xboard.cpp ${fsf_sources})
    target_include_directories(binz_replay PRIVATE "${fsf_src}")
    target_compile_definitions(binz_replay PRIVATE NNUE_EMBEDDING_OFF
        DATA_SIZE=$<IF:$<BOOL:${FSF_REPLAY_LARGEDATA}>,1024,512>)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        target_compile_definitions(binz_replay PRIVATE IS_64BIT)
    endif()
    if(FSF_REPLAY_LARGEBOARDS)
        target_compile_definitions(binz_replay PRIVATE LARGEBOARDS PRECOMPUTED_MAGICS)
    endif()
    if(NOT WIN32)
        target_compile_definitions(binz_replay PRIVATE USE_PTHREADS)
    endif()
    set_target_properties(binz_replay PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    target_link_libraries(binz_replay PRIVATE Threads::Threads)
    install(TARGETS binz_replay RUNTIME DESTINATION . LIBRARY DESTINATION .)
endif()
