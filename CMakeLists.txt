cmake_minimum_required(VERSION 3.20)

project(training_data_loader)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED 17)

add_library(training_data_loader SHARED training_data_loader.cpp)

find_package(Threads REQUIRED)
include(cmake/FsfReplay.cmake)
find_package(zstd CONFIG QUIET)
if(TARGET zstd::libzstd_static)
  set(loader_zstd zstd::libzstd_static)
else()
  include(FetchContent)
  set(ZSTD_BUILD_PROGRAMS OFF)
  set(ZSTD_BUILD_TESTS OFF)
  set(ZSTD_BUILD_SHARED OFF)
  set(ZSTD_BUILD_STATIC ON)
  set(ZSTD_LEGACY_SUPPORT OFF)
  FetchContent_Declare(zstd
    URL https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz
    URL_HASH SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
    SOURCE_SUBDIR build/cmake)
  FetchContent_MakeAvailable(zstd)
  set_property(DIRECTORY "${zstd_SOURCE_DIR}/build/cmake" PROPERTY EXCLUDE_FROM_ALL TRUE)
  set(loader_zstd libzstd_static)
endif()
target_link_libraries(training_data_loader Threads::Threads ${loader_zstd} ${CMAKE_DL_LIBS})

add_executable(dtxz-convert EXCLUDE_FROM_ALL tools/dtxz_convert.cpp)
target_link_libraries(dtxz-convert PRIVATE ${loader_zstd})
if(MINGW)
  target_link_options(dtxz-convert PRIVATE -municode)
endif()

add_executable(binz-convert EXCLUDE_FROM_ALL tools/binz_convert.cpp)
target_link_libraries(binz-convert PRIVATE ${loader_zstd})
if(MINGW)
  target_link_options(binz-convert PRIVATE -municode)
endif()

add_executable(piece-heatmap-count EXCLUDE_FROM_ALL tools/piece-heatmap-count.cpp)
target_link_libraries(piece-heatmap-count PRIVATE ${loader_zstd} ${CMAKE_DL_LIBS})
if(MINGW)
  target_link_options(piece-heatmap-count PRIVATE -municode)
endif()

add_executable(binz-validate EXCLUDE_FROM_ALL tools/binz_validate.cpp)
target_link_libraries(binz-validate PRIVATE ${loader_zstd} ${CMAKE_DL_LIBS})
if(MINGW)
  target_link_options(binz-validate PRIVATE -municode)
endif()

add_executable(dtx-to-bin EXCLUDE_FROM_ALL tools/dtx_to_bin.cpp)
if(MINGW)
  target_link_options(dtx-to-bin PRIVATE -municode)
endif()

install(
  TARGETS training_data_loader
  RUNTIME DESTINATION .
  LIBRARY DESTINATION .)

option(BUILD_PRP_TESTS "Build standalone permutation and indexed-reader tests" OFF)
if(BUILD_PRP_TESTS)
  enable_testing()
  add_executable(test_prp_reader tests/test_prp_reader.cpp)
  target_include_directories(test_prp_reader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(test_prp_reader PRIVATE ${loader_zstd})
  add_test(NAME prp_reader COMMAND test_prp_reader)
  add_executable(test_dtx_record tests/test_dtx_record.cpp)
  add_test(NAME dtx_record COMMAND test_dtx_record)
  add_executable(test_compact_record tests/test_compact_record.cpp)
  target_include_directories(test_compact_record PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME compact_record COMMAND test_compact_record)
  add_executable(test_generic_native tests/test_generic_native.cpp)
  target_link_libraries(test_generic_native Threads::Threads ${loader_zstd} ${CMAKE_DL_LIBS})
  add_test(NAME generic_native COMMAND test_generic_native)
endif()
