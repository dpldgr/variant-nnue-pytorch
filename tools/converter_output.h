#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace training_tools {
namespace fs = std::filesystem;

class OutputFile {
  public:
    explicit OutputFile(const fs::path &destination) : destination_(destination), temporary_(destination) {
        if (fs::exists(destination_))
            throw std::runtime_error("The output file already exists");
        temporary_ += ".tmp";
#ifdef _WIN32
        file_ = _wfopen(temporary_.c_str(), L"wbx");
#else
        file_ = std::fopen(temporary_.c_str(), "wbx");
#endif
        if (!file_)
            throw std::runtime_error("Cannot create the temporary output file");
    }

    OutputFile(const OutputFile &) = delete;
    OutputFile &operator=(const OutputFile &) = delete;

    ~OutputFile() {
        if (file_)
            std::fclose(file_);
        if (!temporary_.empty()) {
            std::error_code ignored;
            fs::remove(temporary_, ignored);
        }
    }

    void write(const std::uint8_t *data, std::size_t size) {
        if (std::fwrite(data, 1, size, file_) != size)
            throw std::runtime_error("Failed to write output file");
    }

    void seek(std::uint64_t offset) {
#ifdef _WIN32
        if (offset > std::uint64_t(std::numeric_limits<std::int64_t>::max())
            || _fseeki64(file_, static_cast<std::int64_t>(offset), SEEK_SET))
#else
        if (offset > std::uint64_t(std::numeric_limits<off_t>::max())
            || fseeko(file_, static_cast<off_t>(offset), SEEK_SET))
#endif
            throw std::runtime_error("Failed to seek in output file");
    }

    void publish() {
        const auto result = std::fclose(file_);
        file_ = nullptr;
        if (result)
            throw std::runtime_error("Failed to close output file");
#ifdef _WIN32
        if (!MoveFileW(temporary_.c_str(), destination_.c_str()))
            throw std::system_error(int(GetLastError()), std::system_category(), "Cannot publish output file");
        temporary_.clear();
#else
        // A normal POSIX rename could overwrite an output created by another process.
        fs::create_hard_link(temporary_, destination_);
        std::error_code error;
        fs::remove(temporary_, error);
        if (!error)
            temporary_.clear();
#endif
    }

  private:
    fs::path destination_, temporary_;
    std::FILE *file_ = nullptr;
};
} // namespace training_tools
