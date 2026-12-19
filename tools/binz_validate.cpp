#include "../lib/binz_training_data_source.h"
#include <iostream>

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    if (argc != 2) {
        std::cerr << "Usage: binz-validate CORPUS.binz\n";
        return 2;
    }
    try {
        training_data::BinzOptions options;
        options.verify_checksums = true;
        training_data::BinzTrainingDataSource reader(std::filesystem::path(argv[1]).u8string(),
                                                      training_data::default_variant(), options);
        reader.validate();
        std::cout << "Validated " << reader.record_count() << " positions across "
                  << reader.physical_block_count() << " BINZ blocks\n";
    } catch (const std::exception &error) {
        std::cerr << "binz-validate: " << error.what() << '\n';
        return 1;
    }
}
