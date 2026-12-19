#pragma once
#include "nnue_training_data_formats.h"

namespace training_data {
class IndexedTrainingDataSource {
  public:
    using Index = std::uint64_t;
    struct Range {
        Index start, count;
    };
    virtual Index record_count() const = 0;
    virtual bool legacy_packed() const { return false; }
    virtual VariantPtr config() const { return nullptr; }
    // Convenience view is valid until the next read. Batch readers supply
    // their own stable row storage through read_into().
    virtual bin::TrainingDataEntry read_record(Index index) = 0;
    virtual void read_into(Index index, bin::TrainingDataEntry &entry) { entry = read_record(index); }
    // Storage owns the buffered representation. These indices are logical
    // records; permutations and future backends need not know byte offsets.
    virtual Index buffer_ranges(const std::vector<Range> &) {
        throw std::runtime_error("Training-data backend does not support bulk reads");
    }
    virtual void read_buffered_into(Index, bin::TrainingDataEntry &) {
        throw std::runtime_error("Training-data backend does not support buffered records");
    }
    virtual Index physical_block_count() const { return 0; }
    virtual const std::vector<bin::TrainingDataEntry> &read_block(Index) {
        throw std::runtime_error("Training data source does not support indexed blocks");
    }
    virtual ~IndexedTrainingDataSource() = default;
};
} // namespace training_data
