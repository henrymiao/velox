/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <boost/sort/pdqsort/pdqsort.hpp>
#include <cstddef>
#include <cstdint>
#include <new>

namespace facebook::velox::exec {

/// Sorts fixed-size normalized entries in place with branchless PDQSort.
template <uint32_t kEntrySize>
class EntryPdqSort {
  static_assert(
      kEntrySize == 0 ||
      (kEntrySize >= 16 && kEntrySize % sizeof(uint64_t) == 0));

  // Local copies, including the pivot, must have the same layout as entries
  // in the normalized key buffer. The run-time size never uses FixedEntry.
  struct FixedEntry {
    static constexpr size_t kNumKeyWords = kEntrySize > sizeof(char*)
        ? (kEntrySize - sizeof(char*)) / sizeof(uint64_t)
        : 1;
    uint64_t keys[kNumKeyWords];
    char* row;

    const char* data() const {
      return reinterpret_cast<const char*>(this);
    }
  };

 public:
  /// Starts the array lifetime before normalization fills 'buffer'. A
  /// run-time entry size (0) leaves the buffer untouched. An empty buffer
  /// may be null.
  EntryPdqSort(char* buffer, size_t numRows) : numRows_(numRows) {
    if constexpr (kEntrySize != 0) {
      static_assert(sizeof(FixedEntry) == kEntrySize);
      if (numRows != 0) {
        entries_ = ::new (buffer) FixedEntry[numRows];
      }
    }
  }

  template <typename TCompare>
  void pdqSort(const TCompare& compare) const {
    static_assert(kEntrySize != 0);
    if (numRows_ < 2) {
      return;
    }
    boost::sort::pdqsort_branchless(
        entries_,
        entries_ + numRows_,
        [&](const auto& left, const auto& right) {
          return compare(left.data(), right.data()) < 0;
        });
  }

 private:
  FixedEntry* entries_{nullptr};
  const size_t numRows_;
};

} // namespace facebook::velox::exec
