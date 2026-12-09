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
#include "velox/exec/PrefixSort.h"

#include <bit>
#include <cstring>
#include <type_traits>

#include <folly/ScopeGuard.h>

#include "velox/exec/prefixsort/FullSortKey.h"
#include "velox/external/timsort/TimSort.hpp"

using namespace facebook::velox::exec::prefixsort;

namespace facebook::velox::exec {

namespace {

/// Merges sorted runs in balanced passes. runEnds contains the exclusive end
/// of each non-empty run and its last entry equals rows.size().
template <typename Less>
void mergeSortedRuns(
    std::span<char*> rows,
    std::span<const size_t> runEnds,
    memory::MemoryPool* pool,
    Less less) {
  const memory::StlAllocator<char*> allocator(pool);
  for (size_t width = 1; width < runEnds.size(); width *= 2) {
    for (size_t i = 0; i + width < runEnds.size(); i += 2 * width) {
      const size_t middle = runEnds[i + width - 1];
      if (!less(rows[middle], rows[middle - 1])) {
        continue;
      }
      const size_t begin = i == 0 ? 0 : runEnds[i - 1];
      const size_t end = runEnds[std::min(i + 2 * width, runEnds.size()) - 1];
      gfx::timmerge(
          rows.data() + begin,
          rows.data() + middle,
          rows.data() + end,
          less,
          std::identity{},
          allocator);
    }
  }
}

// A run of minRun rows has minRun - 1 adjacent pairs. Probing every
// (minRun - 1)th pair therefore hits every such run in the unprocessed range.
// Only retain rows whose order has been verified by extending from that pair.
template <typename Compare, typename SortRange>
void sortEncodedRuns(
    std::span<char*> rows,
    char* buffer,
    size_t entrySize,
    memory::MemoryPool* pool,
    Compare compare,
    SortRange sortRange) {
  const size_t n = rows.size();
  auto entry = [&](size_t i) { return buffer + i * entrySize; };
  auto less = [&](size_t lhs, size_t rhs) {
    return compare(entry(lhs), entry(rhs)) < 0;
  };
  const size_t logSize = std::bit_width(n) - 1;
  const size_t minRun = 1 + (n - 1) / logSize;
  // At most logSize long runs, one gap between runs, and two outer gaps.
  std::array<size_t, 2 * std::numeric_limits<size_t>::digits + 1> ends;
  std::array<bool, ends.size()> reversed{};
  size_t runCount = 0;
  size_t gapBegin = 0;
  size_t next = 0;
  while (n - next >= minRun) {
    size_t begin = next + minRun - 2;
    size_t end = begin + 2;
    const bool descending = less(begin + 1, begin);
    while (begin > gapBegin && less(begin, begin - 1) == descending) {
      --begin;
    }
    while (end < n && less(end, end - 1) == descending) {
      ++end;
    }
    if (end - begin < minRun) {
      next += minRun - 1;
      continue;
    }
    if (gapBegin < begin) {
      sortRange(entry(gapBegin), begin - gapBegin);
      ends[runCount++] = begin;
    }
    reversed[runCount] = descending;
    ends[runCount++] = end;
    gapBegin = end;
    next = end;
  }
  if (gapBegin < n) {
    sortRange(entry(gapBegin), n - gapBegin);
    ends[runCount++] = n;
  }
  // Use the output span as an index into the encoded buffer. Only pointers
  // move during reversal and merging, even for wide entries.
  size_t begin = 0;
  for (size_t i = 0; i < runCount; ++i) {
    const size_t end = ends[i];
    for (size_t j = begin; j < end; ++j) {
      rows[j] = entry(reversed[i] ? end - 1 - (j - begin) : j);
    }
    begin = end;
  }
  if (runCount > 1) {
    mergeSortedRuns(
        rows, std::span(ends).first(runCount), pool, [&](char* lhs, char* rhs) {
          return compare(lhs, rhs) < 0;
        });
  }
}

template <typename Compare, typename RowAt>
void sortEncodedBuffer(
    std::span<char*> rows,
    char* buffer,
    size_t entrySize,
    char* swap,
    uint32_t radixKeyBytes,
    memory::MemoryPool* pool,
    bool reuseOrderedRanges,
    bool usePdqSort,
    Compare compare,
    RowAt rowAt) {
  PrefixSortRunner runner(entrySize, swap);
  auto sortRange = [&](char* begin, size_t count) {
    char* end = begin + count * entrySize;
    if (radixKeyBytes && count >= PrefixSortRunner::minRadixRows(entrySize)) {
      addThreadLocalRuntimeStat(
          "numFixedWidthRadixSortRows", RuntimeCounter(count));
      runner.radixSort(begin, end, radixKeyBytes, compare);
    } else if (usePdqSort) {
      runner.pdqSort(begin, end, compare);
    } else {
      runner.quickSort(begin, end, compare);
    }
  };
  if (reuseOrderedRanges) {
    addThreadLocalRuntimeStat(
        "numPrefixSortEncodedRows", RuntimeCounter(rows.size()));
    // The output span temporarily contains pointers into buffer. Restore row
    // addresses before releasing the encoded keys if a merge allocation fails.
    SCOPE_FAIL {
      for (size_t i = 0; i < rows.size(); ++i) {
        rows[i] = rowAt(buffer + i * entrySize);
      }
    };
    sortEncodedRuns(rows, buffer, entrySize, pool, compare, sortRange);
    for (auto& row : rows) {
      row = rowAt(row);
    }
  } else {
    sortRange(buffer, rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      rows[i] = rowAt(buffer + i * entrySize);
    }
  }
}

// When a tuple contains a nested key, encode through the last ordering
// column so equal nested values can be resolved without revisiting the row.
bool useFullSortKeys(
    const RowContainer& container,
    const std::vector<CompareFlags>& flags) {
  const auto& types = container.keyTypes();
  VELOX_CHECK_EQ(types.size(), flags.size());
  if (std::none_of(types.begin(), types.end(), [](const TypePtr& type) {
        return type->isArray() || type->isRow();
      })) {
    return false;
  }
  for (size_t i = 0; i < types.size(); ++i) {
    if (flags[i].equalsOnly || !flags[i].nullAsValue() ||
        !ContainerRowSerde::supportsSortKey(*types[i])) {
      return false;
    }
  }
  return true;
}

uint64_t
mergeWorkspace(size_t rows, bool reuseOrderedRanges, memory::MemoryPool* pool) {
  if (!reuseOrderedRanges) {
    return 0;
  }
  // Timmerge buffers at most the smaller half of a pair of runs.
  return checkedPlus<uint64_t>(
      checkedMultiply<uint64_t>(rows / 2, sizeof(char*)), pool->alignment());
}

// For alignment, 8 is faster than 4.
// If the alignment is changed from 8 to 4, you need to change bitswap64
// to bitswap32.
static constexpr int32_t kAlignment = 8;

template <typename T>
FOLLY_ALWAYS_INLINE void encodeRowColumn(
    const PrefixSortLayout& prefixSortLayout,
    column_index_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  const bool hasNullByte = prefixSortLayout.normalizedKeyHasNullByte[index];
  std::optional<T> value;
  if (!hasNullByte || !RowContainer::isNullAt(row, rowColumn)) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::memcpy(&value.emplace(), row + rowColumn.offset(), sizeof(T));
  }
  auto size = prefixSortLayout.encodeSizes[index];
  if constexpr (std::is_same_v<T, StringView>) {
    // A complete, variable-width string reserves one byte beyond the
    // maximum length to distinguish trailing zeros from padding. A uniform
    // string occupies its entire payload. Nulls have a separate marker.
    if (index < prefixSortLayout.nonPrefixSortStartIndex && value &&
        value->size() < size - hasNullByte) {
      const auto length = value->size();
      --size;
      prefixBuffer[prefixSortLayout.prefixOffsets[index] + size] =
          prefixSortLayout.encoders[index].isAscending() ? length : ~length;
    }
  }
  prefixSortLayout.encoders[index].encode(
      value,
      prefixBuffer + prefixSortLayout.prefixOffsets[index],
      size,
      hasNullByte);
}

FOLLY_ALWAYS_INLINE void extractRowColumnToPrefix(
    TypeKind typeKind,
    const PrefixSortLayout& prefixSortLayout,
    uint32_t index,
    const RowColumn& rowColumn,
    char* row,
    char* prefixBuffer) {
  switch (typeKind) {
    case TypeKind::BOOLEAN: {
      encodeRowColumn<bool>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::TINYINT: {
      encodeRowColumn<int8_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::SMALLINT: {
      encodeRowColumn<int16_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::INTEGER: {
      encodeRowColumn<int32_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::BIGINT: {
      encodeRowColumn<int64_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::REAL: {
      encodeRowColumn<float>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::DOUBLE: {
      encodeRowColumn<double>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::TIMESTAMP: {
      encodeRowColumn<Timestamp>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::HUGEINT: {
      encodeRowColumn<int128_t>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    case TypeKind::VARCHAR:
      [[fallthrough]];
    case TypeKind::VARBINARY: {
      encodeRowColumn<StringView>(
          prefixSortLayout, index, rowColumn, row, prefixBuffer);
      return;
    }
    default:
      VELOX_UNSUPPORTED(
          "prefix-sort does not support type kind: {}",
          TypeKindName::toName(typeKind));
  }
}

FOLLY_ALWAYS_INLINE int32_t alignmentPadding(int32_t size, int32_t alignment) {
  const auto extra = size % alignment;
  return extra == 0 ? 0 : alignment - extra;
}

FOLLY_ALWAYS_INLINE void bitsSwapByWord(uint64_t* address, int32_t bytes) {
  while (bytes != 0) {
    *address = __builtin_bswap64(*address);
    ++address;
    bytes -= kAlignment;
  }
}

FOLLY_ALWAYS_INLINE int
compareByWord(uint64_t* left, uint64_t* right, int32_t bytes) {
  while (bytes != 0) {
    if (*left == *right) {
      ++left;
      ++right;
      bytes -= kAlignment;
      continue;
    }
    if (*left > *right) {
      return 1;
    } else {
      return -1;
    }
  }
  return 0;
}

struct ColumnInfo {
  bool hasNulls;
  std::optional<uint32_t> maxStringLength;
  bool fixedStringLength;
};

template <typename GetColumnInfo>
PrefixSortLayout generateLayout(
    const std::vector<TypePtr>& types,
    const std::vector<CompareFlags>& compareFlags,
    uint32_t maxNormalizedKeySize,
    uint32_t maxStringPrefixLength,
    bool enabledRadixSort,
    GetColumnInfo getColumnInfo) {
  const uint32_t numKeys = types.size();
  std::vector<bool> normalizedKeyHasNullByte;
  normalizedKeyHasNullByte.reserve(numKeys);
  std::vector<uint32_t> prefixOffsets;
  prefixOffsets.reserve(numKeys);
  std::vector<uint32_t> encodeSizes;
  encodeSizes.reserve(numKeys);
  std::vector<PrefixSortEncoder> encoders;
  encoders.reserve(numKeys);

  // Calculate encoders and prefix-offsets, and stop the loop if a key that
  // cannot be normalized is encountered or only partial data of a key is
  // normalized.
  uint32_t normalizedKeySize{0};
  uint32_t numNormalizedKeys{0};

  bool lastPrefixKeyPartial{false};
  for (auto i = 0; i < numKeys; ++i) {
    if (types[i]->providesCustomComparison()) {
      break;
    }
    const auto info = getColumnInfo(i);
    const auto maxLength = info.maxStringLength;
    auto encodedSize = PrefixSortEncoder::encodedSize(
        types[i]->kind(),
        std::min(
            maxLength.value_or(maxStringPrefixLength), maxStringPrefixLength),
        info.hasNulls);
    if (!encodedSize.has_value() ||
        encodedSize.value() > maxNormalizedKeySize - normalizedKeySize) {
      break;
    }
    if (types[i]->isVarchar() || types[i]->isVarbinary()) {
      if (!maxLength || *maxLength > maxStringPrefixLength) {
        lastPrefixKeyPartial = true;
      } else if (!info.fixedStringLength) {
        // A fully stored variable-width string also needs its length byte.
        if (*maxLength <= UINT8_MAX &&
            *encodedSize < maxNormalizedKeySize - normalizedKeySize) {
          ++*encodedSize;
        } else {
          lastPrefixKeyPartial = true;
        }
      }
    }
    prefixOffsets.push_back(normalizedKeySize);
    encoders.push_back({compareFlags[i].ascending, compareFlags[i].nullsFirst});
    encodeSizes.push_back(encodedSize.value());
    normalizedKeyHasNullByte.push_back(info.hasNulls);
    normalizedKeySize += encodedSize.value();
    ++numNormalizedKeys;
    if (lastPrefixKeyPartial) {
      break;
    }
  }

  uint32_t radixKeyBytes = 0;
  if (enabledRadixSort && numNormalizedKeys == numKeys &&
      !lastPrefixKeyPartial &&
      normalizedKeySize <= PrefixSortRunner::kMaxRadixKeyBytes) {
    radixKeyBytes = normalizedKeySize;
  }

  const auto numPaddingBytes = alignmentPadding(normalizedKeySize, kAlignment);
  normalizedKeySize += numPaddingBytes;

  return PrefixSortLayout{
      normalizedKeySize + sizeof(char*),
      normalizedKeySize,
      numNormalizedKeys,
      numKeys,
      compareFlags,
      numNormalizedKeys != 0,
      numNormalizedKeys < numKeys,
      /*nonPrefixSortStartIndex=*/
      lastPrefixKeyPartial ? numNormalizedKeys - 1 : numNormalizedKeys,
      std::move(normalizedKeyHasNullByte),
      std::move(prefixOffsets),
      std::move(encodeSizes),
      std::move(encoders),
      numPaddingBytes,
      radixKeyBytes};
}

} // namespace

// static.
PrefixSortLayout PrefixSortLayout::generate(
    const std::vector<TypePtr>& types,
    const std::vector<bool>& columnHasNulls,
    const std::vector<CompareFlags>& compareFlags,
    uint32_t maxNormalizedKeySize,
    uint32_t maxStringPrefixLength,
    const std::vector<std::optional<uint32_t>>& maxStringLengths,
    bool enabledRadixSort) {
  return generateLayout(
      types,
      compareFlags,
      maxNormalizedKeySize,
      maxStringPrefixLength,
      enabledRadixSort,
      [&](auto i) {
        return ColumnInfo{columnHasNulls[i], maxStringLengths[i], false};
      });
}

// static.
PrefixSortLayout PrefixSort::generateSortLayout(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const common::PrefixSortConfig& config) {
  const auto& types = rowContainer->keyTypes();
  return generateLayout(
      types,
      compareFlags,
      config.maxNormalizedKeyBytes,
      config.maxStringPrefixLength,
      config.enabledRadixSort,
      [&](auto i) {
        const auto& stats = rowContainer->columnStats(i);
        const bool hasNulls = stats.nullCount() != 0;
        if (!types[i]->isVarchar() && !types[i]->isVarbinary()) {
          return ColumnInfo{hasNulls, std::nullopt, false};
        }
        // A removed value can leave maxBytes above the current maximum.
        // A zero sum proves every remaining value is empty or null.
        // Otherwise the average can reach the upper bound only when every
        // non-null value has exactly that size.
        const uint32_t maxLength = stats.sumBytes() == 0 ? 0 : stats.maxBytes();
        return ColumnInfo{
            hasNulls,
            maxLength,
            stats.avgBytes(rowContainer->numRows()) == maxLength};
      });
}

// static.
void PrefixSortLayout::optimizeSortKeysOrder(
    const RowTypePtr& rowType,
    std::vector<IdentityProjection>& keyColumnProjections) {
  std::vector<std::optional<uint32_t>> encodedKeySizes(
      rowType->size(), std::nullopt);
  for (const auto& projection : keyColumnProjections) {
    // Set maxStringPrefixLength to UINT_MAX - 1 to ensure VARCHAR columns are
    // placed after all other supported types and before un-supported types.
    if (rowType->childAt(projection.inputChannel)->providesCustomComparison()) {
      continue;
    }
    encodedKeySizes[projection.inputChannel] = PrefixSortEncoder::encodedSize(
        rowType->childAt(projection.inputChannel)->kind(), UINT_MAX - 1, true);
  }

  std::sort(
      keyColumnProjections.begin(),
      keyColumnProjections.end(),
      [&](const IdentityProjection& lhs, const IdentityProjection& rhs) {
        const auto& lhsEncodedSize = encodedKeySizes[lhs.inputChannel];
        const auto& rhsEncodedSize = encodedKeySizes[rhs.inputChannel];
        if (lhsEncodedSize.has_value() && !rhsEncodedSize.has_value()) {
          return true;
        }
        if (!lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          return false;
        }
        if (lhsEncodedSize.has_value() && rhsEncodedSize.has_value()) {
          if (lhsEncodedSize.value() < rhsEncodedSize.value()) {
            return true;
          }
          if (lhsEncodedSize.value() > rhsEncodedSize.value()) {
            return false;
          }
        }
        // Tie breaks with the original key column order.
        return lhs.outputChannel < rhs.outputChannel;
      });
}

FOLLY_ALWAYS_INLINE int PrefixSort::compareAllNormalizedKeys(
    char* left,
    char* right) {
  return compareByWord(
      (uint64_t*)left, (uint64_t*)right, sortLayout_.normalizedBufferSize);
}

int PrefixSort::comparePartNormalizedKeys(char* left, char* right) {
  int result = compareAllNormalizedKeys(left, right);
  if (result != 0) {
    return result;
  }

  // If prefixes are equal, compare the remaining sort keys with rowContainer.
  char* leftRow = getRowAddrFromPrefixBuffer(left);
  char* rightRow = getRowAddrFromPrefixBuffer(right);
  for (auto i = sortLayout_.nonPrefixSortStartIndex; i < sortLayout_.numKeys;
       ++i) {
    result = rowContainer_->compare(
        leftRow, rightRow, i, sortLayout_.compareFlags[i]);
    if (result != 0) {
      return result;
    }
  }
  return result;
}

PrefixSort::PrefixSort(
    const RowContainer* rowContainer,
    const PrefixSortLayout& sortLayout,
    memory::MemoryPool* pool)
    : rowContainer_(rowContainer), sortLayout_(sortLayout), pool_(pool) {}

void PrefixSort::extractRowAndEncodePrefixKeys(char* row, char* prefixBuffer) {
  for (auto i = 0; i < sortLayout_.numNormalizedKeys; ++i) {
    extractRowColumnToPrefix(
        rowContainer_->keyTypes()[i]->kind(),
        sortLayout_,
        i,
        rowContainer_->columnAt(i),
        row,
        prefixBuffer);
  }

  std::memset(
      prefixBuffer + sortLayout_.normalizedBufferSize -
          sortLayout_.numPaddingBytes,
      0,
      sortLayout_.numPaddingBytes);

  // When comparing in std::memcmp, each byte is compared. If it is changed to
  // compare every 8 bytes, the number of comparisons will be reduced and the
  // performance will be improved.
  // Use uint64_t compare to implement the above-mentioned comparison of every 8
  // bytes, assuming the system is little-endian, need to reverse bytes for
  // every 8 bytes.
  bitsSwapByWord((uint64_t*)prefixBuffer, sortLayout_.normalizedBufferSize);

  // Set row address.
  getRowAddrFromPrefixBuffer(prefixBuffer) = row;
}

// static.
uint64_t PrefixSort::maxRequiredBytes(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    size_t numRows) {
  return estimateWorkspace(rowContainer, compareFlags, config, pool, numRows);
}

uint64_t PrefixSort::estimateWorkspace(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    std::optional<size_t> rangeSize) {
  VELOX_CHECK_EQ(compareFlags.size(), rowContainer->keyTypes().size());
  const size_t numRows = rangeSize.value_or(rowContainer->numRows());
  if (numRows < 2 || numRows < config.minNumRows ||
      config.maxNormalizedKeyBytes == 0) {
    return 0;
  }
  const auto mergeBytes =
      mergeWorkspace(numRows, config.reuseOrderedRanges, pool);
  if (config.encodeNestedKeys && useFullSortKeys(*rowContainer, compareFlags)) {
    return FullSortKeys::maxRequiredBytes(
        rowContainer, pool, rangeSize, mergeBytes);
  }
  const auto sortLayout =
      generateSortLayout(rowContainer, compareFlags, config);
  if (!sortLayout.hasNormalizedKeys) {
    return 0;
  }
  return checkedPlus<uint64_t>(
      PrefixSort(rowContainer, sortLayout, pool).maxRequiredBytes(numRows),
      mergeBytes);
}

// static
void PrefixSort::sortRange(
    const RowContainer* rowContainer,
    const std::vector<CompareFlags>& compareFlags,
    const velox::common::PrefixSortConfig& config,
    memory::MemoryPool* pool,
    std::span<char*> rows) {
  VELOX_CHECK_EQ(compareFlags.size(), rowContainer->keyTypes().size());
  if (rows.size() < 2) {
    return;
  }
  if (rows.size() >= config.minNumRows && config.maxNormalizedKeyBytes > 0) {
    if (config.encodeNestedKeys &&
        useFullSortKeys(*rowContainer, compareFlags)) {
      FullSortKeys keys(
          rowContainer,
          compareFlags,
          pool,
          rows,
          mergeWorkspace(rows.size(), config.reuseOrderedRanges, pool));
      if (keys.available()) {
        alignas(uint64_t) char swap[FullSortKeys::kEntrySize];
        addThreadLocalRuntimeStat(
            kNumPrefixSortKeys, RuntimeCounter(compareFlags.size()));
        sortEncodedBuffer(
            rows,
            keys.data(),
            FullSortKeys::kEntrySize,
            swap,
            0,
            pool,
            config.reuseOrderedRanges,
            config.usePdqSort,
            FullSortKeys::compare,
            FullSortKeys::row);
        return;
      }
    } else {
      const auto layout =
          generateSortLayout(rowContainer, compareFlags, config);
      if (layout.hasNormalizedKeys) {
        PrefixSort(rowContainer, layout, pool)
            .sortInternal(rows, config.reuseOrderedRanges, config.usePdqSort);
        return;
      }
    }
  }
  std::sort(rows.begin(), rows.end(), [&](char* lhs, char* rhs) {
    return rowContainer->compareRows(lhs, rhs, compareFlags) < 0;
  });
}

uint64_t PrefixSort::maxRequiredBytes(size_t numRows) const {
  const auto numPages = memory::AllocationTraits::numPages(
      checkedMultiply<uint64_t>(numRows, sortLayout_.entrySize));
  // Prefix data size + swap buffer size.
  return memory::AllocationTraits::pageBytes(numPages) +
      pool_->preferredSize(
          checkedPlus<size_t>(
              sortLayout_.entrySize, AlignedBuffer::kPaddedSize)) +
      2 * pool_->alignment();
}

void PrefixSort::sortInternal(
    std::span<char*> rows,
    bool reuseOrderedRanges,
    bool usePdqSort) {
  const auto numRows = rows.size();
  const auto entrySize = sortLayout_.entrySize;
  memory::ContiguousAllocation prefixBufferAlloc;
  // Allocates prefix sort buffer.
  {
    const auto numPages = memory::AllocationTraits::numPages(
        checkedMultiply<uint64_t>(numRows, entrySize));
    pool_->allocateContiguous(numPages, prefixBufferAlloc);
  }
  char* prefixBuffer = prefixBufferAlloc.data<char>();

  // Extracts rows, and stores the serialized normalized keys plus the row
  // address (in row container) to prefix sort buffer.
  for (auto i = 0; i < rows.size(); ++i) {
    extractRowAndEncodePrefixKeys(rows[i], prefixBuffer + entrySize * i);
  }

  const auto swapBuffer = AlignedBuffer::allocate<char>(entrySize, pool_);
  addThreadLocalRuntimeStat(
      kNumPrefixSortKeys, RuntimeCounter(sortLayout_.numNormalizedKeys));
  auto sort = [&](auto compare) {
    sortEncodedBuffer(
        rows,
        prefixBuffer,
        entrySize,
        swapBuffer->asMutable<char>(),
        sortLayout_.radixKeyBytes,
        pool_,
        reuseOrderedRanges,
        usePdqSort,
        compare,
        [&](char* entry) { return getRowAddrFromPrefixBuffer(entry); });
  };
  if (sortLayout_.nonPrefixSortStartIndex < sortLayout_.numKeys) {
    sort([&](char* lhs, char* rhs) {
      return comparePartNormalizedKeys(lhs, rhs);
    });
  } else {
    sort([&](char* lhs, char* rhs) {
      return compareAllNormalizedKeys(lhs, rhs);
    });
  }
}

} // namespace facebook::velox::exec
