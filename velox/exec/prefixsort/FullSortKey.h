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

#include <folly/Bits.h>

#include "velox/exec/ContainerRowSerde.h"
#include "velox/exec/RowContainer.h"
#include "velox/exec/prefixsort/PrefixSortEncoder.h"

namespace facebook::velox::exec::prefixsort {

// Owns the records and contiguous suffix storage for one comparison sort.
class FullSortKeys {
  struct Record {
    std::array<uint64_t, 2> words{};
    size_t size;
    const char* suffix;
    char* row;
  };
  static_assert(std::is_trivially_copyable_v<Record>);
  static constexpr size_t kInlineBytes = sizeof(Record::words);

 public:
  static constexpr size_t kEntrySize = sizeof(Record);

  FullSortKeys(
      const RowContainer* container,
      const std::vector<CompareFlags>& flags,
      memory::MemoryPool* pool,
      std::span<char*> rows,
      uint64_t mergeBytes)
      : records_(*pool) {
    // maxRequiredBytes uses maxCapacity() so callers can reserve before
    // sorting. Here, fall back to row comparison if the current capacity cannot
    // cover the extra reservation, even when the arbitrator could grow the
    // root.
    const auto capacity =
        static_cast<uint64_t>(std::max<int64_t>(0, pool->capacity()));
    const auto poolUsed =
        static_cast<uint64_t>(std::max<int64_t>(0, pool->usedBytes()));
    const auto poolReserved =
        static_cast<uint64_t>(std::max<int64_t>(0, pool->reservedBytes()));
    const auto rootReserved = static_cast<uint64_t>(
        std::max<int64_t>(0, pool->root()->reservedBytes()));
    const auto fits = [&](size_t suffixBytes) {
      const auto needed = checkedPlus(
          workspaceBytes(pool, rows.size(), suffixBytes), mergeBytes);
      if (needed > capacity || rootReserved > capacity) {
        return false;
      }
      const auto newUsed = checkedPlus(poolUsed, needed);
      const auto newPoolReserved =
          std::max(poolReserved, memory::MemoryPool::quantizedSize(newUsed));
      const auto additionalRootReserved = newPoolReserved - poolReserved;
      return additionalRootReserved <= capacity - rootReserved;
    };
    if (!fits(0)) {
      return;
    }
    records_.reserve(rows.size());
    size_t suffixBytes = 0;
    for (auto* row : rows) {
      const auto size = keySize(*container, row);
      suffixBytes = checkedPlus(suffixBytes, suffixSize(size));
      records_.push_back({{}, size, nullptr, row});
    }
    if (!fits(suffixBytes)) {
      return;
    }
    char* cursor = nullptr;
    if (suffixBytes > 0) {
      suffixes_ = AlignedBuffer::allocateExact<char>(
          checkedPlus(suffixBytes, kInlineBytes), pool);
      cursor = suffixes_->asMutable<char>() + kInlineBytes + suffixBytes;
    }
    for (auto& record : records_) {
      auto* dest = reinterpret_cast<char*>(record.words.data());
      if (record.size > kInlineBytes) {
        // Fill backwards. The temporary inline bytes occupy the as-yet
        // unwritten space immediately before this record's permanent suffix.
        cursor -= suffixSize(record.size);
        record.suffix = cursor;
        dest = cursor - kInlineBytes;
      }
      writeKey(*container, flags, record.row, dest);
      if (record.suffix) {
        std::memcpy(record.words.data(), dest, kInlineBytes);
      }
      for (auto& word : record.words) {
        word = folly::Endian::big(word);
      }
    }
    available_ = true;
  }

  bool available() const {
    return available_;
  }
  char* data() {
    return reinterpret_cast<char*>(records_.data());
  }
  static char* row(const char* record) {
    return reinterpret_cast<const Record*>(record)->row;
  }

  static int compare(const char* left, const char* right) {
    const auto& a = *reinterpret_cast<const Record*>(left);
    const auto& b = *reinterpret_cast<const Record*>(right);
    for (size_t i = 0; i < a.words.size(); ++i) {
      if (a.words[i] != b.words[i]) {
        return a.words[i] < b.words[i] ? -1 : 1;
      }
    }
    const auto shared = suffixSize(std::min(a.size, b.size));
    if (shared > 0) {
      const int result = std::memcmp(a.suffix, b.suffix, shared);
      if (result != 0) {
        return result;
      }
    }
    return (a.size > b.size) - (a.size < b.size);
  }

  // For the entire container, sum the encoded suffixes. A caller-supplied
  // span may contain the longest key at every position, even when its length
  // equals the number of stored rows.
  static uint64_t maxRequiredBytes(
      const RowContainer* container,
      memory::MemoryPool* pool,
      std::optional<size_t> rangeSize,
      uint64_t mergeBytes) {
    const size_t numRows = rangeSize.value_or(container->numRows());
    const uint64_t limit = pool->maxCapacity();
    const uint64_t recordBytes = workspaceBytes(pool, numRows, 0);
    const uint64_t baseBytes = checkedPlus(recordBytes, mergeBytes);
    if (baseBytes > limit) {
      return 0;
    }
    RowContainerIterator iter;
    std::array<char*, 128> rows;
    uint64_t suffixBytes = 0;
    while (const auto count = container->listRows(&iter, rows)) {
      for (int32_t i = 0; i < count; ++i) {
        const uint64_t bytes = suffixSize(keySize(*container, rows[i]));
        if (rangeSize.has_value()) {
          suffixBytes = std::max(suffixBytes, bytes);
        } else {
          if (bytes > limit - suffixBytes) {
            return recordBytes;
          }
          suffixBytes += bytes;
        }
      }
    }
    if (suffixBytes == 0) {
      return baseBytes;
    }
    const auto copies = rangeSize.value_or(1);
    // Include the pooled suffix allocation's alignment and buffer metadata.
    const uint64_t fixedBytes =
        checkedPlus(workspaceBytes(pool, numRows, 1) - 1, mergeBytes);
    if (fixedBytes > limit || suffixBytes > (limit - fixedBytes) / copies) {
      // With a known total the full encoding cannot fit, so only records are
      // allocated. A smaller selection could still use up to the pool limit.
      return rangeSize.has_value() ? limit : recordBytes;
    }
    return fixedBytes + suffixBytes * copies;
  }

 private:
  static size_t suffixSize(size_t size) {
    return size > kInlineBytes ? size - kInlineBytes : 0;
  }

  static uint64_t
  workspaceBytes(memory::MemoryPool* pool, size_t rows, size_t suffixBytes) {
    auto bytes = checkedPlus<uint64_t>(
        checkedMultiply<uint64_t>(rows, kEntrySize), pool->alignment());
    if (suffixBytes > 0) {
      bytes = checkedPlus<uint64_t>(bytes, suffixBytes);
      bytes = checkedPlus<uint64_t>(
          bytes,
          kInlineBytes + AlignedBuffer::kAlignment +
              AlignedBuffer::kPaddedSize + pool->alignment());
    }
    return bytes;
  }

  // Strings stored in the RowContainer can span multiple allocator blocks.
  // Escape a zero as 00 ff and terminate with 00 00 to preserve boundaries
  // when subsequent columns are concatenated. Complement each byte for DESC.
  template <bool write>
  static size_t stringKey(StringView value, bool ascending, char* output) {
    char* const start = output;
    size_t size = 2;
    const uint8_t mask = ascending ? 0 : 0xff;
    auto chunk = [&](std::string_view view) {
      if constexpr (write) {
        for (uint8_t byte : view) {
          *output++ = byte ^ mask;
          if (byte == 0) {
            *output++ = 0xff ^ mask;
          }
        }
      } else {
        size += view.size() + std::count(view.begin(), view.end(), '\0');
      }
    };
    if (value.isInline() ||
        HashStringAllocator::headerOf(value.data())->size() >= value.size()) {
      chunk({value.data(), static_cast<size_t>(value.size())});
    } else {
      HashStringAllocator::InputStream stream(
          HashStringAllocator::headerOf(value.data()));
      for (int32_t remaining = value.size(); remaining > 0;) {
        auto part = stream.nextView(remaining);
        VELOX_CHECK(!part.empty());
        chunk(part);
        remaining -= part.size();
      }
    }
    if constexpr (write) {
      *output++ = mask;
      *output++ = mask;
      return output - start;
    }
    return size;
  }

  template <typename T>
  static T readNative(const char* value) {
    static_assert(std::is_trivially_copyable_v<T>);
    T result;
    std::memcpy(&result, value, sizeof(T));
    return result;
  }

  static size_t keySize(const RowContainer& container, const char* row) {
    size_t size = 0;
    const auto& types = container.keyTypes();
    for (column_index_t i = 0; i < types.size(); ++i) {
      const auto column = container.columnAt(i);
      if (container.columnHasNulls(i)) {
        size = checkedPlus<size_t>(size, 1);
        if (RowContainer::isNullAt(row, column)) {
          continue;
        }
      }
      const auto& type = *types[i];
      size_t bytes;
      if (type.isArray() || type.isRow()) {
        auto stream = RowContainer::prepareRead(row, column.offset());
        bytes = ContainerRowSerde::serializedSortKeySize(stream, type);
      } else if (type.isVarchar() || type.isVarbinary()) {
        bytes = stringKey<false>(
            readNative<StringView>(row + column.offset()), true, nullptr);
      } else {
        bytes = type.cppSizeInBytes();
      }
      size = checkedPlus(size, bytes);
    }
    return size;
  }

  template <typename T>
  static char*
  writeScalar(const char* value, PrefixSortEncoder encoder, char* out) {
    alignas(T) char bytes[sizeof(T)];
    encoder.encodeNoNulls(readNative<T>(value), bytes, sizeof(T));
    std::memcpy(out, bytes, sizeof(T));
    return out + sizeof(T);
  }

  static void writeKey(
      const RowContainer& container,
      const std::vector<CompareFlags>& flags,
      const char* row,
      char* out) {
    const auto& types = container.keyTypes();
    for (column_index_t i = 0; i < types.size(); ++i) {
      const auto column = container.columnAt(i);
      const auto flag = flags[i];
      if (container.columnHasNulls(i)) {
        const bool isNull = RowContainer::isNullAt(row, column);
        *out++ = isNull == flag.nullsFirst ? 0 : 1;
        if (isNull) {
          continue;
        }
      }
      const auto& type = *types[i];
      const auto* value = row + column.offset();
      switch (type.kind()) {
        case TypeKind::ROW:
        case TypeKind::ARRAY: {
          auto input = RowContainer::prepareRead(row, column.offset());
          out = ContainerRowSerde::encodeSortKey(input, type, flag, out);
          break;
        }
        case TypeKind::VARCHAR:
        case TypeKind::VARBINARY:
          out += stringKey<true>(
              readNative<StringView>(value), flag.ascending, out);
          break;
#define FULL_SORT_SCALAR(kind)                                 \
  case TypeKind::kind:                                         \
    out = writeScalar<TypeTraits<TypeKind::kind>::NativeType>( \
        value, {flag.ascending, flag.nullsFirst}, out);        \
    break;
          FULL_SORT_SCALAR(BOOLEAN)
          FULL_SORT_SCALAR(TINYINT)
          FULL_SORT_SCALAR(SMALLINT)
          FULL_SORT_SCALAR(INTEGER)
          FULL_SORT_SCALAR(BIGINT)
          FULL_SORT_SCALAR(HUGEINT)
          FULL_SORT_SCALAR(REAL)
          FULL_SORT_SCALAR(DOUBLE)
          FULL_SORT_SCALAR(TIMESTAMP)
#undef FULL_SORT_SCALAR
        default:
          VELOX_UNREACHABLE();
      }
    }
  }

  std::vector<Record, memory::StlAllocator<Record>> records_;
  BufferPtr suffixes_;
  bool available_{false};
};
} // namespace facebook::velox::exec::prefixsort
