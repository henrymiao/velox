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
#include <folly/init/Init.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/exec/PrefixSort.h"
#include "velox/external/timsort/TimSort.hpp"

using namespace facebook::velox;
using namespace facebook::velox::exec;

DEFINE_int32(rows, 1'000'000, "Number of rows in each distribution.");
DEFINE_int32(rounds, 7, "Number of measured rounds after two warmups.");
DEFINE_uint32(seed, 1, "Random seed for input generation.");
DEFINE_bool(
    tied_first_key,
    false,
    "Use a constant BIGINT first key and a descending BIGINT second key.");
DEFINE_bool(radix, false, "Use radix for eligible prefix-sort ranges.");

namespace {

enum class Backend { kPrefix, kTimSort, kNaturalRuns };

void benchmark(std::string_view shape, memory::MemoryPool* pool) {
  const vector_size_t size = FLAGS_rows;
  std::vector<int64_t> keys(size);
  std::iota(keys.begin(), keys.end(), 0);
  std::mt19937_64 random(FLAGS_seed);
  if (shape == "descending") {
    std::reverse(keys.begin(), keys.end());
  } else if (shape == "random" || shape == "mixed") {
    std::shuffle(keys.begin(), keys.end(), random);
    if (shape == "mixed") {
      // Interleaved key ranges force the merge to do real work.
      const auto side = 2LL * size / 5;
      std::sort(keys.begin(), keys.begin() + side);
      std::sort(keys.end() - side, keys.end(), std::greater<>{});
    }
  }

  std::vector<TypePtr> types(FLAGS_tied_first_key ? 2 : 1, BIGINT());
  RowContainer container(types, pool);
  auto values = BaseVector::create<FlatVector<int64_t>>(BIGINT(), size, pool);
  std::vector<char*> input(size);
  std::vector<char*> expected(size);
  for (vector_size_t i = 0; i < size; ++i) {
    values->set(i, FLAGS_tied_first_key ? -keys[i] : keys[i]);
    input[i] = container.newRow();
    expected[keys[i]] = input[i];
  }
  DecodedVector decoded(*values);
  const auto inputRange = folly::Range(input.data(), input.size());
  std::vector<CompareFlags> flags(types.size());
  if (FLAGS_tied_first_key) {
    auto first = BaseVector::createConstant(BIGINT(), int64_t{0}, size, pool);
    DecodedVector firstDecoded(*first);
    container.store(firstDecoded, inputRange, 0);
    flags.back().ascending = false;
  }
  container.store(decoded, inputRange, types.size() - 1);
  common::PrefixSortConfig config;
  config.enabledRadixSort = FLAGS_radix;
  auto less = [&](char* lhs, char* rhs) {
    return container.compareRows(lhs, rhs, flags) < 0;
  };
  const std::array backends{
      Backend::kPrefix, Backend::kTimSort, Backend::kNaturalRuns};
  const std::array names{"prefix", "timsort", "natural_runs"};
  int64_t encodedRows = 0;
  for (int round = -2; round < FLAGS_rounds; ++round) {
    for (size_t i = 0; i < backends.size(); ++i) {
      const auto index = (round + 2 + i) % backends.size();
      const auto backend = backends[index];
      config.reuseOrderedRanges = backend == Backend::kNaturalRuns;
      auto rows = input;
      auto sort = [&] {
        if (backend == Backend::kTimSort) {
          gfx::timsort(rows.begin(), rows.end(), less);
        } else {
          PrefixSort::sortRange(&container, flags, config, pool, rows);
        }
      };

      if (round == -2 && backend == Backend::kNaturalRuns) {
        ConcurrentRuntimeStatWriter stats;
        RuntimeStatWriterScopeGuard guard(&stats);
        sort();
        const auto counters = stats.runtimeStats();
        const auto it = counters.find("numPrefixSortEncodedRows");
        if (it != counters.end()) {
          encodedRows = it->second.sum;
        }
        VELOX_CHECK(rows == expected);
        continue;
      }

      const auto start = std::chrono::steady_clock::now();
      sort();
      const auto elapsed = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start);
      VELOX_CHECK(rows == expected);
      if (round >= 0) {
        std::cout << shape << ',' << names[index] << ',' << size << ','
                  << FLAGS_seed << ',' << round << ',' << elapsed.count()
                  << ',';
        if (backend == Backend::kNaturalRuns) {
          std::cout << encodedRows;
        }
        std::cout << ',' << types.size() << '\n';
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  folly::Init init(&argc, &argv);
  VELOX_CHECK_GT(FLAGS_rows, 0);
  VELOX_CHECK_GT(FLAGS_rounds, 0);
  memory::MemoryManager::initialize({});
  auto pool = memory::memoryManager()->addLeafPool();
  std::cout
      << "shape,backend,rows,seed,round,ms,natural_encoded_rows,num_keys\n";
  for (const auto shape : {"ascending", "descending", "mixed", "random"}) {
    benchmark(shape, pool.get());
  }
}
