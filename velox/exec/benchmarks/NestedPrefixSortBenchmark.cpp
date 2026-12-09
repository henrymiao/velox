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

#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

#include "velox/exec/PrefixSort.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;

DEFINE_int32(rows, 100'000, "Number of input rows.");
DEFINE_int32(rounds, 4, "Measured runs after a warmup.");
DEFINE_uint32(seed, 19, "Input permutation seed.");
DEFINE_string(case_name, "", "Run the named scenario (empty runs all).");
DEFINE_bool(use_pdqsort, false, "Use boost::sort::pdqsort_branchless.");

namespace {
void shuffleRanks(std::vector<int64_t>& ranks) {
  std::mt19937_64 rng(FLAGS_seed);
  for (uint64_t end = ranks.size(); end > 1; --end) {
    uint64_t draw;
    do {
      draw = rng();
    } while (draw < (uint64_t{0} - end) % end);
    std::swap(ranks[end - 1], ranks[draw % end]);
  }
}

enum class Shape { kBigint, kArray, kRowArray, kFlatRow };

// Each column stores one mixed-radix digit of the unique expected rank.
struct KeySpec {
  Shape shape;
  int minLength;
  int maxLength;
  bool differenceAtEnd;
  int64_t divisor;
  int64_t cardinality;
  bool descending{false};
};

struct Scenario {
  std::string name;
  std::vector<KeySpec> keys;
};

VectorPtr makeColumn(
    const KeySpec& spec,
    const std::vector<int64_t>& ranks,
    memory::MemoryPool* pool) {
  const auto n = static_cast<vector_size_t>(ranks.size());
  auto digit = [&](vector_size_t i) {
    return ranks[i] / spec.divisor % spec.cardinality;
  };
  auto makeField = [&](auto valueAt) -> VectorPtr {
    auto values = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      values->set(i, valueAt(i));
    }
    return values;
  };
  if (spec.shape == Shape::kBigint) {
    return makeField(
        [&](auto i) { return spec.descending ? -digit(i) : digit(i); });
  }
  if (spec.shape == Shape::kFlatRow) {
    std::vector<TypePtr> types(spec.maxLength, BIGINT());
    std::vector<VectorPtr> fields;
    for (int j = 0; j < spec.maxLength; ++j) {
      fields.push_back(makeField([&](auto i) {
        return j == (spec.differenceAtEnd ? spec.maxLength - 1 : 0)
            ? digit(i) + 1
            : 0;
      }));
    }
    return std::make_shared<RowVector>(
        pool, ROW(std::move(types)), nullptr, n, std::move(fields));
  }
  auto offsets = allocateOffsets(n, pool);
  auto sizes = allocateSizes(n, pool);
  auto* rawOffsets = offsets->asMutable<vector_size_t>();
  auto* rawSizes = sizes->asMutable<vector_size_t>();
  vector_size_t total = 0;
  for (vector_size_t i = 0; i < n; ++i) {
    // With zeros followed by a positive last element, longer arrays come
    // first. Assign lengths in descending groups to preserve the rank oracle.
    const auto size = spec.maxLength -
        (spec.maxLength - spec.minLength + 1) * digit(i) / spec.cardinality;
    rawOffsets[i] = total;
    rawSizes[i] = size;
    total += size;
  }
  auto elements =
      BaseVector::create<FlatVector<int64_t>>(BIGINT(), total, pool);
  for (vector_size_t i = 0; i < n; ++i) {
    const auto size = rawSizes[i];
    for (int j = 0; j < size; ++j) {
      elements->set(
          rawOffsets[i] + j,
          j == (spec.differenceAtEnd ? size - 1 : 0) ? digit(i) + 1 : 0);
    }
  }
  auto array = std::make_shared<ArrayVector>(
      pool, ARRAY(BIGINT()), nullptr, n, offsets, sizes, elements);
  if (spec.shape == Shape::kArray) {
    return array;
  }
  // The distinguishing bytes lie in the nested array field.
  return std::make_shared<RowVector>(
      pool,
      ROW({BIGINT(), array->type()}),
      nullptr,
      n,
      std::vector<VectorPtr>{makeField([](auto) { return 0; }), array});
}

std::vector<Scenario> makeScenarios(int64_t n) {
  auto nested = [=](Shape shape, int min, int max, bool tail, int64_t ties = 1)
      -> KeySpec { return {shape, min, max, tail, ties, 1 + (n - 1) / ties}; };
  auto bigint =
      [](int64_t divisor, int64_t cardinality, bool desc = false) -> KeySpec {
    return {Shape::kBigint, 0, 0, false, divisor, cardinality, desc};
  };
  const auto middleArray = KeySpec{Shape::kArray, 3, 3, true, 8, 32};
  const auto middleRow = KeySpec{Shape::kFlatRow, 3, 3, true, 8, 32};
  return {
      {"array3_head", {nested(Shape::kArray, 3, 3, false)}},
      {"array128_head", {nested(Shape::kArray, 128, 128, false)}},
      {"array128_tail", {nested(Shape::kArray, 128, 128, true)}},
      {"array16_128_tail", {nested(Shape::kArray, 16, 128, true)}},
      {"row16_tail", {nested(Shape::kFlatRow, 16, 16, true)}},
      {"row_array128_head", {nested(Shape::kRowArray, 128, 128, false)}},
      {"row_array128_tail", {nested(Shape::kRowArray, 128, 128, true)}},
      {"array64_head_repeat32",
       {nested(Shape::kArray, 64, 64, false, 32), bigint(1, 32)}},
      {"array64_repeat32",
       {nested(Shape::kArray, 64, 64, true, 32), bigint(1, 32)}},
      {"array64_equal", {nested(Shape::kArray, 64, 64, true, n), bigint(1, n)}},
      {"row_array64_head_repeat32",
       {nested(Shape::kRowArray, 64, 64, false, 32), bigint(1, 32)}},
      {"row_array64_repeat32",
       {nested(Shape::kRowArray, 64, 64, true, 32), bigint(1, 32)}},
      {"row_array64_equal",
       {nested(Shape::kRowArray, 64, 64, true, n), bigint(1, n)}},
      {"three_bigint_array_bigint",
       {bigint(256, n), middleArray, bigint(1, 8, true)}},
      {"three_array_unique_row_bigint",
       {nested(Shape::kArray, 3, 3, false), middleRow, bigint(1, 8, true)}},
      {"three_array_row_bigint",
       {nested(Shape::kArray, 3, 3, false, 256),
        middleRow,
        bigint(1, 8, true)}}};
}

void benchmark(const Scenario& scenario, memory::MemoryPool* pool) {
  const auto n = FLAGS_rows;
  std::vector<int64_t> ranks(n);
  std::iota(ranks.begin(), ranks.end(), 0);
  shuffleRanks(ranks);
  std::vector<TypePtr> types;
  std::vector<VectorPtr> keys;
  std::vector<CompareFlags> flags;
  for (const auto& spec : scenario.keys) {
    auto key = makeColumn(spec, ranks, pool);
    types.push_back(key->type());
    keys.push_back(std::move(key));
    flags.emplace_back();
    flags.back().ascending = !spec.descending;
  }
  RowContainer container(types, pool);
  std::vector<char*> input(n), expected(n);
  for (vector_size_t i = 0; i < n; ++i) {
    expected[ranks[i]] = input[i] = container.newRow();
  }
  for (size_t column = 0; column < keys.size(); ++column) {
    DecodedVector decoded(*keys[column]);
    container.store(decoded, folly::Range(input.data(), input.size()), column);
  }
  keys.clear();
  common::PrefixSortConfig config;
  config.minNumRows = 0;
  config.enabledRadixSort = false;
  config.reuseOrderedRanges = false;
  config.encodeNestedKeys = true;
  config.usePdqSort = FLAGS_use_pdqsort;
  for (int round = -1; round < FLAGS_rounds; ++round) {
    auto rows = input;
    auto work = memory::memoryManager()->addLeafPool();
    const auto start = std::chrono::steady_clock::now();
    PrefixSort::sortRange(&container, flags, config, work.get(), rows);
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);
    VELOX_CHECK(rows == expected);
    if (round >= 0) {
      std::cout << scenario.name << ',' << n << ',' << FLAGS_seed << ','
                << round << ',' << elapsed.count() << ',' << work->peakBytes()
                << std::endl;
    }
  }
}
} // namespace

int main(int argc, char** argv) {
  folly::Init init(&argc, &argv);
  VELOX_CHECK_GT(FLAGS_rows, 0);
  VELOX_CHECK_GT(FLAGS_rounds, 0);
  memory::MemoryManager::Options options;
  options.trackDefaultUsage = true;
  memory::MemoryManager::initialize(options);
  auto pool = memory::memoryManager()->addLeafPool();
  std::cout << "scenario,rows,seed,round,ms,peak_bytes\n";
  bool matched = false;
  for (const auto& scenario : makeScenarios(FLAGS_rows)) {
    if (FLAGS_case_name.empty() || FLAGS_case_name == scenario.name) {
      for (const auto& key : scenario.keys) {
        if (key.maxLength > 0) {
          VELOX_CHECK_LE(FLAGS_rows, INT32_MAX / key.maxLength);
        }
      }
      benchmark(scenario, pool.get());
      matched = true;
    }
  }
  VELOX_CHECK(matched, "Unknown scenario: {}", FLAGS_case_name);
}
