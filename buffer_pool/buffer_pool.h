#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

#ifdef BPM_CPU_PAGE_TABLE
#include <unordered_map>
#endif

#include "lfu_cache.h"
#include "lru_cache.h"

class BufferPool {
 public:
  BufferPool(int bufferPoolSize, int querySize, int batchSize, float *valueRows);
  virtual ~BufferPool();

  int Size();
  auto FindHash(std::vector<int>& row_idxs) -> float*;
  auto FindLRU(std::vector<int>& row_idxs) -> float*;
  auto FindLFU(std::vector<int>& row_idxs) -> float*;

 private:
  enum class CacheType {LRU, Hash, LFU};

  auto Find(const std::vector<int>& row_idxs, CacheType policy) -> float*;
  void Fetch(const std::vector<int>& row_idxs, const std::vector<int>& batch_idxs);
  void SetPolicy(CacheType policy);

  int bpm_capacity;
  int bpm_size = 0;
  int query_size;
  int next_victim = 0;
  float* rows_cached = nullptr;
  float* rows_requested;
  float* rows_to_fetch;
  int* batch_idxs_to_fetch;
  int* buffer_idxs_to_fetch;
  float* cpu_mapped_values;
  int* miss_ids;

#ifdef BPM_CPU_PAGE_TABLE
  std::unordered_map<int, int> cpu_page_table;
  std::vector<int> cpu_slot_rows;
#else
  std::size_t bucket_count = 1;
  std::size_t evictions_since_rebuild = 0;
  int* buckets = nullptr;
  int* slot_rows = nullptr;
  std::size_t* slot_buckets = nullptr;
  int* device_row_ids;
  int* host_miss_groups;
  int* mapped_miss_groups;
#endif
  int* device_slots;
  int* device_admission_positions;
  std::vector<int> lookup_slots;

  std::vector<float> batch_values;
  std::vector<int> fetchBufferPos;

  bool profile;
  std::size_t profile_requests = 0;
  std::size_t profile_misses = 0;
  double lookup_ms = 0;
  double fetch_ms = 0;
  double update_ms = 0;

  CacheType style = CacheType::Hash;
  cudaStream_t stream;
  float* valueRows;

  // Replacement policies track slot IDs only.
  LRUCache lru;
  LFUCache lfu;
};
