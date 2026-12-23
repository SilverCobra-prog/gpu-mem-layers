#include "buffer_pool.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

namespace {

constexpr int kThreads = 256;
constexpr int kZeroCopyLimit = 2048;

void CheckCuda(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "BufferPool CUDA error: %s\n", cudaGetErrorString(status));
  std::abort();
}

#ifndef BPM_CPU_PAGE_TABLE
constexpr int kWarpSize = 32;
constexpr int kMissGroupSize = kWarpSize + 1;
constexpr int kEmpty = -1;
constexpr int kDeleted = -2;

__device__ size_t Bucket(int row, size_t bucket_count) {
  unsigned int hash = static_cast<unsigned int>(row);
  hash ^= hash >> 16;
  hash *= 0x7feb352dU;
  hash ^= hash >> 15;
  hash *= 0x846ca68bU;
  hash ^= hash >> 16;
  return hash & (bucket_count - 1);
}

__global__ void LookupSlots(const int* row_ids, int* slots, int count,
                            const int* buckets, const int* slot_rows,
                            size_t bucket_count, int* miss_groups) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int slot = -1;
  if (i < count && buckets != nullptr) {
    int row = row_ids[i];
    size_t bucket = Bucket(row, bucket_count);
    for (size_t probes = 0; probes < bucket_count; ++probes) {
      int candidate = buckets[bucket];
      if (candidate == kEmpty) break;
      if (candidate >= 0 && slot_rows[candidate] == row) {
        slot = candidate;
        break;
      }
      bucket = (bucket + 1) & (bucket_count - 1);
    }
  }
  if (i < count) slots[i] = slot;

  // Each warp publishes an ordered list of miss positions in mapped host memory.
  // All lanes participate in the ballot, even in the last partial warp.
  if (miss_groups != nullptr && i / kWarpSize <= (count - 1) / kWarpSize) {
    unsigned int misses = __ballot_sync(0xffffffffU, i < count && slot == -1);
    int lane = threadIdx.x % kWarpSize;
    int* group = miss_groups + (i / kWarpSize) * kMissGroupSize;
    if (lane == 0) group[0] = __popc(misses);
    if (i < count && slot == -1) {
      unsigned int earlier_lanes = (1U << lane) - 1;
      group[1 + __popc(misses & earlier_lanes)] = i;
    }
  }
}

// Erase and insert run as separate kernels. Each admission owns a distinct slot.
__global__ void EraseSlots(const int* slots, int count, int previous_size,
                           int* buckets, const size_t* slot_buckets) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && slots[i] < previous_size) {
    buckets[slot_buckets[slots[i]]] = kDeleted;
  }
}

__device__ void InsertSlot(int row, int slot, int* buckets, size_t* slot_buckets,
                           size_t bucket_count) {
  size_t bucket = Bucket(row, bucket_count);
  while (true) {
    // Each CAS is atomic with respect to other inserts. A bucket can only
    // transition from empty or deleted to occupied during this kernel.
    if (atomicCAS(&buckets[bucket], kEmpty, slot) == kEmpty ||
        atomicCAS(&buckets[bucket], kDeleted, slot) == kDeleted) {
      slot_buckets[slot] = bucket;
      return;
    }
    bucket = (bucket + 1) & (bucket_count - 1);
  }
}

__global__ void InsertSlots(const int* row_ids, const int* positions, const int* slots,
                            int count, int* buckets, int* slot_rows,
                            size_t* slot_buckets, size_t bucket_count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int row = row_ids[positions[i]];
  int slot = slots[i];
  slot_rows[slot] = row;
  InsertSlot(row, slot, buckets, slot_buckets, bucket_count);
}

__global__ void RebuildTable(int count, int* buckets, const int* slot_rows,
                             size_t* slot_buckets, size_t bucket_count) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot < count) InsertSlot(slot_rows[slot], slot, buckets, slot_buckets, bucket_count);
}
#endif

__global__ void CopyHits(float* output, const float* cache, const int* slots,
                         size_t elements, int width) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;

  int slot = slots[i / width];
  if (slot != -1) output[i] = cache[static_cast<size_t>(slot) * width + i % width];
}

__global__ void CopyAdmissions(float* cache, const float* output,
                               const int* positions, const int* slots,
                               size_t elements, int width) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;

  size_t admission = i / width;
  size_t col = i % width;
  cache[static_cast<size_t>(slots[admission]) * width + col] =
      output[static_cast<size_t>(positions[admission]) * width + col];
}

}  // namespace

BufferPool::BufferPool(int bpSize, int clSize, int bSize, float* vRows)
    : bpm_capacity(bpSize), query_size(clSize),
#ifdef BPM_CPU_PAGE_TABLE
      cpu_slot_rows(bpSize),
#endif
      lookup_slots(bSize), profile(std::getenv("BPM_PROFILE") != nullptr),
      valueRows(vRows), lru(bpSize), lfu(bpSize) {

  const size_t row_bytes = static_cast<size_t>(clSize) * sizeof(float);
  const size_t batch_indices_bytes = static_cast<size_t>(bSize) * sizeof(int);
  CheckCuda(cudaStreamCreate(&stream));
  CheckCuda(cudaHostGetDevicePointer(&cpu_mapped_values, vRows, 0));
  if (bpSize > 0) {
    CheckCuda(cudaMalloc(&rows_cached, bpSize * row_bytes));
  }
#ifdef BPM_CPU_PAGE_TABLE
  cpu_page_table.reserve(bpSize);
#else
  if (bpSize > 0) {
    while (bucket_count < 2 * static_cast<size_t>(bpSize)) bucket_count *= 2;
    CheckCuda(cudaMalloc(&buckets, bucket_count * sizeof(int)));
    CheckCuda(cudaMalloc(&slot_rows, bpSize * sizeof(int)));
    CheckCuda(cudaMalloc(&slot_buckets, bpSize * sizeof(size_t)));
    CheckCuda(cudaMemsetAsync(buckets, 0xff, bucket_count * sizeof(int), stream));
  }
  CheckCuda(cudaMalloc(&device_row_ids, batch_indices_bytes));
  size_t groups = (static_cast<size_t>(bSize) + kWarpSize - 1) / kWarpSize;
  CheckCuda(cudaHostAlloc(&host_miss_groups, groups * kMissGroupSize * sizeof(int),
                          cudaHostAllocMapped));
  CheckCuda(cudaHostGetDevicePointer(&mapped_miss_groups, host_miss_groups, 0));
#endif
  CheckCuda(cudaMalloc(&rows_requested, bSize * row_bytes));
  CheckCuda(cudaMalloc(&rows_to_fetch, bSize * row_bytes));
  CheckCuda(cudaMalloc(&batch_idxs_to_fetch, batch_indices_bytes));
  CheckCuda(cudaMalloc(&buffer_idxs_to_fetch, batch_indices_bytes));
  CheckCuda(cudaMalloc(&miss_ids, std::min(bSize, kZeroCopyLimit) * sizeof(int)));
  CheckCuda(cudaMalloc(&device_slots, batch_indices_bytes));
  CheckCuda(cudaMalloc(&device_admission_positions, batch_indices_bytes));
  batch_values.resize(static_cast<size_t>(bSize) * clSize);
  CheckCuda(cudaStreamSynchronize(stream));
}

BufferPool::~BufferPool() {
  cudaFree(rows_cached);
  cudaFree(rows_requested);
  cudaFree(rows_to_fetch);
  cudaFree(batch_idxs_to_fetch);
  cudaFree(buffer_idxs_to_fetch);
  cudaFree(miss_ids);
#ifndef BPM_CPU_PAGE_TABLE
  cudaFree(buckets);
  cudaFree(slot_rows);
  cudaFree(slot_buckets);
  cudaFree(device_row_ids);
  cudaFreeHost(host_miss_groups);
#endif
  cudaFree(device_slots);
  cudaFree(device_admission_positions);
  cudaStreamDestroy(stream);

  while (lru.evict() != -1) {}
  if (profile) {
    std::fprintf(stderr, "bpm_profile,%zu,%zu,%.6f,%.6f,%.6f\n",
                 profile_requests, profile_misses, lookup_ms, fetch_ms, update_ms);
  }
}

int BufferPool::Size() {
  return bpm_size;
}

namespace {

__global__ void FetchRows(float* output, const float* values, const int* positions,
                          const int* source_rows, size_t elements, int width) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements) return;

  size_t row = i / width;
  size_t col = i % width;
  output[static_cast<size_t>(positions[row]) * width + col] =
      values[static_cast<size_t>(source_rows[row]) * width + col];
}

}  // namespace

void BufferPool::Fetch(const std::vector<int>& row_idxs, const std::vector<int>& batch_idxs) {
  if (row_idxs.empty()) return;

  size_t index_bytes = row_idxs.size() * sizeof(int);
  size_t elements = row_idxs.size() * query_size;
  size_t blocks = (elements + kThreads - 1) / kThreads;
  CheckCuda(cudaMemcpyAsync(batch_idxs_to_fetch, batch_idxs.data(), index_bytes,
                            cudaMemcpyHostToDevice, stream));
  if (row_idxs.size() <= kZeroCopyLimit) {
    CheckCuda(cudaMemcpyAsync(miss_ids, row_idxs.data(), index_bytes,
                              cudaMemcpyHostToDevice, stream));
    FetchRows<<<blocks, kThreads, 0, stream>>>(
        rows_requested, cpu_mapped_values, batch_idxs_to_fetch, miss_ids, elements, query_size);
    CheckCuda(cudaGetLastError());
    return;
  }

  std::unordered_map<int, int> staged_rows;
  fetchBufferPos.resize(row_idxs.size());
  for (size_t i = 0; i < row_idxs.size(); ++i) {
    auto [entry, inserted] = staged_rows.try_emplace(row_idxs[i], staged_rows.size());
    int loc = entry->second;
    fetchBufferPos[i] = loc;
    if (inserted) {
      const float* row = valueRows + static_cast<size_t>(row_idxs[i]) * query_size;
      std::copy_n(row, query_size, batch_values.data() + static_cast<size_t>(loc) * query_size);
    }
  }

  CheckCuda(cudaMemcpyAsync(rows_to_fetch, batch_values.data(),
                            staged_rows.size() * query_size * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
  CheckCuda(cudaMemcpyAsync(buffer_idxs_to_fetch, fetchBufferPos.data(), index_bytes,
                            cudaMemcpyHostToDevice, stream));
  FetchRows<<<blocks, kThreads, 0, stream>>>(
      rows_requested, rows_to_fetch, batch_idxs_to_fetch, buffer_idxs_to_fetch, elements, query_size);
  CheckCuda(cudaGetLastError());
}

void BufferPool::SetPolicy(CacheType policy) {
  if (style == policy) return;

  if (style == CacheType::LRU) {
    while (lru.evict() != -1) {}
  } else if (style == CacheType::LFU) {
    while (lfu.evict() != -1) {}
  }

  for (int slot = 0; slot < bpm_size; ++slot) {
    if (policy == CacheType::LRU) lru.put(slot, slot);
    if (policy == CacheType::LFU) lfu.put(slot, slot);
  }
  style = policy;
}

auto BufferPool::Find(const std::vector<int>& row_idxs, CacheType policy) -> float* {
  if (row_idxs.empty()) return rows_requested;
  SetPolicy(policy);

  using Clock = std::chrono::steady_clock;
  auto phase_start = profile ? Clock::now() : Clock::time_point{};
  auto finish_phase = [&](double& total_ms) {
    auto now = Clock::now();
    total_ms += std::chrono::duration<double, std::milli>(now - phase_start).count();
    phase_start = now;
  };

  int count = row_idxs.size();
  size_t elements = row_idxs.size() * query_size;
  size_t index_bytes = row_idxs.size() * sizeof(int);
#ifdef BPM_CPU_PAGE_TABLE
  for (int i = 0; i < count; ++i) {
    auto entry = cpu_page_table.find(row_idxs[i]);
    lookup_slots[i] = entry == cpu_page_table.end() ? -1 : entry->second;
  }
  CheckCuda(cudaMemcpyAsync(device_slots, lookup_slots.data(), index_bytes,
                            cudaMemcpyHostToDevice, stream));
#else
  CheckCuda(cudaMemcpyAsync(device_row_ids, row_idxs.data(), index_bytes,
                            cudaMemcpyHostToDevice, stream));
  LookupSlots<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      device_row_ids, device_slots, count, buckets, slot_rows, bucket_count,
      policy == CacheType::Hash ? mapped_miss_groups : nullptr);
  CheckCuda(cudaGetLastError());
#endif
  CopyHits<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      rows_requested, rows_cached, device_slots, elements, query_size);
  CheckCuda(cudaGetLastError());
#ifndef BPM_CPU_PAGE_TABLE
  if (policy != CacheType::Hash) {
    CheckCuda(cudaMemcpyAsync(lookup_slots.data(), device_slots, index_bytes,
                              cudaMemcpyDeviceToHost, stream));
  }
  CheckCuda(cudaStreamSynchronize(stream));
#else
  if (profile) CheckCuda(cudaStreamSynchronize(stream));
#endif
  if (profile) finish_phase(lookup_ms);

  std::vector<int> missed_rows;
  std::vector<int> miss_positions;
  auto record_miss = [&](int position) {
    missed_rows.push_back(row_idxs[position]);
    miss_positions.push_back(position);
  };

#ifndef BPM_CPU_PAGE_TABLE
  if (policy == CacheType::Hash) {
    int group_count = (count + kWarpSize - 1) / kWarpSize;
    for (int g = 0; g < group_count; ++g) {
      const int* group = host_miss_groups + g * kMissGroupSize;
      for (int j = 1; j <= group[0]; ++j) record_miss(group[j]);
    }
  } else
#endif
  {
    for (int i = 0; i < count; ++i) {
      int slot = lookup_slots[i];
      if (slot == -1) {
        record_miss(i);
      } else if (policy == CacheType::LRU) {
        lru.get(slot);
      } else if (policy == CacheType::LFU) {
        lfu.get(slot);
      }
    }
  }

  Fetch(missed_rows, miss_positions);
  if (profile) {
    CheckCuda(cudaStreamSynchronize(stream));
    profile_requests += count;
    profile_misses += missed_rows.size();
    finish_phase(fetch_ms);
  }

  std::vector<int> admissions;
  std::unordered_set<int> admitted_rows;
  for (size_t i = 0; i < missed_rows.size() &&
       admissions.size() < static_cast<size_t>(bpm_capacity); ++i) {
    if (admitted_rows.insert(missed_rows[i]).second) admissions.push_back(miss_positions[i]);
  }

  int previous_size = bpm_size;
  std::vector<int> admission_slots;
  admission_slots.reserve(admissions.size());
  for (size_t i = 0; i < admissions.size(); ++i) {
    int slot;
    if (bpm_size < bpm_capacity) {
      slot = bpm_size++;
    } else if (policy == CacheType::LRU) {
      slot = lru.evict();
    } else if (policy == CacheType::LFU) {
      slot = lfu.evict();
    } else {
      slot = next_victim;
      next_victim = (next_victim + 1) % bpm_capacity;
    }
    admission_slots.push_back(slot);
  }
  // Select all victims before adding admissions to the replacement policy.
  for (int slot : admission_slots) {
    if (policy == CacheType::LRU) lru.put(slot, slot);
    if (policy == CacheType::LFU) lfu.put(slot, slot);
  }

  if (!admissions.empty()) {
    size_t admission_bytes = admissions.size() * sizeof(int);
    CheckCuda(cudaMemcpyAsync(device_admission_positions, admissions.data(), admission_bytes,
                              cudaMemcpyHostToDevice, stream));
    CheckCuda(cudaMemcpyAsync(device_slots, admission_slots.data(), admission_bytes,
                              cudaMemcpyHostToDevice, stream));

    size_t admission_elements = admissions.size() * query_size;
    CopyAdmissions<<<(admission_elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        rows_cached, rows_requested, device_admission_positions, device_slots,
        admission_elements, query_size);
    CheckCuda(cudaGetLastError());
#ifdef BPM_CPU_PAGE_TABLE
    for (size_t i = 0; i < admissions.size(); ++i) {
      int slot = admission_slots[i];
      if (slot < previous_size) cpu_page_table.erase(cpu_slot_rows[slot]);
      int row = row_idxs[admissions[i]];
      cpu_slot_rows[slot] = row;
      cpu_page_table.emplace(row, slot);
    }
#else
    int evictions = admissions.size() - (bpm_size - previous_size);
    int blocks = (admissions.size() + kThreads - 1) / kThreads;
    if (evictions > 0) {
      EraseSlots<<<blocks, kThreads, 0, stream>>>(
          device_slots, admissions.size(), previous_size, buckets, slot_buckets);
      CheckCuda(cudaGetLastError());
    }
    InsertSlots<<<blocks, kThreads, 0, stream>>>(
        device_row_ids, device_admission_positions, device_slots, admissions.size(),
        buckets, slot_rows, slot_buckets, bucket_count);
    CheckCuda(cudaGetLastError());
    evictions_since_rebuild += evictions;
    // The total evictions since the last rebuild upper-bounds the tombstone count.
    if (evictions_since_rebuild > bucket_count / 4) {
      CheckCuda(cudaMemsetAsync(buckets, 0xff, bucket_count * sizeof(int), stream));
      RebuildTable<<<(bpm_size + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          bpm_size, buckets, slot_rows, slot_buckets, bucket_count);
      CheckCuda(cudaGetLastError());
      evictions_since_rebuild = 0;
    }
#endif
  }
  CheckCuda(cudaStreamSynchronize(stream));
  if (profile) finish_phase(update_ms);
  return rows_requested;
}

auto BufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
  return Find(row_idxs, CacheType::Hash);
}

auto BufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
  return Find(row_idxs, CacheType::LRU);
}

auto BufferPool::FindLFU(std::vector<int>& row_idxs) -> float* {
  return Find(row_idxs, CacheType::LFU);
}
