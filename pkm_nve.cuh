#pragma once
// NVIDIA nv-embedding-cache ef86d1e7f80215bd13ce4ab810818e36554b01fa
#include <embedding_cache_combined.h>
#include <embedding_cache_combined.cuh>
#include <default_allocator.hpp>

__global__ void init_insert_inputs(const float* values, const int8_t** pointers, float* priority) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Count) {
    pointers[i] = reinterpret_cast<const int8_t*>(values + size_t(i)*Width);
    priority[i] = 1.f;
  }
}

class NvidiaCache {
  using Cache = nve::CacheSADeviceModify<uint32_t, uint32_t>;
  nve::DefaultAllocator allocator{nve::DefaultAllocator::DEFAULT_HOST_ALLOC_THRESHOLD};
  nve::Logger logger;
  Cache cache;
  nve::LookupContextHandle lookup;
  nve::ModifyContextHandle modify;
  nve::DefaultECEvent event{std::array<cudaStream_t,1>{cudaStreamPerThread}};
  float *values, *priority;
  int8_t* scratch = nullptr;
  size_t bytes = 0;
  const int8_t** pointers;
  static void verify(nve::ECError result) {
    if (result != ECERROR_SUCCESS) {
      fprintf(stderr, "NVE error %d\n", int(result));
      std::abort();
    }
  }
public:
  // Eight ways per set, each with a tag and counter, plus one timestamp per set.
  NvidiaCache(bool sorted, const int* ids, const float* mapped) : cache(&allocator, &logger, Cache::CacheConfig{Capacity*(ROW_BYTES+9ul), ROW_BYTES, 1}) {
    verify(cache.init());
    if (cache.get_max_num_embedding_vectors_in_cache() != Capacity) std::abort();
    verify(cache.lookup_context_create(lookup, nullptr, 0));
    verify(cache.modify_context_create(modify, Count));
    allocate(values, Count*Width);
    if (sorted) {
      verify(cache.lookup_sort_gather(lookup, reinterpret_cast<const uint32_t*>(ids), Count,
          reinterpret_cast<int8_t*>(values), reinterpret_cast<const int8_t*>(mapped),
          nullptr, bytes, 0, ROW_BYTES, 1024, cudaStreamPerThread));
      allocate(scratch,bytes);
    }
    allocate(priority, Count);
    allocate(pointers, Count);
    init_insert_inputs<<<(Count+255)/256,256>>>(values,pointers,priority);
  }
  float* rows() const { return values; }
  void fetch(const int* ids, const float* mapped) {
    auto keys = reinterpret_cast<const uint32_t*>(ids);
    if (scratch) {
      verify(cache.lookup_sort_gather(lookup, keys, Count, reinterpret_cast<int8_t*>(values),
          reinterpret_cast<const int8_t*>(mapped), scratch, bytes, 0, ROW_BYTES, 1024, cudaStreamPerThread));
    } else verify(cache.lookup(lookup, keys, Count, reinterpret_cast<int8_t*>(values),
                        reinterpret_cast<const int8_t*>(mapped), 0, ROW_BYTES, cudaStreamPerThread));
  }
  void commit(const int* ids) {
    auto keys = reinterpret_cast<const uint32_t*>(ids);
    verify(cache.insert(modify, keys, priority, pointers, Count, 0, &event, cudaStreamPerThread));
  }
  ~NvidiaCache() {
    verify(cache.modify_context_destroy(modify));
    verify(cache.lookup_context_destroy(lookup));
    cudaFree(scratch);
    cudaFree(values);
    cudaFree(pointers);
    cudaFree(priority);
  }
};
