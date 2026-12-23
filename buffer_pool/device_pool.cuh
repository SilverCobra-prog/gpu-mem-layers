#pragma once

#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

// For dense, bounded row IDs. Batch operations default to the per-thread CUDA stream.
namespace device_pool {

inline void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "Device pool: %s\n", cudaGetErrorString(status));
    std::abort();
  }
}

__global__ void locate(const int* ids, int count, const int* slots, int* first,
                       int* positions, int* hits, int host_rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  positions[i] = i;
  if (ids[i] >= host_rows) {
    hits[i] = -2;  // permanent device partition
    return;
  }
  hits[i] = slots[ids[i]];
  if (hits[i] < 0) atomicMin(first + ids[i], i);
}

__global__ void resolve(const int* ids, int count, const int* first, const int* hits,
                        int width, float* cache, float* misses, float** pointers,
                        unsigned char* flags, int host_rows, float* device_tail) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int slot = hits[i];
  if (slot == -2) {
    pointers[i] = device_tail + size_t(ids[i] - host_rows)*width;
    flags[i] = 0;
    return;
  }
  int owner = slot < 0 ? first[ids[i]] : -1;
  flags[i] = owner == i;
  pointers[i] = slot < 0 ? misses + size_t(owner) * width : cache + size_t(slot) * width;
}

__global__ void gather(const int* ids, const float* host, const unsigned char* flags,
                       int width, float** destinations, const int* prefetched,
                       const float* staging) {
  int i = blockIdx.x;
  if (!flags[i]) return;
  int row = ids[i];
  int prediction = prefetched ? prefetched[row] : -1;
  const float* source = prediction < 0 ? host + size_t(row) * width
                                      : staging + size_t(prediction) * width;
  float* dest = destinations[i];
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    dest[col] = source[col];
  }
}

// Blocked Bloom filter for admission only. Each row selects a word and
// three bits. A collision can admit a cold row, never skip a required fetch.
__device__ inline unsigned bloom_mask(unsigned hash) {
  return (1u << (hash & 31)) | (1u << ((hash >> 5) & 31)) |
         (1u << ((hash >> 10) & 31));
}

template<bool Build>
__global__ void recent_rows(const int* ids, int count, unsigned* bloom,
                            unsigned words, unsigned char* flags) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned h = unsigned(ids[i]) * 0x9e3779b9u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  unsigned* word = bloom + __umulhi(h, words);
  unsigned mask = bloom_mask(h);
  if constexpr (Build) atomicOr(word, mask);
  else if (flags[i] && (*word & mask) != mask) flags[i] = 0;
}

__global__ void materialize(float* const* pointers, int width, float* output) {
  int i = blockIdx.x;
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    output[size_t(i) * width + col] = pointers[i][col];
  }
}

// Count a row once per batch because duplicate misses share one transfer.
// Lazy exponential decay avoids scanning the table on each step.
struct Frequency {
  unsigned *epoch = nullptr, *last = nullptr;
  float* score = nullptr;
  __device__ float at(int row, unsigned now, unsigned previous) const {
    return score[row] * exp2f(-0.25f * float(now-previous)); // four-batch half-life
  }
};

__global__ void observe(const int* ids, int count, int rows, Frequency f) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= count || ids[i] >= rows) return;
  int row = ids[i];
  unsigned now = *f.epoch;
  unsigned previous = atomicExch(f.last+row,now);
  // Exactly one writer per row, even when a head repeats a request.
  if (previous != now) f.score[row] = 1.f + f.at(row,now,previous);
}

// A hit in this batch has score >= 1 after observe(), so its slot is
// protected until all consumers finish. Compact the remaining slots in
// cyclic order. CUB selection preserves that order.
__global__ void cold_slots(const int* tags, int capacity, const int* cursor,
                           Frequency f, int* order, unsigned char* cold) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= capacity) return;
  int slot = (*cursor+i)%capacity;
  order[i] = slot;
  int row = tags[slot];
  cold[i] = row < 0 || f.at(row,*f.epoch,f.last[row]) < 1.f;
}

__global__ void reserve_slots(const int* ids, const int* selected, const int* count,
                              int* slots, int* tags, const int* victims, const int* available,
                              int* cursor, int capacity, unsigned* epoch) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  int n = min(*count,*available);
  if (i == 0) {
    ++*epoch;
    if (n) *cursor = (victims[n-1]+1)%capacity;
  }
  if (i >= n) return;
  int slot = victims[i], row = ids[selected[i]], old = tags[slot];
  if (old >= 0) slots[old] = -1;
  tags[slot] = row;
  slots[row] = slot;
}

// Redirect every duplicate, including the gather owner. Misses for which
// there is no eligible victim keep their original shared scratch pointer.
__global__ void redirect(const int* ids, int count, const int* hits, const int* slots,
                         float* cache, int width, float** pointers) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= count || hits[i] != -1) return;
  int slot = slots[ids[i]];
  if (slot >= 0) pointers[i] = cache + size_t(slot)*width;
}

// Each selected row was absent at the start of this batch. Victims and
// incoming rows are disjoint, and each slot is replaced at most once.
template<bool Adaptive>
__global__ void admit(const int* ids, const int* selected, const int* count,
                      const int* cursor, int capacity, int width, const float* misses,
                      float* cache, int* slots, int* tags, Frequency f) {
  int index = blockIdx.x;
  if (index >= *count) return;
  int i = selected[index];
  int slot = (*cursor + index) % capacity;
  if constexpr (Adaptive) {
    // Pair each miss with one distinct rotating slot. A rejection still
    // advances the cursor so a popular victim cannot block later batches.
    __shared__ bool replace;
    if (!threadIdx.x) {
      int old = tags[slot];
      replace = old < 0 || f.score[ids[i]] > f.at(old,*f.epoch,f.last[old]);
    }
    __syncthreads();
    if (!replace) return;
  }
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    cache[size_t(slot) * width + col] = misses[size_t(i) * width + col];
  }
  if (threadIdx.x == 0) {
    int previous = tags[slot];
    if (previous >= 0) slots[previous] = -1;
    tags[slot] = ids[i];
    slots[ids[i]] = slot;
  }
}

__global__ void advance(int* cursor, const int* count, int capacity, unsigned* epoch) {
  if (epoch) ++*epoch;
  *cursor = (*cursor + min(*count, capacity)) % capacity;
}

template <class T>
inline void allocate(T*& pointer, size_t count) {
  check(cudaMalloc(&pointer, count * sizeof(T)));
}

__global__ void seed_rows(const int* ids, const float* host, float* cache,
                          int* slots, int* tags, int width) {
  int slot = blockIdx.x;
  int row = ids[slot];
  if (threadIdx.x == 0) {
    slots[row] = slot;
    tags[slot] = row;
  }
  for (int j=threadIdx.x; j<width; j+=blockDim.x)
    cache[size_t(slot)*width+j] = host[size_t(row)*width+j];
}

enum class Admission { Fifo, Bloom, Adaptive, ColdFirst };

class Pool {
 public:
  Pool(int rows, int capacity, int batch, int width, float* mapped, bool bloom_admission = false)
      : Pool(rows, capacity, batch, width, mapped,
             bloom_admission ? Admission::Bloom : Admission::Fifo) {}

  Pool(int rows, int capacity, int batch, int width, float* mapped, Admission policy)
      : rows_(rows), capacity_(capacity), batch_(batch), width_(width), mapped_(mapped) {
    allocate(slots_, rows);
    allocate(first_, rows);
    allocate(tags_, capacity);
    allocate(cache_, size_t(capacity) * width);
    allocate(misses_, size_t(batch) * width);
    allocate(pointers_, batch);
    allocate(flags_, batch);
    allocate(hits_, batch);
    allocate(positions_, batch);
    allocate(selected_, batch);
    allocate(count_, 1);
    allocate(cursor_, 1);
    if (policy == Admission::Adaptive || policy == Admission::ColdFirst) {
      allocate(freq_.epoch,1);
      allocate(freq_.last,rows);
      allocate(freq_.score,rows);
    }
    if (policy == Admission::Bloom) {
      bloom_words_ = (unsigned(batch) + 3) / 4; // 8 bits per request
      allocate(bloom_, bloom_words_);
    }
    reset();
    check(cub::DeviceSelect::Flagged(nullptr, bytes_, positions_, flags_, selected_, count_, batch));
    if (policy == Admission::ColdFirst) {
      allocate(order_,capacity);
      allocate(cold_,capacity);
      allocate(victims_,capacity);
      allocate(available_,1);
      size_t extra = 0;
      check(cub::DeviceSelect::Flagged(nullptr,extra,order_,cold_,victims_,available_,capacity));
      bytes_ = std::max(bytes_,extra);
    }
    check(cudaMalloc(&scratch_, bytes_));
  }

  // Order reset before lookup if using a different stream for graph replay.
  void reset() {
    if (freq_.epoch) {
      check(cudaMemsetAsync(freq_.epoch,0,sizeof(unsigned),cudaStreamPerThread));
      check(cudaMemsetAsync(freq_.last,0xff,rows_*sizeof(unsigned),cudaStreamPerThread));
      check(cudaMemsetAsync(freq_.score,0,rows_*sizeof(float),cudaStreamPerThread));
    }
    if (bloom_) check(cudaMemsetAsync(bloom_, 0, bloom_words_*sizeof(unsigned), cudaStreamPerThread));
    check(cudaMemsetAsync(slots_, 0xff, rows_ * sizeof(int), cudaStreamPerThread));
    check(cudaMemsetAsync(tags_, 0xff, capacity_ * sizeof(int), cudaStreamPerThread));
    check(cudaMemsetAsync(cursor_, 0, sizeof(int), cudaStreamPerThread));
  }

  // Use after reset with capacity_ unique, in-range host row IDs on device.
  void seed(const int* ids) {
    seed_rows<<<capacity_,256,0,cudaStreamPerThread>>>(ids,mapped_,cache_,slots_,tags_,width_);
    check(cudaGetLastError());
  }

  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  ~Pool() {
    if (order_) {
      cudaFree(order_);
      cudaFree(cold_);
      cudaFree(victims_);
      cudaFree(available_);
    }
    if (freq_.epoch) {
      cudaFree(freq_.epoch);
      cudaFree(freq_.last);
      cudaFree(freq_.score);
    }
    if (bloom_) cudaFree(bloom_);
    cudaFree(slots_);
    cudaFree(first_);
    cudaFree(tags_);
    cudaFree(cache_);
    cudaFree(misses_);
    cudaFree(pointers_);
    cudaFree(flags_);
    cudaFree(hits_);
    cudaFree(positions_);
    cudaFree(selected_);
    cudaFree(count_);
    cudaFree(cursor_);
    cudaFree(scratch_);
  }

  // Consume these row pointers before commit() can overwrite a hit.
  // One flag per unique host miss, valid between lookup and commit.
  const unsigned char* miss_flags() const { return flags_; }
  const int* slots() const { return slots_; }

  // Optional device_tail backs IDs >= rows_ permanently. Such rows never
  // enter the host-row directory or eviction queue. Keep both buffers alive.
  float** lookup(const int* ids, cudaEvent_t ready = nullptr,
                 const int* prefetched = nullptr, const float* staging = nullptr,
                 cudaStream_t stream = cudaStreamPerThread, float* device_tail = nullptr) {
    int blocks = (batch_ + 255) / 256;
    check(cudaMemsetAsync(first_, 0x7f, rows_ * sizeof(int), stream));
    locate<<<blocks, 256, 0, stream>>>(ids, batch_, slots_, first_, positions_, hits_, rows_);
    resolve<<<blocks, 256, 0, stream>>>(ids, batch_, first_, hits_, width_, cache_, misses_, pointers_, flags_, rows_, device_tail);
    if (order_) {
      observe<<<blocks,256,0,stream>>>(ids,batch_,rows_,freq_);
      cold_slots<<<(capacity_+255)/256,256,0,stream>>>(tags_,capacity_,cursor_,freq_,order_,cold_);
      check(cub::DeviceSelect::Flagged(scratch_,bytes_,order_,cold_,victims_,available_,capacity_,stream));
      check(cub::DeviceSelect::Flagged(scratch_,bytes_,positions_,flags_,selected_,count_,batch_,stream));
    }
    if (ready) check(cudaStreamWaitEvent(stream, ready, 0));
    if (order_) {
      // The optional prefetch stream has finished reading the old directory.
      reserve_slots<<<blocks,256,0,stream>>>(ids,selected_,count_,slots_,tags_,victims_,available_,
                                            cursor_,capacity_,freq_.epoch);
      redirect<<<blocks,256,0,stream>>>(ids,batch_,hits_,slots_,cache_,width_,pointers_);
    }
    gather<<<batch_, 256, 0, stream>>>(ids, mapped_, flags_, width_, pointers_,
                                                  prefetched, staging);
    check(cudaGetLastError());
    return pointers_;
  }

  void commit(const int* ids, cudaStream_t stream = cudaStreamPerThread) {
    if (order_) return; // Already installed by lookup.
    if (bloom_) {
      // Gather has already served every miss. Filter the unique admissions
      // against the previous batch, then rebuild from all current accesses.
      int blocks = (batch_ + 255) / 256;
      recent_rows<false><<<blocks,256,0,stream>>>(ids,batch_,bloom_,bloom_words_,flags_);
      check(cudaMemsetAsync(bloom_, 0, bloom_words_*sizeof(unsigned), stream));
      recent_rows<true><<<blocks,256,0,stream>>>(ids,batch_,bloom_,bloom_words_,flags_);
    }
    check(cub::DeviceSelect::Flagged(scratch_, bytes_, positions_, flags_, selected_, count_, batch_, stream));
    if (freq_.epoch) {
      observe<<<(batch_+255)/256,256,0,stream>>>(ids,batch_,rows_,freq_);
      apply_admissions<true>(ids,stream);
    } else {
      apply_admissions<false>(ids,stream);
    }
    advance<<<1,1,0,stream>>>(cursor_,count_,capacity_,freq_.epoch);
    check(cudaGetLastError());
  }

 private:
  template<bool Adaptive>
  void apply_admissions(const int* ids, cudaStream_t stream) {
    admit<Adaptive><<<std::min(batch_,capacity_),256,0,stream>>>(
        ids,selected_,count_,cursor_,capacity_,width_,misses_,cache_,slots_,tags_,freq_);
  }
  int *order_ = nullptr, *victims_ = nullptr, *available_ = nullptr;
  unsigned char* cold_ = nullptr;
  Frequency freq_;
  int rows_, capacity_, batch_, width_;
  float *mapped_, *cache_, *misses_;
  float** pointers_;
  unsigned char* flags_;
  int *slots_, *first_, *tags_, *hits_, *positions_, *selected_, *count_, *cursor_;
  unsigned* bloom_ = nullptr;
  unsigned bloom_words_ = 0;
  size_t bytes_ = 0;
  void* scratch_ = nullptr;
};
}  // namespace device_pool
