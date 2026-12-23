#include "buffer_pool/device_pool.cuh"
#include <cstdint>
#include <memory>

using device_pool::check;
constexpr int Width = 1024;
constexpr int Reads = 4*32;

__global__ void cast_keys(const int64_t* keys, int* ids, int n) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) ids[i] = static_cast<int>(keys[i]);
}

// Same aggregation for direct mapped reads and both cache policies.
__global__ void reduce_bag(const int* ids, const float* scores, float** rows,
                           const float* host, int split, const float* tail, float* out) {
  int base = blockIdx.x*Reads;
  int col = threadIdx.x + blockIdx.y*blockDim.x;
  float sum = 0;
  for (int j=base; j<base+Reads; ++j) {
    const float* row;
    if (rows) row = rows[j];
    else {
      int id = ids[j];
      row = id < split ? host + size_t(id)*Width : tail + size_t(id-split)*Width;
    }
    sum = fmaf(row[col],scores[j],sum);
  }
  out[size_t(blockIdx.x)*Width + col] = sum;
}

struct Bag {
  int *ids, split, tokens;
  float *mapped, *tail;
  bool frozen = false;
  unsigned char* diagnostic = nullptr;
  std::unique_ptr<device_pool::Pool> pool;
  ~Bag() { cudaFree(ids); }
};

extern "C" Bag* new_bag(float* host, int split, float* tail, int tokens, int policy) {
  auto b = new Bag;
  b->frozen = policy == 4;
  b->split = split;
  b->tokens = tokens;
  b->tail = tail;
  check(cudaHostGetDevicePointer(&b->mapped,host,0));
  device_pool::allocate(b->ids,tokens*Reads);
  using device_pool::Admission;
  if (policy) {
    Admission admission = policy == 5 ? Admission::ColdFirst :
                          policy == 3 ? Admission::Adaptive :
                          policy == 2 ? Admission::Bloom : Admission::Fifo;
    b->pool.reset(new device_pool::Pool(split,split/10,tokens*Reads,Width,b->mapped,admission));
  }
  check(cudaDeviceSynchronize());
  return b;
}

extern "C" void run_bag(Bag* b, const int64_t* keys, const float* scores, float* out,
                        cudaStream_t stream) {
  int count = b->tokens*Reads;
  cast_keys<<<(count+255)/256,256,0,stream>>>(keys,b->ids,count);
  float** rows = b->pool ? b->pool->lookup(b->ids,nullptr,nullptr,nullptr,stream,b->tail) : nullptr;
  reduce_bag<<<dim3(b->tokens,4),256,0,stream>>>(b->ids,scores,rows,b->mapped,b->split,b->tail,out);
  if (b->diagnostic)
    check(cudaMemcpyAsync(b->diagnostic,b->pool->miss_flags(),count,cudaMemcpyDeviceToDevice,stream));
  if (b->pool && !b->frozen) b->pool->commit(b->ids,stream);
  check(cudaGetLastError());
}
extern "C" void free_bag(Bag* b) { delete b; }

// Replay setup and diagnostics, called outside the timed graph.
extern "C" void reset_bag(Bag* b, const int* seed) {
  b->pool->reset();
  if (seed) b->pool->seed(seed);
  check(cudaStreamSynchronize(cudaStreamPerThread));
}
extern "C" void log_misses(Bag* b, unsigned char* dest) { b->diagnostic = dest; }
