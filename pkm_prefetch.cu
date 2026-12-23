#include <math_constants.h>
#include <cmath>
// Fixed-shape Sakana layer-2 replay. Input starts after the two subkey top-k operations.
#include "buffer_pool/device_pool.cuh"
#include <cub/cub.cuh>
#include "baselines.h"
#include <cub/block/block_radix_sort.cuh>
#include <array>
#include <fstream>
#include <vector>
#include <memory>
#include <string>

using device_pool::check;
using device_pool::allocate;
constexpr int K = 32;
constexpr int Heads = 1024;  // 256 tokens x 4 heads
constexpr int Count = Heads * K;
constexpr int Rows = 512 * 512;
constexpr int Width = VALUES_PER_ROW;

constexpr int Capacity = Rows/10/8*8; // match NVIDIA's eight-way sets
#ifdef PKM_NVE
#include "pkm_nve.cuh"
#endif

struct Batch {
  float left[Count], right[Count];
  int left_id[Count], right_id[Count], reference[Count];
  float scores[Count];
};

__constant__ int pairs[128];

__device__ int row_id(const Batch* batch, int base, int pair) {
  return 512 * batch->left_id[base + pair / K] + batch->right_id[base + pair % K];
}

// Stable sorting breaks ties by Cartesian position in both versions.
template<int Items>
__global__ void route(const Batch* batch, int* ids, float* weights, float* scores) {
  using Sort = cub::BlockRadixSort<float, 128, Items, int>;
  __shared__ typename Sort::TempStorage storage;
  __shared__ float exps[K];
  int base = blockIdx.x * K;
  float values[Items];
  int indices[Items];
  for (int j = 0; j < Items; ++j) {
    int pos = threadIdx.x * Items + j;
    int pair = Items == 1 ? pairs[pos] : pos;
    indices[j] = pair;
    values[j] = pair < 0 ? -CUDART_INF_F :
        batch->left[base + pair / K] + batch->right[base + pair % K];
  }
  Sort(storage).SortDescendingBlockedToStriped(values, indices);
  int lane = threadIdx.x;
  if (lane < K) {
    ids[base + lane] = row_id(batch, base, indices[0]);
    scores[base + lane] = values[0];
    float maximum = __shfl_sync(0xffffffff, values[0], 0);
    exps[lane] = expf(values[0] - maximum);
    __syncwarp();
    float sum = 0;
    for (int j = 0; j < K; ++j) sum += exps[j];
    weights[base + lane] = exps[lane] / sum;
  }
}

// Inspect the 29 cells with (i+1)*(j+1) <= 11. Every outside cell
// is dominated by one of the six minimal outside cells. Strictly beating
// their maximum leaves at most 28 competitors, even with arbitrary ties.
constexpr int Inside = 29;
__constant__ int interior[Inside];
__constant__ int frontier[] = {11, K+5, 2*K+3, 3*K+2, 5*K+1, 11*K};

__global__ void certify(const Batch* batch, int* certified) {
  int head = (blockIdx.x * blockDim.x + threadIdx.x) / K;
  int lane = threadIdx.x % K;
  int base = head*K;
  float bound = -CUDART_INF_F;
  if (lane < 6) {
    int p = frontier[lane];
    bound = batch->left[base+p/K] + batch->right[base+p%K];
  }
  for (int delta = 16; delta; delta /= 2)
    bound = fmaxf(bound, __shfl_down_sync(0xffffffff, bound, delta));
  bound = __shfl_sync(0xffffffff, bound, 0);
  if (lane < Inside) {
    int p = interior[lane];
    float score = batch->left[base+p/K] + batch->right[base+p%K];
    certified[head*Inside+lane] = score > bound ? row_id(batch,base,p) : -1;
  }
}

// A small rectangle of high-ranked subkeys can be fetched before final selection.
// Only the exact selection participates in aggregation and cache admission.
__global__ void predict(const Batch* batch, int side, const int* certified, const int* slots,
                        int* owners, const float* host, float* staging) {
  int candidate = blockIdx.x;
  int per_head = certified ? Inside : side * side;
  int rank = candidate % per_head;
  int row = certified ? certified[candidate] : row_id(batch, candidate / per_head * K, rank / side * K + rank % side);
  __shared__ int fetch;
  if (threadIdx.x == 0) {
    fetch = row >= 0 && slots[row] < 0 && atomicCAS(owners + row, -1, candidate) == -1;
  }
  __syncthreads();
  if (fetch) {
    for (int col = threadIdx.x; col < Width; col += blockDim.x)
      staging[size_t(candidate) * Width + col] = host[size_t(row) * Width + col];
  }
}

// Keep only a small number of fetch blocks in flight so routing blocks
// can run while the GPU waits for mapped host reads.
__global__ void fetch_limited(const int* certified, const int* slots, int* owners,
                              const float* host, float* staging) {
  int lane = threadIdx.x % 32;
  for (int i = (blockIdx.x*blockDim.x+threadIdx.x)/32; i < Heads*Inside;
       i += gridDim.x*blockDim.x/32) {
    int row = certified[i];
    int fetch = lane == 0 && row >= 0 && slots[row] < 0 && atomicCAS(owners+row,-1,i) == -1;
    if (__shfl_sync(0xffffffff,fetch,0)) {
      for (int col = lane; col < Width; col += 32)
        staging[size_t(i)*Width+col] = host[size_t(row)*Width+col];
    }
  }
}

// Capture once per policy. Each launch consumes 20 GPU-resident batches
// and writes all results to device memory. Cache state persists until reset.
void benchmark_graph(Batch* inputs, float* mapped, float* resident,
                     int* ids, float* weights, float* scores) {
  constexpr int batches = 20;
  constexpr int stride = 256 * Width;
  float* outputs;
  allocate(outputs, batches * stride);
  std::vector<float> expected(batches * stride), actual(batches * stride);
  auto stream = cudaStreamPerThread;
  for (int b = 0; b < batches; ++b) {
    route<8><<<Heads,128,0,stream>>>(inputs+b,ids,weights,scores);
    weighted_sum(resident,ids,weights,256,128,outputs+b*stride,nullptr,stream);
  }
  check(cudaStreamSynchronize(stream));
  check(cudaMemcpy(expected.data(),outputs,expected.size()*sizeof(float),cudaMemcpyDeviceToHost));

  cudaEvent_t start, finish;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&finish));
  printf("trial,policy,execution,total_ms,batches\n");
  for (bool bloom : {false,true}) {
    device_pool::Pool pool(Rows,Capacity,Count,Width,mapped,bloom);
    auto enqueue = [&]() {
      for (int b = 0; b < batches; ++b) {
        route<1><<<Heads,128,0,stream>>>(inputs+b,ids,weights,scores);
        float** pointers = pool.lookup(ids);
        weighted_sum(nullptr,nullptr,weights,256,128,outputs+b*stride,pointers,stream);
        pool.commit(ids);
      }
    };
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    enqueue();
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    for (int trial = -1; trial < 7; ++trial) {
      for (int step = 0; step < 2; ++step) {
        bool replay = (trial+1+step)%2;
        pool.reset();
        if (trial < 0) check(cudaMemsetAsync(outputs,0xff,actual.size()*sizeof(float),stream));
        check(cudaEventRecord(start,stream));
        if (replay) check(cudaGraphLaunch(executable,stream));
        else enqueue();
        check(cudaEventRecord(finish,stream));
        check(cudaEventSynchronize(finish));
        if (trial < 0) {
          check(cudaMemcpy(actual.data(),outputs,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
          if (actual != expected) {
            fprintf(stderr,"Graph benchmark output mismatch (bloom=%d replay=%d)\n",bloom,replay);
            std::abort();
          }
          continue;
        }
        float ms;
        check(cudaEventElapsedTime(&ms,start,finish));
        printf("%d,%s,%s,%.6f,%d\n",trial,bloom?"bloom":"demand",replay?"graph":"eager",ms,batches);
      }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(finish));
  check(cudaFree(outputs));
}

int main(int argc, char** argv) {
  bool graph_mode = argc == 3 && std::string(argv[2]) == "--graph";
  if (argc != 2 && !graph_mode) return 1;
  std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
  if (!file || file.tellg() != 20 * sizeof(Batch)) return 2;
  file.seekg(0);
  std::vector<Batch> batches(20);
  if (!file.read(reinterpret_cast<char*>(batches.data()), 20 * sizeof(Batch))) return 3;
  for (const auto& batch : batches) {
    for (int i = 0; i < Count; ++i) {
      if (unsigned(batch.left_id[i]) >= 512 || unsigned(batch.right_id[i]) >= 512 ||
          !std::isfinite(batch.left[i]) || !std::isfinite(batch.right[i])) return 4;
      if (i % K && (batch.left[i] > batch.left[i-1] || batch.right[i] > batch.right[i-1]))
        return 5;
    }
  }

  // With sorted halves, (i+1)*(j+1) pairs dominate or tie pair (i,j).
  // All except itself precede it in the stable order. Only 119 pairs survive.
  std::array<int,128> candidates;
  candidates.fill(-1);
  int n = 0;
  for (int i = 0; i < K; ++i)
    for (int j = 0; (i+1)*(j+1) <= K; ++j)
      candidates.at(n++) = i*K+j;
  check(cudaMemcpyToSymbol(pairs, candidates.data(), sizeof(candidates)));

  std::array<int,Inside> inner;
  int m = 0;
  for (int i=0; i<11; ++i)
    for (int j=0; (i+1)*(j+1)<=11; ++j) inner.at(m++) = i*K+j;
  check(cudaMemcpyToSymbol(interior,inner.data(),sizeof(inner)));

  float *resident;
  allocate(resident,size_t(Rows)*Width);
  fill_synthetic(resident, Rows);
  float *host, *mapped, *staging, *weights, *scores, *output;
  int *ids, *owners;
  Batch* inputs;
  allocate(inputs, batches.size());
  check(cudaMemcpy(inputs, batches.data(), batches.size()*sizeof(Batch), cudaMemcpyHostToDevice));
  check(cudaHostAlloc(&host, size_t(Rows)*ROW_BYTES, cudaHostAllocMapped));
  check(cudaHostGetDevicePointer(&mapped, host, 0));
  fill_synthetic(mapped, Rows);
  check(cudaDeviceSynchronize());
  allocate(ids, Count);
  allocate(weights, Count);
  allocate(scores, Count);
  if (graph_mode) {
    benchmark_graph(inputs,mapped,resident,ids,weights,scores);
    cudaFree(inputs);
    cudaFree(resident);
    cudaFree(ids);
    cudaFree(weights);
    cudaFree(scores);
    cudaFreeHost(host);
    return 0;
  }
  int *certified;
  allocate(certified,Heads*Inside);
  allocate(owners, Rows);
  allocate(staging, size_t(Heads)*Inside*Width);
  allocate(output, 256*Width);
  cudaStream_t early;
  check(cudaStreamCreateWithFlags(&early, cudaStreamNonBlocking));
  cudaEvent_t start, ready, finish;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&ready));
  check(cudaEventCreate(&finish));
  std::vector<int> expected_ids(20*Count), actual_ids(Count);
  std::vector<float> expected(20*256*Width), actual(256*Width), actual_scores(Count);
  int ties = 0;
  std::vector<int> early_ids(Heads*Inside), fetched(Rows);
  const char* names[] = {"demand","corner1","corner2","corner3","corner4","corner5",
                         "cert_serial","cert_overlap","resident","host","cert_limited"
#ifdef PKM_NVE
                         ,"nve","nve_sort"
#endif
  };
  constexpr int variants = sizeof(names)/sizeof(*names);
  printf("trial,pruned,method,median_ms,certified,staged\n");
  for (int trial = -1; trial < 5; ++trial) {
    for (int step = 0; step < 2*variants; ++step) {
      int mode = (step + std::max(trial,0)*7) % (2*variants);
      int method = mode % variants;
      bool pruned = mode >= variants;
      bool cert = method == 6 || method == 7 || method == 10;
      int side = method <= 5 ? method : 0;
      int guaranteed = 0, staged = 0;
      std::unique_ptr<device_pool::Pool> pool;
      if (method < 8 || cert) pool.reset(new device_pool::Pool(Rows, Capacity, Count, Width, mapped));
#ifdef PKM_NVE
      std::unique_ptr<NvidiaCache> nve_cache;
      if (method >= 11) nve_cache.reset(new NvidiaCache(method == 12,ids,mapped));
#endif
      check(cudaDeviceSynchronize());
      std::vector<float> times;
      for (int b = 0; b < 20; ++b) {
        check(cudaEventRecord(start, cudaStreamPerThread));
        if (side || cert) {
          check(cudaStreamWaitEvent(early, start, 0));
          check(cudaMemsetAsync(owners, 0xff, Rows*sizeof(int), early));
          if (cert) certify<<<Count/128,128,0,early>>>(inputs+b, certified);
          if (method == 10)
            fetch_limited<<<40,128,0,early>>>(certified,pool->slots(),owners,mapped,staging);
          else predict<<<Heads*(cert ? Inside : side*side), 128, 0, early>>>(
              inputs+b, side, cert ? certified : nullptr, pool->slots(), owners, mapped, staging);
          check(cudaEventRecord(ready, early));
          if (method == 6) check(cudaStreamWaitEvent(cudaStreamPerThread, ready, 0));
        }
        if (pruned) route<1><<<Heads,128,0,cudaStreamPerThread>>>(inputs+b,ids,weights,scores);
        else route<8><<<Heads,128,0,cudaStreamPerThread>>>(inputs+b,ids,weights,scores);
        if (pool) {
          float** pointers = side || cert ? pool->lookup(ids,ready,owners,staging) : pool->lookup(ids);
          weighted_sum(nullptr, nullptr, weights, 256, 128, output, pointers, cudaStreamPerThread);
          pool->commit(ids);
#ifdef PKM_NVE
        } else if (nve_cache) {
          nve_cache->fetch(ids,mapped);
          weighted_sum(nve_cache->rows(),nullptr,weights,256,128,output,nullptr,cudaStreamPerThread);
          nve_cache->commit(ids);
#endif
        } else {
          weighted_sum(method == 8 ? resident : mapped, ids, weights, 256, 128, output, nullptr, cudaStreamPerThread);
        }
        check(cudaEventRecord(finish, cudaStreamPerThread));
        check(cudaEventSynchronize(finish));
        float ms;
        check(cudaEventElapsedTime(&ms, start, finish));
        if (b) times.push_back(ms);
        if (trial == -1) {
          check(cudaMemcpy(actual_ids.data(), ids, Count*sizeof(int), cudaMemcpyDeviceToHost));
          check(cudaMemcpy(actual_scores.data(), scores, Count*sizeof(float), cudaMemcpyDeviceToHost));
          check(cudaMemcpy(actual.data(), output, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
          if (cert) {
            check(cudaMemcpy(early_ids.data(),certified,early_ids.size()*sizeof(int),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(fetched.data(),owners,Rows*sizeof(int),cudaMemcpyDeviceToHost));
            for (int i=0; i<Heads*Inside; ++i) {
              if (early_ids[i] < 0) continue;
              auto first = actual_ids.begin() + (i/Inside)*K;
              if (std::find(first,first+K,early_ids[i]) == first+K) return 8;
              ++guaranteed;
              staged += fetched[early_ids[i]] == i;
            }
          }
          auto ref_ids = expected_ids.begin()+b*Count;
          auto ref_output = expected.begin()+b*actual.size();
          if (mode == 0) {
            std::copy(actual_ids.begin(),actual_ids.end(),ref_ids);
            std::copy(actual.begin(),actual.end(),ref_output);
            for (int i=0; i<Count; ++i) {
              if (actual_scores[i] != batches[b].scores[i]) return 6;
              ties += actual_ids[i] != batches[b].reference[i];
              if (i % K == 0 && !std::is_permutation(actual_ids.begin()+i,actual_ids.begin()+i+K,
                                                      batches[b].reference+i)) return 9;
            }
          } else if (!std::equal(actual_ids.begin(),actual_ids.end(),ref_ids) ||
                     !std::equal(actual.begin(),actual.end(),ref_output)) return 7;
        }
      }
      std::sort(times.begin(),times.end());
      printf("%d,%d,%s,%.6f,",trial,pruned,names[method],times[9]);
      if (cert && trial == -1) printf("%d,%d\n",guaranteed,staged);
      else printf(",\n");
      fflush(stdout);
    }
  }
  fprintf(stderr,"Reference ID differences: %d\n",ties);
  check(cudaStreamDestroy(early));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(ready));
  check(cudaEventDestroy(finish));
  cudaFree(resident);
  cudaFree(certified);
  cudaFree(inputs);
  cudaFree(ids);
  cudaFree(owners);
  cudaFree(staging);
  cudaFree(weights);
  cudaFree(scores);
  cudaFree(output);
  cudaFreeHost(host);
}
