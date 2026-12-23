#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "baselines.h"
#include "buffer_pool/device_pool.cuh"
#include "buffer_pool/buffer_pool.h"
#include "buffer_pool/sharded_buffer_pool.h"
#include "pkm/CycleTimer.h"

const double CACHE_FRACS[] = {0.10};

int num_rows, k, ids_per_batch, num_lookups, num_batches;
std::string policy;
int* ids;
float* host_table;
float* mapped_table;
std::vector<float> weights;
float* device_weights;
float* device_output;
int* device_ids;

const int* batch_ids(int b) { return ids + (size_t)b * ids_per_batch; }

void check_output(const std::string& name, int b) {
  const int* batch = batch_ids(b);
  std::vector<float> y(VALUES_PER_ROW);
  int stride = std::getenv("BPM_VALIDATE") ? 1 : 32;
  for (int n = 0; n < num_lookups; n += stride) {
    cudaMemcpy(y.data(), device_output + (size_t)n * VALUES_PER_ROW, ROW_BYTES, cudaMemcpyDeviceToHost);
    for (int col = 0; col < VALUES_PER_ROW; col++) {
      float expected = 0.f;
      for (int j = 0; j < k; j++) {
        expected += weights[n * k + j] * synthetic_value(batch[n * k + j], col);
      }
      if (!std::isfinite(y[col]) || fabsf(y[col] - expected) > 1e-4f) {
        fprintf(stderr, "FAIL %s: batch %d lookup %d col %d = %f, want %f\n", name.c_str(), b, n,
                col, y[col], expected);
        exit(1);
      }
    }
  }
}

template <class F, class Report = std::nullptr_t>
void run_batches(const std::string& name, int cache_rows, F run_batch,
                 Report report = nullptr) {
  std::vector<double> times;
  for (int b = 0; b < num_batches; b++) {
    double start = CycleTimer::currentSeconds();
    run_batch(b);
    device_pool::check(cudaDeviceSynchronize());
    double ms = 1000.0 * (CycleTimer::currentSeconds() - start);
    if constexpr (!std::is_same_v<Report, std::nullptr_t>) report(b);

    if (b == num_batches - 1 || std::getenv("BPM_VALIDATE")) check_output(name, b);
    if (b > 0) times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  int mid = times.size()/2;
  double median = (times[(times.size()-1)/2] + times[mid])/2.0;
  double mean = std::accumulate(times.begin(), times.end(), 0.0)/times.size();
  printf("%-12s %7d cache rows  median %.3f ms/batch mean %.3f ms/batch\n",
          name.c_str(), cache_rows, median, mean);
}

void sum_pool_rows(float* rows) {
  weighted_sum(rows, nullptr, device_weights, num_lookups, k, device_output, nullptr);
}

void sum_pool_rows(float** rows) {
  weighted_sum(nullptr, nullptr, device_weights, num_lookups, k, device_output, rows);
}


template <class Pool>
void run_pool(const std::string& name, int rows_per_pool, int num_pools) {
  Pool pool(rows_per_pool, VALUES_PER_ROW, ids_per_batch, host_table);
  std::vector<int> batch;
  using Clock = ShardedBufferPool::Clock;
  using Ms = std::chrono::duration<double, std::milli>;
  Clock::time_point batchStart, weightedStart;
  bool profile = false;
  if constexpr (std::is_same_v<Pool, ShardedBufferPool>) {
    profile = (policy == "lru" && std::getenv("PKM_PROFILE_LRU") != nullptr) ||
              (policy == "hash" && std::getenv("PKM_PROFILE_HASH") != nullptr);
    pool.measureLRU = profile;
    if (profile) fprintf(stderr,
        "batch,through_first_pthread_ms,zero_lookup_ms,one_lookup_ms,multiple_lookup_ms,"
        "copy_pointers_ms,weighted_sum_ms,last_pthread_ms,first_exit_ms\n");
  }
  run_batches(name, rows_per_pool * num_pools, [&](int b) {
    if (profile) batchStart = Clock::now();
    batch.assign(batch_ids(b), batch_ids(b) + ids_per_batch);

    if (policy == "lru") {
      auto rows = pool.FindLRU(batch);
      if (profile) weightedStart = Clock::now();
      sum_pool_rows(rows);
    }
    else if (policy == "lfu") {
      auto rows = pool.FindLFU(batch);
      sum_pool_rows(rows);
    }
    else{
      auto rows = pool.FindHash(batch);
      if (profile) weightedStart = Clock::now();
      sum_pool_rows(rows);
    }
  }, [&](int b) {
    if constexpr (std::is_same_v<Pool, ShardedBufferPool>) {
      if (profile && b > 0) {
        const auto done = Clock::now();
        pool.measureLookupIntervals();
        fprintf(stderr, "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", b,
                Ms(pool.dispatchStarted - batchStart).count(),
                pool.lookupMs[0], pool.lookupMs[1], pool.lookupMs[2],
                Ms(pool.pointersReady - pool.workersJoined).count(),
                Ms(done - weightedStart).count(),
                Ms(pool.lastWorkerLaunch - batchStart).count(),
                Ms(pool.firstWorkerFinish - batchStart).count());
      }
    }
  });
}

void run_device_pool(int capacity, bool copy_rows, bool cache_rows, bool graph = false) {
  device_pool::Pool pool(num_rows, capacity, ids_per_batch, VALUES_PER_ROW, mapped_table);
  float* output = nullptr;
  if (copy_rows) {
    device_pool::allocate(output, size_t(ids_per_batch) * VALUES_PER_ROW);
  }
  std::string name = cache_rows ? (copy_rows ? "gpu_copy" : "gpu_ptr") : "dedup";
  auto process = [&] {
    float** pointers = pool.lookup(device_ids);
    if (copy_rows) {
      device_pool::materialize<<<ids_per_batch, 256, 0, cudaStreamPerThread>>>(pointers, VALUES_PER_ROW, output);
      weighted_sum(output, nullptr, device_weights, num_lookups, k, device_output, nullptr, cudaStreamPerThread);
    } else {
      weighted_sum(nullptr, nullptr, device_weights, num_lookups, k, device_output, pointers, cudaStreamPerThread);
    }
    if (cache_rows) pool.commit(device_ids);
  };

  cudaGraph_t captured = nullptr;
  cudaGraphExec_t executable = nullptr;
  if (graph) {
    name = "gpu_graph";
    device_pool::check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    process();
    device_pool::check(cudaStreamEndCapture(cudaStreamPerThread, &captured));
    device_pool::check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
  }
  run_batches(name, cache_rows ? capacity : 0, [&](int b) {
    device_pool::check(cudaMemcpyAsync(device_ids, batch_ids(b), ids_per_batch * sizeof(int),
                                       cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (graph) {
      device_pool::check(cudaGraphLaunch(executable, cudaStreamPerThread));
    } else {
      process();
    }
  });
  if (graph) {
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(captured);
  }
  cudaFree(output);
}

int main(int argc, char** argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: bp_bench <trace.bin> <rows> <k> <ids per batch> <lru|lfu|hash|device-pool|gpu-graph>\n");
    return 1;
  }
  num_rows = atoi(argv[2]);
  k = atoi(argv[3]);
  ids_per_batch = atoi(argv[4]);
  policy = argv[5];
  if (num_rows <= 0 || k <= 0 || k > VALUES_PER_ROW || ids_per_batch <= 0 ||
      ids_per_batch % k != 0) {
    fprintf(stderr, "Invalid table or batch dimensions\n");
    return 1;
  }
  num_lookups = ids_per_batch / k;

  std::ifstream trace_file(argv[1], std::ios::binary | std::ios::ate);
  size_t ids_bytes = (size_t)ids_per_batch * sizeof(int);
  num_batches = (int)(trace_file.tellg() / ids_bytes);
  if (!trace_file || num_batches < 2) {
    fprintf(stderr, "Need at least two complete trace batches\n");
    return 1;
  }
  trace_file.seekg(0);
  device_pool::check(cudaMallocHost(&ids, num_batches * ids_bytes));
  trace_file.read((char*)ids, num_batches * ids_bytes);

  if (!trace_file || std::any_of(ids, ids + size_t(num_batches) * ids_per_batch,
                                 [](int id) { return id < 0 || id >= num_rows; })) {
    fprintf(stderr, "Unreadable trace or out-of-range row ID\n");
    cudaFreeHost(ids);
    return 1;
  }

  size_t table_bytes = (size_t)num_rows * ROW_BYTES;
  cudaHostAlloc(&host_table, table_bytes, cudaHostAllocMapped);
  cudaHostGetDevicePointer((void**)&mapped_table, host_table, 0);
  fill_synthetic(mapped_table, num_rows);

  std::mt19937 rng(0);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  weights.resize(ids_per_batch);
  for (int i = 0; i < ids_per_batch; i++) weights[i] = uniform(rng) / k;

  cudaMalloc(&device_weights, ids_per_batch * sizeof(float));
  cudaMalloc(&device_output, (size_t)num_lookups * ROW_BYTES);
  cudaMalloc(&device_ids, ids_bytes);
  cudaMemcpy(device_weights, weights.data(), ids_per_batch * sizeof(float), cudaMemcpyHostToDevice);

  printf("strategy,cache_rows,batch,ms\n");

  if (policy == "device-pool" || policy == "gpu-graph") {
    int capacity = std::max(1, int(CACHE_FRACS[0] * num_rows));
    if (policy == "device-pool") {
      run_device_pool(capacity, false, false);
      run_device_pool(capacity, true, true);
      run_device_pool(capacity, false, true);
    }
    run_device_pool(capacity, false, true, true);
  } else {
    float* device_table;
    cudaMalloc(&device_table, table_bytes);
    fill_synthetic(device_table, num_rows);
    run_batches("device", num_rows, [&](int b) {
      cudaMemcpy(device_ids, batch_ids(b), ids_bytes, cudaMemcpyHostToDevice);
      weighted_sum(device_table, device_ids, device_weights, num_lookups, k, device_output);
    });
    cudaFree(device_table);

    run_batches("zerocopy", 0, [&](int b) {
      cudaMemcpy(device_ids, batch_ids(b), ids_bytes, cudaMemcpyHostToDevice);
      weighted_sum(mapped_table, device_ids, device_weights, num_lookups, k, device_output);
    });

    float* unified_table;
    cudaMallocManaged(&unified_table, table_bytes);
    for (int row = 0; row < num_rows; row++) {
      for (int col = 0; col < VALUES_PER_ROW; col++) {
        unified_table[(size_t)row * VALUES_PER_ROW + col] = synthetic_value(row, col);
      }
    }
    run_batches("unified", 0, [&](int b) {
      cudaMemcpy(device_ids, batch_ids(b), ids_bytes, cudaMemcpyHostToDevice);
      weighted_sum(unified_table, device_ids, device_weights, num_lookups, k, device_output);
    });
    cudaFree(unified_table);

    float* staged;
    cudaMalloc(&staged, (size_t)ids_per_batch * ROW_BYTES);
    run_batches("ondemand", 0, [&](int b) {
      ondemand_fetch(staged, host_table, batch_ids(b), ids_per_batch);
      weighted_sum(staged, nullptr, device_weights, num_lookups, k, device_output);
    });
    cudaFree(staged);

    for (double f : CACHE_FRACS) {
      run_pool<BufferPool>("pool_" + policy, (int)(f * num_rows), 1);
    }
    for (double f : CACHE_FRACS) {
      run_pool<ShardedBufferPool>("sharded_" + policy, (int)(f * num_rows) / NUM_BUFFER_POOLS,
                                  NUM_BUFFER_POOLS);
    }

  }

  cudaFree(device_ids);
  cudaFree(device_output);
  cudaFree(device_weights);
  cudaFreeHost(host_table);
  cudaFreeHost(ids);
  return 0;
}
