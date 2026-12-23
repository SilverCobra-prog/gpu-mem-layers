#pragma once

#include <cuda_runtime.h>

#define NUM_THREADS 256
#define VALUES_PER_ROW 256
#define ROW_BYTES (VALUES_PER_ROW * sizeof(float))

__host__ __device__ inline float synthetic_value(int row, int col) {
  unsigned int h = (unsigned int)row * 2654435761u + (unsigned int)col * 40503u;
  return (float)(h & 1023u) / 1024.0f - 0.5f;
}

void fill_synthetic(float* table, size_t num_rows);

void weighted_sum(const float* rows, const int* ids, const float* weights, int num_lookups,
                  int k, float* output, float** rowPtrs = nullptr, cudaStream_t stream = nullptr);

void ondemand_fetch(float* staged, const float* table, const int* ids, int count);
