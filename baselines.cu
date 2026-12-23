#include "baselines.h"

__global__ void kernel_fill_synthetic(float* table, size_t num_values) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= num_values) return;

  table[i] = synthetic_value(i / VALUES_PER_ROW, i % VALUES_PER_ROW);
}

void fill_synthetic(float* table, size_t num_rows) {
  size_t num_values = num_rows * VALUES_PER_ROW;
  kernel_fill_synthetic<<<(num_values + NUM_THREADS - 1) / NUM_THREADS, NUM_THREADS>>>(
      table, num_values);
}

__global__ void kernel_weighted_sum(const float* rows, const int* ids, const float* weights,
                                    int k, float* output, float** rowPtrs = nullptr) {
  __shared__ int row_ids[VALUES_PER_ROW];
  __shared__ float row_weights[VALUES_PER_ROW];

  int col = threadIdx.x;
  if (col < k) {
    int i = blockIdx.x * k + col;
    row_ids[col] = ids ? ids[i] : i;
    row_weights[col] = weights[i];
  }
  __syncthreads();

  float sum = 0.f;
  for (int j = 0; j < k; j++) {
    int row = row_ids[j];
    if(rowPtrs != nullptr) {
      sum += row_weights[j] * rowPtrs[row][col];
    } else {
      sum += row_weights[j] * rows[(size_t)row_ids[j] * VALUES_PER_ROW + col];
    }
  } 
  output[(size_t)blockIdx.x * VALUES_PER_ROW + col] = sum;
}

void weighted_sum(const float* rows, const int* ids, const float* weights, int num_lookups,
                  int k, float* output, float** rowPtrs, cudaStream_t stream) {
  kernel_weighted_sum<<<num_lookups, VALUES_PER_ROW, 0, stream>>>(rows, ids, weights, k, output, rowPtrs);
}

void ondemand_fetch(float* staged, const float* table, const int* ids, int count) {
  for (int i = 0; i < count; i++) {
    cudaMemcpyAsync(staged + (size_t)i * VALUES_PER_ROW, table + (size_t)ids[i] * VALUES_PER_ROW,
                    ROW_BYTES, cudaMemcpyHostToDevice);
  }
}
