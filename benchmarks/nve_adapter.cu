// Fixed shape for NVIDIA's single_gpu_bench.py. One handle per layer.
// The benchmark consumes each output before the next call reuses it.
#include "buffer_pool/device_pool.cuh"
#include <cub/cub.cuh>
#include <array>
#include <memory>
using device_pool::allocate;
using device_pool::check;
constexpr int Rows = 1 << 21, Count = 256*1024, Width = 128;
constexpr int Capacity = Rows/10/8*8;
constexpr size_t ROW_BYTES = sizeof(float)*Width;
#include "pkm_nve.cuh"

__global__ void narrow(const int64_t* keys, int* ids) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < Count) ids[i] = static_cast<int>(keys[i]);
}

struct Layer {
  int* ids;
  int64_t* input = nullptr;
  float *mapped, *out;
  std::unique_ptr<device_pool::Pool> pool;
  std::unique_ptr<NvidiaCache> nve;
  cudaGraphExec_t graph = nullptr;
  cudaEvent_t ready, done;

  Layer(float* host, int mode) {
    check(cudaHostGetDevicePointer(&mapped,host,0));
    check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    allocate(ids,Count);
    if (mode == 2) {
      nve.reset(new NvidiaCache(true,ids,mapped));
      out = nve->rows();
    } else {
      pool.reset(new device_pool::Pool(Rows,Capacity,Count,Width,mapped,mode == 1));
      allocate(out,Count*Width);
      allocate(input,Count);
      auto s = cudaStreamPerThread;
      check(cudaStreamSynchronize(s));
      cudaGraph_t capture;
      check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
      narrow<<<Count/256,256,0,s>>>(input,ids);
      float** rows = pool->lookup(ids);
      device_pool::materialize<<<Count,Width,0,s>>>(rows,Width,out);
      pool->commit(ids);
      check(cudaStreamEndCapture(s,&capture));
      check(cudaGraphInstantiate(&graph,capture,nullptr,nullptr,0));
      check(cudaGraphDestroy(capture));
    }
    check(cudaDeviceSynchronize());
  }
  ~Layer() {
    check(cudaDeviceSynchronize());
    if (graph) {
      check(cudaGraphExecDestroy(graph));
      check(cudaFree(input));
      check(cudaFree(out));
    }
    check(cudaFree(ids));
    check(cudaEventDestroy(ready));
    check(cudaEventDestroy(done));
  }
};

extern "C" Layer* create_layer(float* host, int mode) { return new Layer(host,mode); }
extern "C" void destroy_layer(Layer* layer) { delete layer; }
extern "C" float* run_layer(Layer* layer, const int64_t* keys, cudaStream_t caller) {
  auto s = cudaStreamPerThread;
  check(cudaEventRecord(layer->ready,caller));
  check(cudaStreamWaitEvent(s,layer->ready,0));
  if (layer->graph) {
    check(cudaMemcpyAsync(layer->input,keys,Count*sizeof(int64_t),cudaMemcpyDeviceToDevice,s));
    check(cudaGraphLaunch(layer->graph,s));
  } else {
    narrow<<<Count/256,256,0,s>>>(keys,layer->ids);
    layer->nve->fetch(layer->ids,layer->mapped);
    layer->nve->commit(layer->ids);
  }
  check(cudaEventRecord(layer->done,s));
  check(cudaStreamWaitEvent(caller,layer->done,0));
  return layer->out;
}
