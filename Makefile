EXECUTABLE := bp_bench
LDFLAGS=-L/usr/local/cuda-11.7/lib64/ -lcudart
CU_FILES   := bp_bench.cu baselines.cu buffer_pool/buffer_pool.cu \
            buffer_pool/sharded_buffer_pool.cu buffer_pool/lru_cache.cu \
            buffer_pool/lfu_cache.cu
CU_DEPS    :=
CC_FILES   := buffer_pool/device_pool.cuh baselines.h pkm/CycleTimer.h buffer_pool/buffer_pool.h \
           buffer_pool/sharded_buffer_pool.h buffer_pool/lru_cache.h \
           buffer_pool/lfu_cache.h

LOGS	   := logs

all: $(EXECUTABLE)

###########################################################

ARCH=$(shell uname | sed -e 's/-.*//g')
OBJDIR=objs
CXX=g++-11 -m64
CXXFLAGS=-O3 -Wall -g
HOSTNAME=$(shell hostname)

LIBS       :=
FRAMEWORKS :=

NVCCFLAGS=-O3 -std=c++17 -arch=sm_75 -ccbin /usr/bin/g++-11 -Xcompiler=-pthread
LIBS += GL glut cudart

LDLIBS  := $(addprefix -l, $(LIBS))
LDFRAMEWORKS := $(addprefix -framework , $(FRAMEWORKS))

NVCC=nvcc


.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *~ $(EXECUTABLE) bp_bench_cpu_table pkm_prefetch pkm_prefetch_nve benchmarks/nve_adapter.so benchmarks/meta_adapter.so $(LOGS) *.ppm

export: $(EXFILES)
	cp -p $(EXFILES) $(STARTER)


$(EXECUTABLE): $(CU_FILES) $(CU_DEPS) $(CC_FILES)
		TMPDIR="$(CURDIR)" $(NVCC) $(NVCCFLAGS) $(CU_FILES) -o $@


bp_bench_cpu_table: $(CU_FILES) $(CU_DEPS) $(CC_FILES)
		TMPDIR="$(CURDIR)" $(NVCC) $(NVCCFLAGS) -DBPM_CPU_PAGE_TABLE $(CU_FILES) -o $@




$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@

pkm_prefetch: pkm_prefetch.cu baselines.cu baselines.h buffer_pool/device_pool.cuh
	$(NVCC) $(NVCCFLAGS) pkm_prefetch.cu baselines.cu -o $@

# NVE_ROOT points to NVIDIA/nv-embedding-cache at ef86d1e7f80215bd13ce4ab810818e36554b01fa
pkm_prefetch_nve: pkm_prefetch.cu pkm_nve.cuh baselines.cu baselines.h buffer_pool/device_pool.cuh
	$(NVCC) $(NVCCFLAGS) --expt-relaxed-constexpr -DPKM_NVE -DNVE_CACHE_LINE_SIZE=64 -I$(NVE_ROOT) -I$(NVE_ROOT)/include -I$(NVE_ROOT)/include/ecache -I$(NVE_ROOT)/third_party/json/single_include \
		pkm_prefetch.cu baselines.cu $(NVE_ROOT)/src/common.cpp $(NVE_ROOT)/src/default_allocator.cpp -lcuda -o $@

benchmarks/nve_adapter.so: benchmarks/nve_adapter.cu pkm_nve.cuh buffer_pool/device_pool.cuh
	$(NVCC) $(NVCCFLAGS) -shared -Xcompiler=-fPIC --expt-relaxed-constexpr -DNVE_CACHE_LINE_SIZE=64 \
		-I. -I$(NVE_ROOT) -I$(NVE_ROOT)/include -I$(NVE_ROOT)/include/ecache -I$(NVE_ROOT)/third_party/json/single_include \
		$< $(NVE_ROOT)/src/common.cpp $(NVE_ROOT)/src/default_allocator.cpp -lcuda -o $@

benchmarks/meta_adapter.so: benchmarks/meta_adapter.cu buffer_pool/device_pool.cuh
	$(NVCC) $(NVCCFLAGS) -shared -Xcompiler=-fPIC -I. $< -o $@
