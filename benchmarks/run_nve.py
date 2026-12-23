"""Run the pinned NVIDIA single_gpu_bench.py with extra embedding backends.

Usage: python benchmarks/run_nve.py /path/to/nv-embedding-cache
Build benchmarks/nve_adapter.so first. Requires torch, scipy, psutil and nvtx.
"""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import types

import torch

ROOT = Path(sys.argv[1]).resolve()
REV = "ef86d1e7f80215bd13ce4ab810818e36554b01fa"
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != REV:
    raise RuntimeError(f"Use NVIDIA/nv-embedding-cache at {REV}")

ROWS, DIM, COUNT = 2**21, 128, 256 * 1024
lib = ct.CDLL(str(Path(__file__).with_name("nve_adapter.so").resolve()))
ptr = ct.c_void_p
lib.create_layer.argtypes, lib.create_layer.restype = [ptr, ct.c_int], ptr
lib.run_layer.argtypes, lib.run_layer.restype = [ptr, ptr, ptr], ptr
lib.destroy_layer.argtypes, lib.destroy_layer.restype = [ptr], None


class Layer:
    def __init__(self, mode):
        self.host = torch.empty((ROWS, DIM), pin_memory=True).normal_()
        self.handle = lib.create_layer(self.host.data_ptr(), mode)
        self.output = None

    def __call__(self, keys):
        assert keys.is_cuda and keys.dtype == torch.int64 and keys.is_contiguous() and keys.numel() == COUNT
        stream = torch.cuda.current_stream().cuda_stream
        address = lib.run_layer(self.handle, keys.data_ptr(), stream)
        if self.output is None:
            # Non-owning view. The upstream loop consumes one result at a time.
            view = types.SimpleNamespace(__cuda_array_interface__={
                "shape": (COUNT, DIM), "typestr": "<f4", "version": 2,
                "data": (address, False), "strides": None})
            self.output = torch.as_tensor(view, device="cuda")
            assert self.output.data_ptr() == address
        return self.output

    def __del__(self):
        if getattr(self, "handle", None):
            self.output = None
            lib.destroy_layer(self.handle)


def load_source(name, path):
    # Only the unused pynve Python modes require these imports. The adapter
    # links NVIDIA's C++ headers directly. Leave loop, keys and timing intact.
    code = "".join(line for line in path.read_text().splitlines(True)
                   if not line.startswith("import pynve."))
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


@torch.no_grad()
def validate(mode):
    layer = Layer(mode)
    reference = layer.host.cuda()
    for _ in range(3):
        keys = torch.randint(ROWS, (COUNT,), device="cuda")
        keys[::4] = 17
        if not torch.equal(layer(keys), reference[keys]):
            raise RuntimeError(f"Embedding mismatch in mode {mode}")
    print("verified", mode, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "benchmarks"))
    load_source("pytorch_samples_common", ROOT / "samples/pytorch/pytorch_samples_common.py")
    bench = load_source("nve_bench", ROOT / "benchmarks/single_gpu_bench.py")
    factory = bench.get_torch_model
    modes = ["demand", "bloom", "nve_sort", "torch", "torch_cpu"]
    for mode in range(3):
        validate(mode)
    for trial in range(3):
        for i in range(len(modes)):
            mode = (i + 2 * trial) % len(modes)
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend="nccl")
            def create(*args):
                model = Layer(mode) if mode < 3 else factory(*args)
                torch.manual_seed(15418 + trial)
                return model

            bench.get_torch_model = create
            sys.argv = [bench.__file__, "--mode", "torch_cpu" if mode == 4 else "torch",
                        "--num_table_rows", str(ROWS), "--embedding_dim", str(DIM),
                        "--batch", "256", "--hotness", "1024", "--load_factor", "0.1",
                        "--alpha", "1.05", "--num_warmup_steps", "100", "--num_steps", "100"]
            print("RUN", trial, modes[mode], flush=True)
            with torch.no_grad():
                bench.main()
