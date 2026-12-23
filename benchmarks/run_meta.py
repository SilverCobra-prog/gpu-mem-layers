"""Full Meta HashingMemory inference. See benchmarks/README.md for setup."""
import gc
from pathlib import Path
import statistics
import subprocess
import sys
import torch
from torch import nn

root = Path(sys.argv[1]).resolve()
rev = "7f85280cee4a4696f5e0444d5657dc09282408ff"
if subprocess.check_output(["git","rev-parse","HEAD"], cwd=root, text=True).strip() != rev:
    raise RuntimeError("Expected facebookresearch/memory at " + rev)
sys.path.insert(0, str(root))
from lingua.product_key.memory import HashingMemory
from lingua.product_key.colwise_embedding_bag import xFormerEmbeddingBag
from lingua.product_key.xformer_embeddingbag import xformers_embedding_bag

from meta_bag import CudaBag, D

HashingMemory.EVAL_MEMORY = False  # disable optional CPU statistics copies


class SplitReference(nn.Module):
    # Untimed independent gather for tables that cannot be GPU-resident.
    def __init__(self, host, tail):
        super().__init__()
        self.host, self.tail = host, tail

    def forward(self, ids, scores):
        flat = ids.flatten()
        mask = flat < len(self.host)
        buf = scores.new_empty((flat.numel(),D))
        buf[mask] = self.host.index_select(0, flat[mask].cpu()).cuda()
        buf[~mask] = self.tail.index_select(0, flat[~mask]-len(self.host))
        local = torch.arange(flat.numel(),device="cuda").view_as(ids)
        return xformers_embedding_bag(local,buf,per_sample_weights=scores,mode="sum")


def make_layer(n):
    # Avoid constructing a full duplicate of the table in the constructor.
    with torch.device("meta"):
        layer = HashingMemory(D,D,mem_n_keys=n,mem_share_values=False)
    HashingMemory.VALUES = None
    layer.values = None
    layer.original = False  # reset only non-table parameters
    layer.to_empty(device="cuda")
    layer.reset_parameters()
    for mod in layer.modules():
        if isinstance(mod,nn.Linear) and mod.bias is not None:
            nn.init.uniform_(mod.bias,-mod.in_features**-0.5,mod.in_features**-0.5)
    return layer.eval()


def run_method(layer, name, bag, inputs, expected):
    layer.values = bag
    x = inputs[108].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            layer(x)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output = layer(x)
    # Validate changing inputs, cache turnover and repeated reads after capture.
    error = 0.
    for idx, ref in enumerate(expected):
        x.copy_(inputs[idx])
        graph.replay()
        torch.testing.assert_close(output,ref,atol=2e-6,rtol=1e-5)
        error = max(error,(output-ref).abs().max().item())
    # Use different inputs for warmup, validation and timed samples.
    for sample in inputs[108:]:
        x.copy_(sample)
        graph.replay()
    torch.cuda.synchronize()
    for trial in range(5):
        times = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                 for _ in range(20)]
        for i,(start,end) in enumerate(times):
            x.copy_(inputs[8+trial*20+i])
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = [a.elapsed_time(b) for a,b in times]
        print(f"{layer.size},{x.shape[1]},{name},{trial},{statistics.median(ms):.6f},"
              f"{sorted(ms)[18]:.6f},{error:.8g}",flush=True)
    layer.values = None


@torch.no_grad()
def run(n,tokens):
    torch.manual_seed(15418)
    layer = make_layer(n)
    split = 2**20
    host = torch.empty((split,D),dtype=torch.float32,pin_memory=True)
    cache_rows = split//10
    storage = torch.empty((n*n-split+cache_rows,D),device="cuda")
    tail = storage[cache_rows:].normal_(std=D**-0.5)
    for chunk in host.split(16384):
        chunk.copy_(torch.randn(chunk.shape,device="cuda") * D**-0.5)
    inputs = torch.randn(128,1,tokens,D,device="cuda")
    if not len(tail):
        with torch.device("meta"):
            ref = xFormerEmbeddingBag(n*n,D)
        ref.weight = nn.Parameter(host.cuda(),requires_grad=False)
    else:
        ref = SplitReference(host,tail)
    layer.values = ref
    expected = [layer(x) for x in inputs[:8]]
    if not len(tail):
        run_method(layer,"meta_gpu",ref,inputs,expected)
    layer.values = None
    del ref
    torch.cuda.empty_cache()
    for policy,name in enumerate(["direct","demand","bloom","adaptive"]):
        run_method(layer,name,CudaBag(host,tail,tokens,policy),inputs,expected)
        gc.collect()
        torch.cuda.empty_cache()
    run_method(layer,"cold_first",CudaBag(host,tail,tokens,5),inputs,expected)
    gc.collect()
    torch.cuda.empty_cache()
    # Move as many rows to the GPU as the pool could cache. Copy the
    # suffix to a new tail without ever duplicating the large GPU partition.
    storage[:cache_rows].copy_(host[-cache_rows:])
    fixed = CudaBag(host[:-cache_rows],storage,tokens,0)
    run_method(layer,"static",fixed,inputs,expected)


if __name__ == "__main__":
    torch.set_num_threads(2)
    print("rows,tokens,backend,trial,median_ms,p95_ms,max_abs_error",flush=True)
    for n in map(int,sys.argv[2:] or ["1024","2048"]):
        assert n in (1024,2048)
        for tokens in (64,256):
            run(n,tokens)
            gc.collect()
            torch.cuda.empty_cache()
