"""Replay learned Sakana layer-2 row IDs. No evaluation access trains static placement."""
from pathlib import Path
import statistics
import numpy as np
import torch
from meta_bag import CudaBag, D, lib, P

lib.reset_bag.argtypes, lib.reset_bag.restype = [P,P], None
lib.log_misses.argtypes, lib.log_misses.restype = [P,P], None
ROWS = 512**2
CAP = ROWS//10
ROOT = Path(__file__).resolve().parents[1]


def placement(prefix, distinct):
    counts = np.zeros(ROWS,dtype=np.int64)
    for ids in prefix:
        rows = np.unique(ids) if distinct else ids.ravel()
        counts += np.bincount(rows,minlength=ROWS)
    return torch.from_numpy(np.argsort(-counts,kind="stable")[:CAP].astype(np.int32)).cuda()


def replay(host, keys, scores, refs, policy, seed):
    train = len(keys)//4
    tokens = keys.shape[1]
    bag = CudaBag(host,torch.empty(0,device="cuda"),tokens,policy)
    flags = torch.empty_like(keys[train:],dtype=torch.uint8)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    def reset():
        lib.reset_bag(bag.handle,seed.data_ptr() if seed is not None else None)

    def capture(start,end):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for i in range(start,end):
                bag(keys[i],scores[i])
        return graph

    warm = capture(0,train)
    test = capture(train,len(keys))
    reset()
    warm.replay()
    for j,i in enumerate(range(train,len(keys))):
        lib.log_misses(bag.handle,flags[j].data_ptr())
        out = bag(keys[i],scores[i])
        torch.testing.assert_close(out,refs[j],rtol=1e-5,atol=2e-6)
    lib.log_misses(bag.handle,None)
    reads = flags.sum().item()
    times = []
    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for trial in range(6):
        reset()
        warm.replay()
        start.record()
        test.replay()
        end.record()
        end.synchronize()
        if trial:
            times.append(start.elapsed_time(end)/(len(keys)-train))
    return reads,times


@torch.no_grad()
def main():
    torch.manual_seed(15418)
    values = torch.randn(ROWS,D,device="cuda")/D**0.5
    host = values.cpu().pin_memory()
    # Shared random weights for reduction only. IDs come from the trained router.
    weights = torch.randn(5120,4,32,device="cuda").softmax(-1)
    print("dataset,tokens,method,host_reads,median_ms,t0,t1,t2,t3,t4",flush=True)
    for dataset in ["wikitext","banking77","squad"]:
        data = np.fromfile(ROOT/f"traces/sakana-{dataset}/trace.bin",dtype="<i4")
        assert data.size == 5120*128 and data.min() >= 0 and data.max() < ROWS
        for tokens in [64,256]:
            batches = data.reshape(-1,tokens,128)
            prefix = batches[:len(batches)//4]
            keys = torch.from_numpy(batches).long().cuda()
            scores = weights.view_as(keys)
            refs = [torch.nn.functional.embedding_bag(keys[i],values,mode="sum",
                     per_sample_weights=scores[i]) for i in range(len(prefix),len(keys))]
            for name,mode,seed in [
                ("static_requests",4,placement(prefix,False)),
                ("static_batches",4,placement(prefix,True)),
                ("fifo",1,None),("bloom",2,None),("adaptive",3,None),("cold_first",5,None)]:
                reads,times = replay(host,keys,scores,refs,mode,seed)
                print(f"{dataset},{tokens},{name},{reads},{statistics.median(times):.6f},"+
                      ",".join(f"{t:.6f}" for t in times),flush=True)


if __name__ == "__main__":
    main()
