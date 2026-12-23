"""CUDA value bag shared by Meta inference and learned trace replay."""
import ctypes as ct
from pathlib import Path
import torch
from torch import nn

lib = ct.CDLL(str(Path(__file__).with_name("meta_adapter.so").resolve()))
P, I = ct.c_void_p, ct.c_int
lib.new_bag.argtypes, lib.new_bag.restype = [P,I,P,I,I], P
lib.run_bag.argtypes, lib.run_bag.restype = [P]*5, None
lib.free_bag.argtypes, lib.free_bag.restype = [P], None
D = 1024



class CudaBag(nn.Module):
    def __init__(self, host, tail, tokens, policy):
        super().__init__()
        self.host, self.tail = host, tail
        self.tokens = tokens
        self.handle = lib.new_bag(host.data_ptr(), len(host), tail.data_ptr(), tokens, policy)

    def forward(self, ids, scores):
        assert ids.shape == scores.shape == (self.tokens,128)
        assert ids.dtype == torch.long and scores.dtype == torch.float32
        assert ids.is_contiguous() and scores.is_contiguous()
        out = scores.new_empty((self.tokens,D))
        lib.run_bag(self.handle,ids.data_ptr(),scores.data_ptr(),out.data_ptr(),
                    torch.cuda.current_stream().cuda_stream)
        return out

    def __del__(self):
        if getattr(self,"handle",None):
            lib.free_bag(self.handle)
