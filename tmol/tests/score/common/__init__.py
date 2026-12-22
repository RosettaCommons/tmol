import gc

import torch


def cuda_score_peaks(scorer, tracked):
    """Warm both inputs and compare peak allocation under the caller's grad mode."""
    device = tracked.device

    def measure(coords):
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        result = scorer(coords)
        torch.cuda.synchronize(device)
        return result, torch.cuda.max_memory_allocated(device) - before

    detached = tracked.detach()
    scorer(detached)
    scorer(tracked)
    # Cyclic garbage can release CUDA tensors between the baseline and peak.
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        return measure(detached), measure(tracked)
    finally:
        if enabled:
            gc.enable()
