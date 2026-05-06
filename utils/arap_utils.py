"""Weight schedulers used alongside the control-node ARAP loss.

The actual ARAP computation lives in utils/control_node.py — it runs on the
sparse control-node set (SC-GS style), which makes SVD and KNN tractable.
"""


def get_reg_weight_scale(iteration, decay_start, decay_end, decay_ratio):
    """Linear weight decay from 1.0 to decay_ratio between decay_start and decay_end."""
    if iteration < decay_start:
        return 1.0
    if iteration >= decay_end:
        return decay_ratio
    progress = (iteration - decay_start) / (decay_end - decay_start)
    return 1.0 - progress * (1.0 - decay_ratio)


def get_arap_warmup_scale(iteration, start_iter, warmup_iters):
    """Linear warm-up from 0.0 to 1.0 over warmup_iters after start_iter."""
    if iteration < start_iter:
        return 0.0
    if warmup_iters <= 0:
        return 1.0
    progress = (iteration - start_iter) / warmup_iters
    return min(1.0, max(0.0, progress))
