import torch, math

class TransformerLRScheduler(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup_steps, dim, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.dim = dim
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        scale = self.dim**(-0.5)
        warmup_factor = self._step_count*self.warmup_steps**(-1.5)
        decay_factor = self._step_count**(-0.5)
        peak_factor = 0.05/(math.sqrt(self.dim))
        new_lr = min(scale*min(decay_factor, warmup_factor), peak_factor)

        return [new_lr for _ in self.base_lrs]
