"""Learning rate schedulers for training."""

import math
from typing import Optional

import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineScheduler(_LRScheduler):
    """Cosine annealing scheduler with linear warmup.
    
    Gradually increases learning rate during warmup phase,
    then follows cosine decay to minimum learning rate.
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-7,
        last_epoch: int = -1
    ):
        """Initialize scheduler.
        
        Args:
            optimizer: PyTorch optimizer
            warmup_steps: Number of warmup steps
            total_steps: Total training steps
            min_lr: Minimum learning rate after decay
            last_epoch: Last epoch number for resuming
        """
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """Calculate learning rate for current step."""
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            warmup_factor = self.last_epoch / max(1, self.warmup_steps)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        
        # Cosine decay
        progress = (self.last_epoch - self.warmup_steps) / max(
            1, self.total_steps - self.warmup_steps
        )
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        
        return [
            self.min_lr + (base_lr - self.min_lr) * cosine_factor
            for base_lr in self.base_lrs
        ]


class StepDecayScheduler(_LRScheduler):
    """Step decay scheduler with optional warmup."""
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        step_size: int,
        gamma: float = 0.1,
        warmup_steps: int = 0,
        last_epoch: int = -1
    ):
        """Initialize scheduler.
        
        Args:
            optimizer: PyTorch optimizer
            step_size: Steps between decay
            gamma: Decay factor
            warmup_steps: Number of warmup steps
            last_epoch: Last epoch for resuming
        """
        self.step_size = step_size
        self.gamma = gamma
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """Calculate learning rate for current step."""
        if self.last_epoch < self.warmup_steps:
            warmup_factor = self.last_epoch / max(1, self.warmup_steps)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        
        effective_epoch = self.last_epoch - self.warmup_steps
        decay_factor = self.gamma ** (effective_epoch // self.step_size)
        
        return [base_lr * decay_factor for base_lr in self.base_lrs]
