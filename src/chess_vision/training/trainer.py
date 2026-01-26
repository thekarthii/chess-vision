"""Main trainer class for chess vision model."""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..model import ChessVisionNet
from ..config import Config
from .scheduler import WarmupCosineScheduler

logger = logging.getLogger(__name__)


class ChessTrainer:
    """Trainer for chess vision neural network.
    
    Handles training loop, validation, checkpointing,
    and metric tracking.
    """
    
    def __init__(
        self,
        model: ChessVisionNet,
        config: Config,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None
    ):
        """Initialize trainer.
        
        Args:
            model: Chess vision model to train
            config: Training configuration
            train_loader: Training data loader
            val_loader: Optional validation data loader
            device: Device to train on
        """
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        total_steps = len(train_loader) * config.training.epochs
        warmup_steps = int(total_steps * config.training.warmup_ratio)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=config.training.min_lr
        )
        
        # Loss functions
        self.move_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.history: Dict[str, list] = {
            'train_loss': [],
            'val_loss': [],
            'move_accuracy': [],
            'learning_rate': []
        }
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with weight decay."""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'norm' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {'params': decay_params, 'weight_decay': self.config.training.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        
        return torch.optim.AdamW(
            param_groups,
            lr=self.config.training.learning_rate,
            betas=(0.9, 0.999)
        )
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        total_move_loss = 0.0
        total_value_loss = 0.0
        correct_moves = 0
        total_samples = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}",
            leave=False
        )
        
        for batch in progress_bar:
            board_tensor = batch['board'].to(self.device)
            target_move = batch['move'].to(self.device)
            target_value = batch.get('value')
            if target_value is not None:
                target_value = target_value.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(board_tensor)
            
            # Calculate move loss
            move_logits = outputs['move_logits']
            move_loss = self.move_criterion(move_logits, target_move)
            
            # Calculate value loss if available
            if target_value is not None and 'value' in outputs:
                value_loss = self.value_criterion(
                    outputs['value'].squeeze(), target_value
                )
                loss = move_loss + 0.5 * value_loss
                total_value_loss += value_loss.item()
            else:
                loss = move_loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.training.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip
                )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Track metrics
            total_loss += loss.item()
            total_move_loss += move_loss.item()
            
            # Calculate accuracy
            predictions = move_logits.argmax(dim=-1)
            correct_moves += (predictions == target_move).sum().item()
            total_samples += target_move.size(0)
            
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{correct_moves / total_samples:.3f}"
            })
        
        num_batches = len(self.train_loader)
        metrics = {
            'loss': total_loss / num_batches,
            'move_loss': total_move_loss / num_batches,
            'value_loss': total_value_loss / num_batches if total_value_loss > 0 else 0,
            'accuracy': correct_moves / total_samples,
            'learning_rate': self.scheduler.get_last_lr()[0]
        }
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation.
        
        Returns:
            Dictionary of validation metrics
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        correct_moves = 0
        total_samples = 0
        
        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            board_tensor = batch['board'].to(self.device)
            target_move = batch['move'].to(self.device)
            
            outputs = self.model(board_tensor)
            move_logits = outputs['move_logits']
            
            loss = self.move_criterion(move_logits, target_move)
            total_loss += loss.item()
            
            predictions = move_logits.argmax(dim=-1)
            correct_moves += (predictions == target_move).sum().item()
            total_samples += target_move.size(0)
        
        metrics = {
            'val_loss': total_loss / len(self.val_loader),
            'val_accuracy': correct_moves / total_samples
        }
        
        return metrics
    
    def train(
        self,
        epochs: Optional[int] = None,
        checkpoint_dir: Optional[Path] = None
    ) -> Dict[str, list]:
        """Run full training loop.
        
        Args:
            epochs: Number of epochs (uses config if None)
            checkpoint_dir: Directory for saving checkpoints
            
        Returns:
            Training history
        """
        epochs = epochs or self.config.training.epochs
        
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting training for {epochs} epochs on {self.device}")
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['move_accuracy'].append(train_metrics['accuracy'])
            self.history['learning_rate'].append(train_metrics['learning_rate'])
            
            # Validate
            val_metrics = self.validate()
            if 'val_loss' in val_metrics:
                self.history['val_loss'].append(val_metrics['val_loss'])
            
            # Log progress
            log_msg = (
                f"Epoch {epoch + 1}/{epochs} - "
                f"Loss: {train_metrics['loss']:.4f} - "
                f"Acc: {train_metrics['accuracy']:.4f}"
            )
            if val_metrics:
                log_msg += f" - Val Loss: {val_metrics['val_loss']:.4f}"
            logger.info(log_msg)
            
            # Save checkpoint
            if checkpoint_dir:
                self._save_checkpoint(
                    checkpoint_dir,
                    is_best=val_metrics.get('val_loss', float('inf')) < self.best_val_loss
                )
                if 'val_loss' in val_metrics:
                    self.best_val_loss = min(self.best_val_loss, val_metrics['val_loss'])
        
        return self.history
    
    def _save_checkpoint(self, checkpoint_dir: Path, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }
        
        # Save latest
        latest_path = checkpoint_dir / 'checkpoint_latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = checkpoint_dir / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            logger.info(f"Saved new best model with val_loss: {self.best_val_loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path: Path):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
