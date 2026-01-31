"""Model configuration loader and validator."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class AttentionConfig:
    """Attention mechanism configuration."""
    enabled: bool = True
    num_heads: int = 8
    head_dim: int = 64
    attention_dropout: float = 0.1
    use_relative_positions: bool = True
    max_relative_distance: int = 7


@dataclass
class BackboneConfig:
    """Convolutional backbone configuration."""
    type: str = "residual"
    num_residual_blocks: int = 10
    initial_channels: int = 64
    channel_growth: List[int] = field(default_factory=lambda: [64, 128, 256, 256])
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 3, 3, 3])
    use_batch_norm: bool = True
    activation: str = "relu"
    dropout_rate: float = 0.1


@dataclass
class HeadConfig:
    """Evaluation head configuration."""
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    output_dim: int = 1
    activation: Optional[str] = None
    temperature: float = 1.0
    use_softmax: bool = False


@dataclass
class EvaluationHeadConfig:
    """Multi-head evaluation configuration."""
    enabled: bool = True
    hidden_dim: int = 128
    output_categories: List[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    """Complete model configuration."""
    name: str = "ChessVisionNet"
    version: str = "1.0.0"
    board_size: int = 8
    num_channels: int = 12
    include_meta_features: bool = True
    meta_feature_dim: int = 8
    
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    policy_head: HeadConfig = field(default_factory=HeadConfig)
    value_head: HeadConfig = field(default_factory=HeadConfig)
    
    tactical_head: EvaluationHeadConfig = field(default_factory=EvaluationHeadConfig)
    positional_head: EvaluationHeadConfig = field(default_factory=EvaluationHeadConfig)
    endgame_head: EvaluationHeadConfig = field(default_factory=EvaluationHeadConfig)


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""
    epochs: int = 100
    batch_size: int = 256
    gradient_accumulation_steps: int = 4
    mixed_precision: bool = True
    
    # Optimizer
    optimizer_type: str = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    
    # Scheduler
    scheduler_type: str = "cosine_warmup"
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # Loss weights
    policy_weight: float = 1.0
    value_weight: float = 0.5
    tactical_weight: float = 0.3
    positional_weight: float = 0.2
    endgame_weight: float = 0.1
    label_smoothing: float = 0.1
    
    # Regularization
    gradient_clip_norm: float = 1.0
    
    # Early stopping
    early_stopping_patience: int = 15


def load_model_config(config_path: Optional[Path] = None) -> ModelConfig:
    """Load model configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "model.yaml"
    
    if not config_path.exists():
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return ModelConfig()
    
    with open(config_path, 'r') as f:
        raw_config = yaml.safe_load(f)
    
    return _parse_model_config(raw_config)


def load_training_config(config_path: Optional[Path] = None) -> TrainingConfig:
    """Load training configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "training.yaml"
    
    if not config_path.exists():
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return TrainingConfig()
    
    with open(config_path, 'r') as f:
        raw_config = yaml.safe_load(f)
    
    return _parse_training_config(raw_config)


def _parse_model_config(raw: Dict[str, Any]) -> ModelConfig:
    """Parse raw YAML config into ModelConfig dataclass."""
    model = raw.get('model', {})
    input_cfg = model.get('input', {})
    
    backbone = BackboneConfig(**model.get('backbone', {}))
    attention = AttentionConfig(**model.get('attention', {}))
    
    policy_cfg = model.get('policy_head', {})
    policy_head = HeadConfig(
        hidden_dims=policy_cfg.get('hidden_dims', [512, 256]),
        output_dim=policy_cfg.get('output_dim', 4096),
        temperature=policy_cfg.get('temperature', 1.0),
        use_softmax=policy_cfg.get('use_softmax', True)
    )
    
    value_cfg = model.get('value_head', {})
    value_head = HeadConfig(
        hidden_dims=value_cfg.get('hidden_dims', [256, 128]),
        output_dim=value_cfg.get('output_dim', 1),
        activation=value_cfg.get('activation', 'tanh')
    )
    
    eval_heads = model.get('evaluation_heads', {})
    
    return ModelConfig(
        name=model.get('name', 'ChessVisionNet'),
        version=model.get('version', '1.0.0'),
        board_size=input_cfg.get('board_size', 8),
        num_channels=input_cfg.get('num_channels', 12),
        include_meta_features=input_cfg.get('include_meta_features', True),
        meta_feature_dim=input_cfg.get('meta_feature_dim', 8),
        backbone=backbone,
        attention=attention,
        policy_head=policy_head,
        value_head=value_head,
        tactical_head=EvaluationHeadConfig(**eval_heads.get('tactical', {})),
        positional_head=EvaluationHeadConfig(**eval_heads.get('positional', {})),
        endgame_head=EvaluationHeadConfig(**eval_heads.get('endgame', {}))
    )


def _parse_training_config(raw: Dict[str, Any]) -> TrainingConfig:
    """Parse raw YAML config into TrainingConfig dataclass."""
    training = raw.get('training', {})
    optimizer = training.get('optimizer', {})
    scheduler = training.get('scheduler', {})
    loss = training.get('loss', {})
    reg = training.get('regularization', {})
    early = training.get('early_stopping', {})
    
    return TrainingConfig(
        epochs=training.get('epochs', 100),
        batch_size=training.get('batch_size', 256),
        gradient_accumulation_steps=training.get('gradient_accumulation_steps', 4),
        mixed_precision=training.get('mixed_precision', True),
        optimizer_type=optimizer.get('type', 'adamw'),
        learning_rate=optimizer.get('learning_rate', 0.001),
        weight_decay=optimizer.get('weight_decay', 0.01),
        betas=tuple(optimizer.get('betas', [0.9, 0.999])),
        scheduler_type=scheduler.get('type', 'cosine_warmup'),
        warmup_epochs=scheduler.get('warmup_epochs', 5),
        min_lr=scheduler.get('min_lr', 1e-6),
        policy_weight=loss.get('policy_weight', 1.0),
        value_weight=loss.get('value_weight', 0.5),
        tactical_weight=loss.get('tactical_weight', 0.3),
        positional_weight=loss.get('positional_weight', 0.2),
        endgame_weight=loss.get('endgame_weight', 0.1),
        label_smoothing=loss.get('label_smoothing', 0.1),
        gradient_clip_norm=reg.get('gradient_clip_norm', 1.0),
        early_stopping_patience=early.get('patience', 15)
    )
