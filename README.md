# Chess Vision

A neural network chess engine that generates real-time move-prediction heatmaps and strategic attention visualizations using PyTorch. Provides interpretable AI chess analysis by visualizing the neural network's decision-making process.

## Features

- **Move Prediction**: CNN trained on grandmaster games with confidence scores
- **Heatmap Generation**: Real-time visualization of piece influence and attack vectors
- **Attention Visualization**: See which squares the model focuses on during analysis
- **Multi-head Evaluation**: Simultaneous tactical, positional, and endgame analysis
- **Interactive Explorer**: Layer-by-layer neural network activation exploration
- **Opening Book**: Deviation analysis from theoretical lines

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/chess-vision.git
cd chess-vision

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Usage

### Analyze a position

```python
from chess_vision import ChessVisionEngine
from chess_vision.visualization import HeatmapGenerator

# Initialize engine
engine = ChessVisionEngine()

# Analyze a FEN position
fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
analysis = engine.analyze(fen)

# Get move predictions with confidence
for move, confidence in analysis.top_moves(k=5):
    print(f"{move}: {confidence:.2%}")

# Generate heatmap
heatmap = HeatmapGenerator()
heatmap.render_influence_map(analysis, save_path="heatmap.png")
```

### Interactive visualization

```bash
python -m chess_vision.interactive --fen "starting_position"
```

### Train on custom dataset

```bash
python -m chess_vision.train --data path/to/pgn_files --epochs 100
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

## License

MIT License
