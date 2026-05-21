# GridWorld Reinforcement Learning - Direct Utility Estimation (DUE)

This project implements Reinforcement Learning agents to solve a GridWorld environment using **Direct Utility Estimation (DUE)**, as described in *Artificial Intelligence: A Modern Approach* (Norvig & Russell).

## Features
- **Tabular Agent**: Learns state utilities by averaging observed returns in a memory table.
- **Linear Agent**: Approximates utilities using a linear function ($U(s) = w \cdot s + b$) with gradient descent.
- **GridWorld Environment**: Customizable grids (4x3, 10x10) with obstacles and terminal states.
- **Visualization**: Generates learning curves (episode lengths) and utility heatmaps using Matplotlib and Seaborn.

## Prerequisites
- Python 3.x
- Required libraries: `numpy`, `matplotlib`, `seaborn`

You can install dependencies via pip:
```bash
pip install numpy matplotlib seaborn
```

## How to Run

### 1. Comparison Mode (Default)
Runs both Tabular and Linear agents on multiple scenarios (4x3 and 10x10) and displays comparative graphs.
```bash
python main.py
```

### 2. Tabular Mode
Runs only the Tabular agent on the default configuration.
```bash
python main.py tabular
```

### 3. Linear Mode
Runs only the Linear Agent on the default configuration.
```bash
python main.py linear
```

### 4. Manual Mode
Allows you to control the agent manually using keyboard inputs to test the environment.
```bash
python main.py manual
```

## Project Structure
- `main.py`: Entry point for simulations and configurations.
- `agent.py`: Implementation of `TabAgent` and `LinearAgent`.
- `world.py`: GridWorld environment logic.
- `state.py`: Simple state representation (x, y).
- `stats_2.py`: Utilities for plotting heatmaps and performance metrics.
