# LLM WikiRace 🏃‍♂️

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A comprehensive framework for evaluating the planning and reasoning capabilities of Large Language Models (LLMs) using the Wikipedia Race game.

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Codebase Overview](#codebase-overview)
- [Features](#features)
- [Configuration](#configuration)
- [License](#license)

## 🚀 Installation

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (for local inference)
- OpenAI API key (for cloud inference)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/LLM-wikirace.git
   cd LLM-wikirace
   ```

2. **Install dependencies**

    Code managed with `uv`, installation instructions found [here](https://docs.astral.sh/uv/getting-started/installation/). 

   ```bash
   uv sync
   source .venv/bin/activate
   ```

3. **Download and setup data**
   ```bash
   # Download Wikipedia graph data
   # Place 'wiki_graph_sparse_filtered.npz' and 'id_to_title_filtered.json.gz' in 'data/wikidata/'
   ```

4. **Configure API keys**
   ```bash
   # For OpenAI models
   echo "your-openai-api-key" > openai_key.txt
   ```
   Place other keys in the `.env` file.

## 🎯 Quick Start

### LLM Play (OpenAI)
```bash
python3 main_LLM.py --model gpt-4o-mini --num_games 10
```

### Local LLM (vLLM)
```bash
python3 main_LLM.py --local_inference --model_name meta-llama/Llama-3.1-8B-Instruct
```
n.b. The `--local_inference` flag determines if the code expects a local model or not.

### Run on a specific set of start and end nodes
1. **Setup a csv file with two columns detailing start and end node id**

Example of a csv file providing start and end nodes, note `0,1` are the header names

```bash
0,1
14630861,1932771
2778063,25207533
11505187,78507388
22184390,10073
```

2. **Run `main_LLM.py` with the data_path argument**
```bash
python main_LLM.py --model gpt-4o-mini --data_path ./data/path_length_datasets/easy_dataset_20251013.csv
```


### Logging Format

The logger saves as much information about each run as possible to a `.jsonl` file specific to the run. This file is structured as follows:

1. **First Line**: Contains the high-level game information
2. **Last Line**: Contains the completion status i.e. did the LLM complete or fail to complete the game.
3. **Everything Else**: Details of each step taken by the model, including inference statistics, available options, raw LLM output and more ...

## ✨ Features

### 🎮 Game Features
- **Wikipedia Race Simulation**: Navigate from one Wikipedia page to another
- **Multiple Difficulty Levels**: Configurable path lengths and complexity
- **Real-time Performance Tracking**: Detailed timing and token usage analytics

### 🤖 LLM Integration
- **Multiple Inference Engines**: Local (vLLM) and cloud (OpenAI) support
- **Batch Processing**: Efficient batch inference for multiple games
- **Async/Sync Comparison**: Built-in performance benchmarking
- **Token Usage Analytics**: Detailed cost and efficiency tracking

### 📊 Analytics & Logging
- **Comprehensive Logging**: JSON/JSONL output with full game traces
- **Performance Metrics**: Inference time, token usage, success rates
- **Comparative Analysis**: Async vs sync performance comparison
- **Reproducible Results**: Seed-based deterministic execution

## ⚙️ Configuration

### Environment Variables
```bash
export CUDA_VISIBLE_DEVICES=0,1  # GPU selection
export OPENAI_API_KEY="your-key"  # OpenAI API key
export CACHE_DIR="/path/to/cache"  # Model cache directory
```

### Game Parameters
- `max_choices`: Maximum links per page (default: 50)
- `max_path_length`: Maximum game steps (default: 1000)
- `min_links`: Minimum links required for page selection
- `link_selection_method`: Strategy for link selection

### Model Configuration
- **Batch Sizes**: Configurable batch processing for efficiency
- **


## 🏗️ Codebase Overview

```
LLM-wikirace/
├── src/LLM_wikirace/
│   ├── game_engine.py          # Core game logic and state management
│   ├── llm_inference_engine.py  # LLM inference engines (local & cloud)
│   ├── llm_playable_cli.py     # CLI interfaces for different execution modes
│   ├── data_utils.py           # Data loading and graph utilities
│   └── logger.py               # Logging and result storage
├── data/
│   ├── wikidata/               # Wikipedia graph data
│   └── path_length_datasets/    # Game datasets
├── game_logs/                  # Experiment results and logs
└── main_LLM.py                 # Main execution script
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

