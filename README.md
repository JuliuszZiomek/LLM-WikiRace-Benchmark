# LLM WikiRace 🏃‍♂️

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A comprehensive framework for evaluating the planning and reasoning capabilities of Large Language Models (LLMs) using the Wikipedia Race game.

## Who is this for?

Choose your entry point:

- 🔬 **I want to evaluate an LLM on WikiRace**
  → Use `main_LLM.py` (OpenAI or local vLLM, batched or async)

- 🎮 **I want to play WikiRace as a human**
  → Use `main_human.py` (interactive demo)

- 🧩 **I want to integrate WikiRace into my own code**
  → Use `WikiRaceEnv` or `WikiRaceEvaluator`

## 📋 Table of Contents

- [Who is this for?](#who-is-this-for)
- [Installation](#-installation)
  - [Prerequisites](#prerequisites)
  - [Setup](#setup)
- [Quick Start: LLM Evaluation](#-quick-start-llm-evaluation)
  - [Evaluate an LLM (OpenAI)](#️-evaluate-an-llm--openai)
  - [Evaluate a Local LLM (vLLM)](#️-evaluate-a-local-llm-vllm-gpu-required)
- [Human Playable Demo](#-human-playable-demo)
- [Using WikiRace as an Environment](#-using-wikirace-as-an-environment)
- [Batch Evaluation API](#-batch-evaluation-api)
- [Logging Format](#logging-format)
- [Features](#-features)
- [Configuration](#-configuration)
  - [Environment Variables](#environment-variables)
  - [Game Parameters](#game-parameters)
  - [Model Configuration](#model-configuration)
- [Codebase Overview](#️-codebase-overview)
- [License](#-license)


## 🚀 Installation

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (for local inference)
- OpenAI API key (for cloud inference)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/LLM-wikirace.git
   cd LLM-wikirace
   ```

2. **Install dependencies**
   If you do not plan on running models locally, just use:
   ```
   python3 -m pip install -e .
   ```
   Installs only lightweight dependencies (~400MB).

   If you plan to run local models, use:

   ```
   python3 -m pip install -e .[local_inference]
   ```

   Installs PyTorch, vLLM, CUDA dependencies (~10GB).

3. **Download and setup data**
   ```bash
   # Download Wikipedia graph data
   hf download juliusz-ziomek/LLM-WikiRace-Benchmark wikidata.zip --repo-type dataset --local-dir data/
   # Unzip into data/wikidata
   unzip data/wikidata.zip -d data/wikidata/
   ```
   The snippet above downloads and unzip required files into data/wikidata. If you wish to store the wikidata files elsewhere, make sure to specify the custom path to it 
   as `--wikigraph_path` argument when running main_LLM.py or main_human.py or as constructor argument `wikigraph_path` in WikiRaceEnv and WikiRaceEvaluator objects.

4. **(optional) Configure API keys**
   ```bash
   # For OpenAI models
   echo "your-openai-api-key" > openai_key.txt
   ```
   Alternatively, you can store multiple keys in multiple files and just specify them with CLI argument `--key_file`.


## 🎯 Quick Start: LLM Evaluation
This section shows how to evaluate an LLM on the WikiRace benchmark.
If you want to play as a human or integrate WikiRace into your own code,
see the sections below.

### ▶️ Evaluate an LLM  (OpenAI)
```bash
python3 main_LLM.py --model gpt-4o-mini --num_games 10
```

### ▶️ Evaluate a Local LLM (vLLM, GPU required)
```bash
python3 main_LLM.py --local_inference --model_name meta-llama/Llama-3.1-8B-Instruct
```
Note: The `--local_inference` flag determines if the code expects a local model or not.


## 🎮 Human Playable Demo
Play WikiRace interactively in the terminal:

```bash
python main_human.py
```

You will:
- See the current Wikipedia page
- Choose which link to follow
- Try to reach the target page manually

## 🧩 Using WikiRace as an Environment
You can use WikiRace like a reinforcement-learning environment.

Minimal example:

```python
from LLM_wikirace import WikiRaceEnv

env = WikiRaceEnv(difficulty="easy", game_id=0)
game_state = env.reset()

while game_state.is_in_progress():
    prompt = my_prompt_function(game_state)
    llm_response = my_LLM(prompt)
    game_state = env.step(llm_response)
```

This is ideal if you:
- Already have an LLM pipeline
- Want full control over prompting
- Want to integrate WikiRace into another benchmark

## 📊 Batch Evaluation API
For large-scale experiments, use `WikiRaceEvaluator`.

Example with a dummy inference engine:

```python
from LLM_wikirace import WikiRaceEvaluator, LLMInferenceEngine


class DummyInferenceEngine(LLMInferenceEngine):
    def __init__(self):
        super().__init__(model_name="dummy-test-engine", model_seed=42)
    
    def batch_ask_for_choice(self, game_states) -> list[str]:
        # answer (int), raw_answer (str), usage_data (dict), game_state (GameState)
        return (
            [0 for _ in game_states], 
            ["I choose 0" for _ in game_states], 
            [{"output_tokens": 1} for _ in game_states], 
            game_states
        )

evaluator = WikiRaceEvaluator(
    inference_engine=my_engine,
    difficulty="hard",
    batch_size=16,
    log_save_path='game_logs'
)
evaluator.evaluate()
```
Results are saved to:
``` text
game_logs/{difficulty}/{inference_engine}/{timestamp}/
```
Use this if you want:
- Large-scale benchmarking
- Batched inference

## Logging Format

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

### Model Configuration
- **Batch Sizes**: Configurable batch processing for efficiency
- **


## 🏗️ Codebase Overview

```
LLM-wikirace/
├── src/LLM_wikirace/
│   ├── game_engine.py          # Core game logic and state management
│   ├── llm_inference_engine.py # LLM inference engines (local & cloud)
│   ├── llm_playable_cli.py     # CLI interfaces for different execution modes
│   ├── data_utils.py           # Data loading and graph utilities
│   └── logger.py               # Logging and result storage
├── data/
│   ├── wikidata/               # Wikipedia graph data
│   └── path_length_datasets/   # Game datasets
├── game_logs/                  # Experiment results and logs
├── main_LLM.py                 # Main execution script for LLMs (local and through API)
├── main_human.py               # Interactive human-playable WikiRace demo 
├── demo.py                     # Minimal example using `WikiRaceEnv`
└── demo_evaluator.py           # Example batch evaluation using `WikiRaceEvaluator`
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

