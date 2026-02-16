# PassLLM

## Overview

**PassLLM** is a framework that adapts **Large Language Models (LLMs)** for **password guessing tasks**, supporting both **trawling** and **targeted attacks**. This repository provides all the necessary code modules to **reproduce the key experiments** in our paper, including model fine-tuning, dictionary generation, Monte Carlo simulations, and model distillation.

## Quick Start

### Environment Setup

We recommend using a separate Conda environment:

```bash
conda create -y --name passllm python=3.10
conda activate passllm
pip install -r requirements.txt
```

### Pretrained Model Download

Please manually download the following models and place them under the `.model/` directory:

* [Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1/tree/main)
* [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main)

Directory structure should look like:

```
.model/
├── Mistral-7B-v0.1/
└── Qwen2.5-0.5B-Instruct/
```

## Released Modules

To support reproducibility, we release the following modules:

1.  **Fine-Tuning Code**
   `src/model/train.py`
   Fine-tunes pretrained LLMs for password guessing tasks.

2. **Monte Carlo Simulation Code**
   `src/search/monto_carlo.py`
   Estimates guessing performance in trawling scenarios.

3. **Two-Stage Password Generation Algorithm**
   `src/search/search.py`
   Implements divide-and-priority-queue based generation for trawling attacks.

4. **Dynamic Beam Search Algorithm**
   `src/search/search.py`
   For efficient targeted guessing with adaptive width beam search.

5. **Model Distillation Code**
   `src/model/knowledge_distillation.py`
   Distills larger models into lightweight versions while preserving guessing performance.

## Reproducibility

To facilitate the reproduction of specific results（Fig. 8a，Fig. 8b） in our paper, we provide two distilled model checkpoints along with their corresponding test sets:

For trawling attacks (Fig. 8a):     
    - model checkpoints : `checkpoints/rockyou_100w_disQwen0.5B/`
    - testing dataset : `data/rockyou/rockyou_0.02_test.txt`

For targeted guessing (Fig. 8b): 
    - model checkpoints : `checkpoints/rockyou_100w_disQwen0.5B`
    - testing dataset : `data/126_csdn/126_csdn_test.json`


## Running Examples

Run the main script as follows:

```bash
python main.py --mode <mode> --config <config_file>
```

Available modes:

* `train`: Fine-tuning
* `eval`: Evaluation
* `distill`: Knowledge distillation
* `wsgen`: Width-based dictionary generation
* `dsgen`: Two-Stage password generation

Example:

```bash
python main.py --mode train --config config/training_rockyou_config.ini
```

Sample config files are in `./config/`.

## Project Structure

```
PassLLM/
├── checkpoints/              # Fine-tuned and distilled weights
├── config/                   # Configuration files
├── data/                     # Minimal datasets
├── gen/                      # Trawling dictionaries and samples
├── model/                    # Downloaded pretrained models
├── src/                      # Source code (training, search, distillation)
├── main.py                   # Main entry script
└── requirements.txt          # Dependency list
```