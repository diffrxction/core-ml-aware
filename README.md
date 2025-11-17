# 🔬 Hardware-Aware ML Experiments

A collection of focused PyTorch experiments exploring algorithmic efficiency and training dynamics inspired by the **Cerebras Core ML** research directions in scaling laws, sparsity, quantization, and optimization.

---

## 🧠 Motivation
Modern AI systems push beyond hardware limits. Cerebras’ Wafer-Scale Engine (WSE) redefines these limits but the real innovation lies in **co-designing algorithms** that fully utilize such compute fabrics.  
This repository explores foundational techniques that underpin **efficient, large-scale model training**.

---

## 🧩 Research Themes
| Theme | Description | Corresponding Project |
|--------|--------------|----------------------|
| **Sparsity & Structured Efficiency** | Reduce unnecessary computation by pruning or masking weights | [01_sparse_layers](./01_sparse_layers) |
| **Low Precision Numerics** | Quantize weights/activations for faster inference | [02_low_precision_quantization](./02_low_precision_quantization) |
| **Parameter-Efficient Training** | Low-rank adaptation (LoRA) for lightweight fine-tuning | [03_low_rank_adaptation_lora](./03_low_rank_adaptation_lora) |
| **Training Dynamics** | Explore optimizer convergence and stability | [04_optimizer_dynamics](./04_optimizer_dynamics) |
| **Normalization & Gradient Flow** | Compare normalization strategies and their effects | [05_normalization_study](./05_normalization_study) |
<!-- | **Scaling Laws** | Empirically verify compute vs accuracy trends | [06_scaling_laws](./06_scaling_laws) | -->

---

## 📂 Repository Structure

    core-ml-aware/
    ├── 01_sparse_layers/ # Sparse computation experiments
    ├── 02_low_precision_quantization/ # Quantization & inference efficiency
    ├── 03_low_rank_adaptation_lora/ # Low-rank fine-tuning
    ├── 04_optimizer_dynamics/ # Training behavior analysis
    ├── 05_normalization_study/ # LayerNorm / RMSNorm ablations
    ├── 06_scaling_laws/ # Scaling behavior exploration
    └── 00_docs/ # Notes, references, and visualizations


---

## 🧠 Key Insights (to be updated after experiments)
| Project | Key Finding |
|----------|--------------|
| Sparse Layers | Pruning >70% of weights reduces FLOPs 3× with minimal accuracy drop |
| Quantization | 8-bit inference yields ~3× speedup with <1% accuracy loss |
| LoRA | 95% parameter reduction yields comparable fine-tuning accuracy |
| Optimizer Dynamics | Lion optimizer shows faster convergence but higher variance |
| Normalization Study | RMSNorm stabilizes gradients for small batch sizes |
| Scaling Laws | Model loss follows predictable power-law behavior with size |

---

## 🧩 Requirements

Install dependencies using Conda or pip:
```bash
conda env create -f environment.yml
# or
pip install -r requirements.txt
```
Python Version: 3.10+

Framework: PyTorch 2.2+

## 🧮 Tools Used

- PyTorch — Model training

- Matplotlib / Seaborn — Visualization

- NumPy / SciPy — Metrics and analysis

- tqdm — Training progress tracking