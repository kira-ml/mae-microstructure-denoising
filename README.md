# Bid-Ask Bounce Denoising with Masked Autoencoders

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A self-supervised learning approach to filter microstructure noise from high-frequency financial time series without requiring labeled "clean" prices.

---

## 📋 Overview

### Problem Statement

Market microstructure noise—specifically the bid-ask bounce—obscures true price volatility in high-frequency data. When raw 1-minute closing prices oscillate between bid and ask quotes, they introduce a mean-reverting artifact that upwardly biases realized volatility estimates (Roll, 1984). This leads to:

- Over-hedging in risk models
- Higher transaction costs
- Inflated Value-at-Risk (VaR) calculations
- False stop-outs in algorithmic execution

The fundamental challenge: we never observe the latent "true" price, rendering supervised denoising approaches largely inapplicable.

### Approach

This project implements a **Masked Autoencoder (MAE)** adapted for univariate time series. The core hypothesis is that bid-ask bounce is largely unpredictable at minute-level frequencies. By randomly masking portions of a price sequence and training a lightweight neural network to reconstruct only the withheld observations, the model is implicitly discouraged from learning the mean-reverting noise component. To minimize reconstruction error, it must learn the smoother underlying price trajectory.

This acts as a data-driven, non-linear low-pass filter without requiring ground truth labels.

---

## 🧠 Mathematical Foundation

### Self-Supervised Objective

For a sequence `x ∈ R^L` and a binary mask `M ∈ {0,1}^L` where `M_i = 1` indicates a masked position, the loss is computed only on masked indices:

```
L = (1/|M|) * Σ_{i∈M} (x_i - x̂_i)²
```

This formulation ensures the model learns to infer missing values from context rather than simply memorizing the input.

### Causal Normalization

A critical methodological choice: per-window min-max scaling introduces look-ahead bias (future min/max values are used to normalize current observations). This implementation uses **expanding-window z-score normalization**:

```
z_t = (x_t - μ_{1:t-1}) / σ_{1:t-1}
```

Statistics at time `t` are computed solely from observations `1` through `t-1`, ensuring no future information leakage. This is necessary for any evaluation approximating a realistic trading environment.

### Volatility Ratio Metric

The primary evaluation metric is the ratio of realized volatilities:

```
Volatility Ratio = σ(reconstructed_returns) / σ(original_returns)
```

A ratio `< 1` indicates successful noise suppression. The target threshold is `< 0.85`.

---

## 🏗️ Architecture

| Component | Specification |
|-----------|---------------|
| **Model Type** | Masked Autoencoder (Transformer-based) |
| **Sequence Length** | 64 time steps (~1 hour of 1-min data) |
| **Embedding Dimension** | 48 |
| **Attention Heads** | 3 |
| **Encoder Layers** | 2 |
| **Total Parameters** | ~58,000 (well under 100K target) |
| **Masking Ratio** | 30% random masking |

### Architecture Diagram

```
Input (64) → Input Projection → Positional Encoding
                    ↓
              Mask Token Replacement (30%)
                    ↓
           Transformer Encoder (2 layers)
                    ↓
              MLP Decoder → Output (64)
```

---

## 📊 Experimental Results

### Training Configuration

- **Data:** 65 trading days of synthetic 1-minute data (~25,350 bars)
- **Train/Test Split:** 80% / 20% (chronological, no shuffling across time)
- **Epochs:** 50
- **Batch Size:** 128
- **Optimizer:** AdamW with cosine annealing
- **Normalization:** Causal expanding-window z-score

### Test Set Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **MSE Ratio** (reconstruction / noise baseline) | 0.226 | Reconstruction error is ~23% of naïve noise variance |
| **Volatility Ratio** (σ_recon / σ_original) | 0.525 | Denoised series exhibits ~48% lower realized volatility |
| **Cross-Correlation** (recon vs. original) | 0.978 | Directional trend is largely preserved |
| **Target Achieved** | Yes | Volatility ratio < 0.85 |

### Visualizations

The script generates a comprehensive diagnostic figure (`mae_denoising_results.png`) containing:
- Training loss curve
- Sample sequence reconstruction
- Return distribution comparison
- Original vs. reconstructed scatter plot
- Return autocorrelation (lags 1-20)

---

## ⚠️ Limitations and Caveats

This is a **learning project**, and the following limitations should be carefully considered:

1. **Synthetic Data Only:** Results were generated on simulated price paths (Geometric Brownian Motion with Ornstein-Uhlenbeck noise). Real market data introduces volatility clustering, regime shifts, and intraday patterns not fully captured here. The observed 48% volatility reduction should be interpreted as an **upper bound**; empirical performance would likely attenuate.

2. **Signal Attenuation Trade-Off:** While cross-correlation is high, the extent to which legitimate short-term price movements are inadvertently smoothed has not been quantified. This trade-off requires further investigation.

3. **Out-of-Distribution Robustness:** Performance during volatility events, news shocks, or changing liquidity regimes has not been evaluated.

4. **Transaction Costs and Implementation Shortfall:** The economic value of denoising in terms of reduced trading costs is not quantified.

This work is shared as a snapshot of ongoing learning, not as a production-ready trading signal.

---

## 🚀 Installation

```bash
# Clone repository
git clone https://github.com/kira-ml/mae-microstructure-denoising.git
cd mae-microstructure-denoising

# Create virtual environment (recommended)
python -m venv fin_env
source fin_env/bin/activate  # Windows: fin_env\Scripts\activate

# Install dependencies
pip install numpy pandas torch matplotlib
```

---

## 💻 Usage

Run the complete pipeline:

```bash
python mae_microstructure_denoiser.py
```

The script will:
1. Generate synthetic price data with realistic microstructure noise
2. Apply causal normalization (no look-ahead bias)
3. Train the Masked Autoencoder (50 epochs)
4. Evaluate on held-out test data
5. Generate visualizations and print metrics

---

## 📁 Project Structure

```
mae-microstructure-denoising/
├── mae_microstructure_denoiser.py   # Complete implementation
├── mae_denoising_results.png        # Generated visualizations
├── README.md                        # This file
└── LICENSE                          # MIT License
```

---

## 🔬 Key Implementation Details

### Data Generation

Synthetic prices incorporate:
- Geometric Brownian Motion for the true trend
- GARCH(1,1)-like stochastic volatility clustering
- Intraday U-shaped volatility seasonality
- Ornstein-Uhlenbeck process for bid-ask bounce (mean-reversion speed = 0.3)

### Normalization Pipeline

1. Log prices → Log returns (for stationarity)
2. Causal z-score normalization on returns
3. Cumulative sum → Normalized price levels
4. Per-sequence mean centering (no global information leakage)

### Training Strategy

- Loss computed **only on masked positions**
- Gradient clipping (max norm = 1.0)
- Cosine annealing learning rate schedule
- Weight decay (1e-4) for regularization

---

## 📚 References

- Roll, R. (1984). "A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market." *The Journal of Finance*, 39(4), 1127-1139.
- He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022). "Masked Autoencoders Are Scalable Vision Learners." *CVPR 2022*.
- Hasbrouck, J. (2007). *Empirical Market Microstructure*. Oxford University Press.

---

## 📄 License

MIT License. See `LICENSE` for details.

---

## 🙋‍♀️ About This Project

This repository is a self-directed learning exercise exploring the intersection of self-supervised learning and market microstructure. I am not claiming novelty or production readiness—this is a snapshot of ongoing work shared for transparency and feedback.

If you have deeper experience in microstructure modeling or self-supervised learning and notice methodological issues, I genuinely welcome constructive feedback.

---

**GitHub:** [github.com/kira-ml](https://github.com/kira-ml)
