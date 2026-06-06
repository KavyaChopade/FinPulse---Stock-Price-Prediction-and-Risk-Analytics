# 📈 FinPulse — Stock Price Prediction & Risk Analytics

> **Multi-stock portfolio intelligence powered by deep learning, GARCH volatility modelling, and Monte Carlo simulation — built for the Indian equity market.**

---

## 🔍 Overview

FinPulse is a quantitative finance dashboard that combines a custom deep learning model with classical risk analytics to help investors understand **what their portfolio might do next** and **how risky that path is**.

It fetches live OHLCV data via `yfinance`, engineers 20+ technical indicators, trains a per-stock **CNN → BiGRU → LSTM** hybrid model to predict the next day's Open/High/Low/Close, and wraps the whole pipeline in an interactive **Streamlit UI** backed by a **FastAPI** REST server.

---

## ✨ Features

| Module | What it does |
|---|---|
| 🤖 **Deep Learning Model** | CNN + Bidirectional GRU + LSTM with Bahdanau Attention — predicts next-day OHLC per stock |
| 📊 **Feature Engineering** | 20+ indicators: EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, OBV, rolling volatility, RAF |
| ⚙️ **Per-Stock Hyperparameters** | Individually tuned configs (seq_len, epochs, dropout, lr, units) per ticker targeting R² ≥ 0.85 |
| 📉 **GARCH(1,1) Volatility** | Fits GARCH on log-returns to forecast next-day conditional volatility (annualised) |
| 🎲 **Monte Carlo Simulation** | 2 000 GBM paths over 30 days — outputs 5th/95th percentile bands and expected portfolio value |
| ⚠️ **Risk Analytics** | Historical VaR, Parametric VaR, CVaR, Sharpe Ratio, Max Drawdown, Beta, Sortino, Calmar |
| 🔬 **Backtest & Accuracy** | Walk-forward backtesting with directional accuracy, R², MAE, RMSE per ticker |
| 🏥 **Financial Health KPIs** | P/E, P/B, Gross Margin, EBITDA, ROE, ROA, D/E Ratio pulled from yfinance fundamentals |
| 🕯️ **Candlestick Charts** | Interactive 90-day candlestick view with predicted next-day OHLC overlay |
| 💼 **Portfolio Panel** | Allocation pie, correlation heatmap, portfolio trend, Monte Carlo path visualisation |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────┐
│           Streamlit Frontend            │
│  app.py  ←──── HTTP (httpx) ────────►  │
│                                         │
│         FastAPI Backend (port 8000)     │
│              api_server.py              │
└────────────────┬────────────────────────┘
                 │
    ┌────────────▼────────────┐
    │    Data & Features       │
    │  data_loader.py          │  ← yfinance (live OHLCV + fundamentals)
    │  feature_engineering.py  │  ← 20+ technical indicators
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │     ML Pipeline          │
    │  ml_model.py             │  ← CNN → BiGRU → LSTM + Bahdanau Attention
    │  hyperparameters.py      │  ← Per-ticker tuned configs
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │    Risk & Simulation     │
    │  volatility_model.py     │  ← GARCH(1,1)
    │  monte_carlo_simulation  │  ← GBM, 2000 paths × 30 days
    │  risk_model.py           │  ← VaR, CVaR, Sharpe, Drawdown
    │  portfolio_prediction.py │  ← Portfolio aggregation & trend
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │     Visualisation        │
    │  visualization.py        │  ← Plotly charts (9 chart types)
    └─────────────────────────┘
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- CUDA 12.1 (optional but recommended for GPU training)

### 1. Clone the repository

```bash
git clone https://github.com/KavyaChopade/FinPulse---Stock-Price-Prediction-and-Risk-Analytics.git
cd FinPulse---Stock-Price-Prediction-and-Risk-Analytics
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU support (PyTorch with CUDA 12.1):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Run the backend

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📱 Dashboard Tabs

| Tab | Description |
|---|---|
| 📈 Stock Predictions | Next-day OHLC predictions with predicted vs. actual charts |
| 🕯️ Candlestick Charts | 90-day candlestick view with predicted next-day bar overlay |
| 💼 Portfolio Panel | Allocation, correlation heatmap, portfolio value trend |
| ⚠️ Risk Analytics | VaR, CVaR, Sharpe, Drawdown, Monte Carlo paths |
| 🔬 Backtest & Accuracy | Walk-forward backtest results and accuracy summary table |
| 🏥 Financial Health KPIs | Fundamentals: P/E, P/B, ROE, ROA, EBITDA, D/E, Earnings Growth |

---

## 📦 Supported Tickers (pre-tuned)

The following NSE tickers have individually optimised hyperparameter configs out of the box:

`RELIANCE.NS` · `TCS.NS` · `INFY.NS` · `HDFCBANK.NS` · `WIPRO.NS` · `ICICIBANK.NS` · `BHARTIARTL.NS` · `ITC.NS` · `SBIN.NS` · `ADANIENT.NS` · `HINDUNILVR.NS` · `BAJFINANCE.NS`

Any other valid yfinance ticker falls back to default hyperparameters automatically.

### Adding a new stock

Open `hyperparameters.py` and add an entry:

```python
"YOURTICKER.NS": {
    "seq_len":       30,
    "epochs":        80,
    "batch_size":    16,
    "learning_rate": 0.001,
    "dropout":       0.25,
    "lstm_units":    64,
    "gru_units":     64,
    "conv_filters":  64,
},
```

No other file needs to be changed.

---

## 🧠 Model Details

**Architecture:** `CNN → Bidirectional GRU → LSTM → Bahdanau Attention → Dense`

- **Input:** Sequence of 25–30 timesteps × 20+ engineered features
- **Output:** Next-day `[Open, High, Low, Close]` (log-return space, reconstructed to prices)
- **Loss:** Combined Huber loss + directional penalty
- **Device:** Auto-detects CUDA / MPS / CPU

**Risk-Adjusted Feature (RAF):** A composite fundamental multiplier (Beta, ROE, ROA, D/E Ratio) that scales model features to incorporate company health into predictions.

---

## 📊 Risk Metrics Reference

| Metric | Method |
|---|---|
| **VaR (95%)** | Historical simulation |
| **Parametric VaR** | Variance-Covariance (normal assumption) |
| **CVaR / Expected Shortfall** | Mean of tail losses beyond VaR threshold |
| **Sharpe Ratio** | Annualised, risk-free rate = 6.5% (RBI repo) |
| **Max Drawdown** | Peak-to-trough decline over the full history |
| **GARCH Volatility** | GARCH(1,1) on log-returns, annualised forecast |
| **Monte Carlo VaR** | 5th percentile of 2 000 GBM simulated paths |

---

## 🗂️ Project Structure

```
├── app.py                    # Streamlit frontend dashboard
├── api_server.py             # FastAPI backend (REST API)
├── ml_model.py               # CNN-BiGRU-LSTM model (PyTorch)
├── data_loader.py            # yfinance data fetching
├── feature_engineering.py   # Technical indicator computation
├── hyperparameters.py        # Per-ticker hyperparameter configs
├── volatility_model.py       # GARCH(1,1) volatility forecasting
├── monte_carlo_simulation.py # GBM Monte Carlo simulation
├── risk_model.py             # VaR, CVaR, Sharpe, Drawdown
├── portfolio_prediction.py   # Portfolio aggregation & summaries
├── visualization.py          # Plotly chart functions
├── genetic_optimizer.py      # Genetic algorithm for HP search
├── requirements.txt
└── dashboard_guide.html      # Offline dashboard guide
```

---

## ⚠️ Disclaimer

This project is built for **educational and research purposes only**. Stock price predictions are inherently uncertain. Nothing in this repository constitutes financial advice. Always do your own research before making investment decisions.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42+-ff4b4b?logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?logo=plotly)
