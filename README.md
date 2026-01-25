# Market Pattern Analyzer

A tool that takes your trading data and tells you if the patterns you believe in actually work, with real numbers and statistics.

## The Problem

You think "Asian session always retraces 50% in Gold." But is that true, or just selective memory?

## The Solution

Upload your data, and get a clear answer:
- "Yes, it happens 62% of the time, and that's statistically significant"
- Or: "No, it's basically random"

No more guessing. Just numbers.

## What It Tests

### Session Behavior
Analyze Asian, London, and New York sessions separately. Measure retracement tendencies, direction bias, and consistency.

### Moving Average Touches
Do price touches at the 20 MA (or 50, 100, 200) actually cause reversals? Or do they fail as often as they work?

### Support/Resistance Levels
When price tests a recent high or low, does the level hold or break? Get the actual hold rate with statistical significance.

## Why It Matters

Turns trading intuition into quantified edge. You stop guessing, start knowing.

## Installation

```bash
pip install -r requirements
```

## Usage

```bash
streamlit run main.py
```

Upload your OHLCV data (supports MT5, NinjaTrader, TradingView, or generic CSV format) and explore the analysis tabs.

## Supported Data Formats

- **MT5**: Tab-separated with `<DATE>`, `<TIME>`, `<OPEN>`, etc.
- **NinjaTrader**: Date as YYYYMMDD, time as HHMMSS
- **TradingView**: ISO datetime format
- **Generic CSV**: Any standard OHLCV format

## Requirements

- Python 3.8+
- Streamlit
- Pandas
- NumPy
- SciPy
- Plotly
