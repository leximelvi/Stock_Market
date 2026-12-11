# Can a Model Beat "Tomorrow = Today"? Forecasting Stock Prices with ARIMA and LSTM

<img width="979" height="487" alt="Screenshot 2026-12-11 at 12 38 06 PM" src="https://github.com/user-attachments/assets/c1a2a8e6-6047-4daf-aa15-cdc856e3b944" />

## The question

Stock forecasting projects often report a low error and stop there. I wanted to answer a harder question: **does a forecasting model actually beat the simplest possible guess, that tomorrow's closing price will equal today's?**

I pulled daily prices for the S&P 500 ETF (SPY) and IBM, engineered common trading indicators, and tested two very different models: a classical time-series model (ARIMA) and a deep learning model (an LSTM neural network built in PyTorch).

## Key findings

| Stock and test period | Model | RMSE | MAE | Average % error |
|---|---|---|---|---|
| SPY, Apr–Oct 2025 (145 days) | LSTM (PyTorch) | $37.33 | $30.34 | 4.85% |
| | **Naive baseline** ("tomorrow = today") | **$7.66** | **$4.46** | **0.76%** |
| IBM, Oct 2025 (18 days) | LSTM (PyTorch) | $11.97 | $7.74 | 2.66% |
| | **Naive baseline** | **$6.64** | **$4.36** | **1.50%** |

- **The simple guess beat the neural network on both stocks.** On SPY, the LSTM was off by about $30 a day on average while the naive guess was off by under $5. On IBM, the naive guess had about half the error.
- **Why the LSTM struggled:** SPY climbed to record highs during the test period. On 84 of the 145 test days, the price was higher than anything the model saw in training, and models that predict price levels have trouble outside the range they learned from.
- **ARIMA reached the same conclusion from a different direction.** When I let the model search for the best fit to SPY's daily returns, it chose **ARIMA(0,0,0)**: no pattern from past days that helps predict the next one. In other words, day-to-day returns behaved like a random walk, which is what finance theory (the efficient market hypothesis) predicts.
- **How you test a model matters as much as the model.** My first version of the IBM model used a random train/test split, so it was "tested" on days sandwiched between days it trained on. That version reported an error of just $2.71. Once I tested it properly, training on the past and predicting the future, the error was **$11.97**, worse than the naive guess. The model hadn't changed; the honest test just revealed how it really performed.

**Takeaway:** a low error number means little on its own. Comparing against a simple baseline, and testing only on future data, is what shows whether a model is actually useful.

## Data

| Dataset | Source | Period |
|---|---|---|
| SPY daily prices (`spy_daily.csv`) | Yahoo Finance via `yfinance` | Oct 2022 – Oct 2025 |
| SPY daily prices, 5 months | [Alpha Vantage API](https://www.alphavantage.co/documentation/) | May – Nov 2025 |
| IBM daily prices (`daily_IBM.csv`) | Alpha Vantage API | Jun – Oct 2025 |
| SPY 5-minute prices | Alpha Vantage API | Oct 2025 (one trading day) |

The SPY data is saved to `spy_daily.csv`, so results are reproducible and the main notebook runs without an API key.

## Approach

1. **Data collection:** pulled prices from the Alpha Vantage REST API (API key kept out of the code in a `.env` file) and Yahoo Finance.
2. **Feature engineering:** daily and log returns, lagged prices and volume, on-balance volume (OBV), 7- and 30-day simple and exponential moving averages with crossover signals, rolling volatility, RSI, MACD, and day-of-week patterns.
3. **Exploratory analysis:** correlation matrix, price × volume trends, volatility over time, and skewness by weekday.
4. **Modeling:**
   - **ARIMA:** automatic model search by AIC on daily returns, then forecasts converted back to prices
   - **LSTM:** 2-layer PyTorch network using 30 days of open, high, low, close, and volume to predict the next close, with dropout, a learning-rate scheduler, and early stopping
5. **Evaluation:** chronological 80/20 split, RMSE, MAE, and MAPE, all compared with a naive "tomorrow = today" baseline.

## Notebooks

| Notebook | What it covers |
|---|---|
| `Dynamic Daily Stocks All.ipynb` | **Main notebook.** 3 years of SPY: features, charts, LSTM, and baseline comparison |
| `5 Month Dynamic Daily Stocks.ipynb` | 5 months of SPY: features, charts, and ARIMA on prices and returns |
| `Static Daily Stocks.ipynb` | IBM (saved CSV): features, charts, LSTM, and baseline comparison |
| `5 Month Static Daily Stocks.ipynb` | IBM (saved CSV): ARIMA |
| `Intraday Stocks.ipynb` | Early exploration of 5-minute SPY data |

`lstm_model.pth` and `lstm_model_best.pth` are the saved trained LSTM weights.

## What I'd do next

- Predict **returns** instead of price levels, so the model isn't thrown off when prices move into new territory
- Use a separate validation period for early stopping, so the test period is never used during training
- Add outside signals that might carry real information, such as market volatility (VIX), interest rates, or news sentiment
- Test whether the model can predict **direction** (up or down) better than chance, which matters more for trading decisions than the exact price

## How to run it

```bash
git clone https://github.com/leximelvi/Stock_Market.git
cd Stock_Market
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels pmdarima torch yfinance python-dotenv requests jupyter
jupyter notebook
```

- `Dynamic Daily Stocks All.ipynb` and `Static Daily Stocks.ipynb` run from the saved CSV files. No API key needed.
- The other notebooks call Alpha Vantage. Get a [free API key](https://www.alphavantage.co/support/#api-key) and create a file named `.env` in the project folder containing:
  ```
  ALPHAVANTAGE_API_KEY=your_key_here
  ```
  The free plan allows 25 requests per day and returns the most recent 100 trading days.

## Tools

Python · pandas · NumPy · PyTorch · statsmodels / pmdarima (ARIMA) · scikit-learn · Matplotlib · Seaborn · Alpha Vantage API · yfinance

---
**Alexandra Melville** · [LinkedIn](https://www.linkedin.com/in/alexandra-melville)
