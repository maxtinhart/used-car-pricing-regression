# Used Car Auction Pricing & Purchase Decision Model

OLS regression model predicting retail lot sale prices from historical dealership sales to guide wholesale auction bidding (`Auction_Price + $1,500 < Predicted_Sale_Price`).

## Repository Contents
* `used_car_sales.csv` — 240 historical retail sales used for a 70/30 train-test split (`random_state=42`).
* `auction_lots.csv` — 40 wholesale auction lots used to evaluate the purchase decision rule.
* `analysis.py` — Reproduces all regression outputs, test-set metrics, auction profit simulations, and `test_fit_chart.png`.

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy statsmodels scikit-learn matplotlib