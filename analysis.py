import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
import statsmodels.formula.api as smf

# 1. Load data and create a reproducible 70/30 train-test split (168 train / 72 test)
sales = pd.read_csv('used_car_sales.csv')
auction = pd.read_csv('auction_lots.csv')
train, test = train_test_split(sales, test_size=0.30, random_state=42)

# 2. Fit initial regression (all 5 features) vs. reduced regression
full_model = smf.ols(
    'Sale_Price ~ Mileage_K + Age_Years + Horsepower + C(Accident) + Num_Owners',
    data=train,
).fit()
print('=== FULL MODEL SUMMARY ===')
print(full_model.summary())

# Notice Num_Owners has p = 0.865 (statistically indistinguishable from noise).
# Fit v1 without Num_Owners and compare Adjusted R²:
v1_model = smf.ols(
    'Sale_Price ~ Mileage_K + Age_Years + Horsepower + C(Accident)', data=train
).fit()
print('\n=== REDUCED MODEL (v1) SUMMARY ===')
print(v1_model.summary())

# 3. Evaluate Baseline vs. v1 on unseen Test Set (72 cars)
baseline_pred = train['Sale_Price'].mean()
y_test = test['Sale_Price']
pred_base_test = np.full(len(y_test), baseline_pred)
pred_v1_test = v1_model.predict(test)

print('\n=== TEST SET PERFORMANCE ===')
print(
    f'Baseline -> R²: {r2_score(y_test, pred_base_test):.3f} | RMSE:'
    f' ${root_mean_squared_error(y_test, pred_base_test):,.0f}'
)
print(
    f'Model v1 -> R²: {r2_score(y_test, pred_v1_test):.3f} | RMSE:'
    f' ${root_mean_squared_error(y_test, pred_v1_test):,.0f}'
)


# 4. Dealer decision rule function & simulation on the 40 auction lots
def should_buy(
    mileage_k, age_years, horsepower, accident, auction_price, model=v1_model
):
  car = pd.DataFrame([{
      'Mileage_K': mileage_k,
      'Age_Years': age_years,
      'Horsepower': horsepower,
      'Accident': accident,
  }])
  predicted_retail = model.predict(car).iloc[0]
  return (auction_price + 1500) < predicted_retail


auction['Pred_Base'] = baseline_pred
auction['Pred_v1'] = v1_model.predict(auction)
auction['Profit_If_Bought'] = (
    auction['Later_Sale_Price'] - auction['Auction_Price'] - 1500
)

print('\n=== AUCTION SIMULATION (40 LOTS) ===')
for label, col in [('Baseline (Average Guess)', 'Pred_Base'), ('Model v1', 'Pred_v1')]:
  bought = auction[(auction['Auction_Price'] + 1500) < auction[col]]
  losers = (bought['Profit_If_Bought'] < 0).sum()
  profit = bought['Profit_If_Bought'].sum()
  print(
      f'{label}: Bought {len(bought)}/40 | Money-losers: {losers} | Total'
      f' Profit: ${profit:,.0f}'
  )

# 5. Generate clean chart for Slide 2 (Predicted vs. Actual on Test Set)
plt.figure(figsize=(6.5, 4.5))
plt.scatter(
    y_test, pred_v1_test, alpha=0.75, color='#1f4e78', label='Model v1 Predictions'
)
plt.axhline(
    baseline_pred,
    color='#c00000',
    linestyle='--',
    label=f'Baseline Guess (${baseline_pred:,.0f})',
)
lims = [y_test.min() - 1000, y_test.max() + 1000]
plt.plot(lims, lims, 'k:', alpha=0.6, label='Perfect Prediction')
plt.xlabel('Actual Lot Sale Price ($)')
plt.ylabel('Predicted Sale Price ($)')
plt.title('Test Set Accuracy: Model v1 vs. Flat Average (72 Unseen Cars)')
plt.legend()
plt.tight_layout()
plt.savefig('test_fit_chart.png', dpi=300)