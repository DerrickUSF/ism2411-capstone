"""ISM2411 Capstone - Shipping & Delivery Analysis
Author: Derrick Ayala
Date: December 10, 2026
Business questions: Which carrier is most reliable? Which warehouse has the
longest late shipments? Which carrier has the highest net freight cost per
shipment? How does lateness vary by product category?
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# -- 1. LOAD --
root = Path(__file__).resolve().parent
(root / 'charts').mkdir(exist_ok=True)
df = pd.read_csv(root / 'data/capstone_shipments.csv')
print('Raw shape:', df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe(include='all'))

# -- 2. CLEAN --
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
# Remove exact duplicate shipments so they cannot inflate counts or costs.
df = df.drop_duplicates().copy()
# Preserve shipments with unknown dates for non-date analyses; never invent dates.
df['ship_date'] = df['ship_date'].apply(lambda x: pd.to_datetime(x, errors='coerce'))
# Convert currency text to numbers; negative freight costs may be credits/refunds,
# so retain them as recorded adjustments rather than treating them as errors.
for col in ['order_value', 'freight_cost']:
    df[col] = pd.to_numeric(df[col].str.replace(r'[$,]', '', regex=True), errors='coerce')
# Label unknown warehouse explicitly; leave missing actual days unknown to avoid
# biasing delivery performance by assuming an on-time or late outcome.
df['warehouse'] = df['warehouse'].fillna('Unknown')
# Normalize case and whitespace, then correct the remaining carrier misspelling.
df['carrier'] = df['carrier'].str.strip().str.replace(r'\s+', ' ', regex=True).str.title()
print(df['carrier'].value_counts())
df['carrier'] = df['carrier'].replace({'Costal Express': 'Coastal Express'})
# Zero units cannot establish a meaningful unit count; 9999 is a clear outlier
# (next highest is 499). Keep the shipments for delivery/cost analysis.
df.loc[df['units'].isin([0, 9999]), 'units'] = float('nan')
print('Clean shape:', df.shape)
print(df.isna().sum())

# -- 3. DERIVED COLUMNS --
df['delay_days'] = df['actual_days'] - df['promised_days']
df['is_late'] = df['delay_days'].gt(0).where(df['actual_days'].notna())
df['month'] = df['ship_date'].dt.month

# -- 4. DESCRIPTIVE SUMMARY --
print(df.describe())
print('Known delivery outcomes:', df['is_late'].count())
print('Late rate:', df['is_late'].mean())
print('Net freight cost:', df['freight_cost'].sum())

def chart(s, title, xlabel, filename):
    ax = s.plot.barh(figsize=(8, 3.3))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(s.index.name.replace('_', ' ').title())
    ax.bar_label(ax.containers[0], fmt='%.2f', padding=3, fontsize=8)
    ax.margins(x=.18)
    plt.tight_layout()
    plt.savefig(root / 'charts' / filename, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

# -- 5. BUSINESS QUESTION 1 --
# Which carrier has the lowest observed late delivery rate?
carrier = df.groupby('carrier')['is_late'].agg(['mean', 'count'])
late = (carrier['mean'] * 100).sort_values()
print('Carrier late rates (%):\n', late)
chart(late, 'Late shipment rate by carrier', 'Late shipments (%)', 'q1_carrier_lateness.png')

# Coastal Express has 7.55% late deliveries versus 38.26% for Gulf Parcel.

# -- 6. BUSINESS QUESTION 2 --
# Which warehouse has the longest average delay among late shipments?
warehouse = df[(df['delay_days'] > 0) & (df['warehouse'] != 'Unknown')].groupby('warehouse')['delay_days'].mean().sort_values()
print('Average days late by warehouse:\n', warehouse)
chart(warehouse, 'Average delay among late shipments', 'Days beyond promise', 'q2_warehouse_delays.png')

# Charlotte averages 3.61 days late versus 3.35 for Atlanta.

# -- 7. BUSINESS QUESTION 3 --
# Which carrier has the highest net freight cost per shipment?
cost = df.groupby('carrier')['freight_cost'].mean().sort_values()
print('Net freight cost per shipment:\n', cost)
chart(cost, 'Average net freight cost by carrier', 'USD per shipment', 'q3_carrier_cost.png')

# Coastal Express costs $76.18 per shipment versus $45.07 for Swift Line Freight.

# -- 7A. BUSINESS QUESTION 4 --
# Which product categories have the highest observed late shipment rates?
category = (df.groupby('product_category')['is_late'].mean()*100).sort_values()
print('Category late rates (%):\n', category)
chart(category, 'Late shipment rate by product category', 'Late shipments (%)', 'q4_category_lateness.png')

# Category rates are close: 20.15% for Home Goods to 21.39% for Health & Beauty.

# -- 8. SAVE CLEAN DATA --
df.to_csv(root / 'data/clean_data.csv', index=False)
print('Capstone complete.')
