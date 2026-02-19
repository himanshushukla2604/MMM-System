import pandas as pd
import numpy as np

np.random.seed(42)

# Date range (2 years daily)
dates = pd.date_range(start="2024-01-01", end="2025-12-31", freq="D")

channels = {
    "Meta": {"cpm": 120, "ctr": 0.012, "cvr": 0.06},
    "Google_Search": {"cpm": 200, "ctr": 0.04, "cvr": 0.10},
    "Google_Display": {"cpm": 80, "ctr": 0.006, "cvr": 0.04},
    "YouTube": {"cpm": 150, "ctr": 0.009, "cvr": 0.05},
    "Affiliate": {"cpm": 50, "ctr": 0.02, "cvr": 0.12},
}

data = []

for date in dates:
    seasonality = 1 + 0.2 * np.sin(2 * np.pi * date.dayofyear / 365)

    for channel, params in channels.items():
        spend = np.random.uniform(500, 5000) * seasonality

        impressions = (spend / params["cpm"]) * 1000
        impressions *= np.random.uniform(0.9, 1.1)

        clicks = impressions * params["ctr"] * np.random.uniform(0.9, 1.1)
        conversions = clicks * params["cvr"] * np.random.uniform(0.85, 1.15)

        data.append({
            "date": date,
            "channel": channel,
            "spend": round(spend, 2),
            "impressions": int(impressions),
            "clicks": int(clicks),
            "conversions": int(conversions) # Only needed temporarily for aggregation
        })

df = pd.DataFrame(data)

# 1. Generate Media Data (Dataset 1)
# Contains: date, channel, spend, impressions, clicks
media_df = df[["date", "channel", "spend", "impressions", "clicks"]]
media_df.to_csv("mmm_media_data.csv", index=False)
print("✅ Generated 'mmm_media_data.csv' (Media Variables)")

# 2. Generate Target Data (Dataset 2)
# Contains: date, conversions (aggregated daily total)
target_df = df.groupby("date")["conversions"].sum().reset_index()
target_df.to_csv("mmm_target_data.csv", index=False)
print("✅ Generated 'mmm_target_data.csv' (Daily Target Variable)")

print("\nSample Media Data:")
print(media_df.head())
print("\nSample Target Data:")
print(target_df.head())
