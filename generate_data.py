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

        data.append([
            date,
            channel,
            round(spend, 2),
            int(impressions),
            int(clicks),
            int(conversions)
        ])

df = pd.DataFrame(
    data,
    columns=["date", "channel", "spend", "impressions", "clicks", "conversions"]
)

# Save
df.to_csv("mmm_sample_data_years.csv", index=False)

df.head()
