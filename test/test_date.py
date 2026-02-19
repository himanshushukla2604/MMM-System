
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data(start_date='2024-01-01', weeks=52):
    """
    Generate realistic marketing campaign data
    
    Schema: date, channel, spend, impressions, clicks, conversions
    """
    
    np.random.seed(42)
    
    # Define channels with their characteristics
    channels = {
        # Digital channels (have impressions and clicks)
        'Google Search': {
            'type': 'digital',
            'avg_spend': 1500,
            'ctr': 0.05,  # 5% click-through rate
            'conversion_rate': 0.04,  # 4% of clicks convert
            'has_impressions': True
        },
        'Facebook Ads': {
            'type': 'digital',
            'avg_spend': 1200,
            'ctr': 0.03,
            'conversion_rate': 0.03,
            'has_impressions': True
        },
        'Instagram Ads': {
            'type': 'digital',
            'avg_spend': 800,
            'ctr': 0.04,
            'conversion_rate': 0.035,
            'has_impressions': True
        },
        'LinkedIn Ads': {
            'type': 'digital',
            'avg_spend': 600,
            'ctr': 0.02,
            'conversion_rate': 0.05,
            'has_impressions': True
        },
        'Display Ads': {
            'type': 'digital',
            'avg_spend': 1000,
            'ctr': 0.015,
            'conversion_rate': 0.02,
            'has_impressions': True
        },
        
        # Traditional channels (no impressions/clicks)
        'TV': {
            'type': 'traditional',
            'avg_spend': 5000,
            'conversion_rate': 0.04,  # Based on spend alone
            'has_impressions': False
        },
        'Radio': {
            'type': 'traditional',
            'avg_spend': 2000,
            'conversion_rate': 0.03,
            'has_impressions': False
        },
        'Print': {
            'type': 'traditional',
            'avg_spend': 1500,
            'conversion_rate': 0.025,
            'has_impressions': False
        }
    }
    
    # Generate data
    records = []
    start = datetime.strptime(start_date, '%Y-%m-%d')
    
    for week in range(weeks):
        current_date = start + timedelta(weeks=week)
        date_str = current_date.strftime('%Y-%m-%d')
        
        # Add seasonality (higher in Q4)
        month = current_date.month
        seasonal_factor = 1.3 if month in [11, 12] else 1.0
        
        for channel_name, config in channels.items():
            # Randomize spend around average
            spend = config['avg_spend'] * seasonal_factor * np.random.uniform(0.8, 1.2)
            
            if config['has_impressions']:
                # Digital channel
                # Impressions based on spend (CPM model)
                cpm = 10  # $10 per 1000 impressions
                impressions = (spend / cpm) * 1000 * np.random.uniform(0.9, 1.1)
                
                # Clicks based on CTR
                clicks = impressions * config['ctr'] * np.random.uniform(0.8, 1.2)
                
                # Conversions based on clicks
                conversions = clicks * config['conversion_rate'] * np.random.uniform(0.8, 1.2)
                
            else:
                # Traditional channel (no impressions/clicks tracking)
                impressions = 0
                clicks = 0
                
                # Conversions based directly on spend
                conversions = spend * config['conversion_rate'] * np.random.uniform(0.8, 1.2)
            
            records.append({
                'date': date_str,
                'channel': channel_name,
                'spend': round(spend, 2),
                'impressions': int(impressions),
                'clicks': int(clicks),
                'conversions': int(conversions)
            })
    
    df = pd.DataFrame(records)
    return df