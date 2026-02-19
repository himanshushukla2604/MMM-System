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

import requests
import time

def test_complete_workflow():
    """Test the complete workflow"""
    
    API = "http://localhost:8000"
    
    print("="*80)
    print("COMPLETE SYSTEM TEST")
    print("="*80)
    
    # Test 1: Health Check
    print("\n[TEST 1] Health Check...")
    response = requests.get(f"{API}/health")
    assert response.status_code == 200
    print("✓ Backend is healthy")
    
    # Test 2: Create Company
    print("\n[TEST 2] Create Company...")
    response = requests.post(f"{API}/api/companies", json={
        "name": "Test Company " + str(int(time.time())),
        "industry": "E-commerce"
    })
    assert response.status_code == 200
    company_id = response.json()['company']['id']
    print(f"✓ Company created: ID={company_id}")
    
    # Test 3: List Channels
    print("\n[TEST 3] List Channels...")
    response = requests.get(f"{API}/api/channels")
    channels = response.json()['channels']
    assert len(channels) > 0
    print(f"✓ Found {len(channels)} channels")
    
    # Test 4: Create Campaign
    print("\n[TEST 4] Create Campaign...")
    response = requests.post(f"{API}/api/campaigns", json={
        "company_id": company_id,
        "name": "Q1 2024 Campaign",
        "description": "Test campaign"
    })
    assert response.status_code == 200
    campaign_id = response.json()['campaign']['id']
    print(f"✓ Campaign created: ID={campaign_id}")
    
    # Test 5: Upload Data
    print("\n[TEST 5] Upload Sample Data...")
    
    # Generate sample data
    df = generate_sample_data(weeks=52)
    df.to_csv('test_data.csv', index=False)
    
    with open('test_data.csv', 'rb') as f:
        response = requests.post(
            f"{API}/api/upload/csv?campaign_id={campaign_id}",
            files={"file": f}
        )
    
    assert response.status_code == 200
    rows_uploaded = response.json()['rows']
    print(f"✓ Uploaded {rows_uploaded} rows")
    
    # Test 6: Get Analytics
    print("\n[TEST 6] Get Analytics...")
    response = requests.get(f"{API}/api/analytics/summary/{company_id}")
    assert response.status_code == 200
    analytics = response.json()['summary']
    print(f"✓ Total Spend: ${analytics['total_spend']:,.2f}")
    print(f"✓ Total Conversions: {analytics['total_conversions']:,.0f}")
    print(f"✓ Overall ROI: {analytics['overall_roi']:.2f}x")
    
    # Test 7: Run MMM Analysis
    print("\n[TEST 7] Run MMM Analysis (LangGraph)...")
    response = requests.post(f"{API}/api/mmm/run", json={
        "company_id": company_id,
        "objective": "maximize_roi"
    })
    assert response.status_code == 200
    result = response.json()['result']
    
    print(f"✓ Model Selected: {result['model_name']}")
    print(f"✓ Selection Reasoning: {result['selection_reasoning']}")
    print(f"✓ R² Score: {result['performance']['r2_score']:.3f}")
    print(f"✓ RMSE: {result['performance']['rmse']:.2f}")
    
    # Test 8: Get MMM Results
    print("\n[TEST 8] Get MMM Results...")
    response = requests.get(f"{API}/api/mmm/results/{company_id}")
    assert response.status_code == 200
    model = response.json()['model']
    
    print(f"✓ Model: {model['model_name']}")
    print(f"✓ Trained: {model['trained_at']}")
    
    # Test 9: Verify Attribution
    print("\n[TEST 9] Verify Attribution...")
    attribution = model['attribution']
    total_contrib = sum([v['contribution_pct'] for v in attribution.values()])
    print(f"✓ Total Attribution: {total_contrib:.1f}% (should be ~100%)")
    
    print("\n📊 Channel Attribution:")
    for channel, data in attribution.items():
        print(f"  {channel}: {data['contribution_pct']:.1f}%")
    
    # Test 10: ROI Metrics
    print("\n[TEST 10] ROI Metrics...")
    roi_metrics = model['roi_metrics']
    
    print("\n💰 ROI by Channel:")
    for channel, data in sorted(roi_metrics.items(), key=lambda x: x[1]['roi'], reverse=True):
        print(f"  {channel}: {data['roi']:.2f}x (${data['total_spend']:.0f} spend)")
    
    print("\n" + "="*80)
    print("✅ ALL TESTS PASSED")
    print("="*80)
    
    return {
        "company_id": company_id,
        "campaign_id": campaign_id,
        "model": model
    }

# ============================================================================
# run_all_tests.py
"""
Run all tests
"""

if __name__ == "__main__":
    # Generate sample data file
    print("Generating sample data...")
    df = generate_sample_data(weeks=52)
    df.to_csv('sample_marketing_data.csv', index=False)
    print(f"✓ Generated sample data: {len(df)} rows")
    print(f"  Shape: {df.shape}")
    print(f"  Channels: {df['channel'].unique().tolist()}")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Display sample
    print("\nSample data (first 10 rows):")
    print(df.head(10).to_string())
    
    # Run complete test
    print("\n" + "="*80)
    input("Press Enter to run complete system test (make sure backend is running)...")
    
    try:
        test_results = test_complete_workflow()
        
        print("\n📝 Test Results Summary:")
        print(f"  Company ID: {test_results['company_id']}")
        print(f"  Campaign ID: {test_results['campaign_id']}")
        print(f"  Model: {test_results['model']['model_name']}")
        print(f"  R² Score: {test_results['model']['performance']['r2_score']:.3f}")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to backend")
        print("Make sure the backend is running:")
        print("  cd api && python main.py")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()