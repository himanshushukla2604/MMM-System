# api/main.py - UPDATED with Agentic Workflow
"""
FastAPI Backend with Agentic MMM using Groq + SQL
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import pandas as pd
import io
import uvicorn
from datetime import datetime
import asyncio
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path="../.env")
import json

# Import database and agentic orchestrator
import sys
sys.path.append('..')
from database.models import db, Company, Campaign, Channel, CampaignData, MMMModel
from agents.mmm_orchestrator import run_agentic_mmm_analysis

print(f"API STARTUP - DB URL: {db.engine.url}")

app = FastAPI(
    title="Agentic MMM System API",
    version="5.0.0",
    description="Marketing Mix Modeling with AI-Driven Model Selection (Groq + SQL)"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class CompanyCreate(BaseModel):
    name: str
    industry: Optional[str] = None

class CampaignCreate(BaseModel):
    company_id: int
    name: str
    description: Optional[str] = None

class RunAgenticMMMRequest(BaseModel):
    company_id: int

# ============================================================================
# ROOT & HEALTH
# ============================================================================

@app.get("/")
async def root():
    return {
        "message": "Agentic MMM System API v5.0",
        "status": "operational",
        "features": [
            "🤖 AI-driven model selection (Groq)",
            "🔄 Adaptive workflow with refinement",
            "💾 SQL database storage",
            "📊 Multi-channel attribution",
            "🎯 Business recommendations"
        ],
        "workflow": "Data Analysis → AI Planning → Model Execution → AI Evaluation → Refinement (if needed) → Final Recommendations",
        "endpoints": {
            "companies": "/api/companies",
            "campaigns": "/api/campaigns",
            "channels": "/api/channels",
            "upload": "/api/upload/csv",
            "mmm": "/api/mmm/run-agentic",
            "results": "/api/mmm/results"
        }
    }

@app.get("/health")
async def health_check():
    """Health check"""
    session = db.get_session()
    try:
        session.execute("SELECT 1")
        db_status = "healthy"
    except:
        db_status = "unhealthy"
    finally:
        session.close()
    
    return {
        "status": "ok" if db_status == "healthy" else "degraded",
        "database": db_status,
        "ai": "groq",
        "timestamp": datetime.now().isoformat()
    }

# ============================================================================
# COMPANY MANAGEMENT (same as before)
# ============================================================================

@app.post("/api/companies")
async def create_company(company: CompanyCreate):
    """Create a new company"""
    try:
        new_company = db.create_company(company.name, company.industry)
        return {
            "success": True,
            "company": {
                "id": new_company.id,
                "name": new_company.name,
                "industry": new_company.industry,
                "created_at": new_company.created_at.isoformat()
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/companies")
async def list_companies():
    """List all companies"""
    session = db.get_session()
    try:
        companies = session.query(Company).filter_by(is_active=True).all()
        return {
            "success": True,
            "companies": [
                {
                    "id": c.id,
                    "name": c.name,
                    "industry": c.industry,
                    "created_at": c.created_at.isoformat() if hasattr(c.created_at, 'isoformat') else str(c.created_at)
                }
                for c in companies
            ]
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error listing companies: {str(e)}")
    finally:
        session.close()

# ============================================================================
# CAMPAIGN MANAGEMENT
# ============================================================================

@app.post("/api/campaigns")
async def create_campaign(campaign: CampaignCreate):
    """Create a new campaign"""
    try:
        new_campaign = db.create_campaign(
            campaign.company_id,
            campaign.name,
            campaign.description
        )
        return {
            "success": True,
            "campaign": {
                "id": new_campaign.id,
                "company_id": new_campaign.company_id,
                "name": new_campaign.name,
                "created_at": new_campaign.created_at.isoformat()
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# CHANNELS
# ============================================================================

@app.get("/api/channels")
async def list_channels():
    """List all available channels"""
    session = db.get_session()
    try:
        channels = session.query(Channel).all()
        return {
            "success": True,
            "channels": [
                {
                    "id": c.id,
                    "name": c.name,
                    "type": c.channel_type,
                    "has_impressions": c.has_impressions,
                    "has_clicks": c.has_clicks
                }
                for c in channels
            ]
        }
    finally:
        session.close()

# ============================================================================
# DATA UPLOAD
# ============================================================================

from database.models import db, Company, Campaign, Channel, CampaignData, MMMModel, DailyTarget

# ... (imports remain)

# ============================================================================
# DATA UPLOAD
# ============================================================================

@app.post("/api/upload/media")
async def upload_media_data(
    file: UploadFile = File(...),
    company_id: Optional[int] = None
):
    """Upload MEdia Data (Dataset 1): date, channel, spend, impressions, clicks"""
    try:
        session = db.get_session()
        try:
            if company_id is None:
                raise HTTPException(status_code=400, detail="company_id is required")
            
            # Check for existing campaign or create default
            campaign = session.query(Campaign).filter_by(
                company_id=company_id, 
                name="Default Campaign"
            ).first()
            
            if not campaign:
                campaign = Campaign(
                    company_id=company_id, 
                    name="Default Campaign",
                    description="Auto-created by upload"
                )
                session.add(campaign)
                session.commit()
                session.refresh(campaign)
            
            campaign_id = campaign.id
            
            # Read CSV
            contents = await file.read()
            df = pd.read_csv(io.BytesIO(contents))
            
            # Validate columns
            required_cols = ['date', 'channel', 'spend']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing required columns: {missing_cols}"
                )
            
            # Add missing optional columns
            if 'impressions' not in df.columns:
                df['impressions'] = 0
            if 'clicks' not in df.columns:
                df['clicks'] = 0
            
            # Get channel IDs
            existing_channels = session.query(Channel).all()
            channel_map = {c.name: c.id for c in existing_channels}
            
            # Identify and create new channels
            unique_csv_channels = df['channel'].unique()
            new_channels_created = False
            
            for channel_name in unique_csv_channels:
                if channel_name not in channel_map:
                    print(f"  ✨ Auto-creating new channel: {channel_name}")
                    new_channel = Channel(
                        name=channel_name,
                        channel_type='digital',
                        has_impressions=True,
                        has_clicks=True
                    )
                    session.add(new_channel)
                    new_channels_created = True
            
            if new_channels_created:
                session.commit()
                existing_channels = session.query(Channel).all()
                channel_map = {c.name: c.id for c in existing_channels}

            # Prepare records
            records = []
            for _, row in df.iterrows():
                channel_name = row['channel']
                if channel_name not in channel_map:
                     continue
                
                records.append({
                    'campaign_id': campaign_id,
                    'channel_id': channel_map[channel_name],
                    'date': str(row['date']),
                    'spend': float(row['spend']),
                    'impressions': float(row.get('impressions', 0)),
                    'clicks': float(row.get('clicks', 0)),
                    'conversions': 0.0 # Not used in media data
                })
            
            inserted = db.bulk_insert_campaign_data(records)
            
            return {
                "success": True,
                "message": f"Uploaded {inserted} media rows",
                "rows": inserted
            }

        finally:
            session.close()
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload/target")
async def upload_target_data(
    file: UploadFile = File(...),
    company_id: Optional[int] = None
):
    """Upload Target Data (Dataset 2): date, conversions"""
    try:
        if company_id is None:
            raise HTTPException(status_code=400, detail="company_id is required")
            
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Validate columns
        required_cols = ['date', 'conversions']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_cols}"
            )
            
        records = []
        for _, row in df.iterrows():
            records.append({
                'company_id': company_id,
                'date': str(row['date']),
                'conversions': float(row['conversions'])
            })
            
        inserted = db.bulk_insert_daily_targets(records)
        
        return {
            "success": True,
            "message": f"Uploaded {inserted} target rows",
            "rows": inserted
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# AGENTIC MMM ANALYSIS
# ============================================================================

class RunAgenticMMMRequest(BaseModel):
    company_id: int

@app.post("/api/mmm/run-agentic")
async def run_agentic_mmm(request: RunAgenticMMMRequest):
    """
    Run Agentic MMM Analysis
    
    This endpoint:
    1. Analyzes data from SQL database
    2. Uses Groq AI to select best models
    3. Runs selected models
    4. AI evaluates results
    5. Refines if needed (max 2 iterations)
    6. Generates business recommendations
    """
    try:
        company_id = request.company_id
        
        # Check if data exists
        data_list = db.get_company_aggregate_data(company_id)
        if not data_list:
            raise HTTPException(
                status_code=400,
                detail="No data found for company. Upload campaign data first."
            )
        
        print(f"REQUEST RECEIVED: Running Agentic MMM for company {company_id}")
        
        # Run agentic workflow
        result = await run_agentic_mmm_analysis(company_id)
        
        return {
            "success": True,
            "company_id": company_id,
            "workflow": "agentic",
            "result": {
                "model_name": result['best_model'],
                "performance": {
                    "r2_score": result['model_results'].get(result['best_model'], {}).get('r2'),
                    "rmse": result['model_results'].get(result['best_model'], {}).get('rmse'),
                    "mape": result['model_results'].get(result['best_model'], {}).get('mape')
                },
                "roi_metrics": result['model_results'].get(result['best_model'], {}).get('attribution', {}), 
                "model_performance": {
                    model_name: {
                        'r2': model_data.get('r2'),
                        'rmse': model_data.get('rmse'),
                        'status': model_data.get('status')
                    }
                    for model_name, model_data in result['model_results'].items()
                },
                "attribution": result['model_results'].get(result['best_model'], {}).get('attribution', {}),
                "selection": {
                    "reason": "Refer to final recommendation for detailed reasoning."
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# RESULTS
# ============================================================================

@app.get("/api/mmm/results/{company_id}")
async def get_mmm_results(company_id: int):
    """Get latest MMM analysis results"""
    session = db.get_session()
    try:
        model = session.query(MMMModel).filter_by(
            company_id=company_id,
            is_active=True
        ).order_by(MMMModel.id.desc()).first()
        
        if not model:
            return {
                "success": False,
                "message": "No active MMM model found"
            }
            
        return {
            "success": True,
            "model": {
                "id": model.id,
                "model_name": model.model_name,
                "r2_score": model.r2_score,
                "rmse": model.rmse,
                "mape": model.mape,
                "roi_metrics": model.roi_metrics,
                "attribution": model.attribution,
                "selection_reason": model.selection_reason
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()
# ============================================================================
@app.get("/api/analytics/summary/{company_id}")
async def get_analytics_summary(company_id: int):
    """Get analytics summary - Updated for Split Architecture"""
    session = db.get_session()
    try:
        from sqlalchemy import func
        
        # 1. Get Total Spend/Imps/Clicks from CampaignData
        media_totals = session.query(
            func.sum(CampaignData.spend).label('total_spend'),
            func.sum(CampaignData.impressions).label('total_impressions'),
            func.sum(CampaignData.clicks).label('total_clicks'),
            func.count(CampaignData.id).label('data_points')
        ).join(
            Campaign, CampaignData.campaign_id == Campaign.id
        ).filter(
            Campaign.company_id == company_id
        ).first()
        
        # 2. Get Total Conversions from DailyTarget
        target_totals = session.query(
            func.sum(DailyTarget.conversions).label('total_conversions')
        ).filter(
            DailyTarget.company_id == company_id
        ).first()
        
        # Handle None values
        total_spend = float(media_totals.total_spend) if media_totals and media_totals.total_spend is not None else 0.0
        total_impressions = float(media_totals.total_impressions) if media_totals and media_totals.total_impressions is not None else 0.0
        total_clicks = float(media_totals.total_clicks) if media_totals and media_totals.total_clicks is not None else 0.0
        data_points = media_totals.data_points if media_totals and media_totals.data_points is not None else 0
        
        total_conversions = float(target_totals.total_conversions) if target_totals and target_totals.total_conversions is not None else 0.0
        
        # Calculate ROI
        overall_roi = (total_conversions / total_spend) if total_spend > 0 else 0.0
        
        # 3. Channel Breakdown (Spend/Imps/Clicks only)
        channel_stats = session.query(
            Channel.name,
            func.sum(CampaignData.spend).label('spend'),
            func.sum(CampaignData.impressions).label('impressions'),
            func.sum(CampaignData.clicks).label('clicks')
        ).join(
            Channel, CampaignData.channel_id == Channel.id
        ).join(
            Campaign, CampaignData.campaign_id == Campaign.id
        ).filter(
            Campaign.company_id == company_id
        ).group_by(
            Channel.name
        ).all()
        
        channel_breakdown = []
        for c in channel_stats:
            spend = float(c.spend) if c.spend is not None else 0.0
            impressions = float(c.impressions) if c.impressions is not None else 0.0
            clicks = float(c.clicks) if c.clicks is not None else 0.0
            
            # ROI at channel level is now unknown directly
            # We can only show attributed ROI *after* modeling
            # For raw analytics, we can only show spend
            
            channel_breakdown.append({
                "channel": c.name,
                "spend": spend,
                "conversions": 0, # Not available in raw data anymore
                "impressions": impressions,
                "clicks": clicks,
                "roi": 0 # Not available
            })
            
        # 4. Monthly Trends (Spend vs Conversions)
        # Use simple string slicing for YYYY-MM aggregation since date is stored as string YYYY-MM-DD
        
        # Monthly Spend
        monthly_spend_query = session.query(
            func.substr(CampaignData.date, 1, 7).label('month'),
            func.sum(CampaignData.spend).label('spend')
        ).join(
            Campaign, CampaignData.campaign_id == Campaign.id
        ).filter(
            Campaign.company_id == company_id
        ).group_by(
            func.substr(CampaignData.date, 1, 7)
        ).all()
        
        # Monthly Conversions
        monthly_conv_query = session.query(
            func.substr(DailyTarget.date, 1, 7).label('month'),
            func.sum(DailyTarget.conversions).label('conversions')
        ).filter(
            DailyTarget.company_id == company_id
        ).group_by(
            func.substr(DailyTarget.date, 1, 7)
        ).all()
        
        # Merge into a dictionary
        monthly_data = {}
        
        for m in monthly_spend_query:
            month = m.month
            if month not in monthly_data: monthly_data[month] = {'spend': 0, 'conversions': 0}
            monthly_data[month]['spend'] = float(m.spend) if m.spend else 0.0
            
        for m in monthly_conv_query:
            month = m.month
            if month not in monthly_data: monthly_data[month] = {'spend': 0, 'conversions': 0}
            monthly_data[month]['conversions'] = float(m.conversions) if m.conversions else 0.0
            
        # Convert to list and sort
        monthly_trends = [
            {'month': k, 'spend': v['spend'], 'conversions': v['conversions']}
            for k, v in monthly_data.items()
        ]
        monthly_trends.sort(key=lambda x: x['month'])
        
        return {
            "success": True,
            "summary": {
                "total_spend": total_spend,
                "total_conversions": total_conversions,
                "total_impressions": total_impressions,
                "total_clicks": total_clicks,
                "overall_roi": overall_roi,
                "data_points": data_points,
                "channel_breakdown": channel_breakdown,
                "monthly_trends": monthly_trends
            }
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error getting analytics: {str(e)}")
    finally:
        session.close()
# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )