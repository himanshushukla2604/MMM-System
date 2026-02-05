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

print(f"🔹 API STARTUP - DB URL: {db.engine.url}")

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

@app.post("/api/upload/csv")
async def upload_csv(
    file: UploadFile = File(...),
    campaign_id: Optional[int] = None,
    company_id: Optional[int] = None
):
    """Upload campaign data from CSV"""
    try:
        session = db.get_session()
        try:
            # Handle campaign resolution
            if campaign_id is None:
                if company_id is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Either campaign_id or company_id is required"
                    )
                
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
            required_cols = ['date', 'channel', 'spend', 'conversions']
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
                        channel_type='digital',  # Default assumption
                        has_impressions=True,
                        has_clicks=True
                    )
                    session.add(new_channel)
                    new_channels_created = True
            
            if new_channels_created:
                session.commit()
                # Refresh map
                existing_channels = session.query(Channel).all()
                channel_map = {c.name: c.id for c in existing_channels}

            # Prepare records
            records = []
            for _, row in df.iterrows():
                channel_name = row['channel']
                # Channel is guaranteed to be in map now
                if channel_name not in channel_map:
                     # This should theoretically not happen after auto-creation
                     continue
                
                records.append({
                    'campaign_id': campaign_id,
                    'channel_id': channel_map[channel_name],
                    'date': str(row['date']),
                    'spend': float(row['spend']),
                    'impressions': float(row.get('impressions', 0)),
                    'clicks': float(row.get('clicks', 0)),
                    'conversions': float(row['conversions'])
                })
            
            # Use DB manager for bulk insert
            # We need to close our local session first or reuse it differently, 
            # but bulk_insert_campaign_data opens its own session.
            # To avoid conflict, we'll just use our session for everything?
            # Or just pass the IDs.
            # db.bulk_insert_campaign_data uses its own session.
            pass

        finally:
            session.close()

        # Perform bulk insert
        inserted = db.bulk_insert_campaign_data(records)
        
        return {
            "success": True,
            "message": f"Uploaded {inserted} rows",
            "campaign_id": campaign_id,
            "rows": inserted
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# AGENTIC MMM ANALYSIS
# ============================================================================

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
        
        print(f"\n🚀 Starting Agentic MMM for company {company_id}")
        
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
    """Get latest MMM results for company"""
    session = db.get_session()
    try:
        model = session.query(MMMModel).filter_by(
            company_id=company_id,
            is_active=True
        ).order_by(MMMModel.trained_at.desc()).first()
        
        if not model:
            raise HTTPException(
                status_code=404,
                detail="No MMM model found. Run analysis first."
            )
        
        return {
            "success": True,
            "model": {
                "id": model.id,
                "model_name": model.model_name,
                "trained_at": model.trained_at.isoformat(),
                "selected_by": model.selected_by,
                "performance": {
                    "r2_score": model.r2_score,
                    "rmse": model.rmse,
                    "mape": model.mape
                },
                "attribution": model.attribution,
                "roi_metrics": model.roi_metrics,
                "coefficients": model.coefficients,
                "selection": {
                    "reason": json.loads(model.selection_reason).get('reasoning') if model.selection_reason and model.selection_reason.startswith('{') else model.selection_reason or "Automated selection"
                }
            }
        }
    finally:
        session.close()

@app.get("/api/mmm/history/{company_id}")
async def get_mmm_history(company_id: int):
    """Get all MMM models for company"""
    session = db.get_session()
    try:
        models = session.query(MMMModel).filter_by(
            company_id=company_id
        ).order_by(MMMModel.trained_at.desc()).all()
        
        return {
            "success": True,
            "count": len(models),
            "models": [
                {
                    "id": m.id,
                    "model_name": m.model_name,
                    "trained_at": m.trained_at.isoformat(),
                    "r2_score": m.r2_score,
                    "selected_by": m.selected_by,
                    "is_active": m.is_active
                }
                for m in models
            ]
        }
    finally:
        session.close()

# ============================================================================
# ANALYTICS
# ============================================================================
@app.get("/api/analytics/summary/{company_id}")
async def get_analytics_summary(company_id: int):
    """Get analytics summary - FIXED VERSION"""
    session = db.get_session()
    try:
        from sqlalchemy import func
        
        # Get totals with proper null handling
        totals = session.query(
            func.sum(CampaignData.spend).label('total_spend'),
            func.sum(CampaignData.conversions).label('total_conversions'),
            func.sum(CampaignData.impressions).label('total_impressions'),
            func.sum(CampaignData.clicks).label('total_clicks'),
            func.count(CampaignData.id).label('data_points')
        ).join(
            Campaign, CampaignData.campaign_id == Campaign.id
        ).filter(
            Campaign.company_id == company_id
        ).first()
        
        # Handle None values properly
        total_spend = float(totals.total_spend) if totals.total_spend is not None else 0.0
        total_conversions = float(totals.total_conversions) if totals.total_conversions is not None else 0.0
        total_impressions = float(totals.total_impressions) if totals.total_impressions is not None else 0.0
        total_clicks = float(totals.total_clicks) if totals.total_clicks is not None else 0.0
        data_points = totals.data_points if totals.data_points is not None else 0
        
        # Calculate ROI safely
        overall_roi = (total_conversions / total_spend) if total_spend > 0 else 0.0
        
        # Get channel breakdown
        channel_stats = session.query(
            Channel.name,
            func.sum(CampaignData.spend).label('spend'),
            func.sum(CampaignData.conversions).label('conversions'),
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
        
        # Handle channel stats with null checks
        channel_breakdown = []
        for c in channel_stats:
            spend = float(c.spend) if c.spend is not None else 0.0
            conversions = float(c.conversions) if c.conversions is not None else 0.0
            impressions = float(c.impressions) if c.impressions is not None else 0.0
            clicks = float(c.clicks) if c.clicks is not None else 0.0
            roi = (conversions / spend) if spend > 0 else 0.0
            
            channel_breakdown.append({
                "channel": c.name,
                "spend": spend,
                "conversions": conversions,
                "impressions": impressions,
                "clicks": clicks,
                "roi": roi
            })
        
        return {
            "success": True,
            "summary": {
                "total_spend": total_spend,
                "total_conversions": total_conversions,
                "total_impressions": total_impressions,
                "total_clicks": total_clicks,
                "overall_roi": overall_roi,
                "data_points": data_points,
                "channel_breakdown": channel_breakdown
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