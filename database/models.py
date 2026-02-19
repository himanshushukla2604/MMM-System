# database/models.py
"""
Complete Database Schema for MMM System
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey, JSON, Boolean, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session
from datetime import datetime
from typing import Optional, List, Dict, Any
import os

Base = declarative_base()

# ============================================================================
# CORE MODELS
# ============================================================================

class Company(Base):
    """Company/Client table"""
    __tablename__ = "companies"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(200), nullable=False, unique=True)
    industry = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    campaigns = relationship("Campaign", back_populates="company", cascade="all, delete-orphan")
    models = relationship("MMMModel", back_populates="company", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Company(id={self.id}, name='{self.name}')>"

class Channel(Base):
    """Marketing channels (TV, Digital, Radio, etc.)"""
    __tablename__ = "channels"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)
    channel_type = Column(String(50))  # 'digital', 'traditional', 'social'
    has_impressions = Column(Boolean, default=False)  # Does this channel track impressions?
    has_clicks = Column(Boolean, default=False)  # Does this channel track clicks?
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    campaign_data = relationship("CampaignData", back_populates="channel")
    
    def __repr__(self):
        return f"<Channel(id={self.id}, name='{self.name}')>"

class Campaign(Base):
    """Marketing campaigns"""
    __tablename__ = "campaigns"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    name = Column(String(200), nullable=False)
    description = Column(Text)
    start_date = Column(String(50))
    end_date = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    company = relationship("Company", back_populates="campaigns")
    campaign_data = relationship("CampaignData", back_populates="campaign", cascade="all, delete-orphan")
    
    # Indexes
    __table_args__ = (
        Index('idx_campaign_company', 'company_id'),
    )
    
    def __repr__(self):
        return f"<Campaign(id={self.id}, name='{self.name}')>"

class CampaignData(Base):
    """Daily marketing data - the main fact table"""
    __tablename__ = "campaign_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(Integer, ForeignKey("campaigns.id"), nullable=False)
    channel_id = Column(Integer, ForeignKey("channels.id"), nullable=False)
    
    # Core fields based on your schema
    date = Column(String(50), nullable=False)
    spend = Column(Float, default=0.0)
    impressions = Column(Float, default=0.0)  # 0 if channel doesn't track
    clicks = Column(Float, default=0.0)  # 0 if channel doesn't track
    conversions = Column(Float, default=0.0)  # Sales/Results
    
    # Calculated fields
    ctr = Column(Float)  # Click-through rate (clicks/impressions)
    cpc = Column(Float)  # Cost per click
    cpa = Column(Float)  # Cost per acquisition
    roas = Column(Float)  # Return on ad spend
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    campaign = relationship("Campaign", back_populates="campaign_data")
    channel = relationship("Channel", back_populates="campaign_data")
    
    # Indexes for fast queries
    __table_args__ = (
        Index('idx_campaign_date', 'campaign_id', 'date'),
        Index('idx_channel_date', 'channel_id', 'date'),
        Index('idx_date', 'date'),
    )
    
    def __repr__(self):
        return f"<CampaignData(id={self.id}, date='{self.date}', spend={self.spend})>"

class MMMModel(Base):
    """Trained MMM models"""
    __tablename__ = "mmm_models"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    
    model_name = Column(String(100))  # Ridge, XGBoost, Bayesian
    model_type = Column(String(50))  # 'mmm', 'attribution'
    trained_at = Column(DateTime, default=datetime.utcnow)
    
    # Training info
    data_start_date = Column(String(50))
    data_end_date = Column(String(50))
    training_rows = Column(Integer)
    
    # Performance metrics
    r2_score = Column(Float)
    rmse = Column(Float)
    mape = Column(Float)
    
    # Model artifacts (stored as JSON)
    coefficients = Column(JSON)  # Channel coefficients
    feature_importance = Column(JSON)  # For tree-based models
    attribution = Column(JSON)  # Channel attribution %
    roi_metrics = Column(JSON)  # ROI per channel
    predictions = Column(JSON)  # Sample predictions
    
    # Model selection info
    selected_by = Column(String(50))  # 'auto', 'manual', 'llm'
    selection_reason = Column(Text)  # Why this model was chosen
    
    is_active = Column(Boolean, default=True)
    
    # Relationships
    company = relationship("Company", back_populates="models")
    
    # Indexes
    __table_args__ = (
        Index('idx_company_active', 'company_id', 'is_active'),
    )
    
    def __repr__(self):
        return f"<MMMModel(id={self.id}, model_name='{self.model_name}', r2={self.r2_score})>"

class DriftReport(Base):
    """Data drift detection reports"""
    __tablename__ = "drift_reports"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"))
    detected_at = Column(DateTime, default=datetime.utcnow)
    
    # Drift metrics
    severity = Column(String(50))  # 'none', 'low', 'medium', 'high', 'critical'
    max_drift_pct = Column(Float)
    affected_channels = Column(JSON)  # List of channels with drift
    drift_details = Column(JSON)  # Detailed drift metrics per channel
    
    # Actions taken
    retrain_triggered = Column(Boolean, default=False)
    new_model_id = Column(Integer, ForeignKey("mmm_models.id"), nullable=True)
    
    def __repr__(self):
        return f"<DriftReport(id={self.id}, severity='{self.severity}')>"

class DailyTarget(Base):
    """Daily aggregated target variable (e.g., total conversions)"""
    __tablename__ = "daily_targets"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    date = Column(String(50), nullable=False)
    conversions = Column(Float, default=0.0)
    
    # Indexes
    __table_args__ = (
        Index('idx_target_date', 'company_id', 'date', unique=True),
    )
    
    def __repr__(self):
        return f"<DailyTarget(date='{self.date}', conversions={self.conversions})>"

# ============================================================================
# DATABASE MANAGER
# ============================================================================

class DatabaseManager:
    """Manages all database operations"""
    
    def __init__(self, database_url: str = None):
        # Use environment variable if not already set
        if database_url is None:
            database_url = os.getenv("DATABASE_URL")

        # Handle relative SQLite paths to ensure consistency
        if database_url and database_url.startswith("sqlite:///"):
            path = database_url.replace("sqlite:///", "")
            if not os.path.isabs(path):
                # Calculate project root (assuming models.py is in database/ subdir)
                current_dir = os.path.dirname(os.path.abspath(__file__))
                project_root = os.path.dirname(current_dir)
                
                # If path is just 'mmm_system.db', put it in project root
                if path == "mmm_system.db":
                    db_path = os.path.join(project_root, "mmm_system.db")
                else:
                    # Otherwise resolve relative to project root
                    db_path = os.path.join(project_root, path)
                    
                database_url = f"sqlite:///{db_path}"
                print(f"Resolved Database URL: {database_url}")
        
        # Default if nothing set
        if database_url is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            db_path = os.path.join(project_root, "mmm_system.db")
            database_url = f"sqlite:///{db_path}"

        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        
        # Create all tables
        Base.metadata.create_all(self.engine)
        
        # Initialize default channels
        self._initialize_default_channels()
    
    def get_session(self) -> Session:
        """Get new database session"""
        return self.SessionLocal()
    
    def _initialize_default_channels(self):
        """Create default marketing channels"""
        session = self.get_session()
        try:
            # Check if channels exist
            if session.query(Channel).count() > 0:
                return
            
            default_channels = [
                # Digital channels (have impressions and clicks)
                Channel(name="Google Search", channel_type="digital", has_impressions=True, has_clicks=True),
                Channel(name="Facebook Ads", channel_type="social", has_impressions=True, has_clicks=True),
                Channel(name="Instagram Ads", channel_type="social", has_impressions=True, has_clicks=True),
                Channel(name="LinkedIn Ads", channel_type="social", has_impressions=True, has_clicks=True),
                Channel(name="Display Ads", channel_type="digital", has_impressions=True, has_clicks=True),
                Channel(name="YouTube Ads", channel_type="digital", has_impressions=True, has_clicks=True),
                
                # Traditional channels (no impressions/clicks tracking)
                Channel(name="TV", channel_type="traditional", has_impressions=False, has_clicks=False),
                Channel(name="Radio", channel_type="traditional", has_impressions=False, has_clicks=False),
                Channel(name="Print", channel_type="traditional", has_impressions=False, has_clicks=False),
                Channel(name="Outdoor", channel_type="traditional", has_impressions=False, has_clicks=False),
                
                # Email
                Channel(name="Email", channel_type="digital", has_impressions=True, has_clicks=True),
            ]
            
            session.add_all(default_channels)
            session.commit()
            print(f"✓ Initialized {len(default_channels)} default channels")
            
        except Exception as e:
            session.rollback()
            print(f"Error initializing channels: {e}")
        finally:
            session.close()
    
    def create_company(self, name: str, industry: str = None) -> Company:
        """Create a new company"""
        session = self.get_session()
        try:
            company = Company(name=name, industry=industry)
            session.add(company)
            session.commit()
            session.refresh(company)
            return company
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
    
    def create_campaign(self, company_id: int, name: str, 
                       description: str = None) -> Campaign:
        """Create a new campaign"""
        session = self.get_session()
        try:
            campaign = Campaign(
                company_id=company_id,
                name=name,
                description=description
            )
            session.add(campaign)
            session.commit()
            session.refresh(campaign)
            return campaign
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
    
    def bulk_insert_campaign_data(self, data_records: List[Dict[str, Any]]):
        """Bulk insert campaign data for performance"""
        session = self.get_session()
        try:
            # Calculate derived metrics
            for record in data_records:
                impressions = record.get('impressions', 0)
                clicks = record.get('clicks', 0)
                spend = record.get('spend', 0)
                conversions = record.get('conversions', 0)
                
                # CTR = clicks / impressions
                record['ctr'] = (clicks / impressions * 100) if impressions > 0 else 0
                
                # CPC = spend / clicks
                record['cpc'] = (spend / clicks) if clicks > 0 else 0
                
                # CPA = spend / conversions
                record['cpa'] = (spend / conversions) if conversions > 0 else 0
                
                # ROAS = conversions / spend (assuming conversions = revenue)
                record['roas'] = (conversions / spend) if spend > 0 else 0
            
            # Bulk insert
            session.bulk_insert_mappings(CampaignData, data_records)
            session.commit()
            
            return len(data_records)
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
    
    def get_campaign_data(self, campaign_id: int, 
                         start_date: str = None, 
                         end_date: str = None) -> List[CampaignData]:
        """Get campaign data with optional date filtering"""
        session = self.get_session()
        try:
            query = session.query(CampaignData).filter(
                CampaignData.campaign_id == campaign_id
            )
            
            if start_date:
                query = query.filter(CampaignData.date >= start_date)
            if end_date:
                query = query.filter(CampaignData.date <= end_date)
            
            return query.order_by(CampaignData.date).all()
        finally:
            session.close()
    
    def bulk_insert_daily_targets(self, targets: List[Dict[str, Any]]):
        """Bulk insert daily target data"""
        session = self.get_session()
        try:
            # Upsert logic or just insert (assuming clean slate)
            for t in targets:
                # Check if exists
                existing = session.query(DailyTarget).filter_by(
                    company_id=t['company_id'],
                    date=t['date']
                ).first()
                
                if existing:
                    existing.conversions = t['conversions']
                else:
                    new_target = DailyTarget(
                        company_id=t['company_id'],
                        date=t['date'],
                        conversions=t['conversions']
                    )
                    session.add(new_target)
            session.commit()
            return len(targets)
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_company_aggregate_data(self, company_id: int) -> List[Dict[str, Any]]:
        """Get aggregated data joined with daily targets"""
        session = self.get_session()
        try:
            from sqlalchemy import func
            
            # 1. Get Media Data (Campaign Data aggregated by Date/Channel)
            media_results = session.query(
                CampaignData.date,
                Channel.name.label('channel_name'),
                func.sum(CampaignData.spend).label('total_spend'),
                func.sum(CampaignData.impressions).label('total_impressions'),
                func.sum(CampaignData.clicks).label('total_clicks')
            ).join(
                Campaign, CampaignData.campaign_id == Campaign.id
            ).join(
                Channel, CampaignData.channel_id == Channel.id
            ).filter(
                Campaign.company_id == company_id
            ).group_by(
                CampaignData.date, Channel.name
            ).all()
            
            # 2. Get Target Data (Daily Conversions)
            targets = session.query(DailyTarget).filter(
                DailyTarget.company_id == company_id
            ).all()
            target_map = {t.date: t.conversions for t in targets}
            
            # 3. Join
            data = []
            for r in media_results:
                date = r.date
                daily_conversion = target_map.get(date, 0.0)
                
                data.append({
                    'date': date,
                    'channel': r.channel_name,
                    'spend': float(r.total_spend) if r.total_spend is not None else 0.0,
                    'impressions': float(r.total_impressions) if r.total_impressions is not None else 0.0,
                    'clicks': float(r.total_clicks) if r.total_clicks is not None else 0.0,
                    'conversions': 0.0, # Channel-level conversions are unknown/irrelevant for MMM input X
                    'daily_conversion_target': float(daily_conversion) # This is y
                })
            
            # Sort by date
            data.sort(key=lambda x: x['date'])
            
            return data
        finally:
            session.close()

# Global instance
db = DatabaseManager()