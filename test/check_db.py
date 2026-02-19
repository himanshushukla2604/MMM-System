import sys
import os
sys.path.append(os.getcwd())
from database.models import db, CampaignData, DailyTarget

session = db.get_session()
try:
    media_count = session.query(CampaignData).count()
    target_count = session.query(DailyTarget).count()
    print(f"Media Rows: {media_count}")
    print(f"Target Rows: {target_count}")
    
    if media_count > 0:
        first_media = session.query(CampaignData).first()
        print(f"Sample Media: {first_media.__dict__}")
        
    if target_count > 0:
        first_target = session.query(DailyTarget).first()
        print(f"Sample Target: {first_target}")
        
except Exception as e:
    print(f"Error: {e}")
finally:
    session.close()
