import asyncio
import sys
import os
import json
sys.path.append(os.getcwd())

# Mock environment variables if needed
from dotenv import load_dotenv
load_dotenv()

from agents.mmm_orchestrator import run_agentic_mmm_analysis
from database.models import db, Company

# Get company ID (assuming 1 if it exists)
session = db.get_session()
company = session.query(Company).first()
session.close()

if not company:
    print("No company found.")
    sys.exit(1)

print(f"Running for Company ID: {company.id}")

async def run():
    try:
        result = await run_agentic_mmm_analysis(company.id)
        print("Analysis Successful!")
        print(json.dumps(result, indent=2, default=str))
    except Exception as e:
        print(f"Error running analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(run())
