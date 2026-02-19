# agents/agentic_mmm_orchestrator.py
"""
Agentic MMM Orchestrator using LangGraph + Groq + SQL
Follows adaptive workflow pattern with AI-driven model selection
"""

from langgraph.graph import StateGraph, END
from typing import TypedDict, Dict, Any, List, Literal, Optional
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

# Import database
import sys
sys.path.append('..')
from database.models import db, Company, Campaign, Channel, CampaignData, MMMModel
from agents.mmm_models import run_ridge_mmm, run_lasso_mmm, run_xgboost_mmm, run_bayesian_mmm

# ============================================================================
# STATE DEFINITION
# ============================================================================

class AgenticMMMState(TypedDict):
    """State for agentic MMM workflow"""
    # Input
    company_id: int
    
    # Data Analysis
    data_summary: Dict[str, Any]
    
    # Agent Planning
    agent_plan: str
    models_to_run: List[str]
    
    # Model Execution
    model_results: Dict[str, Any]
    
    # Agent Evaluation
    agent_analysis: str
    needs_refinement: bool
    refinement_plan: str
    
    # Final Output
    best_model: str
    final_recommendation: str
    iteration: int

class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(CustomJSONEncoder, self).default(obj)

# ============================================================================
# GROQ API INTEGRATION
# ============================================================================

async def call_groq(prompt: str, system_message: str = None) -> str:
    """Call Groq API for AI decisions"""
    try:
        from groq import Groq
        
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("⚠️  WARNING: GROQ_API_KEY not found")
            return simulate_groq_response(prompt)
        
        client = Groq(api_key=api_key)
        
        default_system = """You are an expert Marketing Mix Modeling data scientist with deep expertise in:
- Statistical modeling and machine learning
- Marketing analytics and attribution
- Business intelligence and ROI optimization

Important: Respond ONLY with valid JSON or text as requested. 
Do not include markdown code blocks or extra formatting."""
        
        messages = [
            {"role": "system", "content": system_message or default_system},
            {"role": "user", "content": prompt}
        ]
        
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=2000
        )
        
        result = response.choices[0].message.content.strip()
        
        # Clean markdown code blocks
        if result.startswith("```json"):
            result = result.replace("```json", "").replace("```", "").strip()
        elif result.startswith("```"):
            result = result.replace("```", "").strip()
        
        return result
        
    except Exception as e:
        print(f"⚠️  Error calling Groq API: {e}")
        return simulate_groq_response(prompt)

def simulate_groq_response(prompt: str) -> str:
    """Fallback simulated responses"""
    if "Analyze this dataset" in prompt:
        return json.dumps({
            "data_assessment": "Multi-channel marketing data with varying performance patterns",
            "recommended_models": ["Ridge MMM", "XGBoost MMM"],
            "reasoning": "Ridge for interpretability, XGBoost for capturing non-linear effects",
            "expected_challenges": "Channel correlation and saturation effects"
        })
    elif "Analyze these model results" in prompt:
        return json.dumps({
            "best_model": "Ridge MMM",
            "performance_analysis": "Strong R² with interpretable coefficients",
            "concerns": [],
            "needs_refinement": False,
            "refinement_suggestions": "",
            "business_insights": "All channels show positive ROI"
        })
    else:
        return "Analysis complete."

# ============================================================================
# WORKFLOW NODES
# ============================================================================

async def analyze_data_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent analyzes data from SQL and creates strategic plan"""
    print("\n[AGENT STEP 1] Analyzing Data from Database...")
    
    company_id = state['company_id']
    
    # Get data from SQL database
    data_list = db.get_company_aggregate_data(company_id)
    
    if not data_list:
        raise ValueError(f"No data found for company {company_id}")
    
    df = pd.DataFrame(data_list)
    
    # Pivot for analysis
    # Feature Engineering: Use Spend, Impressions, and Clicks
    pivot = df.pivot_table(
        index='date',
        columns='channel',
        values=['spend', 'impressions', 'clicks'],  # Multi-metric features
        aggfunc='sum',
        fill_value=0
    )
    
    # Calculate comprehensive data summary
    channels = df['channel'].unique().tolist()
    
    # Calculate Total Conversions from Daily Targets (deduplicated by date)
    daily_conversions = df.groupby('date')['daily_conversion_target'].mean() # Since it's repeated per channel
    total_conversions = float(daily_conversions.sum())
    total_spend = float(df['spend'].sum())
    
    summary = {
        'n_rows': len(pivot),
        'n_channels': len(channels),
        'channels': channels,
        'date_range': {
            'start': df['date'].min(),
            'end': df['date'].max()
        },
        'total_spend': total_spend,
        'total_conversions': total_conversions,
        'overall_roi': float(total_conversions / total_spend) if total_spend > 0 else 0,
        'channel_stats': {}
    }

    # Channel-level statistics
    for channel in channels:
        channel_data = df[df['channel'] == channel]
        
        c_spend = float(channel_data['spend'].sum())
        c_imps = float(channel_data['impressions'].sum()) if 'impressions' in channel_data else 0
        c_clicks = float(channel_data['clicks'].sum()) if 'clicks' in channel_data else 0
        
        summary['channel_stats'][channel] = {
            'total_spend': c_spend,
            'total_impressions': c_imps,
            'total_clicks': c_clicks,
            'ctr': float(c_clicks / c_imps) if c_imps > 0 else 0,
            'avg_spend': float(channel_data['spend'].mean()),
            'roi': "Unknown (modeled later)",
            'cvr': "Unknown (modeled later)",
            'correlation_with_others': {}
        }

    summary['note'] = "Conversions are aggregated at daily level. Channel-level attribution is UNKNOWN before modeling."

    # Calculate correlations (using spend)
    for channel in channels:
        channel_spend = pivot['spend'][channel].values if 'spend' in pivot and channel in pivot['spend'] else []
        if len(channel_spend) > 1:
            for other_channel in channels:
                if other_channel != channel:
                    other_spend = pivot['spend'][other_channel].values if 'spend' in pivot and other_channel in pivot['spend'] else []
                    if len(other_spend) > 1 and len(channel_spend) == len(other_spend):
                        corr = np.corrcoef(channel_spend, other_spend)[0, 1]
                        summary['channel_stats'][channel]['correlation_with_others'][other_channel] = float(corr)
    
    # Prepare prompt for Groq
    prompt = f"""You are an expert Marketing Mix Modeling agent. Analyze this dataset and recommend a modeling strategy.
    
    DATA SUMMARY:
    {json.dumps(summary, indent=2, cls=CustomJSONEncoder)}
    
    OBJECTIVE:
    Identify the best approach to attribute the {total_conversions} total conversions to the specific channels based on their Spend, Impressions, and Clicks activity.
    
    Provide:
    1. Assessment of data sufficiency and collinearity.
    2. Which models to run? (Select from: Ridge MMM, Lasso MMM, XGBoost MMM, Bayesian MMM).
    
    Respond in JSON format:
    {{
      "data_assessment": "analysis of volume, channels, issues",
      "recommended_models": ["model1", "model2"],
      "reasoning": "why these models?",
      "expected_challenges": "issues like multicollinearity or saturation"
    }}
    """
    
    response = await call_groq(prompt)
    agent_decision = json.loads(response)
    
    print(f"\n[AGENT] Assessment: {agent_decision['data_assessment']}")
    print(f"[AGENT] Recommended Models: {agent_decision['recommended_models']}")
    print(f"[AGENT] Reasoning: {agent_decision['reasoning']}")
    print(f"[AGENT] Expected Challenges: {agent_decision['expected_challenges']}")
    
    return {
        "data_summary": summary,
        "agent_plan": json.dumps(agent_decision),
        "models_to_run": agent_decision['recommended_models'],
        "iteration": 0
    }

async def run_models_adaptively_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Run only the models the agent decided to run"""
    print("\n[AGENT STEP 2] Running Models Based on Agent's Plan...")
    
    company_id = state['company_id']
    models_to_run = state['models_to_run']
    
    # Get data from database
    data_list = db.get_company_aggregate_data(company_id)
    df = pd.DataFrame(data_list)
    
    # Prepare data for modeling
    # Feature Engineering: Use Spend, Impressions, and Clicks
    pivot = df.pivot_table(
        index='date',
        columns='channel',
        values=['spend', 'impressions', 'clicks'],  # Multi-metric features
        aggfunc='sum',
        fill_value=0
    )
    
    # y = Target Variable (Total Conversions)
    y = df.groupby('date')['daily_conversion_target'].mean().values
    X = pivot.values
    
    # Construct feature names and mapping
    feature_names = []
    feature_channels = []  # Maps each feature index back to a channel name
    
    # pivot.columns is MultiIndex (metric, channel)
    for metric, channel in pivot.columns:
        feature_names.append(f"{channel}_{metric}")
        feature_channels.append(channel)
        
    unique_channels = df['channel'].unique().tolist()
    
    results = {}
    available_models = ["Ridge MMM", "Lasso MMM", "XGBoost MMM", "Bayesian MMM"]
    
    for model_name in models_to_run:
        if model_name not in available_models:
            print(f"\n  ⚠️  '{model_name}' not available. Skipping...")
            continue
        
        print(f"\n  Running {model_name}...")
        
        try:
            if "Ridge" in model_name:
                result = run_ridge_mmm(X, y, feature_names, feature_channels, unique_channels)
                results['Ridge MMM'] = result
                
            elif "Lasso" in model_name:
                result = run_lasso_mmm(X, y, feature_names, feature_channels, unique_channels)
                results['Lasso MMM'] = result
                
            elif "XGBoost" in model_name:
                result = run_xgboost_mmm(X, y, feature_names, feature_channels, unique_channels)
                results['XGBoost MMM'] = result
                
            elif "Bayesian" in model_name:
                result = run_bayesian_mmm(X, y, feature_names, feature_channels, unique_channels)
                results['Bayesian MMM'] = result
            
            if result.get('status') == 'success':
                print(f"    [OK] R2 = {result['r2']:.3f}, RMSE = {result['rmse']:.2f}")
            else:
                print(f"    [FAIL] Failed: {result.get('error')}")
                
        except Exception as e:
            print(f"    [ERR] Error: {e}")
            results[model_name] = {
                'status': 'failed',
                'error': str(e),
                'r2': -1
            }
    
    return {"model_results": results}

async def agent_evaluate_results_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent analyzes results and decides if refinement needed"""
    print("\n[AGENT STEP 3] Agent Analyzing Results...")
    
    results = state['model_results']
    data_summary = state['data_summary']
    
    # Prepare results for AI analysis
    results_summary = {}
    for model, res in results.items():
        if res.get('status') == 'success':
            results_summary[model] = {
                'r2_score': res.get('r2'),
                'rmse': res.get('rmse'),
                'mape': res.get('mape'),
                'coefficients': res.get('coefficients', {}),
                'attribution': res.get('attribution', {}),
                'all_positive_coefs': res.get('all_positive_coefs', False)
            }
        else:
            results_summary[model] = {
                'status': 'failed',
                'error': res.get('error')
            }

    # Calculate Advanced Insights (Saturation, Confidence)
    advanced_insights = {}
    
    # 1. Model Confidence Score (0-100)
    for model, res in results.items():
        if res.get('status') == 'success':
            score = 50 # Base (0-100)
            if res['r2'] > 0.8: score += 20
            if res['r2'] > 0.9: score += 10
            if res.get('all_positive_coefs'): score += 20
            if res.get('mape', 1) < 0.2: score += 10 # Low error
            
            reliability = "Exploratory 🚨"
            if score > 80: reliability = "High Confidence ✅"
            elif score > 60: reliability = "Directional ⚠️"
            
            advanced_insights[f"{model}_confidence"] = {
                "score": min(score, 100),
                "reliability": reliability
            }

    # 2. Saturation & Scalability (Heuristic)
    # Based on Efficiency Index = (Contribution % / Spend %)
    best_candidate = next((res for res in results.values() if res.get('status') == 'success'), None)
    
    channel_insights = {}
    if best_candidate:
        total_spend = sum(ch['total_spend'] for ch in best_candidate['attribution'].values())
        total_contrib = sum(ch['estimated_conversions'] for ch in best_candidate['attribution'].values())
        
        for ch, data in best_candidate['attribution'].items():
            spend_share = data['total_spend'] / total_spend if total_spend > 0 else 0
            contrib_share = data['estimated_conversions'] / total_contrib if total_contrib > 0 else 0
            
            # Efficiency Index (>1 = Efficient/Scalable, <1 = Inefficient/Saturated)
            efficiency_index = contrib_share / spend_share if spend_share > 0 else 0
            
            status = "Stable ⚖️"
            insight = "Moderate ROI, predictable performance."
            
            if efficiency_index > 1.2: 
                status = "Scalable 🚀"
                insight = "High Marginal ROI. Additional spend likely to outperform."
            elif efficiency_index < 0.8: 
                status = "Saturated 🚫"
                insight = "Diminishing returns detected. High spend share vs contribution."
            
            channel_insights[ch] = {
                "efficiency_index": float(efficiency_index),
                "status": status,
                "marginal_roi_insight": insight
            }
    
    advanced_insights['channel_scalability'] = channel_insights
    
    prompt = f"""You are an expert Marketing Mix Modeling data scientist. Analyze these results with a focus on BUDGET ALLOCATION.
    
    ORIGINAL DATA SUMMARY:
    {json.dumps(data_summary, indent=2, cls=CustomJSONEncoder)}
    
    MODEL RESULTS:
    {json.dumps(results_summary, indent=2, cls=CustomJSONEncoder)}

    ADVANCED INSIGHTS (Computed):
    {json.dumps(advanced_insights, indent=2, cls=CustomJSONEncoder)}
    
    TASK:
    1. Select the best model.
    2. Analyze VALIDITY using the "Model Confidence Score".
    3. Generate STRATEGIC CLASSIFICATIONS for each channel (Scalable, Stable, Saturated) based on the computed insights.
    
    Respond in JSON format:
    {{
      "best_model": "EXACT model name",
      "model_confidence": "High/Directional/Exploratory based on score",
      "performance_analysis": "Assessment of fit and errors",
      "channel_classification": {{
        "Channel Name": {{
             "status": "Scalable 🚀", 
             "action": "Increase Investment",
             "reasoning": "High mROI..."
        }}
      }},
      "concerns": ["concern1", "concern2"],
      "needs_refinement": true/false,
      "refinement_suggestions": "...",
      "business_final_summary": "Short paragraph for the CMO"
    }}
    """
    
    response = await call_groq(prompt)
    analysis = json.loads(response)
    
    print(f"\n[AGENT] Best Model: {analysis['best_model']}")
    print(f"[AGENT] Performance Analysis: {analysis['performance_analysis'][:200]}...")
    
    if analysis['concerns']:
        print(f"[AGENT] Concerns: {', '.join(analysis['concerns'])}")
    
    needs_refinement = analysis['needs_refinement'] and state['iteration'] < 2
    print(f"[AGENT] Needs Refinement: {needs_refinement}")
    
    return {
        "agent_analysis": json.dumps(analysis, cls=CustomJSONEncoder),
        "needs_refinement": needs_refinement,
        "refinement_plan": analysis.get('refinement_suggestions', ''),
        "best_model": analysis['best_model']
    }

async def agent_refine_approach_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent decides on refinement strategy"""
    print("\n[AGENT STEP 4] Agent Planning Refinement...")
    
    previous_analysis = json.loads(state['agent_analysis'])
    
    prompt = f"""You are an expert Marketing Mix Modeling data scientist planning a refinement iteration.
    
    PREVIOUS ANALYSIS:
    {json.dumps(previous_analysis, indent=2, cls=CustomJSONEncoder)}
    
    REFINEMENT SUGGESTIONS:
    {state['refinement_plan']}
    
    CURRENT ITERATION: {state['iteration'] + 1} of 2 maximum
    
    AVAILABLE MODELS: Ridge MMM, Lasso MMM, XGBoost MMM, Bayesian MMM
    
    Based on the previous results, decide:
    1. Which additional or alternative models to try? (MUST fail-over to AVAILABLE MODELS only)
    2. Should we try different model combinations?
    3. What specific improvements do you expect?
    
    Respond in JSON format:
    {{
      "new_models_to_try": ["model1", "model2"],
      "strategy": "clear explanation of refinement strategy",
      "expected_improvement": "what we expect to gain from this refinement"
    }}
    CONSTANT REMINDER: new_models_to_try MUST be subset of AVAILABLE MODELS list. Do NOT invent names.
    """
    
    response = await call_groq(prompt)
    refinement = json.loads(response)
    
    print(f"\n[AGENT] Refinement Strategy: {refinement['strategy']}")
    print(f"[AGENT] New Models to Try: {refinement['new_models_to_try']}")
    print(f"[AGENT] Expected Improvement: {refinement['expected_improvement']}")
    
    return {
        "models_to_run": refinement['new_models_to_try'],
        "iteration": state['iteration'] + 1
    }

async def generate_final_recommendation_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent generates comprehensive business recommendation"""
    print("\n[AGENT STEP 5] Generating Final Recommendation...")
    
    results = state['model_results']
    analysis = json.loads(state['agent_analysis'])
    data_summary = state['data_summary']
    best_model = state['best_model']
    
    # Get best model details
    best_result = results.get(best_model, {})
    
    prompt = f"""You are an expert Marketing Mix Modeling consultant presenting final recommendations to a marketing director.
    
    DATA SUMMARY:
    {json.dumps(data_summary, indent=2, cls=CustomJSONEncoder)}
    
    SELECTED MODEL: {best_model}
    
    MODEL RESULTS:
    {json.dumps(best_result, indent=2, cls=CustomJSONEncoder)}
    
    DETAILED ANALYSIS:
    {json.dumps(analysis, indent=2, cls=CustomJSONEncoder)}
    
    Generate a comprehensive business report with:

1. EXECUTIVE SUMMARY (2-3 sentences for C-level)
2. RECOMMENDED MODEL & JUSTIFICATION
3. CHANNEL PERFORMANCE ANALYSIS
   - ROI by channel
   - Attribution percentages
   - Efficiency insights
4. ACTIONABLE RECOMMENDATIONS
   - Budget reallocation suggestions
   - Channel-specific optimization
   - Expected impact
5. CAVEATS & LIMITATIONS
6. NEXT STEPS & MONITORING

Format as a clear, professional business report.
"""
    
    response = await call_groq(prompt)
    
    print("\n" + "="*80)
    print("FINAL RECOMMENDATION")
    print("="*80)
    # print(response) # Muted to prevent Windows UnicodeEncodeError
    print("="*80)
    
    return {"final_recommendation": response}

def convert_to_native_types(obj):
    """Recursively convert numpy types to native python types"""
    if isinstance(obj, dict):
        return {k: convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(i) for i in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj



# ============================================================================
# DECISION FUNCTION
# ============================================================================

def should_refine(state: AgenticMMMState) -> Literal["refine", "finalize"]:
    """Decision: should we refine or finalize?"""
    if state.get('needs_refinement', False):
        print("\n[AGENT] Decision: REFINE approach")
        return "refine"
    else:
        print("\n[AGENT] Decision: FINALIZE results")
        return "finalize"

# ============================================================================
# BUILD LANGGRAPH WORKFLOW
# ============================================================================

def build_agentic_workflow() -> StateGraph:
    """Build the agentic LangGraph workflow"""
    
    workflow = StateGraph(AgenticMMMState)
    
    # Add nodes
    workflow.add_node("analyze_data", analyze_data_node)
    workflow.add_node("run_models", run_models_adaptively_node)
    workflow.add_node("evaluate", agent_evaluate_results_node)
    workflow.add_node("refine", agent_refine_approach_node)
    workflow.add_node("finalize", generate_final_recommendation_node)
    
    # Define flow
    workflow.set_entry_point("analyze_data")
    workflow.add_edge("analyze_data", "run_models")
    workflow.add_edge("run_models", "evaluate")
    
    # Conditional: refine or finalize
    workflow.add_conditional_edges(
        "evaluate",
        should_refine,
        {
            "refine": "refine",
            "finalize": "finalize"
        }
    )
    
    # Loop back if refining
    workflow.add_edge("refine", "run_models")
    
    # End
    workflow.add_edge("finalize", END)
    
    return workflow.compile()

# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

async def run_agentic_mmm_analysis(company_id: int) -> Dict[str, Any]:
    """
    Main entry point for agentic MMM analysis
    
    Args:
        company_id: Company ID to analyze
        
    Returns:
        Complete analysis results with AI recommendations
    """
    
    print("="*80)
    print("STARTING AGENTIC MMM ANALYSIS")
    print("="*80)
    
    # Build workflow
    workflow = build_agentic_workflow()
    
    # Initial state
    initial_state = {
        "company_id": company_id,
        "data_summary": {},
        "agent_plan": "",
        "models_to_run": [],
        "model_results": {},
        "agent_analysis": "",
        "needs_refinement": False,
        "refinement_plan": "",
        "best_model": "",
        "final_recommendation": "",
        "iteration": 0
    }
    
    # Execute workflow
    final_state = await workflow.ainvoke(initial_state)
    
    print("\n" + "="*80)
    print("AGENTIC WORKFLOW COMPLETE")
    print("="*80)
    print(f"Best Model: {final_state['best_model']}")
    print(f"Total Iterations: {final_state['iteration'] + 1}")
    
    # Save to database
    best_result = final_state['model_results'].get(final_state['best_model'], {})
    
    if best_result.get('status') == 'success':
        session = db.get_session()
        try:
            # Deactivate old models
            session.query(MMMModel).filter_by(
                company_id=company_id,
                is_active=True
            ).update({'is_active': False})
            
            # Enrich ROI metrics with agent classifications
            enriched_roi_metrics = best_result.get('attribution', {}).copy()
            try:
                if isinstance(final_state['agent_analysis'], str):
                    agent_analysis = json.loads(final_state['agent_analysis'])
                else:
                    agent_analysis = final_state['agent_analysis']
                    
                classifications = agent_analysis.get('channel_classification', {})
                
                for ch, data in enriched_roi_metrics.items():
                    if ch in classifications:
                        data.update(classifications[ch])
            except Exception as e:
                print(f"Warning: Could not enrich ROI metrics: {e}")

            # Save new model
            model = MMMModel(
                company_id=company_id,
                model_name=final_state['best_model'],
                model_type='mmm',
                trained_at=datetime.now(),
                r2_score=best_result['r2'],
                rmse=best_result['rmse'],
                mape=best_result['mape'],
                coefficients=best_result.get('coefficients'),
                attribution=best_result.get('attribution'),
                roi_metrics=enriched_roi_metrics,
                selected_by='ai_agent',
                selection_reason=final_state['agent_plan'],
                is_active=True
            )
            
            session.add(model)
            session.commit()
            
            print(f"✓ Model saved to database (ID: {model.id})")
            
        finally:
            session.close()
    
    return {
        "best_model": final_state['best_model'],
        "model_results": final_state['model_results'],
        "final_recommendation": final_state['final_recommendation'],
        "iterations": final_state['iteration'] + 1,
        "agent_analysis": final_state['agent_analysis']
    }