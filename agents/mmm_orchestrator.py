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
    print("\n[AGENT STEP 1] 🤖 Analyzing Data from Database...")
    
    company_id = state['company_id']
    
    # Get data from SQL database
    data_list = db.get_company_aggregate_data(company_id)
    
    if not data_list:
        raise ValueError(f"No data found for company {company_id}")
    
    df = pd.DataFrame(data_list)
    
    # Pivot for analysis
    pivot = df.pivot_table(
        index='date',
        columns='channel',
        values=['spend', 'impressions', 'clicks', 'conversions'],
        aggfunc='sum',
        fill_value=0
    )
    
    # Create comprehensive data summary
    channels = df['channel'].unique().tolist()
    
    summary = {
        'n_rows': len(pivot),
        'n_channels': len(channels),
        'channels': channels,
        'date_range': {
            'start': df['date'].min(),
            'end': df['date'].max()
        },
        'total_spend': float(df['spend'].sum()),
        'total_conversions': float(df['conversions'].sum()),
        'overall_roi': float(df['conversions'].sum() / df['spend'].sum()) if df['spend'].sum() > 0 else 0,
        'channel_stats': {}
    }
    
    # Channel-level statistics
    for channel in channels:
        channel_data = df[df['channel'] == channel]
        
        total_spend = float(channel_data['spend'].sum())
        total_conv = float(channel_data['conversions'].sum())
        total_imps = float(channel_data['impressions'].sum()) if 'impressions' in channel_data else 0
        total_clicks = float(channel_data['clicks'].sum()) if 'clicks' in channel_data else 0
        
        summary['channel_stats'][channel] = {
            'total_spend': total_spend,
            'total_conversions': total_conv,
            'total_impressions': total_imps,
            'total_clicks': total_clicks,
            'avg_spend': float(channel_data['spend'].mean()),
            'roi': float(total_conv / total_spend) if total_spend > 0 else 0,
            'ctr': float(total_clicks / total_imps) if total_imps > 0 else 0,
            'cvr': float(total_conv / total_clicks) if total_clicks > 0 else 0,
            'correlation_with_others': {}
        }
        
        # Calculate correlations (using spend)
        channel_spend = pivot['spend'][channel].values if 'spend' in pivot and channel in pivot['spend'] else []
        if len(channel_spend) > 1:
            for other_channel in channels:
                if other_channel != channel:
                    other_spend = pivot['spend'][other_channel].values if 'spend' in pivot and other_channel in pivot['spend'] else []
                    if len(other_spend) > 1 and len(channel_spend) == len(other_spend):
                        corr = np.corrcoef(channel_spend, other_spend)[0, 1]
                        summary['channel_stats'][channel]['correlation_with_others'][other_channel] = float(corr)
    
    # Call Groq AI to analyze and create plan
    prompt = f"""You are an expert Marketing Mix Modeling data scientist. Analyze this dataset and create a strategic plan.

DATA SUMMARY:
{json.dumps(summary, indent=2, cls=CustomJSONEncoder)}

IMPORTANT CONSTRAINTS:
- You can ONLY recommend models from: Ridge MMM, Lasso MMM, XGBoost MMM, Bayesian MMM
- Do NOT suggest other models like Random Forest, SVM, etc.
- These are the ONLY available models in the system

Based on this data (which includes spend, impressions, and clicks), please:
1. Assess the data characteristics (size, funnel metrics like CTR/CVR, correlations, ROI)
2. Recommend 2-3 modeling approaches from the available models:
   - Ridge MMM: Linear with L2 regularization, handles multicollinearity well
   - Lasso MMM: Linear with L1 regularization, performs feature selection
   - XGBoost MMM: Non-linear, captures complex interactions and saturation
   - Bayesian MMM: Probabilistic, provides uncertainty quantification
3. Explain your reasoning for each recommendation
4. Suggest the order to run them (start with most promising)
5. Identify potential challenges

Respond in JSON format:
{{
  "data_assessment": "your assessment of the data quality and patterns",
  "recommended_models": ["model1", "model2", "model3"],
  "reasoning": "detailed reasoning for these models in this order",
  "expected_challenges": "potential issues to watch for"
}}
"""
    
    response = await call_groq(prompt)
    agent_decision = json.loads(response)
    
    print(f"\n🤖 Agent's Assessment: {agent_decision['data_assessment']}")
    print(f"🤖 Recommended Models: {agent_decision['recommended_models']}")
    print(f"🤖 Reasoning: {agent_decision['reasoning']}")
    print(f"🤖 Expected Challenges: {agent_decision['expected_challenges']}")
    
    return {
        "data_summary": summary,
        "agent_plan": json.dumps(agent_decision),
        "models_to_run": agent_decision['recommended_models'],
        "iteration": 0
    }

async def run_models_adaptively_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Run only the models the agent decided to run"""
    print("\n[AGENT STEP 2] 🔧 Running Models Based on Agent's Plan...")
    3
    company_id = state['company_id']
    models_to_run = state['models_to_run']
    
    # Get data from database
    data_list = db.get_company_aggregate_data(company_id)
    df = pd.DataFrame(data_list)
    
    # Prepare data for modeling
    # Prepare data for modeling
    # Feature Engineering: Use Spend, Impressions, and Clicks
    pivot = df.pivot_table(
        index='date',
        columns='channel',
        values=['spend', 'impressions', 'clicks'],  # Multi-metric features
        aggfunc='sum',
        fill_value=0
    )
    
    y = df.groupby('date')['conversions'].sum().values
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
                print(f"    ✓ R² = {result['r2']:.3f}, RMSE = {result['rmse']:.2f}")
            else:
                print(f"    ✗ Failed: {result.get('error')}")
                
        except Exception as e:
            print(f"    ✗ Error: {e}")
            results[model_name] = {
                'status': 'failed',
                'error': str(e),
                'r2': -1
            }
    
    return {"model_results": results}

async def agent_evaluate_results_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent analyzes results and decides if refinement needed"""
    print("\n[AGENT STEP 3] 🔍 Agent Analyzing Results...")
    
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
    
    prompt = f"""You are an expert Marketing Mix Modeling data scientist. Analyze these model results.
    
    ORIGINAL DATA SUMMARY:
    {json.dumps(data_summary, indent=2, cls=CustomJSONEncoder)}
    
    MODEL RESULTS:
    {json.dumps(results_summary, indent=2, cls=CustomJSONEncoder)}
    
    EVALUATION CRITERIA:
    1. Predictive Performance (R² score, RMSE, MAPE)
    2. Business Sanity (positive coefficients, logical attribution)
    3. Model Interpretability (can marketers understand it?)
    4. Statistical Robustness
    
    Please analyze:
    1. Which model performed best and why? (MUST be one of the models in MODEL RESULTS)
    2. Are there concerning patterns (negative coefficients, poor fit, overfitting)?
    3. Do we need to refine our approach? (try different models, adjust params)
    4. What are the business implications?
    5. Is the current iteration ({state['iteration'] + 1}) sufficient or should we refine? (max 2 iterations)
    
    Respond in JSON format:
    {{
      "best_model": "EXACT model name from MODEL RESULTS keys (e.g. 'XGBoost MMM')",
      "performance_analysis": "detailed analysis of each model's strengths/weaknesses",
      "concerns": ["concern1", "concern2"],
      "needs_refinement": true/false,
      "refinement_suggestions": "what to try differently if refinement needed",
      "business_insights": "what this means for marketing budget allocation"
    }}
    """
    
    response = await call_groq(prompt)
    analysis = json.loads(response)
    
    print(f"\n🤖 Best Model: {analysis['best_model']}")
    print(f"🤖 Performance Analysis: {analysis['performance_analysis'][:200]}...")
    
    if analysis['concerns']:
        print(f"🤖 Concerns: {', '.join(analysis['concerns'])}")
    
    needs_refinement = analysis['needs_refinement'] and state['iteration'] < 2
    print(f"🤖 Needs Refinement: {needs_refinement}")
    
    return {
        "agent_analysis": json.dumps(analysis, cls=CustomJSONEncoder),
        "needs_refinement": needs_refinement,
        "refinement_plan": analysis.get('refinement_suggestions', ''),
        "best_model": analysis['best_model']
    }

async def agent_refine_approach_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent decides on refinement strategy"""
    print("\n[AGENT STEP 4] 🔄 Agent Planning Refinement...")
    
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
    
    print(f"\n🤖 Refinement Strategy: {refinement['strategy']}")
    print(f"🤖 New Models to Try: {refinement['new_models_to_try']}")
    print(f"🤖 Expected Improvement: {refinement['expected_improvement']}")
    
    return {
        "models_to_run": refinement['new_models_to_try'],
        "iteration": state['iteration'] + 1
    }

async def generate_final_recommendation_node(state: AgenticMMMState) -> Dict[str, Any]:
    """Agent generates comprehensive business recommendation"""
    print("\n[AGENT STEP 5] 📊 Generating Final Recommendation...")
    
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
    print(response)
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
# MODEL IMPLEMENTATIONS
# ============================================================================

def run_ridge_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
    """Ridge regression MMM with multi-feature support"""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    predictions = model.predict(X)
    
    # Metrics
    r2 = r2_score(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    mape = mean_absolute_percentage_error(y, predictions)
    
    # Feature Coefficients
    coefs = {k: float(v) for k, v in zip(feature_names, model.coef_)}
    
    # Calculate Contributions (Feature Level)
    feature_contribs = [model.coef_[i] * X[:, i].sum() for i in range(len(feature_names))]
    total_model_contrib = sum(feature_contribs)
    
    # Aggregated Channel Attribution
    attribution = {}
    for channel in unique_channels:
        # Sum contributions of all features belonging to this channel
        channel_contrib = sum(feature_contribs[i] for i, f_ch in enumerate(feature_channels) if f_ch == channel)
        
        # Calculate Channel Spend (strictly from spend features) for ROI
        # Find indices where channel matches AND feature name contains 'spend'
        # Note: If no spend feature, we assume 0
        channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
        attribution[channel] = {
            'coefficient': 0.0, # Placeholder, as we have multiple coefs now
            'contribution_pct': float((channel_contrib / total_model_contrib * 100) if total_model_contrib > 0 else 0),
            'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
            'total_spend': float(channel_spend),
            'estimated_conversions': float(channel_contrib)
        }
    
    return {
        'status': 'success',
        'r2': float(r2),
        'rmse': float(rmse),
        'mape': float(mape),
        'coefficients': coefs, # Detailed feature coefficients
        'attribution': attribution,
        'all_positive_coefs': all(c > -0.01 for c in coefs.values()), # Relaxed check
        'model_type': 'ridge'
    }

def run_lasso_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
    """Lasso regression MMM with multi-feature support"""
    from sklearn.linear_model import Lasso
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
    model = Lasso(alpha=0.1)
    model.fit(X, y)
    predictions = model.predict(X)
    
    r2 = r2_score(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    mape = mean_absolute_percentage_error(y, predictions)
    
    # Feature Coefficients
    coefs = {k: float(v) for k, v in zip(feature_names, model.coef_)}
    
    # Calculate Contributions
    feature_contribs = [model.coef_[i] * X[:, i].sum() for i in range(len(feature_names))]
    total_model_contrib = sum(feature_contribs)
    
    attribution = {}
    for channel in unique_channels:
        channel_contrib = sum(feature_contribs[i] for i, f_ch in enumerate(feature_channels) if f_ch == channel)
        channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
        attribution[channel] = {
            'coefficient': 0.0,
            'contribution_pct': float((channel_contrib / total_model_contrib * 100) if total_model_contrib > 0 else 0),
            'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
            'total_spend': float(channel_spend),
            'estimated_conversions': float(channel_contrib)
        }
    
    return {
        'status': 'success',
        'r2': float(r2),
        'rmse': float(rmse),
        'mape': float(mape),
        'coefficients': coefs,
        'attribution': attribution,
        'all_positive_coefs': all(c >= 0 for c in coefs.values()),
        'model_type': 'lasso'
    }

def run_xgboost_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
    """XGBoost MMM with multi-feature support"""
    from xgboost import XGBRegressor
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
    model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model.fit(X, y)
    predictions = model.predict(X)
    
    r2 = r2_score(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    mape = mean_absolute_percentage_error(y, predictions)
    
    importance = {k: float(v) for k, v in zip(feature_names, model.feature_importances_)}
    total_importance = sum(importance.values())
    
    # For XGBoost, we approximate contribution via Feature Importance * Total Sales
    # Then split by channel
    
    attribution = {}
    for channel in unique_channels:
        # Sum importance of features for this channel
        channel_importance = sum(importance[feat] for i, feat in enumerate(feature_names) if feature_channels[i] == channel)
        
        # Estimate contribution: (Channel Importance / Total Importance) * Total Sales
        channel_contrib = (channel_importance / total_importance * y.sum()) if total_importance > 0 else 0
        
        # Calculate Spend
        channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
        attribution[channel] = {
            'coefficient': float(channel_importance), # Store importance as coef
            'contribution_pct': float((channel_importance / total_importance * 100) if total_importance > 0 else 0),
            'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
            'total_spend': float(channel_spend),
            'estimated_conversions': float(channel_contrib)
        }
    
    return {
        'status': 'success',
        'r2': float(r2),
        'rmse': float(rmse),
        'mape': float(mape),
        'coefficients': importance,
        'attribution': attribution,
        'all_positive_coefs': True,
        'model_type': 'xgboost'
    }

def run_bayesian_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
    """Bayesian MMM (simplified - uses Ridge as proxy)"""
    # In production, implement full Bayesian with PyMC or Stan
    result = run_ridge_mmm(X, y, feature_names, feature_channels, unique_channels)
    result['model_type'] = 'bayesian'
    result['note'] = 'Simplified Bayesian using Ridge proxy'
    return result

# ============================================================================
# DECISION FUNCTION
# ============================================================================

def should_refine(state: AgenticMMMState) -> Literal["refine", "finalize"]:
    """Decision: should we refine or finalize?"""
    if state.get('needs_refinement', False):
        print("\n🤖 Agent Decision: REFINE approach")
        return "refine"
    else:
        print("\n🤖 Agent Decision: FINALIZE results")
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
                roi_metrics=best_result.get('attribution'),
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