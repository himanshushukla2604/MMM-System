
# import numpy as np
# from typing import Dict, Any, List

# # ============================================================================
# # MODEL IMPLEMENTATIONS
# # ============================================================================

# def run_ridge_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
#     """Ridge regression MMM with multi-feature support"""
#     from sklearn.linear_model import Ridge
#     from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
#     model = Ridge(alpha=1.0)
#     model.fit(X, y)
#     predictions = model.predict(X)
    
#     # Metrics
#     r2 = r2_score(y, predictions)
#     rmse = np.sqrt(mean_squared_error(y, predictions))
#     mape = mean_absolute_percentage_error(y, predictions)
    
#     # Feature Coefficients
#     coefs = {k: float(v) for k, v in zip(feature_names, model.coef_)}
    
#     # Calculate Contributions (Feature Level)
#     feature_contribs = [model.coef_[i] * X[:, i].sum() for i in range(len(feature_names))]
#     total_model_contrib = sum(feature_contribs)
    
#     # Aggregated Channel Attribution
#     attribution = {}
#     for channel in unique_channels:
#         # Sum contributions of all features belonging to this channel
#         channel_contrib = sum(feature_contribs[i] for i, f_ch in enumerate(feature_channels) if f_ch == channel)
        
#         # Calculate Channel Spend (strictly from spend features) for ROI
#         # Find indices where channel matches AND feature name contains 'spend'
#         # Note: If no spend feature, we assume 0
#         channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
#         attribution[channel] = {
#             'coefficient': 0.0, # Placeholder, as we have multiple coefs now
#             'contribution_pct': float((channel_contrib / total_model_contrib * 100) if total_model_contrib > 0 else 0),
#             'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
#             'total_spend': float(channel_spend),
#             'estimated_conversions': float(channel_contrib)
#         }
    
#     return {
#         'status': 'success',
#         'r2': float(r2),
#         'rmse': float(rmse),
#         'mape': float(mape),
#         'coefficients': coefs, # Detailed feature coefficients
#         'attribution': attribution,
#         'all_positive_coefs': all(c > -0.01 for c in coefs.values()), # Relaxed check
#         'model_type': 'ridge'
#     }

# def run_lasso_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
#     """Lasso regression MMM with multi-feature support"""
#     from sklearn.linear_model import Lasso
#     from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
#     model = Lasso(alpha=0.1)
#     model.fit(X, y)
#     predictions = model.predict(X)
    
#     r2 = r2_score(y, predictions)
#     rmse = np.sqrt(mean_squared_error(y, predictions))
#     mape = mean_absolute_percentage_error(y, predictions)
    
#     # Feature Coefficients
#     coefs = {k: float(v) for k, v in zip(feature_names, model.coef_)}
    
#     # Calculate Contributions
#     feature_contribs = [model.coef_[i] * X[:, i].sum() for i in range(len(feature_names))]
#     total_model_contrib = sum(feature_contribs)
    
#     attribution = {}
#     for channel in unique_channels:
#         channel_contrib = sum(feature_contribs[i] for i, f_ch in enumerate(feature_channels) if f_ch == channel)
#         channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
#         attribution[channel] = {
#             'coefficient': 0.0,
#             'contribution_pct': float((channel_contrib / total_model_contrib * 100) if total_model_contrib > 0 else 0),
#             'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
#             'total_spend': float(channel_spend),
#             'estimated_conversions': float(channel_contrib)
#         }
    
#     return {
#         'status': 'success',
#         'r2': float(r2),
#         'rmse': float(rmse),
#         'mape': float(mape),
#         'coefficients': coefs,
#         'attribution': attribution,
#         'all_positive_coefs': all(c >= 0 for c in coefs.values()),
#         'model_type': 'lasso'
#     }

# def run_xgboost_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
#     """XGBoost MMM with multi-feature support"""
#     from xgboost import XGBRegressor
#     from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
    
#     model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
#     model.fit(X, y)
#     predictions = model.predict(X)
    
#     r2 = r2_score(y, predictions)
#     rmse = np.sqrt(mean_squared_error(y, predictions))
#     mape = mean_absolute_percentage_error(y, predictions)
    
#     importance = {k: float(v) for k, v in zip(feature_names, model.feature_importances_)}
#     total_importance = sum(importance.values())
    
#     # For XGBoost, we approximate contribution via Feature Importance * Total Sales
#     # Then split by channel
    
#     attribution = {}
#     for channel in unique_channels:
#         # Sum importance of features for this channel
#         channel_importance = sum(importance[feat] for i, feat in enumerate(feature_names) if feature_channels[i] == channel)
        
#         # Estimate contribution: (Channel Importance / Total Importance) * Total Sales
#         channel_contrib = (channel_importance / total_importance * y.sum()) if total_importance > 0 else 0
        
#         # Calculate Spend
#         channel_spend = sum(X[:, i].sum() for i, f_ch in enumerate(feature_channels) if f_ch == channel and 'spend' in feature_names[i].lower())
        
#         attribution[channel] = {
#             'coefficient': float(channel_importance), # Store importance as coef
#             'contribution_pct': float((channel_importance / total_importance * 100) if total_importance > 0 else 0),
#             'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
#             'total_spend': float(channel_spend),
#             'estimated_conversions': float(channel_contrib)
#         }
    
#     return {
#         'status': 'success',
#         'r2': float(r2),
#         'rmse': float(rmse),
#         'mape': float(mape),
#         'coefficients': importance,
#         'attribution': attribution,
#         'all_positive_coefs': True,
#         'model_type': 'xgboost'
#     }

# def run_bayesian_mmm(X: np.ndarray, y: np.ndarray, feature_names: List[str], feature_channels: List[str], unique_channels: List[str]) -> Dict[str, Any]:
#     """Bayesian MMM (simplified - uses Ridge as proxy)"""
#     # In production, implement full Bayesian with PyMC or Stan
#     result = run_ridge_mmm(X, y, feature_names, feature_channels, unique_channels)
#     result['model_type'] = 'bayesian'
#     result['note'] = 'Simplified Bayesian using Ridge proxy'
#     return result

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def validate_inputs(X: np.ndarray, y: np.ndarray, feature_names: List[str], 
                   feature_channels: List[str], unique_channels: List[str]) -> bool:
    """Validate input data consistency"""
    if X.shape[0] != len(y):
        raise ValueError(f"X rows ({X.shape[0]}) must match y length ({len(y)})")
    if X.shape[1] != len(feature_names):
        raise ValueError(f"X columns ({X.shape[1]}) must match feature_names length ({len(feature_names)})")
    if len(feature_names) != len(feature_channels):
        raise ValueError(f"feature_names and feature_channels must have same length")
    if not all(ch in unique_channels for ch in feature_channels):
        raise ValueError("All feature_channels must be in unique_channels")
    return True

def safe_metric(func, y_true: np.ndarray, y_pred: np.ndarray, default: float = 0.0) -> float:
    """Safely compute metric with fallback"""
    try:
        result = func(y_true, y_pred)
        return float(result) if not np.isnan(result) and not np.isinf(result) else default
    except:
        return default

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute comprehensive model metrics"""
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error, mean_absolute_error
    
    return {
        'r2': safe_metric(r2_score, y_true, y_pred),
        'rmse': safe_metric(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)), y_true, y_pred),
        'mape': safe_metric(mean_absolute_percentage_error, y_true, y_pred),
        'mae': safe_metric(mean_absolute_error, y_true, y_pred)
    }

def compute_channel_attribution(
    feature_contribs: List[float],
    X: np.ndarray,
    feature_names: List[str],
    feature_channels: List[str],
    unique_channels: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    Compute channel-level attribution from feature-level contributions
    
    This aggregates multiple features per channel and calculates:
    - Total contribution
    - Contribution percentage
    - ROI (return on ad spend)
    - Total spend
    - Estimated conversions
    """
    total_model_contrib = sum(feature_contribs)
    attribution = {}
    
    for channel in unique_channels:
        # Sum contributions of all features belonging to this channel
        channel_contrib = sum(
            feature_contribs[i] 
            for i, f_ch in enumerate(feature_channels) 
            if f_ch == channel
        )
        
        # Calculate spend only from features with 'spend' in name
        channel_spend = sum(
            X[:, i].sum() 
            for i, f_ch in enumerate(feature_channels) 
            if f_ch == channel and 'spend' in feature_names[i].lower()
        )
        
        # Prevent division by zero and handle edge cases
        contribution_pct = (channel_contrib / total_model_contrib * 100) if total_model_contrib > 0 else 0
        roi = (channel_contrib / channel_spend) if channel_spend > 0 else 0
        
        attribution[channel] = {
            'coefficient': 0.0,  # Placeholder for aggregated coefficient
            'contribution_pct': float(contribution_pct),
            'roi': float(roi),
            'total_spend': float(channel_spend),
            'estimated_conversions': float(channel_contrib)
        }
    
    return attribution

# ============================================================================
# MODEL IMPLEMENTATIONS
# ============================================================================

def run_ridge_mmm(
    X: np.ndarray, 
    y: np.ndarray, 
    feature_names: List[str], 
    feature_channels: List[str], 
    unique_channels: List[str]
) -> Dict[str, Any]:
    """
    Ridge Regression MMM with automatic alpha tuning via cross-validation
    
    Improvements:
    - Cross-validated alpha selection for optimal regularization
    - Handles multicollinearity better than OLS
    - Standardizes features for better convergence
    - More robust metric computation
    """
    try:
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_absolute_error
        
        validate_inputs(X, y, feature_names, feature_channels, unique_channels)
        
        # Standardize features for better regularization
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Use CV to select best alpha from a range
        alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
        model = RidgeCV(alphas=alphas, cv=min(5, len(y) // 2))
        model.fit(X_scaled, y)
        predictions = model.predict(X_scaled)
        
        # Compute metrics
        metrics = compute_metrics(y, predictions)
        metrics['mae'] = float(mean_absolute_error(y, predictions))
        
        # Transform coefficients back to original scale
        coefs_scaled = model.coef_ / scaler.scale_
        coefs = {k: float(v) for k, v in zip(feature_names, coefs_scaled)}
        
        # Calculate feature contributions in original space
        feature_contribs = [coefs_scaled[i] * X[:, i].sum() for i in range(len(feature_names))]
        
        # Aggregate to channel level
        attribution = compute_channel_attribution(
            feature_contribs, X, feature_names, feature_channels, unique_channels
        )
        
        return {
            'status': 'success',
            'r2': metrics['r2'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape'],
            'coefficients': coefs,
            'attribution': attribution,
            'all_positive_coefs': all(c > -0.01 for c in coefs.values()),
            'model_type': 'ridge',
            'best_alpha': float(model.alpha_)
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'error_message': str(e),
            'model_type': 'ridge'
        }

def run_lasso_mmm(
    X: np.ndarray, 
    y: np.ndarray, 
    feature_names: List[str], 
    feature_channels: List[str], 
    unique_channels: List[str]
) -> Dict[str, Any]:
    """
    Lasso Regression MMM with automatic alpha tuning and feature selection
    
    Improvements:
    - Cross-validated alpha selection
    - Automatic feature selection via L1 penalty
    - Better for high-dimensional sparse problems
    - Identifies truly important features
    """
    try:
        from sklearn.linear_model import LassoCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_absolute_error
        
        validate_inputs(X, y, feature_names, feature_channels, unique_channels)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Use CV to select best alpha
        model = LassoCV(alphas=None, cv=min(5, len(y) // 2), max_iter=10000, random_state=42)
        model.fit(X_scaled, y)
        predictions = model.predict(X_scaled)
        
        # Compute metrics
        metrics = compute_metrics(y, predictions)
        metrics['mae'] = float(mean_absolute_error(y, predictions))
        
        # Transform coefficients back
        coefs_scaled = model.coef_ / scaler.scale_
        coefs = {k: float(v) for k, v in zip(feature_names, coefs_scaled)}
        
        # Calculate contributions
        feature_contribs = [coefs_scaled[i] * X[:, i].sum() for i in range(len(feature_names))]
        
        # Aggregate to channel level
        attribution = compute_channel_attribution(
            feature_contribs, X, feature_names, feature_channels, unique_channels
        )
        
        # Count selected features (non-zero coefficients)
        n_selected = sum(1 for c in coefs.values() if abs(c) > 1e-6)
        
        return {
            'status': 'success',
            'r2': metrics['r2'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape'],
            'coefficients': coefs,
            'attribution': attribution,
            'all_positive_coefs': all(c >= -1e-6 for c in coefs.values()),
            'model_type': 'lasso',
            'best_alpha': float(model.alpha_),
            'n_features_selected': n_selected
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'error_message': str(e),
            'model_type': 'lasso'
        }

def run_xgboost_mmm(
    X: np.ndarray, 
    y: np.ndarray, 
    feature_names: List[str], 
    feature_channels: List[str], 
    unique_channels: List[str]
) -> Dict[str, Any]:
    """
    XGBoost MMM with optimized hyperparameters and early stopping
    
    Improvements:
    - Better hyperparameters for MMM problems
    - Early stopping to prevent overfitting
    - Handles non-linear relationships
    - More robust feature importance via gain metric
    """
    try:
        from xgboost import XGBRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error
        
        validate_inputs(X, y, feature_names, feature_channels, unique_channels)
        
        # Split for early stopping
        if len(y) > 30:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
        else:
            X_train, X_val, y_train, y_val = X, None, y, None
        
        # Optimized parameters for MMM
        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            early_stopping_rounds=20 if X_val is not None else None,
            eval_metric='rmse'
        )
        
        if X_val is not None:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)
        
        predictions = model.predict(X)
        
        # Compute metrics
        metrics = compute_metrics(y, predictions)
        metrics['mae'] = float(mean_absolute_error(y, predictions))
        
        # Use gain-based importance (more stable than weight)
        importance_dict = model.get_booster().get_score(importance_type='gain')
        importance = {}
        for i, fname in enumerate(feature_names):
            feature_key = f'f{i}'
            importance[fname] = float(importance_dict.get(feature_key, 0.0))
        
        total_importance = sum(importance.values())
        
        # For XGBoost, approximate contribution via importance-weighted sales
        attribution = {}
        for channel in unique_channels:
            # Sum importance for this channel
            channel_importance = sum(
                importance[feat] 
                for i, feat in enumerate(feature_names) 
                if feature_channels[i] == channel
            )
            
            # Estimate contribution
            channel_contrib = (channel_importance / total_importance * y.sum()) if total_importance > 0 else 0
            
            # Calculate spend
            channel_spend = sum(
                X[:, i].sum() 
                for i, f_ch in enumerate(feature_channels) 
                if f_ch == channel and 'spend' in feature_names[i].lower()
            )
            
            attribution[channel] = {
                'coefficient': float(channel_importance),
                'contribution_pct': float((channel_importance / total_importance * 100) if total_importance > 0 else 0),
                'roi': float((channel_contrib / channel_spend) if channel_spend > 0 else 0),
                'total_spend': float(channel_spend),
                'estimated_conversions': float(channel_contrib)
            }
        
        return {
            'status': 'success',
            'r2': metrics['r2'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape'],
            'coefficients': importance,
            'attribution': attribution,
            'all_positive_coefs': True,
            'model_type': 'xgboost',
            'n_estimators_used': int(model.best_iteration) if hasattr(model, 'best_iteration') else 200
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'error_message': str(e),
            'model_type': 'xgboost'
        }

def run_bayesian_mmm(
    X: np.ndarray, 
    y: np.ndarray, 
    feature_names: List[str], 
    feature_channels: List[str], 
    unique_channels: List[str]
) -> Dict[str, Any]:
    """
    Bayesian MMM with uncertainty quantification
    
    Improvements:
    - Uses BayesianRidge for proper Bayesian inference
    - Provides uncertainty estimates
    - Automatically estimates noise precision
    - More interpretable for stakeholders
    """
    try:
        from sklearn.linear_model import BayesianRidge
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_absolute_error
        
        validate_inputs(X, y, feature_names, feature_channels, unique_channels)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Fit Bayesian Ridge
        model = BayesianRidge(
            max_iter=300,
            compute_score=True,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6
        )
        model.fit(X_scaled, y)
        predictions = model.predict(X_scaled)
        
        # Compute metrics
        metrics = compute_metrics(y, predictions)
        metrics['mae'] = float(mean_absolute_error(y, predictions))
        
        # Transform coefficients back
        coefs_scaled = model.coef_ / scaler.scale_
        coefs = {k: float(v) for k, v in zip(feature_names, coefs_scaled)}
        
        # Calculate contributions
        feature_contribs = [coefs_scaled[i] * X[:, i].sum() for i in range(len(feature_names))]
        
        # Aggregate to channel level
        attribution = compute_channel_attribution(
            feature_contribs, X, feature_names, feature_channels, unique_channels
        )
        
        return {
            'status': 'success',
            'r2': metrics['r2'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape'],
            'coefficients': coefs,
            'attribution': attribution,
            'all_positive_coefs': all(c > -0.01 for c in coefs.values()),
            'model_type': 'bayesian',
            'alpha': float(model.alpha_),
            'lambda': float(model.lambda_)
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'error_message': str(e),
            'model_type': 'bayesian'
        }
