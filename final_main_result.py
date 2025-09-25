import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import logging
import os
import glob
import json
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import RobustScaler, StandardScaler, PowerTransformer, QuantileTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.signal import savgol_filter
import joblib

# Advanced model imports
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

warnings.filterwarnings('ignore')

class EnhancedTemporalMarketProcessor:
    """Enhanced processor with advanced temporal and market features for 80-90% R² performance"""
    
    def __init__(self):
        self.target_encoders = {}
        self.feature_stats = {}
        self.outlier_bounds = {}
        self.scalers = {}
        self.market_cycles = {}
        self.temporal_patterns = {}
        
    def create_advanced_temporal_features(self, df: pd.DataFrame, 
                                        date_col: str = 'Transaction Date',
                                        price_col: str = 'Transaction Price') -> Tuple[pd.DataFrame, List[str]]:
        """Create comprehensive temporal features for commercial real estate"""
        print("🕒 CREATING ADVANCED TEMPORAL & MARKET FEATURES")
        print("=" * 70)
        
        df_temporal = df.copy()
        df_temporal[date_col] = pd.to_datetime(df_temporal[date_col], errors='coerce')
        
        # Remove rows with invalid dates
        before_cleaning = len(df_temporal)
        df_temporal = df_temporal.dropna(subset=[date_col])
        print(f"Removed {before_cleaning - len(df_temporal)} rows with invalid dates")
        
        features = []
        
        # Sort by date for time-based calculations
        df_temporal = df_temporal.sort_values(date_col).reset_index(drop=True)
        
        # 1. COMPREHENSIVE TEMPORAL FEATURES
        print("Creating comprehensive temporal features...")
        
        # Basic temporal components
        df_temporal['year'] = df_temporal[date_col].dt.year
        df_temporal['month'] = df_temporal[date_col].dt.month
        df_temporal['quarter'] = df_temporal[date_col].dt.quarter
        df_temporal['day_of_week'] = df_temporal[date_col].dt.dayofweek
        df_temporal['day_of_month'] = df_temporal[date_col].dt.day
        df_temporal['week_of_year'] = df_temporal[date_col].dt.isocalendar().week
        df_temporal['day_of_year'] = df_temporal[date_col].dt.dayofyear
        
        # Advanced temporal patterns
        df_temporal['is_weekend'] = (df_temporal['day_of_week'] >= 5).astype(int)
        df_temporal['is_month_end'] = (df_temporal['day_of_month'] >= 25).astype(int)
        df_temporal['is_quarter_end'] = df_temporal['month'].isin([3, 6, 9, 12]).astype(int)
        df_temporal['is_year_end'] = (df_temporal['month'] == 12).astype(int)
        df_temporal['is_holiday_season'] = df_temporal['month'].isin([11, 12, 1]).astype(int)
        
        # Business calendar features
        df_temporal['business_days_in_month'] = df_temporal[date_col].apply(
            lambda x: len(pd.bdate_range(
                start=x.replace(day=1),
                end=(x.replace(day=1) + pd.DateOffset(months=1) - pd.DateOffset(days=1))
            ))
        )
        
        # Cyclical encoding for temporal patterns
        df_temporal['month_sin'] = np.sin(2 * np.pi * df_temporal['month'] / 12)
        df_temporal['month_cos'] = np.cos(2 * np.pi * df_temporal['month'] / 12)
        df_temporal['quarter_sin'] = np.sin(2 * np.pi * df_temporal['quarter'] / 4)
        df_temporal['quarter_cos'] = np.cos(2 * np.pi * df_temporal['quarter'] / 4)
        df_temporal['dow_sin'] = np.sin(2 * np.pi * df_temporal['day_of_week'] / 7)
        df_temporal['dow_cos'] = np.cos(2 * np.pi * df_temporal['day_of_week'] / 7)
        df_temporal['doy_sin'] = np.sin(2 * np.pi * df_temporal['day_of_year'] / 365)
        df_temporal['doy_cos'] = np.cos(2 * np.pi * df_temporal['day_of_year'] / 365)
        
        # Time since reference points
        reference_date = df_temporal[date_col].min()
        df_temporal['days_since_start'] = (df_temporal[date_col] - reference_date).dt.days
        df_temporal['months_since_start'] = df_temporal['days_since_start'] / 30.44
        df_temporal['years_since_start'] = df_temporal['days_since_start'] / 365.25
        
        # Market timing features
        df_temporal['time_to_year_end'] = (
            pd.to_datetime(df_temporal['year'].astype(str) + '-12-31') - df_temporal[date_col]
        ).dt.days
        
        df_temporal['time_to_quarter_end'] = df_temporal.apply(
            lambda x: (pd.Timestamp(year=int(x['year']), month=int(x['quarter']*3), day=1) + 
                      pd.DateOffset(months=1) - pd.DateOffset(days=1) - 
                      pd.Timestamp(x[date_col])).days if pd.notna(x[date_col]) else 0, axis=1
        )
        
        features.extend([
            'year', 'month', 'quarter', 'day_of_week', 'day_of_month', 'week_of_year',
            'day_of_year', 'is_weekend', 'is_month_end', 'is_quarter_end', 'is_year_end',
            'is_holiday_season', 'business_days_in_month', 'month_sin', 'month_cos',
            'quarter_sin', 'quarter_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos',
            'days_since_start', 'months_since_start', 'years_since_start',
            'time_to_year_end', 'time_to_quarter_end'
        ])
        
        # 2. ADVANCED MARKET CONDITION FEATURES
        print("Creating advanced market condition features...")
        
        # Economic indicators processing
        economic_cols = ['CPI', 'GDP_Growth', 'Interest_Rate']
        available_econ = [col for col in economic_cols if col in df_temporal.columns]
        
        if available_econ:
            for col in available_econ:
                df_temporal[col] = pd.to_numeric(df_temporal[col], errors='coerce')
                df_temporal[col] = df_temporal[col].fillna(method='ffill').fillna(method='bfill')
                
                # Economic momentum and trends
                df_temporal[f'{col}_ma3'] = df_temporal[col].rolling(window=3, min_periods=1).mean()
                df_temporal[f'{col}_ma6'] = df_temporal[col].rolling(window=6, min_periods=1).mean()
                df_temporal[f'{col}_ma12'] = df_temporal[col].rolling(window=12, min_periods=1).mean()
                
                # Economic volatility
                df_temporal[f'{col}_volatility_3m'] = df_temporal[col].rolling(window=3, min_periods=1).std().fillna(0)
                df_temporal[f'{col}_volatility_6m'] = df_temporal[col].rolling(window=6, min_periods=1).std().fillna(0)
                
                # Economic momentum indicators
                df_temporal[f'{col}_momentum'] = df_temporal[col] - df_temporal[f'{col}_ma6']
                df_temporal[f'{col}_trend'] = (df_temporal[f'{col}_ma3'] - df_temporal[f'{col}_ma12']).fillna(0)
                
                # Economic percentiles (relative position)
                df_temporal[f'{col}_percentile'] = df_temporal[col].rolling(
                    window=min(len(df_temporal), 252), min_periods=1
                ).apply(lambda x: stats.percentileofscore(x, x.iloc[-1]) / 100)
                
                # Economic regime indicators
                df_temporal[f'{col}_regime_high'] = (
                    df_temporal[f'{col}_percentile'] > 0.75
                ).astype(int)
                df_temporal[f'{col}_regime_low'] = (
                    df_temporal[f'{col}_percentile'] < 0.25
                ).astype(int)
                
                features.extend([
                    col, f'{col}_ma3', f'{col}_ma6', f'{col}_ma12',
                    f'{col}_volatility_3m', f'{col}_volatility_6m',
                    f'{col}_momentum', f'{col}_trend', f'{col}_percentile',
                    f'{col}_regime_high', f'{col}_regime_low'
                ])
        
        # Combined economic indicators
        if len(available_econ) >= 2:
            if 'CPI' in available_econ and 'GDP_Growth' in available_econ:
                df_temporal['real_gdp_growth'] = df_temporal['GDP_Growth'] - df_temporal['CPI']
                df_temporal['economic_growth_momentum'] = (
                    df_temporal['GDP_Growth'] - df_temporal['GDP_Growth'].shift(1)
                ).fillna(0)
                features.extend(['real_gdp_growth', 'economic_growth_momentum'])
            
            if 'Interest_Rate' in available_econ and 'CPI' in available_econ:
                df_temporal['real_interest_rate'] = df_temporal['Interest_Rate'] - df_temporal['CPI']
                df_temporal['monetary_policy_stance'] = np.where(
                    df_temporal['real_interest_rate'] > df_temporal['real_interest_rate'].median(),
                    1, 0  # 1 = tight, 0 = loose
                )
                features.extend(['real_interest_rate', 'monetary_policy_stance'])
            
            # Economic condition index
            if len(available_econ) == 3:
                # Normalize economic indicators
                econ_normalized = pd.DataFrame()
                for col in available_econ:
                    econ_normalized[col] = (df_temporal[col] - df_temporal[col].mean()) / df_temporal[col].std()
                
                # Create composite economic index
                df_temporal['economic_condition_index'] = (
                    econ_normalized['GDP_Growth'] * 0.4 +
                    -econ_normalized['CPI'] * 0.3 +  # Negative because high inflation is bad
                    -econ_normalized['Interest_Rate'] * 0.3  # Negative because high rates are restrictive
                )
                
                # Economic cycle phases
                df_temporal['economic_cycle_expansion'] = (
                    df_temporal['economic_condition_index'] > 0
                ).astype(int)
                
                features.extend(['economic_condition_index', 'economic_cycle_expansion'])
        
        # 3. MARKET TIMING AND SEASONALITY
        print("Creating market timing and seasonality features...")
        
        # Price-based market features
        if price_col in df_temporal.columns:
            # Monthly price aggregates
            monthly_stats = df_temporal.groupby([df_temporal[date_col].dt.to_period('M')])[price_col].agg([
                'mean', 'median', 'std', 'count'
            ]).reset_index()
            monthly_stats.columns = ['period', 'monthly_mean_price', 'monthly_median_price', 
                                   'monthly_price_volatility', 'monthly_transaction_volume']
            monthly_stats['period'] = monthly_stats['period'].dt.to_timestamp()
            
            # Merge back to main dataframe
            df_temporal['year_month'] = df_temporal[date_col].dt.to_period('M').dt.to_timestamp()
            df_temporal = df_temporal.merge(monthly_stats, left_on='year_month', right_on='period', how='left')
            
            # Market momentum indicators
            df_temporal['price_above_monthly_mean'] = (
                df_temporal[price_col] > df_temporal['monthly_mean_price']
            ).astype(int)
            
            df_temporal['price_percentile_in_month'] = df_temporal.groupby('year_month')[price_col].rank(pct=True)
            
            # Seasonal price patterns
            seasonal_means = df_temporal.groupby('month')[price_col].mean().to_dict()
            df_temporal['seasonal_price_expected'] = df_temporal['month'].map(seasonal_means)
            df_temporal['price_vs_seasonal'] = df_temporal[price_col] / df_temporal['seasonal_price_expected']
            
            # Market cycle indicators
            df_temporal['market_cycle_position'] = df_temporal[price_col].rolling(
                window=min(len(df_temporal), 252), min_periods=1
            ).apply(lambda x: stats.percentileofscore(x, x.iloc[-1]) / 100)
            
            df_temporal['market_bull_phase'] = (df_temporal['market_cycle_position'] > 0.6).astype(int)
            df_temporal['market_bear_phase'] = (df_temporal['market_cycle_position'] < 0.4).astype(int)
            
            features.extend([
                'monthly_mean_price', 'monthly_median_price', 'monthly_price_volatility',
                'monthly_transaction_volume', 'price_above_monthly_mean', 'price_percentile_in_month',
                'seasonal_price_expected', 'price_vs_seasonal', 'market_cycle_position',
                'market_bull_phase', 'market_bear_phase'
            ])
        
        # 4. ADVANCED INTERACTION FEATURES
        print("Creating temporal-economic interaction features...")
        
        # Year-economic interactions
        if 'CPI' in available_econ:
            df_temporal['year_cpi_interaction'] = df_temporal['year'] * df_temporal['CPI']
            df_temporal['quarter_cpi_interaction'] = df_temporal['quarter'] * df_temporal['CPI']
            features.extend(['year_cpi_interaction', 'quarter_cpi_interaction'])
        
        if 'Interest_Rate' in available_econ:
            df_temporal['year_interest_interaction'] = df_temporal['year'] * df_temporal['Interest_Rate']
            df_temporal['seasonal_interest_effect'] = df_temporal['month'] * df_temporal['Interest_Rate']
            features.extend(['year_interest_interaction', 'seasonal_interest_effect'])
        
        # Time trend interactions
        df_temporal['year_month_interaction'] = df_temporal['year'] * df_temporal['month']
        df_temporal['quarter_year_trend'] = df_temporal['quarter'] * df_temporal['years_since_start']
        
        features.extend(['year_month_interaction', 'quarter_year_trend'])
        
        # 5. MARKET REGIME FEATURES
        print("Creating market regime features...")
        
        # Interest rate regimes
        if 'Interest_Rate' in available_econ:
            interest_median = df_temporal['Interest_Rate'].median()
            df_temporal['high_interest_regime'] = (df_temporal['Interest_Rate'] > interest_median).astype(int)
            
            # Interest rate trend
            df_temporal['interest_rate_rising'] = (
                df_temporal['Interest_Rate'] > df_temporal['Interest_Rate'].shift(1)
            ).astype(int).fillna(0)
            
            features.extend(['high_interest_regime', 'interest_rate_rising'])
        
        # Inflation regimes
        if 'CPI' in available_econ:
            cpi_median = df_temporal['CPI'].median()
            df_temporal['high_inflation_regime'] = (df_temporal['CPI'] > cpi_median).astype(int)
            
            df_temporal['inflation_accelerating'] = (
                df_temporal['CPI'] > df_temporal['CPI'].shift(1)
            ).astype(int).fillna(0)
            
            features.extend(['high_inflation_regime', 'inflation_accelerating'])
        
        # Market condition combinations
        if len(available_econ) >= 2:
            # Define market conditions
            conditions = []
            if 'Interest_Rate' in available_econ and 'CPI' in available_econ:
                df_temporal['favorable_monetary_condition'] = (
                    (df_temporal['Interest_Rate'] < df_temporal['Interest_Rate'].median()) &
                    (df_temporal['CPI'] < df_temporal['CPI'].median())
                ).astype(int)
                
                df_temporal['challenging_monetary_condition'] = (
                    (df_temporal['Interest_Rate'] > df_temporal['Interest_Rate'].median()) &
                    (df_temporal['CPI'] > df_temporal['CPI'].median())
                ).astype(int)
                
                features.extend(['favorable_monetary_condition', 'challenging_monetary_condition'])
        
        print(f"Created {len(features)} temporal and market features")
        return df_temporal, features
    
    def create_property_temporal_interactions(self, df: pd.DataFrame, features: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """Create interactions between property features and temporal/market conditions"""
        print("Creating property-temporal interaction features...")
        
        df_interactions = df.copy()
        interaction_features = features.copy()
        
        # Property type - temporal interactions
        if 'Property Type' in df_interactions.columns:
            # Encode property type first
            property_type_encoded = pd.get_dummies(df_interactions['Property Type'], prefix='PropType')
            df_interactions = pd.concat([df_interactions, property_type_encoded], axis=1)
            
            # Interact with economic conditions
            if 'Interest_Rate' in df_interactions.columns:
                for prop_col in property_type_encoded.columns:
                    interaction_name = f'{prop_col}_interest_sensitivity'
                    df_interactions[interaction_name] = (
                        df_interactions[prop_col] * df_interactions['Interest_Rate']
                    )
                    interaction_features.append(interaction_name)
        
        # Location - market timing interactions
        if 'District' in df_interactions.columns and 'market_cycle_position' in df_interactions.columns:
            # District premium in different market cycles
            district_encoded = pd.get_dummies(df_interactions['District'], prefix='District')
            df_interactions = pd.concat([df_interactions, district_encoded], axis=1)
            
            for district_col in district_encoded.columns[:10]:  # Limit to top 10 districts
                interaction_name = f'{district_col}_market_timing'
                df_interactions[interaction_name] = (
                    df_interactions[district_col] * df_interactions['market_cycle_position']
                )
                interaction_features.append(interaction_name)
        
        print(f"Added {len(interaction_features) - len(features)} interaction features")
        return df_interactions, interaction_features
    
    def intelligent_feature_selection(self, X: pd.DataFrame, y: pd.Series, max_features: int = 60) -> List[str]:
        """Enhanced feature selection for temporal and market features"""
        print(f"🎯 INTELLIGENT FEATURE SELECTION (target: {max_features} features)")
        print("=" * 60)
        
        # Remove features with zero variance
        from sklearn.feature_selection import VarianceThreshold
        variance_selector = VarianceThreshold(threshold=0.01)
        X_variance = variance_selector.fit_transform(X)
        variance_features = X.columns[variance_selector.get_support()].tolist()
        
        print(f"After variance filtering: {len(variance_features)} features")
        
        # Statistical feature selection
        X_var = X[variance_features]
        selector = SelectKBest(score_func=f_regression, k=min(max_features * 2, len(variance_features)))
        X_selected = selector.fit_transform(X_var, y)
        statistical_features = X_var.columns[selector.get_support()].tolist()
        
        print(f"After statistical selection: {len(statistical_features)} features")
        
        # Tree-based feature importance with temporal awareness
        rf = RandomForestRegressor(
            n_estimators=200, 
            max_depth=12, 
            min_samples_split=10,
            random_state=42, 
            n_jobs=-1
        )
        rf.fit(X[statistical_features], y)
        
        feature_importance = pd.DataFrame({
            'feature': statistical_features,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Prioritize temporal and market features
        temporal_keywords = ['year', 'month', 'quarter', 'seasonal', 'cycle', 'trend', 'momentum', 
                           'regime', 'condition', 'timing', 'CPI', 'GDP', 'Interest', 'economic']
        
        feature_importance['is_temporal'] = feature_importance['feature'].apply(
            lambda x: any(keyword in x.lower() for keyword in temporal_keywords)
        )
        
        # Select mix of temporal and other important features
        temporal_features = feature_importance[feature_importance['is_temporal']].head(max_features//2)
        other_features = feature_importance[~feature_importance['is_temporal']].head(max_features//2)
        
        selected_features = pd.concat([temporal_features, other_features]).sort_values('importance', ascending=False)
        top_features = selected_features.head(max_features)['feature'].tolist()
        
        print(f"Final feature selection: {len(top_features)} features")
        print(f"Temporal/Market features: {len(temporal_features)}")
        print(f"Other important features: {len(other_features)}")
        
        print("\nTop 15 most important features:")
        for i, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
            temporal_flag = "📊" if row['is_temporal'] else "🏢"
            print(f"  {i:2d}. {temporal_flag} {row['feature']}: {row['importance']:.4f}")
        
        return top_features

def create_enhanced_model_pipeline_with_cv(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                                         y_train: pd.Series, y_test: pd.Series,
                                         cv_folds: int = 5) -> Dict[str, Any]:
    """Enhanced model pipeline with cross-validation to prevent overfitting"""
    print(f"🚀 ENHANCED MODEL PIPELINE WITH CROSS-VALIDATION")
    print("=" * 70)
    
    # Advanced preprocessing
    # 1. Log transformation for target (reduces skewness)
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    
    # 2. Robust scaling for features (handles outliers better)
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    # Setup Time Series Cross-Validation
    print(f"Setting up {cv_folds}-fold time series cross-validation...")
    tscv = TimeSeriesSplit(n_splits=cv_folds)
    
    # Enhanced models optimized for temporal patterns
    models = {}
    
    # Tree-based models (handle temporal interactions well)
    models['RandomForest_Enhanced'] = RandomForestRegressor(
        n_estimators=200,  # Reduced to prevent overfitting
        max_depth=15,      # Reduced depth
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    models['ExtraTrees_Enhanced'] = ExtraTreesRegressor(
        n_estimators=200,  # Reduced
        max_depth=15,      # Reduced depth
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    
    # Gradient boosting models (excellent for temporal patterns)
    models['GradientBoosting_Enhanced'] = GradientBoostingRegressor(
        n_estimators=200,  # Reduced
        max_depth=6,       # Reduced depth
        learning_rate=0.1, # Higher learning rate
        subsample=0.8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    
    # Advanced models if available
    if XGBOOST_AVAILABLE:
        models['XGBoost_Enhanced'] = xgb.XGBRegressor(
            n_estimators=200,    # Reduced
            max_depth=6,         # Reduced depth
            learning_rate=0.1,   # Higher learning rate
            subsample=0.8,
            colsample_bytree=0.8,
            colsample_bylevel=0.8,
            reg_alpha=0.5,       # Increased regularization
            reg_lambda=2.0,      # Increased regularization
            random_state=42,
            n_jobs=-1
        )
    
    if LIGHTGBM_AVAILABLE:
        models['LightGBM_Enhanced'] = lgb.LGBMRegressor(
            n_estimators=200,     # Reduced
            max_depth=6,          # Reduced depth
            learning_rate=0.1,    # Higher learning rate
            num_leaves=31,        # Reduced leaves
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,        # Increased regularization
            reg_lambda=2.0,       # Increased regularization
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )
    
    if CATBOOST_AVAILABLE:
        models['CatBoost_Enhanced'] = cb.CatBoostRegressor(
            iterations=200,       # Reduced
            depth=6,              # Reduced depth
            learning_rate=0.1,    # Higher learning rate
            l2_leaf_reg=5,        # Increased regularization
            subsample=0.8,
            colsample_bylevel=0.8,
            random_seed=42,
            verbose=False
        )
    
    # Linear models with regularization (naturally prevent overfitting)
    models['Ridge_Enhanced'] = Ridge(alpha=5.0, random_state=42)  # Increased regularization
    models['ElasticNet_Enhanced'] = ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42)  # Increased regularization
    
    # Cross-validation and testing
    results = {}
    
    for model_name, model in models.items():
        print(f"Training {model_name} with cross-validation...")
        
        try:
            # Perform cross-validation
            cv_scores = cross_val_score(
                model, X_train_scaled, y_train_log, 
                cv=tscv, 
                scoring='r2',
                n_jobs=-1
            )
            
            cv_rmse_scores = -cross_val_score(
                model, X_train_scaled, y_train_log,
                cv=tscv,
                scoring='neg_root_mean_squared_error',
                n_jobs=-1
            )
            
            # Train final model on full training set
            model.fit(X_train_scaled, y_train_log)
            
            # Predict on test set
            y_pred_log = model.predict(X_test_scaled)
            y_pred = np.expm1(y_pred_log)
            
            # Calculate test metrics
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            test_mae = mean_absolute_error(y_test, y_pred)
            test_r2 = r2_score(y_test, y_pred)
            
            # MAPE calculation
            mask = y_test > 0
            test_mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
            
            # Cross-validation statistics
            cv_r2_mean = cv_scores.mean()
            cv_r2_std = cv_scores.std()
            cv_rmse_mean = cv_rmse_scores.mean()
            cv_rmse_std = cv_rmse_scores.std()
            
            # Overfitting detection
            overfitting_score = test_r2 - cv_r2_mean  # Negative means overfitting
            overfitting_threshold = -0.05  # 5% drop is concerning
            is_overfitting = overfitting_score < overfitting_threshold
            
            results[model_name] = {
                'Test_RMSE': test_rmse,
                'Test_MAE': test_mae,
                'Test_R²': test_r2,
                'Test_MAPE': test_mape,
                'CV_R²_Mean': cv_r2_mean,
                'CV_R²_Std': cv_r2_std,
                'CV_RMSE_Mean': cv_rmse_mean,
                'CV_RMSE_Std': cv_rmse_std,
                'Overfitting_Score': overfitting_score,
                'Is_Overfitting': is_overfitting,
                'Model': model
            }
            
            # Performance indicators
            if is_overfitting:
                performance_icon = "⚠️"  # Warning for overfitting
                overfitting_text = f"(OVERFITTING: {overfitting_score:.3f})"
            elif test_r2 >= 0.9:
                performance_icon = "🎯"
                overfitting_text = f"(Stable: {overfitting_score:.3f})"
            elif test_r2 >= 0.8:
                performance_icon = "✅"
                overfitting_text = f"(Good: {overfitting_score:.3f})"
            else:
                performance_icon = "❌"
                overfitting_text = f"(Poor: {overfitting_score:.3f})"
            
            print(f"  {performance_icon} Test R²: {test_r2:.4f}, CV R²: {cv_r2_mean:.4f}±{cv_r2_std:.4f} {overfitting_text}")
            
        except Exception as e:
            print(f"  ❌ Failed: {e}")
            continue
    
    return results

def main_enhanced_temporal_pipeline():
    """Main function for enhanced temporal and market features pipeline"""
    
    print("🏆 ENHANCED REAL ESTATE MODEL - TEMPORAL & MARKET FOCUS")
    print("Target: 80-90% R² with Advanced Temporal and Market Features")
    print("=" * 80)
    
    try:
        # Load data
        print("📁 Loading data...")
        df = pd.read_csv('main-feature-finnal/real_estate_data_filled.csv')
        print(f"Loaded dataset: {len(df):,} samples, {len(df.columns)} features")
        
        # Clean and convert Transaction Date first
        df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], errors='coerce')
        df = df.dropna(subset=['Transaction Date'])  # Remove rows with invalid dates
        
        # Filter for realistic dates (assuming real estate data should be from 1990 onwards)
        min_realistic_date = pd.Timestamp('1990-01-01')
        max_realistic_date = pd.Timestamp.now() + pd.DateOffset(years=1)  # Allow 1 year in future
        
        before_date_filter = len(df)
        df = df[(df['Transaction Date'] >= min_realistic_date) & 
                (df['Transaction Date'] <= max_realistic_date)]
        
        print(f"After date cleaning: {len(df):,} samples")
        print(f"Removed {before_date_filter - len(df):,} samples with unrealistic dates")
        print(f"Date range: {df['Transaction Date'].min()} to {df['Transaction Date'].max()}")
        
        # Initialize enhanced processor
        processor = EnhancedTemporalMarketProcessor()
        
        # Step 1: Create comprehensive temporal and market features
        df_enhanced, temporal_features = processor.create_advanced_temporal_features(df)
        
        # Step 2: Create property-temporal interactions
        df_final, all_features = processor.create_property_temporal_interactions(df_enhanced, temporal_features)
        
        # Step 3: Prepare features and target
        target_col = 'Transaction Price'
        
        # Filter for valid numeric features
        feature_cols = []
        for col in all_features:
            if col in df_final.columns:
                if df_final[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                    feature_cols.append(col)
        
        X = df_final[feature_cols].copy()
        y = df_final[target_col].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Remove outliers from target
        Q1 = y.quantile(0.25)
        Q3 = y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 2 * IQR
        upper_bound = Q3 + 2 * IQR
        
        mask = (y >= lower_bound) & (y <= upper_bound)
        X = X[mask]
        y = y[mask]
        
        print(f"Dataset after cleaning: {len(X):,} samples, {len(X.columns)} features")
        
        # Step 4: Intelligent feature selection
        selected_features = processor.intelligent_feature_selection(X, y, max_features=50)
        X_selected = X[selected_features]
        
        # Step 5: Time-aware train-test split
        print(f"📅 Creating time-aware train-test split...")
        
        # Sort by date for temporal split
        df_final_clean = df_final[mask].copy()
        sort_idx = df_final_clean['Transaction Date'].sort_values().index
        X_selected = X_selected.loc[sort_idx]
        y = y.loc[sort_idx]
        
        # Use 80-20 temporal split (train on earlier data, test on later data)
        split_idx = int(len(X_selected) * 0.8)
        X_train = X_selected.iloc[:split_idx]
        X_test = X_selected.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        train_dates = df_final_clean.loc[X_train.index, 'Transaction Date']
        test_dates = df_final_clean.loc[X_test.index, 'Transaction Date']
        
        print(f"Training set: {len(X_train):,} samples ({train_dates.min()} to {train_dates.max()})")
        print(f"Test set: {len(X_test):,} samples ({test_dates.min()} to {test_dates.max()})")
        
        # Step 6: Enhanced model pipeline
        results = create_enhanced_model_pipeline_with_cv(X_train, X_test, y_train, y_test)
        
        # Display results
        print(f"\n🏆 ENHANCED RESULTS - TEMPORAL & MARKET FEATURES")
        print("=" * 70)
        
        # Sort by R²
        sorted_results = sorted(results.items(), key=lambda x: x[1]['Test_R²'], reverse=True)
        
        best_r2 = 0
        best_model_name = None
        
        for rank, (model_name, metrics) in enumerate(sorted_results, 1):
            r2 = metrics['Test_R²']
            performance_icon = "🎯" if r2 >= 0.9 else "✅" if r2 >= 0.8 else "⚠️" if r2 >= 0.6 else "❌"
            
            print(f"\n{rank}. {model_name}:")
            print(f"   {performance_icon} R²: {r2:.4f} ({r2*100:.2f}%)")
            print(f"   RMSE: ${metrics['Test_RMSE']:,.0f}")
            print(f"   MAE: ${metrics['Test_MAE']:,.0f}")
            print(f"   MAPE: {metrics['Test_MAPE']:.2f}%")
            
            if r2 > best_r2:
                best_r2 = r2
                best_model_name = model_name
        
        # Performance assessment
        print(f"\n📊 PERFORMANCE ASSESSMENT:")
        print(f"   Best model: {best_model_name}")
        print(f"   Best R²: {best_r2:.4f} ({best_r2*100:.2f}%)")
        
        if best_r2 >= 0.9:
            print("   🎉 EXCELLENT: Achieved 90%+ R² target!")
        elif best_r2 >= 0.8:
            print("   🎯 SUCCESS: Achieved 80%+ R² target!")
        elif best_r2 >= 0.7:
            print("   ✅ VERY GOOD: 70%+ achieved, close to target")
        elif best_r2 >= 0.6:
            print("   ⚠️ GOOD: 60%+ achieved, needs improvement")
        else:
            print("   ❌ NEEDS WORK: Below 60%, requires optimization")
        
        # Save enhanced results
        results_df = pd.DataFrame({
            k: {metric: v[metric] for metric in ['Test_R²', 'Test_RMSE', 'Test_MAE', 'Test_MAPE']} 
            for k, v in results.items()
        }).T
        results_df.to_csv('main-feature-finnal/enhanced_temporal_market_results.csv')
        
        print(f"\n💾 Results saved to 'enhanced_temporal_market_results.csv'")
        
        # Feature importance analysis
        if best_model_name and hasattr(results[best_model_name]['Model'], 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': X_selected.columns,
                'importance': results[best_model_name]['Model'].feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\n🔍 TOP FEATURES FROM BEST MODEL ({best_model_name}):")
            temporal_keywords = ['year', 'month', 'quarter', 'seasonal', 'cycle', 'trend', 
                               'momentum', 'regime', 'condition', 'timing', 'CPI', 'GDP', 'Interest']
            
            for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
                is_temporal = any(keyword in row['feature'].lower() for keyword in temporal_keywords)
                icon = "📊" if is_temporal else "🏢"
                print(f"  {i:2d}. {icon} {row['feature']}: {row['importance']:.4f}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = main_enhanced_temporal_pipeline()