"""
Data generation and preprocessing utilities for multivariate time series analysis.

This module provides functions to generate synthetic multivariate time series
data and preprocess real-world datasets for analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class TimeSeriesGenerator:
    """Generate synthetic multivariate time series data for testing and demonstration."""
    
    def __init__(self, random_state: Optional[int] = None):
        """
        Initialize the time series generator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def generate_stock_data(
        self,
        start_date: str = "2020-01-01",
        end_date: str = "2023-01-01",
        n_days: Optional[int] = None,
        trend_strength: float = 0.1,
        volatility: float = 0.02,
        volume_correlation: float = 0.3
    ) -> pd.DataFrame:
        """
        Generate synthetic stock price and volume data.
        
        Args:
            start_date: Start date for the time series
            end_date: End date for the time series
            n_days: Number of days to generate (overrides date range)
            trend_strength: Strength of the upward trend
            volatility: Daily volatility level
            volume_correlation: Correlation between price changes and volume
            
        Returns:
            DataFrame with Close and Volume columns
        """
        if n_days is None:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            n_days = (end - start).days
        
        # Generate dates
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        # Generate price series with trend and volatility
        price_changes = np.random.normal(trend_strength, volatility, n_days)
        prices = 100 * np.exp(np.cumsum(price_changes))
        
        # Generate volume series correlated with price changes
        volume_base = np.random.lognormal(15, 0.5, n_days)  # Base volume
        volume_correlation_factor = 1 + volume_correlation * np.abs(price_changes)
        volumes = volume_base * volume_correlation_factor
        
        # Add some anomalies
        anomaly_indices = np.random.choice(n_days, size=int(0.02 * n_days), replace=False)
        prices[anomaly_indices] *= np.random.uniform(0.8, 1.2, len(anomaly_indices))
        volumes[anomaly_indices] *= np.random.uniform(0.5, 2.0, len(anomaly_indices))
        
        df = pd.DataFrame({
            'Close': prices,
            'Volume': volumes
        }, index=dates)
        
        logger.info(f"Generated synthetic stock data with {len(df)} observations")
        return df
    
    def generate_multivariate_data(
        self,
        n_variables: int = 3,
        n_observations: int = 1000,
        trend_strengths: Optional[List[float]] = None,
        volatilities: Optional[List[float]] = None,
        correlations: Optional[Dict[Tuple[int, int], float]] = None
    ) -> pd.DataFrame:
        """
        Generate multivariate time series with specified correlations.
        
        Args:
            n_variables: Number of time series variables
            n_observations: Number of observations
            trend_strengths: List of trend strengths for each variable
            volatilities: List of volatilities for each variable
            correlations: Dictionary of correlations between variables
            
        Returns:
            DataFrame with multivariate time series
        """
        if trend_strengths is None:
            trend_strengths = [0.05] * n_variables
        if volatilities is None:
            volatilities = [0.02] * n_variables
        if correlations is None:
            correlations = {}
        
        # Generate independent random walks
        data = np.zeros((n_observations, n_variables))
        for i in range(n_variables):
            data[:, i] = np.cumsum(
                np.random.normal(trend_strengths[i], volatilities[i], n_observations)
            )
        
        # Apply correlations
        for (i, j), corr in correlations.items():
            if i < n_variables and j < n_variables:
                # Add correlated component
                correlated_component = corr * data[:, j]
                data[:, i] = 0.7 * data[:, i] + 0.3 * correlated_component
        
        # Create column names
        columns = [f'Variable_{i+1}' for i in range(n_variables)]
        
        # Generate dates
        dates = pd.date_range(start='2020-01-01', periods=n_observations, freq='D')
        
        df = pd.DataFrame(data, index=dates, columns=columns)
        logger.info(f"Generated multivariate data with {n_variables} variables and {n_observations} observations")
        return df


class DataPreprocessor:
    """Preprocess time series data for analysis."""
    
    @staticmethod
    def check_stationarity(series: pd.Series, significance_level: float = 0.05) -> Dict[str, Union[bool, float]]:
        """
        Check stationarity using Augmented Dickey-Fuller test.
        
        Args:
            series: Time series to test
            significance_level: Significance level for the test
            
        Returns:
            Dictionary with test results
        """
        from statsmodels.tsa.stattools import adfuller
        
        result = adfuller(series.dropna())
        
        return {
            'is_stationary': result[1] < significance_level,
            'p_value': result[1],
            'test_statistic': result[0],
            'critical_values': result[4]
        }
    
    @staticmethod
    def make_stationary(data: pd.DataFrame, method: str = 'diff') -> pd.DataFrame:
        """
        Make time series stationary using specified method.
        
        Args:
            data: DataFrame with time series
            method: Method to use ('diff', 'log_diff', 'detrend')
            
        Returns:
            Stationary DataFrame
        """
        if method == 'diff':
            return data.diff().dropna()
        elif method == 'log_diff':
            return np.log(data).diff().dropna()
        elif method == 'detrend':
            from scipy import signal
            detrended = data.copy()
            for col in data.columns:
                detrended[col] = signal.detrend(data[col].values)
            return detrended
        else:
            raise ValueError(f"Unknown method: {method}")
    
    @staticmethod
    def normalize_data(data: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
        """
        Normalize time series data.
        
        Args:
            data: DataFrame to normalize
            method: Normalization method ('minmax', 'zscore', 'robust')
            
        Returns:
            Normalized DataFrame
        """
        normalized = data.copy()
        
        if method == 'minmax':
            for col in data.columns:
                min_val = data[col].min()
                max_val = data[col].max()
                normalized[col] = (data[col] - min_val) / (max_val - min_val)
        elif method == 'zscore':
            for col in data.columns:
                mean_val = data[col].mean()
                std_val = data[col].std()
                normalized[col] = (data[col] - mean_val) / std_val
        elif method == 'robust':
            for col in data.columns:
                median_val = data[col].median()
                mad_val = np.median(np.abs(data[col] - median_val))
                normalized[col] = (data[col] - median_val) / mad_val
        
        return normalized


def load_real_data(symbol: str = "GOOG", start_date: str = "2020-01-01", end_date: str = "2023-01-01") -> pd.DataFrame:
    """
    Load real stock data using yfinance.
    
    Args:
        symbol: Stock symbol to download
        start_date: Start date for data
        end_date: End date for data
        
    Returns:
        DataFrame with stock data
    """
    try:
        import yfinance as yf
        df = yf.download(symbol, start=start_date, end=end_date)[["Close", "Volume"]]
        df["Volume"] = df["Volume"] / 1e6  # Scale volume in millions
        logger.info(f"Loaded real data for {symbol} with {len(df)} observations")
        return df
    except ImportError:
        logger.warning("yfinance not available, using synthetic data instead")
        generator = TimeSeriesGenerator()
        return generator.generate_stock_data(start_date, end_date)
    except Exception as e:
        logger.error(f"Error loading real data: {e}")
        generator = TimeSeriesGenerator()
        return generator.generate_stock_data(start_date, end_date)
