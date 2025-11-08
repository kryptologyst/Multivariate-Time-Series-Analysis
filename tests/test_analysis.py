"""
Unit tests for multivariate time series analysis package.

This module contains comprehensive tests for all major components
including data generation, preprocessing, forecasting, and anomaly detection.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import tempfile
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_utils import TimeSeriesGenerator, DataPreprocessor, load_real_data
from src.forecasting import VARForecaster, ARIMAForecaster, ProphetForecaster, LSTMForecaster
from src.anomaly_detection import StatisticalAnomalyDetector, IsolationForestDetector
from src.analysis import MultivariateTimeSeriesAnalyzer
from src.config_manager import ConfigManager, setup_logging


class TestTimeSeriesGenerator:
    """Test cases for TimeSeriesGenerator class."""
    
    def test_init(self):
        """Test generator initialization."""
        generator = TimeSeriesGenerator(random_state=42)
        assert generator.random_state == 42
        assert np.random.get_state()[1][0] == 42
    
    def test_generate_stock_data(self):
        """Test stock data generation."""
        generator = TimeSeriesGenerator(random_state=42)
        data = generator.generate_stock_data(n_days=100)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert 'Close' in data.columns
        assert 'Volume' in data.columns
        assert isinstance(data.index, pd.DatetimeIndex)
    
    def test_generate_multivariate_data(self):
        """Test multivariate data generation."""
        generator = TimeSeriesGenerator(random_state=42)
        data = generator.generate_multivariate_data(n_variables=3, n_observations=200)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 200
        assert len(data.columns) == 3
        assert all(col.startswith('Variable_') for col in data.columns)
    
    def test_data_properties(self):
        """Test data properties like trends and correlations."""
        generator = TimeSeriesGenerator(random_state=42)
        data = generator.generate_stock_data(n_days=1000)
        
        # Check for trends
        close_trend = np.polyfit(range(len(data)), data['Close'], 1)[0]
        assert close_trend > 0  # Should have positive trend
        
        # Check volume correlation with price changes
        price_changes = data['Close'].diff().dropna()
        volume_changes = data['Volume'].diff().dropna()
        correlation = price_changes.corr(volume_changes)
        assert not np.isnan(correlation)


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""
    
    def setup_method(self):
        """Setup test data."""
        generator = TimeSeriesGenerator(random_state=42)
        self.data = generator.generate_stock_data(n_days=100)
        self.preprocessor = DataPreprocessor()
    
    def test_check_stationarity(self):
        """Test stationarity checking."""
        # Test non-stationary data
        result = self.preprocessor.check_stationarity(self.data['Close'])
        assert isinstance(result, dict)
        assert 'is_stationary' in result
        assert 'p_value' in result
        assert 'test_statistic' in result
        
        # Test stationary data (differenced)
        diff_data = self.data['Close'].diff().dropna()
        result = self.preprocessor.check_stationarity(diff_data)
        assert isinstance(result, dict)
    
    def test_make_stationary_diff(self):
        """Test differencing for stationarity."""
        stationary_data = self.preprocessor.make_stationary(self.data, method='diff')
        
        assert isinstance(stationary_data, pd.DataFrame)
        assert len(stationary_data) == len(self.data) - 1  # One less due to differencing
        assert not stationary_data.isnull().all().any()
    
    def test_make_stationary_log_diff(self):
        """Test log differencing for stationarity."""
        # Ensure positive values for log
        positive_data = self.data.copy()
        positive_data = positive_data[positive_data > 0]
        
        stationary_data = self.preprocessor.make_stationary(positive_data, method='log_diff')
        
        assert isinstance(stationary_data, pd.DataFrame)
        assert len(stationary_data) == len(positive_data) - 1
    
    def test_normalize_data_minmax(self):
        """Test min-max normalization."""
        normalized_data = self.preprocessor.normalize_data(self.data, method='minmax')
        
        assert isinstance(normalized_data, pd.DataFrame)
        assert normalized_data.min().min() >= 0
        assert normalized_data.max().max() <= 1
    
    def test_normalize_data_zscore(self):
        """Test z-score normalization."""
        normalized_data = self.preprocessor.normalize_data(self.data, method='zscore')
        
        assert isinstance(normalized_data, pd.DataFrame)
        # Mean should be close to 0, std close to 1
        assert abs(normalized_data.mean().mean()) < 0.1
        assert abs(normalized_data.std().mean() - 1.0) < 0.1


class TestForecasters:
    """Test cases for forecasting models."""
    
    def setup_method(self):
        """Setup test data."""
        generator = TimeSeriesGenerator(random_state=42)
        self.data = generator.generate_stock_data(n_days=200)
        self.preprocessor = DataPreprocessor()
        self.processed_data = self.preprocessor.make_stationary(self.data, method='diff')
    
    def test_var_forecaster(self):
        """Test VAR forecaster."""
        forecaster = VARForecaster(max_lags=5)
        
        # Fit model
        fitted_model = forecaster.fit(self.processed_data)
        assert fitted_model is forecaster
        
        # Generate forecast
        forecast = forecaster.predict(steps=10)
        assert isinstance(forecast, pd.DataFrame)
        assert len(forecast) == 10
        assert len(forecast.columns) == len(self.processed_data.columns)
        
        # Check model info
        info = forecaster.get_model_info()
        assert 'model_type' in info
        assert info['model_type'] == 'VAR'
    
    def test_arima_forecaster(self):
        """Test ARIMA forecaster."""
        forecaster = ARIMAForecaster(auto_arima=False, order=(1, 1, 1))
        
        # Fit model
        fitted_model = forecaster.fit(self.processed_data)
        assert fitted_model is forecaster
        
        # Generate forecast
        forecast = forecaster.predict(steps=10)
        assert isinstance(forecast, pd.DataFrame)
        assert len(forecast) == 10
        assert len(forecast.columns) == len(self.processed_data.columns)
    
    def test_prophet_forecaster(self):
        """Test Prophet forecaster."""
        forecaster = ProphetForecaster()
        
        # Fit model
        fitted_model = forecaster.fit(self.processed_data)
        assert fitted_model is forecaster
        
        # Generate forecast
        forecast = forecaster.predict(steps=10)
        assert isinstance(forecast, pd.DataFrame)
        assert len(forecast) == 10
        assert len(forecast.columns) == len(self.processed_data.columns)


class TestAnomalyDetectors:
    """Test cases for anomaly detection methods."""
    
    def setup_method(self):
        """Setup test data."""
        generator = TimeSeriesGenerator(random_state=42)
        self.data = generator.generate_stock_data(n_days=200)
        self.preprocessor = DataPreprocessor()
        self.processed_data = self.preprocessor.make_stationary(self.data, method='diff')
    
    def test_statistical_detector(self):
        """Test statistical anomaly detector."""
        detector = StatisticalAnomalyDetector(method='zscore', threshold=2.0)
        
        # Fit detector
        fitted_detector = detector.fit(self.processed_data)
        assert fitted_detector is detector
        
        # Get anomaly scores
        scores = detector.get_anomaly_scores(self.processed_data)
        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == len(self.processed_data)
        
        # Detect anomalies
        anomalies = detector.predict(self.processed_data)
        assert isinstance(anomalies, pd.DataFrame)
        assert len(anomalies) == len(self.processed_data)
        assert anomalies.dtypes.all() == bool
    
    def test_isolation_forest_detector(self):
        """Test Isolation Forest detector."""
        detector = IsolationForestDetector(contamination=0.1)
        
        # Fit detector
        fitted_detector = detector.fit(self.processed_data)
        assert fitted_detector is detector
        
        # Get anomaly scores
        scores = detector.get_anomaly_scores(self.processed_data)
        assert isinstance(scores, pd.DataFrame)
        
        # Detect anomalies
        anomalies = detector.predict(self.processed_data)
        assert isinstance(anomalies, pd.DataFrame)
        assert len(anomalies) == len(self.processed_data)


class TestMultivariateAnalyzer:
    """Test cases for the main analyzer class."""
    
    def test_init(self):
        """Test analyzer initialization."""
        analyzer = MultivariateTimeSeriesAnalyzer(
            use_real_data=False,
            random_state=42
        )
        
        assert analyzer.use_real_data is False
        assert analyzer.random_state == 42
        assert analyzer.raw_data is None
        assert analyzer.processed_data is None
    
    def test_load_data(self):
        """Test data loading."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        data = analyzer.load_data(n_observations=100)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert analyzer.raw_data is not None
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        processed_data = analyzer.preprocess_data()
        
        assert isinstance(processed_data, pd.DataFrame)
        assert analyzer.processed_data is not None
    
    def test_fit_forecasters(self):
        """Test forecaster fitting."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        analyzer.preprocess_data()
        
        forecasters = analyzer.fit_forecasters(models=['var', 'arima'])
        
        assert isinstance(forecasters, dict)
        assert len(forecasters) > 0
    
    def test_generate_forecasts(self):
        """Test forecast generation."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        analyzer.preprocess_data()
        analyzer.fit_forecasters(models=['var'])
        
        forecasts = analyzer.generate_forecasts(steps=10)
        
        assert isinstance(forecasts, dict)
        assert len(forecasts) > 0
    
    def test_fit_anomaly_detectors(self):
        """Test anomaly detector fitting."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        analyzer.preprocess_data()
        
        detectors = analyzer.fit_anomaly_detectors(methods=['statistical'])
        
        assert isinstance(detectors, dict)
        assert len(detectors) > 0
    
    def test_detect_anomalies(self):
        """Test anomaly detection."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        analyzer.preprocess_data()
        analyzer.fit_anomaly_detectors(methods=['statistical'])
        
        anomalies = analyzer.detect_anomalies()
        
        assert isinstance(anomalies, dict)
        assert len(anomalies) > 0
    
    def test_run_complete_analysis(self):
        """Test complete analysis pipeline."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        
        results = analyzer.run_complete_analysis(
            start_date="2020-01-01",
            end_date="2020-06-01",
            forecast_steps=10,
            forecast_models=['var'],
            anomaly_methods=['statistical']
        )
        
        assert isinstance(results, dict)
        assert 'raw_data' in results
        assert 'processed_data' in results
        assert 'forecasts' in results
        assert 'anomaly_results' in results
    
    def test_get_summary_statistics(self):
        """Test summary statistics generation."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        analyzer.load_data(n_observations=100)
        
        summary = analyzer.get_summary_statistics()
        
        assert isinstance(summary, dict)
        assert 'data_info' in summary
        assert 'data_statistics' in summary


class TestConfigManager:
    """Test cases for configuration management."""
    
    def test_init_default(self):
        """Test default configuration initialization."""
        config_manager = ConfigManager()
        assert isinstance(config_manager.config, dict)
    
    def test_get_set(self):
        """Test configuration get/set operations."""
        config_manager = ConfigManager()
        
        # Test setting and getting values
        config_manager.set('test.value', 42)
        assert config_manager.get('test.value') == 42
        
        # Test default value
        assert config_manager.get('nonexistent.key', 'default') == 'default'
    
    def test_config_sections(self):
        """Test configuration section access."""
        config_manager = ConfigManager()
        
        data_config = config_manager.get_data_config()
        assert isinstance(data_config, dict)
        
        preprocessing_config = config_manager.get_preprocessing_config()
        assert isinstance(preprocessing_config, dict)
    
    def test_save_load(self):
        """Test configuration save/load."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            config_manager = ConfigManager()
            config_manager.set('test.value', 42)
            config_manager.save(temp_path)
            
            # Load configuration
            new_config_manager = ConfigManager(temp_path)
            assert new_config_manager.get('test.value') == 42
            
        finally:
            os.unlink(temp_path)


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_analysis(self):
        """Test complete end-to-end analysis."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        
        # Run analysis with minimal parameters for speed
        results = analyzer.run_complete_analysis(
            start_date="2020-01-01",
            end_date="2020-03-01",
            forecast_steps=5,
            forecast_models=['var'],
            anomaly_methods=['statistical']
        )
        
        # Verify all components are present
        assert 'raw_data' in results
        assert 'processed_data' in results
        assert 'forecasts' in results
        assert 'anomaly_results' in results
        assert 'model_info' in results
        
        # Verify data integrity
        assert len(results['raw_data']) > 0
        assert len(results['processed_data']) > 0
        assert len(results['forecasts']) > 0
        assert len(results['anomaly_results']) > 0
    
    def test_multiple_models(self):
        """Test analysis with multiple models."""
        analyzer = MultivariateTimeSeriesAnalyzer(random_state=42)
        
        results = analyzer.run_complete_analysis(
            start_date="2020-01-01",
            end_date="2020-06-01",
            forecast_steps=10,
            forecast_models=['var', 'arima'],
            anomaly_methods=['statistical', 'isolation_forest']
        )
        
        # Check that multiple models were used
        assert len(results['forecasts']) >= 2
        assert len(results['anomaly_results']) >= 2


if __name__ == "__main__":
    pytest.main([__file__])
