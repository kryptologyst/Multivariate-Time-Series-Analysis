"""
Main analysis module for multivariate time series analysis.

This module provides a comprehensive analysis pipeline that integrates
data generation, preprocessing, forecasting, anomaly detection, and visualization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import warnings
from datetime import datetime

from .data_utils import TimeSeriesGenerator, DataPreprocessor, load_real_data
from .forecasting import (
    VARForecaster, ARIMAForecaster, ProphetForecaster, 
    LSTMForecaster, EnsembleForecaster
)
from .anomaly_detection import (
    StatisticalAnomalyDetector, IsolationForestDetector, 
    AutoencoderDetector, MultivariateAnomalyDetector
)
from .visualization import TimeSeriesVisualizer

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class MultivariateTimeSeriesAnalyzer:
    """
    Comprehensive analyzer for multivariate time series data.
    
    This class provides an end-to-end pipeline for analyzing multivariate
    time series data including forecasting, anomaly detection, and visualization.
    """
    
    def __init__(
        self,
        use_real_data: bool = False,
        data_source: Optional[str] = None,
        random_state: Optional[int] = 42
    ):
        """
        Initialize the analyzer.
        
        Args:
            use_real_data: Whether to use real data (requires yfinance)
            data_source: Data source identifier (e.g., stock symbol)
            random_state: Random seed for reproducibility
        """
        self.use_real_data = use_real_data
        self.data_source = data_source or "GOOG"
        self.random_state = random_state
        
        # Initialize components
        self.data_generator = TimeSeriesGenerator(random_state=random_state)
        self.preprocessor = DataPreprocessor()
        self.visualizer = TimeSeriesVisualizer()
        
        # Data storage
        self.raw_data = None
        self.processed_data = None
        self.forecasts = {}
        self.anomaly_results = {}
        
        # Model storage
        self.forecasters = {}
        self.anomaly_detectors = {}
        
        logger.info("MultivariateTimeSeriesAnalyzer initialized")
    
    def load_data(
        self,
        start_date: str = "2020-01-01",
        end_date: str = "2023-01-01",
        n_observations: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Load or generate time series data.
        
        Args:
            start_date: Start date for data
            end_date: End date for data
            n_observations: Number of observations (for synthetic data)
            
        Returns:
            DataFrame with time series data
        """
        if self.use_real_data:
            try:
                self.raw_data = load_real_data(
                    symbol=self.data_source,
                    start_date=start_date,
                    end_date=end_date
                )
                logger.info(f"Loaded real data for {self.data_source}")
            except Exception as e:
                logger.warning(f"Failed to load real data: {e}")
                logger.info("Falling back to synthetic data")
                self.raw_data = self.data_generator.generate_stock_data(
                    start_date=start_date,
                    end_date=end_date
                )
        else:
            if n_observations:
                self.raw_data = self.data_generator.generate_stock_data(
                    n_days=n_observations
                )
            else:
                self.raw_data = self.data_generator.generate_stock_data(
                    start_date=start_date,
                    end_date=end_date
                )
            logger.info("Generated synthetic data")
        
        return self.raw_data
    
    def preprocess_data(
        self,
        method: str = 'diff',
        normalize: bool = False,
        normalization_method: str = 'minmax'
    ) -> pd.DataFrame:
        """
        Preprocess the loaded data.
        
        Args:
            method: Stationarity method ('diff', 'log_diff', 'detrend')
            normalize: Whether to normalize the data
            normalization_method: Normalization method ('minmax', 'zscore', 'robust')
            
        Returns:
            Preprocessed DataFrame
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Make stationary
        self.processed_data = self.preprocessor.make_stationary(
            self.raw_data, method=method
        )
        
        # Normalize if requested
        if normalize:
            self.processed_data = self.preprocessor.normalize_data(
                self.processed_data, method=normalization_method
            )
        
        logger.info(f"Data preprocessed using {method} method")
        return self.processed_data
    
    def fit_forecasters(
        self,
        models: List[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Fit multiple forecasting models.
        
        Args:
            models: List of models to fit ('var', 'arima', 'prophet', 'lstm', 'ensemble')
            **kwargs: Additional parameters for specific models
            
        Returns:
            Dictionary with fitted models
        """
        if models is None:
            models = ['var', 'arima', 'prophet']
        
        if self.processed_data is None:
            raise ValueError("No processed data available. Call preprocess_data() first.")
        
        self.forecasters = {}
        
        for model_name in models:
            try:
                if model_name.lower() == 'var':
                    forecaster = VARForecaster(
                        max_lags=kwargs.get('var_max_lags', 15),
                        ic=kwargs.get('var_ic', 'aic')
                    )
                
                elif model_name.lower() == 'arima':
                    forecaster = ARIMAForecaster(
                        order=kwargs.get('arima_order', None),
                        auto_arima=kwargs.get('arima_auto', True)
                    )
                
                elif model_name.lower() == 'prophet':
                    forecaster = ProphetForecaster(
                        seasonality_mode=kwargs.get('prophet_seasonality', 'additive'),
                        yearly_seasonality=kwargs.get('prophet_yearly', True)
                    )
                
                elif model_name.lower() == 'lstm':
                    forecaster = LSTMForecaster(
                        sequence_length=kwargs.get('lstm_seq_len', 60),
                        hidden_units=kwargs.get('lstm_units', 50),
                        epochs=kwargs.get('lstm_epochs', 100)
                    )
                
                elif model_name.lower() == 'ensemble':
                    # Create ensemble with available models
                    ensemble_models = []
                    if 'var' in self.forecasters:
                        ensemble_models.append(self.forecasters['var'])
                    if 'arima' in self.forecasters:
                        ensemble_models.append(self.forecasters['arima'])
                    
                    if ensemble_models:
                        forecaster = EnsembleForecaster(ensemble_models)
                    else:
                        logger.warning("No models available for ensemble")
                        continue
                
                else:
                    logger.warning(f"Unknown model: {model_name}")
                    continue
                
                # Fit the model
                fitted_model = forecaster.fit(self.processed_data)
                self.forecasters[model_name] = fitted_model
                
                logger.info(f"Successfully fitted {model_name} model")
                
            except Exception as e:
                logger.error(f"Failed to fit {model_name} model: {e}")
                continue
        
        logger.info(f"Fitted {len(self.forecasters)} forecasting models")
        return self.forecasters
    
    def generate_forecasts(
        self,
        steps: int = 30,
        models: Optional[List[str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate forecasts using fitted models.
        
        Args:
            steps: Number of steps to forecast
            models: List of models to use (if None, use all fitted models)
            
        Returns:
            Dictionary with forecasts from each model
        """
        if not self.forecasters:
            raise ValueError("No models fitted. Call fit_forecasters() first.")
        
        if models is None:
            models = list(self.forecasters.keys())
        
        self.forecasts = {}
        
        for model_name in models:
            if model_name in self.forecasters:
                try:
                    forecast = self.forecasters[model_name].predict(steps)
                    self.forecasts[model_name] = forecast
                    logger.info(f"Generated forecast for {model_name}")
                except Exception as e:
                    logger.error(f"Failed to generate forecast for {model_name}: {e}")
        
        logger.info(f"Generated forecasts from {len(self.forecasts)} models")
        return self.forecasts
    
    def fit_anomaly_detectors(
        self,
        methods: List[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Fit multiple anomaly detection models.
        
        Args:
            methods: List of detection methods ('statistical', 'isolation_forest', 'autoencoder', 'multivariate')
            **kwargs: Additional parameters for specific methods
            
        Returns:
            Dictionary with fitted detectors
        """
        if methods is None:
            methods = ['statistical', 'isolation_forest']
        
        if self.processed_data is None:
            raise ValueError("No processed data available. Call preprocess_data() first.")
        
        self.anomaly_detectors = {}
        
        for method_name in methods:
            try:
                if method_name.lower() == 'statistical':
                    detector = StatisticalAnomalyDetector(
                        method=kwargs.get('stat_method', 'zscore'),
                        threshold=kwargs.get('stat_threshold', 3.0)
                    )
                
                elif method_name.lower() == 'isolation_forest':
                    detector = IsolationForestDetector(
                        contamination=kwargs.get('if_contamination', 0.1),
                        random_state=self.random_state
                    )
                
                elif method_name.lower() == 'autoencoder':
                    detector = AutoencoderDetector(
                        encoding_dim=kwargs.get('ae_encoding_dim', 10),
                        sequence_length=kwargs.get('ae_seq_len', 60),
                        epochs=kwargs.get('ae_epochs', 100)
                    )
                
                elif method_name.lower() == 'multivariate':
                    # Create multivariate detector with multiple methods
                    base_detectors = []
                    if 'statistical' in self.anomaly_detectors:
                        base_detectors.append(self.anomaly_detectors['statistical'])
                    if 'isolation_forest' in self.anomaly_detectors:
                        base_detectors.append(self.anomaly_detectors['isolation_forest'])
                    
                    if base_detectors:
                        detector = MultivariateAnomalyDetector(
                            base_detectors,
                            voting_method=kwargs.get('mv_voting', 'majority')
                        )
                    else:
                        logger.warning("No base detectors available for multivariate")
                        continue
                
                else:
                    logger.warning(f"Unknown anomaly detection method: {method_name}")
                    continue
                
                # Fit the detector
                fitted_detector = detector.fit(self.processed_data)
                self.anomaly_detectors[method_name] = fitted_detector
                
                logger.info(f"Successfully fitted {method_name} anomaly detector")
                
            except Exception as e:
                logger.error(f"Failed to fit {method_name} detector: {e}")
                continue
        
        logger.info(f"Fitted {len(self.anomaly_detectors)} anomaly detectors")
        return self.anomaly_detectors
    
    def detect_anomalies(
        self,
        methods: Optional[List[str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Detect anomalies using fitted detectors.
        
        Args:
            methods: List of methods to use (if None, use all fitted detectors)
            
        Returns:
            Dictionary with anomaly detection results
        """
        if not self.anomaly_detectors:
            raise ValueError("No detectors fitted. Call fit_anomaly_detectors() first.")
        
        if methods is None:
            methods = list(self.anomaly_detectors.keys())
        
        self.anomaly_results = {}
        
        for method_name in methods:
            if method_name in self.anomaly_detectors:
                try:
                    anomalies = self.anomaly_detectors[method_name].predict(self.processed_data)
                    self.anomaly_results[method_name] = anomalies
                    logger.info(f"Detected anomalies using {method_name}")
                except Exception as e:
                    logger.error(f"Failed to detect anomalies using {method_name}: {e}")
        
        logger.info(f"Detected anomalies using {len(self.anomaly_results)} methods")
        return self.anomaly_results
    
    def create_visualizations(
        self,
        save_plots: bool = False,
        plot_dir: str = "plots"
    ) -> None:
        """
        Create comprehensive visualizations.
        
        Args:
            save_plots: Whether to save plots to files
            plot_dir: Directory to save plots
        """
        if self.raw_data is None:
            raise ValueError("No data available for visualization")
        
        # Basic time series plot
        self.visualizer.plot_time_series(
            self.raw_data,
            title="Multivariate Time Series Data",
            save_path=f"{plot_dir}/time_series.png" if save_plots else None
        )
        
        # Correlation matrix
        if len(self.raw_data.columns) > 1:
            self.visualizer.plot_correlation_matrix(
                self.raw_data,
                title="Correlation Matrix",
                save_path=f"{plot_dir}/correlation.png" if save_plots else None
            )
        
        # Distribution plots
        self.visualizer.plot_distribution(
            self.raw_data,
            title="Data Distribution",
            save_path=f"{plot_dir}/distribution.png" if save_plots else None
        )
        
        # Forecasts
        if self.forecasts:
            for model_name, forecast in self.forecasts.items():
                self.visualizer.plot_forecast(
                    self.raw_data,
                    forecast,
                    title=f"Forecast - {model_name.upper()}",
                    save_path=f"{plot_dir}/forecast_{model_name}.png" if save_plots else None
                )
        
        # Anomalies
        if self.anomaly_results:
            for method_name, anomalies in self.anomaly_results.items():
                self.visualizer.plot_anomalies(
                    self.processed_data,
                    anomalies,
                    title=f"Anomaly Detection - {method_name.upper()}",
                    save_path=f"{plot_dir}/anomalies_{method_name}.png" if save_plots else None
                )
        
        # Model comparison
        if len(self.forecasts) > 1:
            self.visualizer.plot_model_comparison(
                self.raw_data,
                self.forecasts,
                title="Model Comparison",
                save_path=f"{plot_dir}/model_comparison.png" if save_plots else None
            )
        
        # Comprehensive dashboard
        self.visualizer.create_dashboard(
            self.raw_data,
            forecasts=self.forecasts,
            anomalies=self.anomaly_results.get('statistical') if self.anomaly_results else None,
            title="Multivariate Time Series Analysis Dashboard",
            save_path=f"{plot_dir}/dashboard.png" if save_plots else None
        )
    
    def run_complete_analysis(
        self,
        start_date: str = "2020-01-01",
        end_date: str = "2023-01-01",
        forecast_steps: int = 30,
        forecast_models: List[str] = None,
        anomaly_methods: List[str] = None,
        save_results: bool = False
    ) -> Dict[str, Any]:
        """
        Run a complete analysis pipeline.
        
        Args:
            start_date: Start date for data
            end_date: End date for data
            forecast_steps: Number of steps to forecast
            forecast_models: List of forecasting models to use
            anomaly_methods: List of anomaly detection methods to use
            save_results: Whether to save results
            
        Returns:
            Dictionary with all analysis results
        """
        logger.info("Starting complete analysis pipeline")
        
        # Load data
        self.load_data(start_date=start_date, end_date=end_date)
        
        # Preprocess data
        self.preprocess_data()
        
        # Fit forecasters
        self.fit_forecasters(models=forecast_models)
        
        # Generate forecasts
        self.generate_forecasts(steps=forecast_steps)
        
        # Fit anomaly detectors
        self.fit_anomaly_detectors(methods=anomaly_methods)
        
        # Detect anomalies
        self.detect_anomalies()
        
        # Create visualizations
        self.create_visualizations(save_plots=save_results)
        
        # Compile results
        results = {
            'raw_data': self.raw_data,
            'processed_data': self.processed_data,
            'forecasts': self.forecasts,
            'anomaly_results': self.anomaly_results,
            'model_info': {
                'forecasters': {name: model.get_model_info() for name, model in self.forecasters.items()},
                'detectors': {name: type(detector).__name__ for name, detector in self.anomaly_detectors.items()}
            }
        }
        
        logger.info("Complete analysis pipeline finished")
        return results
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get summary statistics of the analysis."""
        if self.raw_data is None:
            return {"error": "No data available"}
        
        summary = {
            'data_info': {
                'n_observations': len(self.raw_data),
                'n_variables': len(self.raw_data.columns),
                'date_range': (self.raw_data.index.min(), self.raw_data.index.max()),
                'variables': list(self.raw_data.columns)
            },
            'data_statistics': self.raw_data.describe().to_dict(),
            'correlation_matrix': self.raw_data.corr().to_dict() if len(self.raw_data.columns) > 1 else None,
            'forecast_models': list(self.forecasts.keys()) if self.forecasts else [],
            'anomaly_methods': list(self.anomaly_results.keys()) if self.anomaly_results else []
        }
        
        return summary
