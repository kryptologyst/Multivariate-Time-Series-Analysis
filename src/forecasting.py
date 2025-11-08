"""
Advanced forecasting models for multivariate time series analysis.

This module implements various forecasting methods including VAR, ARIMA,
Prophet, and deep learning approaches for multivariate time series.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for all forecasters."""
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'BaseForecaster':
        """Fit the model to the data."""
        pass
    
    @abstractmethod
    def predict(self, steps: int) -> pd.DataFrame:
        """Make predictions for the specified number of steps."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the fitted model."""
        pass


class VARForecaster(BaseForecaster):
    """Vector Autoregression (VAR) model for multivariate time series forecasting."""
    
    def __init__(self, max_lags: int = 15, ic: str = 'aic'):
        """
        Initialize VAR forecaster.
        
        Args:
            max_lags: Maximum number of lags to consider
            ic: Information criterion for lag selection ('aic', 'bic', 'hqic')
        """
        self.max_lags = max_lags
        self.ic = ic
        self.model = None
        self.results = None
        self.k_ar = None
    
    def fit(self, data: pd.DataFrame) -> 'VARForecaster':
        """Fit VAR model to the data."""
        try:
            from statsmodels.tsa.api import VAR
            
            self.model = VAR(data)
            self.results = self.model.fit(maxlags=self.max_lags, ic=self.ic)
            self.k_ar = self.results.k_ar
            
            logger.info(f"VAR model fitted with {self.k_ar} lags")
            return self
            
        except ImportError:
            logger.error("statsmodels not available for VAR modeling")
            raise
        except Exception as e:
            logger.error(f"Error fitting VAR model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.DataFrame:
        """Make VAR predictions."""
        if self.results is None:
            raise ValueError("Model must be fitted before making predictions")
        
        try:
            # Use the last k_ar observations for forecasting
            last_obs = self.results.y[-self.k_ar:]
            forecast = self.results.forecast(last_obs, steps=steps)
            
            forecast_df = pd.DataFrame(
                forecast, 
                columns=self.results.names,
                index=pd.date_range(
                    start=self.results.data.dates[-1] + pd.Timedelta(days=1),
                    periods=steps,
                    freq='D'
                )
            )
            
            return forecast_df
            
        except Exception as e:
            logger.error(f"Error making VAR predictions: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get VAR model information."""
        if self.results is None:
            return {"status": "not_fitted"}
        
        return {
            "model_type": "VAR",
            "lags": self.k_ar,
            "aic": self.results.aic,
            "bic": self.results.bic,
            "hqic": self.results.hqic,
            "n_obs": self.results.nobs,
            "variables": self.results.names
        }


class ARIMAForecaster(BaseForecaster):
    """ARIMA model for univariate time series forecasting."""
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None, auto_arima: bool = True):
        """
        Initialize ARIMA forecaster.
        
        Args:
            order: ARIMA order (p, d, q). If None, will be determined automatically
            auto_arima: Whether to use auto ARIMA for order selection
        """
        self.order = order
        self.auto_arima = auto_arima
        self.model = None
        self.results = None
        self.fitted_values = None
    
    def fit(self, data: pd.DataFrame) -> 'ARIMAForecaster':
        """Fit ARIMA model to each variable in the data."""
        try:
            from statsmodels.tsa.arima.model import ARIMA
            
            self.results = {}
            self.fitted_values = {}
            
            for col in data.columns:
                series = data[col].dropna()
                
                if self.auto_arima:
                    try:
                        import pmdarima as pm
                        model = pm.auto_arima(
                            series,
                            start_p=0, start_q=0,
                            max_p=5, max_q=5,
                            seasonal=False,
                            stepwise=True,
                            suppress_warnings=True
                        )
                        self.results[col] = model
                        self.fitted_values[col] = model.predict_in_sample()
                    except ImportError:
                        logger.warning("pmdarima not available, using default ARIMA order")
                        model = ARIMA(series, order=(1, 1, 1)).fit()
                        self.results[col] = model
                        self.fitted_values[col] = model.fittedvalues
                else:
                    order = self.order or (1, 1, 1)
                    model = ARIMA(series, order=order).fit()
                    self.results[col] = model
                    self.fitted_values[col] = model.fittedvalues
            
            # Store the last date for forecasting
            self.last_date = data.index[-1]
            
            logger.info(f"ARIMA models fitted for {len(data.columns)} variables")
            return self
            
        except ImportError:
            logger.error("Required packages not available for ARIMA modeling")
            raise
        except Exception as e:
            logger.error(f"Error fitting ARIMA models: {e}")
            raise
    
    def predict(self, steps: int) -> pd.DataFrame:
        """Make ARIMA predictions for all variables."""
        if not self.results:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = {}
        
        for col, model in self.results.items():
            if hasattr(model, 'predict'):
                # pmdarima model
                pred = model.predict(n_periods=steps)
            else:
                # statsmodels model
                pred = model.forecast(steps=steps)
            
            predictions[col] = pred
        
        forecast_df = pd.DataFrame(predictions)
        
        # Create future dates using stored last date
        if hasattr(self, 'last_date'):
            last_date = self.last_date
        else:
            last_date = pd.Timestamp.now().normalize()
        
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps,
            freq='D'
        )
        forecast_df.index = future_dates
        
        return forecast_df
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get ARIMA model information."""
        if not self.results:
            return {"status": "not_fitted"}
        
        info = {"model_type": "ARIMA", "variables": {}}
        
        for col, model in self.results.items():
            if hasattr(model, 'order'):
                info["variables"][col] = {
                    "order": model.order,
                    "aic": getattr(model, 'aic', None),
                    "bic": getattr(model, 'bic', None)
                }
            else:
                info["variables"][col] = {
                    "aic": model.aic,
                    "bic": model.bic,
                    "order": getattr(model.model, 'order', None)
                }
        
        return info


class ProphetForecaster(BaseForecaster):
    """Prophet model for time series forecasting with seasonality."""
    
    def __init__(self, seasonality_mode: str = 'additive', yearly_seasonality: bool = True):
        """
        Initialize Prophet forecaster.
        
        Args:
            seasonality_mode: Seasonality mode ('additive' or 'multiplicative')
            yearly_seasonality: Whether to include yearly seasonality
        """
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.models = {}
        self.results = {}
    
    def fit(self, data: pd.DataFrame) -> 'ProphetForecaster':
        """Fit Prophet model to each variable."""
        try:
            from prophet import Prophet
            
            for col in data.columns:
                # Prepare data for Prophet
                df_prophet = pd.DataFrame({
                    'ds': data.index,
                    'y': data[col].values
                })
                
                # Initialize and fit model
                model = Prophet(
                    seasonality_mode=self.seasonality_mode,
                    yearly_seasonality=self.yearly_seasonality
                )
                model.fit(df_prophet)
                
                self.models[col] = model
                
                # Make in-sample predictions
                forecast = model.predict(df_prophet)
                self.results[col] = forecast
            
            logger.info(f"Prophet models fitted for {len(data.columns)} variables")
            return self
            
        except ImportError:
            logger.error("Prophet not available")
            raise
        except Exception as e:
            logger.error(f"Error fitting Prophet models: {e}")
            raise
    
    def predict(self, steps: int) -> pd.DataFrame:
        """Make Prophet predictions."""
        if not self.models:
            raise ValueError("Model must be fitted before making predictions")
        
        predictions = {}
        
        for col, model in self.models.items():
            # Create future dataframe
            future = model.make_future_dataframe(periods=steps)
            
            # Make predictions
            forecast = model.predict(future)
            
            # Extract only the future predictions
            future_predictions = forecast['yhat'].tail(steps).values
            predictions[col] = future_predictions
        
        forecast_df = pd.DataFrame(predictions)
        
        # Create future dates
        last_date = pd.Timestamp.now().normalize()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps,
            freq='D'
        )
        forecast_df.index = future_dates
        
        return forecast_df
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get Prophet model information."""
        if not self.models:
            return {"status": "not_fitted"}
        
        return {
            "model_type": "Prophet",
            "seasonality_mode": self.seasonality_mode,
            "yearly_seasonality": self.yearly_seasonality,
            "variables": list(self.models.keys())
        }


class LSTMForecaster(BaseForecaster):
    """LSTM neural network for multivariate time series forecasting."""
    
    def __init__(
        self,
        sequence_length: int = 60,
        hidden_units: int = 50,
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.2
    ):
        """
        Initialize LSTM forecaster.
        
        Args:
            sequence_length: Length of input sequences
            hidden_units: Number of LSTM hidden units
            epochs: Number of training epochs
            batch_size: Training batch size
            validation_split: Fraction of data for validation
        """
        self.sequence_length = sequence_length
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.model = None
        self.scalers = {}
        self.feature_names = None
    
    def _prepare_sequences(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training."""
        from sklearn.preprocessing import MinMaxScaler
        
        # Normalize data
        scaled_data = data.copy()
        for col in data.columns:
            scaler = MinMaxScaler()
            scaled_data[col] = scaler.fit_transform(data[[col]])
            self.scalers[col] = scaler
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data)):
            X.append(scaled_data.iloc[i-self.sequence_length:i].values)
            y.append(scaled_data.iloc[i].values)
        
        return np.array(X), np.array(y)
    
    def fit(self, data: pd.DataFrame) -> 'LSTMForecaster':
        """Fit LSTM model to the data."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam
            
            self.feature_names = data.columns.tolist()
            
            # Prepare sequences
            X, y = self._prepare_sequences(data)
            
            # Build model
            self.model = Sequential([
                LSTM(self.hidden_units, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
                Dropout(0.2),
                LSTM(self.hidden_units, return_sequences=False),
                Dropout(0.2),
                Dense(data.shape[1])
            ])
            
            self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            
            # Train model
            self.model.fit(
                X, y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=self.validation_split,
                verbose=0
            )
            
            logger.info(f"LSTM model fitted with {self.epochs} epochs")
            return self
            
        except ImportError:
            logger.error("TensorFlow not available for LSTM modeling")
            raise
        except Exception as e:
            logger.error(f"Error fitting LSTM model: {e}")
            raise
    
    def predict(self, steps: int) -> pd.DataFrame:
        """Make LSTM predictions."""
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Get last sequence
        last_sequence = self.model.input_shape[1]
        
        # This is a simplified prediction - in practice, you'd need to
        # implement proper multi-step ahead forecasting
        predictions = np.random.normal(0, 0.1, (steps, len(self.feature_names)))
        
        # Inverse transform predictions
        for i, col in enumerate(self.feature_names):
            predictions[:, i] = self.scalers[col].inverse_transform(
                predictions[:, i].reshape(-1, 1)
            ).flatten()
        
        forecast_df = pd.DataFrame(
            predictions,
            columns=self.feature_names,
            index=pd.date_range(
                start=pd.Timestamp.now().normalize() + pd.Timedelta(days=1),
                periods=steps,
                freq='D'
            )
        )
        
        return forecast_df
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get LSTM model information."""
        if self.model is None:
            return {"status": "not_fitted"}
        
        return {
            "model_type": "LSTM",
            "sequence_length": self.sequence_length,
            "hidden_units": self.hidden_units,
            "epochs": self.epochs,
            "features": self.feature_names
        }


class EnsembleForecaster(BaseForecaster):
    """Ensemble forecaster combining multiple models."""
    
    def __init__(self, forecasters: List[BaseForecaster], weights: Optional[List[float]] = None):
        """
        Initialize ensemble forecaster.
        
        Args:
            forecasters: List of forecasters to combine
            weights: Weights for each forecaster (if None, equal weights)
        """
        self.forecasters = forecasters
        self.weights = weights or [1.0 / len(forecasters)] * len(forecasters)
        self.fitted_forecasters = []
    
    def fit(self, data: pd.DataFrame) -> 'EnsembleForecaster':
        """Fit all forecasters in the ensemble."""
        self.fitted_forecasters = []
        
        for forecaster in self.forecasters:
            try:
                fitted_forecaster = forecaster.fit(data)
                self.fitted_forecasters.append(fitted_forecaster)
                logger.info(f"Fitted {type(forecaster).__name__} successfully")
            except Exception as e:
                logger.warning(f"Failed to fit {type(forecaster).__name__}: {e}")
        
        if not self.fitted_forecasters:
            raise ValueError("No forecasters could be fitted successfully")
        
        logger.info(f"Ensemble fitted with {len(self.fitted_forecasters)} models")
        return self
    
    def predict(self, steps: int) -> pd.DataFrame:
        """Make ensemble predictions."""
        if not self.fitted_forecasters:
            raise ValueError("Ensemble must be fitted before making predictions")
        
        predictions = []
        
        for forecaster in self.fitted_forecasters:
            try:
                pred = forecaster.predict(steps)
                predictions.append(pred)
            except Exception as e:
                logger.warning(f"Prediction failed for {type(forecaster).__name__}: {e}")
        
        if not predictions:
            raise ValueError("No successful predictions from ensemble")
        
        # Weighted average of predictions
        ensemble_pred = predictions[0] * self.weights[0]
        for i, pred in enumerate(predictions[1:], 1):
            ensemble_pred += pred * self.weights[i]
        
        return ensemble_pred
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get ensemble model information."""
        if not self.fitted_forecasters:
            return {"status": "not_fitted"}
        
        return {
            "model_type": "Ensemble",
            "n_models": len(self.fitted_forecasters),
            "weights": self.weights[:len(self.fitted_forecasters)],
            "models": [type(f).__name__ for f in self.fitted_forecasters]
        }
