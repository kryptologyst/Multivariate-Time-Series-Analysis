"""
Anomaly detection methods for multivariate time series analysis.

This module implements various anomaly detection techniques including
statistical methods, machine learning approaches, and deep learning methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseAnomalyDetector(ABC):
    """Abstract base class for all anomaly detectors."""
    
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'BaseAnomalyDetector':
        """Fit the detector to the data."""
        pass
    
    @abstractmethod
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies in the data."""
        pass
    
    @abstractmethod
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get anomaly scores for the data."""
        pass


class StatisticalAnomalyDetector(BaseAnomalyDetector):
    """Statistical anomaly detection using Z-score and modified Z-score methods."""
    
    def __init__(self, method: str = 'zscore', threshold: float = 3.0):
        """
        Initialize statistical anomaly detector.
        
        Args:
            method: Detection method ('zscore', 'modified_zscore', 'iqr')
            threshold: Threshold for anomaly detection
        """
        self.method = method
        self.threshold = threshold
        self.stats = {}
        self.fitted = False
    
    def fit(self, data: pd.DataFrame) -> 'StatisticalAnomalyDetector':
        """Fit the detector by computing statistics."""
        self.stats = {}
        
        for col in data.columns:
            series = data[col].dropna()
            
            if self.method == 'zscore':
                self.stats[col] = {
                    'mean': series.mean(),
                    'std': series.std()
                }
            elif self.method == 'modified_zscore':
                median = series.median()
                mad = np.median(np.abs(series - median))
                self.stats[col] = {
                    'median': median,
                    'mad': mad
                }
            elif self.method == 'iqr':
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                self.stats[col] = {
                    'q1': q1,
                    'q3': q3,
                    'iqr': iqr
                }
        
        self.fitted = True
        logger.info(f"Statistical detector fitted using {self.method} method")
        return self
    
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get anomaly scores for the data."""
        if not self.fitted:
            raise ValueError("Detector must be fitted before computing scores")
        
        scores = pd.DataFrame(index=data.index, columns=data.columns)
        
        for col in data.columns:
            series = data[col]
            stats = self.stats[col]
            
            if self.method == 'zscore':
                scores[col] = np.abs((series - stats['mean']) / stats['std'])
            elif self.method == 'modified_zscore':
                scores[col] = np.abs(0.6745 * (series - stats['median']) / stats['mad'])
            elif self.method == 'iqr':
                lower_bound = stats['q1'] - 1.5 * stats['iqr']
                upper_bound = stats['q3'] + 1.5 * stats['iqr']
                scores[col] = np.where(
                    (series < lower_bound) | (series > upper_bound),
                    np.abs(series - series.median()) / stats['iqr'],
                    0
                )
        
        return scores
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies in the data."""
        scores = self.get_anomaly_scores(data)
        anomalies = scores > self.threshold
        return anomalies


class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest anomaly detection for multivariate time series."""
    
    def __init__(self, contamination: float = 0.1, random_state: Optional[int] = None):
        """
        Initialize Isolation Forest detector.
        
        Args:
            contamination: Expected proportion of anomalies
            random_state: Random seed for reproducibility
        """
        self.contamination = contamination
        self.random_state = random_state
        self.model = None
        self.fitted = False
    
    def fit(self, data: pd.DataFrame) -> 'IsolationForestDetector':
        """Fit Isolation Forest model."""
        try:
            from sklearn.ensemble import IsolationForest
            
            self.model = IsolationForest(
                contamination=self.contamination,
                random_state=self.random_state
            )
            
            # Handle missing values
            clean_data = data.fillna(data.mean())
            
            self.model.fit(clean_data)
            self.fitted = True
            
            logger.info(f"Isolation Forest fitted with contamination={self.contamination}")
            return self
            
        except ImportError:
            logger.error("scikit-learn not available for Isolation Forest")
            raise
        except Exception as e:
            logger.error(f"Error fitting Isolation Forest: {e}")
            raise
    
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get anomaly scores (decision function values)."""
        if not self.fitted:
            raise ValueError("Detector must be fitted before computing scores")
        
        clean_data = data.fillna(data.mean())
        scores = self.model.decision_function(clean_data)
        
        # Convert to DataFrame with same index as input
        scores_df = pd.DataFrame(
            {'anomaly_score': scores},
            index=data.index
        )
        
        return scores_df
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies in the data."""
        if not self.fitted:
            raise ValueError("Detector must be fitted before making predictions")
        
        clean_data = data.fillna(data.mean())
        predictions = self.model.predict(clean_data)
        
        # Convert -1 (anomaly) to True, 1 (normal) to False
        anomalies = pd.DataFrame(
            {'is_anomaly': predictions == -1},
            index=data.index
        )
        
        return anomalies


class AutoencoderDetector(BaseAnomalyDetector):
    """Autoencoder-based anomaly detection for multivariate time series."""
    
    def __init__(
        self,
        encoding_dim: int = 10,
        sequence_length: int = 60,
        epochs: int = 100,
        batch_size: int = 32,
        threshold_percentile: float = 95
    ):
        """
        Initialize autoencoder detector.
        
        Args:
            encoding_dim: Dimension of the encoded representation
            sequence_length: Length of input sequences
            epochs: Number of training epochs
            batch_size: Training batch size
            threshold_percentile: Percentile for anomaly threshold
        """
        self.encoding_dim = encoding_dim
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_percentile = threshold_percentile
        self.model = None
        self.scaler = None
        self.threshold = None
        self.fitted = False
    
    def _prepare_sequences(self, data: pd.DataFrame) -> np.ndarray:
        """Prepare sequences for autoencoder training."""
        from sklearn.preprocessing import MinMaxScaler
        
        # Normalize data
        self.scaler = MinMaxScaler()
        scaled_data = self.scaler.fit_transform(data.fillna(data.mean()))
        
        # Create sequences
        sequences = []
        for i in range(self.sequence_length, len(scaled_data)):
            sequences.append(scaled_data[i-self.sequence_length:i])
        
        return np.array(sequences)
    
    def fit(self, data: pd.DataFrame) -> 'AutoencoderDetector':
        """Fit autoencoder model."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Model
            from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
            from tensorflow.keras.optimizers import Adam
            
            # Prepare sequences
            sequences = self._prepare_sequences(data)
            
            # Build autoencoder
            input_layer = Input(shape=(self.sequence_length, data.shape[1]))
            
            # Encoder
            encoded = LSTM(self.encoding_dim, activation='relu')(input_layer)
            
            # Decoder
            decoded = RepeatVector(self.sequence_length)(encoded)
            decoded = LSTM(data.shape[1], return_sequences=True, activation='relu')(decoded)
            decoded = TimeDistributed(Dense(data.shape[1]))(decoded)
            
            # Create model
            self.model = Model(input_layer, decoded)
            self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            
            # Train model
            self.model.fit(
                sequences, sequences,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.2,
                verbose=0
            )
            
            # Compute reconstruction errors and threshold
            reconstructed = self.model.predict(sequences)
            reconstruction_errors = np.mean(np.square(sequences - reconstructed), axis=(1, 2))
            self.threshold = np.percentile(reconstruction_errors, self.threshold_percentile)
            
            self.fitted = True
            logger.info(f"Autoencoder fitted with threshold at {self.threshold_percentile}th percentile")
            return self
            
        except ImportError:
            logger.error("TensorFlow not available for autoencoder")
            raise
        except Exception as e:
            logger.error(f"Error fitting autoencoder: {e}")
            raise
    
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get anomaly scores (reconstruction errors)."""
        if not self.fitted:
            raise ValueError("Detector must be fitted before computing scores")
        
        sequences = self._prepare_sequences(data)
        reconstructed = self.model.predict(sequences)
        reconstruction_errors = np.mean(np.square(sequences - reconstructed), axis=(1, 2))
        
        # Pad with zeros for the first sequence_length observations
        scores = np.zeros(len(data))
        scores[self.sequence_length:] = reconstruction_errors
        
        scores_df = pd.DataFrame(
            {'anomaly_score': scores},
            index=data.index
        )
        
        return scores_df
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies in the data."""
        scores = self.get_anomaly_scores(data)
        anomalies = scores['anomaly_score'] > self.threshold
        
        return pd.DataFrame(
            {'is_anomaly': anomalies},
            index=data.index
        )


class MultivariateAnomalyDetector(BaseAnomalyDetector):
    """Multivariate anomaly detection combining multiple methods."""
    
    def __init__(self, detectors: List[BaseAnomalyDetector], voting_method: str = 'majority'):
        """
        Initialize multivariate anomaly detector.
        
        Args:
            detectors: List of anomaly detectors to combine
            voting_method: Voting method ('majority', 'weighted', 'consensus')
        """
        self.detectors = detectors
        self.voting_method = voting_method
        self.fitted_detectors = []
    
    def fit(self, data: pd.DataFrame) -> 'MultivariateAnomalyDetector':
        """Fit all detectors in the ensemble."""
        self.fitted_detectors = []
        
        for detector in self.detectors:
            try:
                fitted_detector = detector.fit(data)
                self.fitted_detectors.append(fitted_detector)
                logger.info(f"Fitted {type(detector).__name__} successfully")
            except Exception as e:
                logger.warning(f"Failed to fit {type(detector).__name__}: {e}")
        
        if not self.fitted_detectors:
            raise ValueError("No detectors could be fitted successfully")
        
        logger.info(f"Multivariate detector fitted with {len(self.fitted_detectors)} methods")
        return self
    
    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.DataFrame:
        """Get combined anomaly scores."""
        if not self.fitted_detectors:
            raise ValueError("Detector must be fitted before computing scores")
        
        all_scores = []
        
        for detector in self.fitted_detectors:
            try:
                scores = detector.get_anomaly_scores(data)
                all_scores.append(scores)
            except Exception as e:
                logger.warning(f"Score computation failed for {type(detector).__name__}: {e}")
        
        if not all_scores:
            raise ValueError("No successful score computations")
        
        # Combine scores
        if self.voting_method == 'majority':
            # Average the scores
            combined_scores = pd.concat(all_scores, axis=1).mean(axis=1)
        elif self.voting_method == 'weighted':
            # Weighted average (equal weights for now)
            weights = [1.0 / len(all_scores)] * len(all_scores)
            combined_scores = sum(score * weight for score, weight in zip(all_scores, weights))
        else:  # consensus
            # Take maximum score
            combined_scores = pd.concat(all_scores, axis=1).max(axis=1)
        
        return pd.DataFrame(
            {'combined_score': combined_scores},
            index=data.index
        )
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies using ensemble voting."""
        if not self.fitted_detectors:
            raise ValueError("Detector must be fitted before making predictions")
        
        all_predictions = []
        
        for detector in self.fitted_detectors:
            try:
                predictions = detector.predict(data)
                all_predictions.append(predictions)
            except Exception as e:
                logger.warning(f"Prediction failed for {type(detector).__name__}: {e}")
        
        if not all_predictions:
            raise ValueError("No successful predictions")
        
        # Combine predictions
        if self.voting_method == 'majority':
            # Majority vote
            combined_pred = pd.concat(all_predictions, axis=1).sum(axis=1) > len(all_predictions) / 2
        elif self.voting_method == 'consensus':
            # All detectors must agree
            combined_pred = pd.concat(all_predictions, axis=1).all(axis=1)
        else:  # weighted
            # Weighted vote (equal weights for now)
            weights = [1.0 / len(all_predictions)] * len(all_predictions)
            weighted_sum = sum(pred.values.flatten() * weight for pred, weight in zip(all_predictions, weights))
            combined_pred = weighted_sum > 0.5
        
        return pd.DataFrame(
            {'is_anomaly': combined_pred},
            index=data.index
        )
