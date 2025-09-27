import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import List, Dict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class MLPredictor:
    def __init__(self, model_path: str = "models/"):
        self.model_path = model_path
        self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = [
            'mileage', 'days_since_maintenance', 'open_job_cards', 
            'critical_job_cards', 'fitness_validity_min', 'cleaning_days',
            'branding_completion_avg', 'stabling_efficiency'
        ]
    
    def prepare_features(self, historical_data: List[Dict]) -> tuple:
        """Prepare features and targets from historical data"""
        if not historical_data:
            return None, None
        
        features = []
        targets = []
        
        for record in historical_data:
            feature_vector = self._extract_features(record)
            if feature_vector is not None:
                features.append(feature_vector)
                targets.append(record.get('actual_reliability', 0.5))
        
        return np.array(features), np.array(targets)
    
    def _extract_features(self, record: Dict) -> List[float]:
        """Extract features from a historical record"""
        try:
            features = [
                record.get('mileage', 0),
                record.get('days_since_maintenance', 0),
                record.get('open_job_cards', 0),
                record.get('critical_job_cards', 0),
                record.get('fitness_validity_min', 30),  # Minimum validity days
                record.get('cleaning_days', 0),
                record.get('branding_completion_avg', 0.5),
                record.get('stabling_efficiency', 0.5)
            ]
            return features
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return None
    
    def train(self, historical_data: List[Dict], test_size: float = 0.2):
        """Train the ML model on historical data"""
        X, y = self.prepare_features(historical_data)
        
        if X is None or len(X) < 10:
            logger.warning("Insufficient data for training")
            return
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Evaluate model
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        logger.info(f"Model trained - Train score: {train_score:.3f}, Test score: {test_score:.3f}")
        
        # Save model
        self._save_model()
    
    def predict_reliability(self, trainset_data: Dict) -> float:
        """Predict reliability score for a trainset"""
        if not self.is_trained:
            return 0.5  # Default score if model not trained
        
        features = self._extract_features(trainset_data)
        if features is None:
            return 0.5
        
        features_scaled = self.scaler.transform([features])
        prediction = self.model.predict(features_scaled)[0]
        
        return max(0.0, min(1.0, prediction))  # Clamp between 0 and 1
    
    def _save_model(self):
        """Save trained model and scaler"""
        os.makedirs(self.model_path, exist_ok=True)
        
        joblib.dump(self.model, os.path.join(self.model_path, 'reliability_model.pkl'))
        joblib.dump(self.scaler, os.path.join(self.model_path, 'scaler.pkl'))
        
        logger.info("Model saved successfully")
    
    def load_model(self):
        """Load trained model and scaler"""
        model_file = os.path.join(self.model_path, 'reliability_model.pkl')
        scaler_file = os.path.join(self.model_path, 'scaler.pkl')
        
        if os.path.exists(model_file) and os.path.exists(scaler_file):
            self.model = joblib.load(model_file)
            self.scaler = joblib.load(scaler_file)
            self.is_trained = True
            logger.info("Model loaded successfully")
        else:
            logger.warning("No saved model found")