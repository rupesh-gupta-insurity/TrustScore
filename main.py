from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import json
import logging
from typing import Dict, List, Tuple
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['DEBUG'] = False  # Disable debug mode for production

# In-memory data store for claims (replace with database in production)
class ClaimsDataStore:
    def __init__(self):
        self.claims = [
            {
                'id': 'CLM-2024-001',
                'claimant': 'John Smith',
                'type': 'Vehicle Collision',
                'amount': 15000,
                'date': '2024-01-15',
                'status': 'Under Review',
                'risk_score': 85,
                'is_fraud': True,
                'fraud_probability': 0.85,
                'reasons': ['High claim amount', 'Recent policy inception']
            },
            {
                'id': 'CLM-2024-002',
                'claimant': 'Sarah Johnson',
                'type': 'Property Damage',
                'amount': 8500,
                'date': '2024-01-20',
                'status': 'Approved',
                'risk_score': 23,
                'is_fraud': False,
                'fraud_probability': 0.23,
                'reasons': ['Standard claim amount', 'Long policy history']
            },
            {
                'id': 'CLM-2024-003',
                'claimant': 'Michael Brown',
                'type': 'Theft',
                'amount': 12000,
                'date': '2024-01-25',
                'status': 'Processing',
                'risk_score': 41,
                'is_fraud': False,
                'fraud_probability': 0.41,
                'reasons': ['Moderate claim amount']
            },
            {
                'id': 'CLM-2024-004',
                'claimant': 'Lisa Wilson',
                'type': 'Accidental Death',
                'amount': 250000,
                'date': '2024-02-01',
                'status': 'Under Review',
                'risk_score': 92,
                'is_fraud': True,
                'fraud_probability': 0.92,
                'reasons': ['Very high claim amount', 'High-risk claim type']
            },
            {
                'id': 'CLM-2024-005',
                'claimant': 'Robert Davis',
                'type': 'Medical',
                'amount': 5500,
                'date': '2024-02-05',
                'status': 'Approved',
                'risk_score': 18,
                'is_fraud': False,
                'fraud_probability': 0.18,
                'reasons': ['Low claim amount', 'Common claim type']
            },
            {
                'id': 'CLM-2024-006',
                'claimant': 'Emily Chen',
                'type': 'Vehicle Collision',
                'amount': 22000,
                'date': '2024-02-10',
                'status': 'Processing',
                'risk_score': 67,
                'is_fraud': False,
                'fraud_probability': 0.67,
                'reasons': ['Elevated claim amount']
            }
        ]
        self.next_claim_id = 7
    
    def add_claim(self, claim_data: Dict) -> str:
        claim_id = f"CLM-2024-{self.next_claim_id:03d}"
        claim_data['id'] = claim_id
        claim_data['date'] = datetime.now().strftime('%Y-%m-%d')
        claim_data['status'] = 'Under Review'
        self.claims.append(claim_data)
        self.next_claim_id += 1
        logger.info(f"Added new claim: {claim_id}")
        return claim_id
    
    def get_all_claims(self) -> List[Dict]:
        return self.claims
    
    def get_high_risk_claims(self, threshold: float = 0.7) -> List[Dict]:
        return [c for c in self.claims if c.get('fraud_probability', 0) >= threshold]
    
    def get_metrics(self) -> Dict:
        total_claims = len(self.claims)
        fraud_detected = len([c for c in self.claims if c.get('is_fraud', False)])
        total_amount = sum(c.get('amount', 0) for c in self.claims)
        amount_saved = sum(c.get('amount', 0) for c in self.claims if c.get('is_fraud', False))
        
        return {
            'total_claims': total_claims,
            'fraud_detected': fraud_detected,
            'total_amount': total_amount,
            'amount_saved': amount_saved
        }

# Initialize data store
data_store = ClaimsDataStore()

# Legacy reference for backward compatibility
claims_data = []  # Will be populated from data_store when needed

class FraudDetectionModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.claim_type_mapping = {
            'Vehicle Collision': 0,
            'Property Damage': 1,
            'Theft': 2,
            'Medical': 3,
            'Accidental Death': 4
        }
        self.fraud_threshold = 0.7  # Configurable threshold
        self._train_model()
        logger.info("Fraud detection model initialized and trained")
    
    def _train_model(self):
        """Train the model on realistic synthetic data"""
        np.random.seed(42)
        n_samples = 1000
        
        # Generate more realistic features
        amounts = np.concatenate([
            np.random.lognormal(9, 1, int(n_samples * 0.7)),  # Normal claims
            np.random.lognormal(11, 1, int(n_samples * 0.3))  # High-value claims
        ])
        
        days_since_policy = np.random.exponential(365, n_samples)  # Policy age in days
        claim_types = np.random.choice(list(self.claim_type_mapping.keys()), n_samples)
        claim_type_encoded = [self.claim_type_mapping[ct] for ct in claim_types]
        previous_claims = np.random.poisson(1.5, n_samples)  # Previous claims count
        
        # Create feature matrix
        X = np.column_stack([
            amounts,
            days_since_policy,
            claim_type_encoded,
            previous_claims
        ])
        
        # Generate realistic fraud labels
        fraud_probability = (
            (amounts > 50000).astype(int) * 0.3 +  # High amounts
            (days_since_policy < 30).astype(int) * 0.4 +  # Recent policies
            (previous_claims > 3).astype(int) * 0.2 +  # Multiple claims
            np.array([0.3 if ct == 'Accidental Death' else 0.1 for ct in claim_types])  # Claim type risk
        )
        fraud_probability = np.clip(fraud_probability, 0.05, 0.95)
        y = np.random.binomial(1, fraud_probability)
        
        # Train the model
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
        # Log model performance
        train_accuracy = self.model.score(X_scaled, y)
        logger.info(f"Model trained with accuracy: {train_accuracy:.3f}")
    
    def _extract_features(self, claim_data: Dict):
        """Extract features from claim data"""
        amount = float(claim_data.get('amount', 0))
        claim_type = claim_data.get('type', 'Medical')
        
        # For demonstration, use simplified features
        # In production, these would come from the actual policy/claims database
        days_since_policy = 365  # Default to 1 year
        previous_claims = 1  # Default to 1 previous claim
        
        claim_type_encoded = self.claim_type_mapping.get(claim_type, 3)  # Default to Medical
        
        features = np.array([[amount, days_since_policy, claim_type_encoded, previous_claims]])
        return self.scaler.transform(features)
    
    def predict_claim(self, claim_data: Dict) -> Dict:
        """Predict fraud probability and categorize claim"""
        try:
            features = self._extract_features(claim_data)
            
            # Get fraud probability
            fraud_proba = self.model.predict_proba(features)
            fraud_probability = fraud_proba[0][1]
            risk_score = int(fraud_probability * 100)
            
            # Categorize as fraud or legitimate
            is_fraud = fraud_probability >= self.fraud_threshold
            category = "FRAUDULENT" if is_fraud else "LEGITIMATE"
            
            # Generate explanation
            reasons = self._generate_reasons(claim_data, fraud_probability)
            
            result = {
                'risk_score': risk_score,
                'fraud_probability': float(fraud_probability),
                'is_fraud': is_fraud,
                'category': category,
                'reasons': reasons,
                'confidence': 'HIGH' if abs(fraud_probability - 0.5) > 0.3 else 'MEDIUM'
            }
            
            logger.info(f"Scored claim: {risk_score}% risk, category: {category}")
            return result
            
        except Exception as e:
            logger.error(f"Error in fraud prediction: {str(e)}")
            # Return safe default
            return {
                'risk_score': 50,
                'fraud_probability': 0.5,
                'is_fraud': False,
                'category': 'UNCERTAIN',
                'reasons': ['Unable to process claim'],
                'confidence': 'LOW'
            }
    
    def _generate_reasons(self, claim_data: Dict, fraud_prob: float) -> List[str]:
        """Generate human-readable reasons for the risk score"""
        reasons = []
        amount = claim_data.get('amount', 0)
        claim_type = claim_data.get('type', '')
        
        if amount > 100000:
            reasons.append('Very high claim amount')
        elif amount > 50000:
            reasons.append('High claim amount')
        elif amount < 5000:
            reasons.append('Low claim amount')
        else:
            reasons.append('Standard claim amount')
        
        if claim_type == 'Accidental Death':
            reasons.append('High-risk claim type')
        elif claim_type == 'Vehicle Collision':
            reasons.append('Moderate-risk claim type')
        else:
            reasons.append('Standard claim type')
            
        if fraud_prob > 0.8:
            reasons.append('Multiple fraud indicators present')
        elif fraud_prob < 0.3:
            reasons.append('Strong legitimacy indicators')
            
        return reasons

# Initialize the model
fraud_model = FraudDetectionModel()

@app.route('/')
def dashboard():
    """Dashboard with dynamic metrics from data store"""
    try:
        metrics = data_store.get_metrics()
        high_risk_claims = data_store.get_high_risk_claims()
        
        return render_template('dashboard.html', 
                             metrics=metrics, 
                             high_risk_claims=high_risk_claims)
    except Exception as e:
        logger.error(f"Error loading dashboard: {str(e)}")
        return render_template('dashboard.html', 
                             metrics={'total_claims': 0, 'fraud_detected': 0, 'total_amount': 0, 'amount_saved': 0},
                             high_risk_claims=[])

@app.route('/new-claim')
def new_claim():
    return render_template('new_claim.html')

@app.route('/claims-management')
def claims_management():
    """Claims management with dynamic data"""
    try:
        claims = data_store.get_all_claims()
        return render_template('claims_management.html', claims=claims)
    except Exception as e:
        logger.error(f"Error loading claims management: {str(e)}")
        return render_template('claims_management.html', claims=[])

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/api/score-claim', methods=['POST'])
def score_claim():
    """Score a new claim and optionally add it to the system"""
    try:
        if not request.json:
            return jsonify({'error': 'No data provided'}), 400
        
        claim_data = request.json
        
        # Validate required fields
        required_fields = ['claimant', 'type', 'amount']
        for field in required_fields:
            if field not in claim_data or not claim_data[field]:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Score the claim using the ML model
        prediction_result = fraud_model.predict_claim(claim_data)
        
        # Add the prediction results to claim data
        claim_data.update(prediction_result)
        
        # Add claim to data store
        claim_id = data_store.add_claim(claim_data)
        
        # Return the complete result
        return jsonify({
            'claim_id': claim_id,
            'risk_score': prediction_result['risk_score'],
            'category': prediction_result['category'],
            'is_fraud': prediction_result['is_fraud'],
            'confidence': prediction_result['confidence'],
            'reasons': prediction_result['reasons']
        })
        
    except ValueError as e:
        logger.error(f"Validation error in score_claim: {str(e)}")
        return jsonify({'error': f'Invalid data: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error in score_claim: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Production-ready configuration
    debug_mode = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    port = int(os.environ.get('PORT', 5000))
    
    logger.info(f"Starting Flask application on port {port}, debug={debug_mode}")
    app.run(host='0.0.0.0', port=port, debug=debug_mode)