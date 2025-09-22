from flask import Flask, render_template, request, jsonify, make_response
import os
from models import db, Claim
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

def calculate_confidence_level(fraud_probability: float) -> str:
    """
    Calculate confidence level based on fraud probability using improved 3-tier system.
    
    Args:
        fraud_probability: Float between 0 and 1 representing fraud likelihood
        
    Returns:
        'HIGH', 'MEDIUM', or 'LOW' confidence level
    """
    if fraud_probability < 0.25 or fraud_probability > 0.75:
        # Clear cases - very low or very high fraud probability
        return 'HIGH'
    elif 0.35 <= fraud_probability <= 0.65:
        # Uncertain middle ground - around 50/50
        return 'MEDIUM' 
    else:
        # Moderate confidence areas - 0.25-0.35 and 0.65-0.75
        return 'LOW'

# Create Flask app with database configuration
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "a secret key"
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL")
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

# Initialize database
db.init_app(app)

with app.app_context():
    db.create_all()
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
        """Add claim to database"""
        claim_id = f"CLM-2024-{self.next_claim_id:03d}"
        
        # Create database claim object
        claim = Claim(
            id=claim_id,
            claimant=claim_data.get('claimant'),
            claim_type=claim_data.get('type'),
            amount=float(claim_data.get('amount', 0)),
            description=claim_data.get('description'),
            lob=claim_data.get('lob'),
            status='Under Review',
            risk_score=float(claim_data.get('risk_score', 0)),
            rating_score=float(claim_data.get('rating_score', 0)),
            premium_category=claim_data.get('premium_category'),
            is_fraud=bool(claim_data.get('is_fraud', False)),
            fraud_probability=float(claim_data.get('fraud_probability', 0)),
            reasons=claim_data.get('reasons', []),
            # Inland marine fields
            type_of_goods=claim_data.get('type_of_goods'),
            transportation_method=claim_data.get('transportation_method'),
            distance_covered=claim_data.get('distance_covered'),
            frequency_of_transit=claim_data.get('frequency_of_transit'),
            packaging_quality=claim_data.get('packaging_quality'),
            claims_history=claim_data.get('claims_history'),
            factor_breakdown=claim_data.get('factor_breakdown')
        )
        
        try:
            with app.app_context():
                db.session.add(claim)
                db.session.commit()
                self.next_claim_id += 1
                logger.info(f"Saved claim to database: {claim_id}")
                return claim_id
        except Exception as e:
            logger.error(f"Error saving claim to database: {str(e)}")
            if 'db' in locals():
                db.session.rollback()
            return claim_id
    
    def get_all_claims(self) -> List[Dict]:
        """Get all claims from database"""
        try:
            with app.app_context():
                claims = Claim.query.all()
                return [claim.to_dict() for claim in claims]
        except Exception as e:
            logger.error(f"Error getting claims from database: {str(e)}")
            return []
    
    def get_high_risk_claims(self, threshold: float = 0.7) -> List[Dict]:
        """Get high-risk claims from database"""
        try:
            with app.app_context():
                claims = Claim.query.filter(Claim.fraud_probability >= threshold).all()
                return [claim.to_dict() for claim in claims]
        except Exception as e:
            logger.error(f"Error getting high-risk claims from database: {str(e)}")
            return []
    
    def get_metrics(self) -> Dict:
        """Get metrics from database"""
        try:
            with app.app_context():
                total_claims = Claim.query.count()
                fraud_detected = Claim.query.filter(Claim.is_fraud == True).count()
                total_amount = db.session.query(db.func.sum(Claim.amount)).scalar() or 0
                amount_saved = db.session.query(db.func.sum(Claim.amount)).filter(Claim.is_fraud == True).scalar() or 0
                
                return {
                    'total_claims': total_claims,
                    'fraud_detected': fraud_detected,
                    'total_amount': float(total_amount),
                    'amount_saved': float(amount_saved)
                }
        except Exception as e:
            logger.error(f"Error getting metrics from database: {str(e)}")
            return {
                'total_claims': 0,
                'fraud_detected': 0,
                'total_amount': 0,
                'amount_saved': 0
            }
    
    def get_lob_claims(self, lob: str) -> List[Dict]:
        """Get claims filtered by Line of Business from database"""
        try:
            with app.app_context():
                if lob == 'all':
                    claims = Claim.query.all()
                else:
                    claims = Claim.query.filter(Claim.lob == lob).all()
                return [claim.to_dict() for claim in claims]
        except Exception as e:
            logger.error(f"Error getting LOB claims from database: {str(e)}")
            return []
    
    def get_lob_metrics(self, lob: str) -> Dict:
        """Get metrics for specific Line of Business"""
        lob_claims = self.get_lob_claims(lob)
        total_claims = len(lob_claims)
        fraud_detected = len([c for c in lob_claims if c.get('is_fraud', False)])
        total_amount = sum(c.get('amount', 0) for c in lob_claims)
        amount_saved = sum(c.get('amount', 0) for c in lob_claims if c.get('is_fraud', False))
        
        return {
            'total_claims': total_claims,
            'fraud_detected': fraud_detected,
            'total_amount': total_amount,
            'amount_saved': amount_saved
        }
    
    def get_lob_high_risk_claims(self, lob: str, threshold: float = 0.7) -> List[Dict]:
        """Get high-risk claims for specific Line of Business"""
        lob_claims = self.get_lob_claims(lob)
        if lob == 'inland_marine':
            # For inland marine, use rating score >= 7.1 (High category) or fraud probability >= 0.7
            return [c for c in lob_claims if 
                   c.get('rating_score', 0) >= 7.1 or 
                   c.get('premium_category') == 'High' or
                   c.get('fraud_probability', 0) >= threshold]
        else:
            return [c for c in lob_claims if c.get('fraud_probability', 0) >= threshold]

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
                'confidence': calculate_confidence_level(fraud_probability)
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

# Inland Marine Rating Configuration
INLAND_MARINE_CONFIG = {
    "type_of_goods": {
        "weight": 0.2,
        "options": {
            "Electronics": 8,
            "Machinery": 7,
            "Art & Antiques": 9,
            "Raw Materials": 4,
            "Pharmaceuticals": 9,
            "Consumer Goods": 6,
            "Construction Materials": 5,
            "Textiles": 5,
            "Food Products": 6
        }
    },
    "transportation_method": {
        "weight": 0.15,
        "options": {
            "Truck": 6,
            "Rail": 4,
            "Ship": 5,
            "Air": 7,
            "Pipeline": 3,
            "Intermodal": 6
        }
    },
    "distance_covered": {
        "weight": 0.15,
        "score_ranges": [
            (0, 100, 3),
            (101, 500, 5),
            (501, 1000, 7),
            (1001, 2500, 8),
            (2501, 999999, 9)
        ]
    },
    "frequency_of_transit": {
        "weight": 0.15,
        "options": {
            "Daily": 8,
            "Weekly": 6,
            "Monthly": 5,
            "Quarterly": 4,
            "Annual": 3,
            "One-time": 2
        }
    },
    "packaging_quality": {
        "weight": 0.2,
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Fair": 6,
            "Poor": 9
        }
    },
    "claims_history": {
        "weight": 0.15,
        "score_ranges": [
            (0, 0, 2),
            (1, 1, 4),
            (2, 3, 6),
            (4, 5, 8),
            (6, 999, 10)
        ]
    }
}

# Premium Categories
PREMIUM_CATEGORIES = {
    "Low": (0, 4.0),
    "Medium": (4.1, 7.0),
    "High": (7.1, 10.0)
}

class InlandMarineRatingEngine:
    def __init__(self):
        self.config = INLAND_MARINE_CONFIG
        self.categories = PREMIUM_CATEGORIES
        logger.info("Inland Marine Rating Engine initialized")
    
    def _get_range_score(self, value, score_ranges):
        """Get risk score based on value ranges"""
        try:
            numeric_value = float(value) if value else 0
            for min_val, max_val, score in score_ranges:
                if min_val <= numeric_value <= max_val:
                    return score
            return 5  # Default score if no range matches
        except (ValueError, TypeError):
            return 5
    
    def _get_premium_category(self, total_score):
        """Determine premium category based on total score"""
        for category, (min_score, max_score) in self.categories.items():
            if min_score <= total_score <= max_score:
                return category
        return "Medium"  # Default category
    
    def calculate_risk_score(self, claim_data: Dict) -> Dict:
        """Calculate comprehensive inland marine risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                
                if "options" in config:
                    # Categorical factors
                    risk_score = config["options"].get(factor_value, 5)  # Default 5 if not found
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                else:
                    risk_score = 5  # Default
                
                weighted_score = weight * risk_score
                total_score += weighted_score
                
                factor_scores[factor] = {
                    "value": factor_value,
                    "risk_score": risk_score,
                    "weight": weight,
                    "weighted_score": round(weighted_score, 3)
                }
            
            # Determine category and fraud indication
            total_score = round(total_score, 2)
            category = self._get_premium_category(total_score)
            is_high_risk = total_score >= 7.0
            fraud_probability = min(total_score / 10.0, 1.0)
            
            # Generate risk explanation
            risk_reasons = self._generate_risk_reasons(claim_data, factor_scores)
            
            result = {
                "lob": "inland_marine",
                "total_score": total_score,
                "premium_category": category,
                "factor_breakdown": factor_scores,
                "is_high_risk": is_high_risk,
                "fraud_probability": fraud_probability,
                "confidence": calculate_confidence_level(fraud_probability),
                "risk_reasons": risk_reasons,
                "rating_summary": f"Inland Marine Rating: {total_score}/10 - {category} Risk"
            }
            
            logger.info(f"Inland marine claim scored: {total_score} ({category})")
            return result
            
        except Exception as e:
            logger.error(f"Error in inland marine rating: {str(e)}")
            return {
                "lob": "inland_marine",
                "total_score": 5.0,
                "premium_category": "Medium",
                "factor_breakdown": {},
                "is_high_risk": False,
                "fraud_probability": 0.5,
                "confidence": "LOW",
                "risk_reasons": ["Unable to calculate risk score"],
                "rating_summary": "Rating calculation failed"
            }
    
    def _generate_risk_reasons(self, claim_data: Dict, factor_scores: Dict) -> List[str]:
        """Generate human-readable risk assessment reasons"""
        reasons = []
        
        # Analyze each factor for risk explanation
        for factor, scores in factor_scores.items():
            risk_score = scores["risk_score"]
            value = scores["value"]
            
            if factor == "type_of_goods":
                if risk_score >= 8:
                    reasons.append(f"High-risk goods type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk goods type: {value}")
                    
            elif factor == "transportation_method":
                if risk_score >= 7:
                    reasons.append(f"High-risk transport method: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk transport method: {value}")
                    
            elif factor == "distance_covered":
                if risk_score >= 8:
                    reasons.append(f"Long-distance transport increases risk: {value} miles")
                elif risk_score <= 4:
                    reasons.append(f"Short-distance transport: {value} miles")
                    
            elif factor == "packaging_quality":
                if risk_score >= 8:
                    reasons.append(f"Poor packaging quality increases damage risk")
                elif risk_score <= 3:
                    reasons.append(f"Excellent packaging quality reduces risk")
                    
            elif factor == "claims_history":
                if risk_score >= 8:
                    reasons.append(f"High claims history indicates elevated risk")
                elif risk_score <= 3:
                    reasons.append(f"Clean claims history")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

# Initialize the models
fraud_model = FraudDetectionModel()
inland_marine_engine = InlandMarineRatingEngine()

@app.route('/')
def dashboard():
    """Dashboard with dynamic metrics and LOB filtering"""
    try:
        lob_filter = request.args.get('lob', 'all')
        
        if lob_filter == 'inland_marine':
            # Get inland marine specific metrics
            metrics = data_store.get_lob_metrics('inland_marine')
            high_risk_claims = data_store.get_lob_high_risk_claims('inland_marine')
        elif lob_filter == 'all':
            metrics = data_store.get_metrics()
            high_risk_claims = data_store.get_high_risk_claims()
        else:
            # For other specific LOBs, filter accordingly
            metrics = data_store.get_lob_metrics(lob_filter)
            high_risk_claims = data_store.get_lob_high_risk_claims(lob_filter)
        
        return render_template('dashboard.html', 
                             metrics=metrics, 
                             high_risk_claims=high_risk_claims,
                             selected_lob=lob_filter)
    except Exception as e:
        logger.error(f"Error loading dashboard: {str(e)}")
        return render_template('dashboard.html', 
                             metrics={'total_claims': 0, 'fraud_detected': 0, 'total_amount': 0, 'amount_saved': 0},
                             high_risk_claims=[],
                             selected_lob='all')

@app.route('/new-claim')
def new_claim():
    response = make_response(render_template('new_claim.html'))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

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

@app.route('/api/score-claim/<lob_type>', methods=['POST'])
def score_claim_lob(lob_type):
    """Score a claim for specific Line of Business"""
    try:
        if not request.json:
            return jsonify({'error': 'No data provided'}), 400
        
        claim_data = request.json
        
        # Validate required fields
        required_fields = ['claimant', 'amount']
        for field in required_fields:
            if field not in claim_data or not claim_data[field]:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        if lob_type == 'inland_marine':
            # Use inland marine specific rating engine
            rating_result = inland_marine_engine.calculate_risk_score(claim_data)
            
            # Also run general ML fraud detection for comparison
            ml_result = fraud_model.predict_claim(claim_data)
            
            # Add LOB info and combine results
            claim_data['lob'] = 'inland_marine'
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            # Return comprehensive result
            return jsonify({
                'claim_id': claim_id,
                'lob': 'inland_marine',
                'rating_score': rating_result['total_score'],
                'premium_category': rating_result['premium_category'],
                'factor_breakdown': rating_result['factor_breakdown'],
                'ml_fraud_score': ml_result['risk_score'],
                'is_fraud': bool(rating_result['is_high_risk']),
                'fraud_probability': float(rating_result['fraud_probability']),
                'confidence': rating_result['confidence'],
                'reasons': rating_result['risk_reasons'],
                'rating_summary': rating_result['rating_summary']
            })
        else:
            # For other LOBs, use generic fraud detection
            return score_claim_generic(claim_data)
            
    except ValueError as e:
        logger.error(f"Validation error in LOB scoring: {str(e)}")
        return jsonify({'error': f'Invalid data: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error in LOB scoring: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/score-claim', methods=['POST'])
def score_claim():
    """Legacy endpoint for backward compatibility"""
    return score_claim_generic(request.json)

def score_claim_generic(claim_data):
    """Score a claim using generic fraud detection"""
    try:
        if not claim_data:
            return jsonify({'error': 'No data provided'}), 400
        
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
            'is_fraud': bool(prediction_result['is_fraud']),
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