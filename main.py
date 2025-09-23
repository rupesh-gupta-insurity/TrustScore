from flask import Flask, render_template, request, jsonify, make_response
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import json
import logging
from typing import Dict, List, Tuple
import os


class Base(DeclarativeBase):
    pass


db = SQLAlchemy(model_class=Base)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['DEBUG'] = False  # Disable debug mode for production
# Setup secret key, required by sessions
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or "a secret key"
# Configure the database, relative to the app instance folder
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL")
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}
# Initialize the app with the extension, flask-sqlalchemy >= 3.0.x
db.init_app(app)

def _normalize_existing_claims():
    """
    One-time startup normalization for existing database records.
    Fixes JSON format issues in existing claims.
    """
    if not ClaimModel:
        logger.info("ClaimModel not available, skipping normalization")
        return
    
    try:
        from models import _to_json_text
        
        # Process claims in batches to avoid memory issues
        batch_size = 10
        offset = 0
        total_normalized = 0
        
        while True:
            claims_batch = ClaimModel.query.offset(offset).limit(batch_size).all()
            if not claims_batch:
                break
                
            batch_count = 0
            for claim in claims_batch:
                try:
                    # Normalize JSON fields using safe helpers
                    original_reasons = claim.reasons
                    original_factor_breakdown = claim.factor_breakdown
                    
                    claim.reasons = _to_json_text(original_reasons, [])
                    claim.factor_breakdown = _to_json_text(original_factor_breakdown, {})
                    
                    batch_count += 1
                    
                except Exception as e:
                    logger.warning(f"Failed to normalize claim {claim.id}: {e}")
                    continue
            
            if batch_count > 0:
                try:
                    db.session.commit()
                    total_normalized += batch_count
                    logger.info(f"Normalized {batch_count} claims in batch (offset {offset})")
                except Exception as e:
                    logger.error(f"Failed to commit normalization batch: {e}")
                    db.session.rollback()
            
            offset += batch_size
        
        if total_normalized > 0:
            logger.info(f"Successfully normalized {total_normalized} existing database claims")
        else:
            logger.info("No claims required normalization")
            
    except Exception as e:
        logger.error(f"Error during database normalization: {e}")
        db.session.rollback()

# Initialize database and models when app starts
ClaimModel = None
try:
    with app.app_context():
        from models import ClaimModel as BaseClaimModel
        ClaimModel = BaseClaimModel.init_db(db)
        db.create_all()
        logger.info("Database initialized successfully")
        
        # Perform one-time database normalization for existing records
        _normalize_existing_claims()
        
except Exception as e:
    logger.warning(f"Database initialization failed: {e}. Using in-memory storage.")


class Claim:
    """Simple class to convert claim dictionaries to objects for template attribute access"""
    def __init__(self, claim_dict):
        for key, value in claim_dict.items():
            setattr(self, key, value)

# In-memory data store for claims (replace with database in production)
class ClaimsDataStore:
    def __init__(self):
        self.claims = []  # Start with empty claims list
        self.next_claim_id = 1  # Start claim IDs from 1
        
        # Define LOB to claim type mapping
        self.lob_claim_type_mapping = {
            'inland_marine': 'Marine Cargo Damage',
            'general_liability': 'General Liability Claim',
            'commercial_property': 'Commercial Property Damage',
            'commercial_package': 'Commercial Package Claim',
            'auto': 'Vehicle Collision',
            'property': 'Property Damage', 
            'health': 'Medical',
            'life': 'Accidental Death',
            'general': 'General Claim'
        }
    
    def get_claim_type_for_lob(self, lob: str) -> str:
        """Get appropriate claim type based on Line of Business"""
        return self.lob_claim_type_mapping.get(lob, self.lob_claim_type_mapping['general'])
    
    def save_memory_claims_to_database(self) -> int:
        """
        Migrate all in-memory claims to database storage.
        Returns number of claims successfully saved.
        """
        if not self.claims:
            logger.info("No in-memory claims to migrate")
            return 0
        
        global ClaimModel
        if not ClaimModel:
            logger.warning("ClaimModel not available, cannot migrate in-memory claims")
            return 0
            
        saved_count = 0
        for claim_data in self.claims[:]:  # Create copy to avoid modification during iteration
            try:
                # Check if claim already exists in database (to avoid duplicates)
                existing_claim = ClaimModel.query.filter_by(id=claim_data['id']).first()
                if existing_claim:
                    logger.info(f"Claim {claim_data['id']} already exists in database, skipping")
                    continue
                
                # Create database record
                claim_model = ClaimModel.from_dict(claim_data)
                db.session.add(claim_model)
                db.session.commit()
                
                logger.info(f"Migrated in-memory claim to database: {claim_data['id']}")
                saved_count += 1
                
            except Exception as e:
                logger.error(f"Failed to migrate claim {claim_data.get('id', 'Unknown')}: {e}")
                db.session.rollback()
                continue
        
        if saved_count > 0:
            logger.info(f"Successfully migrated {saved_count} in-memory claims to database")
            # Clear in-memory claims after successful migration
            self.claims.clear()
        
        return saved_count
    
    def add_claim(self, claim_data: Dict) -> str:
        # Try to save to database first, fallback to in-memory if database fails
        try:
            global ClaimModel
            if ClaimModel:
                # Generate claim ID based on highest existing ID number to avoid collisions
                try:
                    # Get the highest ID number from existing claims
                    highest_claim = ClaimModel.query.filter(ClaimModel.id.like('CLM-2024-%')).order_by(ClaimModel.id.desc()).first()
                    if highest_claim:
                        # Extract number from ID like "CLM-2024-015" -> 15
                        highest_num = int(highest_claim.id.split('-')[-1])
                        claim_id = f"CLM-2024-{highest_num + 1:03d}"
                    else:
                        # No existing claims, start with 001
                        claim_id = "CLM-2024-001"
                except Exception as e:
                    # Fallback to count-based if ID parsing fails
                    logger.warning(f"Failed to parse highest ID, using count fallback: {e}")
                    existing_claims = ClaimModel.query.count()
                    claim_id = f"CLM-2024-{existing_claims + 1:03d}"
                claim_data['id'] = claim_id
                claim_data['date'] = datetime.now().strftime('%Y-%m-%d')
                claim_data['status'] = 'Under Review'
                
                # Create database record
                claim_model = ClaimModel.from_dict(claim_data)
                db.session.add(claim_model)
                db.session.commit()
                
                logger.info(f"Added new claim to database: {claim_id}")
                return claim_id
            else:
                raise Exception("ClaimModel not initialized")
                
        except Exception as e:
            logger.warning(f"Database save failed: {e}. Falling back to in-memory storage.")
            # Fallback to in-memory storage
            claim_id = f"CLM-2024-{self.next_claim_id:03d}"
            claim_data['id'] = claim_id
            claim_data['date'] = datetime.now().strftime('%Y-%m-%d')
            claim_data['status'] = 'Under Review'
            self.claims.append(claim_data)
            self.next_claim_id += 1
            logger.info(f"Added new claim to memory: {claim_id}")
            return claim_id
    
    def get_all_claims(self) -> List[Dict]:
        # Try to get from database first, fallback to in-memory if database fails
        try:
            global ClaimModel
            if ClaimModel:
                claims_from_db = ClaimModel.query.all()
                claims_data = [claim.to_dict() for claim in claims_from_db]
                logger.info(f"Retrieved {len(claims_data)} claims from database")
                return claims_data
            else:
                raise Exception("ClaimModel not initialized")
                
        except Exception as e:
            logger.warning(f"Database retrieval failed: {e}. Using in-memory storage.")
            return self.claims
    
    def get_high_risk_claims(self, threshold: float = 0.7) -> List[Dict]:
        claims = self.get_all_claims()  # Get from database
        return [c for c in claims if c.get('fraud_probability', 0) >= threshold]
    
    def get_metrics(self) -> Dict:
        claims = self.get_all_claims()  # Get from database
        total_claims = len(claims)
        fraud_detected = len([c for c in claims if c.get('is_fraud', False)])
        total_amount = sum(c.get('amount', 0) for c in claims)
        amount_saved = sum(c.get('amount', 0) for c in claims if c.get('is_fraud', False))
        
        return {
            'total_claims': total_claims,
            'fraud_detected': fraud_detected,
            'total_amount': total_amount,
            'amount_saved': amount_saved
        }
    
    def get_lob_claims(self, lob: str) -> List[Dict]:
        """Get claims filtered by Line of Business"""
        claims = self.get_all_claims()  # Get from database
        if lob == 'all':
            return claims
        return [c for c in claims if c.get('lob') == lob]
    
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
    
    def get_analytics_data(self) -> Dict:
        """Calculate comprehensive analytics from all claims"""
        claims = self.get_all_claims()  # Use database-aware method
        
        if not claims:
            return {
                'summary_metrics': {
                    'average_risk_score': 0.0,
                    'fraud_detection_rate': 0.0,
                    'high_risk_rate': 0.0,
                    'processing_time': 0.8
                },
                'claim_type_distribution': {},
                'risk_score_distribution': {'low': 0, 'medium': 0, 'high': 0},
                'monthly_trends': []
            }
        
        # Calculate summary metrics
        total_claims = len(claims)
        risk_scores = [c.get('risk_score', 0) for c in claims]
        average_risk_score = sum(risk_scores) / total_claims if risk_scores else 0
        
        # Calculate fraud detection metrics
        fraud_claims = [c for c in claims if c.get('is_fraud', False)]
        legitimate_claims = [c for c in claims if not c.get('is_fraud', False)]
        high_risk_claims = [c for c in claims if c.get('risk_score', 0) >= 70]
        medium_risk_claims = [c for c in claims if 40 <= c.get('risk_score', 0) < 70]
        fraud_count = len(fraud_claims)
        legitimate_count = len(legitimate_claims)
        high_risk_count = len(high_risk_claims)
        medium_risk_count = len(medium_risk_claims)
        
        # Calculate real data-driven metrics
        fraud_detection_rate = (fraud_count / total_claims * 100) if total_claims > 0 else 0
        high_risk_rate = (high_risk_count / total_claims * 100) if total_claims > 0 else 0
        medium_risk_rate = (medium_risk_count / total_claims * 100) if total_claims > 0 else 0
        # Combined high and medium risk rate for fraud detection display
        high_medium_risk_rate = ((high_risk_count + medium_risk_count) / total_claims * 100) if total_claims > 0 else 0
        
        # Calculate average processing time from actual claim timestamps (if available)
        # For now, we'll estimate based on claim complexity - more complex claims take longer
        complex_claims = [c for c in claims if c.get('risk_score', 0) >= 70 or c.get('amount', 0) >= 50000]
        avg_processing_time = 0.6 if len(complex_claims) == 0 else 0.8 + (len(complex_claims) / total_claims * 0.4)
        
        # Claim type distribution
        type_counts = {}
        for claim in claims:
            claim_type = claim.get('type', 'Unknown')
            risk_level = 'High' if claim.get('risk_score', 0) >= 70 else 'Medium' if claim.get('risk_score', 0) >= 40 else 'Low'
            if claim_type not in type_counts:
                type_counts[claim_type] = {'High': 0, 'Medium': 0, 'Low': 0, 'Total': 0}
            type_counts[claim_type][risk_level] += 1
            type_counts[claim_type]['Total'] += 1
        
        # Risk score distribution
        risk_distribution = {'low': 0, 'medium': 0, 'high': 0}
        for score in risk_scores:
            if score >= 70:
                risk_distribution['high'] += 1
            elif score >= 40:
                risk_distribution['medium'] += 1
            else:
                risk_distribution['low'] += 1
        
        # Monthly trends (group by month)
        from collections import defaultdict
        monthly_data = defaultdict(lambda: {'claims': 0, 'fraud_detected': 0, 'amount': 0, 'amount_saved': 0})
        
        for claim in claims:
            # Parse date and group by month
            date_str = claim.get('date', '2024-01-01')
            try:
                month_key = date_str[:7]  # YYYY-MM format
                monthly_data[month_key]['claims'] += 1
                monthly_data[month_key]['amount'] += claim.get('amount', 0)
                if claim.get('is_fraud', False):
                    monthly_data[month_key]['fraud_detected'] += 1
                    monthly_data[month_key]['amount_saved'] += claim.get('amount', 0)
            except:
                pass
        
        # Convert to list format for charts
        monthly_trends = []
        for month, data in sorted(monthly_data.items()):
            monthly_trends.append({
                'month': month,
                'claims': data['claims'],
                'fraud_detected': data['fraud_detected'],
                'amount': data['amount'],
                'amount_saved': data['amount_saved']
            })
        
        return {
            'summary_metrics': {
                'average_risk_score': round(average_risk_score, 1),
                'fraud_detection_rate': round(high_medium_risk_rate, 1),  # Now shows high + medium risk rate
                'high_risk_rate': round(high_risk_rate, 1),
                'medium_risk_rate': round(medium_risk_rate, 1),
                'processing_time': round(avg_processing_time, 2)
            },
            'claim_type_distribution': type_counts,
            'risk_score_distribution': risk_distribution,
            'monthly_trends': monthly_trends,
            'total_claims': total_claims,
            'fraud_claims': fraud_count,
            'legitimate_claims': legitimate_count
        }

# Initialize data store
data_store = ClaimsDataStore()

# Migrate any existing in-memory claims to database after initialization
if ClaimModel:
    try:
        with app.app_context():
            migrated_count = data_store.save_memory_claims_to_database()
            if migrated_count > 0:
                logger.info(f"Startup: Migrated {migrated_count} in-memory claims to database")
    except Exception as e:
        logger.warning(f"Failed to migrate in-memory claims at startup: {e}")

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
            # Improved category assignment with SUSPICIOUS category
            if is_fraud or fraud_probability >= 0.70:
                category = "FRAUDULENT"
            elif fraud_probability >= 0.40:
                category = "SUSPICIOUS"
            else:
                category = "LEGITIMATE"
            
            # Generate explanation
            reasons = self._generate_reasons(claim_data, fraud_probability)
            
            result = {
                'risk_score': risk_score,
                'fraud_probability': float(fraud_probability),
                'is_fraud': is_fraud,
                'category': category,
                'reasons': reasons,
                # Improved confidence calculation with LOW, MEDIUM, HIGH levels
                'confidence': 'HIGH' if abs(fraud_probability - 0.5) > 0.35 else 'MEDIUM' if abs(fraud_probability - 0.5) > 0.15 else 'LOW'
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

# Enhanced Inland Marine Rating Configuration (7 Factors)
INLAND_MARINE_CONFIG = {
    "type_of_goods": {
        "weight": 0.18,  # Reduced from 0.20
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
    "claim_amount": {
        "weight": 0.17,  # NEW risk factor
        "score_ranges": [
            (0, 5000, 2),           # Very low amounts - potentially suspicious
            (5001, 25000, 3),       # Low amounts - normal risk
            (25001, 100000, 5),     # Medium amounts - standard risk
            (100001, 500000, 7),    # High amounts - elevated risk
            (500001, 1000000, 8),   # Very high amounts - high risk
            (1000001, 5000000, 9),  # Extremely high - very high risk
            (5000001, 999999999, 10) # Suspicious amounts - maximum risk
        ]
    },
    "packaging_quality": {
        "weight": 0.17,  # Reduced from 0.20
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Fair": 6,
            "Poor": 9
        }
    },
    "transportation_method": {
        "weight": 0.13,  # Reduced from 0.15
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
        "weight": 0.13,  # Reduced from 0.15
        "score_ranges": [
            (0, 100, 3),
            (101, 500, 5),
            (501, 1000, 7),
            (1001, 2500, 8),
            (2501, 999999, 9)
        ]
    },
    "frequency_of_transit": {
        "weight": 0.12,  # Reduced from 0.15
        "options": {
            "Daily": 8,
            "Weekly": 6,
            "Monthly": 5,
            "Quarterly": 4,
            "Annual": 3,
            "One-time": 2
        }
    },
    "claims_history": {
        "weight": 0.10,  # Reduced from 0.15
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

# General Liability Rating Configuration
GENERAL_LIABILITY_CONFIG = {
    "business_type": {
        "weight": 0.25,
        "options": {
            "Retail Store": 5,
            "Restaurant": 7,
            "Construction": 9,
            "Healthcare": 6,
            "Professional Services": 4,
            "Manufacturing": 8,
            "Real Estate": 5,
            "Technology": 3,
            "Education": 4,
            "Transportation": 8
        }
    },
    "premises_condition": {
        "weight": 0.2,
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Fair": 6,
            "Poor": 8,
            "Hazardous": 10
        }
    },
    "customer_traffic": {
        "weight": 0.2,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 9
        }
    },
    "safety_measures": {
        "weight": 0.15,
        "options": {
            "Comprehensive": 2,
            "Good": 4,
            "Basic": 6,
            "Minimal": 8,
            "None": 10
        }
    },
    "claims_history": {
        "weight": 0.2,
        "score_ranges": [
            (0, 0, 2),
            (1, 1, 4),
            (2, 3, 6),
            (4, 5, 8),
            (6, 999, 10)
        ]
    }
}

# Commercial Property Rating Configuration
COMMERCIAL_PROPERTY_CONFIG = {
    "construction_type": {
        "weight": 0.15,
        "options": {
            "Fire Resistive": 3,
            "Non-Combustible": 4,
            "Masonry Non-Combustible": 5,
            "Joisted Masonry": 6,
            "Frame": 8,
            "Modified Fire Resistive": 4
        }
    },
    "occupancy_type": {
        "weight": 0.1,
        "options": {
            "Office": 4,
            "Retail": 6,
            "Warehouse": 5,
            "Manufacturing": 8,
            "Restaurant": 7,
            "Hotel": 6,
            "School": 3,
            "Hospital": 5
        }
    },
    "protection_level": {
        "weight": 0.2,
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Fair": 6,
            "Poor": 8,
            "None": 10
        }
    },
    "exposure_level": {
        "weight": 0.15,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    },
    "property_value": {
        "weight": 0.1,
        "score_ranges": [
            (0, 100000, 3),
            (100001, 500000, 4),
            (500001, 1000000, 5),
            (1000001, 5000000, 7),
            (5000001, 999999999, 9)
        ]
    },
    "location_risk": {
        "weight": 0.1,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    },
    "claims_history": {
        "weight": 0.1,
        "score_ranges": [
            (0, 0, 2),
            (1, 1, 4),
            (2, 3, 6),
            (4, 5, 8),
            (6, 999, 10)
        ]
    },
    "business_type": {
        "weight": 0.1,
        "options": {
            "Office": 4,
            "Retail": 6,
            "Manufacturing": 8,
            "Healthcare": 5,
            "Education": 3,
            "Technology": 4,
            "Food Service": 7,
            "Construction": 9
        }
    }
}

# Commercial Package Rating Configuration
COMMERCIAL_PACKAGE_CONFIG = {
    "building_construction": {
        "weight": 0.1,
        "options": {
            "Fire Resistive": 3,
            "Non-Combustible": 4,
            "Masonry Non-Combustible": 5,
            "Joisted Masonry": 6,
            "Frame": 8,
            "Modified Fire Resistive": 4
        }
    },
    "location_risk": {
        "weight": 0.1,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    },
    "fire_protection": {
        "weight": 0.1,
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Fair": 6,
            "Poor": 8,
            "None": 10
        }
    },
    "business_type": {
        "weight": 0.1,
        "options": {
            "Office": 4,
            "Retail": 6,
            "Manufacturing": 8,
            "Healthcare": 5,
            "Education": 3,
            "Technology": 4,
            "Food Service": 7,
            "Construction": 9
        }
    },
    "customer_traffic": {
        "weight": 0.1,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 9
        }
    },
    "claims_history": {
        "weight": 0.1,
        "score_ranges": [
            (0, 0, 2),
            (1, 1, 4),
            (2, 3, 6),
            (4, 5, 8),
            (6, 999, 10)
        ]
    },
    "dependency_on_location": {
        "weight": 0.05,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    },
    "recovery_plan": {
        "weight": 0.05,
        "options": {
            "Comprehensive": 2,
            "Good": 4,
            "Basic": 6,
            "Minimal": 8,
            "None": 10
        }
    },
    "security_measures": {
        "weight": 0.1,
        "options": {
            "Comprehensive": 2,
            "Good": 4,
            "Basic": 6,
            "Minimal": 8,
            "None": 10
        }
    },
    "local_crime_rate": {
        "weight": 0.1,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    }
}

# Auto Insurance Rating Configuration
AUTO_CONFIG = {
    "driver_age": {
        "weight": 0.091,
        "score_ranges": [
            (16, 19, 9),      # Very high risk - teen drivers
            (20, 24, 8),      # High risk - young drivers
            (25, 35, 4),      # Lower risk - experienced drivers
            (36, 55, 3),      # Lowest risk - mature drivers
            (56, 65, 4),      # Slight increase - aging
            (66, 75, 6),      # Higher risk - senior drivers
            (76, 999, 8)      # High risk - elderly drivers
        ]
    },
    "driving_experience": {
        "weight": 0.091,
        "score_ranges": [
            (0, 1, 9),        # New driver - very high risk
            (2, 3, 7),        # Limited experience - high risk
            (4, 7, 5),        # Moderate experience
            (8, 15, 4),       # Good experience
            (16, 25, 3),      # Excellent experience
            (26, 999, 4)      # Very experienced (slight increase for very old experience)
        ]
    },
    "vehicle_age": {
        "weight": 0.091,
        "score_ranges": [
            (0, 2, 7),        # New cars - higher theft/comprehensive risk
            (3, 5, 5),        # Recent models - moderate risk
            (6, 10, 4),       # Established models - lower risk
            (11, 15, 6),      # Older cars - higher maintenance risk
            (16, 999, 8)      # Very old cars - highest risk
        ]
    },
    "vehicle_type": {
        "weight": 0.091,
        "options": {
            "Sedan": 4,
            "SUV": 5,
            "Pickup Truck": 6,
            "Minivan": 3,
            "Hatchback": 4,
            "Coupe": 6,
            "Convertible": 7,
            "Sports Car": 9,
            "Luxury Vehicle": 8,
            "Electric Vehicle": 3,
            "Hybrid": 3
        }
    },
    "usage_type": {
        "weight": 0.091,
        "options": {
            "Personal": 4,
            "Commuting": 6,
            "Commercial": 8,
            "Rideshare": 7,
            "Delivery": 8,
            "Recreational": 3
        }
    },
    "location_risk": {
        "weight": 0.091,
        "options": {
            "Very Low": 2,
            "Low": 4,
            "Moderate": 6,
            "High": 8,
            "Very High": 10
        }
    },
    "accident_history": {
        "weight": 0.136,
        "score_ranges": [
            (0, 0, 2),        # No accidents
            (1, 1, 6),        # One accident
            (2, 2, 8),        # Two accidents
            (3, 3, 9),        # Three accidents
            (4, 999, 10)      # Multiple accidents
        ]
    },
    "claim_history": {
        "weight": 0.091,
        "score_ranges": [
            (0, 0, 2),        # No claims
            (1, 1, 5),        # One claim
            (2, 2, 7),        # Two claims
            (3, 3, 8),        # Three claims
            (4, 999, 10)      # Multiple claims
        ]
    },
    "coverage_type": {
        "weight": 0.045,
        "options": {
            "Liability Only": 3,
            "Comprehensive": 5,
            "Full Coverage": 4,
            "Collision": 4
        }
    },
    "mileage": {
        "weight": 0.091,
        "score_ranges": [
            (0, 5000, 3),      # Very low mileage
            (5001, 8000, 4),   # Low mileage
            (8001, 12000, 5),  # Average mileage
            (12001, 15000, 6), # Above average
            (15001, 20000, 7), # High mileage
            (20001, 999999, 9) # Very high mileage
        ]
    },
    "driver_behavior": {
        "weight": 0.091,
        "options": {
            "Excellent": 2,
            "Good": 4,
            "Average": 6,
            "Poor": 8,
            "Dangerous": 10
        }
    }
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
    
    def _validate_amount_consistency(self, claim_data: Dict) -> Dict:
        """Check if claim amount makes sense for goods type and provide risk modifiers"""
        amount = float(claim_data.get('amount', 0))
        goods_type = claim_data.get('type_of_goods')
        
        # Expected amount ranges by goods type (min, max)
        amount_expectations = {
            'Electronics': (10000, 2000000),
            'Art & Antiques': (50000, 10000000),
            'Pharmaceuticals': (25000, 5000000),
            'Raw Materials': (5000, 500000),
            'Construction Materials': (10000, 1000000),
            'Machinery': (50000, 3000000),
            'Consumer Goods': (5000, 1000000),
            'Textiles': (5000, 500000),
            'Food Products': (5000, 1000000)
        }
        
        validation_result = {
            'flag': None,
            'risk_modifier': 0,
            'explanation': ''
        }
        
        if goods_type and goods_type in amount_expectations:
            min_expected, max_expected = amount_expectations[goods_type]
            
            if amount < min_expected * 0.1:  # Suspiciously low (less than 10% of minimum)
                validation_result = {
                    'flag': 'amount_too_low',
                    'risk_modifier': 2,
                    'explanation': f'Amount ${amount:,.0f} unusually low for {goods_type} (expected min: ${min_expected:,.0f})'
                }
            elif amount > max_expected * 2:  # Suspiciously high (more than 200% of maximum)
                validation_result = {
                    'flag': 'amount_too_high', 
                    'risk_modifier': 3,
                    'explanation': f'Amount ${amount:,.0f} unusually high for {goods_type} (expected max: ${max_expected:,.0f})'
                }
            elif amount < min_expected * 0.5:  # Moderately low
                validation_result = {
                    'flag': 'amount_low',
                    'risk_modifier': 1,
                    'explanation': f'Amount ${amount:,.0f} below typical range for {goods_type}'
                }
            elif amount > max_expected:  # Moderately high
                validation_result = {
                    'flag': 'amount_high',
                    'risk_modifier': 1,
                    'explanation': f'Amount ${amount:,.0f} above typical range for {goods_type}'
                }
        
        return validation_result
    
    def calculate_risk_score(self, claim_data: Dict) -> Dict:
        """Calculate comprehensive inland marine risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            amount_validation = None
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                used_default = False
                
                if factor == 'claim_amount':
                    # Special handling for claim_amount with validation
                    # Get the actual amount from the 'amount' field, not 'claim_amount'
                    actual_amount = claim_data.get('amount')
                    base_risk_score = self._get_range_score(actual_amount, config["score_ranges"])
                    amount_validation = self._validate_amount_consistency(claim_data)
                    
                    # Apply risk modifier from validation
                    final_risk_score = min(10, base_risk_score + amount_validation['risk_modifier'])
                    risk_score = final_risk_score
                    
                    factor_scores[factor] = {
                        "value": float(actual_amount) if actual_amount else 0,
                        "base_risk_score": base_risk_score,
                        "validation_modifier": amount_validation['risk_modifier'],
                        "risk_score": risk_score,
                        "weight": weight,
                        "weighted_score": round(weight * risk_score, 3),
                        "used_default": used_default,
                        "validation_flag": amount_validation['flag'],
                        "validation_explanation": amount_validation['explanation']
                    }
                elif "options" in config:
                    # Categorical factors
                    if factor_value in config["options"]:
                        risk_score = config["options"][factor_value]
                    else:
                        risk_score = 5  # Default
                        used_default = True
                        logger.warning(f"Inland Marine: Unknown {factor} value '{factor_value}', using default score 5. Valid options: {list(config['options'].keys())}")
                    
                    factor_scores[factor] = {
                        "value": factor_value,
                        "risk_score": risk_score,
                        "weight": weight,
                        "weighted_score": round(weight * risk_score, 3),
                        "used_default": used_default
                    }
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                    
                    factor_scores[factor] = {
                        "value": factor_value,
                        "risk_score": risk_score,
                        "weight": weight,
                        "weighted_score": round(weight * risk_score, 3),
                        "used_default": used_default
                    }
                else:
                    risk_score = 5  # Default
                    used_default = True
                    
                    factor_scores[factor] = {
                        "value": factor_value,
                        "risk_score": risk_score,
                        "weight": weight,
                        "weighted_score": round(weight * risk_score, 3),
                        "used_default": used_default
                    }
                
                weighted_score = weight * risk_score
                total_score += weighted_score
            
            # Determine category and fraud indication
            total_score = round(total_score, 2)
            category = self._get_premium_category(total_score)
            is_high_risk = total_score >= 7.0
            fraud_probability = min(total_score / 10.0, 1.0)
            
            # Generate risk explanation
            risk_reasons = self._generate_risk_reasons(claim_data, factor_scores)
            
            # Determine fraud category based on risk score and fraud probability
            if is_high_risk or fraud_probability >= 0.70:
                fraud_category = "FRAUDULENT"
            elif fraud_probability >= 0.40:
                fraud_category = "SUSPICIOUS"
            else:
                fraud_category = "LEGITIMATE"
            
            result = {
                "lob": "inland_marine",
                "total_score": total_score,
                "premium_category": category,
                "category": fraud_category,  # Add fraud category
                "factor_breakdown": factor_scores,
                "is_high_risk": is_high_risk,
                "fraud_probability": fraud_probability,
                "confidence": "HIGH" if abs(fraud_probability - 0.5) > 0.3 else "MEDIUM",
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

class InlandMarineLogisticModel:
    """Logistic Regression model for inland marine risk assessment using existing 7 factors"""
    
    def __init__(self):
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        self.config = INLAND_MARINE_CONFIG
        self.is_trained = False
        self._train_model()
        logger.info("Inland Marine Logistic Regression model initialized and trained")
    
    def _extract_features(self, claim_data: Dict) -> np.ndarray:
        """Convert claim data to feature vector using existing 7 factors"""
        features = []
        
        # Use the same scoring logic as the rating engine
        for factor, config in self.config.items():
            factor_value = claim_data.get(factor)
            
            if factor == 'claim_amount':
                # Log-transform and normalize amount for ML
                amount = float(factor_value) if factor_value else 1
                log_amount = np.log10(max(amount, 1))
                # Scale log amount to 1-10 range similar to other factors
                normalized_amount = min(10, max(1, (log_amount - 2) * 2 + 1))
                features.append(normalized_amount)
            elif "options" in config:
                # Categorical factors - use the risk score as feature
                score = config["options"].get(factor_value, 5)
                features.append(score)
            elif "score_ranges" in config:
                # Range-based factors
                score = self._get_range_score(factor_value, config["score_ranges"])
                features.append(score)
            else:
                features.append(5)  # Default
        
        return np.array(features).reshape(1, -1)
    
    def _get_range_score(self, value, score_ranges):
        """Get risk score based on value ranges (same as rating engine)"""
        try:
            numeric_value = float(value) if value else 0
            for min_val, max_val, score in score_ranges:
                if min_val <= numeric_value <= max_val:
                    return score
            return 5  # Default score if no range matches
        except (ValueError, TypeError):
            return 5
    
    def _train_model(self):
        """Train the logistic regression model on synthetic inland marine data"""
        np.random.seed(42)
        n_samples = 1500
        
        # Generate realistic inland marine claims data
        synthetic_data = []
        labels = []
        
        for _ in range(n_samples):
            # Generate claim data using realistic distributions
            claim = self._generate_synthetic_claim()
            features = self._extract_features(claim).flatten()
            
            # Calculate fraud probability based on feature combinations
            fraud_prob = self._calculate_synthetic_fraud_probability(claim, features)
            is_fraud = np.random.binomial(1, fraud_prob)
            
            synthetic_data.append(features)
            labels.append(is_fraud)
        
        # Train the model
        X = np.array(synthetic_data)
        y = np.array(labels)
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
        # Log model performance
        train_accuracy = self.model.score(X_scaled, y)
        self.is_trained = True
        logger.info(f"Inland Marine Logistic model trained with accuracy: {train_accuracy:.3f}")
    
    def _generate_synthetic_claim(self) -> Dict:
        """Generate realistic synthetic inland marine claim data"""
        goods_types = list(self.config["type_of_goods"]["options"].keys())
        transport_methods = list(self.config["transportation_method"]["options"].keys())
        frequencies = list(self.config["frequency_of_transit"]["options"].keys())
        packaging_qualities = list(self.config["packaging_quality"]["options"].keys())
        
        return {
            'type_of_goods': np.random.choice(goods_types),
            'claim_amount': np.random.lognormal(11, 1.5),  # Realistic claim amounts
            'packaging_quality': np.random.choice(packaging_qualities),
            'transportation_method': np.random.choice(transport_methods),
            'distance_covered': np.random.exponential(800) + 50,  # Distance distribution
            'frequency_of_transit': np.random.choice(frequencies),
            'claims_history': np.random.poisson(1.2)  # Previous claims
        }
    
    def _calculate_synthetic_fraud_probability(self, claim: Dict, features: np.ndarray) -> float:
        """Calculate fraud probability for synthetic data generation"""
        # Base probability
        fraud_prob = 0.1
        
        # High-risk goods increase probability
        if claim['type_of_goods'] in ['Art & Antiques', 'Pharmaceuticals']:
            fraud_prob += 0.25
        
        # Amount-based risk
        amount = float(claim.get('claim_amount', 0))
        if amount > 1000000:
            fraud_prob += 0.3
        elif amount < 10000:
            fraud_prob += 0.2
        
        # Poor packaging
        if claim['packaging_quality'] == 'Poor':
            fraud_prob += 0.2
        
        # High frequency + long distance combination
        if claim['frequency_of_transit'] == 'Daily' and float(claim.get('distance_covered', 0)) > 2000:
            fraud_prob += 0.25
        
        # High claims history
        if float(claim.get('claims_history', 0)) > 3:
            fraud_prob += 0.15
        
        return min(0.95, max(0.05, fraud_prob))
    
    def predict_probability(self, claim_data: Dict) -> Dict:
        """Get fraud probability using logistic regression"""
        if not self.is_trained:
            return {
                'fraud_probability': 0.5,
                'risk_level': 'Medium',
                'confidence': 'Low',
                'model_type': 'logistic_regression'
            }
        
        try:
            features = self._extract_features(claim_data)
            scaled_features = self.scaler.transform(features)
            fraud_prob = self.model.predict_proba(scaled_features)[0][1]
            
            # Determine risk level
            if fraud_prob > 0.7:
                risk_level = 'High'
            elif fraud_prob > 0.4:
                risk_level = 'Medium'
            else:
                risk_level = 'Low'
            
            # Calculate confidence based on distance from decision boundary
            confidence = 'High' if abs(fraud_prob - 0.5) > 0.3 else 'Medium'
            
            return {
                'fraud_probability': float(fraud_prob),
                'risk_level': risk_level,
                'confidence': confidence,
                'model_type': 'logistic_regression',
                'feature_importance': self._get_feature_importance()
            }
            
        except Exception as e:
            logger.error(f"Error in logistic regression prediction: {str(e)}")
            return {
                'fraud_probability': 0.5,
                'risk_level': 'Medium',
                'confidence': 'Low',
                'model_type': 'logistic_regression'
            }
    
    def _get_feature_importance(self) -> Dict:
        """Get feature importance from the logistic regression model"""
        if not self.is_trained:
            return {}
        
        feature_names = list(self.config.keys())
        coefficients = self.model.coef_[0]
        
        # Create importance dictionary
        importance = {}
        for i, factor in enumerate(feature_names):
            importance[factor] = float(abs(coefficients[i]))
        
        return importance

class InlandMarineAnomalyDetector:
    """Anomaly Detection model for identifying unusual inland marine risk factor patterns"""
    
    def __init__(self):
        self.model = IsolationForest(contamination='auto', random_state=42, n_estimators=100)
        self.scaler = StandardScaler()
        self.config = INLAND_MARINE_CONFIG
        self.is_trained = False
        self._train_model()
        logger.info("Inland Marine Anomaly Detector initialized and trained")
    
    def _extract_features(self, claim_data: Dict) -> np.ndarray:
        """Convert claim data to feature vector using existing 7 factors"""
        features = []
        
        # Use the same scoring logic as the rating engine
        for factor, config in self.config.items():
            factor_value = claim_data.get(factor)
            
            if factor == 'claim_amount':
                # Log-transform and normalize amount for anomaly detection
                amount = float(factor_value) if factor_value else 1
                log_amount = np.log10(max(amount, 1))
                # Scale log amount to 1-10 range similar to other factors
                normalized_amount = min(10, max(1, (log_amount - 2) * 2 + 1))
                features.append(normalized_amount)
            elif "options" in config:
                # Categorical factors - use the risk score as feature
                score = config["options"].get(factor_value, 5)
                features.append(score)
            elif "score_ranges" in config:
                # Range-based factors
                score = self._get_range_score(factor_value, config["score_ranges"])
                features.append(score)
            else:
                features.append(5)  # Default
        
        return np.array(features).reshape(1, -1)
    
    def _get_range_score(self, value, score_ranges):
        """Get risk score based on value ranges (same as rating engine)"""
        try:
            numeric_value = float(value) if value else 0
            for min_val, max_val, score in score_ranges:
                if min_val <= numeric_value <= max_val:
                    return score
            return 5  # Default score if no range matches
        except (ValueError, TypeError):
            return 5
    
    def _train_model(self):
        """Train the anomaly detection model on normal inland marine patterns"""
        np.random.seed(42)
        n_samples = 2000
        
        # Generate mostly normal claims data for anomaly detection training
        training_data = []
        
        for _ in range(n_samples):
            # Generate normal claim patterns (90% normal, 10% anomalous)
            if np.random.random() < 0.9:
                claim = self._generate_normal_claim()
            else:
                claim = self._generate_anomalous_claim()
            
            features = self._extract_features(claim).flatten()
            training_data.append(features)
        
        # Train the isolation forest
        X = np.array(training_data)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        
        self.is_trained = True
        logger.info("Anomaly detection model trained on inland marine patterns")
    
    def _generate_normal_claim(self) -> Dict:
        """Generate normal/typical inland marine claim patterns"""
        goods_types = list(self.config["type_of_goods"]["options"].keys())
        transport_methods = list(self.config["transportation_method"]["options"].keys())
        frequencies = list(self.config["frequency_of_transit"]["options"].keys())
        packaging_qualities = list(self.config["packaging_quality"]["options"].keys())
        
        # Normal patterns - typical combinations
        goods_type = np.random.choice(goods_types)
        
        # Amount should be reasonable for goods type
        if goods_type in ['Electronics', 'Machinery']:
            amount = np.random.lognormal(10.5, 0.8)  # $30k-$300k range
        elif goods_type in ['Art & Antiques', 'Pharmaceuticals']:
            amount = np.random.lognormal(11.5, 0.8)  # $100k-$1M range
        else:
            amount = np.random.lognormal(9.5, 0.8)   # $10k-$100k range
        
        return {
            'type_of_goods': goods_type,
            'claim_amount': amount,
            'packaging_quality': np.random.choice(packaging_qualities, p=[0.3, 0.4, 0.25, 0.05]),  # Mostly good packaging
            'transportation_method': np.random.choice(transport_methods),
            'distance_covered': np.random.exponential(600) + 50,  # Typical distances
            'frequency_of_transit': np.random.choice(frequencies, p=[0.05, 0.15, 0.3, 0.25, 0.2, 0.05]),  # Mostly moderate frequency
            'claims_history': np.random.poisson(0.8)  # Low claims history
        }
    
    def _generate_anomalous_claim(self) -> Dict:
        """Generate anomalous/unusual claim patterns for training"""
        goods_types = list(self.config["type_of_goods"]["options"].keys())
        transport_methods = list(self.config["transportation_method"]["options"].keys())
        frequencies = list(self.config["frequency_of_transit"]["options"].keys())
        packaging_qualities = list(self.config["packaging_quality"]["options"].keys())
        
        # Create unusual combinations
        anomaly_type = np.random.choice(['amount_mismatch', 'packaging_mismatch', 'frequency_distance', 'high_claims'])
        
        if anomaly_type == 'amount_mismatch':
            # Amount doesn't match goods type
            goods_type = np.random.choice(['Art & Antiques', 'Pharmaceuticals'])
            amount = np.random.uniform(1000, 5000)  # Suspiciously low for high-value goods
        elif anomaly_type == 'packaging_mismatch':
            # High-value goods with poor packaging
            goods_type = np.random.choice(['Electronics', 'Art & Antiques', 'Pharmaceuticals'])
            amount = np.random.lognormal(11.8, 0.5)
            return {
                'type_of_goods': goods_type,
                'claim_amount': amount,
                'packaging_quality': 'Poor',  # Unusual for high-value goods
                'transportation_method': np.random.choice(transport_methods),
                'distance_covered': np.random.exponential(800) + 100,
                'frequency_of_transit': np.random.choice(frequencies),
                'claims_history': np.random.poisson(1.0)
            }
        elif anomaly_type == 'frequency_distance':
            # Daily frequency with very long distances
            return {
                'type_of_goods': np.random.choice(goods_types),
                'claim_amount': np.random.lognormal(10.5, 1.0),
                'packaging_quality': np.random.choice(packaging_qualities),
                'transportation_method': np.random.choice(transport_methods),
                'distance_covered': np.random.uniform(2500, 5000),  # Very long distance
                'frequency_of_transit': 'Daily',  # Daily frequency unusual for long distance
                'claims_history': np.random.poisson(1.0)
            }
        else:  # high_claims
            # Unusually high claims history
            return {
                'type_of_goods': np.random.choice(goods_types),
                'claim_amount': np.random.lognormal(10.8, 1.0),
                'packaging_quality': np.random.choice(packaging_qualities),
                'transportation_method': np.random.choice(transport_methods),
                'distance_covered': np.random.exponential(800) + 100,
                'frequency_of_transit': np.random.choice(frequencies),
                'claims_history': np.random.uniform(5, 10)  # Very high claims history
            }
        
        # Default case for amount_mismatch
        return {
            'type_of_goods': goods_type if 'goods_type' in locals() else np.random.choice(goods_types),
            'claim_amount': amount if 'amount' in locals() else np.random.lognormal(10.0, 1.0),
            'packaging_quality': np.random.choice(packaging_qualities),
            'transportation_method': np.random.choice(transport_methods),
            'distance_covered': np.random.exponential(800) + 100,
            'frequency_of_transit': np.random.choice(frequencies),
            'claims_history': np.random.poisson(1.0)
        }
    
    def detect_anomaly(self, claim_data: Dict) -> Dict:
        """Detect if claim has unusual risk factor patterns"""
        if not self.is_trained:
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'risk_explanation': 'Anomaly detection not available',
                'model_type': 'anomaly_detection'
            }
        
        try:
            features = self._extract_features(claim_data)
            scaled_features = self.scaler.transform(features)
            
            # Get anomaly prediction (-1 for anomaly, 1 for normal)
            anomaly_prediction = self.model.predict(scaled_features)[0]
            is_anomaly = anomaly_prediction == -1
            
            # Get anomaly score (more negative = more anomalous)
            anomaly_score = self.model.decision_function(scaled_features)[0]
            
            # Generate explanation if anomalous
            risk_explanation = self._explain_anomaly(claim_data) if is_anomaly else "Normal risk pattern detected"
            
            return {
                'is_anomaly': bool(is_anomaly),
                'anomaly_score': float(anomaly_score),
                'risk_explanation': risk_explanation,
                'model_type': 'anomaly_detection',
                'confidence': 'High' if abs(anomaly_score) > 0.1 else 'Medium'
            }
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {str(e)}")
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'risk_explanation': 'Error in anomaly detection',
                'model_type': 'anomaly_detection'
            }
    
    def _explain_anomaly(self, claim_data: Dict) -> str:
        """Explain why the claim is flagged as anomalous with detailed analysis"""
        explanations = []
        
        goods_type = claim_data.get('type_of_goods')
        packaging = claim_data.get('packaging_quality')
        frequency = claim_data.get('frequency_of_transit')
        transportation = claim_data.get('transportation_method')
        distance = float(claim_data.get('distance_covered', 0))
        claims_history = float(claim_data.get('claims_history', 0))
        actual_amount = float(claim_data.get('amount', 0))
        
        # Amount-related anomalies (more comprehensive)
        if goods_type == 'Art & Antiques' and actual_amount < 50000:
            explanations.append(f"Claim amount ${actual_amount:,.0f} unusually low for {goods_type} (typical min: $50K)")
        elif goods_type == 'Pharmaceuticals' and actual_amount < 25000:
            explanations.append(f"Claim amount ${actual_amount:,.0f} unusually low for {goods_type} (typical min: $25K)")
        elif goods_type == 'Electronics' and actual_amount < 10000:
            explanations.append(f"Claim amount ${actual_amount:,.0f} unusually low for {goods_type} (typical min: $10K)")
        elif goods_type == 'Machinery' and actual_amount < 50000:
            explanations.append(f"Claim amount ${actual_amount:,.0f} unusually low for {goods_type} (typical min: $50K)")
        elif actual_amount > 5000000:
            explanations.append(f"Extremely high claim amount (${actual_amount:,.0f})")
        
        # Packaging quality anomalies
        if goods_type in ['Art & Antiques', 'Pharmaceuticals', 'Electronics'] and packaging == 'Poor':
            explanations.append(f"Poor packaging quality highly unusual for {goods_type}")
        elif goods_type in ['Raw Materials', 'Construction Materials'] and packaging == 'Excellent':
            explanations.append(f"Excellent packaging unusual for {goods_type} (typically Good or Fair)")
        
        # Transportation method anomalies  
        if goods_type == 'Art & Antiques' and transportation == 'Truck' and actual_amount > 1000000:
            explanations.append(f"High-value {goods_type} (${actual_amount:,.0f}) typically use specialized transport, not truck")
        elif goods_type == 'Food Products' and transportation == 'Air' and distance < 500:
            explanations.append(f"Air transport for {goods_type} unusual for short distances ({distance} miles)")
        
        # Distance and frequency anomalies
        if frequency == 'Daily' and distance > 2000:
            explanations.append(f"Daily shipping frequency unusual for long distances ({distance:,.0f} miles)")
        elif frequency == 'Annual' and distance < 100:
            explanations.append(f"Annual frequency unusual for short distances ({distance} miles)")
        elif frequency == 'Weekly' and goods_type in ['Art & Antiques', 'Pharmaceuticals']:
            explanations.append(f"Weekly frequency unusual for {goods_type} (typically less frequent)")
        
        # Claims history anomalies
        if claims_history > 5:
            explanations.append(f"Very high claims history ({int(claims_history)} previous claims)")
        elif claims_history > 3 and goods_type in ['Art & Antiques', 'Electronics']:
            explanations.append(f"High claims history ({int(claims_history)} claims) unusual for {goods_type}")
        
        # Multi-factor combination anomalies
        if distance > 2500 and packaging == 'Poor':
            explanations.append(f"Long distance ({distance:,.0f} miles) combined with poor packaging increases risk significantly")
        
        if actual_amount > 500000 and claims_history > 2:
            explanations.append(f"High-value claim (${actual_amount:,.0f}) with multiple previous claims ({int(claims_history)})")
        
        # If no specific explanations found, provide generic but informative message
        if not explanations:
            explanations.append(f"Risk factor combination (${actual_amount:,.0f} {goods_type}, {packaging} packaging, {frequency} frequency, {distance:,.0f} miles) deviates from typical patterns")
        
        return "; ".join(explanations)

class EnhancedInlandMarineEngine:
    """Enhanced Inland Marine Engine that combines rule-based, logistic regression, and anomaly detection"""
    
    def __init__(self):
        self.rule_engine = InlandMarineRatingEngine()
        self.logistic_model = InlandMarineLogisticModel()
        self.anomaly_detector = InlandMarineAnomalyDetector()
        
        # Ensemble weights for combining predictions
        self.ensemble_weights = {
            'rule_based': 0.5,      # Rule-based (interpretable and reliable)
            'logistic': 0.3,        # ML probability (pattern recognition)
            'anomaly': 0.2          # Anomaly detection (edge case detection)
        }
        
        logger.info("Enhanced Inland Marine Engine initialized with multi-model ensemble")
    
    def comprehensive_assessment(self, claim_data: Dict) -> Dict:
        """Comprehensive multi-model risk assessment"""
        try:
            # 1. Rule-based assessment (existing enhanced version)
            rule_result = self.rule_engine.calculate_risk_score(claim_data)
            
            # 2. Logistic regression probability
            logistic_result = self.logistic_model.predict_probability(claim_data)
            
            # 3. Anomaly detection
            anomaly_result = self.anomaly_detector.detect_anomaly(claim_data)
            
            # 4. Ensemble decision combining all three models
            ensemble_result = self._combine_predictions(rule_result, logistic_result, anomaly_result, claim_data)
            
            # 5. Generate comprehensive explanation
            comprehensive_explanation = self._generate_comprehensive_explanation(
                rule_result, logistic_result, anomaly_result, ensemble_result, claim_data
            )
            
            # 6. Combine all results into final assessment
            final_assessment = {
                # Primary results (ensemble)
                'lob': 'inland_marine',
                'total_score': ensemble_result['ensemble_score'],
                'premium_category': ensemble_result['ensemble_category'],
                'fraud_probability': ensemble_result['ensemble_fraud_probability'],
                'is_high_risk': ensemble_result['is_high_risk'],
                'confidence': ensemble_result['ensemble_confidence'],
                'risk_reasons': comprehensive_explanation,
                
                # Enhanced details
                'factor_breakdown': rule_result['factor_breakdown'],
                'amount_validation': self._extract_amount_validation(rule_result['factor_breakdown']),
                'ensemble_summary': ensemble_result['ensemble_summary'],
                
                # Individual model results for transparency
                'model_breakdown': {
                    'rule_based': {
                        'score': rule_result['total_score'],
                        'category': rule_result['premium_category'],
                        'fraud_probability': rule_result['fraud_probability'],
                        'confidence': rule_result['confidence']
                    },
                    'logistic_regression': {
                        'fraud_probability': logistic_result['fraud_probability'],
                        'risk_level': logistic_result['risk_level'],
                        'confidence': logistic_result['confidence'],
                        'feature_importance': logistic_result.get('feature_importance', {})
                    },
                    'anomaly_detection': {
                        'is_anomaly': anomaly_result['is_anomaly'],
                        'anomaly_score': anomaly_result['anomaly_score'],
                        'explanation': anomaly_result['risk_explanation'],
                        'confidence': anomaly_result['confidence']
                    }
                },
                
                # Enhanced metadata
                'assessment_type': 'enhanced_multi_model',
                'models_used': ['rule_based', 'logistic_regression', 'anomaly_detection'],
                'ensemble_weights': self.ensemble_weights
            }
            
            logger.info(f"Enhanced inland marine assessment: {ensemble_result['ensemble_score']:.2f} ({ensemble_result['ensemble_category']})")
            return final_assessment
            
        except Exception as e:
            logger.error(f"Error in enhanced inland marine assessment: {str(e)}")
            # Fallback to rule-based only
            return self.rule_engine.calculate_risk_score(claim_data)
    
    def _combine_predictions(self, rule_result: Dict, logistic_result: Dict, anomaly_result: Dict, claim_data: Dict) -> Dict:
        """Intelligent ensemble of all three models"""
        
        # Extract individual predictions
        rule_fraud_prob = rule_result['fraud_probability']
        logistic_fraud_prob = logistic_result['fraud_probability']
        anomaly_boost = 1.0 if anomaly_result['is_anomaly'] else 0.0
        
        # Calculate weighted ensemble fraud probability
        ensemble_fraud_prob = (
            rule_fraud_prob * self.ensemble_weights['rule_based'] +
            logistic_fraud_prob * self.ensemble_weights['logistic'] +
            anomaly_boost * self.ensemble_weights['anomaly']
        )
        
        # Ensemble scoring (primary from rule-based, adjusted by other models)
        base_score = rule_result['total_score']
        
        # Logistic regression adjustment
        if logistic_fraud_prob > 0.8:
            score_adjustment = 0.5  # Boost score if ML model is very confident
        elif logistic_fraud_prob < 0.2:
            score_adjustment = -0.3  # Reduce score if ML model indicates low risk
        else:
            score_adjustment = 0.0
        
        # Anomaly detection adjustment
        if anomaly_result['is_anomaly']:
            anomaly_adjustment = 0.7  # Significant boost for anomalies
        else:
            anomaly_adjustment = 0.0
        
        # Calculate final ensemble score
        ensemble_score = min(10.0, max(0.0, base_score + score_adjustment + anomaly_adjustment))
        
        # Determine ensemble category
        if ensemble_score >= 7.1:
            ensemble_category = 'High'
        elif ensemble_score >= 4.1:
            ensemble_category = 'Medium'
        else:
            ensemble_category = 'Low'
        
        # Enhanced risk determination
        is_high_risk = (
            ensemble_fraud_prob > 0.7 or 
            ensemble_score >= 7.1 or 
            anomaly_result['is_anomaly']
        )
        
        # Calculate ensemble confidence
        confidence_scores = []
        if rule_result['confidence'] == 'HIGH':
            confidence_scores.append(3)
        elif rule_result['confidence'] == 'MEDIUM':
            confidence_scores.append(2)
        else:
            confidence_scores.append(1)
            
        if logistic_result['confidence'] == 'High':
            confidence_scores.append(3)
        elif logistic_result['confidence'] == 'Medium':
            confidence_scores.append(2)
        else:
            confidence_scores.append(1)
            
        if anomaly_result['confidence'] == 'High':
            confidence_scores.append(3)
        elif anomaly_result['confidence'] == 'Medium':
            confidence_scores.append(2)
        else:
            confidence_scores.append(1)
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores)
        if avg_confidence >= 2.5:
            ensemble_confidence = 'HIGH'
        elif avg_confidence >= 1.5:
            ensemble_confidence = 'MEDIUM'
        else:
            ensemble_confidence = 'LOW'
        
        return {
            'ensemble_score': round(ensemble_score, 2),
            'ensemble_category': ensemble_category,
            'ensemble_fraud_probability': round(ensemble_fraud_prob, 3),
            'is_high_risk': is_high_risk,
            'ensemble_confidence': ensemble_confidence,
            'ensemble_summary': f"Enhanced Assessment: {ensemble_score:.1f}/10 - {ensemble_category} Risk (Multi-Model)"
        }
    
    def _generate_comprehensive_explanation(self, rule_result: Dict, logistic_result: Dict, 
                                          anomaly_result: Dict, ensemble_result: Dict, claim_data: Dict) -> List[str]:
        """Generate comprehensive risk explanation combining all models"""
        explanations = []
        
        # Start with rule-based explanations
        explanations.extend(rule_result.get('risk_reasons', []))
        
        # Add amount validation explanations if present
        amount_validation = self._extract_amount_validation(rule_result.get('factor_breakdown', {}))
        if amount_validation and amount_validation.get('validation_explanation'):
            explanations.append(f"Amount validation: {amount_validation['validation_explanation']}")
        
        # Add logistic regression insights
        if logistic_result['fraud_probability'] > 0.8:
            explanations.append(f"ML model indicates very high fraud risk ({logistic_result['fraud_probability']:.1%} probability)")
        elif logistic_result['fraud_probability'] < 0.2:
            explanations.append(f"ML model indicates low fraud risk ({logistic_result['fraud_probability']:.1%} probability)")
        
        # Add anomaly detection insights
        if anomaly_result['is_anomaly']:
            explanations.append(f"Anomaly detected: {anomaly_result['risk_explanation']}")
        
        # Add ensemble-specific insights
        if ensemble_result['ensemble_fraud_probability'] > rule_result['fraud_probability'] + 0.2:
            explanations.append("Ensemble models indicate higher risk than individual factors suggest")
        
        # Ensure we have at least one explanation
        if not explanations:
            explanations.append("Standard risk assessment completed across all models")
        
        return explanations
    
    def _extract_amount_validation(self, factor_breakdown: Dict) -> Dict:
        """Extract amount validation details from factor breakdown"""
        claim_amount_data = factor_breakdown.get('claim_amount', {})
        return {
            'validation_flag': claim_amount_data.get('validation_flag'),
            'validation_explanation': claim_amount_data.get('validation_explanation'),
            'validation_modifier': claim_amount_data.get('validation_modifier', 0)
        }

class GeneralLiabilityRatingEngine:
    def __init__(self):
        self.config = GENERAL_LIABILITY_CONFIG
        self.categories = PREMIUM_CATEGORIES
        logger.info("General Liability Rating Engine initialized")
    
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
        """Calculate comprehensive general liability risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                used_default = False
                
                if "options" in config:
                    # Categorical factors
                    if factor_value in config["options"]:
                        risk_score = config["options"][factor_value]
                    else:
                        risk_score = 5  # Default
                        used_default = True
                        logger.warning(f"General Liability: Unknown {factor} value '{factor_value}', using default score 5. Valid options: {list(config['options'].keys())}")
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                else:
                    risk_score = 5  # Default
                    used_default = True
                
                weighted_score = weight * risk_score
                total_score += weighted_score
                
                factor_scores[factor] = {
                    "value": factor_value,
                    "risk_score": risk_score,
                    "weight": weight,
                    "weighted_score": round(weighted_score, 3),
                    "used_default": used_default
                }
            
            # Determine category and fraud indication
            total_score = round(total_score, 2)
            category = self._get_premium_category(total_score)
            is_high_risk = total_score >= 7.0
            fraud_probability = min(total_score / 10.0, 1.0)
            
            # Generate risk explanation
            risk_reasons = self._generate_risk_reasons(claim_data, factor_scores)
            
            # Determine fraud category based on risk score and fraud probability
            if is_high_risk or fraud_probability >= 0.70:
                fraud_category = "FRAUDULENT"
            elif fraud_probability >= 0.40:
                fraud_category = "SUSPICIOUS"
            else:
                fraud_category = "LEGITIMATE"
            
            result = {
                "lob": "general_liability",
                "total_score": total_score,
                "premium_category": category,
                "category": fraud_category,  # Add fraud category
                "factor_breakdown": factor_scores,
                "is_high_risk": is_high_risk,
                "fraud_probability": fraud_probability,
                "confidence": "HIGH" if abs(fraud_probability - 0.5) > 0.3 else "MEDIUM",
                "risk_reasons": risk_reasons,
                "rating_summary": f"General Liability Rating: {total_score}/10 - {category} Risk"
            }
            
            # Log any defaults used for visibility
            defaults_used = [f for f, data in factor_scores.items() if data.get("used_default", False)]
            if defaults_used:
                logger.info(f"General Liability claim used defaults for factors: {defaults_used}")
            
            logger.info(f"General liability claim scored: {total_score} ({category})")
            return result
            
        except Exception as e:
            logger.error(f"Error in general liability rating: {str(e)}")
            return {
                "lob": "general_liability",
                "total_score": 5.0,
                "premium_category": "Medium",
                "factor_breakdown": {},
                "is_high_risk": False,
                "fraud_probability": 0.5,
                "confidence": "LOW",
                "risk_reasons": ["Unable to process risk factors"],
                "rating_summary": "General Liability Rating: 5.0/10 - Medium Risk"
            }
    
    def _generate_risk_reasons(self, claim_data: Dict, factor_scores: Dict) -> List[str]:
        """Generate human-readable risk assessment reasons"""
        reasons = []
        
        for factor, scores in factor_scores.items():
            risk_score = scores["risk_score"]
            value = scores["value"]
            
            if factor == "business_type":
                if risk_score >= 8:
                    reasons.append(f"High-risk business type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk business type: {value}")
                    
            elif factor == "premises_condition":
                if risk_score >= 8:
                    reasons.append(f"Poor premises condition increases liability risk")
                elif risk_score <= 3:
                    reasons.append(f"Excellent premises condition")
                    
            elif factor == "customer_traffic":
                if risk_score >= 8:
                    reasons.append(f"High customer traffic increases exposure")
                elif risk_score <= 4:
                    reasons.append(f"Low customer traffic reduces risk")
                    
            elif factor == "safety_measures":
                if risk_score >= 8:
                    reasons.append(f"Inadequate safety measures")
                elif risk_score <= 3:
                    reasons.append(f"Comprehensive safety measures in place")
                    
            elif factor == "claims_history":
                if risk_score >= 8:
                    reasons.append(f"High claims history indicates elevated risk")
                elif risk_score <= 3:
                    reasons.append(f"Clean claims history")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

class CommercialPropertyRatingEngine:
    def __init__(self):
        self.config = COMMERCIAL_PROPERTY_CONFIG
        self.categories = PREMIUM_CATEGORIES
        logger.info("Commercial Property Rating Engine initialized")
    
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
        """Calculate comprehensive commercial property risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                used_default = False
                
                if "options" in config:
                    # Categorical factors
                    if factor_value in config["options"]:
                        risk_score = config["options"][factor_value]
                    else:
                        risk_score = 5  # Default
                        used_default = True
                        logger.warning(f"Commercial Property: Unknown {factor} value '{factor_value}', using default score 5. Valid options: {list(config['options'].keys())}")
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                else:
                    risk_score = 5  # Default
                    used_default = True
                
                weighted_score = weight * risk_score
                total_score += weighted_score
                
                factor_scores[factor] = {
                    "value": factor_value,
                    "risk_score": risk_score,
                    "weight": weight,
                    "weighted_score": round(weighted_score, 3),
                    "used_default": used_default
                }
            
            # Determine category and fraud indication
            total_score = round(total_score, 2)
            category = self._get_premium_category(total_score)
            is_high_risk = total_score >= 7.0
            fraud_probability = min(total_score / 10.0, 1.0)
            
            # Generate risk explanation
            risk_reasons = self._generate_risk_reasons(claim_data, factor_scores)
            
            # Determine fraud category based on risk score and fraud probability
            if is_high_risk or fraud_probability >= 0.70:
                fraud_category = "FRAUDULENT"
            elif fraud_probability >= 0.40:
                fraud_category = "SUSPICIOUS"
            else:
                fraud_category = "LEGITIMATE"
            
            result = {
                "lob": "commercial_property",
                "total_score": total_score,
                "premium_category": category,
                "category": fraud_category,  # Add fraud category
                "factor_breakdown": factor_scores,
                "is_high_risk": is_high_risk,
                "fraud_probability": fraud_probability,
                "confidence": "HIGH" if abs(fraud_probability - 0.5) > 0.3 else "MEDIUM",
                "risk_reasons": risk_reasons,
                "rating_summary": f"Commercial Property Rating: {total_score}/10 - {category} Risk"
            }
            
            # Log any defaults used for visibility
            defaults_used = [f for f, data in factor_scores.items() if data.get("used_default", False)]
            if defaults_used:
                logger.info(f"Commercial Property claim used defaults for factors: {defaults_used}")
            
            logger.info(f"Commercial property claim scored: {total_score} ({category})")
            return result
            
        except Exception as e:
            logger.error(f"Error in commercial property rating: {str(e)}")
            return {
                "lob": "commercial_property",
                "total_score": 5.0,
                "premium_category": "Medium",
                "factor_breakdown": {},
                "is_high_risk": False,
                "fraud_probability": 0.5,
                "confidence": "LOW",
                "risk_reasons": ["Unable to process risk factors"],
                "rating_summary": "Commercial Property Rating: 5.0/10 - Medium Risk"
            }
    
    def _generate_risk_reasons(self, claim_data: Dict, factor_scores: Dict) -> List[str]:
        """Generate human-readable risk assessment reasons"""
        reasons = []
        
        for factor, scores in factor_scores.items():
            risk_score = scores["risk_score"]
            value = scores["value"]
            
            if factor == "construction_type":
                if risk_score >= 7:
                    reasons.append(f"High-risk construction type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Fire-resistant construction type: {value}")
                    
            elif factor == "protection_level":
                if risk_score >= 8:
                    reasons.append(f"Inadequate fire/security protection")
                elif risk_score <= 3:
                    reasons.append(f"Excellent protection systems")
                    
            elif factor == "exposure_level":
                if risk_score >= 8:
                    reasons.append(f"High exposure to external risks")
                elif risk_score <= 4:
                    reasons.append(f"Low exposure environment")
                    
            elif factor == "location_risk":
                if risk_score >= 8:
                    reasons.append(f"High-risk location")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk location")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

class CommercialPackageRatingEngine:
    def __init__(self):
        self.config = COMMERCIAL_PACKAGE_CONFIG
        self.categories = PREMIUM_CATEGORIES
        logger.info("Commercial Package Rating Engine initialized")
    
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
        """Calculate comprehensive commercial package risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                used_default = False
                
                if "options" in config:
                    # Categorical factors
                    if factor_value in config["options"]:
                        risk_score = config["options"][factor_value]
                    else:
                        risk_score = 5  # Default
                        used_default = True
                        logger.warning(f"Commercial Property: Unknown {factor} value '{factor_value}', using default score 5. Valid options: {list(config['options'].keys())}")
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                else:
                    risk_score = 5  # Default
                    used_default = True
                
                weighted_score = weight * risk_score
                total_score += weighted_score
                
                factor_scores[factor] = {
                    "value": factor_value,
                    "risk_score": risk_score,
                    "weight": weight,
                    "weighted_score": round(weighted_score, 3),
                    "used_default": used_default
                }
            
            # Determine category and fraud indication
            total_score = round(total_score, 2)
            category = self._get_premium_category(total_score)
            is_high_risk = total_score >= 7.0
            fraud_probability = min(total_score / 10.0, 1.0)
            
            # Generate risk explanation
            risk_reasons = self._generate_risk_reasons(claim_data, factor_scores)
            
            # Determine fraud category based on risk score and fraud probability
            if is_high_risk or fraud_probability >= 0.70:
                fraud_category = "FRAUDULENT"
            elif fraud_probability >= 0.40:
                fraud_category = "SUSPICIOUS"
            else:
                fraud_category = "LEGITIMATE"
            
            result = {
                "lob": "commercial_package",
                "total_score": total_score,
                "premium_category": category,
                "category": fraud_category,  # Add fraud category
                "factor_breakdown": factor_scores,
                "is_high_risk": is_high_risk,
                "fraud_probability": fraud_probability,
                "confidence": "HIGH" if abs(fraud_probability - 0.5) > 0.3 else "MEDIUM",
                "risk_reasons": risk_reasons,
                "rating_summary": f"Commercial Package Rating: {total_score}/10 - {category} Risk"
            }
            
            # Log any defaults used for visibility
            defaults_used = [f for f, data in factor_scores.items() if data.get("used_default", False)]
            if defaults_used:
                logger.info(f"Commercial Package claim used defaults for factors: {defaults_used}")
            
            logger.info(f"Commercial package claim scored: {total_score} ({category})")
            return result
            
        except Exception as e:
            logger.error(f"Error in commercial package rating: {str(e)}")
            return {
                "lob": "commercial_package",
                "total_score": 5.0,
                "premium_category": "Medium",
                "factor_breakdown": {},
                "is_high_risk": False,
                "fraud_probability": 0.5,
                "confidence": "LOW",
                "risk_reasons": ["Unable to process risk factors"],
                "rating_summary": "Commercial Package Rating: 5.0/10 - Medium Risk"
            }
    
    def _generate_risk_reasons(self, claim_data: Dict, factor_scores: Dict) -> List[str]:
        """Generate human-readable risk assessment reasons"""
        reasons = []
        
        for factor, scores in factor_scores.items():
            risk_score = scores["risk_score"]
            value = scores["value"]
            
            if factor == "building_construction":
                if risk_score >= 7:
                    reasons.append(f"High-risk construction type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Fire-resistant construction: {value}")
                    
            elif factor == "fire_protection":
                if risk_score >= 8:
                    reasons.append(f"Inadequate fire protection")
                elif risk_score <= 3:
                    reasons.append(f"Excellent fire protection systems")
                    
            elif factor == "security_measures":
                if risk_score >= 8:
                    reasons.append(f"Inadequate security measures")
                elif risk_score <= 3:
                    reasons.append(f"Comprehensive security systems")
                    
            elif factor == "local_crime_rate":
                if risk_score >= 8:
                    reasons.append(f"High local crime rate")
                elif risk_score <= 4:
                    reasons.append(f"Low local crime rate")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

class AutoRatingEngine:
    def __init__(self):
        self.config = AUTO_CONFIG
        self.categories = PREMIUM_CATEGORIES
        logger.info("Auto Rating Engine initialized")
    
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
        """Calculate comprehensive auto insurance risk score"""
        try:
            total_score = 0
            factor_scores = {}
            
            # Process each risk factor
            for factor, config in self.config.items():
                factor_value = claim_data.get(factor)
                weight = config["weight"]
                used_default = False
                
                if "options" in config:
                    # Categorical factors
                    if factor_value in config["options"]:
                        risk_score = config["options"][factor_value]
                    else:
                        risk_score = 5  # Default
                        used_default = True
                        logger.warning(f"Auto: Unknown {factor} value '{factor_value}', using default score 5. Valid options: {list(config['options'].keys())}")
                elif "score_ranges" in config:
                    # Range-based factors
                    risk_score = self._get_range_score(factor_value, config["score_ranges"])
                else:
                    risk_score = 5  # Default
                    used_default = True
                
                weighted_score = weight * risk_score
                total_score += weighted_score
                
                factor_scores[factor] = {
                    "value": factor_value,
                    "risk_score": risk_score,
                    "weight": weight,
                    "weighted_score": weighted_score,
                    "used_default": used_default
                }
            
            # Determine premium category
            premium_category = self._get_premium_category(total_score)
            
            # Calculate fraud probability based on risk factors
            fraud_probability = min(0.95, max(0.05, (total_score - 2) / 8))  # Normalize to 0.05-0.95 range
            
            # Determine if high risk
            is_high_risk = total_score >= 7.0 or fraud_probability >= 0.7
            
            # Generate risk explanations
            risk_reasons = self._generate_risk_explanations(factor_scores)
            
            # Create rating summary
            rating_summary = f"Auto insurance risk score: {total_score:.2f}/10 ({premium_category} Risk). " + \
                           f"Primary risk factors: {', '.join(risk_reasons[:3])}"
            
            return {
                'total_score': round(total_score, 2),
                'premium_category': premium_category,
                'factor_breakdown': factor_scores,
                'is_high_risk': is_high_risk,
                'fraud_probability': round(fraud_probability, 3),
                'confidence': 0.85,  # Standard confidence for rule-based system
                'risk_reasons': risk_reasons,
                'rating_summary': rating_summary,
                'category': 'FRAUDULENT' if is_high_risk or fraud_probability >= 0.70 else 'SUSPICIOUS' if fraud_probability >= 0.40 else 'LEGITIMATE'
            }
            
        except Exception as e:
            logger.error(f"Error calculating auto risk score: {str(e)}")
            return {
                'total_score': 5.0,
                'premium_category': 'Medium',
                'factor_breakdown': {},
                'is_high_risk': False,
                'fraud_probability': 0.5,
                'confidence': 0.1,
                'risk_reasons': ['Error in risk calculation'],
                'rating_summary': 'Unable to calculate accurate risk score due to data issues',
                'category': 'UNKNOWN'
            }
    
    def _generate_risk_explanations(self, factor_scores: Dict) -> List[str]:
        """Generate human-readable explanations for risk factors"""
        reasons = []
        
        for factor, scores in factor_scores.items():
            risk_score = scores["risk_score"]
            value = scores["value"]
            
            if factor == "driver_age":
                if risk_score >= 8:
                    reasons.append(f"High-risk age group: {value} years old")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk mature driver: {value} years old")
                    
            elif factor == "driving_experience":
                if risk_score >= 8:
                    reasons.append(f"Limited driving experience: {value} years")
                elif risk_score <= 4:
                    reasons.append(f"Experienced driver: {value} years")
                    
            elif factor == "vehicle_age":
                if risk_score >= 7:
                    reasons.append(f"High-risk vehicle age: {value} years old")
                elif risk_score <= 4:
                    reasons.append(f"Optimal vehicle age: {value} years old")
                    
            elif factor == "vehicle_type":
                if risk_score >= 8:
                    reasons.append(f"High-risk vehicle type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk vehicle type: {value}")
                    
            elif factor == "usage_type":
                if risk_score >= 7:
                    reasons.append(f"High-risk usage: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk usage: {value}")
                    
            elif factor == "location_risk":
                if risk_score >= 8:
                    reasons.append(f"High-risk location: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk location: {value}")
                    
            elif factor == "accident_history":
                if risk_score >= 8:
                    reasons.append(f"Poor accident history: {value} accidents")
                elif risk_score <= 3:
                    reasons.append(f"Clean accident record: {value} accidents")
                    
            elif factor == "claim_history":
                if risk_score >= 8:
                    reasons.append(f"Poor claims history: {value} previous claims")
                elif risk_score <= 3:
                    reasons.append(f"Excellent claims history: {value} claims")
                    
            elif factor == "coverage_type":
                if risk_score >= 6:
                    reasons.append(f"Higher risk coverage: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Lower risk coverage: {value}")
                    
            elif factor == "mileage":
                if risk_score >= 7:
                    reasons.append(f"High annual mileage: {value} miles")
                elif risk_score <= 4:
                    reasons.append(f"Low annual mileage: {value} miles")
                    
            elif factor == "driver_behavior":
                if risk_score >= 8:
                    reasons.append(f"Poor driver behavior: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Good driver behavior: {value}")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

# Initialize the models
fraud_model = FraudDetectionModel()
inland_marine_engine = EnhancedInlandMarineEngine()
general_liability_engine = GeneralLiabilityRatingEngine()
commercial_property_engine = CommercialPropertyRatingEngine()
commercial_package_engine = CommercialPackageRatingEngine()
auto_engine = AutoRatingEngine()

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
        claims_data = data_store.get_all_claims()
        # Convert dictionaries to objects for template attribute access
        claims = [Claim(claim_dict) for claim_dict in claims_data]
        response = make_response(render_template('claims_management.html', claims=claims))
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        logger.error(f"Error loading claims management: {str(e)}")
        response = make_response(render_template('claims_management.html', claims=[]))
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response

@app.route('/analytics')
def analytics():
    """Analytics dashboard with real-time data from claims"""
    try:
        analytics_data = data_store.get_analytics_data()
        response = make_response(render_template('analytics.html', analytics=analytics_data))
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        logger.error(f"Error loading analytics: {str(e)}")
        # Return safe defaults on error
        default_analytics = {
            'summary_metrics': {
                'average_risk_score': 0.0,
                'fraud_detection_rate': 0.0,
                'high_risk_rate': 0.0,
                'processing_time': 0.8
            },
            'claim_type_distribution': {},
            'risk_score_distribution': {'low': 0, 'medium': 0, 'high': 0},
            'monthly_trends': [],
            'total_claims': 0,
            'fraud_claims': 0,
            'legitimate_claims': 0
        }
        return render_template('analytics.html', analytics=default_analytics)

@app.route('/api/score-claim/<lob_type>', methods=['POST'])
def score_claim_lob(lob_type):
    """Score a claim for specific Line of Business"""
    try:
        if not request.json:
            return jsonify({'error': 'No data provided'}), 400
        
        claim_data = request.json
        
        # Validate required fields based on LOB type
        if lob_type == 'inland_marine':
            # All inland marine risk factors are mandatory for accurate assessment
            required_fields = [
                'claimant', 
                'amount',
                'type_of_goods',
                'transportation_method',
                'distance_covered',
                'frequency_of_transit',
                'packaging_quality',
                'claims_history'
            ]
        else:
            # Default required fields for other LOBs
            required_fields = ['claimant', 'amount']
        
        # Check all required fields
        for field in required_fields:
            if field not in claim_data or claim_data[field] == '' or claim_data[field] is None:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        if lob_type == 'inland_marine':
            # Use enhanced inland marine multi-model assessment
            enhanced_result = inland_marine_engine.comprehensive_assessment(claim_data)
            
            # Add LOB info and prepare claim data for storage
            claim_data['lob'] = 'inland_marine'
            claim_data['type'] = data_store.get_claim_type_for_lob('inland_marine')
            claim_data['rating_score'] = enhanced_result['total_score']
            claim_data['risk_score'] = int((enhanced_result['total_score'] / 10.0) * 100)  # Convert 0-10 scale to 0-100 percentage for consistent display
            claim_data['premium_category'] = enhanced_result['premium_category']
            claim_data['factor_breakdown'] = enhanced_result['factor_breakdown']
            claim_data['is_fraud'] = enhanced_result['is_high_risk']
            claim_data['fraud_probability'] = enhanced_result['fraud_probability']
            claim_data['reasons'] = enhanced_result['risk_reasons']
            # Improved category assignment based on ensemble fraud probability
            ensemble_fraud_prob = enhanced_result.get('ensemble_fraud_probability', 0)
            if enhanced_result['is_high_risk'] or ensemble_fraud_prob >= 0.70:
                claim_data['category'] = 'FRAUDULENT'
            elif ensemble_fraud_prob >= 0.40:
                claim_data['category'] = 'SUSPICIOUS'
            else:
                claim_data['category'] = 'LEGITIMATE'
            claim_data['confidence'] = enhanced_result['confidence']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            # Return enhanced comprehensive result
            return jsonify({
                'claim_id': claim_id,
                'lob': 'inland_marine',
                'rating_score': enhanced_result['total_score'],
                'premium_category': enhanced_result['premium_category'],
                'factor_breakdown': enhanced_result['factor_breakdown'],
                'is_fraud': bool(enhanced_result['is_high_risk']),
                'fraud_probability': float(enhanced_result['fraud_probability']),
                'confidence': enhanced_result['confidence'],
                'reasons': enhanced_result['risk_reasons'],
                'rating_summary': enhanced_result.get('ensemble_summary', f"Enhanced Assessment: {enhanced_result['total_score']}/10"),
                
                # Enhanced multi-model results
                'assessment_type': enhanced_result.get('assessment_type', 'enhanced_multi_model'),
                'models_used': enhanced_result.get('models_used', []),
                'ensemble_weights': enhanced_result.get('ensemble_weights', {}),
                'model_breakdown': enhanced_result.get('model_breakdown', {}),
                'amount_validation': enhanced_result.get('amount_validation', {}),
                
                # Legacy compatibility fields
                'ml_fraud_score': int(enhanced_result.get('model_breakdown', {}).get('logistic_regression', {}).get('fraud_probability', 0.5) * 100)
            })
        
        elif lob_type == 'general_liability':
            # Use general liability specific rating engine
            rating_result = general_liability_engine.calculate_risk_score(claim_data)
            
            # Also run general ML fraud detection for comparison
            ml_result = fraud_model.predict_claim(claim_data)
            
            # Add LOB info and combine results
            claim_data['lob'] = 'general_liability'
            claim_data['type'] = data_store.get_claim_type_for_lob('general_liability')
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['risk_score'] = int((rating_result['total_score'] / 10.0) * 100)
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            claim_data['category'] = rating_result.get('category', 'LEGITIMATE')
            claim_data['confidence'] = rating_result['confidence']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            return jsonify({
                'claim_id': claim_id,
                'lob': 'general_liability',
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
        
        elif lob_type == 'commercial_property':
            # Use commercial property specific rating engine
            rating_result = commercial_property_engine.calculate_risk_score(claim_data)
            
            # Also run general ML fraud detection for comparison
            ml_result = fraud_model.predict_claim(claim_data)
            
            # Add LOB info and combine results
            claim_data['lob'] = 'commercial_property'
            claim_data['type'] = data_store.get_claim_type_for_lob('commercial_property')
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['risk_score'] = int((rating_result['total_score'] / 10.0) * 100)
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            claim_data['category'] = rating_result.get('category', 'LEGITIMATE')
            claim_data['confidence'] = rating_result['confidence']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            return jsonify({
                'claim_id': claim_id,
                'lob': 'commercial_property',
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
        
        elif lob_type == 'commercial_package':
            # Use commercial package specific rating engine
            rating_result = commercial_package_engine.calculate_risk_score(claim_data)
            
            # Also run general ML fraud detection for comparison
            ml_result = fraud_model.predict_claim(claim_data)
            
            # Add LOB info and combine results
            claim_data['lob'] = 'commercial_package'
            claim_data['type'] = data_store.get_claim_type_for_lob('commercial_package')
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['risk_score'] = int((rating_result['total_score'] / 10.0) * 100)
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            claim_data['category'] = rating_result.get('category', 'LEGITIMATE')
            claim_data['confidence'] = rating_result['confidence']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            return jsonify({
                'claim_id': claim_id,
                'lob': 'commercial_package',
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
            
        elif lob_type == 'auto':
            # Use auto specific rating engine
            rating_result = auto_engine.calculate_risk_score(claim_data)
            
            # Also run general ML fraud detection for comparison
            ml_result = fraud_model.predict_claim(claim_data)
            
            # Add LOB info and combine results
            claim_data['lob'] = 'auto'
            claim_data['type'] = data_store.get_claim_type_for_lob('auto')
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['risk_score'] = int((rating_result['total_score'] / 10.0) * 100)
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            claim_data['category'] = rating_result.get('category', 'LEGITIMATE')
            claim_data['confidence'] = rating_result['confidence']
            
            # Add claim to data store
            claim_id = data_store.add_claim(claim_data)
            
            return jsonify({
                'claim_id': claim_id,
                'lob': 'auto',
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
            # For other LOBs, ensure proper claim type mapping and use generic fraud detection  
            if 'type' not in claim_data or not claim_data['type']:
                claim_data['type'] = data_store.get_claim_type_for_lob(lob_type)
            claim_data['lob'] = lob_type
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
        
        # Validate required fields (but handle type specially)
        required_fields = ['claimant', 'amount']
        for field in required_fields:
            if field not in claim_data or not claim_data[field]:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Add appropriate claim type based on LOB if not provided
        if 'type' not in claim_data or not claim_data['type']:
            lob = claim_data.get('lob', 'general')
            claim_data['type'] = data_store.get_claim_type_for_lob(lob)
        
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
    
    # Force port 5000 when running on Replit webview
    if os.environ.get('REPLIT_DEV_DOMAIN'):
        port = 5000
    
    logger.info(f"Starting Flask application on port {port}, debug={debug_mode}")
    app.run(host='0.0.0.0', port=port, debug=debug_mode)