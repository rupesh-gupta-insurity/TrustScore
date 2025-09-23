from flask import Flask, render_template, request, jsonify, make_response
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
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
        fraud_count = len(fraud_claims)
        legitimate_count = len(legitimate_claims)
        high_risk_count = len(high_risk_claims)
        
        # Calculate real data-driven metrics
        fraud_detection_rate = (fraud_count / total_claims * 100) if total_claims > 0 else 0
        high_risk_rate = (high_risk_count / total_claims * 100) if total_claims > 0 else 0
        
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
                'fraud_detection_rate': round(fraud_detection_rate, 1),
                'high_risk_rate': round(high_risk_rate, 1),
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
        "weight": 0.12,
        "score_ranges": [
            (16, 19, 9),      # Very high risk - teen drivers
            (20, 24, 8),      # High risk - young drivers
            (25, 35, 3),      # Lower risk - experienced drivers (discount eligible)
            (36, 55, 2),      # Lowest risk - mature drivers (discount eligible)
            (56, 65, 3),      # Slight increase - aging (discount eligible)
            (66, 75, 6),      # Higher risk - senior drivers
            (76, 999, 8)      # High risk - elderly drivers
        ]
    },
    "driving_violations": {
        "weight": 0.20,
        "options": {
            "None": 2,                          # Clean record
            "Speeding (Minor)": 6,              # 1 point, 40% increase
            "Speeding (Major)": 7,              # 2 points, 55% increase
            "Illegal Passing": 7,               # 2 points, 55% increase
            "At-Fault Accident (Minor)": 6,    # 1 point, 40% increase
            "At-Fault Accident (Major)": 8,    # 3 points, 70% increase
            "Reckless Driving": 9,              # 4 points, 90% increase
            "Hit-and-Run (Property)": 9,       # 4 points, 90% increase
            "Driving with Suspended License": 10, # 8 points, 200% increase
            "DUI": 10,                          # 12 points, 340% increase
            "Hit-and-Run (Injury)": 10,        # 12 points, 340% increase
            "Racing": 10,                       # 10 points, 260% increase
            "Eluding Arrest": 10                # 10 points, 260% increase
        }
    },
    "vehicle_age": {
        "weight": 0.08,
        "score_ranges": [
            (0, 2, 7),        # New cars - higher theft/comprehensive risk
            (3, 5, 5),        # Recent models - moderate risk
            (6, 10, 4),       # Established models - lower risk
            (11, 15, 6),      # Older cars - higher maintenance risk
            (16, 999, 8)      # Very old cars - highest risk
        ]
    },
    "vehicle_type": {
        "weight": 0.10,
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
    "annual_mileage": {
        "weight": 0.08,
        "score_ranges": [
            (0, 5000, 3),      # Very low mileage
            (5001, 8000, 3),   # Low mileage - discount eligible (5% discount)
            (8001, 12000, 5),  # Average mileage
            (12001, 15000, 6), # Above average
            (15001, 20000, 7), # High mileage
            (20001, 999999, 9) # Very high mileage
        ]
    },
    "location_risk": {
        "weight": 0.09,
        "options": {
            "Rural": 4,
            "Suburban": 5,
            "Urban": 7,
            "High Crime Area": 9,
            "Metropolitan": 8
        }
    },
    "claims_history": {
        "weight": 0.15,
        "score_ranges": [
            (0, 0, 2),         # No claims - accident-free record (40% discount)
            (1, 1, 5),         # One claim
            (2, 2, 7),         # Two claims
            (3, 3, 8),         # Three claims
            (4, 999, 10)       # Multiple claims
        ]
    },
    "defensive_driving_course": {
        "weight": 0.04,
        "options": {
            "Yes": 2,          # 10% discount
            "No": 5
        }
    },
    "good_student_discount": {
        "weight": 0.04,
        "options": {
            "Yes": 2,          # 35% discount - GPA ≥ 3.0 or top 20% class rank
            "No": 5,
            "Not Applicable": 5  # Not a student
        }
    },
    "safety_equipment": {
        "weight": 0.03,
        "options": {
            "Comprehensive": 2,  # Anti-theft, airbags, etc. (5% discount)
            "Basic": 4,
            "Minimal": 6,
            "None": 8
        }
    },
    "multi_car_policy": {
        "weight": 0.03,
        "options": {
            "Yes": 2,          # 30% discount - multiple cars under same policy
            "No": 6
        }
    },
    "bundling_discount": {
        "weight": 0.02,
        "options": {
            "Yes": 2,          # 25% discount - home and auto bundled
            "No": 5
        }
    },
    "telematics_program": {
        "weight": 0.02,
        "options": {
            "Yes": 2,          # 30% discount - safe driving tracked via app/device
            "No": 5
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
    
    def calculate_risk_score(self, claim_data: Dict) -> Dict:
        """Calculate comprehensive inland marine risk score"""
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
            
            result = {
                "lob": "inland_marine",
                "total_score": total_score,
                "premium_category": category,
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
            
            result = {
                "lob": "general_liability",
                "total_score": total_score,
                "premium_category": category,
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
            
            result = {
                "lob": "commercial_property",
                "total_score": total_score,
                "premium_category": category,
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
            
            result = {
                "lob": "commercial_package",
                "total_score": total_score,
                "premium_category": category,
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
                'category': 'FRAUDULENT' if is_high_risk else 'LEGITIMATE'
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
                    
            elif factor == "driving_violations":
                if risk_score >= 8:
                    reasons.append(f"Serious driving violation: {value}")
                elif risk_score <= 3:
                    reasons.append(f"Clean driving record")
                    
            elif factor == "vehicle_type":
                if risk_score >= 8:
                    reasons.append(f"High-risk vehicle type: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk vehicle type: {value}")
                    
            elif factor == "annual_mileage":
                if risk_score >= 7:
                    reasons.append(f"High annual mileage: {value} miles")
                elif risk_score <= 4:
                    reasons.append(f"Low annual mileage: {value} miles")
                    
            elif factor == "location_risk":
                if risk_score >= 8:
                    reasons.append(f"High-risk location: {value}")
                elif risk_score <= 4:
                    reasons.append(f"Low-risk location: {value}")
                    
            elif factor == "claims_history":
                if risk_score >= 8:
                    reasons.append(f"Poor claims history: {value} previous claims")
                elif risk_score <= 3:
                    reasons.append(f"Excellent claims history: {value} claims")
                    
            elif factor == "vehicle_age":
                if risk_score >= 7:
                    reasons.append(f"High-risk vehicle age: {value} years old")
                elif risk_score <= 4:
                    reasons.append(f"Optimal vehicle age: {value} years old")
                    
            elif factor == "defensive_driving_course":
                if value == "Yes":
                    reasons.append(f"Defensive driving course completed (discount applied)")
                elif value == "No":
                    reasons.append(f"No defensive driving course completed")
                    
            elif factor == "good_student_discount":
                if value == "Yes":
                    reasons.append(f"Good student discount applied (GPA ≥ 3.0)")
                elif value == "No":
                    reasons.append(f"Good student discount not applicable")
                    
            elif factor == "safety_equipment":
                if risk_score <= 3:
                    reasons.append(f"Comprehensive safety equipment (anti-theft, airbags)")
                elif risk_score >= 6:
                    reasons.append(f"Minimal safety equipment")
                    
            elif factor == "multi_car_policy":
                if value == "Yes":
                    reasons.append(f"Multi-car policy discount applied")
                elif value == "No":
                    reasons.append(f"Single car policy")
                    
            elif factor == "bundling_discount":
                if value == "Yes":
                    reasons.append(f"Home and auto bundling discount applied")
                elif value == "No":
                    reasons.append(f"No bundling discount")
                    
            elif factor == "telematics_program":
                if value == "Yes":
                    reasons.append(f"Telematics safe driving program enrolled")
                elif value == "No":
                    reasons.append(f"No telematics program")
        
        if not reasons:
            reasons.append("Standard risk factors across all categories")
            
        return reasons

# Initialize the models
fraud_model = FraudDetectionModel()
inland_marine_engine = InlandMarineRatingEngine()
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
        return render_template('claims_management.html', claims=claims)
    except Exception as e:
        logger.error(f"Error loading claims management: {str(e)}")
        return render_template('claims_management.html', claims=[])

@app.route('/analytics')
def analytics():
    """Analytics dashboard with real-time data from claims"""
    try:
        analytics_data = data_store.get_analytics_data()
        return render_template('analytics.html', analytics=analytics_data)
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
            claim_data['type'] = data_store.get_claim_type_for_lob('inland_marine')
            claim_data['rating_score'] = rating_result['total_score']
            claim_data['risk_score'] = int((rating_result['total_score'] / 10.0) * 100)  # Convert 0-10 scale to 0-100 percentage for consistent display
            claim_data['premium_category'] = rating_result['premium_category']
            claim_data['factor_breakdown'] = rating_result['factor_breakdown']
            claim_data['is_fraud'] = rating_result['is_high_risk']
            claim_data['fraud_probability'] = rating_result['fraud_probability']
            claim_data['reasons'] = rating_result['risk_reasons']
            claim_data['category'] = rating_result.get('category', 'LEGITIMATE')
            claim_data['confidence'] = rating_result['confidence']
            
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