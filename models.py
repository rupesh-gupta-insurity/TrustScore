from datetime import datetime
from typing import Dict, Any, Union, List
import json
import logging

# This will be set by main.py after db is initialized
db = None

# Logger for JSON normalization
logger = logging.getLogger(__name__)


def _to_json_text(val: Union[None, str, List, Dict, bytes, bytearray], default_json: Union[List, Dict]) -> str:
    """
    Safely convert any input to JSON string for database storage.
    Handles mixed types: None, lists, dicts, JSON strings, bytes
    """
    if val is None:
        return json.dumps(default_json)
    
    if isinstance(val, (list, dict)):
        return json.dumps(val)
    
    if isinstance(val, (bytes, bytearray)):
        try:
            decoded = val.decode('utf-8')
            # Validate it's valid JSON by parsing and re-dumping
            parsed = json.loads(decoded)
            return json.dumps(parsed)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to decode bytes to JSON: {e}")
            return json.dumps(default_json)
    
    if isinstance(val, str):
        try:
            # Try to parse as JSON to validate and re-dump canonically
            parsed = json.loads(val)
            return json.dumps(parsed)
        except json.JSONDecodeError as e:
            logger.warning(f"Invalid JSON string, using default: {e}")
            return json.dumps(default_json)
    
    # Fallback for unexpected types
    logger.warning(f"Unexpected type {type(val)}, using default")
    return json.dumps(default_json)


def _from_json_text(text: Union[None, str, List, Dict, bytes, bytearray], default_obj: Union[List, Dict]) -> Union[List, Dict]:
    """
    Safely parse JSON text to Python object for application use.
    Handles mixed types and graceful fallbacks
    """
    if text is None:
        return default_obj
    
    if isinstance(text, (list, dict)):
        # Already parsed, return as-is
        return text
    
    if isinstance(text, (bytes, bytearray)):
        try:
            decoded = text.decode('utf-8')
            return json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to parse bytes as JSON: {e}")
            return default_obj
    
    if isinstance(text, str):
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse string as JSON: {e}")
            return default_obj
    
    # Fallback for unexpected types
    logger.warning(f"Unexpected type {type(text)}, using default")
    return default_obj


class ClaimModel:
    """SQLAlchemy model for insurance claims"""
    
    @classmethod
    def init_db(cls, database):
        """Initialize the database instance"""
        global db
        db = database
        
        # Create the actual model class dynamically
        class ClaimModel(db.Model):
            __tablename__ = 'claims'
            
            id = db.Column(db.String(20), primary_key=True)  # CLM-2024-001 format
            claimant = db.Column(db.String(100), nullable=False)
            type = db.Column(db.String(50), nullable=False)
            amount = db.Column(db.Float, nullable=False)
            date = db.Column(db.String(20), nullable=False)
            status = db.Column(db.String(30), default='Under Review')
            description = db.Column(db.Text)
            
            # Risk assessment fields
            risk_score = db.Column(db.Float, nullable=False)
            is_fraud = db.Column(db.Boolean, default=False)
            fraud_probability = db.Column(db.Float)
            category = db.Column(db.String(30))  # LEGITIMATE, SUSPICIOUS
            confidence = db.Column(db.String(10))  # HIGH, MEDIUM, LOW
            
            # LOB-specific fields
            lob = db.Column(db.String(30))  # inland_marine, general, etc.
            premium_category = db.Column(db.String(20))  # Low, Medium, High
            rating_score = db.Column(db.Float)  # Inland marine rating score
            
            # JSON fields for complex data
            reasons = db.Column(db.Text)  # JSON array of risk reasons
            factor_breakdown = db.Column(db.Text)  # JSON object of factor analysis
            
            created_at = db.Column(db.DateTime, default=datetime.utcnow)
            updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
            
            def to_dict(self) -> Dict[str, Any]:
                """Convert model to dictionary format with safe JSON parsing"""
                return {
                    'id': self.id,
                    'claimant': self.claimant,
                    'type': self.type,
                    'amount': self.amount,
                    'date': self.date,
                    'status': self.status,
                    'description': self.description,
                    'risk_score': self.risk_score,
                    'is_fraud': self.is_fraud,
                    'fraud_probability': self.fraud_probability,
                    'category': self.category,
                    'confidence': self.confidence,
                    'lob': self.lob,
                    'premium_category': self.premium_category,
                    'rating_score': self.rating_score,
                    'reasons': _from_json_text(self.reasons, []),
                    'factor_breakdown': _from_json_text(self.factor_breakdown, {})
                }
            
            @classmethod
            def from_dict(cls, data: Dict[str, Any]):
                """Create model from dictionary data with safe JSON serialization"""
                return cls(
                    id=data.get('id'),
                    claimant=data.get('claimant'),
                    type=data.get('type'),
                    amount=data.get('amount'),
                    date=data.get('date'),
                    status=data.get('status', 'Under Review'),
                    description=data.get('description'),
                    risk_score=data.get('risk_score'),
                    is_fraud=data.get('is_fraud', False),
                    fraud_probability=data.get('fraud_probability'),
                    category=data.get('category'),
                    confidence=data.get('confidence'),
                    lob=data.get('lob'),
                    premium_category=data.get('premium_category'),
                    rating_score=data.get('rating_score'),
                    reasons=_to_json_text(data.get('reasons'), []),
                    factor_breakdown=_to_json_text(data.get('factor_breakdown'), {})
                )
        
        # Return the actual model class
        return ClaimModel