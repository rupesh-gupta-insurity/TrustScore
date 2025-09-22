from datetime import datetime
from typing import Dict, Any
import json


# This will be set by main.py after db is initialized
db = None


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
                """Convert model to dictionary format"""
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
                    'reasons': json.loads(self.reasons) if self.reasons else [],
                    'factor_breakdown': json.loads(self.factor_breakdown) if self.factor_breakdown else {}
                }
            
            @classmethod
            def from_dict(cls, data: Dict[str, Any]):
                """Create model from dictionary data"""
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
                    reasons=json.dumps(data.get('reasons', [])),
                    factor_breakdown=json.dumps(data.get('factor_breakdown', {}))
                )
        
        # Return the actual model class
        return ClaimModel
