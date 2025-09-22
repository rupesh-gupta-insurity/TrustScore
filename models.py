# Database models using Flask-SQLAlchemy
import os
from datetime import datetime
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import JSON
from typing import List, Optional

class Base(DeclarativeBase):
    pass

db = SQLAlchemy(model_class=Base)

class Claim(db.Model):
    __tablename__ = 'claims'
    
    id = db.Column(db.String(20), primary_key=True)
    claimant = db.Column(db.String(255), nullable=False)
    claim_type = db.Column(db.String(100))
    amount = db.Column(db.Numeric(12, 2), nullable=False)
    description = db.Column(db.Text)
    lob = db.Column(db.String(50))
    date_created = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.String(50), default='Under Review')
    risk_score = db.Column(db.Numeric(5, 2))
    rating_score = db.Column(db.Numeric(5, 2))
    premium_category = db.Column(db.String(20))
    is_fraud = db.Column(db.Boolean, default=False)
    fraud_probability = db.Column(db.Numeric(5, 4))
    reasons = db.Column(JSON)
    
    # Inland Marine specific fields
    type_of_goods = db.Column(db.String(100))
    transportation_method = db.Column(db.String(50))
    distance_covered = db.Column(db.Integer)
    frequency_of_transit = db.Column(db.String(50))
    packaging_quality = db.Column(db.String(20))
    claims_history = db.Column(db.Integer)
    factor_breakdown = db.Column(JSON)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        """Convert model to dictionary for API responses"""
        return {
            'id': self.id,
            'claimant': self.claimant,
            'type': self.claim_type,
            'amount': float(self.amount) if self.amount else 0,
            'description': self.description,
            'lob': self.lob,
            'date': self.date_created.strftime('%Y-%m-%d') if self.date_created else None,
            'status': self.status,
            'risk_score': float(self.risk_score) if self.risk_score else 0,
            'rating_score': float(self.rating_score) if self.rating_score else 0,
            'premium_category': self.premium_category,
            'is_fraud': bool(self.is_fraud),
            'fraud_probability': float(self.fraud_probability) if self.fraud_probability else 0,
            'reasons': self.reasons or [],
            # Inland marine fields
            'type_of_goods': self.type_of_goods,
            'transportation_method': self.transportation_method,
            'distance_covered': self.distance_covered,
            'frequency_of_transit': self.frequency_of_transit,
            'packaging_quality': self.packaging_quality,
            'claims_history': self.claims_history,
            'factor_breakdown': self.factor_breakdown,
        }