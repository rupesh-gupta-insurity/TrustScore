# Insurance Fraud Detection Dashboard

## Overview

This project is a Flask-based insurance fraud detection system that provides a comprehensive dashboard for analyzing and managing insurance claims. The application uses machine learning models to assess fraud risk in real-time and provides an intuitive web interface for insurance professionals to review claims, submit new claims, and analyze fraud patterns. The system features an in-memory data store for demonstration purposes and includes multiple views for claim management, analytics, and risk assessment.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Template Engine**: Jinja2 templating with Flask for server-side rendering
- **UI Framework**: Custom CSS with Font Awesome icons for a clean, professional interface
- **Layout Structure**: Base template inheritance pattern with modular components
- **Navigation**: Sidebar navigation with active state management
- **Responsive Design**: Grid-based layouts for metrics, tables, and charts

### Backend Architecture
- **Web Framework**: Flask with RESTful API endpoints
- **Data Processing**: Pandas and NumPy for data manipulation and analysis
- **Machine Learning**: Scikit-learn with RandomForestClassifier for fraud detection
- **Data Storage**: In-memory ClaimsDataStore class (designed for easy database migration)
- **Logging**: Python logging module for application monitoring
- **Model Persistence**: Joblib for saving and loading trained ML models

### Core Components
- **Claims Management**: CRUD operations for insurance claims with risk scoring
- **Fraud Detection Engine**: Real-time risk assessment using machine learning algorithms
- **Analytics Dashboard**: Metrics visualization and trend analysis
- **Form Processing**: Dynamic claim submission with immediate risk evaluation

### Data Architecture
- **Claims Entity**: Structured claim objects with ID, claimant info, type, amount, dates, and risk scores
- **Risk Scoring**: Multi-factor risk assessment with probability calculations
- **Status Management**: Claim lifecycle tracking (Under Review, Approved, Denied, etc.)

## External Dependencies

### Python Libraries
- **Flask**: Web application framework for routing and templating
- **Pandas**: Data manipulation and analysis library
- **NumPy**: Numerical computing library for mathematical operations
- **Scikit-learn**: Machine learning library for fraud detection models
- **Joblib**: Model serialization and deserialization

### Frontend Dependencies
- **Font Awesome**: Icon library for UI elements and visual indicators
- **CSS Grid/Flexbox**: Modern CSS layout systems for responsive design

### Development Tools
- **Python Logging**: Built-in logging for debugging and monitoring
- **JSON**: Data serialization for API responses

### Potential Database Integration
The current in-memory data store is designed to be easily replaced with:
- **SQL Database**: PostgreSQL, MySQL, or SQLite for persistent storage
- **ORM Integration**: SQLAlchemy or similar for database abstraction
- **Migration System**: Database schema versioning and updates

### Security Considerations
- **Debug Mode**: Disabled for production deployment
- **Input Validation**: Form validation for claim submission
- **Risk Assessment**: Multi-layered fraud detection algorithms