# TrustScore

## Overview

TrustScore is a Flask-based insurance fraud detection system that provides a comprehensive dashboard for analyzing and managing insurance claims, with specialized focus on inland marine insurance. The application uses both machine learning models for general fraud detection and specialized rating engines for Line of Business (LOB) specific risk assessment. The system provides an intuitive web interface for insurance professionals to review claims, submit new claims with LOB-specific forms, and analyze fraud patterns with LOB filtering capabilities.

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
- **Web Framework**: Flask with RESTful API endpoints including LOB-specific scoring
- **Data Processing**: Pandas and NumPy for data manipulation and analysis
- **Machine Learning**: Scikit-learn with RandomForestClassifier for general fraud detection
- **LOB Rating Engines**: Enhanced multi-model inland marine engine combining rule-based, machine learning, and anomaly detection approaches
- **Data Storage**: In-memory ClaimsDataStore class with LOB filtering capabilities
- **Logging**: Python logging module for application monitoring
- **Model Persistence**: Joblib for saving and loading trained ML models

### Core Components
- **Claims Management**: CRUD operations for insurance claims with both ML fraud scoring and LOB-specific risk assessment
- **Fraud Detection Engine**: Real-time risk assessment using machine learning algorithms for general claims
- **Enhanced Inland Marine Rating Engine**: Multi-model ensemble system combining rule-based scoring (7 factors), logistic regression ML model (77.2% accuracy), and anomaly detection with weighted contributions (50%/30%/20%) for comprehensive risk assessment
- **Analytics Dashboard**: Metrics visualization with LOB filtering and trend analysis
- **Form Processing**: Dynamic LOB-specific claim forms with immediate risk evaluation
- **LOB Management**: Line of Business filtering and specialized workflows for different insurance types

### Data Architecture
- **Claims Entity**: Structured claim objects with ID, claimant info, LOB type, amount, dates, and multiple risk scores (ML fraud score and LOB-specific rating score)
- **Risk Scoring**: Multi-layered risk assessment including ML probability calculations and specialized LOB rating engines
- **LOB-Specific Fields**: Inland marine claims include type_of_goods, transportation_method, distance_covered, frequency_of_transit, packaging_quality, claims_history, and claim_amount with contextual validation
- **Premium Categorization**: Automatic classification into Low/Medium/High risk categories based on weighted scoring
- **Status Management**: Claim lifecycle tracking (Under Review, Approved, Denied, etc.)

## Recent Changes

### September 23, 2025
- **Enhanced Inland Marine Risk Assessment with Multi-Model AI System**:
  - **Expanded Risk Factors**: Added claim amount as 7th risk factor with proper weight redistribution (Type of Goods: 0.18, Claim Amount: 0.17, Packaging Quality: 0.17, Transportation Method: 0.13, Distance: 0.13, Frequency: 0.12, Claims History: 0.10)
  - **Contextual Amount Validation**: Implemented goods-type specific amount validation (e.g., Pharmaceuticals expected range $25K-$5M, Art & Antiques $10K-$10M) with automatic risk modifiers
  - **Machine Learning Integration**: Added Logistic Regression model trained on risk factors (77.2% accuracy) with feature importance analysis for fraud prediction
  - **Anomaly Detection**: Implemented IsolationForest model to identify unusual risk factor combinations and patterns with detailed explanations
  - **Multi-Model Ensemble**: Created Enhanced Inland Marine Engine combining rule-based (50%), logistic regression (30%), and anomaly detection (20%) approaches for comprehensive risk assessment
  - **Enhanced API Responses**: Extended API to return detailed model breakdowns, ensemble weights, amount validation results, and individual model contributions
  - **Intelligent Risk Assessment**: System now provides multi-layered analysis including traditional rating, ML fraud probability, and anomaly scoring with comprehensive explanations

### September 22, 2025
- **Implemented PostgreSQL Database Integration**: Full database persistence with Flask-SQLAlchemy for all claim data, risk assessments, and LOB-specific information
- **Added LOB-to-Claim-Type Mapping**: Automatic mapping of Line of Business selections to appropriate claim types (Inland Marine→Marine Cargo Damage, General Liability→General Liability Claim, etc.)
- **Implemented Multiple Specialized Rating Engines**: 
  - **Inland Marine Rating Engine**: Enhanced with 7 key parameters including claim amount validation
  - **General Liability Rating Engine**: 5 risk factors (business type, premises condition, customer traffic, safety measures, claims history)
  - **Commercial Property Rating Engine**: 8 comprehensive factors (construction type, occupancy, protection level, exposure level, property value, location risk, claims history, business type)
  - **Commercial Package Rating Engine**: 10 multi-coverage factors (building construction, location risk, fire protection, business type, customer traffic, claims history, business interruption, crime coverage factors)
- **Added LOB-Specific Forms**: Created dynamic claim submission forms that show/hide fields based on Line of Business selection
- **Enhanced Dashboard**: Added LOB filtering capabilities with metrics specific to inland marine, general liability, commercial property, commercial package, and other insurance lines
- **API Expansion**: Added LOB-specific endpoints (`/api/score-claim/<lob>`) for specialized claim scoring supporting all four insurance types with proper claim type assignment
- **Risk Categorization**: Implemented Low/Medium/High premium categories with proper threshold alignment (≥4.1 Medium, ≥7.1 High) across all insurance types
- **Database Persistence**: Claims survive server restarts with complete risk factor breakdowns and confidence levels stored as JSON for all supported insurance types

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