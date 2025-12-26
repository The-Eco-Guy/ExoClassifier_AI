# ExoClassifier AI

Automated Exoplanet Candidate Validation System

## Overview

ExoClassifier AI is a research-grade machine learning application designed to automatically distinguish between genuine exoplanet signals and false positives in NASA exoplanet archives (Kepler, K2, TESS). The system employs a Random Forest classifier optimized through Bayesian hyperparameter tuning to validate transit-specific physical constraints with high precision.

This application provides both an interactive training pipeline and a real-time inference interface for exoplanet candidate classification, making it suitable for astronomers, data scientists, and space mission researchers.

## Key Features

### Interactive User Interface

**Data Acquisition & Model Training Pipeline**

![Pipeline Training Dashboard](images/UI2.png)

*Streamlit interface for exoplanet data upload, feature validation, and Optuna-driven Bayesian optimization with live ROC-AUC tracking*

**Real-Time Inference Engine**

![Signal Inference Interface](images/UI.png)

*Interactive prediction dashboard with astrophysical parameter controls, live classification results (94.86% confidence on PLANETARY CANDIDATE), and technical specifications sidebar*

### Machine Learning Pipeline
- **Random Forest Classification**: Ensemble-based approach with optimal hyperparameter discovery via Optuna Bayesian optimization
- **Stratified Group K-Fold Cross-Validation**: Domain-aware validation strategy that prevents data leakage across multiple candidates from the same host star
- **Class Imbalance Handling**: Synthetic Minority Over-sampling Technique (SMOTE) to address disparities in planetary vs. false positive distributions
- **Comprehensive Preprocessing**: Median imputation, standard scaling, and automated feature alignment across NASA data formats

### Astrophysical Domain Engineering
- **Intelligent Feature Mapping**: Automatic alignment of heterogeneous column naming conventions across Kepler, K2, and TESS catalogs
- **Transit Physics Constraints**: Derivation of engineered features including duration-to-period ratios and expected transit depth calculations
- **Binary Disposition Normalization**: Unified classification system mapping various NASA dispositions (CONFIRMED, CANDIDATE, FALSE POSITIVE) to standardized labels

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Framework | Streamlit |
| ML Pipeline | scikit-learn, imbalanced-learn |
| Hyperparameter Optimization | Optuna |
| Data Processing | pandas, numpy |
| Visualization | Plotly |
| Deployment | Python 3.8+ |

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager

### Setup Instructions

1. Clone the repository:
```bash
git clone <repository-url>
cd exoclassifier-ai
```

2. Create and activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Launching the Application

Execute the Streamlit application:
```bash
streamlit run randomforest_TESS.py
```

The application will open in your default browser at `http://localhost:8501`

### Workflow

#### 1. Data Acquisition & Preprocessing
- Upload a CSV file from NASA exoplanet archives (Kepler, K2, or TESS compatible)
- System validates dataset integrity and automatically extracts astrophysical features
- View cleaned feature set and data quality metrics

#### 2. Model Training
- Click "Initiate Model Training Pipeline" to start Optuna optimization
- The system performs 10 Bayesian optimization trials with stratified group k-fold cross-validation
- Monitors ROC-AUC metric throughout hyperparameter search
- Trains final model on 80% of data, evaluates on 20% test set

#### 3. Performance Evaluation
- Review key metrics: ROC-AUC, optimal tree depth, training population size
- Analyze feature importance rankings to understand which astrophysical parameters drive classifications
- Visualize feature significance through interactive bar charts

#### 4. Real-Time Inference
- Input transit parameters for a candidate (orbital period, transit duration, planet radius, etc.)
- System applies learned domain constraints and generates prediction
- Returns classification (PLANETARY CANDIDATE / FALSE POSITIVE) with confidence score

### Input Data Format

Required columns (system automatically selects best match):
- **Orbital Period**: `koi_period`, `pl_orbper`, or `period`
- **Planet Radius**: `koi_prad`, `pl_rade`, or `radius`
- **Impact Parameter**: `koi_impact`, `pl_imppar`, or `impact`
- **Transit Duration**: `koi_duration`, `pl_trandur`, or `duration`
- **Transit Depth**: `koi_depth`, `pl_trandep`, or `depth`
- **Stellar Effective Temperature**: `koi_steff`, `st_teff`, or `teff`
- **Stellar Surface Gravity**: `koi_slogg`, `st_logg`, or `logg`
- **Stellar Radius**: `koi_srad`, `st_rad`, or `radius_s`
- **Stellar Mass**: `koi_smass`, `st_mass`, or `mass_s`
- **Disposition Label**: `koi_disposition` or `disposition`

## Model Architecture

### Pipeline Components (in execution order)

```
Input Data
    ↓
SimpleImputer (Median Strategy)
    ↓
StandardScaler
    ↓
SMOTE (Class Balancing)
    ↓
Random Forest Classifier
    ↓
Prediction Output
```

### Hyperparameter Optimization

Optuna optimizes the following Random Forest parameters across 10 trials:

| Parameter | Search Space | Optimization Metric |
|-----------|--------------|-------------------|
| `n_estimators` | 50-200 | ROC-AUC |
| `max_depth` | 3-15 | ROC-AUC |
| `min_samples_leaf` | 1-5 | ROC-AUC |
| `class_weight` | balanced, None | ROC-AUC |

The system uses StratifiedGroupKFold (k=3) to prevent leakage across multiple transit events from the same star.

## Feature Engineering

### Derived Features

1. **Duration-to-Period Ratio**
   ```
   dur_per_ratio = transit_duration / (orbital_period * 24)
   ```
   Captures the fractional time a planet spends transiting its host star, a key physical constraint.

2. **Expected Transit Depth**
   ```
   expected_depth = (planet_radius / (stellar_radius * 109.2))^2
   ```
   Validates physical consistency: observed depth should correlate with the planet-to-star radius ratio squared.

### Rationale

These engineered features encode astronomical knowledge about transit physics:
- The duration-to-period ratio constrains planetary orbital mechanics
- The expected depth relationship incorporates the sun-earth conversion factor (109.2 solar radii = 1 AU)
- Together, they help distinguish genuine transit signals from stellar noise and instrumental artifacts

## Performance Metrics

The model is evaluated using:
- **Area Under ROC Curve (ROC-AUC)**: Primary optimization metric, ranges from 0 to 1
  - 1.0 = Perfect classification
  - 0.5 = Random guessing
  - Ideal target: > 0.90

- **Classification Report**: Precision, recall, and F1-score for both classes
- **Confusion Matrix**: True positive, true negative, false positive, and false negative counts

## Project Structure

```
exoclassifier-ai/
├── images/
│   ├── UI.png                 # Signal inference interface
│   └── UI2.png                # Pipeline training dashboard
├── randomforest_TESS.py       # Main application file
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## Data Sources

This system is compatible with official NASA exoplanet archives:
- **NASA Exoplanet Archive**: https://exoplanetarchive.ipac.caltech.edu/
- **Kepler Objects of Interest (KOI)**: Kepler and K2 mission data
- **TESS**: Transiting Exoplanet Survey Satellite candidates

## Design Decisions

### Algorithm Selection
Random Forest was selected over other classifiers due to:
1. Strong performance on imbalanced astronomical datasets
2. Built-in feature importance rankings to identify key astrophysical discriminators
3. Robustness to multicollinearity in derived features
4. Reduced sensitivity to outliers and missing values

### Optuna over Grid/Random Search
Bayesian optimization significantly outperforms exhaustive search by:
1. Intelligently sampling the hyperparameter space based on previous results
2. Converging to optimal parameters in fewer trials (10 vs. 100+)
3. Handling continuous and categorical parameters simultaneously

### SMOTE for Class Imbalance
The exoplanet candidate pool is inherently imbalanced (many false positives, fewer confirmed planets). SMOTE addresses this by:
1. Generating synthetic minority (planetary) samples in feature space
2. Preventing the model from simply predicting "false positive" for everything
3. Improving recall on the minority class without significant precision loss

## Limitations and Future Work

### Current Limitations
- Model requires a minimum of 50 training samples for stable optimization
- Feature availability depends on mission-specific data completeness
- Transit-based classification cannot identify non-transiting or astrometric planets
- Single-mode validation: classifier distinguishes planets from false positives, not planet types

### Planned Enhancements
1. Multi-class classification (planet types: terrestrial, super-earth, neptune-class, jupiter-like)
2. Uncertainty quantification: Bayesian Random Forest for confidence intervals
3. Time-series validation: Direct integration with transit light curves
4. Real-time TESS alert processing pipeline
5. Explainability framework: SHAP values for feature attribution analysis
6. Model ensembling: XGBoost, LightGBM comparisons

## Requirements and Dependencies

See `requirements.txt` for complete dependency list with pinned versions.

## License

This project is provided for educational and research purposes.

## Contact and Support

For questions, issues, or collaboration inquiries, please refer to the project repository or contact the development team.

---

**Last Updated**: December 2025  
**Status**: Active Development  
**Compatibility**: Kepler, K2, TESS Archives