# 🚨 Money Laundering Pattern Detection System

A comprehensive system for detecting sophisticated money laundering patterns in financial transaction data using advanced analytics, machine learning, and network analysis.

## 🎯 Key Features

### Pattern Detection Algorithms
- **Round-Tripping Detection**: Identifies money flowing out and back through different routes
- **Layering Detection**: Detects complex transaction chains designed to obscure fund origins
- **Smurfing Detection**: Finds multiple small transactions below reporting thresholds
- **Structuring Detection**: Identifies attempts to avoid reporting requirements
- **Shell Company Patterns**: Analyzes transactions involving shell companies
- **Rapid Movement Detection**: Flags suspiciously fast money transfers
- **Cross-Border Anomalies**: Detects suspicious international transaction patterns
- **Temporal Anomalies**: Identifies unusual timing patterns
- **Amount Anomalies**: Detects statistical outliers in transaction amounts

### Advanced Analytics
- **Network Analysis**: Builds and analyzes transaction networks between entities
- **Clustering Analysis**: Groups similar behaviors using DBSCAN algorithm
- **Risk Scoring**: Comprehensive risk assessment for all entities
- **Interactive Dashboards**: Visual analytics using Plotly

## 📁 Files Overview

### Core Detection Systems
- `money_laundering_detector.py` - Basic pattern detection system
- `advanced_aml_detector.py` - Advanced system with clustering and interactive dashboards
- `train_advanced_ml.py` - Machine learning model training for risk prediction

### Data Files
- `Big_Black_Money_Dataset (1).csv` - Transaction dataset
- `requirements.txt` - Python dependencies

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Basic Pattern Detection
```bash
python money_laundering_detector.py
```

### 3. Run Advanced Analysis
```bash
python advanced_aml_detector.py
```

### 4. Train ML Models
```bash
python train_advanced_ml.py
```

## 📊 Output Files

### Basic System (`money_laundering_detector.py`)
- `money_laundering_report.txt` - Text report with findings
- `transaction_network.png` - Network visualization

### Advanced System (`advanced_aml_detector.py`)
- `advanced_aml_report.json` - Comprehensive JSON report
- `aml_dashboard.html` - Interactive dashboard

### ML Training (`train_advanced_ml.py`)
- `artifacts/` directory with trained models:
  - `xgb_regressor.joblib` - XGBoost regression model
  - `xgb_classifier.joblib` - XGBoost classification model
  - `lgbm_regressor.joblib` - LightGBM regression model
  - `lgbm_classifier.joblib` - LightGBM classification model
  - `isolation_forest.joblib` - Anomaly detection model
  - `autoencoder.h5` - Deep learning anomaly detector
  - `preprocessor.joblib` - Data preprocessing pipeline

## 🔍 Pattern Detection Methods

### 1. Round-Tripping Detection
- **Purpose**: Detect money flowing out and back through different routes
- **Method**: Identifies circular transaction patterns within 90 days
- **Risk Factors**: Time gap, amount similarity, country combinations

### 2. Layering Detection
- **Purpose**: Find complex transaction chains to obscure fund origins
- **Method**: Analyzes multi-step transaction sequences
- **Risk Factors**: Chain length, time span, country diversity

### 3. Smurfing Detection
- **Purpose**: Identify multiple small transactions below reporting thresholds
- **Method**: Groups transactions by person and analyzes patterns
- **Risk Factors**: Transaction count, total amount, frequency

### 4. Structuring Detection
- **Purpose**: Detect attempts to avoid reporting requirements
- **Method**: Identifies daily totals near reporting thresholds
- **Risk Factors**: Daily transaction count, amount proximity to threshold

### 5. Shell Company Analysis
- **Purpose**: Analyze transactions involving shell companies
- **Method**: Tracks shell company involvement patterns
- **Risk Factors**: Shell company count, transaction volume

### 6. Network Analysis
- **Purpose**: Identify money laundering hubs and networks
- **Method**: Builds transaction graphs and analyzes connectivity
- **Risk Factors**: Degree centrality, betweenness centrality

### 7. Clustering Analysis
- **Purpose**: Group similar behaviors for pattern recognition
- **Method**: Uses DBSCAN clustering on behavioral features
- **Features**: Transaction count, amounts, countries, banks, timing

## 📈 Risk Scoring System

### Risk Score Calculation
- **Base Score**: Average of individual pattern risk scores
- **Pattern Multiplier**: Bonus for multiple patterns (1 + 0.2 × pattern_count)
- **High-Risk Bonus**: Additional points for high-risk patterns (≥7 score)

### Risk Categories
- **Very High Risk (8-10)**: Immediate investigation required
- **High Risk (6-7.9)**: Priority investigation
- **Medium Risk (4-5.9)**: Enhanced monitoring
- **Low Risk (0-3.9)**: Standard monitoring

## 🛠️ Customization

### Adding New Patterns
1. Create a new detection method in the detector class
2. Add the pattern to the `detect_complex_patterns()` method
3. Update risk scoring logic if needed

### Modifying Risk Scoring
- Adjust weights in `calculate_comprehensive_risk_scores()`
- Modify pattern-specific risk calculations
- Add new risk factors

### Dataset Requirements
The system expects CSV data with these columns:
- `Transaction ID` - Unique transaction identifier
- `Person Involved` - Entity involved in transaction
- `Amount (USD)` - Transaction amount
- `Country` - Source country
- `Destination Country` - Target country
- `Date of Transaction` - Transaction timestamp
- `Financial Institution` - Bank or financial entity
- `Shell Companies Involved` - Number of shell companies
- `Money Laundering Risk Score` - Ground truth risk score (optional)

## 🔧 Technical Details

### Dependencies
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn, xgboost, lightgbm, tensorflow
- **Network Analysis**: networkx
- **Visualization**: matplotlib, seaborn, plotly
- **Explainability**: shap

### Performance Considerations
- **Large Datasets**: Use chunking for datasets >1M transactions
- **Memory Usage**: Consider using sparse matrices for large networks
- **Processing Time**: Clustering analysis scales with O(n²)

## 📋 Investigation Workflow

### 1. Automated Detection
- Run pattern detection algorithms
- Generate risk scores for all entities
- Identify high-priority targets

### 2. Network Analysis
- Build transaction networks
- Identify money laundering hubs
- Analyze connection patterns

### 3. Clustering Analysis
- Group similar behaviors
- Identify coordinated activities
- Detect organized crime patterns

### 4. Investigation Prioritization
- Focus on very high-risk entities first
- Analyze pattern combinations
- Generate investigation leads

### 5. Reporting
- Create comprehensive reports
- Generate interactive dashboards
- Provide actionable insights

## 🚨 Alert System

### High-Priority Alerts
- Risk score ≥ 8
- Multiple high-risk patterns
- Network hub identification
- Rapid money movement

### Medium-Priority Alerts
- Risk score 6-7.9
- Single high-risk patterns
- Unusual timing patterns
- Cross-border anomalies

### Monitoring Alerts
- Risk score 4-5.9
- Multiple low-risk patterns
- Statistical anomalies
- Geographic patterns

## 📞 Support

For questions or issues:
1. Check the generated reports for detailed findings
2. Review the interactive dashboard for visual insights
3. Examine the JSON report for comprehensive data
4. Use the network visualizations for relationship analysis

## 🔒 Security Considerations

- Handle sensitive financial data securely
- Implement proper access controls
- Use encrypted storage for reports
- Follow data protection regulations
- Maintain audit trails for investigations

---

**Note**: This system is designed for educational and research purposes. Always ensure compliance with local laws and regulations when using financial data for analysis.
