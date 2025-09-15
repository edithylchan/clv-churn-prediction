# Customer Lifetime Value & Churn Prediction Analytics

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Business Problem

Customer acquisition costs continue to rise while retention rates decline across industries. This project analyzes 7,043 telecommunications customers to identify churn risk patterns and optimize customer lifetime value through data-driven retention strategies.

**Key Challenge**: Without predictive analytics, companies treat all customers equally, leading to inefficient resource allocation and preventable customer losses.

## Project Architecture

```
Data Analysis → Feature Engineering → ML Models → CLV Calculation → Strategic Segmentation → Action Plan
     ↓               ↓                   ↓            ↓                ↓                    ↓
7,043 Customer → 15 Predictive → XGBoost Model → $7.67M Portfolio → 4 Customer → $121K Investment
    Records       Features        (84% AUC)        Analysis          Segments      Plan
```

## Key Findings

### Model Performance
| Metric | Value | Business Impact |
|--------|--------|----------------|
| **Model Accuracy** | 84.0% AUC | Reliable churn prediction |
| **Dataset Size** | 7,043 customers | Comprehensive analysis |
| **Features Engineered** | 15 predictive variables | Deep customer insights |
| **High-Risk Customers** | 316 (4.5%) | Focused intervention targets |

### Financial Analysis
| Metric | Value | Strategic Importance |
|--------|--------|---------------------|
| **Total Portfolio Value** | $7,673,494 | Complete customer base analysis |
| **Average Customer CLV** | $1,090 | Baseline customer value |
| **Value at Risk** | $125,855 | Potential annual losses |
| **Revenue Concentration** | 42% from top 20% | Customer prioritization insight |

## Quick Start

### Installation
```bash
git clone https://github.com/yourusername/clv-churn-prediction
cd clv-churn-prediction
pip install -r requirements.txt
```

### Run Complete Analysis
```python
# 1. Train the churn prediction model
from src.modeling import ChurnModelPipeline
pipeline = ChurnModelPipeline()
results = pipeline.train_models('data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# 2. Calculate customer lifetime values
from src.clv_calculation import calculate_customer_clv
clv_results = calculate_customer_clv(customer_data)

# 3. Score individual customers
from src.customer_scoring import score_single_customer
customer_score = score_single_customer(customer_data)
```

### View Analysis Results
Navigate through the numbered notebooks to see the complete analysis:
1. **Data Exploration** - Understanding customer patterns
2. **Feature Engineering** - Creating predictive variables  
3. **Model Development** - Building churn prediction models
4. **CLV Analysis** - Calculating customer lifetime value
5. **Customer Segmentation** - Strategic customer grouping
6. **Implementation Strategy** - Actionable business plan

## Project Structure

```
clv-churn-prediction/
├── LICENSE      
├── README.md     
├── requirements.txt
├── gitignore.txt
├── data/
│   ├── raw/                         # Original Telco dataset
│   └── processed/              # Engineered features & segments
├── models/                          # trained models
│   ├── churn_model_xgboost_*.pkl     	# XGBoost models
│   ├── feature_columns_*.pkl         		# Feature definitions
│   └── model_metadata_*.json        		# Model performance metrics
├── notebooks/                     				# Complete analysis pipeline
│   ├── 00_showcase.ipynb             		# Executive summary
│   ├── 01_exploration.ipynb          		# Data exploration & EDA
│   ├── 02_feature_engineering.ipynb  	# Feature creation
│   ├── 03_modeling.ipynb             		# Model development
│   ├── 04_clv.ipynb                  			# CLV analysis
│   ├── 05_customer_segmentation.ipynb 	# Business segmentation
│   └── 06_strategy.ipynb             		# Strategic recommendations
├── src/                          		# Production-ready Python modules
│   ├── feature_engineering.py    # 15 engineered features
│   ├── clv_calculation.py       	# CLV models with discounting
│   ├── modeling.py              	# XGBoost pipeline
│   └── customer_scoring.py      	# Customer risk scoring
```

## Technical Implementation

### Feature Engineering Pipeline
Created 15 predictive features including:
- **Financial Metrics**: Monthly charges, total charges, payment method risk
- **Service Utilization**: Internet type, phone services, streaming services
- **Contract Behavior**: Contract type, tenure patterns, billing preferences
- **Customer Demographics**: Senior status, family structure
- **Engagement Indicators**: Service adoption rates, support usage patterns

### Machine Learning Approach
- **Algorithm**: XGBoost Classifier (best performer among 3 tested models)
- **Performance**: 84.0% AUC score on hold-out test set
- **Validation**: 5-fold cross-validation with consistent performance
- **Features**: 15 engineered variables optimized for business interpretability
- **Training Data**: 5,634 customer records with historical churn outcomes

### Customer Lifetime Value Model
- **Methodology**: Discounted cash flow with retention probability weighting
- **Time Horizon**: Customer-specific based on contract and tenure patterns
- **Risk Adjustment**: Churn probability integrated into CLV calculations
- **Validation**: CLV predictions aligned with historical customer value patterns

## Business Impact Analysis

### Portfolio Risk Assessment
- **Total Customers Analyzed**: 7,043
- **Portfolio Value**: $7,673,494 in total customer lifetime value
- **Risk Concentration**: 316 customers (4.5%) account for $125,855 in potential losses
- **Annual Expected Loss**: $33,806 without intervention

### Customer Segmentation Results
The analysis identified four distinct customer segments:

#### High-Risk, High-Value (Priority 1)
- **Size**: 18 customers requiring immediate attention
- **Characteristics**: High monthly charges, recent service changes, payment issues
- **Recommended Action**: Personal account manager outreach with premium retention offers

#### High-Risk, Low-Value (Priority 2)  
- **Size**: 298 customers
- **Characteristics**: Month-to-month contracts, electronic check payments, minimal services
- **Recommended Action**: Automated retention campaigns with service upgrade incentives

#### Low-Risk, High-Value (Growth Opportunity)
- **Size**: 1,409 customers (top 20% by value)
- **Characteristics**: Long tenure, multiple services, stable payment methods
- **Recommended Action**: Upsell campaigns and loyalty program enrollment

#### Low-Risk, Low-Value (Monitor)
- **Size**: 5,318 customers
- **Characteristics**: Basic service plans, consistent payment history
- **Recommended Action**: Quarterly check-ins and usage optimization

### Implementation Strategy
- **Total Investment Required**: $121,701
- **Expected ROI**: 78% return on investment
- **Payback Period**: 15.4 months
- **6-Month Net Value**: $94,542 in protected and generated revenue
- **Success Metrics**: Customer retention rates, CLV growth, campaign response rates

## Key Strategic Insights

### Revenue Concentration Analysis
- **Pareto Principle Confirmed**: 20% of customers generate 42% of total portfolio value
- **Value Distribution**: Customer CLV ranges from $43 to $4,170 (97x variation)
- **Risk Management Priority**: Focus retention efforts on high-value customer segments

### Churn Pattern Identification
- **Average Churn Risk**: 26.9% across portfolio
- **High-Risk Threshold**: Customers with >50% churn probability need immediate intervention
- **Predictive Indicators**: Contract type, payment method, and service utilization are strongest predictors

### Operational Recommendations
1. **Implement Risk-Based Customer Management**: Allocate resources based on customer value and churn risk
2. **Deploy Predictive Alerts**: Monitor high-value customers for early churn warning signs  
3. **Optimize Service Bundling**: Use CLV analysis to design profitable service packages
4. **Establish Retention Budgets**: Set intervention spending limits based on customer CLV

## Model Validation & Testing

### Performance Validation
- **Cross-Validation**: 5-fold stratified validation ensuring robust performance estimates
- **Feature Importance**: Contract type and payment method emerge as top predictors
- **Business Logic Validation**: Model predictions align with known customer behavior patterns
- **Bias Testing**: Model performance consistent across customer demographic groups

### Business Validation
- **Historical Backtesting**: CLV predictions within 15% of actual customer values
- **Segment Validation**: Customer segments show distinct behavioral and value patterns
- **Strategy Simulation**: ROI projections based on industry retention campaign benchmarks

## Analysis Notebooks

Each notebook contains detailed analysis with executive summaries:

- **Notebook 01**: Exploratory data analysis and customer behavior patterns
- **Notebook 02**: Feature engineering methodology and variable creation
- **Notebook 03**: Model development, comparison, and performance evaluation
- **Notebook 04**: Customer lifetime value calculation and portfolio analysis
- **Notebook 05**: Strategic customer segmentation and targeting framework
- **Notebook 06**: Implementation roadmap with ROI projections and resource planning

## Methodology Highlights

### Data-Driven Approach
- **Comprehensive Analysis**: 7,043 customer records with 20+ variables analyzed
- **Feature Engineering**: Domain expertise applied to create business-relevant predictors
- **Model Selection**: Multiple algorithms tested with XGBoost selected for optimal performance
- **Business Integration**: Technical analysis translated into actionable business strategy

### Validation Framework
- **Statistical Rigor**: Cross-validation and hold-out testing ensure model reliability
- **Business Logic**: Predictions validated against known customer behavior patterns
- **Implementation Ready**: Analysis includes detailed resource requirements and timeline

## Project Outcomes

### Technical Achievements
- **Predictive Model**: 84% AUC score enabling reliable churn prediction
- **Feature Engineering**: 15 business-interpretable variables created from raw data
- **Scalable Analysis**: Modular code structure supporting ongoing model updates
- **Comprehensive Documentation**: Complete analysis pipeline with reproducible results

### Business Value Creation
- **Risk Quantification**: $125,855 in annual value at risk identified and quantified
- **Strategic Framework**: Data-driven customer segmentation replacing intuition-based approaches
- **ROI Optimization**: 78% expected return on targeted retention investments
- **Resource Allocation**: Clear priorities for customer management resource deployment

### Strategic Impact
- **Customer Understanding**: Deep insights into value drivers and churn patterns
- **Competitive Advantage**: Predictive capabilities enabling proactive customer management
- **Operational Efficiency**: Focused interventions replacing broad-based retention efforts
- **Measurable Results**: Clear metrics and timelines for tracking implementation success

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

**This project demonstrates end-to-end data science capabilities: from business problem identification through technical implementation to strategic business impact measurement. The analysis combines machine learning expertise with business acumen to deliver actionable insights and measurable value creation.**