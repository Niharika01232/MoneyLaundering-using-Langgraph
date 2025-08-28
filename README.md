# 🔍 AML Detection System using LangGraph

A sophisticated Anti-Money Laundering (AML) detection system built using the LangGraph framework. This tool leverages graph-based analysis to identify suspicious financial patterns and potential money laundering activities.

## 🏗️ System Architecture

![AML Detection System Architecture](https://github.com/subrata-samanta/Langgraph_AML_Detection/blob/main/graph.png)

The system implements a state-based graph workflow with these key components:

- 📊 **State Management**: [`AMLState`](aml.py) class handling transaction data and analysis results
- 🎯 **Risk Assessment Nodes**:
  - 📄 Document Analysis
  - 🌍 Geographic Risk Assessment
  - 👤 Behavioral Analysis
  - 💰 Crypto Risk Analysis
  - ⚠️ Sanctions Screening
  - 👔 PEP Screening
- 🔄 **Decision Routing**: Smart paths based on risk levels and transaction types

## ✨ Features

### 🔑 Core Functionality
- 📈 Graph-based transaction analysis workflow
- ⚡ Real-time risk scoring and assessment
- 🎯 Multi-factor AML detection:
  - 🌎 Geographic risk assessment
  - 🔍 Behavioral pattern analysis
  - 📝 Document verification
  - 🪙 Cryptocurrency monitoring
  - 👥 PEP screening
  - 🚫 Sanctions checking

### 🚀 Advanced Capabilities
- 📑 Automated SAR generation
- 🔍 Enhanced due diligence workflows
- 🎯 Risk-based routing
- 📄 Document analysis using LLM
- ⚙️ Configurable risk thresholds

## 🛠️ Setup

1. Install dependencies:
```sh
pip install -r requirements.txt
```

2. Set environment variables (optional to enable LLM analysis):
```sh
export GOOGLE_API_KEY=your_api_key_here   # or OPENAI_API_KEY=... or GROQ_API_KEY=...
```

3. Prepare data:
- Ensure `sample_cases.json` is present (provided)

## 💻 Usage

Programmatic usage snippet:
```python
from aml_langgraph import run_analysis

transaction = {
    "amount": 9500,
    "origin_country": "US",
    "destination_country": "CA",
    "parties": ["retail_chain_inc"],
}
customer = {"name": "James Smith", "account_age_days": 120, "transaction_history": []}

result = run_analysis(transaction, customer)
print(result)
```

Command-line to run the full sample set:
```sh
python3 aml_langgraph.py
```

## 👮 Police Usage (Batch, Audit-Friendly)

We provide a CLI tailored for law enforcement workflows.

- Run all cases and produce per-case JSON plus a CSV summary:
```sh
python3 police_cli.py --cases sample_cases.json --outdir police_reports --summary summary.csv
```

- Outputs:
  - Per-case JSON under `police_reports/`, file names include index and scenario
  - `police_reports/summary.csv` containing:
    - `run_id`, `run_timestamp`, `case_index`, `scenario`
    - `risk_score`, `decision_path`, `reporting_status`, `case_id`, `pep_status`

- Notes:
  - If `GOOGLE_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` is set, document analysis uses an LLM
  - Without keys, the system runs in mock mode for LLM parts

## ⚙️ Configuration

Customize risk parameters:
- 🌍 High-risk countries
- 💰 Tax haven jurisdictions
- ⚠️ Sanctioned entities
- 🕸️ Darknet identifiers
- 📊 Risk scoring weights

Edit in the [configuration section](aml.py).

## 📊 Output

Generated analysis includes:
- 📈 Risk scores (0-100)
- 🔄 Decision path visualization
- ⚠️ Triggered alerts
- 🤖 LLM analysis results
- 📝 SAR status
- 👥 Review requirements

## 🤝 Contributing

1. Fork repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Submit Pull Request

## 📄 License

MIT License
