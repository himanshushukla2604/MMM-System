# MMM System Documentation

## 1. Project Overview

The **MMM (Marketing Mix Modeling) System** is a sophisticated application designed for advanced marketing analytics. It leverages artificial intelligence and machine learning to analyze marketing data, attribute conversions, and provide strategic recommendations for budget allocation.

Key features include:
- **Multi-Channel Attribution**: Analyzes data from digital (Google, Facebook, LinkedIn) and traditional (TV, Radio) channels.
- **AI-Driven Modeling**: Uses an intelligent agent (powered by **LangGraph** and **Groq**) to select and run the best statistical models (Ridge, Lasso, XGBoost, Bayesian).
- **Agentic Workflow**: An adaptive workflow that analyzes data, executes models, evaluates results, and refines strategies automatically.
- **Interactive Dashboard**: A React-based frontend for data visualization and interaction.

---

## 2. Architecture

The application follows a modern, decoupled architecture:

```mermaid
graph TD
    User[User] -->|Interact| Frontend[Frontend (React)]
    Frontend -->|API Requests| API[Backend API (FastAPI)]
    
    subgraph "Backend Services"
        API -->|Orchestrate| Agent[AI Agent (LangGraph)]
        API -->|Query/Update| DB[(SQLite Database)]
        
        Agent -->|Analyze| MMMLib[MMM Models Library]
        Agent -->|Reasoning| LLM[Groq LLM API]
        
        MMMLib -->|Train/Predict| Scikit[Scikit-Learn / XGBoost]
    end
    
    subgraph "Data Storage"
        DB -->|Store| Tables[Companies, Campaigns, Channels, Data, Models]
    end
```

### Components:
1.  **Frontend (React)**: User interface for uploading data, visualizing analytics, and viewing AI recommendations.
2.  **Backend API (FastAPI)**: Serves as the central gateway, handling requests, managing the database, and triggering the AI agent.
3.  **Database (SQLite + SQLAlchemy)**: Stores structured data including company profiles, campaign data, daily targets, and trained models.
4.  **AI Orchestrator (LangGraph)**: Manages the complex workflow of data analysis, model selection, execution, and evaluation.
5.  **MMM Models**: A suite of statistical and machine learning models (Ridge, Lasso, XGBoost, Bayesian) for regression analysis.

---

## 3. Directory Structure

(Note: `test/` directory is excluded as per request)

```
MMM-System/
├── agencies/             # AI Agent Logic
│   ├── mmm_orchestrator.py  # Main LangGraph workflow definition
│   └── mmm_models.py        # Implementation of statistical models (Ridge, Lasso, XGBoost)
├── api/                  # Backend API
│   └── main.py              # FastAPI application entry point
├── database/             # Data Layer
│   └── models.py            # SQLAlchemy database schema and manager
├── frontend/             # Frontend Application
│   ├── public/              # Static assets
│   └── src/                 # React source code
├── .env                  # Environment variables
└── .gitignore            # Git ignore rules
```

---

## 4. Key Components Detail

### 4.1 AI Agent Orchestrator (`agents/mmm_orchestrator.py`)
This is the "brain" of the system. It uses **LangGraph** to define a stateful workflow:

1.  **Data Analysis Node**: Fetches data from SQL, computes summary statistics (correlation, volume), and asks the LLM for a modeling strategy.
2.  **Model Execution Node**: Runs the specific models (e.g., Ridge, XGBoost) requested by the agent.
3.  **Evaluation Node**: Analyzes model performance (R², MAPE) and computes "Confidence Scores" and "Channel Scalability" metrics.
4.  **Refinement Node**: If results are unsatisfactory, the agent plans a second iteration with different models or parameters.
5.  **Recommendation Node**: Generates a final business report with executive summaries and budget reallocation advice.

### 4.2 MMM Models Library (`agents/mmm_models.py`)
Contains the implementation of regression models:
-   **Ridge Regression**: Linear model with L2 regularization, good for handling multicollinearity.
-   **Lasso Regression**: Linear model with L1 regularization, performs feature selection.
-   **XGBoost**: Gradient boosting decision trees, captures non-linear relationships.
-   **Bayesian MMM**: (Implemented via BayesianRidge) Provides uncertainty quantification.

### 4.3 Database Schema (`database/models.py`)
The data model is designed for flexibility:
-   **Company**: The client entity.
-   **Campaign**: Wrapper for marketing initiatives.
-   **Channel**: Definition of marketing channels (e.g., "Google Search", "TV"). Supports metadata like `has_impressions` and `has_clicks`.
-   **CampaignData**: The main fact table storing daily metrics (`spend`, `impressions`, `clicks`, `conversions`) per channel.
-   **DailyTarget**: Stores the target variable (e.g., total conversions/sales) to be predicted.
-   **MMMModel**: Stores trained model artifacts, coefficients, attribution results, and performance metrics.

### 4.4 Backend API (`api/main.py`)
Exposes REST endpoints:
-   `POST /api/upload/media`: Uploads CSV data for media spend and metrics.
-   `POST /api/upload/target`: Uploads CSV data for the target variable (conversions).
-   `POST /api/mmm/run-agentic`: Triggers the full AI analysis workflow.
-   `GET /api/mmm/results/{company_id}`: Retrieves the latest model results.
-   `GET /api/analytics/summary/{company_id}`: Provides raw data summaries for the dashboard.

---

## 5. Core Workflows

### 5.1 Data Ingestion
1.  User uploads a **Media CSV** (Date, Channel, Spend, Impressions, Clicks).
2.  System validates columns and automatically creates new `Channel` entities if they don't exist.
3.  User uploads a **Target CSV** (Date, Conversions).
4.  Data is linked via `Company ID` and stored in `CampaignData` and `DailyTarget` tables.

### 5.2 Agentic Analysis Process
1.  **Start**: API receives a request to run analysis for a company.
2.  **Aggregator**: Backend aggregates daily spend per channel and aligns it with daily targets.
3.  **Agent Initialization**: The LangGraph workflow starts.
4.  **Strategy**: The Agent reviews data quality and correlations to suggest a model type.
5.  **Execution & Evaluation**: Models are trained. The agent critiques the results (e.g., "R² is too low" or "Coefficients are negative").
    -   *loop*: If needed, the agent retries with a different approach.
6.  **Finalization**: The best model is selected, saved to the database (marked as `is_active`), and a textual business report is generated.
7.  **Response**: The frontend receives the full analysis, including the "Best Model" and strategic insights.

---

## 6. Technology Stack

-   **Language**: Python 3.9+
-   **Web Framework**: FastAPI
-   **Database**: SQLite (SQLAlchemy ORM)
-   **AI Framework**: LangGraph + LangChain
-   **LLM Provider**: Groq (Llama-3 models)
-   **Data Science**: Pandas, NumPy, Scikit-Learn, XGBoost
-   **Frontend**: React (presumed based on directory structure)
