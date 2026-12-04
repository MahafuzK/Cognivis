# Cognivis -- Intelligent Business Data Platform

Cognivis is a semi-automated, industry-adaptive business intelligence
platform that transforms raw business datasets into actionable insights.
Users can upload CSV or Excel files, review automatically detected data
characteristics, explore analytics, train machine-learning models,
understand predictions, segment customers, and ask questions about their
data using an AI-powered business assistant.

## Live Application

-   **Frontend:** https://cognivis-frontend.onrender.com
-   **Backend API:** Configure the deployed API URL in the application
    environment.
-   **API documentation:** Available at the deployed backend's `/docs`
    endpoint.

> The free hosting instance may spin down after inactivity, so the first
> request can take longer to respond.

## Project Highlights

-   **Industry-aware ingestion:** Profiles uploaded data and estimates
    its industry and column roles.
-   **Human-in-the-loop review:** Users can inspect the prepared dataset
    and approve or reject it.
-   **Business analytics:** Generates descriptive statistics,
    visualizations, correlations, and automatic insights.
-   **Machine-learning studio:** Trains and compares classification
    models using a selected target column.
-   **Customer risk predictions:** Displays predicted churn
    probabilities and risk categories for customers.
-   **Explainable AI:** Uses SHAP to show global feature contributions
    and individual prediction explanations.
-   **Business recommendations:** Converts model explanations into
    rule-based suggested actions.
-   **Customer segmentation:** Uses clustering to group records and
    presents cluster profiles.
-   **AI Business Assistant:** Lets users ask natural-language questions
    about the uploaded dataset.

## Application Workflow

1.  Upload a CSV or Excel dataset.
2.  Profile the data and detect likely industry and column categories.
3.  Review cleaning and classification results; approve or reject the
    dataset.
4.  Explore business analytics, distributions, correlations, and
    generated insights.
5.  Select a target column and train supported machine-learning models.
6.  Inspect model evaluation and customer-level risk predictions.
7.  Explore SHAP explanations and suggested business actions.
8.  Run customer segmentation and inspect cluster profiles.
9.  Ask the AI Business Assistant questions about the dataset.

## Architecture

``` text
                         Cognivis
                            |
             +--------------+--------------+
             |                             |
        Streamlit UI                    FastAPI
      (frontend/)                      (backend/)
             |                             |
             +-------- REST API -----------+
                            |
       +--------------------+--------------------+
       |                    |                    |
   Ingestion             Analytics          ML Engine
       |                    |                    |
 Profiling, cleaning   EDA and insights   Training/evaluation
 classification                              predictions
       |                                         |
 Human review                              SHAP explanations
                                                 |
                                      Business recommendations
       |
       +--------------------+
                            |
                   Customer segmentation
                            |
                    AI Business Assistant
                            |
                 Intent → validated analysis
                   → natural-language answer
```

## Technology Stack

  Layer                         Technologies
  ----------------------------- ------------------------------
  Frontend                      Python, Streamlit
  Backend                       Python, FastAPI
  Data processing               Pandas, NumPy
  Visualization and analytics   Plotly, statistical analysis
  Machine learning              Scikit-learn, XGBoost
  Explainable AI                SHAP
  Clustering                    Scikit-learn K-Means
  AI assistant                  OpenAI API
  API communication             REST, Requests
  Deployment                    Render

## Machine-Learning Models

The model training workflow supports comparison of:

-   Logistic Regression
-   Decision Tree
-   Random Forest
-   XGBoost
-   Support Vector Machine (SVM)

Evaluation includes classification metrics and cross-validation. Model
quality depends on the dataset, target definition, class balance, and
available records. Results should be interpreted in that context; a
successful training run does not guarantee production-grade predictive
performance.

## Repository Structure

``` text
Cognivis/
├── backend/
│   ├── main.py
│   ├── routes/
│   └── services/
├── frontend/
│   ├── app.py
│   ├── components/
│   └── utils/
├── src/
│   ├── ingestion/
│   ├── analysis/
│   ├── ml/
│   ├── segmentation/
│   ├── recommendations/
│   └── assistant/
├── tests/
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/MahafuzK/Cognivis.git
cd Cognivis
```

### 2. Create and activate a virtual environment

``` bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

``` env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
```

Keep `.env` out of version control. Never commit API keys or private
datasets.

### 5. Start the backend

``` bash
uvicorn backend.main:app --reload --port 8000
```

The API documentation is available at `http://127.0.0.1:8000/docs`.

### 6. Start the frontend

In a second terminal, activate the virtual environment and run:

``` bash
PYTHONPATH=. streamlit run frontend/app.py
```

The Streamlit application will be available at `http://localhost:8501`.

## Data and Model Considerations

-   Cognivis is designed to work with different business datasets, but
    the usefulness of industry detection and analytics depends on the
    columns and data quality supplied.
-   Churn prediction requires a meaningful target column with usable
    labels.
-   Small or imbalanced datasets can produce unstable evaluation
    metrics.
-   Customer-level model scores are estimates, not guarantees of future
    behaviour.
-   Clustering quality should be assessed using evaluation metrics and
    domain context; clusters are not automatically meaningful business
    segments.
-   SHAP explanations describe model behaviour and do not establish
    causation.
-   AI-generated answers and recommendations should be reviewed before
    being used for business decisions.

## Screenshots

## 📸 Application Screenshots

### 1. Data Ingestion & Preparation
![Screenshot 1](docs/screenshots/cognivis_01.png)
![Screenshot 2](docs/screenshots/cognivis_02.png)
![Screenshot 3](docs/screenshots/cognivis_03.png)

### 2. Business Analytics
![Screenshot 4](docs/screenshots/cognivis_04.png)
![Screenshot 5](docs/screenshots/cognivis_05.png)

### 3. Machine Learning & Predictions
![Screenshot 6](docs/screenshots/cognivis_06.png)
![Screenshot 7](docs/screenshots/cognivis_07.png)

### 4. Explainability & Recommendations
![Screenshot 8](docs/screenshots/cognivis_08.png)
![Screenshot 9](docs/screenshots/cognivis_09.png)

### 5. Customer Segmentation
![Screenshot 10](docs/screenshots/cognivis_10.png)
![Screenshot 11](docs/screenshots/cognivis_11.png)

### 6. AI Business Assistant
![Screenshot 12](docs/screenshots/cognivis_12.png)
![Screenshot 13](docs/screenshots/cognivis_13.png)

## Future Scope

Potential future improvements include broader industry-specific
validation, stronger evaluation on larger real-world datasets,
persistent storage, authentication, background model training, and
richer report exports.

## Author

**Mahafuz Khot**

-   GitHub: [MahafuzK](https://github.com/MahafuzK)

------------------------------------------------------------------------

*Built as an end-to-end business intelligence and machine-learning
platform.*
