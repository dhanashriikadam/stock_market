# Requirements Document

## Introduction

This document defines the requirements for the **Stock Market & Customer ML Platform** — an advanced machine learning system that combines stock market forecasting with customer segmentation and behavior prediction to deliver personalized financial recommendations.

The platform builds on an existing Streamlit skeleton and addresses key gaps: replacing the current LinearRegression forecaster with LSTM and Prophet models, adding DBSCAN and Hierarchical Clustering alongside K-Means, fixing the broken `visualization.py` module, introducing real data ingestion, model evaluation tracking, continuous learning, and export/reporting capabilities.

The system is intended for financial analysts and investment advisors who need data-driven insights combining market trends with customer risk profiles.

---

## Glossary

- **Platform**: The Stock Market & Customer ML Platform as a whole.
- **Forecasting_Engine**: The subsystem responsible for predicting future stock prices using time-series and deep learning models.
- **LSTM_Model**: A Long Short-Term Memory recurrent neural network used for sequential stock price prediction.
- **Prophet_Model**: Facebook's open-source time-series forecasting model used as an ensemble component.
- **Segmentation_Engine**: The subsystem responsible for grouping customers into behavioral segments using clustering algorithms.
- **KMeans_Model**: The K-Means clustering algorithm implementation within the Segmentation_Engine.
- **Hierarchical_Model**: The Hierarchical (Agglomerative) Clustering algorithm implementation within the Segmentation_Engine.
- **DBSCAN_Model**: The Density-Based Spatial Clustering of Applications with Noise algorithm implementation within the Segmentation_Engine.
- **Integration_Layer**: The subsystem that correlates market forecasts with customer segments to produce personalized recommendations.
- **Recommendation_Engine**: The component within the Integration_Layer that generates actionable investment recommendations.
- **Visualization_Module**: The subsystem providing all Plotly-based chart rendering functions, separate from the Streamlit application entry point.
- **Dashboard**: The Streamlit web application (`app.py`) that presents all platform capabilities through an interactive UI.
- **Data_Pipeline**: The subsystem responsible for ingesting, validating, and preprocessing both stock market data and customer data.
- **Model_Registry**: The persistent store of trained model artifacts, metadata, and evaluation metrics.
- **Evaluation_Tracker**: The component that computes, stores, and surfaces model performance metrics.
- **Continuous_Learner**: The component that retrains or fine-tunes models on new data without full retraining from scratch.
- **Customer**: A financial services end-user whose behavioral data is used for segmentation and recommendation.
- **Segment**: A named cluster of customers sharing similar behavioral and financial characteristics (e.g., Conservative, Moderate, Aggressive).
- **Risk_Profile**: A structured representation of a customer's risk tolerance, investment horizon, and financial capacity.
- **Ticker**: A stock exchange symbol identifying a publicly traded security (e.g., AAPL, MSFT).
- **Forecast_Horizon**: The number of future business days for which price predictions are generated.
- **Sequence_Length**: The number of historical time steps used as input to the LSTM_Model (default: 60 trading days).
- **Scaler**: A fitted MinMaxScaler or StandardScaler instance used to normalize model inputs and outputs.
- **Round_Trip**: The property that serializing then deserializing a data object produces an equivalent object.

---

## Requirements

---

### Requirement 1: LSTM-Based Stock Price Forecasting

**User Story:** As a financial analyst, I want the platform to forecast stock prices using an LSTM deep learning model, so that I can obtain more accurate non-linear predictions than a simple linear trend.

#### Acceptance Criteria

1. WHEN a Ticker and Forecast_Horizon are provided, THE Forecasting_Engine SHALL train or load an LSTM_Model and return a sequence of predicted closing prices equal in length to the Forecast_Horizon.
2. WHEN the LSTM_Model is trained, THE Forecasting_Engine SHALL use a Sequence_Length of 60 trading days as the default input window.
3. WHEN stock price data is scaled before LSTM training, THE Forecasting_Engine SHALL apply a MinMaxScaler fitted only on the training split to prevent data leakage.
4. WHEN the LSTM_Model produces predictions on scaled data, THE Forecasting_Engine SHALL inverse-transform the predictions using the same fitted Scaler before returning price values.
5. FOR ALL valid stock price sequences, encoding then decoding through the Scaler SHALL produce values within 0.01% of the original values (round-trip property).
6. IF the requested Ticker has fewer than 120 trading days of historical data available, THEN THE Forecasting_Engine SHALL return an error message stating the minimum data requirement.
7. WHEN a trained LSTM_Model artifact exists in the Model_Registry for the requested Ticker, THE Forecasting_Engine SHALL load the saved model rather than retraining from scratch.

---

### Requirement 2: Prophet Time-Series Forecasting

**User Story:** As a financial analyst, I want the platform to also use Prophet for forecasting, so that I can benefit from automatic seasonality detection and trend changepoint analysis.

#### Acceptance Criteria

1. WHEN a Ticker and Forecast_Horizon are provided, THE Forecasting_Engine SHALL generate a forecast using the Prophet_Model in addition to the LSTM_Model.
2. WHEN the Prophet_Model is fitted, THE Forecasting_Engine SHALL include weekly and yearly seasonality components.
3. WHEN both LSTM_Model and Prophet_Model forecasts are available, THE Forecasting_Engine SHALL produce an ensemble prediction by computing the weighted average of both forecasts, with configurable weights defaulting to 0.6 (LSTM) and 0.4 (Prophet).
4. WHEN the Prophet_Model generates a forecast, THE Forecasting_Engine SHALL include upper and lower confidence interval bounds alongside the point estimate.
5. IF the Prophet_Model fitting fails due to insufficient data or convergence error, THEN THE Forecasting_Engine SHALL fall back to the LSTM_Model forecast and log a warning identifying the failure reason.

---

### Requirement 3: Stock Data Ingestion and Caching

**User Story:** As a developer, I want the platform to fetch and cache real stock data from yfinance, so that repeated requests do not incur unnecessary network calls and the data remains fresh.

#### Acceptance Criteria

1. WHEN stock data is requested for a Ticker, THE Data_Pipeline SHALL fetch historical OHLCV data from yfinance for the specified period (default: 5 years).
2. WHEN fetched stock data is stored to disk, THE Data_Pipeline SHALL save it as a CSV file named `data/{ticker}_stock_data.csv` so that multiple tickers can be cached independently.
3. WHEN a cached stock data file exists and is less than 24 hours old, THE Data_Pipeline SHALL load from the cache without making a network request.
4. WHEN a cached stock data file is 24 hours old or older, THE Data_Pipeline SHALL refresh the data from yfinance and overwrite the cache.
5. IF a yfinance network request fails, THEN THE Data_Pipeline SHALL return the most recently cached data if available, and raise a descriptive error if no cache exists.
6. WHEN stock data is loaded, THE Data_Pipeline SHALL validate that the DataFrame contains at minimum the columns `Date` and `Close` with no null values in those columns.
7. IF the loaded stock data contains null values in the `Close` column, THEN THE Data_Pipeline SHALL forward-fill missing values and log the number of rows affected.

---

### Requirement 4: Customer Data Ingestion

**User Story:** As a data engineer, I want the platform to support loading real customer data from CSV files in addition to generating synthetic data, so that the system can operate on actual customer records.

#### Acceptance Criteria

1. WHEN a CSV file is provided at a configurable path, THE Data_Pipeline SHALL load customer records from that file and validate the schema.
2. WHEN customer data is loaded, THE Data_Pipeline SHALL verify that the following columns are present: `customer_id`, `age`, `income`, `investment_amount`, `transaction_frequency`, `past_returns`, and `risk_tolerance`.
3. IF any required column is missing from the loaded customer data, THEN THE Data_Pipeline SHALL raise a descriptive error listing the missing column names.
4. WHEN no external customer data file is provided, THE Data_Pipeline SHALL generate 1000 synthetic customer records using the existing random seed (42) to ensure reproducibility.
5. WHEN customer data is loaded or generated, THE Data_Pipeline SHALL encode the `risk_tolerance` field into a numeric `risk_score` column using the mapping `{Low: 0, Medium: 1, High: 2}`.
6. WHEN customer data contains income or investment_amount values below zero, THE Data_Pipeline SHALL replace those values with zero and log the number of records corrected.

---

### Requirement 5: Multi-Algorithm Customer Segmentation

**User Story:** As a data scientist, I want the platform to support K-Means, Hierarchical Clustering, and DBSCAN algorithms for customer segmentation, so that I can compare clustering approaches and choose the most appropriate one for the data.

#### Acceptance Criteria

1. WHEN the Segmentation_Engine is invoked, THE Segmentation_Engine SHALL support three algorithm modes: `kmeans`, `hierarchical`, and `dbscan`, selectable via a configuration parameter.
2. WHEN the `kmeans` mode is selected, THE KMeans_Model SHALL cluster customers into a configurable number of clusters (default: 3) using the features `age`, `income`, `risk_score`, `investment_amount`, `transaction_frequency`, and `past_returns`.
3. WHEN the `hierarchical` mode is selected, THE Hierarchical_Model SHALL cluster customers using Ward linkage and a configurable number of clusters (default: 3).
4. WHEN the `dbscan` mode is selected, THE DBSCAN_Model SHALL cluster customers using configurable `eps` (default: 0.5) and `min_samples` (default: 5) parameters, and SHALL assign outlier customers to a segment named `Unclassified`.
5. WHEN any clustering algorithm is trained, THE Segmentation_Engine SHALL apply StandardScaler normalization to all input features before fitting, using a Scaler fitted only on the training data.
6. WHEN a clustering model is trained, THE Segmentation_Engine SHALL assign human-readable segment labels (`Conservative`, `Moderate`, `Aggressive`) to clusters based on the mean `risk_score` of each cluster in ascending order.
7. WHEN a new customer record is provided for prediction, THE Segmentation_Engine SHALL apply the saved Scaler before predicting the cluster, ensuring consistent feature scaling.
8. FOR ALL customer records, applying the Segmentation_Engine predict function twice in succession SHALL return the same segment label (idempotence property).

---

### Requirement 6: Model Evaluation and Metrics Tracking

**User Story:** As a data scientist, I want the platform to compute and store model evaluation metrics after each training run, so that I can track model quality over time and detect degradation.

#### Acceptance Criteria

1. WHEN the LSTM_Model or Prophet_Model training completes, THE Evaluation_Tracker SHALL compute Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE) on a held-out test split of 20% of the historical data.
2. WHEN clustering model training completes, THE Evaluation_Tracker SHALL compute the Silhouette Score and Davies-Bouldin Index for the fitted clusters.
3. WHEN evaluation metrics are computed, THE Evaluation_Tracker SHALL persist the metrics to `models/evaluation_metrics.json`, appending a new entry with the model name, algorithm, Ticker (for forecasting models), timestamp, and metric values.
4. WHEN the Dashboard loads, THE Dashboard SHALL display the most recent evaluation metrics for each active model in a dedicated "Model Performance" section.
5. IF the LSTM_Model MAPE on the test split exceeds 15%, THEN THE Evaluation_Tracker SHALL display a warning in the Dashboard indicating that forecast accuracy is below the acceptable threshold.
6. IF the Silhouette Score for a clustering model falls below 0.2, THEN THE Evaluation_Tracker SHALL display a warning in the Dashboard indicating that cluster separation is poor.

---

### Requirement 7: Visualization Module

**User Story:** As a developer, I want a dedicated `visualization.py` module that contains only chart-rendering functions, so that the Dashboard can import and use them without duplicating application logic.

#### Acceptance Criteria

1. THE Visualization_Module SHALL export a `plot_stock_forecast` function that accepts historical price data, predicted prices, future dates, and optional confidence intervals, and returns a Plotly Figure object.
2. THE Visualization_Module SHALL export a `plot_customer_segments` function that accepts a customer DataFrame with a `segment` column and returns a Plotly Figure object showing a 2D scatter plot of the clusters.
3. THE Visualization_Module SHALL export a `plot_model_metrics` function that accepts the evaluation metrics history and returns a Plotly Figure object showing metric trends over time.
4. THE Visualization_Module SHALL export a `plot_segment_distribution` function that accepts a customer DataFrame and returns a Plotly Figure object showing the count and percentage of customers per segment.
5. WHEN `visualization.py` is imported, THE Visualization_Module SHALL not execute any Streamlit commands, application setup, or data loading side effects.
6. WHEN `plot_stock_forecast` is called with confidence interval data, THE Visualization_Module SHALL render the upper and lower bounds as a shaded region around the forecast line.

---

### Requirement 8: Personalized Recommendation Engine

**User Story:** As an investment advisor, I want the platform to generate personalized investment recommendations by correlating a customer's segment and risk profile with the current market forecast, so that I can provide data-driven advice tailored to each customer.

#### Acceptance Criteria

1. WHEN a customer's Segment and the current market Forecast_Horizon are provided, THE Recommendation_Engine SHALL generate a recommendation that includes: recommended action (BUY / HOLD / REDUCE / MONITOR), suggested allocation amount, and a plain-language rationale.
2. WHEN the forecast trend is upward and the customer Segment is `Aggressive`, THE Recommendation_Engine SHALL recommend a BUY action with an allocation of up to 20% of the customer's `investment_amount`.
3. WHEN the forecast trend is downward and the customer Segment is `Conservative`, THE Recommendation_Engine SHALL recommend a HOLD or REDUCE action with a rationale referencing the negative forecast trend.
4. WHEN the forecast trend is upward and the customer Segment is `Moderate`, THE Recommendation_Engine SHALL recommend a BUY action with an allocation of up to 10% of the customer's `investment_amount`.
5. WHEN the forecast confidence interval is wide (upper bound minus lower bound exceeds 10% of the point estimate), THE Recommendation_Engine SHALL append a high-uncertainty disclaimer to the recommendation rationale.
6. WHEN recommendations are generated for all customers, THE Recommendation_Engine SHALL return a DataFrame containing columns: `customer_id`, `segment`, `forecast_trend`, `recommended_action`, `allocation_amount`, and `rationale`.
7. FOR ALL customers with identical Segment and forecast inputs, THE Recommendation_Engine SHALL produce identical recommended actions (determinism property).

---

### Requirement 9: Continuous Learning

**User Story:** As a platform operator, I want the forecasting models to update incrementally as new stock data becomes available, so that predictions remain current without requiring full retraining from scratch.

#### Acceptance Criteria

1. WHEN new stock data is available for a Ticker that has an existing trained LSTM_Model, THE Continuous_Learner SHALL fine-tune the existing model on the new data for a configurable number of epochs (default: 5) rather than retraining from scratch.
2. WHEN the Continuous_Learner fine-tunes a model, THE Continuous_Learner SHALL preserve the original model weights as a backup in the Model_Registry before overwriting with the updated weights.
3. WHEN fine-tuning completes, THE Evaluation_Tracker SHALL recompute and persist evaluation metrics for the updated model.
4. IF the updated model's MAPE is more than 5 percentage points worse than the backup model's MAPE, THEN THE Continuous_Learner SHALL automatically restore the backup model and log a rollback event.
5. WHILE a model fine-tuning job is in progress, THE Dashboard SHALL display a status indicator showing that the model is being updated and predictions may be temporarily unavailable.

---

### Requirement 10: Interactive Dashboard

**User Story:** As an end user, I want an interactive Streamlit dashboard with clearly separated tabs for forecasting, segmentation, and recommendations, so that I can explore all platform capabilities from a single interface.

#### Acceptance Criteria

1. THE Dashboard SHALL present three primary tabs: "Stock Forecasting", "Customer Segmentation", and "Personalized Recommendations".
2. WHEN the user enters a Ticker symbol in the sidebar, THE Dashboard SHALL update the stock forecast chart and recommendation outputs to reflect the selected Ticker.
3. WHEN the user adjusts the Forecast_Horizon slider (range: 7 to 90 days), THE Dashboard SHALL update the forecast chart and predicted price display without requiring a full page reload.
4. WHEN the user selects a clustering algorithm from the sidebar, THE Dashboard SHALL re-render the customer segment chart using the selected algorithm's results.
5. WHEN the user submits a new customer profile via the input form, THE Dashboard SHALL display the predicted segment and a personalized recommendation within 3 seconds.
6. WHEN the user clicks "Retrain Models", THE Dashboard SHALL trigger model retraining for all active models and display a progress indicator until training completes.
7. IF a model artifact is missing when the Dashboard loads, THEN THE Dashboard SHALL display a clear error message instructing the user to run `train_models.py` before launching the application.

---

### Requirement 11: Export and Reporting

**User Story:** As a financial analyst, I want to export forecasts, customer segments, and recommendations to CSV and PDF, so that I can share results with stakeholders outside the platform.

#### Acceptance Criteria

1. WHEN the user clicks "Export Forecast" in the Stock Forecasting tab, THE Dashboard SHALL generate a CSV file containing the forecast dates and predicted prices and trigger a browser download.
2. WHEN the user clicks "Export Segments" in the Customer Segmentation tab, THE Dashboard SHALL generate a CSV file containing all customer records with their assigned segment labels and trigger a browser download.
3. WHEN the user clicks "Export Recommendations" in the Personalized Recommendations tab, THE Dashboard SHALL generate a CSV file containing the full recommendations DataFrame and trigger a browser download.
4. WHEN any export is triggered, THE Dashboard SHALL include a timestamp in the exported filename in the format `YYYYMMDD_HHMMSS` to prevent overwriting previous exports.
5. IF an export operation fails due to a file system error, THEN THE Dashboard SHALL display an error message identifying the failure and SHALL NOT leave a partial file on disk.

---

### Requirement 12: Model Persistence and Registry

**User Story:** As a developer, I want all trained models and their metadata to be saved in a structured registry, so that the platform can reload models across sessions without retraining.

#### Acceptance Criteria

1. WHEN any model is trained, THE Model_Registry SHALL save the model artifact to the `models/` directory using a filename that includes the model type, algorithm, and Ticker (for forecasting models), e.g., `models/lstm_AAPL.h5` or `models/kmeans_segmentation.pkl`.
2. WHEN any model is trained, THE Model_Registry SHALL save a corresponding metadata JSON file at `models/{model_name}_metadata.json` containing: training timestamp, number of training samples, hyperparameters used, and the most recent evaluation metrics.
3. WHEN the platform starts, THE Model_Registry SHALL scan the `models/` directory and report which models are available and their training timestamps.
4. WHEN a Scaler is fitted during model training, THE Model_Registry SHALL save the Scaler artifact alongside the model so that inference uses the same normalization parameters as training.
5. FOR ALL model artifacts saved and then loaded from the Model_Registry, the loaded model SHALL produce identical predictions to the original model for the same input data (round-trip property).

---

### Requirement 13: Data Preprocessing Pipeline

**User Story:** As a data engineer, I want a clean, reusable preprocessing pipeline that prepares both stock and customer data for all model types, so that data preparation logic is not duplicated across modules.

#### Acceptance Criteria

1. THE Data_Pipeline SHALL export a `preprocess_stock_for_lstm` function that accepts a stock price DataFrame and a Sequence_Length, and returns scaled input sequences `X`, target values `y`, and the fitted Scaler.
2. WHEN `preprocess_stock_for_lstm` is called, THE Data_Pipeline SHALL split the data into 80% training and 20% test sets before fitting the Scaler, fitting the Scaler only on the training portion.
3. THE Data_Pipeline SHALL export a `preprocess_customers` function that accepts a customer DataFrame and returns a scaled feature matrix and the fitted StandardScaler.
4. WHEN `preprocess_customers` is called, THE Data_Pipeline SHALL apply StandardScaler normalization to the features `age`, `income`, `risk_score`, `investment_amount`, `transaction_frequency`, and `past_returns`.
5. FOR ALL valid stock price DataFrames, calling `preprocess_stock_for_lstm` and then inverse-transforming the scaled `y` values SHALL recover the original closing prices within floating-point precision (round-trip property).
6. IF the input DataFrame to `preprocess_stock_for_lstm` contains fewer rows than twice the Sequence_Length, THEN THE Data_Pipeline SHALL raise a ValueError with a message stating the minimum required number of rows.
