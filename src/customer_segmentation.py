import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Paths
DATA_PATH = "data/customer_data.csv"
MODELS_DIR = "models"
KMEANS_PATH = os.path.join(MODELS_DIR, "kmeans_segmentation.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

def train_kmeans():
    """Train K-Means model and save both model + scaler"""
    if not os.path.exists("data"):
        os.makedirs("data")
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    df = pd.read_csv(DATA_PATH)
    
    features = ['age', 'income', 'risk_score', 'investment_amount', 
                'transaction_frequency', 'past_returns']
    
    X = df[features].copy()
    
    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train KMeans (fixed n_init warning)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    
    # Assign clusters and meaningful segment names
    df['cluster'] = kmeans.labels_
    cluster_map = {0: 'Conservative', 1: 'Moderate', 2: 'Aggressive'}
    df['segment'] = df['cluster'].map(cluster_map)
    
    # Save both model and scaler
    joblib.dump(kmeans, KMEANS_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    # Save updated customer data with segments
    df.to_csv(DATA_PATH, index=False)
    
    print("✅ K-Means model and Scaler trained and saved successfully!")
    print(f"   - Model saved at: {KMEANS_PATH}")
    print(f"   - Scaler saved at: {SCALER_PATH}")
    
    return df


def predict_customer_segment(new_customer: dict):
    """Predict segment for a new customer (fixed scaler issue)"""
    if not os.path.exists(KMEANS_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Models not found. Please run train_kmeans() first.")
    
    # Load model and scaler
    kmeans = joblib.load(KMEANS_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    features = ['age', 'income', 'risk_score', 'investment_amount', 
                'transaction_frequency', 'past_returns']
    
    # Convert input to DataFrame
    X_new = pd.DataFrame([new_customer])[features]
    
    # Scale using the saved scaler (this was the main bug)
    X_new_scaled = scaler.transform(X_new)
    
    # Predict cluster
    cluster = kmeans.predict(X_new_scaled)[0]
    
    # Map to segment name
    segments = ['Conservative', 'Moderate', 'Aggressive']
    predicted_segment = segments[cluster]
    
    return predicted_segment


# Optional: Quick test function
if __name__ == "__main__":
    # For testing
    df = train_kmeans()
    print("\nSample segments:\n", df[['customer_id', 'segment']].head())
    
    # Test prediction
    test_customer = {
        'age': 35,
        'income': 75000,
        'risk_score': 1,
        'investment_amount': 8000,
        'transaction_frequency': 12,
        'past_returns': 10
    }
    segment = predict_customer_segment(test_customer)
    print(f"\nTest customer predicted segment: **{segment}**")