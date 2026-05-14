from src.data_preprocessing import load_stock_data, generate_customer_data
from src.stock_forecasting import train_forecast_model
from src.customer_segmentation import train_kmeans

if __name__ == "__main__":
    print("Starting training...\n")
    load_stock_data()
    generate_customer_data()
    
    print("Training forecasting model...")
    train_forecast_model()
    
    print("Training customer segmentation...")
    train_kmeans()
    
    print("\n🎉 Training completed! Now run: streamlit run app.py")