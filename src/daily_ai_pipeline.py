import os

print("STEP 1: Updating stock data...")
os.system("python src/auto_data_update.py")

print("STEP 2: Running feature engineering...")
os.system("python src/feature_engineering.py")

print("STEP 3: Retraining ML models...")
os.system("python src/train_model.py")

print("AI pipeline completed successfully.")


#(venv) PS C:\Users\dell\Desktop\stock_market_ml_project>
#streamlit run app/streamlit_app.py