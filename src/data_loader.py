import yfinance as yf
import os

# List of stocks
stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SUZLON.NS",
    "YESBANK.NS",
    "IDEA.NS",
    "JPPOWER.NS",
    "RTNPOWER.NS"
]

# Create data folder if not exists
os.makedirs("data", exist_ok=True)

# Download stock data
for stock in stocks:
    print(f"Downloading {stock} data...")
    df = yf.download(stock, start="2015-01-01")
    
    filename = stock.replace(".NS", "").lower() + ".csv"
    df.to_csv(f"data/{filename}")

print("All stock data downloaded successfully.")