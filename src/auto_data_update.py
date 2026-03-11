import yfinance as yf
import pandas as pd
import os

stocks = [
    "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
    "SUZLON.NS","YESBANK.NS","IDEA.NS","JPPOWER.NS","RTNPOWER.NS"
]

for stock in stocks:

    file_name = f"data/{stock.replace('.NS','').lower()}.csv"

    # Download latest data
    new_data = yf.download(stock, period="5d", interval="1d")
    new_data.reset_index(inplace=True)

    # Rename column if needed
    if "index" in new_data.columns:
        new_data.rename(columns={"index": "Date"}, inplace=True)

    # If CSV exists → merge
    if os.path.exists(file_name):

        old_data = pd.read_csv(file_name)

        # Fix date column if missing
        if "Date" not in old_data.columns:
            old_data.reset_index(inplace=True)
            old_data.rename(columns={"index": "Date"}, inplace=True)

        old_data['Date'] = pd.to_datetime(old_data['Date'])
        new_data['Date'] = pd.to_datetime(new_data['Date'])

        combined = pd.concat([old_data, new_data])
        combined.drop_duplicates(subset='Date', keep='last', inplace=True)

    else:
        combined = new_data

    combined.to_csv(file_name, index=False)

    print(f"{stock} updated successfully.")