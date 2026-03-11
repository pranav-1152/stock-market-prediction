import pandas as pd
import os

data_folder = "data"
processed_folder = "data/processed"

os.makedirs(processed_folder, exist_ok=True)

for file in os.listdir(data_folder):

    if file.endswith(".csv"):

        print(f"Processing {file}...")

        df = pd.read_csv(f"{data_folder}/{file}")

        # ===============================
        # FIX DATE COLUMN
        # ===============================

        if 'Date' not in df.columns:
            df.rename(columns={df.columns[0]: 'Date'}, inplace=True)

        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

        # ===============================
        # KEEP REQUIRED COLUMNS
        # ===============================

        required_cols = ['Date','Open','High','Low','Close','Volume']
        df = df[required_cols]

        for col in ['Open','High','Low','Close','Volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.sort_values('Date')

        # ===============================
        # BASIC FEATURES
        # ===============================

        df['MA_7'] = df['Close'].rolling(7).mean()
        df['MA_21'] = df['Close'].rolling(21).mean()

        df['Daily_Return'] = df['Close'].pct_change(fill_method=None)

        df['Volatility'] = df['Close'].rolling(7).std()

        # ===============================
        # RSI
        # ===============================

        delta = df['Close'].diff()

        gain = delta.clip(lower=0).rolling(14).mean()
        loss = -delta.clip(upper=0).rolling(14).mean()

        rs = gain / loss

        df['RSI'] = 100 - (100 / (1 + rs))

        # ===============================
        # MACD
        # ===============================

        ema12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema26 = df['Close'].ewm(span=26, adjust=False).mean()

        df['MACD'] = ema12 - ema26
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # ===============================
        # BOLLINGER BANDS
        # ===============================

        rolling_mean = df['Close'].rolling(20).mean()
        rolling_std = df['Close'].rolling(20).std()

        df['BB_upper'] = rolling_mean + (rolling_std * 2)
        df['BB_lower'] = rolling_mean - (rolling_std * 2)

        # ===============================
        # VOLUME TREND
        # ===============================

        df['Volume_MA'] = df['Volume'].rolling(7).mean()

        # ===============================
        # MOMENTUM
        # ===============================

        df['Momentum'] = df['Close'] - df['Close'].shift(10)

        df['Momentum_5'] = df['Close'] - df['Close'].shift(5)
        df['Momentum_10'] = df['Close'] - df['Close'].shift(10)

        # ===============================
        # RETURN FEATURES
        # ===============================

        df['Return_5d'] = df['Close'].pct_change(5, fill_method=None)
        df['Return_10d'] = df['Close'].pct_change(10, fill_method=None)

        # ===============================
        # VOLATILITY FEATURES
        # ===============================

        df['Volatility_14'] = df['Close'].pct_change().rolling(14).std()

        # ===============================
        # LAG FEATURES
        # ===============================

        df['Close_lag1'] = df['Close'].shift(1)
        df['Close_lag2'] = df['Close'].shift(2)
        df['Close_lag3'] = df['Close'].shift(3)

        df['Return_lag1'] = df['Daily_Return'].shift(1)
        df['Return_lag2'] = df['Daily_Return'].shift(2)

        # ===============================
        # ATR (VOLATILITY)
        # ===============================

        df['ATR'] = df['High'].rolling(14).max() - df['Low'].rolling(14).min()

        # ===============================
        # BOLLINGER POSITION
        # ===============================

        df['BB_position'] = (
            (df['Close'] - df['BB_lower']) /
            (df['BB_upper'] - df['BB_lower'])
        )

        # ===============================
        # MARKET REGIME
        # ===============================

        df['MA_50'] = df['Close'].rolling(50).mean()
        df['MA_200'] = df['Close'].rolling(200).mean()

        df['Market_Regime'] = 0

        df.loc[df['MA_50'] > df['MA_200'], 'Market_Regime'] = 1
        df.loc[df['MA_50'] < df['MA_200'], 'Market_Regime'] = -1

        # ===============================
        # VOLUME BREAKOUT (PRO FEATURE)
        # ===============================

        df['Volume_Breakout'] = 0
        df.loc[df['Volume'] > df['Volume'].rolling(20).mean()*1.5,'Volume_Breakout'] = 1

        # ===============================
        # TARGET
        # ===============================

        df['Target'] = df['Close'].shift(-1)

        df['Trend'] = (df['Target'] > df['Close']).astype(int)

        # ===============================
        # CLEAN
        # ===============================

        df = df.dropna()

        df.to_csv(f"{processed_folder}/{file}", index=False)

print("Feature engineering completed successfully.")