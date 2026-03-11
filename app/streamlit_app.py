import streamlit as st
import pandas as pd
import pickle
import yfinance as yf
import plotly.graph_objects as go
import talib
from pandas.tseries.offsets import BDay

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Financial Market Prediction", layout="wide")

st.title("📈 Financial Market Prediction System (NSE Stocks)")
st.write("Machine Learning based stock prediction dashboard")

# ==============================
# STOCK LIST
# ==============================
stocks = [
    "reliance","tcs","infy","hdfcbank","icicibank",
    "suzlon","yesbank","idea","jppower","rtnpower"
]

stock_choice = st.selectbox("Select Stock", stocks)

chart_type = st.radio(
    "Select Chart Type",
    ["Candlestick","Line"]
)

# ==============================
# PREDICT BUTTON
# ==============================
if st.button("Predict"):

    ticker = stock_choice.upper() + ".NS"

    # ==============================
    # DOWNLOAD DATA
    # ==============================
    data = yf.download(
        ticker,
        period="1y",
        interval="1d"
    )

    if data.empty:
        st.error("No data found")
        st.stop()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # ==============================
    # FEATURE ENGINEERING
    # ==============================

    data['MA_7'] = data['Close'].rolling(7).mean()
    data['MA_21'] = data['Close'].rolling(21).mean()

    data['Daily_Return'] = data['Close'].pct_change()

    data['Volatility'] = data['Close'].rolling(7).std()

    data['RSI'] = talib.RSI(data['Close'], timeperiod=14)

    macd, macd_signal, _ = talib.MACD(data['Close'])

    data['MACD'] = macd
    data['MACD_signal'] = macd_signal

    upper, middle, lower = talib.BBANDS(data['Close'], timeperiod=20)

    data['BB_upper'] = upper
    data['BB_lower'] = lower

    data['Volume_MA'] = data['Volume'].rolling(7).mean()

    # ==============================
    # MOMENTUM FEATURES (FIX)
    # ==============================

    data["Momentum_5"] = data["Close"] - data["Close"].shift(5)
    data["Momentum_10"] = data["Close"] - data["Close"].shift(10)

    # ==============================
    # VOLUME BREAKOUT FEATURE (FIX)
    # ==============================

    data["Volume_Breakout"] = 0
    data.loc[data["Volume"] > data["Volume"].rolling(20).mean(), "Volume_Breakout"] = 1

    # ==============================
    # ADVANCED FEATURES
    # ==============================

    data['Momentum'] = data['Close'] - data['Close'].shift(10)

    data['Close_lag1'] = data['Close'].shift(1)
    data['Close_lag2'] = data['Close'].shift(2)
    data['Close_lag3'] = data['Close'].shift(3)

    data['Return_lag1'] = data['Daily_Return'].shift(1)
    data['Return_lag2'] = data['Daily_Return'].shift(2)

    data['ATR'] = data['High'].rolling(14).max() - data['Low'].rolling(14).min()

    data['BB_position'] = (
        (data['Close'] - data['BB_lower']) /
        (data['BB_upper'] - data['BB_lower'] + 1e-9)
    )

    data['Return_5d'] = data['Close'].pct_change(5)
    data['Return_10d'] = data['Close'].pct_change(10)

    data['Volatility_14'] = data['Daily_Return'].rolling(14).std()

    # ==============================
    # MARKET REGIME
    # ==============================

    data["MA_50"] = data["Close"].rolling(50).mean()
    data["MA_200"] = data["Close"].rolling(200).mean()

    data["Market_Regime"] = 0
    data.loc[data["MA_50"] > data["MA_200"], "Market_Regime"] = 1
    data.loc[data["MA_50"] < data["MA_200"], "Market_Regime"] = -1

    data = data.dropna()

    # ==============================
    # LOAD MODELS
    # ==============================

    price_model = pickle.load(open(f"models/{stock_choice}_price.pkl","rb"))
    rf_model = pickle.load(open(f"models/{stock_choice}_rf.pkl","rb"))

    # ==============================
    # USE TRAINED MODEL FEATURES
    # ==============================

    feature_cols = list(price_model.feature_names_in_)

    latest_df = data[feature_cols].iloc[[-1]]

    # ==============================
    # MODEL ACCURACY
    # ==============================

    try:

        acc_df = pd.read_csv("models/model_accuracy.csv")

        st.subheader("🤖 Model Accuracy")

        stock_acc = acc_df[acc_df["Stock"] == stock_choice]

        st.dataframe(stock_acc)

    except:

        st.warning("Train models first")

    # ==============================
    # PREDICTIONS
    # ==============================

    predicted_price = price_model.predict(latest_df)[0]

    predicted_trend = rf_model.predict(latest_df)[0]

    prob = rf_model.predict_proba(latest_df)[0]

    confidence = round(max(prob)*100,2)

    trend_text = "UP 📈" if predicted_trend == 1 else "DOWN 📉"

    trend_text = f"{trend_text} ({confidence}%)"

    # ==============================
    # PREDICTION DATE
    # ==============================

    last_available_date = data.index[-1]

    next_trading_date = last_available_date + BDay(1)

    last_date_str = last_available_date.strftime("%d %b %Y")

    prediction_date_str = next_trading_date.strftime("%d %b %Y")

    # ==============================
    # RESULTS
    # ==============================

    st.subheader("Prediction Result")

    st.markdown(f"📅 **Last Market Data:** {last_date_str}")
    st.markdown(f"🎯 **Prediction For:** {prediction_date_str}")

    col1,col2 = st.columns(2)

    col1.metric("Predicted Price",f"₹ {round(predicted_price,2)}")

    col2.metric("Market Trend",trend_text)

    # ==============================
    # CHART
    # ==============================

    st.subheader("📊 Professional Trading Chart")

    fig = go.Figure()

    if chart_type == "Candlestick":

        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close']
        ))

    else:

        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['Close'],
            mode='lines'
        ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['MA_7'],
        name="MA7"
    ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['MA_21'],
        name="MA21"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=650
    )

    st.plotly_chart(fig,use_container_width=True)