import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import pandas as pd
import datetime
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# --- SETUP & CONFIG ---
st.set_page_config(page_title="Gold Market Screener & Sentiment", page_icon="🏆", layout="wide")

# Download VADER lexicon if not present (Quietly)
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

# Initialize Sentiment Analyzer
vader = SentimentIntensityAnalyzer()

# --- SIDEBAR SETTINGS ---
st.sidebar.header("⚙️ Dashboard Settings")

# Asset Selection
ticker_symbol = st.sidebar.selectbox(
    "Select Asset",
    options=["GC=F", "GLD", "SI=F", "BTC-USD", "^GSPC"],
    index=0,
    format_func=lambda x: {
        "GC=F": "Gold Futures (GC=F)",
        "GLD": "SPDR Gold Shares (GLD)",
        "SI=F": "Silver Futures (SI=F)",
        "BTC-USD": "Bitcoin (USD)",
        "^GSPC": "S&P 500"
    }.get(x, x)
)

# Timeframe Selection
timeframe = st.sidebar.selectbox(
    "Timeframe",
    options=["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
    index=5
)

# Technical Indicators Toggles
st.sidebar.subheader("Technical Indicators")
show_sma_50 = st.sidebar.checkbox("SMA 50 (Short Term)", value=True)
show_sma_200 = st.sidebar.checkbox("SMA 200 (Long Term)", value=True)
show_bollinger = st.sidebar.checkbox("Bollinger Bands", value=False)

# --- FUNCTIONS ---

@st.cache_data(ttl=60)
def fetch_market_data(ticker, period):
    data = yf.download(ticker, period=period, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data

def calculate_technicals(df):
    if len(df) < 50: return df # Not enough data
    
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # Bollinger Bands
    window = 20
    df['BB_Middle'] = df['Close'].rolling(window=window).mean()
    df['BB_Std'] = df['Close'].rolling(window=window).std()
    df['BB_Upper'] = df['BB_Middle'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Middle'] - (df['BB_Std'] * 2)
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    return df

@st.cache_data(ttl=300) # Cache news for 5 minutes
def fetch_news_sentiment(ticker):
    try:
        t = yf.Ticker(ticker)
        news = t.news
        
        sentiment_data = []
        
        for article in news:
            title = article.get('title', 'No Title')
            link = article.get('link', '#')
            publisher = article.get('publisher', 'Unknown')
            pub_time = datetime.datetime.fromtimestamp(article.get('providerPublishTime', 0))
            
            # Sentiment Scoring
            score = vader.polarity_scores(title)
            compound = score['compound']
            
            if compound >= 0.05:
                sentiment = "Positive 🟢"
                color = "#d4edda" # Light Green
            elif compound <= -0.05:
                sentiment = "Negative 🔴"
                color = "#f8d7da" # Light Red
            else:
                sentiment = "Neutral ⚪"
                color = "#e2e3e5" # Light Grey
                
            sentiment_data.append({
                "Date": pub_time.strftime('%Y-%m-%d %H:%M'),
                "Headline": title,
                "Source": publisher,
                "Sentiment": sentiment,
                "Score": compound,
                "Link": link
            })
            
        return pd.DataFrame(sentiment_data)
    except Exception as e:
        return pd.DataFrame()

# --- MAIN LOGIC ---

try:
    # 1. Market Data
    df = fetch_market_data(ticker_symbol, timeframe)
    df = calculate_technicals(df)
    
    if df.empty:
        st.error("No market data found.")
        st.stop()

    latest = df.iloc[-1]
    previous = df.iloc[-2]

    # 2. News Data
    news_df = fetch_news_sentiment(ticker_symbol)

except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# --- LAYOUT RENDER ---

st.title(f"🏆 Gold Market Screener: {ticker_symbol}")
st.markdown(f"**Live** Price Action & **AI** Sentiment Analysis")
st.markdown("---")

# KPI Metrics
col1, col2, col3, col4 = st.columns(4)
current_price = latest['Close']
change = current_price - previous['Close']
pct_change = (change / previous['Close']) * 100

col1.markdown(f"""
<div style="
    background:#111;
    padding:20px;
    border-radius:15px;
    text-align:center;
">
<h3 style="color:#FFD700;">Current Price</h3>
<h1>${current_price:,.2f}</h1>
<p style="color:{'lime' if pct_change > 0 else 'red'};">
{pct_change:.2f}%
</p>
</div>
""", unsafe_allow_html=True)
col2.metric("Day High", f"${latest['High']:,.2f}")
col3.metric("Day Low", f"${latest['Low']:,.2f}")
col4.metric("Volume", f"{latest['Volume']:,}")

# --- TABS FOR ORGANIZED VIEW ---
tab1, tab2 = st.tabs(["📈 Technical Analysis", "📰 News & Sentiment"])

with tab1:
    # CHART
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Price'))
    
    if show_sma_50 and 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], line=dict(color='orange', width=1.5), name='SMA 50'))
    if show_sma_200 and 'SMA_200' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='blue', width=1.5), name='SMA 200'))
    if show_bollinger and 'BB_Upper' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], line=dict(color='gray', dash='dot', width=1), name='BB Upper'))
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], line=dict(color='gray', dash='dot', width=1), name='BB Lower', fill='tonexty'))

    fig.update_layout(height=500, xaxis_rangeslider_visible=False, template="plotly_dark", title_text="Price Action")
    st.plotly_chart(fig, use_container_width=True)

    # RSI
    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], line=dict(color='purple', width=2), name='RSI'))
    rsi_fig.add_hline(y=70, line_dash="dash", line_color="red")
    rsi_fig.add_hline(y=30, line_dash="dash", line_color="green")
    rsi_fig.update_layout(height=250, template="plotly_dark", yaxis_range=[0, 100], title_text="RSI Momentum")
    st.plotly_chart(rsi_fig, use_container_width=True)

with tab2:
    st.subheader(f"Latest News & Sentiment for {ticker_symbol}")
    
    if not news_df.empty:
        # Calculate Average Sentiment
        avg_score = news_df['Score'].mean()
        if avg_score >= 0.05:
            overall_mood = "Bullish / Positive 🟢"
        elif avg_score <= -0.05:
            overall_mood = "Bearish / Negative 🔴"
        else:
            overall_mood = "Neutral ⚪"
            
        st.info(f"**Overall Market Mood:** {overall_mood} (Average Score: {avg_score:.3f})")
        
        # Display News Cards
        for index, row in news_df.iterrows():
            with st.container():
                c1, c2 = st.columns([1, 4])
                with c1:
                    st.markdown(f"**{row['Sentiment']}**")
                    st.caption(row['Date'])
                with c2:
                    st.markdown(f"[{row['Headline']}]({row['Link']})")
                    st.caption(f"Source: {row['Source']}")
                st.markdown("---")
    else:
        st.warning("No recent news found for this asset.")