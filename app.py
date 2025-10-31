import streamlit as st
import pandas as pd
import plotly.express as px
import praw
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from elasticsearch import Elasticsearch
import time
from datetime import datetime

# --- 1. CONFIGURATION & CONNECTIONS ---

# Page config
st.set_page_config(page_title="Brand Sentiment Dashboard", page_icon="📈", layout="wide")

# Connect to Elasticsearch
# This assumes it's running on http://localhost:9200
try:
    es = Elasticsearch("http://localhost:9200")
    if not es.ping():
        st.error("Connection to Elasticsearch failed! Please make sure it's running.")
        st.stop()
except Exception as e:
    st.error(f"Could not connect to Elasticsearch: {e}")
    st.info("Please make sure Elasticsearch is running on http://localhost:9200 (see Terminal 1)")
    st.stop()

# Connect to Reddit API
# *** IMPORTANT: FILL IN YOUR OWN API KEYS HERE ***
try:
    reddit = praw.Reddit(
        client_id="JLiOGqV1L7HKW5I-Neh0Rg",
        client_secret="xGldQDSO0--jTGvykezzl1Kl5A1kzA",
        user_agent="Normal_Ad_5406" # Put your Reddit username here
    )
    # Test the connection
    reddit.user.me() 
except Exception as e:
    st.error(f"Failed to connect to Reddit API: {e}")
    st.info("Please make sure your PRAW credentials in the script are correct.")
    st.stop()

# Initialize Sentiment Analyzer
@st.cache_resource
def get_sia():
    # We cache this so it only loads the model once
    return SentimentIntensityAnalyzer()

sia = get_sia()

# --- 2. HELPER FUNCTIONS (The "Backend" Logic) ---

def fetch_new_data(brand_name, limit=5): # Reduced limit to 25 posts for speed
    """Fetches new data from Reddit, analyzes it, and returns a DataFrame."""
    data = []
    st.write(f"Searching for {limit} new posts about '{brand_name}'...")
    
    for submission in reddit.subreddit("all").search(brand_name, limit=limit):
        submission.comments.replace_more(limit=1) # This gets all comments
        for comment in submission.comments.list(): # This loops through them
            score_data = sia.polarity_scores(comment.body)
            
            data.append({
                "brand": brand_name.lower(), # Store brand in lowercase for consistent search
                "comment": comment.body,
                "score": score_data['compound'],
                "sentiment": get_sentiment(score_data['compound']),
                "date": datetime.utcfromtimestamp(comment.created_utc),
                "subreddit": comment.subreddit.display_name
            })
            time.sleep(0.02) # Be nice to Reddit's API
            
    return pd.DataFrame(data)

def get_sentiment(score):
    if score > 0.05: return 'Positive'
    elif score < -0.05: return 'Negative'
    else: return 'Neutral'

def save_to_es(df):
    """Saves a DataFrame's rows to Elasticsearch."""
    if df.empty:
        return
        
    st.write(f"Saving {len(df)} new comments to database...")
    for i, row in df.iterrows():
        doc = {
            'brand': row['brand'],
            'comment_text': row['comment'],
            'sentiment': row['sentiment'],
            'score': row['score'],
            'date': row['date'],
            'subreddit': row['subreddit']
        }
        # 'id' ensures we don't save the exact same comment (by text+date) twice
        doc_id = hash(f"{row['date']}{row['comment']}")
        
        try:
            # The 'brand_sentiment' index will be created automatically
            es.index(index="brand_sentiment", id=doc_id, document=doc)
        except Exception as e:
            st.warning(f"Could not save document to Elasticsearch: {e}")

def load_from_es(brand_name):
    """Loads ALL historical data for a brand from Elasticsearch."""
    st.write(f"Loading all historical data for '{brand_name}' from database...")
    
    # This is the Elasticsearch query
    body = {
        "query": {
            "match": {
                "brand": brand_name.lower() # Search by the lowercase brand name
            }
        },
        "_source": ["date", "sentiment", "score", "comment_text", "subreddit", "brand"],
        "size": 10000 # Get up to 10,000 records
    }
    
    try:
        res = es.search(index="brand_sentiment", body=body)
    except Exception as e:
        # This handles the error if the index doesn't exist yet (first-time run)
        if "index_not_found_exception" in str(e):
            return pd.DataFrame()
        st.error(f"Error querying Elasticsearch: {e}")
        return pd.DataFrame() # Return empty dataframe on error

    # Convert the results back into a DataFrame
    hits = res['hits']['hits']
    if not hits:
        return pd.DataFrame()
        
    data = [hit['_source'] for hit in hits]
    df = pd.DataFrame(data)
    
    # Rename for consistency
    df = df.rename(columns={'comment_text': 'comment'})
    df['date'] = pd.to_datetime(df['date'])
    return df

# --- 3. THE FRONTEND (Streamlit App) ---

st.title("Real-Time Brand Sentiment Analyzer 📈")
st.markdown("Enter a brand name to fetch new data from Reddit, save it to Elasticsearch, and view the complete analytical report.")

# User Input
brand_input = st.text_input("Enter Brand Name (e.g., 'Tesla', 'Starbucks', 'Sony')")

if st.button("Analyze Brand"):
    if not brand_input:
        st.warning("Please enter a brand name.")
    else:
        # This is where all the magic happens!
        with st.spinner(f"Analyzing '{brand_input}'... This may take a moment."):
            
            # 1. Fetch new data
            new_data_df = fetch_new_data(brand_input)
            
            # 2. Save new data to our Big Data tool
            save_to_es(new_data_df)
            
            # 3. Load ALL data (new + old) from our Big Data tool
            all_data_df = load_from_es(brand_input)
        
        if all_data_df.empty:
            st.error("No data found for this brand, or an error occurred.")
        else:
            st.success(f"Analysis Complete! Found {len(all_data_df)} total comments for '{brand_input}'.")
            
            # --- 4. THE DASHBOARD ---
            
            st.header("Overall Analytics")
            sentiment_counts = all_data_df['sentiment'].value_counts()
            avg_score = all_data_df['score'].mean()
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Average Score", f"{avg_score:.3f}")
            col2.metric("Total Comments", len(all_data_df))
            col3.metric("Most Active Subreddit", all_data_df['subreddit'].mode()[0])

            st.header("Sentiment Breakdown")
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Sentiment Distribution")
                fig_pie = px.pie(
                    sentiment_counts, 
                    values=sentiment_counts.values, 
                    names=sentiment_counts.index,
                    color=sentiment_counts.index,
                    color_discrete_map={'Positive':'#00B28C', 'Negative':'#FF4B4B', 'Neutral':'#4B8BFF'}
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col2:
                st.subheader("Sentiment Over Time")
                all_data_df = all_data_df.sort_values(by='date') # Sort by date for the line chart
                df_time = all_data_df.set_index('date').resample('D')['score'].mean().reset_index()
                
                fig_line = px.line(
                    df_time, 
                    x='date', 
                    y='score', 
                    title='Average Sentiment Score Per Day'
                )
                st.plotly_chart(fig_line, use_container_width=True)

            st.header("Recent Comments")
            st.dataframe(
                all_data_df[['date', 'sentiment', 'score', 'comment', 'subreddit']].sort_values(by='date', ascending=False),
                use_container_width=True
            )