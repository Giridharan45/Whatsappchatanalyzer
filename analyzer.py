"""
analyzer.py — Statistical analysis, NLP, timelines, and advanced analytics for WhatsApp Conversation Intelligence.

All original functions are preserved. New functions are added for:
- Extended stats (avg words/msg, avg msgs/day, chat duration)
- Response time analysis
- Interaction network building
- Keyword trends & topic clustering (TF-IDF)
- Advanced emoji analytics (by user, over time, percentage)
- Advanced link analytics (domains, by user, by month)
- Advanced media analytics (type distribution, by user, by month)
- Chat summary generation
- User comparison
"""

import pandas as pd
import numpy as np
from collections import Counter
from wordcloud import WordCloud
from textblob import TextBlob
import emoji
import re
from urllib.parse import urlparse
from datetime import timedelta

# Default stopwords list tailored for chat analysis
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
    "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
    'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
    'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a',
    'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
    'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on',
    'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
    's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd',
    'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
    "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
    "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren',
    "weren't", 'won', "won't", 'wouldn', "wouldn't", 'ok', 'okay', 'yeah', 'yes', 'yep',
    'hi', 'hello', 'hey', 'lol', 'omg', 'bro', 'haha', 'hahaha', 'k', 'kk', 'media', 'omitted',
    'message', 'deleted', 'this', 'that', 'also', 'like', 'get', 'got', 'good', 'well',
    'one', 'know', 'see', 'come', 'go', 'going', 'let', 'make', 'take', 'want', 'tell'
}


# =====================================================================
# ORIGINAL FUNCTIONS — PRESERVED
# =====================================================================

def filter_by_user(df: pd.DataFrame, selected_user: str) -> pd.DataFrame:
    """Filters dataframe by selected user or returns all non-group notification messages."""
    if selected_user != 'Overall':
        return df[df['user'] == selected_user]
    return df[df['user'] != 'group_notification']


def fetch_stats(selected_user: str, df: pd.DataFrame):
    """Calculates top-level KPI metrics."""
    filtered_df = filter_by_user(df, selected_user)

    num_messages = filtered_df.shape[0]
    
    # Calculate words excluding media placeholders
    text_df = filtered_df[~filtered_df['is_media']]
    words = []
    for msg in text_df['message']:
        words.extend(msg.split())
    total_words = len(words)

    # Number of media messages
    num_media_messages = filtered_df['is_media'].sum()

    # Number of links shared
    num_links = filtered_df['url_count'].sum()

    # Number of unique users (if overall)
    num_users = filtered_df['user'].nunique() if selected_user == 'Overall' else 1

    return {
        'total_messages': int(num_messages),
        'total_words': int(total_words),
        'media_count': int(num_media_messages),
        'links_count': int(num_links),
        'users_count': int(num_users)
    }


def most_busy_users(df: pd.DataFrame):
    """Returns top active users and their percentage of total group conversation."""
    clean_df = df[df['user'] != 'group_notification']
    user_counts = clean_df['user'].value_counts().head(10)
    user_percent = (clean_df['user'].value_counts(normalize=True) * 100).round(2).reset_index()
    user_percent.columns = ['user', 'percent']
    return user_counts, user_percent


def create_wordcloud(selected_user: str, df: pd.DataFrame):
    """Generates a WordCloud object for text visualization."""
    filtered_df = filter_by_user(df, selected_user)
    text_df = filtered_df[~filtered_df['is_media']]

    words = []
    for message in text_df['message']:
        for word in message.lower().split():
            clean_word = word.strip('.,!?:;"\'()[]{}')
            if clean_word and clean_word not in STOP_WORDS and not emoji.is_emoji(clean_word) and not clean_word.startswith('http'):
                words.append(clean_word)

    if not words:
        words = ['no_data']

    text = " ".join(words)
    wc = WordCloud(
        width=800,
        height=450,
        min_font_size=10,
        background_color='#0E1117',
        colormap='cool',
        contour_width=1,
        contour_color='#3b82f6'
    )
    return wc.generate(text)


def most_common_words(selected_user: str, df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Returns the top N most frequent words in a clean DataFrame."""
    filtered_df = filter_by_user(df, selected_user)
    text_df = filtered_df[~filtered_df['is_media']]

    words = []
    for message in text_df['message']:
        for word in message.lower().split():
            clean_word = word.strip('.,!?:;"\'()[]{}')
            if clean_word and len(clean_word) > 2 and clean_word not in STOP_WORDS and not emoji.is_emoji(clean_word) and not clean_word.startswith('http'):
                words.append(clean_word)

    word_counts = Counter(words).most_common(top_n)
    return pd.DataFrame(word_counts, columns=['word', 'count'])


def emoji_helper(selected_user: str, df: pd.DataFrame) -> pd.DataFrame:
    """Extracts and counts emojis used in the conversation."""
    filtered_df = filter_by_user(df, selected_user)

    emojis = []
    for emoji_list in filtered_df['emojis']:
        emojis.extend(emoji_list)

    if not emojis:
        return pd.DataFrame(columns=['emoji', 'count'])

    emoji_counts = Counter(emojis).most_common()
    emoji_df = pd.DataFrame(emoji_counts, columns=['emoji', 'count'])
    return emoji_df


def monthly_timeline(selected_user: str, df: pd.DataFrame) -> pd.DataFrame:
    """Generates message activity aggregated by month-year."""
    filtered_df = filter_by_user(df, selected_user)

    timeline = filtered_df.groupby(['year', 'month_num', 'month']).count()['message'].reset_index()
    timeline['time'] = timeline['month'] + "-" + timeline['year'].astype(str)
    return timeline


def daily_timeline(selected_user: str, df: pd.DataFrame) -> pd.DataFrame:
    """Generates daily message activity timeline."""
    filtered_df = filter_by_user(df, selected_user)
    daily_stats = filtered_df.groupby('only_date').count()['message'].reset_index()
    daily_stats.rename(columns={'only_date': 'date', 'message': 'message_count'}, inplace=True)
    return daily_stats


def week_activity_map(selected_user: str, df: pd.DataFrame) -> pd.Series:
    """Returns message counts broken down by day of the week."""
    filtered_df = filter_by_user(df, selected_user)
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    counts = filtered_df['day_name'].value_counts()
    return counts.reindex(days_order, fill_value=0)


def month_activity_map(selected_user: str, df: pd.DataFrame) -> pd.Series:
    """Returns message counts broken down by month."""
    filtered_df = filter_by_user(df, selected_user)
    months_order = ['January', 'February', 'March', 'April', 'May', 'June',
                    'July', 'August', 'September', 'October', 'November', 'December']
    counts = filtered_df['month'].value_counts()
    return counts.reindex(months_order, fill_value=0)


def activity_heatmap(selected_user: str, df: pd.DataFrame) -> pd.DataFrame:
    """Generates a Day of Week vs Hourly Period activity matrix for heatmap visualization."""
    filtered_df = filter_by_user(df, selected_user)
    
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    periods = [f"{h:02d}-{(h+1):02d}" if h < 23 else "23-00" for h in range(24)]
    
    heatmap_df = filtered_df.pivot_table(index='day_name', columns='period', values='message', aggfunc='count').fillna(0)
    
    # Reindex for consistent structure
    heatmap_df = heatmap_df.reindex(index=days_order, fill_value=0)
    for p in periods:
        if p not in heatmap_df.columns:
            heatmap_df[p] = 0
    heatmap_df = heatmap_df[sorted(heatmap_df.columns)]
    return heatmap_df


# NLP Sentiment Analysis
def calculate_sentiment(text: str) -> float:
    """Returns sentiment polarity between -1.0 (very negative) and +1.0 (very positive)."""
    try:
        blob = TextBlob(text)
        return blob.sentiment.polarity
    except Exception:
        return 0.0


def analyze_sentiment(selected_user: str, df: pd.DataFrame):
    """
    Performs comprehensive sentiment analysis on the chat dataset.
    Returns categorized percentages, user-wise sentiment breakdown, and timeline.
    """
    filtered_df = filter_by_user(df, selected_user).copy()
    text_df = filtered_df[~filtered_df['is_media']].copy()

    if text_df.empty:
        return {
            'overall_score': 0.0,
            'pos_percent': 0.0,
            'neu_percent': 100.0,
            'neg_percent': 0.0,
            'user_sentiment': pd.DataFrame(),
            'sentiment_timeline': pd.DataFrame()
        }

    # Calculate polarity for each message
    text_df['polarity'] = text_df['message'].apply(calculate_sentiment)

    def classify_sentiment(score):
        if score > 0.05:
            return 'Positive'
        elif score < -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    text_df['sentiment_label'] = text_df['polarity'].apply(classify_sentiment)

    total_msgs = len(text_df)
    pos_count = (text_df['sentiment_label'] == 'Positive').sum()
    neu_count = (text_df['sentiment_label'] == 'Neutral').sum()
    neg_count = (text_df['sentiment_label'] == 'Negative').sum()

    pos_pct = round((pos_count / total_msgs) * 100, 2) if total_msgs > 0 else 0
    neu_pct = round((neu_count / total_msgs) * 100, 2) if total_msgs > 0 else 0
    neg_pct = round((neg_count / total_msgs) * 100, 2) if total_msgs > 0 else 0

    overall_score = round(float(text_df['polarity'].mean()), 3)

    # User-wise sentiment
    user_sentiment = text_df.groupby('user').agg(
        avg_polarity=('polarity', 'mean'),
        positive_msgs=('sentiment_label', lambda x: (x == 'Positive').sum()),
        neutral_msgs=('sentiment_label', lambda x: (x == 'Neutral').sum()),
        negative_msgs=('sentiment_label', lambda x: (x == 'Negative').sum()),
        total_msgs=('sentiment_label', 'count')
    ).reset_index()
    user_sentiment['avg_polarity'] = user_sentiment['avg_polarity'].round(3)

    # Sentiment over time
    timeline_sentiment = text_df.groupby('only_date').agg(
        avg_polarity=('polarity', 'mean'),
        message_count=('message', 'count')
    ).reset_index()
    timeline_sentiment.rename(columns={'only_date': 'date'}, inplace=True)

    return {
        'overall_score': overall_score,
        'pos_percent': pos_pct,
        'neu_percent': neu_pct,
        'neg_percent': neg_pct,
        'user_sentiment': user_sentiment,
        'sentiment_timeline': timeline_sentiment
    }


# =====================================================================
# NEW FUNCTIONS — PHASES 1, 4–10, 13
# =====================================================================

def fetch_extended_stats(selected_user: str, df: pd.DataFrame) -> dict:
    """
    Extended KPI metrics: avg words/msg, avg msgs/day, chat duration.
    Built on top of fetch_stats() to avoid duplication.
    """
    base_stats = fetch_stats(selected_user, df)
    filtered_df = filter_by_user(df, selected_user)

    total_msgs = base_stats['total_messages']
    total_words = base_stats['total_words']

    # Average words per message
    avg_words_per_msg = round(total_words / max(1, total_msgs), 1)

    # Chat duration
    if not filtered_df.empty and 'date' in filtered_df.columns:
        min_date = filtered_df['date'].min()
        max_date = filtered_df['date'].max()
        duration_days = max((max_date - min_date).days, 1)
        chat_duration_str = _format_duration(max_date - min_date)
    else:
        duration_days = 1
        chat_duration_str = "N/A"
        min_date = None
        max_date = None

    # Average messages per day
    avg_msgs_per_day = round(total_msgs / max(1, duration_days), 1)

    return {
        **base_stats,
        'avg_words_per_msg': avg_words_per_msg,
        'avg_msgs_per_day': avg_msgs_per_day,
        'chat_duration': chat_duration_str,
        'chat_duration_days': duration_days,
        'start_date': min_date,
        'end_date': max_date,
    }


def format_duration(td: timedelta) -> str:
    """Formats a timedelta into a human-readable string like '15 days' or '2 months 5 days'."""
    total_days = td.days
    if total_days < 1:
        hours = td.seconds // 3600
        return f"{hours} hour{'s' if hours != 1 else ''}" if hours > 0 else "Less than 1 hour"
    elif total_days < 30:
        return f"{total_days} day{'s' if total_days != 1 else ''}"
    elif total_days < 365:
        months = total_days // 30
        days = total_days % 30
        s = f"{months} month{'s' if months != 1 else ''}"
        if days > 0:
            s += f" {days} day{'s' if days != 1 else ''}"
        return s
    else:
        years = total_days // 365
        months = (total_days % 365) // 30
        s = f"{years} year{'s' if years != 1 else ''}"
        if months > 0:
            s += f" {months} month{'s' if months != 1 else ''}"
        return s

_format_duration = format_duration


def format_response_time(seconds: float) -> str:
    """Formats seconds into human-readable response time (e.g. '2m 14s', '1h 05m')."""
    if seconds < 0 or pd.isna(seconds):
        return "N/A"
    if seconds < 60:
        return f"{int(seconds)}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs:02d}s"
    elif seconds < 86400:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins:02d}m"
    else:
        days = int(seconds // 86400)
        hours = int((seconds % 86400) // 3600)
        return f"{days}d {hours}h"


# ----- Phase 4: User Comparison -----

def compare_users(users: list, df: pd.DataFrame) -> pd.DataFrame:
    """
    Compares multiple users across key metrics.
    Returns a DataFrame with one row per user and columns for each metric.
    """
    clean_df = df[df['user'] != 'group_notification']
    rows = []
    for user in users:
        user_df = clean_df[clean_df['user'] == user]
        if user_df.empty:
            continue
        text_df = user_df[~user_df['is_media']]
        total_words = sum(len(msg.split()) for msg in text_df['message'])
        total_msgs = len(user_df)
        emoji_count = user_df['emoji_count'].sum()
        active_days = user_df['only_date'].nunique()

        # Sentiment
        if not text_df.empty:
            polarities = text_df['message'].apply(calculate_sentiment)
            avg_sentiment = round(float(polarities.mean()), 3)
        else:
            avg_sentiment = 0.0

        rows.append({
            'User': user,
            'Messages': total_msgs,
            'Words': total_words,
            'Avg Words/Msg': round(total_words / max(1, total_msgs), 1),
            'Media': int(user_df['is_media'].sum()),
            'Links': int(user_df['url_count'].sum()),
            'Emojis': int(emoji_count),
            'Sentiment': avg_sentiment,
            'Active Days': active_days,
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ----- Phase 5: Response Time Analysis -----

def calculate_response_times(df: pd.DataFrame) -> dict:
    """
    Calculates response times between consecutive messages from different users.
    Excludes system/group_notification messages.
    Returns dict with stats and breakdown DataFrames.
    """
    clean_df = df[df['user'] != 'group_notification'].copy()
    clean_df = clean_df.sort_values('date').reset_index(drop=True)

    if len(clean_df) < 2:
        return _empty_response_times()

    # Calculate time deltas between consecutive messages from different users
    response_records = []
    for i in range(1, len(clean_df)):
        prev = clean_df.iloc[i - 1]
        curr = clean_df.iloc[i]
        if prev['user'] != curr['user']:
            delta = (curr['date'] - prev['date']).total_seconds()
            # Exclude gaps > 24 hours (likely not a real "response")
            if 0 < delta <= 86400:
                response_records.append({
                    'responder': curr['user'],
                    'responded_to': prev['user'],
                    'response_seconds': delta,
                    'hour': curr['date'].hour,
                    'day_name': curr['date'].day_name(),
                    'date': curr['date'].date()
                })

    if not response_records:
        return _empty_response_times()

    resp_df = pd.DataFrame(response_records)
    all_seconds = resp_df['response_seconds']

    # By user
    by_user = resp_df.groupby('responder').agg(
        avg_response=('response_seconds', 'mean'),
        median_response=('response_seconds', 'median'),
        fastest=('response_seconds', 'min'),
        slowest=('response_seconds', 'max'),
        count=('response_seconds', 'count')
    ).reset_index()
    by_user.rename(columns={'responder': 'user'}, inplace=True)

    # By hour
    by_hour = resp_df.groupby('hour').agg(
        avg_response=('response_seconds', 'mean'),
        count=('response_seconds', 'count')
    ).reset_index()

    # By day
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    by_day = resp_df.groupby('day_name').agg(
        avg_response=('response_seconds', 'mean'),
        count=('response_seconds', 'count')
    ).reset_index()
    by_day['day_name'] = pd.Categorical(by_day['day_name'], categories=days_order, ordered=True)
    by_day = by_day.sort_values('day_name')

    return {
        'avg_seconds': float(all_seconds.mean()),
        'median_seconds': float(all_seconds.median()),
        'fastest_seconds': float(all_seconds.min()),
        'longest_seconds': float(all_seconds.max()),
        'total_responses': len(resp_df),
        'by_user': by_user,
        'by_hour': by_hour,
        'by_day': by_day,
        'raw_df': resp_df,
    }


def _empty_response_times() -> dict:
    """Returns an empty response time result."""
    return {
        'avg_seconds': 0,
        'median_seconds': 0,
        'fastest_seconds': 0,
        'longest_seconds': 0,
        'total_responses': 0,
        'by_user': pd.DataFrame(),
        'by_hour': pd.DataFrame(),
        'by_day': pd.DataFrame(),
        'raw_df': pd.DataFrame(),
    }


# ----- Phase 6: Interaction Network -----

def build_interaction_network(df: pd.DataFrame, top_n: int = 20) -> dict:
    """
    Infers interactions from consecutive messages by different users.
    Returns interaction pairs, counts, and data for visualization.
    Note: This is inferred from message sequence, not WhatsApp reply metadata.
    """
    clean_df = df[df['user'] != 'group_notification'].copy()
    clean_df = clean_df.sort_values('date').reset_index(drop=True)

    if len(clean_df) < 2:
        return {'pairs': pd.DataFrame(), 'adjacency': {}}

    interaction_counts = Counter()
    for i in range(1, len(clean_df)):
        prev_user = clean_df.iloc[i - 1]['user']
        curr_user = clean_df.iloc[i]['user']
        if prev_user != curr_user:
            pair = tuple(sorted([prev_user, curr_user]))
            interaction_counts[pair] += 1

    if not interaction_counts:
        return {'pairs': pd.DataFrame(), 'adjacency': {}}

    # Build pairs DataFrame
    pairs_data = [
        {'User A': pair[0], 'User B': pair[1], 'Interactions': count}
        for pair, count in interaction_counts.most_common(top_n)
    ]
    pairs_df = pd.DataFrame(pairs_data)

    # Build adjacency dict for network graph
    adjacency = {}
    for pair, count in interaction_counts.most_common(top_n):
        adjacency.setdefault(pair[0], {})[pair[1]] = count
        adjacency.setdefault(pair[1], {})[pair[0]] = count

    return {
        'pairs': pairs_df,
        'adjacency': adjacency,
    }


# ----- Phase 7: Keyword Trends & Topic Clusters -----

def keyword_trends(df: pd.DataFrame, keywords: list = None, top_n: int = 8) -> pd.DataFrame:
    """
    Tracks keyword frequency over time (monthly).
    If no keywords given, uses the top N most common words.
    """
    clean_df = df[(df['user'] != 'group_notification') & (~df['is_media'])].copy()
    if clean_df.empty:
        return pd.DataFrame()

    if keywords is None:
        word_df = most_common_words('Overall', df, top_n=top_n)
        if word_df.empty:
            return pd.DataFrame()
        keywords = word_df['word'].tolist()

    clean_df['year_month'] = clean_df['date'].dt.to_period('M').astype(str)

    records = []
    for _, row in clean_df.iterrows():
        msg_lower = row['message'].lower()
        for kw in keywords:
            count = msg_lower.split().count(kw)
            if count > 0:
                records.append({'year_month': row['year_month'], 'keyword': kw, 'count': count})

    if not records:
        return pd.DataFrame()

    trends_df = pd.DataFrame(records)
    trends_df = trends_df.groupby(['year_month', 'keyword'])['count'].sum().reset_index()
    return trends_df


def extract_topic_clusters(df: pd.DataFrame, n_topics: int = 5, top_words: int = 6) -> list:
    """
    Extracts topic-like keyword clusters using TF-IDF and simple grouping.
    Algorithm: sklearn TF-IDF vectorization, then top terms per document cluster.
    Falls back to keyword frequency groups if sklearn is unavailable.
    Returns list of dicts: [{'topic': 'Topic 1', 'keywords': ['word1', 'word2', ...], 'score': float}, ...]
    """
    clean_df = df[(df['user'] != 'group_notification') & (~df['is_media'])].copy()
    if clean_df.empty or len(clean_df) < 5:
        return []

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Group messages by date to create "documents"
        docs = clean_df.groupby('only_date')['message'].apply(' '.join).tolist()
        if len(docs) < 2:
            return _fallback_topic_clusters(clean_df)

        stop_list = list(STOP_WORDS)
        vectorizer = TfidfVectorizer(
            max_features=200,
            stop_words=stop_list,
            min_df=1,
            max_df=0.95,
            token_pattern=r'(?u)\b[a-zA-Z]{3,}\b'
        )
        tfidf_matrix = vectorizer.fit_transform(docs)
        feature_names = vectorizer.get_feature_names_out()

        # Get overall top terms by TF-IDF score
        avg_scores = tfidf_matrix.mean(axis=0).A1
        top_indices = avg_scores.argsort()[::-1]

        # Create topic clusters by grouping top words
        topics = []
        used_words = set()
        for i in range(min(n_topics, len(top_indices) // top_words)):
            cluster_words = []
            for idx in top_indices:
                word = feature_names[idx]
                if word not in used_words and len(cluster_words) < top_words:
                    cluster_words.append(word)
                    used_words.add(word)
                if len(cluster_words) >= top_words:
                    break
            if cluster_words:
                avg_score = round(float(np.mean([avg_scores[list(feature_names).index(w)] for w in cluster_words])), 4)
                topics.append({
                    'topic': f"Topic {i + 1}",
                    'keywords': cluster_words,
                    'score': avg_score
                })

        return topics

    except ImportError:
        return _fallback_topic_clusters(clean_df)


def _fallback_topic_clusters(clean_df: pd.DataFrame) -> list:
    """Fallback: groups most common words into pseudo-topic clusters."""
    words = []
    for msg in clean_df['message']:
        for w in msg.lower().split():
            cw = w.strip('.,!?:;"\'()[]{}')
            if cw and len(cw) > 2 and cw not in STOP_WORDS and not cw.startswith('http'):
                words.append(cw)
    top = Counter(words).most_common(30)
    if not top:
        return []
    topics = []
    for i in range(0, min(len(top), 25), 5):
        chunk = top[i:i + 5]
        topics.append({
            'topic': f"Topic {i // 5 + 1}",
            'keywords': [w for w, _ in chunk],
            'score': round(sum(c for _, c in chunk) / len(chunk), 2)
        })
    return topics


# ----- Phase 8: Advanced Emoji Analytics -----

def emoji_by_user(df: pd.DataFrame) -> pd.DataFrame:
    """Returns emoji usage broken down by user."""
    clean_df = df[df['user'] != 'group_notification']
    rows = []
    for user in clean_df['user'].unique():
        user_df = clean_df[clean_df['user'] == user]
        all_emojis = []
        for em_list in user_df['emojis']:
            all_emojis.extend(em_list)
        total = len(all_emojis)
        top_emoji = Counter(all_emojis).most_common(1)
        rows.append({
            'User': user,
            'Total Emojis': total,
            'Top Emoji': top_emoji[0][0] if top_emoji else '-',
            'Messages with Emojis': int((user_df['emoji_count'] > 0).sum()),
        })
    result = pd.DataFrame(rows)
    return result.sort_values('Total Emojis', ascending=False).reset_index(drop=True) if not result.empty else result


def emoji_over_time(df: pd.DataFrame) -> pd.DataFrame:
    """Returns emoji count aggregated by month."""
    clean_df = df[df['user'] != 'group_notification'].copy()
    if clean_df.empty:
        return pd.DataFrame()
    clean_df['year_month'] = clean_df['date'].dt.to_period('M').astype(str)
    timeline = clean_df.groupby('year_month')['emoji_count'].sum().reset_index()
    timeline.columns = ['month', 'emoji_count']
    return timeline


def emoji_message_percentage(df: pd.DataFrame) -> float:
    """Returns the percentage of messages that contain at least one emoji."""
    clean_df = df[df['user'] != 'group_notification']
    if clean_df.empty:
        return 0.0
    with_emoji = (clean_df['emoji_count'] > 0).sum()
    return round((with_emoji / len(clean_df)) * 100, 1)


# ----- Phase 9: Advanced Link Analytics -----

def link_analytics(df: pd.DataFrame) -> dict:
    """
    Comprehensive link/URL analytics.
    Only analyzes URLs already present in the parsed data — no external requests.
    """
    clean_df = df[df['user'] != 'group_notification'].copy()
    total_links = int(clean_df['url_count'].sum())

    if total_links == 0:
        return {
            'total_links': 0,
            'by_user': pd.DataFrame(),
            'top_domains': pd.DataFrame(),
            'by_month': pd.DataFrame(),
        }

    # Links by user
    by_user = clean_df.groupby('user')['url_count'].sum().reset_index()
    by_user.columns = ['User', 'Links']
    by_user = by_user[by_user['Links'] > 0].sort_values('Links', ascending=False).reset_index(drop=True)

    # Extract domains
    all_urls = []
    for url_list in clean_df['urls']:
        all_urls.extend(url_list)

    domains = []
    for url in all_urls:
        try:
            parsed = urlparse(url if url.startswith('http') else f'https://{url}')
            domain = parsed.netloc.replace('www.', '')
            if domain:
                domains.append(domain)
        except Exception:
            continue

    domain_counts = Counter(domains).most_common(15)
    top_domains = pd.DataFrame(domain_counts, columns=['Domain', 'Count']) if domain_counts else pd.DataFrame()

    # Links by month
    links_df = clean_df[clean_df['url_count'] > 0].copy()
    if not links_df.empty:
        links_df['year_month'] = links_df['date'].dt.to_period('M').astype(str)
        by_month = links_df.groupby('year_month')['url_count'].sum().reset_index()
        by_month.columns = ['Month', 'Links']
    else:
        by_month = pd.DataFrame()

    return {
        'total_links': total_links,
        'by_user': by_user,
        'top_domains': top_domains,
        'by_month': by_month,
    }


# ----- Phase 10: Media Analytics -----

# Known WhatsApp media placeholder patterns and their types
MEDIA_TYPE_PATTERNS = {
    'Image': ['image omitted', '<media omitted>'],
    'Video': ['video omitted'],
    'Audio': ['audio omitted'],
    'Document': ['document omitted'],
    'Sticker': ['sticker omitted'],
    'GIF': ['gif omitted'],
    'Contact': ['contact card omitted'],
}
MEDIA_FILE_EXTENSIONS = {
    'Image': ('.jpg', '.jpeg', '.png', '.webp', '.heic', '.bmp'),
    'GIF': ('.gif',),
    'Video': ('.mp4', '.3gp', '.mov', '.mkv'),
    'Audio': ('.opus', '.ogg', '.mp3', '.m4a', '.aac', '.wav'),
    'Document': ('.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx'),
    'Contact': ('.vcf',),
}


def classify_media_type(message: str) -> str:
    """Classify a WhatsApp media placeholder or an attached file name."""
    msg_lower = str(message).lower()
    for media_type, patterns in MEDIA_TYPE_PATTERNS.items():
        for pattern in patterns:
            if pattern in msg_lower and pattern != '<media omitted>':
                return media_type
    if '<media omitted>' in msg_lower or 'media omitted' in msg_lower:
        return 'Media (Unspecified)'
    for media_type, extensions in MEDIA_FILE_EXTENSIONS.items():
        if any(re.search(re.escape(ext) + r'(?:\b|\s|$)', msg_lower) for ext in extensions):
            return media_type
    return 'Other'


def media_analytics(df: pd.DataFrame, media_assets: list = None) -> dict:
    """
    Comprehensive media message analytics.
    Uses attached file metadata when available and WhatsApp placeholders otherwise.
    Generic '<Media omitted>' is classified as 'Media (Unspecified)'.
    """
    clean_df = df[df['user'] != 'group_notification'].copy()
    media_df = clean_df[clean_df['is_media']].copy()

    total_media = len(media_df)
    total_msgs = len(clean_df)
    media_pct = round((total_media / max(1, total_msgs)) * 100, 1)

    if total_media:
        by_user = media_df.groupby('user').size().reset_index(name='Media Count')
        by_user.columns = ['User', 'Media Count']
        by_user = by_user.sort_values('Media Count', ascending=False).reset_index(drop=True)

        media_df_copy = media_df.copy()
        media_df_copy['year_month'] = media_df_copy['date'].dt.to_period('M').astype(str)
        by_month = media_df_copy.groupby('year_month').size().reset_index(name='Count')
        by_month.columns = ['Month', 'Count']

    else:
        by_user = pd.DataFrame()
        by_month = pd.DataFrame()

    asset_lookup = {asset['id']: asset for asset in (media_assets or [])}
    attachment_rows = []
    referenced_asset_ids = []
    if 'media_asset_ids' in clean_df.columns:
        for row_index, row in clean_df.iterrows():
            for asset_id in row.get('media_asset_ids', []) or []:
                referenced_asset_ids.append(asset_id)
                asset = asset_lookup.get(asset_id)
                if asset:
                    attachment_rows.append({
                        'Asset ID': asset_id,
                        'Date': row['date'],
                        'User': row['user'],
                        'File': asset['name'],
                        'Type': asset['type'],
                        'Size (KB)': round(asset['size_bytes'] / 1024, 1),
                    })

    for asset in media_assets or []:
        if asset.get('message_index') is None:
            attachment_rows.append({
                'Asset ID': asset['id'],
                'Date': pd.NaT,
                'User': 'Unmatched',
                'File': asset['name'],
                'Type': asset['type'],
                'Size (KB)': round(asset['size_bytes'] / 1024, 1),
            })

    attachments = pd.DataFrame(
        attachment_rows,
        columns=['Asset ID', 'Date', 'User', 'File', 'Type', 'Size (KB)'],
    )
    attachment_ids = set(referenced_asset_ids)
    attachment_ids.update(
        asset['id'] for asset in (media_assets or []) if asset.get('message_index') is None
    )
    selected_assets = [asset_lookup[asset_id] for asset_id in attachment_ids if asset_id in asset_lookup]
    media_type_counts = Counter(asset['type'] for asset in selected_assets)
    for _, row in media_df.iterrows():
        linked_ids = [
            asset_id for asset_id in (row.get('media_asset_ids', []) or [])
            if asset_id in asset_lookup
        ]
        if not linked_ids:
            media_type_counts[classify_media_type(row['message'])] += 1
    type_dist = pd.DataFrame(
        [{'Type': media_type, 'Count': count} for media_type, count in media_type_counts.most_common()],
        columns=['Type', 'Count'],
    )

    return {
        'total_media': total_media,
        'media_percentage': media_pct,
        'by_user': by_user,
        'by_month': by_month,
        'type_distribution': type_dist,
        'total_attachments': len(selected_assets),
        'attachment_size_bytes': sum(asset['size_bytes'] for asset in selected_assets),
        'attachments': attachments,
    }


# ----- Phase 13: Chat Summary -----

def generate_chat_summary(df: pd.DataFrame) -> dict:
    """
    Generates a structured, factual summary of the entire chat.
    All data is derived from the dataframe — nothing is invented.
    """
    clean_df = df[df['user'] != 'group_notification']
    if clean_df.empty:
        return {'error': 'No messages to summarize.'}

    ext_stats = fetch_extended_stats('Overall', df)
    sentiment = analyze_sentiment('Overall', df)
    busy_users, _ = most_busy_users(df)
    emoji_df = emoji_helper('Overall', df)
    link_data = link_analytics(df)
    media_data = media_analytics(df)
    common_words = most_common_words('Overall', df, top_n=10)
    week_map = week_activity_map('Overall', df)
    hour_counts = clean_df['hour'].value_counts()

    # Most active dates
    date_counts = clean_df['only_date'].value_counts()
    top_dates = date_counts.head(3)

    # Most active hours
    top_hours = hour_counts.head(3)

    return {
        'chat_duration': ext_stats['chat_duration'],
        'start_date': ext_stats.get('start_date'),
        'end_date': ext_stats.get('end_date'),
        'total_messages': ext_stats['total_messages'],
        'total_words': ext_stats['total_words'],
        'participants': ext_stats['users_count'],
        'participant_names': [u for u in clean_df['user'].unique()],
        'most_active_users': busy_users.head(5).to_dict() if not busy_users.empty else {},
        'most_active_dates': {str(d): int(c) for d, c in top_dates.items()},
        'most_active_hours': {f"{h:02d}:00": int(c) for h, c in top_hours.items()},
        'most_active_day_of_week': str(week_map.idxmax()) if not week_map.empty else 'N/A',
        'top_keywords': common_words['word'].head(10).tolist() if not common_words.empty else [],
        'sentiment': {
            'overall_score': sentiment['overall_score'],
            'positive': sentiment['pos_percent'],
            'neutral': sentiment['neu_percent'],
            'negative': sentiment['neg_percent'],
        },
        'media_count': media_data['total_media'],
        'media_percentage': media_data['media_percentage'],
        'links_count': link_data['total_links'],
        'top_emojis': emoji_df.head(5).to_dict('records') if not emoji_df.empty else [],
        'avg_words_per_msg': ext_stats['avg_words_per_msg'],
        'avg_msgs_per_day': ext_stats['avg_msgs_per_day'],
    }


# ----- Advanced Intelligence Layer -----

def generate_advanced_insights(df: pd.DataFrame) -> dict:
    """
    Produces a high-level intelligence assessment of the conversation.
    Includes engagement index, anomaly detection, and user-balance scoring.
    """
    clean_df = df[df['user'] != 'group_notification'].copy()
    if clean_df.empty:
        return {
            'engagement_score': 0.0,
            'anomalies': [],
            'user_balance': {
                'leader': None,
                'top_share_percent': 0.0,
                'balance_index': 0.0,
                'distribution': {},
            },
            'peak_window': {'day': 'N/A', 'hour': 'N/A'},
            'summary': 'No meaningful conversation data available.'
        }

    total_msgs = len(clean_df)
    participants = clean_df['user'].nunique()
    active_days = clean_df['only_date'].nunique()
    avg_msgs_per_day = total_msgs / max(1, active_days)
    avg_words_per_message = clean_df['word_count'].mean() if 'word_count' in clean_df.columns else 0.0
    emoji_rate = (clean_df['emoji_count'] > 0).mean() * 100
    media_rate = clean_df['is_media'].mean() * 100
    link_rate = (clean_df['url_count'] > 0).mean() * 100

    busy_users, user_pct = most_busy_users(df)
    top_user = busy_users.index[0] if not busy_users.empty else None
    top_share = float(user_pct['percent'].max() / 100) if not user_pct.empty else 0.0
    user_counts = clean_df['user'].value_counts()
    user_distribution = {
        str(user): round((count / total_msgs) * 100, 2)
        for user, count in user_counts.items()
    }

    participation_score = min(100.0, (participants / max(1, min(10, total_msgs))) * 100)
    activity_score = min(100.0, avg_msgs_per_day * 10)
    richness_score = min(100.0, (emoji_rate + link_rate + media_rate + min(100.0, avg_words_per_message * 2)) / 4)
    engagement_score = round((participation_score * 0.35) + (activity_score * 0.35) + (richness_score * 0.30), 2)

    anomalies = []
    if top_share > 0.6:
        anomalies.append({
            'type': 'dominant_speaker',
            'severity': 'medium',
            'message': f"{top_user} contributes {round(top_share * 100, 1)}% of the chat volume, which may indicate a highly dominant conversational pattern."
        })
    if active_days > 0:
        daily_counts = clean_df['only_date'].value_counts()
        if not daily_counts.empty:
            std_dev = float(daily_counts.std(ddof=0)) if len(daily_counts) > 1 else 0.0
            if std_dev > avg_msgs_per_day * 1.2:
                anomalies.append({
                    'type': 'activity_spike',
                    'severity': 'high',
                    'message': 'Message volume is uneven across dates, suggesting bursts of high engagement or temporary conversations peaks.'
                })
    if emoji_rate < 10:
        anomalies.append({
            'type': 'low_emoji_usage',
            'severity': 'low',
            'message': 'Emoji usage is unusually low for a chat this size, which may indicate a more formal or transactional tone.'
        })
    if link_rate > 30:
        anomalies.append({
            'type': 'link_heavy',
            'severity': 'medium',
            'message': 'The chat contains a strong link-sharing pattern, suggesting frequent external reference sharing.'
        })

    # The balance index rewards even participation; a higher value means more balanced discussion.
    balance_index = 100.0
    if participants > 1 and top_share > 0:
        balance_index = max(0.0, round((1 - top_share) * 100, 2))

    peak_day = clean_df['day_name'].value_counts().idxmax() if not clean_df.empty else 'N/A'
    peak_hour = clean_df['hour'].value_counts().idxmax() if not clean_df.empty else 'N/A'

    return {
        'engagement_score': engagement_score,
        'anomalies': anomalies,
        'user_balance': {
            'leader': top_user,
            'top_share_percent': round(top_share * 100, 2),
            'balance_index': balance_index,
            'distribution': user_distribution,
        },
        'peak_window': {
            'day': peak_day,
            'hour': f"{peak_hour:02d}:00" if isinstance(peak_hour, (int, np.integer)) else 'N/A'
        },
        'summary': (
            f"This chat shows a {engagement_score:.1f}/100 engagement score, with {participants} active participants, "
            f"{total_msgs} messages and a predominant activity peak on {peak_day}."
        )
    }
