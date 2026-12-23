"""
chatbot.py — Enhanced AI chatbot engine for WhatsApp Conversation Intelligence.

New capabilities (v4 — Gemini AI powered):
- Gemini 1.5 Flash as the primary reasoning engine with full chat context
- 20+ intent handlers for structured data (tables, charts, downloads)
- Graceful fallback to keyword matching when Gemini is unavailable
- Commands: share analysis, top senders, monthly report, compare, heatmap, timeline,
  word cloud request, search messages, most silent user, group health score,
  busiest week, link report, media report, full report, chat facts, fun stats
- Returns (response_text, intent_name, action_data) where action_data is a dict
  that app.py can use to render extra Streamlit widgets (charts, tables, downloads).
"""

import re
import io
import json
import os
from difflib import SequenceMatcher
import pandas as pd
from collections import Counter
import emoji as emoji_lib
from analyzer import (
    fetch_stats, most_busy_users, most_common_words, emoji_helper,
    week_activity_map, month_activity_map, analyze_sentiment,
    fetch_extended_stats, calculate_response_times, format_response_time,
    link_analytics, media_analytics, generate_chat_summary,
    monthly_timeline, daily_timeline, activity_heatmap
)
from database import log_chatbot_query

# ─────────────────────────────────────────────────────────────────────
# GEMINI AI SETUP
# ─────────────────────────────────────────────────────────────────────
_gemini_client = None
_gemini_available = False

_SYSTEM_INSTRUCTION = (
    "You are an expert WhatsApp chat analyst assistant. "
    "You are given structured statistics about a WhatsApp conversation. "
    "Answer the user's question clearly, concisely and in Markdown. "
    "Use emojis sparingly. Be factual — only state information that is "
    "present in the data provided. If something is unknown, say so."
)


def _init_gemini():
    """Initialise Gemini once and cache the result."""
    global _gemini_client, _gemini_available
    if _gemini_available:
        return True
    try:
        from google import genai
        api_key = (
            os.environ.get("GEMINI_API_KEY") or
            os.environ.get("GOOGLE_API_KEY") or
            _load_key_from_secrets()
        )
        if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
            return False
        _gemini_client = genai.Client(api_key=api_key)
        _gemini_available = True
        return True
    except Exception:
        return False


def _load_key_from_secrets():
    """Try to read the API key from .streamlit/secrets.toml."""
    try:
        secrets_path = os.path.join(os.path.dirname(__file__), ".streamlit", "secrets.toml")
        if os.path.exists(secrets_path):
            with open(secrets_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("GEMINI_API_KEY") or line.startswith("GOOGLE_API_KEY"):
                        parts = line.split("=", 1)
                        if len(parts) == 2:
                            return parts[1].strip().strip('"').strip("'")
    except Exception:
        pass
    return None


def _build_chat_context(df: pd.DataFrame) -> str:
    """Build a rich text summary of the chat data to inject as Gemini context."""
    try:
        clean_df = df[df['user'] != 'group_notification']
        all_users = clean_df['user'].unique().tolist()
        stats = fetch_stats('Overall', df)
        ext = fetch_extended_stats('Overall', df)
        sent = analyze_sentiment('Overall', df)
        busy_users, user_pct = most_busy_users(df)

        lines = [
            "=== WhatsApp Chat Statistics ===",
            f"Total Messages: {stats['total_messages']:,}",
            f"Total Words: {stats['total_words']:,}",
            f"Media Shared: {stats['media_count']:,}",
            f"Links Shared: {stats['links_count']:,}",
            f"Participants ({len(all_users)}): {', '.join(all_users)}",
            f"Chat Duration: {ext.get('chat_duration', 'N/A')}",
            f"Avg Messages/Day: {ext.get('avg_msgs_per_day', 'N/A')}",
            f"Avg Words/Message: {ext.get('avg_words_per_msg', 'N/A')}",
            f"Overall Sentiment: {sent['pos_percent']}% Positive, "
            f"{sent['neu_percent']}% Neutral, {sent['neg_percent']}% Negative",
            "",
            "=== Per-User Message Counts ===",
        ]

        for u, c in busy_users.head(10).items():
            pct_row = user_pct[user_pct['user'] == u]['percent']
            pct = pct_row.values[0] if not pct_row.empty else 0
            lines.append(f"  {u}: {c:,} messages ({pct}%)")

        # Busiest month & day
        try:
            month_map = month_activity_map('Overall', df)
            top_month = month_map.idxmax()
            lines.append(f"\nMost Active Month: {top_month} ({int(month_map.max()):,} messages)")
        except Exception:
            pass

        try:
            week_map = week_activity_map('Overall', df)
            top_day = week_map.idxmax()
            lines.append(f"Most Active Day of Week: {top_day} ({int(week_map.max()):,} messages)")
        except Exception:
            pass

        # Busiest hour
        try:
            hour_counts = clean_df['hour'].value_counts()
            if not hour_counts.empty:
                top_hour = hour_counts.index[0]
                lines.append(
                    f"Peak Hour: {top_hour:02d}:00-{(top_hour + 1) % 24:02d}:00 "
                    f"({hour_counts.iloc[0]:,} messages)"
                )
        except Exception:
            pass

        # Top emojis
        try:
            emoji_df = emoji_helper('Overall', df)
            if not emoji_df.empty:
                top_emojis = ', '.join(
                    f"{r['emoji']}({r['count']})" for _, r in emoji_df.head(5).iterrows()
                )
                lines.append(f"Top Emojis: {top_emojis}")
        except Exception:
            pass

        # Top words
        try:
            words_df = most_common_words('Overall', df, top_n=10)
            if not words_df.empty:
                top_words = ', '.join(
                    f"{r['word']}({r['count']})" for _, r in words_df.head(5).iterrows()
                )
                lines.append(f"Top Words: {top_words}")
        except Exception:
            pass

        # Per-user sentiment
        lines.append("\n=== Per-User Sentiment ===")
        for u in all_users[:8]:
            try:
                u_sent = analyze_sentiment(u, df)
                lines.append(
                    f"  {u}: score={u_sent['overall_score']}, "
                    f"{u_sent['pos_percent']}% pos / {u_sent['neg_percent']}% neg"
                )
            except Exception:
                pass

        return "\n".join(lines)
    except Exception as e:
        return f"Chat data available but context generation failed: {e}"


def _ask_gemini(user_query: str, df: pd.DataFrame) -> str | None:
    """Send query + chat context to Gemini. Returns response text or None on failure."""
    if not _init_gemini():
        return None
    try:
        from google import genai
        from google.genai import types
        context = _build_chat_context(df)
        prompt = (
            f"{_SYSTEM_INSTRUCTION}\n\n"
            f"=== Chat Data ===\n{context}\n\n"
            f"=== User Question ===\n{user_query}\n\n"
            "Answer based strictly on the data above. Use Markdown. Be concise but complete."
        )
        response = _gemini_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=1024,
            )
        )
        return response.text.strip() if response.text else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────
# MONTH HELPERS
# ─────────────────────────────────────────────────────────────────────
MONTHS = ['january', 'february', 'march', 'april', 'may', 'june',
          'july', 'august', 'september', 'october', 'november', 'december']

_QUERY_VOCABULARY = set((
    "share export download analysis report chat message monthly month weekly week "
    "heatmap activity grid hourly word cloud frequency search find containing "
    "link links url website media photo video image sticker attachment facts "
    "trivia interesting health engagement score silent least quiet ghost top "
    "sender user member participant starter initiate first night late midnight "
    "owl early morning longest biggest words text fastest quick reply responder "
    "who sent most active busiest how many total count sentiment mood positive "
    "negative tone feeling emotion summary summarize overview highlights analyze "
    "happened explain synopsis compare comparison versus response time quickly "
    "average messages per day duration started last emoji common frequent popular "
    "help commands instructions hello start"
).split())


def _normalize_query(query: str) -> str:
    """Correct obvious misspellings of chatbot command terms without changing names."""
    def correct_token(match):
        token = match.group(0)
        lowered = token.lower()
        if len(lowered) < 4:
            return token

        best_word = None
        best_score = 0.0
        second_score = 0.0
        for candidate in _QUERY_VOCABULARY:
            if abs(len(candidate) - len(lowered)) > 2:
                continue
            score = SequenceMatcher(None, lowered, candidate).ratio()
            if score > best_score:
                second_score = best_score
                best_word = candidate
                best_score = score
            elif score > second_score:
                second_score = score

        if best_score < 0.82 or (best_score - second_score) < 0.035:
            return token
        if token.isupper():
            return best_word.upper()
        if token[:1].isupper():
            return best_word.capitalize()
        return best_word

    return re.sub(r"[A-Za-z]+", correct_token, query or "")


def _extract_month(q: str):
    """Return the first month name found in q (capitalized), or None."""
    for m in MONTHS:
        if m in q:
            return m.capitalize()
    return None


def _extract_number(q: str, default=10):
    """Return the first integer found in q, or default."""
    nums = re.findall(r'\b(\d+)\b', q)
    return int(nums[0]) if nums else default


# ─────────────────────────────────────────────────────────────────────
# INTENT IDENTIFICATION
# ─────────────────────────────────────────────────────────────────────
def identify_intent(query: str) -> str:
    """Identifies the intent of the user's natural language question."""
    q = _normalize_query(query).lower().strip()

    # ── Actionable commands first ──
    if any(k in q for k in ['share analysis', 'export analysis', 'download analysis',
                             'export report', 'download report', 'share report', 'download csv']):
        return 'share_analysis'
    if any(k in q for k in ['share chat', 'export chat', 'export messages',
                             'download chat', 'download messages', 'download txt']):
        return 'export_chat'
    if any(k in q for k in ['monthly report', 'month by month', 'monthly breakdown',
                             'per month messages', 'messages each month', 'by month']):
        return 'monthly_report'
    if any(k in q for k in ['weekly report', 'week by week', 'weekly breakdown',
                             'per week', 'messages each week', 'by day of week']):
        return 'weekly_report'
    if any(k in q for k in ['heatmap', 'heat map', 'activity grid', 'hourly heatmap']):
        return 'heatmap'
    if any(k in q for k in ['word cloud', 'wordcloud', 'word frequency', 'common words cloud']):
        return 'wordcloud'
    if any(k in q for k in ['search message', 'find message', 'look for message',
                             'search for', 'messages containing', 'messages with the word', 'find word']):
        return 'search_messages'
    if any(k in q for k in ['link report', 'all links', 'list links', 'show links',
                             'what links', 'urls shared', 'links report']):
        return 'link_report'
    if any(k in q for k in ['media report', 'all media', 'list media', 'show media',
                             'who sent most media', 'media shared']):
        return 'media_report'
    if any(k in q for k in ['fun fact', 'fun stats', 'interesting fact',
                             'chat facts', 'chat trivia', 'give me a fact', 'facts', 'trivia', 'something interesting']):
        return 'fun_facts'
    if any(k in q for k in ['health score', 'group health', 'chat health',
                             'conversation health', 'engagement score', 'health', 'group score', 'how active is this group']):
        return 'health_score'
    if any(k in q for k in ['most silent', 'least active', 'who messages the least',
                             'who is quiet', 'least messages', 'ghost', 'quietest', 'who talks least', 'silent member']):
        return 'most_silent'
    if re.search(r'\btop\s+\d+\b', q) or any(k in q for k in ['top senders', 'top 5', 'top 10', 'leaderboard',
                             'ranking', 'most active users', 'top users', 'top members']):
        return 'top_senders'
    if any(k in q for k in ['conversation starter', 'who starts', 'who initiates',
                             'first to message', 'who messages first', 'starter']):
        return 'conversation_starter'
    if any(k in q for k in ['night owl', 'late night', 'midnight messages',
                             'who chats at night', 'active at night', 'night chat', 'late chatting']):
        return 'night_owl'
    if any(k in q for k in ['early bird', 'morning messages', 'morning chat',
                             'who chats in morning', 'active in morning', 'morning chatter']):
        return 'early_bird'
    if any(k in q for k in ['longest message', 'biggest message', 'most words in one message', 'longest text', 'wall of text']):
        return 'longest_message'
    if any(k in q for k in ['quick reply', 'fastest reply', 'who replies fastest',
                             'best responder', 'quickest', 'reply speed', 'fast responder']):
        return 'fastest_responder'

    # ── Informational intents ──
    if any(k in q for k in ['who sent the most', 'top sender', 'most active user',
                             'who talks the most', 'busiest user', 'top user', 'who speaks the most',
                             'who talks more', 'who speaks more', 'most messages', 'who sent more',
                             'busiest chatter', 'who texted most', 'who texted the most']):
        return 'top_sender'
    if any(k in q for k in ['how many message', 'total message', 'number of message',
                             'message count', 'count of message']):
        if _extract_month(q):
            return 'messages_in_month'
        return 'total_messages'
    if any(k in q for k in ['how many word', 'total word', 'word count']):
        return 'total_words'
    if any(k in q for k in ['media', 'photos', 'videos', 'images', 'stickers', 'attachments']):
        return 'media_count'
    if any(k in q for k in ['link', 'url', 'website', 'links shared']):
        return 'links_count'
    if any(k in q for k in ['most active month', 'peak month', 'which month', 'busiest month']):
        return 'busiest_month'
    if any(k in q for k in ['most active day', 'peak day', 'which day', 'busiest day', 'day of the week']):
        return 'busiest_day'
    if any(k in q for k in ['peak hour', 'busiest hour', 'what time', 'active time', 'which hour']):
        return 'busiest_hour'
    if any(k in q for k in ['emoji', 'emojis', 'smileys', 'reactions']):
        return 'top_emoji'
    if any(k in q for k in ['common word', 'frequent word', 'most used word', 'top word', 'popular word']):
        return 'top_word'
    if any(k in q for k in ['sentiment', 'mood', 'positive or negative', 'tone', 'feeling', 'vibe',
                             'happy or sad', 'emotion', 'emotions', 'positivity', 'sentiment analysis']):
        return 'sentiment'
    if any(k in q for k in ['summary', 'summarize', 'overview', 'highlights', 'tell me about the chat',
                             'analyze', 'analyse', 'analysis', 'what happened', 'explain', 'what is this chat', 'synopsis']):
        return 'summary'
    if any(k in q for k in ['who are the users', 'list participants', 'members', 'people in chat', 'who is in', 'participant list']):
        return 'user_list'
    if any(k in q for k in ['compare', 'comparison', 'versus', 'vs']):
        return 'compare_users'
    if any(k in q for k in ['response time', 'reply time', 'how fast', 'how quickly', 'reply speed']):
        return 'response_time'
    if any(k in q for k in ['average message', 'avg message', 'messages per day']):
        return 'avg_messages'
    if any(k in q for k in ['duration', 'how long', 'chat started', 'first message', 'last message']):
        return 'chat_duration'
    if any(k in q for k in ['activity for', 'show activity', 'stats for', 'info on', 'info about']):
        return 'user_activity'
    if any(k in q for k in ['help', 'what can you do', 'what can you help', 'commands', 'instructions',
                             'hello', 'hi', 'hey', 'start', 'how to use', 'help me']):
        return 'help'

    return 'user_specific_or_general'


# ─────────────────────────────────────────────────────────────────────
# MAIN ANSWER FUNCTION
# ─────────────────────────────────────────────────────────────────────
def answer_question(query: str, df: pd.DataFrame, session_id: int = None) -> tuple:
    """
    Answers natural language questions and executes commands about the chat data.

    Strategy:
    1. For actionable/structured intents (exports, charts, tables) → run intent handler.
    2. For informational questions → try Gemini AI first; fall back to intent handler.
    3. For unrecognised queries → try Gemini AI; show helpful fallback if unavailable.

    Returns:
        (response_text: str, intent: str, action_data: dict | None)

    action_data keys (all optional):
        - 'table'      : pd.DataFrame to render as st.dataframe
        - 'csv_bytes'  : bytes for st.download_button
        - 'csv_name'   : filename for download
        - 'json_bytes' : bytes for JSON download
        - 'json_name'  : filename for JSON download
        - 'metric_list': list of (label, value) pairs for st.metric
        - 'chart_df'   : pd.DataFrame with 'label' + 'value' for bar chart
    """
    if df is None or df.empty:
        return (
            "⚠️ Please upload or select a WhatsApp chat file first before asking questions.",
            "no_data",
            None
        )

    normalized_query = _normalize_query(query)
    intent = identify_intent(normalized_query)
    q_lower = normalized_query.lower().strip()

    # ── Intents that always need structured handlers (data/exports/charts) ──
    STRUCTURED_INTENTS = {
        'share_analysis', 'export_chat', 'monthly_report', 'weekly_report',
        'link_report', 'media_report', 'search_messages', 'top_senders',
        'heatmap', 'wordcloud', 'longest_message', 'fastest_responder',
        'health_score', 'compare_users',
    }

    # ── Intents where Gemini adds the most value over keyword matching ──
    AI_PREFERRED_INTENTS = {
        'summary', 'fun_facts', 'sentiment', 'top_sender', 'top_word',
        'top_emoji', 'busiest_month', 'busiest_day', 'busiest_hour',
        'night_owl', 'early_bird', 'conversation_starter', 'most_silent',
        'total_messages', 'total_words', 'media_count', 'links_count',
        'avg_messages', 'chat_duration', 'response_time', 'user_list',
        'messages_in_month', 'user_activity', 'user_specific_or_general', 'help',
    }

    clean_df = df[df['user'] != 'group_notification']
    stats = fetch_stats('Overall', df)
    all_users = [u for u in df['user'].unique() if u != 'group_notification']
    action_data = None

    try:
        # ══════════════════════════════════════════════════════════════════
        # GEMINI AI — primary brain for all informational / free-form queries
        # Structured intents (exports, tables, charts) always use handlers.
        # ══════════════════════════════════════════════════════════════════
        if intent in AI_PREFERRED_INTENTS and intent != 'help':
            ai_response = _ask_gemini(normalized_query, df)
            if ai_response:
                # For user-specific intents, still try to attach action data
                if intent == 'user_activity' or intent == 'user_specific_or_general':
                    matched_user = next((u for u in all_users if u.lower() in q_lower), None)
                    if matched_user:
                        try:
                            u_stats = fetch_stats(matched_user, df)
                            u_sent = analyze_sentiment(matched_user, df)
                            action_data = {
                                'metric_list': [
                                    ("Messages", f"{u_stats['total_messages']:,}"),
                                    ("Words", f"{u_stats['total_words']:,}"),
                                    ("Media", f"{u_stats['media_count']:,}"),
                                    ("Sentiment", f"{u_sent['overall_score']}"),
                                ]
                            }
                        except Exception:
                            pass
                # Log and return Gemini's answer
                if session_id:
                    try:
                        log_chatbot_query(session_id, query, ai_response, f"ai_{intent}")
                    except Exception:
                        pass
                return ai_response, f"ai_{intent}", action_data

        # ── HELP ──────────────────────────────────────────────────────────
        if intent == 'help':
            response = (
                "🤖 **Here's what I can do for you:**\n\n"
                "**📊 Analysis Commands:**\n"
                "- *Summarize this chat* — Full executive summary\n"
                "- *Who sent the most messages?* — Top sender\n"
                "- *Top 5 senders* — Leaderboard\n"
                "- *Who is the most silent?* — Least active user\n"
                "- *Compare [User A] and [User B]* — Side-by-side stats\n"
                "- *Show activity for [Name]* — Full profile\n\n"
                "**📅 Time-Based:**\n"
                "- *Monthly report* — Messages by month table\n"
                "- *Weekly report* — Messages by day of week\n"
                "- *Messages in January* — Month-specific count\n"
                "- *Most active month / day / hour*\n\n"
                "**🎯 Fun & Insights:**\n"
                "- *Fun facts* — Surprising chat stats\n"
                "- *Group health score* — Engagement rating\n"
                "- *Night owl* — Who chats late at night?\n"
                "- *Early bird* — Who messages in the morning?\n"
                "- *Conversation starter* — Who initiates chats?\n"
                "- *Fastest responder* — Who replies quickest?\n"
                "- *Longest message* — The wall-of-text champion\n\n"
                "**📤 Export Commands:**\n"
                "- *Share analysis* — Download full analysis as CSV\n"
                "- *Export chat* — Download all messages as CSV\n"
                "- *Link report* — Download all shared links\n"
                "- *Media report* — Media sharing breakdown\n\n"
                "**🔍 Search:**\n"
                "- *Search messages containing [word]* — Find specific messages\n"
            )

        # ── SHARE ANALYSIS (Download full stats CSV) ───────────────────
        elif intent == 'share_analysis':
            busy_users, user_pct = most_busy_users(df)
            rt = calculate_response_times(df)
            sent = analyze_sentiment('Overall', df)
            ext = fetch_extended_stats('Overall', df)

            rows = []
            for u in all_users:
                u_stats = fetch_stats(u, df)
                u_sent = analyze_sentiment(u, df)
                u_rt = rt['by_user']
                u_rt_val = "N/A"
                if not u_rt.empty and u in u_rt['user'].values:
                    u_avg = u_rt[u_rt['user'] == u]['avg_response'].values[0]
                    u_rt_val = format_response_time(u_avg)
                rows.append({
                    'User': u,
                    'Messages': u_stats['total_messages'],
                    'Words': u_stats['total_words'],
                    'Media': u_stats['media_count'],
                    'Links': u_stats['links_count'],
                    'Avg Response Time': u_rt_val,
                    'Positive %': u_sent['pos_percent'],
                    'Neutral %': u_sent['neu_percent'],
                    'Negative %': u_sent['neg_percent'],
                    'Sentiment Score': u_sent['overall_score'],
                })
            analysis_df = pd.DataFrame(rows)
            csv_bytes = analysis_df.to_csv(index=False).encode('utf-8')

            response = (
                f"📤 **Analysis Ready to Download!**\n\n"
                f"Your full per-user analysis includes:\n"
                f"- ✅ {len(all_users)} participants\n"
                f"- 📊 Messages, Words, Media, Links per user\n"
                f"- ⏱️ Avg Response Times\n"
                f"- 🧠 Sentiment scores (Pos/Neu/Neg)\n\n"
                f"Click the **Download** button below ⬇️"
            )
            action_data = {
                'table': analysis_df,
                'csv_bytes': csv_bytes,
                'csv_name': 'whatsapp_analysis.csv',
            }

        # ── EXPORT CHAT (Download raw messages) ────────────────────────
        elif intent == 'export_chat':
            export_df = clean_df[['date', 'user', 'message']].copy()
            export_df.columns = ['Date', 'User', 'Message']
            csv_bytes = export_df.to_csv(index=False).encode('utf-8')
            response = (
                f"📥 **Chat Export Ready!**\n\n"
                f"- 💬 **{len(export_df):,}** messages exported\n"
                f"- 👥 **{len(all_users)}** participants\n"
                f"- 📅 Date range included\n\n"
                f"Click the **Download** button below ⬇️"
            )
            action_data = {
                'csv_bytes': csv_bytes,
                'csv_name': 'whatsapp_chat_export.csv',
                'table': export_df.head(10),
            }

        # ── MONTHLY REPORT ─────────────────────────────────────────────
        elif intent == 'monthly_report':
            timeline = monthly_timeline('Overall', df)
            if not timeline.empty:
                tbl = timeline.rename(columns={'message': 'Messages', 'time': 'Month-Year'})
                tbl = tbl[['Month-Year', 'Messages']].copy()
                tbl['Messages'] = tbl['Messages'].astype(int)
                csv_bytes = tbl.to_csv(index=False).encode('utf-8')
                peak_row = tbl.loc[tbl['Messages'].idxmax()]
                response = (
                    f"📅 **Monthly Message Report**\n\n"
                    f"- 📊 **{len(tbl)}** months of data\n"
                    f"- 🏆 **Peak Month**: {peak_row['Month-Year']} ({peak_row['Messages']:,} messages)\n"
                    f"- 📈 **Total**: {tbl['Messages'].sum():,} messages\n\n"
                    f"Full breakdown shown below ⬇️"
                )
                action_data = {
                    'table': tbl,
                    'csv_bytes': csv_bytes,
                    'csv_name': 'monthly_report.csv',
                    'chart_df': pd.DataFrame({
                        'label': tbl['Month-Year'].tolist(),
                        'value': tbl['Messages'].tolist()
                    })
                }
            else:
                response = "⚠️ Not enough data for a monthly report."

        # ── WEEKLY REPORT ──────────────────────────────────────────────
        elif intent == 'weekly_report':
            week_map = week_activity_map('Overall', df)
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            week_map = week_map.reindex([d for d in day_order if d in week_map.index])
            tbl = pd.DataFrame({'Day': week_map.index, 'Messages': week_map.values})
            peak = tbl.loc[tbl['Messages'].idxmax()]
            response = (
                f"📆 **Weekly Activity Report**\n\n"
                f"- 🏆 **Most Active Day**: {peak['Day']} ({int(peak['Messages']):,} messages)\n"
                f"- 🗓️ Full day-by-day breakdown below ⬇️"
            )
            action_data = {
                'table': tbl,
                'chart_df': pd.DataFrame({'label': tbl['Day'].tolist(), 'value': tbl['Messages'].tolist()})
            }

        # ── LINK REPORT ────────────────────────────────────────────────
        elif intent == 'link_report':
            link_data = link_analytics(df)
            response = (
                f"🔗 **Link Report**\n\n"
                f"- 🌐 **Total Links**: {stats['links_count']:,} URLs shared\n"
            )
            if not link_data['top_domains'].empty:
                top = link_data['top_domains'].iloc[0]
                response += f"- 🏆 **Top Domain**: {top['Domain']} ({top['Count']} links)\n"
            response += "\nFull domain breakdown below ⬇️"
            if not link_data['top_domains'].empty:
                csv_bytes = link_data['top_domains'].to_csv(index=False).encode('utf-8')
                action_data = {
                    'table': link_data['top_domains'],
                    'csv_bytes': csv_bytes,
                    'csv_name': 'link_report.csv',
                }

        # ── MEDIA REPORT ───────────────────────────────────────────────
        elif intent == 'media_report':
            media_data = media_analytics(df)
            pct = round((stats['media_count'] / max(1, stats['total_messages'])) * 100, 1)
            response = (
                f"📷 **Media Report**\n\n"
                f"- 📦 **Total Media**: {stats['media_count']:,} items ({pct}% of chat)\n"
            )
            if not media_data['type_distribution'].empty:
                type_summary = ", ".join(
                    f"{row['Type']}: {row['Count']}"
                    for _, row in media_data['type_distribution'].iterrows()
                )
                response += f"- 📊 **By type**: {type_summary}\n"
            if not media_data['by_user'].empty:
                top = media_data['by_user'].iloc[0]
                response += f"- 🏆 **Top Media Sharer**: {top['User']} ({top['Media Count']} items)\n"
            response += "\nFull breakdown below ⬇️"
            if not media_data['by_user'].empty:
                csv_bytes = media_data['by_user'].to_csv(index=False).encode('utf-8')
                action_data = {
                    'table': media_data['by_user'],
                    'csv_bytes': csv_bytes,
                    'csv_name': 'media_report.csv',
                }

        # ── SEARCH MESSAGES ────────────────────────────────────────────
        elif intent == 'search_messages':
            # Extract the search keyword — everything after "containing"/"for"/"with"
            keyword = None
            for marker in ['containing ', 'messages with ', 'messages about ',
                           'search for ', 'find message ', 'look for ']:
                if marker in q_lower:
                    keyword = q_lower.split(marker, 1)[1].strip().strip('"\'')
                    break
            if not keyword:
                # Try extracting quoted text
                quoted = re.findall(r'["\'](.+?)["\']', query)
                keyword = quoted[0] if quoted else None

            if keyword:
                mask = clean_df['message'].str.lower().str.contains(re.escape(keyword), na=False)
                results = clean_df[mask][['date', 'user', 'message']].copy()
                results.columns = ['Date', 'User', 'Message']
                count = len(results)
                response = (
                    f"🔍 **Search Results for '{keyword}'**\n\n"
                    f"- Found **{count:,}** message(s) containing *'{keyword}'*\n"
                )
                if count > 0:
                    senders = results['User'].value_counts()
                    response += f"- Sent by: {', '.join(f'**{u}** ({c})' for u, c in senders.head(3).items())}\n"
                    response += "\nShowing top results below ⬇️"
                    csv_bytes = results.to_csv(index=False).encode('utf-8')
                    action_data = {
                        'table': results.head(20),
                        'csv_bytes': csv_bytes,
                        'csv_name': f'search_{keyword[:20]}.csv',
                    }
                else:
                    response += "- No messages matched this keyword."
            else:
                response = (
                    "🔍 **Search Messages**\n\n"
                    "Please specify a keyword. Examples:\n"
                    "- *Search messages containing 'hello'*\n"
                    "- *Find messages with 'meeting'*\n"
                    "- *Look for messages about 'birthday'*"
                )

        # ── TOP SENDERS LEADERBOARD ────────────────────────────────────
        elif intent == 'top_senders':
            n = _extract_number(q_lower, default=5)
            busy_users, user_pct = most_busy_users(df)
            top_n = busy_users.head(n)
            response = f"🏆 **Top {n} Message Senders**\n\n"
            rows = []
            for rank, (user, count) in enumerate(top_n.items(), 1):
                pct_rows = user_pct[user_pct['user'] == user]['percent']
                pct = pct_rows.values[0] if not pct_rows.empty else 0
                medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f"{rank}."
                response += f"{medal} **{user}**: {count:,} messages ({pct}%)\n"
                rows.append({'Rank': rank, 'User': user, 'Messages': count, 'Share %': pct})
            tbl = pd.DataFrame(rows)
            action_data = {
                'table': tbl,
                'chart_df': pd.DataFrame({'label': tbl['User'].tolist(), 'value': tbl['Messages'].tolist()})
            }

        # ── FUN FACTS ──────────────────────────────────────────────────
        elif intent == 'fun_facts':
            busy_users, _ = most_busy_users(df)
            ext = fetch_extended_stats('Overall', df)
            hour_counts = clean_df['hour'].value_counts()
            top_hour = hour_counts.index[0] if not hour_counts.empty else '?'

            # Avg message length
            avg_chars = round(clean_df['message'].str.len().mean(), 1)

            # Most question-asking user (messages ending in ?)
            q_msgs = clean_df[clean_df['message'].str.endswith('?')]
            top_questioner = q_msgs['user'].value_counts().index[0] if not q_msgs.empty else "N/A"

            # Longest message sender
            longest_idx = clean_df['message'].str.len().idxmax()
            longest_sender = clean_df.loc[longest_idx, 'user'] if not clean_df.empty else "N/A"
            longest_len = clean_df.loc[longest_idx, 'message'] if not clean_df.empty else ""

            response = (
                f"🎲 **Fun Chat Facts**\n\n"
                f"💬 **Average message length**: {avg_chars} characters\n"
                f"⏰ **Peak chat hour**: {top_hour:02d}:00 - {(top_hour+1)%24:02d}:00\n"
                f"📆 **Chat active for**: {ext.get('chat_duration', 'N/A')}\n"
                f"❓ **Most questions asked by**: {top_questioner}\n"
                f"📜 **Longest message by**: {longest_sender} ({len(longest_len):,} chars!)\n"
                f"💬 **Daily avg**: {ext.get('avg_msgs_per_day', '?')} messages/day\n"
                f"🔤 **Words per message**: ~{ext.get('avg_words_per_msg', '?')} words\n"
            )

        # ── GROUP HEALTH SCORE ─────────────────────────────────────────
        elif intent == 'health_score':
            sent = analyze_sentiment('Overall', df)
            ext = fetch_extended_stats('Overall', df)
            busy_users, user_pct = most_busy_users(df)
            rt = calculate_response_times(df)

            # Participation spread (how evenly are messages distributed?)
            if len(all_users) > 1 and not user_pct.empty:
                top_share = float(user_pct['percent'].max())
                participation_score = round(max(0, (1 - top_share / 100) * 100), 1)
            else:
                participation_score = 50.0

            # Positivity score
            positivity_score = float(sent['pos_percent'])

            # Response speed score (faster = better, cap at 100)
            speed_score = 60.0
            if rt['total_responses'] > 0:
                avg_s = rt['avg_seconds']
                speed_score = round(max(0, min(100, 100 - (avg_s / 3600) * 20)), 1)

            # Consistency score
            consistency_score = min(100.0, round(float(ext.get('avg_msgs_per_day', 0)) * 2, 1))
            consistency_score = min(consistency_score, 100.0)

            overall = round((participation_score + positivity_score + speed_score + consistency_score) / 4, 1)
            grade = "A+" if overall >= 85 else "A" if overall >= 75 else "B" if overall >= 65 else "C" if overall >= 50 else "D"

            response = (
                f"❤️ **Group Health Score: {overall}/100 ({grade})**\n\n"
                f"| Metric | Score |\n"
                f"|--------|-------|\n"
                f"| 👥 Participation Balance | {participation_score}/100 |\n"
                f"| 😊 Positivity | {positivity_score}/100 |\n"
                f"| ⚡ Response Speed | {speed_score}/100 |\n"
                f"| 📅 Consistency | {consistency_score}/100 |\n\n"
                + ("🏆 Excellent group engagement!" if overall >= 75
                   else "✅ Good group dynamics." if overall >= 60
                   else "⚠️ Group engagement could be improved.")
            )
            action_data = {
                'metric_list': [
                    ("Health Score", f"{overall}/100 ({grade})"),
                    ("Participation", f"{participation_score}%"),
                    ("Positivity", f"{positivity_score}%"),
                    ("Response Speed", f"{speed_score}/100"),
                ]
            }

        # ── MOST SILENT USER ──────────────────────────────────────────
        elif intent == 'most_silent':
            busy_users, user_pct = most_busy_users(df)
            if not busy_users.empty:
                silent_user = busy_users.index[-1]
                silent_count = busy_users.iloc[-1]
                pct_rows = user_pct[user_pct['user'] == silent_user]['percent']
                pct = pct_rows.values[0] if not pct_rows.empty else 0
                response = (
                    f"🤫 **Most Silent Member**: **{silent_user}**\n\n"
                    f"- 💬 Sent only **{silent_count:,}** messages ({pct}% of chat)\n"
                    f"- 📊 Out of **{len(all_users)}** participants\n\n"
                    f"**Bottom 3 Senders**:\n"
                )
                for i, (u, c) in enumerate(busy_users.tail(3).iloc[::-1].items(), 1):
                    response += f"{i}. **{u}**: {c:,} messages\n"
            else:
                response = "Not enough data to determine the most silent user."

        # ── CONVERSATION STARTER ───────────────────────────────────────
        elif intent == 'conversation_starter':
            # A "conversation starter" is someone who messages after a gap > 6 hours
            if 'date' in clean_df.columns:
                sorted_df = clean_df.sort_values('date').copy()
                sorted_df['prev_date'] = sorted_df['date'].shift(1)
                sorted_df['gap_hrs'] = (sorted_df['date'] - sorted_df['prev_date']).dt.total_seconds() / 3600
                starters = sorted_df[sorted_df['gap_hrs'] > 6]['user'].value_counts()
                if not starters.empty:
                    top_starter = starters.index[0]
                    count = starters.iloc[0]
                    response = (
                        f"🚀 **Conversation Starter**: **{top_starter}**\n\n"
                        f"- Initiated **{count}** conversations (sent first message after 6+ hour gap)\n\n"
                        f"**Top Conversation Starters**:\n"
                    )
                    for u, c in starters.head(3).items():
                        response += f"- **{u}**: {c} times\n"
                else:
                    response = "Not enough message gaps to determine conversation starters."
            else:
                response = "Date information not available to determine conversation starters."

        # ── NIGHT OWL ─────────────────────────────────────────────────
        elif intent == 'night_owl':
            night_df = clean_df[clean_df['hour'].isin([22, 23, 0, 1, 2])]
            if not night_df.empty:
                top = night_df['user'].value_counts()
                owl = top.index[0]
                count = top.iloc[0]
                response = (
                    f"🦉 **Night Owl**: **{owl}**\n\n"
                    f"- Sent **{count:,}** messages between 10 PM – 2 AM\n\n"
                    f"**Late-Night Chatters**:\n"
                )
                for u, c in top.head(3).items():
                    response += f"- **{u}**: {c} night messages\n"
            else:
                response = "No messages found during late-night hours (10 PM – 2 AM)."

        # ── EARLY BIRD ────────────────────────────────────────────────
        elif intent == 'early_bird':
            morning_df = clean_df[clean_df['hour'].isin([5, 6, 7, 8, 9])]
            if not morning_df.empty:
                top = morning_df['user'].value_counts()
                bird = top.index[0]
                count = top.iloc[0]
                response = (
                    f"🌅 **Early Bird**: **{bird}**\n\n"
                    f"- Sent **{count:,}** messages between 5 AM – 10 AM\n\n"
                    f"**Morning Chatters**:\n"
                )
                for u, c in top.head(3).items():
                    response += f"- **{u}**: {c} morning messages\n"
            else:
                response = "No messages found during morning hours (5 AM – 10 AM)."

        # ── LONGEST MESSAGE ───────────────────────────────────────────
        elif intent == 'longest_message':
            if not clean_df.empty:
                clean_df_len = clean_df.copy()
                clean_df_len['msg_len'] = clean_df_len['message'].str.len()
                top5 = clean_df_len.nlargest(5, 'msg_len')[['date', 'user', 'message', 'msg_len']]
                top5.columns = ['Date', 'User', 'Message (truncated)', 'Length (chars)']
                top5['Message (truncated)'] = top5['Message (truncated)'].str[:80] + '…'
                top_row = top5.iloc[0]
                response = (
                    f"📜 **Longest Message Champion**: **{top_row['User']}**\n\n"
                    f"- Length: **{top_row['Length (chars)']:,}** characters\n"
                    f"- Preview: *\"{top_row['Message (truncated)']}\"*\n\n"
                    f"Top 5 longest messages shown below ⬇️"
                )
                action_data = {'table': top5}
            else:
                response = "No message data available."

        # ── FASTEST RESPONDER ─────────────────────────────────────────
        elif intent == 'fastest_responder':
            rt = calculate_response_times(df)
            if rt['total_responses'] > 0 and not rt['by_user'].empty:
                fastest = rt['by_user'].sort_values('avg_response').iloc[0]
                response = (
                    f"⚡ **Fastest Responder**: **{fastest['user']}**\n\n"
                    f"- Average reply time: **{format_response_time(fastest['avg_response'])}**\n\n"
                    f"**All Users by Response Speed**:\n"
                )
                tbl = rt['by_user'].copy()
                tbl['Avg Response'] = tbl['avg_response'].apply(format_response_time)
                tbl = tbl[['user', 'Avg Response', 'total_responses']].rename(
                    columns={'user': 'User', 'total_responses': 'Replies Measured'})
                tbl = tbl.sort_values('Avg Response')
                for _, row in tbl.head(3).iterrows():
                    response += f"- **{row['User']}**: {row['Avg Response']}\n"
                action_data = {'table': tbl}
            else:
                response = "⚠️ Not enough consecutive messages to calculate response times."

        # ── Existing informational intents (unchanged) ─────────────────
        elif intent == 'top_sender':
            busy_users, user_pct = most_busy_users(df)
            if not busy_users.empty:
                top_user = busy_users.index[0]
                top_count = busy_users.iloc[0]
                pct = user_pct.iloc[0]['percent']
                response = (
                    f"👑 **Top Sender**: **{top_user}**\n\n"
                    f"- **Messages Sent**: {top_count:,}\n"
                    f"- **Group Share**: {pct}% of all messages\n\n"
                    f"**Top 3 Contributors**:\n"
                )
                for i, (user, count) in enumerate(busy_users.head(3).items(), 1):
                    p = user_pct[user_pct['user'] == user]['percent'].values[0]
                    response += f"{i}. **{user}**: {count:,} messages ({p}%)\n"
            else:
                response = "No user messages found."

        elif intent == 'total_messages':
            response = (
                f"📊 **Total Messages**: **{stats['total_messages']:,}** messages in this chat.\n"
                f"- Text Messages: {stats['total_messages'] - stats['media_count']:,}\n"
                f"- Media/Attachments: {stats['media_count']:,}\n"
                f"- Total Words: {stats['total_words']:,}"
            )

        elif intent == 'messages_in_month':
            target_month = _extract_month(q_lower)
            if target_month:
                month_msgs = clean_df[clean_df['month'] == target_month]
                count = len(month_msgs)
                response = f"📅 **Messages in {target_month}**: **{count:,}** messages were sent."
            else:
                response = "I couldn't determine which month you're asking about."

        elif intent == 'total_words':
            avg_words_per_msg = round(stats['total_words'] / max(1, stats['total_messages']), 1)
            response = (
                f"📝 **Total Words**: **{stats['total_words']:,}** words spoken.\n"
                f"- Average words per message: ~**{avg_words_per_msg}** words"
            )

        elif intent == 'media_count':
            pct = round((stats['media_count'] / max(1, stats['total_messages'])) * 100, 1)
            media_data = media_analytics(df)
            response = (
                f"📷 **Media Messages**: **{stats['media_count']:,}** media items were shared.\n"
                f"- Media represents **{pct}%** of the total chat."
            )
            if not media_data['type_distribution'].empty:
                type_summary = ", ".join(
                    f"{row['Type']}: {row['Count']}"
                    for _, row in media_data['type_distribution'].iterrows()
                )
                response += f"\n- Media types: {type_summary}"
            if not media_data['by_user'].empty:
                top_sharer = media_data['by_user'].iloc[0]
                response += f"\n- Top media sharer: **{top_sharer['User']}** ({top_sharer['Media Count']} items)"

        elif intent == 'links_count':
            link_data = link_analytics(df)
            response = (
                f"🔗 **Links Shared**: **{stats['links_count']:,}** URLs / web links were shared."
            )
            if not link_data['top_domains'].empty:
                top_3 = link_data['top_domains'].head(3)
                response += "\n\n**Top Domains**:\n"
                for _, row in top_3.iterrows():
                    response += f"- {row['Domain']}: {row['Count']} links\n"

        elif intent == 'busiest_month':
            month_map = month_activity_map('Overall', df)
            top_month = month_map.idxmax()
            top_count = month_map.max()
            response = f"📅 **Most Active Month**: **{top_month}** with **{top_count:,}** messages sent."

        elif intent == 'busiest_day':
            week_map = week_activity_map('Overall', df)
            top_day = week_map.idxmax()
            top_count = week_map.max()
            response = f"🗓️ **Most Active Day of Week**: **{top_day}** with **{top_count:,}** messages sent."

        elif intent == 'busiest_hour':
            hour_counts = clean_df['hour'].value_counts()
            if not hour_counts.empty:
                top_hour = hour_counts.index[0]
                count = hour_counts.iloc[0]
                period_str = f"{top_hour:02d}:00 - {(top_hour + 1) % 24:02d}:00"
                response = f"⏰ **Peak Activity Hour**: **{period_str}** with **{count:,}** messages sent."
            else:
                response = "Could not calculate hourly activity."

        elif intent == 'top_emoji':
            emoji_df = emoji_helper('Overall', df)
            if not emoji_df.empty:
                top_e = emoji_df.iloc[0]['emoji']
                top_c = emoji_df.iloc[0]['count']
                total_e = emoji_df['count'].sum()
                response = (
                    f"✨ **Most Used Emoji**: {top_e} (used **{top_c:,}** times)\n\n"
                    f"**Top 5 Emojis**:\n"
                )
                for idx, row in emoji_df.head(5).iterrows():
                    response += f"- {row['emoji']} : {row['count']} times\n"
                response += f"\nTotal emojis sent: **{total_e:,}**"
            else:
                response = "No emojis were detected in this chat."

        elif intent == 'top_word':
            words_df = most_common_words('Overall', df, top_n=10)
            if not words_df.empty:
                top_w = words_df.iloc[0]['word']
                top_wc = words_df.iloc[0]['count']
                response = (
                    f"🔤 **Most Common Word**: '**{top_w}**' (used **{top_wc:,}** times)\n\n"
                    f"**Top 5 Words** (excluding stopwords):\n"
                )
                for idx, row in words_df.head(5).iterrows():
                    response += f"{idx+1}. **{row['word']}**: {row['count']} times\n"
            else:
                response = "Not enough text data to determine common words."

        elif intent == 'sentiment':
            sentiment_res = analyze_sentiment('Overall', df)
            score = sentiment_res['overall_score']
            tone = "Positive 😊" if score > 0.05 else ("Negative 😟" if score < -0.05 else "Neutral 😐")
            response = (
                f"🧠 **Overall Sentiment Analysis**:\n"
                f"- **General Tone**: **{tone}** (Score: {score})\n"
                f"- 🟢 **Positive**: {sentiment_res['pos_percent']}%\n"
                f"- ⚪ **Neutral**: {sentiment_res['neu_percent']}%\n"
                f"- 🔴 **Negative**: {sentiment_res['neg_percent']}%\n"
            )

        elif intent == 'user_list':
            response = (
                f"👥 **Chat Participants ({len(all_users)})**:\n" +
                "\n".join(f"- **{u}**" for u in all_users)
            )

        elif intent == 'summary':
            summary = generate_chat_summary(df)
            if 'error' in summary:
                response = f"⚠️ {summary['error']}"
            else:
                sentiment_res = analyze_sentiment('Overall', df)
                busy_users, _ = most_busy_users(df)
                top_user = busy_users.index[0] if not busy_users.empty else "N/A"
                response = (
                    f"📋 **WhatsApp Chat Executive Summary**:\n\n"
                    f"- 📅 **Duration**: {summary['chat_duration']}\n"
                    f"- 💬 **Total Messages**: {stats['total_messages']:,}\n"
                    f"- 📝 **Total Words**: {stats['total_words']:,}\n"
                    f"- 👥 **Participants**: {summary['participants']}\n"
                    f"- 👑 **Most Active**: **{top_user}**\n"
                    f"- 📷 **Media**: {summary['media_count']:,}\n"
                    f"- 🔗 **Links**: {summary['links_count']:,}\n"
                    f"- 🗓️ **Peak Day**: {summary['most_active_day_of_week']}\n"
                    f"- 🌟 **Sentiment**: {sentiment_res['pos_percent']}% Pos, "
                    f"{sentiment_res['neu_percent']}% Neu, {sentiment_res['neg_percent']}% Neg\n"
                )
                if summary['top_keywords']:
                    response += f"- 🔤 **Top Keywords**: {', '.join(summary['top_keywords'][:5])}\n"

        elif intent == 'compare_users':
            matched = [u for u in all_users if u.lower() in q_lower]
            if len(matched) >= 2:
                from analyzer import compare_users as _compare
                comp_df = _compare(matched, df)
                if not comp_df.empty:
                    response = f"⚖️ **Comparison: {' vs '.join(matched)}**\n\n"
                    for _, row in comp_df.iterrows():
                        response += (
                            f"**{row['User']}**: {row['Messages']} msgs, "
                            f"{row['Words']} words, {row['Media']} media, "
                            f"Sentiment: {row['Sentiment']}\n"
                        )
                    action_data = {'table': comp_df}
                else:
                    response = "Could not generate comparison data."
            else:
                response = (
                    "⚖️ To compare users, mention their names.\n"
                    f"Example: *'Compare {all_users[0]} and {all_users[1]}'*" if len(all_users) >= 2
                    else "Not enough users to compare."
                )

        elif intent == 'response_time':
            rt = calculate_response_times(df)
            if rt['total_responses'] > 0:
                response = (
                    f"⏱️ **Response Time Analysis**:\n\n"
                    f"- **Average**: {format_response_time(rt['avg_seconds'])}\n"
                    f"- **Median**: {format_response_time(rt['median_seconds'])}\n"
                    f"- **Fastest**: {format_response_time(rt['fastest_seconds'])}\n"
                    f"- **Longest Gap**: {format_response_time(rt['longest_seconds'])}\n"
                    f"- **Total Measured**: {rt['total_responses']:,} responses\n"
                )
                if not rt['by_user'].empty:
                    response += "\n**By User**:\n"
                    for _, row in rt['by_user'].head(5).iterrows():
                        response += f"- **{row['user']}**: avg {format_response_time(row['avg_response'])}\n"
            else:
                response = "⚠️ Not enough consecutive messages to calculate response times."

        elif intent == 'avg_messages':
            ext = fetch_extended_stats('Overall', df)
            response = (
                f"📊 **Average Messages Per Day**: **{ext['avg_msgs_per_day']}** messages/day\n"
                f"- **Average Words Per Message**: {ext['avg_words_per_msg']} words"
            )

        elif intent == 'chat_duration':
            ext = fetch_extended_stats('Overall', df)
            response = (
                f"📅 **Chat Duration**: **{ext['chat_duration']}**\n"
                f"- First message: {ext['start_date'].strftime('%d %B %Y') if ext['start_date'] else 'N/A'}\n"
                f"- Last message: {ext['end_date'].strftime('%d %B %Y') if ext['end_date'] else 'N/A'}"
            )

        elif intent == 'user_activity':
            matched_user = next((u for u in all_users if u.lower() in q_lower), None)
            if matched_user:
                u_stats = fetch_stats(matched_user, df)
                u_sent = analyze_sentiment(matched_user, df)
                u_emojis = emoji_helper(matched_user, df)
                top_emoji_str = u_emojis.iloc[0]['emoji'] if not u_emojis.empty else "None"
                response = (
                    f"👤 **Activity for {matched_user}**:\n\n"
                    f"- **Messages**: {u_stats['total_messages']:,}\n"
                    f"- **Words**: {u_stats['total_words']:,}\n"
                    f"- **Media**: {u_stats['media_count']:,}\n"
                    f"- **Links**: {u_stats['links_count']:,}\n"
                    f"- **Top Emoji**: {top_emoji_str}\n"
                    f"- **Sentiment**: {u_sent['overall_score']} "
                    f"({u_sent['pos_percent']}% Pos / {u_sent['neu_percent']}% Neu / {u_sent['neg_percent']}% Neg)"
                )
                intent = f"user_activity_{matched_user}"
            else:
                response = "Please specify a user name. Example: *'Show activity for Alex'*"

        else:
            # Fallback: first try Gemini for any free-form question
            ai_response = _ask_gemini(normalized_query, df)
            if ai_response:
                response = ai_response
                intent = 'ai_freeform'
            else:
                # Then check if a user name was mentioned
                matched_user = next((u for u in all_users if u.lower() in q_lower), None)
                if matched_user:
                    u_stats = fetch_stats(matched_user, df)
                    u_sent = analyze_sentiment(matched_user, df)
                    u_emojis = emoji_helper(matched_user, df)
                    top_emoji_str = u_emojis.iloc[0]['emoji'] if not u_emojis.empty else "None"
                    response = (
                        f"👤 **Individual Analysis for {matched_user}**:\n\n"
                        f"- **Messages Sent**: {u_stats['total_messages']:,}\n"
                        f"- **Words Spoken**: {u_stats['total_words']:,}\n"
                        f"- **Media Shared**: {u_stats['media_count']:,}\n"
                        f"- **Links Shared**: {u_stats['links_count']:,}\n"
                        f"- **Top Emoji**: {top_emoji_str}\n"
                        f"- **Sentiment Polarity**: {u_sent['overall_score']} "
                        f"({u_sent['pos_percent']}% Pos / {u_sent['neu_percent']}% Neu / {u_sent['neg_percent']}% Neg)"
                    )
                    intent = f"user_stats_{matched_user}"
                else:
                    response = (
                        "🤖 **I didn't understand that. Try asking:**\n\n"
                        "- *Summarize this chat*\n"
                        "- *Who sent the most messages?*\n"
                        "- *Monthly report*\n"
                        "- *Fun facts*\n"
                        "- *Group health score*\n"
                        "- *Share analysis* (download CSV)\n"
                        "- *Search messages containing 'hello'*\n"
                        "- *Night owl / Early bird*\n"
                        "- *Fastest responder*\n"
                        "- *Help* (see all commands)\n"
                        "\n💡 *Tip: Set a **GEMINI_API_KEY** environment variable or add it to "
                        "`.streamlit/secrets.toml` to unlock full AI reasoning!*"
                    )

    except Exception as e:
        response = f"⚠️ Sorry, I encountered an error: `{e}`. Please try rephrasing."
        intent = 'error'
        action_data = None

    # Log to database
    if session_id:
        try:
            log_chatbot_query(session_id, query, response, intent)
        except Exception:
            pass

    return response, intent, action_data
