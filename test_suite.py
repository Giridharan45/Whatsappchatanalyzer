import unittest
import io
import zipfile
import pandas as pd
import numpy as np
import os
import shutil

from preprocessor import parse_chat, parse_chat_upload
from analyzer import (
    fetch_stats, fetch_extended_stats, format_duration, format_response_time,
    most_busy_users, most_common_words, emoji_helper,
    monthly_timeline, daily_timeline, week_activity_map,
    month_activity_map, activity_heatmap, analyze_sentiment,
    compare_users, calculate_response_times, build_interaction_network,
    keyword_trends, extract_topic_clusters, emoji_by_user, emoji_over_time,
    emoji_message_percentage, link_analytics, media_analytics,
    generate_chat_summary, generate_advanced_insights
)
from report_generator import generate_pdf_report
import database
from chatbot import answer_question, identify_intent

SAMPLE_RAW_CHAT = """15/01/24, 09:30 - Messages and calls are end-to-end encrypted. No one outside of this chat, not even WhatsApp, can read or listen to them.
15/01/24, 09:30 - Alice: Good morning team! Let's get started on the AI project 🚀
15/01/24, 09:31 - Bob: Morning Alice! I loved the new UI design. Check out https://github.com/example/ui
15/01/24, 09:32 - Charlie: <Media omitted>
15/01/24, 09:35 - Alice: Great progress. Sentiment analysis is super positive today! 😊
16/01/24, 14:20 - Bob: What time is our deployment review?
16/01/24, 14:22 - Alice: 4 PM works best.
"""

SAMPLE_IOS_CHAT = """[15/01/24, 09:30:15] Alice: Good morning!
[15/01/24, 09:31:00] Bob: Hey there!
"""

SAMPLE_24H_CHAT = """15/01/2024, 15:30 - Alice: Good afternoon team!
15/01/2024, 15:32 - Bob: Hello Alice!
"""


class TestWhatsAppConversationIntelligenceSuite(unittest.TestCase):

    def setUp(self):
        self.df = parse_chat(SAMPLE_RAW_CHAT)

    # 1. Preprocessor Tests
    def test_preprocessor_basic(self):
        self.assertFalse(self.df.empty, "DataFrame should not be empty")
        self.assertIn('user', self.df.columns)
        self.assertIn('message', self.df.columns)
        self.assertIn('is_media', self.df.columns)
        self.assertIn('url_count', self.df.columns)
        self.assertIn('emoji_count', self.df.columns)

        users = set(self.df['user'].unique())
        self.assertIn('Alice', users)
        self.assertIn('Bob', users)
        self.assertIn('Charlie', users)

        # Media detection
        charlie_msgs = self.df[self.df['user'] == 'Charlie']
        self.assertTrue(charlie_msgs['is_media'].iloc[0])

        # URL detection
        bob_msgs = self.df[self.df['user'] == 'Bob']
        self.assertGreater(bob_msgs['url_count'].sum(), 0)

    def test_preprocessor_formats(self):
        # iOS format
        ios_df = parse_chat(SAMPLE_IOS_CHAT)
        self.assertFalse(ios_df.empty)
        self.assertIn('Alice', ios_df['user'].values)

        # 24-hour format
        df_24h = parse_chat(SAMPLE_24H_CHAT)
        self.assertFalse(df_24h.empty)
        self.assertIn('Alice', df_24h['user'].values)

    def test_parse_whatsapp_zip_with_media(self):
        chat = (
            "15/01/24, 09:30 - Alice: IMG-20240115-WA0001.jpg (file attached)\n"
            "15/01/24, 09:31 - Alice: AUD-20240115-WA0002.wav (file attached)\n"
            "15/01/24, 09:32 - Bob: VID-20240115-WA0003.mp4 (file attached)\n"
        )
        archive_data = io.BytesIO()
        with zipfile.ZipFile(archive_data, "w") as archive:
            archive.writestr("chat.txt", chat)
            archive.writestr("IMG-20240115-WA0001.jpg", b"fake image bytes")
            archive.writestr("AUD-20240115-WA0002.wav", b"fake audio bytes")
            archive.writestr("VID-20240115-WA0003.mp4", b"fake video bytes")

        parsed, media_assets = parse_chat_upload("whatsapp-export.zip", archive_data.getvalue())

        self.assertEqual(len(parsed), 3)
        self.assertTrue(parsed["is_media"].all())
        self.assertEqual(parsed.iloc[0]["media_asset_ids"], [0])
        self.assertEqual([asset["type"] for asset in media_assets], ["Image", "Audio", "Video"])
        self.assertEqual(media_assets[0]["message_index"], parsed.index[0])
        media_summary = media_analytics(parsed, media_assets)
        self.assertEqual(media_summary["total_attachments"], 3)
        self.assertEqual(media_summary["attachments"].iloc[0]["File"], "IMG-20240115-WA0001.jpg")
        self.assertEqual(
            media_summary["type_distribution"].set_index("Type")["Count"].to_dict(),
            {"Image": 1, "Audio": 1, "Video": 1},
        )

    def test_parse_whatsapp_zip_rejects_missing_chat(self):
        archive_data = io.BytesIO()
        with zipfile.ZipFile(archive_data, "w") as archive:
            archive.writestr("IMG-20240115-WA0001.jpg", b"fake image bytes")

        with self.assertRaisesRegex(ValueError, "does not contain a WhatsApp chat"):
            parse_chat_upload("whatsapp-export.zip", archive_data.getvalue())

    def test_preprocessor_anonymization(self):
        anon_df = parse_chat(SAMPLE_RAW_CHAT, anonymize=True)
        self.assertFalse(anon_df.empty)
        users = set(anon_df['user'].unique())
        # All non-group notification users should start with 'User '
        clean_users = [u for u in users if u != 'group_notification']
        for u in clean_users:
            self.assertTrue(u.startswith('User '), f"Expected masked name, got {u}")

    # 2. Analyzer KPI & Extended Stats Tests
    def test_analyzer_stats(self):
        stats = fetch_stats('Overall', self.df)
        self.assertEqual(stats['users_count'], 3)
        self.assertEqual(stats['media_count'], 1)
        self.assertGreater(stats['total_messages'], 0)
        self.assertGreater(stats['total_words'], 0)

    def test_extended_stats(self):
        ext = fetch_extended_stats('Overall', self.df)
        self.assertIn('total_messages', ext)
        self.assertIn('avg_words_per_msg', ext)
        self.assertIn('avg_msgs_per_day', ext)
        self.assertIn('chat_duration', ext)
        self.assertIn('chat_duration_days', ext)
        self.assertGreater(ext['avg_words_per_msg'], 0)

    def test_format_helpers(self):
        dur = format_duration(pd.Timedelta(days=5, hours=3))
        self.assertIn('5 days', dur)
        rt = format_response_time(125)
        self.assertIn('2m 05s', rt)
        rt_na = format_response_time(-1)
        self.assertEqual(rt_na, "N/A")

    # 3. User & Activity Tests
    def test_user_activity(self):
        busy_users, user_pct = most_busy_users(self.df)
        self.assertFalse(busy_users.empty)
        self.assertIn('Alice', busy_users.index)
        self.assertFalse(user_pct.empty)

    def test_timelines_and_maps(self):
        mt = monthly_timeline('Overall', self.df)
        self.assertFalse(mt.empty)
        dt = daily_timeline('Overall', self.df)
        self.assertFalse(dt.empty)
        wmap = week_activity_map('Overall', self.df)
        self.assertFalse(wmap.empty)
        mmap = month_activity_map('Overall', self.df)
        self.assertFalse(mmap.empty)
        heat = activity_heatmap('Overall', self.df)
        self.assertFalse(heat.empty)

    # 4. Content & Sentiment Tests
    def test_emoji_and_words(self):
        emojis = emoji_helper('Overall', self.df)
        self.assertFalse(emojis.empty)
        self.assertIn('🚀', emojis['emoji'].values)

        words = most_common_words('Overall', self.df)
        self.assertFalse(words.empty)

    def test_advanced_emoji(self):
        by_user = emoji_by_user(self.df)
        self.assertFalse(by_user.empty)
        self.assertIn('User', by_user.columns)
        self.assertIn('Total Emojis', by_user.columns)

        pct = emoji_message_percentage(self.df)
        self.assertGreaterEqual(pct, 0.0)

        ot = emoji_over_time(self.df)
        self.assertFalse(ot.empty)

    def test_sentiment_analysis(self):
        sent = analyze_sentiment('Overall', self.df)
        self.assertIn('overall_score', sent)
        self.assertIn('pos_percent', sent)
        self.assertIn('user_sentiment', sent)
        self.assertGreaterEqual(sent['pos_percent'], 0)

    # 5. Advanced Analytics Tests
    def test_user_comparison(self):
        comp = compare_users(['Alice', 'Bob'], self.df)
        self.assertFalse(comp.empty)
        self.assertEqual(len(comp), 2)
        self.assertIn('User', comp.columns)
        self.assertIn('Messages', comp.columns)
        self.assertIn('Sentiment', comp.columns)

    def test_response_time_analysis(self):
        rt = calculate_response_times(self.df)
        self.assertIn('avg_seconds', rt)
        self.assertIn('by_user', rt)
        self.assertGreater(rt['total_responses'], 0)

    def test_interaction_network(self):
        net = build_interaction_network(self.df)
        self.assertIn('pairs', net)
        self.assertIn('adjacency', net)
        self.assertFalse(net['pairs'].empty)

    def test_topic_and_keywords(self):
        trends = keyword_trends(self.df)
        self.assertIsInstance(trends, pd.DataFrame)

        topics = extract_topic_clusters(self.df)
        self.assertIsInstance(topics, list)

    def test_link_and_media_analytics(self):
        links = link_analytics(self.df)
        self.assertEqual(links['total_links'], 1)
        self.assertFalse(links['top_domains'].empty)

        media = media_analytics(self.df)
        self.assertEqual(media['total_media'], 1)
        self.assertFalse(media['type_distribution'].empty)

    def test_chat_summary(self):
        summ = generate_chat_summary(self.df)
        self.assertNotIn('error', summ)
        self.assertEqual(summ['total_messages'], 6)
        self.assertEqual(summ['participants'], 3)
        self.assertIn('Alice', summ['participant_names'])

    def test_advanced_insights(self):
        insights = generate_advanced_insights(self.df)
        self.assertIn('engagement_score', insights)
        self.assertIn('anomalies', insights)
        self.assertIn('user_balance', insights)
        self.assertGreaterEqual(insights['engagement_score'], 0)
        self.assertLessEqual(insights['engagement_score'], 100)

    # 6. Database Operations
    def test_database_operations(self):
        database.init_db()
        stats = fetch_stats('Overall', self.df)
        sent = analyze_sentiment('Overall', self.df)
        _, user_pct = most_busy_users(self.df)

        session_id = database.save_analysis_session("Test Session", stats, sent, user_pct)
        self.assertIsInstance(session_id, int)

        sessions = database.get_all_sessions()
        self.assertGreaterEqual(len(sessions), 1)

        database.log_chatbot_query(session_id, "Who sent the most messages?", "Alice sent the most.", "top_sender")
        chat_hist = database.get_chatbot_history(session_id)
        self.assertGreaterEqual(len(chat_hist), 1)

    # 7. Chatbot Engine
    def test_chatbot_engine(self):
        ans1, intent1, _ = answer_question("Who sent the most messages?", self.df)
        self.assertEqual(intent1, "top_sender")
        self.assertIn("Alice", ans1)

        self.assertEqual(identify_intent("What is the sentimant overveiw?"), "sentiment")
        self.assertEqual(identify_intent("summry this chat"), "summary")
        self.assertEqual(identify_intent("top 3 sendrs"), "top_senders")
        _, typo_intent, typo_actions = answer_question("top 3 sendrs", self.df)
        self.assertEqual(typo_intent, "top_senders")
        self.assertEqual(len(typo_actions["table"]), 3)

        ans2, intent2, _ = answer_question("How many messages are in the chat?", self.df)
        self.assertEqual(intent2, "total_messages")

        ans3, intent3, _ = answer_question("What is the overall sentiment?", self.df)
        self.assertEqual(intent3, "sentiment")

        ans4, intent4, _ = answer_question("What is the most used emoji?", self.df)
        self.assertEqual(intent4, "top_emoji")

        # New intents
        ans5, intent5, _ = answer_question("Compare Alice and Bob", self.df)
        self.assertEqual(intent5, "compare_users")
        self.assertIn("Alice", ans5)
        self.assertIn("Bob", ans5)

        ans6, intent6, _ = answer_question("How fast is response time?", self.df)
        self.assertEqual(intent6, "response_time")

    # 8. Report Generator PDF
    def test_pdf_generation(self):
        summary = generate_chat_summary(self.df)
        ext_stats = fetch_extended_stats('Overall', self.df)
        sent = analyze_sentiment('Overall', self.df)
        busy_users, _ = most_busy_users(self.df)
        rt = calculate_response_times(self.df)
        common_words = most_common_words('Overall', self.df)
        emoji_df = emoji_helper('Overall', self.df)
        links = link_analytics(self.df)
        media = media_analytics(self.df)

        pdf_bytes = generate_pdf_report(
            summary=summary,
            ext_stats=ext_stats,
            sentiment=sent,
            busy_users_series=busy_users,
            response_times=rt,
            common_words=common_words,
            emoji_df=emoji_df,
            link_data=links,
            media_data=media,
            analysis_period="15/01/2024 to 16/01/2024",
            privacy_mode=False
        )
        self.assertIsInstance(pdf_bytes, (bytes, bytearray))
        self.assertGreater(len(pdf_bytes), 1000, "PDF bytes should be substantial")


if __name__ == '__main__':
    unittest.main()
