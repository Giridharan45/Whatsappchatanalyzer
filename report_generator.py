"""
report_generator.py — Professional PDF report generation for WhatsApp Conversation Intelligence.

Uses fpdf2 to generate clean, professional PDF reports containing:
- Project title and branding
- Analysis period
- Executive summary & KPIs
- User analysis
- Activity analysis
- Response time analysis
- Content analysis
- Emoji analysis
- Link analysis
- Sentiment analysis
- Privacy notice

Compatible with Streamlit Community Cloud (no system font dependencies).
"""

import io
from datetime import datetime
import emoji
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF = object
    FPDF_AVAILABLE = False
import pandas as pd


def clean_pdf_text(text: str) -> str:
    """Sanitizes text to latin-1 safe encoding for standard PDF core fonts."""
    if not isinstance(text, str):
        text = str(text)
    # Convert emoji to readable text tag like :rocket:
    text = emoji.demojize(text)
    # Convert common unicode punctuation to ascii
    text = (text.replace('\u201c', '"')
                .replace('\u201d', '"')
                .replace('\u2018', "'")
                .replace('\u2019', "'")
                .replace('\u2013', '-')
                .replace('\u2014', '--')
                .replace('\u2026', '...'))
    # Safe encode to latin-1
    return text.encode('latin-1', errors='replace').decode('latin-1')


class WhatsAppConversationPDF(FPDF):
    """Custom PDF class with consistent header/footer branding."""

    def __init__(self, analysis_period: str = "", privacy_mode: bool = False):
        if not FPDF_AVAILABLE:
            raise ImportError("fpdf2 is required for PDF generation. Please install fpdf2: pip install fpdf2")
        super().__init__()
        self.analysis_period = analysis_period
        self.privacy_mode = privacy_mode
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(56, 189, 248)  # #38bdf8
        self.cell(0, 8, 'WhatsApp Conversation Intelligence', align='L', new_x="LMARGIN", new_y="NEXT")
        self.set_font('Helvetica', '', 8)
        self.set_text_color(148, 163, 184)  # #94a3b8
        self.cell(0, 4, 'AI-Powered WhatsApp Conversation Intelligence & Analytics', align='L', new_x="LMARGIN", new_y="NEXT")
        if self.analysis_period:
            self.cell(0, 4, f'Analysis Period: {clean_pdf_text(self.analysis_period)}', align='L', new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(56, 189, 248)
        self.line(10, self.get_y() + 2, 200, self.get_y() + 2)
        self.ln(6)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}  |  Generated {datetime.now().strftime("%d-%m-%Y %H:%M")}', align='C')

    def section_title(self, title: str):
        """Adds a styled section heading."""
        self.ln(4)
        self.set_font('Helvetica', 'B', 12)
        self.set_text_color(56, 189, 248)
        self.cell(0, 8, clean_pdf_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(56, 189, 248)
        self.line(10, self.get_y(), 80, self.get_y())
        self.ln(3)
        self.set_text_color(30, 30, 30)

    def sub_title(self, title: str):
        """Adds a sub-section heading."""
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(70, 70, 70)
        self.cell(0, 6, clean_pdf_text(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)
        self.set_text_color(30, 30, 30)

    def body_text(self, text: str):
        """Adds regular body text."""
        self.set_font('Helvetica', '', 9)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 5, clean_pdf_text(text))
        self.ln(1)

    def kpi_row(self, label: str, value: str):
        """Adds a single KPI label-value pair."""
        self.set_font('Helvetica', '', 9)
        self.set_text_color(80, 80, 80)
        self.cell(70, 6, clean_pdf_text(label), border=0)
        self.set_font('Helvetica', 'B', 9)
        self.set_text_color(30, 30, 30)
        self.cell(0, 6, clean_pdf_text(str(value)), new_x="LMARGIN", new_y="NEXT")

    def add_table(self, headers: list, rows: list, col_widths: list = None):
        """Adds a simple table with headers and data rows."""
        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)

        # Header row
        self.set_font('Helvetica', 'B', 8)
        self.set_fill_color(56, 189, 248)
        self.set_text_color(255, 255, 255)
        for i, header in enumerate(headers):
            w = col_widths[i] if i < len(col_widths) else 30
            self.cell(w, 6, clean_pdf_text(str(header)), border=1, fill=True, align='C')
        self.ln()

        # Data rows
        self.set_font('Helvetica', '', 8)
        self.set_text_color(30, 30, 30)
        for row_idx, row in enumerate(rows):
            if row_idx % 2 == 0:
                self.set_fill_color(245, 245, 245)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell in enumerate(row):
                w = col_widths[i] if i < len(col_widths) else 30
                cell_text = clean_pdf_text(str(cell)[:40])
                self.cell(w, 5, cell_text, border=1, fill=True, align='C')
            self.ln()
        self.ln(2)


def generate_pdf_report(
    summary: dict,
    ext_stats: dict,
    sentiment: dict,
    busy_users_series: pd.Series,
    response_times: dict,
    common_words: pd.DataFrame,
    emoji_df: pd.DataFrame,
    link_data: dict,
    media_data: dict,
    analysis_period: str = "",
    privacy_mode: bool = False,
    user_name_map: dict = None,
) -> bytes:
    """
    Generates a complete professional PDF report.
    Returns the PDF as bytes for download.
    """
    pdf = WhatsAppConversationPDF(analysis_period=analysis_period, privacy_mode=privacy_mode)
    pdf.alias_nb_pages()
    pdf.add_page()

    # ---- Title Page ----
    pdf.set_font('Helvetica', 'B', 22)
    pdf.set_text_color(56, 189, 248)
    pdf.ln(20)
    pdf.cell(0, 12, 'WhatsApp Conversation Intelligence', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, 'AI-Powered WhatsApp Conversation Intelligence & Analytics', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    pdf.set_font('Helvetica', '', 10)
    pdf.cell(0, 6, 'Comprehensive Analysis Report', align='C', new_x="LMARGIN", new_y="NEXT")
    if analysis_period:
        pdf.cell(0, 6, f'Period: {analysis_period}', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f'Generated: {datetime.now().strftime("%d %B %Y, %H:%M")}', align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)

    # ---- Executive Summary ----
    pdf.add_page()
    pdf.section_title('1. Executive Summary')

    participants = summary.get('participant_names', [])
    if privacy_mode and user_name_map:
        participants = [user_name_map.get(p, p) for p in participants]

    pdf.body_text(
        f"This report analyzes a WhatsApp conversation spanning {summary.get('chat_duration', 'N/A')} "
        f"with {summary.get('total_messages', 0):,} messages from {summary.get('participants', 0)} participants. "
        f"The conversation contains {summary.get('total_words', 0):,} words, "
        f"{summary.get('media_count', 0):,} media items, and {summary.get('links_count', 0):,} shared links."
    )

    # ---- KPI Statistics ----
    pdf.section_title('2. Key Performance Indicators')
    pdf.kpi_row('Total Messages:', f"{ext_stats.get('total_messages', 0):,}")
    pdf.kpi_row('Total Words:', f"{ext_stats.get('total_words', 0):,}")
    pdf.kpi_row('Participants:', f"{ext_stats.get('users_count', 0)}")
    pdf.kpi_row('Media Shared:', f"{ext_stats.get('media_count', 0):,}")
    pdf.kpi_row('Links Shared:', f"{ext_stats.get('links_count', 0):,}")
    pdf.kpi_row('Avg Words/Message:', f"{ext_stats.get('avg_words_per_msg', 0)}")
    pdf.kpi_row('Avg Messages/Day:', f"{ext_stats.get('avg_msgs_per_day', 0)}")
    pdf.kpi_row('Chat Duration:', f"{ext_stats.get('chat_duration', 'N/A')}")

    # ---- User Analysis ----
    pdf.section_title('3. User Analysis')
    if not busy_users_series.empty:
        headers = ['User', 'Messages']
        rows = []
        for user, count in busy_users_series.head(10).items():
            display_name = user
            if privacy_mode and user_name_map:
                display_name = user_name_map.get(user, user)
            rows.append([display_name, f"{count:,}"])
        pdf.add_table(headers, rows, [100, 90])

    # ---- Activity Analysis ----
    pdf.section_title('4. Activity Analysis')
    pdf.kpi_row('Most Active Day:', summary.get('most_active_day_of_week', 'N/A'))
    if summary.get('most_active_hours'):
        hours_str = ', '.join(list(summary['most_active_hours'].keys())[:3])
        pdf.kpi_row('Peak Hours:', hours_str)
    if summary.get('most_active_dates'):
        dates_str = ', '.join(list(summary['most_active_dates'].keys())[:3])
        pdf.kpi_row('Busiest Dates:', dates_str)

    # ---- Response Time Analysis ----
    if response_times and response_times.get('total_responses', 0) > 0:
        pdf.section_title('5. Response Time Analysis')
        from analyzer import format_response_time
        pdf.kpi_row('Average Response Time:', format_response_time(response_times['avg_seconds']))
        pdf.kpi_row('Median Response Time:', format_response_time(response_times['median_seconds']))
        pdf.kpi_row('Fastest Response:', format_response_time(response_times['fastest_seconds']))
        pdf.kpi_row('Longest Response Gap:', format_response_time(response_times['longest_seconds']))
        pdf.kpi_row('Total Measured Responses:', f"{response_times['total_responses']:,}")

        if not response_times['by_user'].empty:
            pdf.sub_title('Response Time by User')
            by_user = response_times['by_user']
            headers = ['User', 'Avg', 'Median', 'Responses']
            rows = []
            for _, row in by_user.head(10).iterrows():
                uname = row['user']
                if privacy_mode and user_name_map:
                    uname = user_name_map.get(uname, uname)
                rows.append([
                    uname,
                    format_response_time(row['avg_response']),
                    format_response_time(row['median_response']),
                    str(int(row['count']))
                ])
            pdf.add_table(headers, rows, [60, 40, 40, 50])

    # ---- Content Analysis ----
    pdf.section_title('6. Content Analysis')
    if not common_words.empty:
        pdf.sub_title('Top Keywords')
        headers = ['Word', 'Frequency']
        rows = [[row['word'], f"{row['count']:,}"] for _, row in common_words.head(10).iterrows()]
        pdf.add_table(headers, rows, [100, 90])

    # ---- Emoji Analysis ----
    pdf.section_title('7. Emoji Analysis')
    if not emoji_df.empty:
        # Note: Many emojis may not render in PDF Helvetica font
        pdf.body_text(f"Total unique emojis: {len(emoji_df)}. Total emoji usage: {emoji_df['count'].sum():,}.")
        headers = ['Rank', 'Emoji', 'Count']
        rows = [[str(i + 1), str(row['emoji']), f"{row['count']:,}"] for i, (_, row) in enumerate(emoji_df.head(10).iterrows())]
        pdf.add_table(headers, rows, [30, 80, 80])

    # ---- Link Analysis ----
    pdf.section_title('8. Link Analysis')
    pdf.kpi_row('Total Links Shared:', f"{link_data.get('total_links', 0):,}")
    if not link_data.get('top_domains', pd.DataFrame()).empty:
        pdf.sub_title('Most Common Domains')
        headers = ['Domain', 'Count']
        rows = [[row['Domain'], f"{row['Count']:,}"] for _, row in link_data['top_domains'].head(10).iterrows()]
        if not privacy_mode:
            pdf.add_table(headers, rows, [120, 70])
        else:
            pdf.body_text("URLs hidden due to Privacy Mode.")

    # ---- Sentiment Analysis ----
    pdf.section_title('9. Sentiment Analysis')
    pdf.kpi_row('Overall Polarity Score:', f"{sentiment.get('overall_score', 0)}")
    score = sentiment.get('overall_score', 0)
    tone = "Positive" if score > 0.05 else ("Negative" if score < -0.05 else "Neutral")
    pdf.kpi_row('Overall Tone:', tone)
    pdf.kpi_row('Positive Messages:', f"{sentiment.get('pos_percent', 0)}%")
    pdf.kpi_row('Neutral Messages:', f"{sentiment.get('neu_percent', 0)}%")
    pdf.kpi_row('Negative Messages:', f"{sentiment.get('neg_percent', 0)}%")

    # ---- Media Analysis ----
    pdf.section_title('10. Media Analysis')
    pdf.kpi_row('Total Media Messages:', f"{media_data.get('total_media', 0):,}")
    pdf.kpi_row('Media as % of Chat:', f"{media_data.get('media_percentage', 0)}%")
    pdf.kpi_row('Attached Files:', f"{media_data.get('total_attachments', 0):,}")
    pdf.kpi_row(
        'Attached File Size:',
        f"{media_data.get('attachment_size_bytes', 0) / (1024 * 1024):.2f} MB",
    )
    media_types = media_data.get('type_distribution', pd.DataFrame())
    if not media_types.empty:
        pdf.sub_title('Media Type Breakdown')
        pdf.add_table(
            ['Media Type', 'Count'],
            [[row['Type'], row['Count']] for _, row in media_types.iterrows()],
            col_widths=[130, 60],
        )

    # ---- Privacy Notice ----
    pdf.ln(5)
    pdf.section_title('Privacy Notice')
    pdf.body_text(
        "This report was generated from a user-uploaded WhatsApp chat export. "
        "WhatsApp conversations may contain personal and sensitive information. "
        "This report should be handled with appropriate care. "
        "No data is transmitted to external servers during analysis. "
        "All processing occurs locally within the application."
    )
    if privacy_mode:
        pdf.body_text("Privacy Mode was enabled during report generation. Participant names have been masked.")

    # FPDF may return bytes, bytearray, or a text-like object depending on version.
    # Normalize to standard bytes so Streamlit accepts the PDF payload reliably.
    pdf_bytes = pdf.output()
    if isinstance(pdf_bytes, str):
        return pdf_bytes.encode('latin-1')
    if isinstance(pdf_bytes, memoryview):
        return pdf_bytes.tobytes()
    if isinstance(pdf_bytes, bytearray):
        return bytes(pdf_bytes)
    return pdf_bytes
