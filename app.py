"""
app.py
------
Main Streamlit application for the TalentScout Hiring Assistant chatbot.

Features:
  - Premium dark UI with glassmorphism styling
  - Real-time candidate info sidebar with progress bar
  - Animated chat message bubbles (user & assistant)
  - Sentiment badge on each candidate message (bonus)
  - Smooth chat flow with session state persistence
  - Exit keyword detection and graceful session end
"""

import streamlit as st # type: ignore # pyre-ignore
from chatbot import HiringAssistant, InterviewState # type: ignore # pyre-ignore
from sentiment import analyze_sentiment, get_sentiment_emoji, get_sentiment_color, get_overall_sentiment # type: ignore # pyre-ignore
from prompts import GDPR_CONSENT_TEXT  # type: ignore # pyre-ignore

# ---------------------------------------------------------------------------
# Page Configuration — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TalentScout | AI Hiring Assistant",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "TalentScout AI Hiring Assistant — Powered by Groq",
    },
)

# ---------------------------------------------------------------------------
# Custom CSS — Premium dark glassmorphism UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
  /* ── Google Font ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  /* ── Global reset ── */
  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: #e4e4e7 !important;
  }

  /* ── App background ── */
  .stApp {
    background-color: #09090b;
    background-image: radial-gradient(circle at 50% 0%, rgba(59,130,246,0.06) 0%, transparent 60%);
  }

  /* ── Hide Streamlit default chrome ── */
  #MainMenu, footer, .stDeployButton { display: none !important; }
  header[data-testid="stHeader"] { background: transparent !important; }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background-color: #09090b !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
  }
  [data-testid="stSidebar"] * { color: #a1a1aa !important; }

  /* ── Main content area padding ── */
  .main .block-container {
    max-width: 880px;
    padding: 2.5rem 2rem;
    margin: 0 auto;
  }

  /* ── Header banner ── */
  .header-banner {
    background: rgba(24, 24, 27, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 36px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    backdrop-filter: blur(12px);
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .header-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(59,130,246,0.4), transparent);
  }
  .header-banner h1 {
    color: #fafafa !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    margin: 12px 0 6px !important;
  }
  .header-banner p {
    color: #a1a1aa !important;
    margin: 0 !important;
    font-size: 0.95rem !important;
  }

  /* ── Chat container ── */
  .chat-container {
    display: flex;
    flex-direction: column;
    gap: 24px;
    margin-bottom: 24px;
  }

  /* ── Message bubbles ── */
  .message-row {
    display: flex;
    align-items: flex-end;
    gap: 14px;
    animation: fadeIn 0.3s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }
  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
  }
  .message-row.user { flex-direction: row-reverse; }

  .message-content {
    display: flex;
    flex-direction: column;
    max-width: 76%;
  }
  .message-row.user .message-content {
    align-items: flex-end;
  }
  .message-row.bot .message-content {
    align-items: flex-start;
  }

  .avatar {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
  }
  .avatar.bot { background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255,255,255,0.08); }
  .avatar.user { background: linear-gradient(135deg, #1d4ed8, #3b82f6); border: 1px solid rgba(255,255,255,0.15); }

  .bubble {
    width: fit-content;
    padding: 14px 20px;
    border-radius: 14px;
    font-size: 0.96rem;
    line-height: 1.6;
    letter-spacing: 0.01em;
  }
  .bubble.bot {
    background: rgba(39, 39, 42, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.06);
    color: #e4e4e7;
    border-bottom-left-radius: 4px;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
  }
  .bubble.user {
    background: linear-gradient(135deg, rgba(37,99,235,0.8), rgba(29,78,216,0.8));
    border: 1px solid rgba(59,130,246,0.3);
    color: #ffffff;
    border-bottom-right-radius: 4px;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 16px rgba(37,99,235,0.2);
  }

  /* ── Sentiment badge ── */
  .sentiment-badge {
    font-size: 0.72rem;
    padding: 4px 10px;
    border-radius: 12px;
    margin-top: 8px;
    display: inline-block;
    font-weight: 500;
    letter-spacing: 0.03em;
  }

  /* ── Input area ── */
  .stTextInput > div > div > input {
    background: rgba(24, 24, 27, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important;
    color: #fafafa !important;
    font-size: 0.96rem !important;
    padding: 14px 18px !important;
    transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
    box-shadow: 0 2px 8px rgba(0,0,0,0.2) inset;
  }
  .stTextInput > div > div > input:focus {
    border-color: rgba(96, 165, 250, 0.5) !important;
    background: rgba(24, 24, 27, 0.9) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.15), 0 2px 8px rgba(0,0,0,0.2) inset !important;
  }
  .stTextInput > div > div > input::placeholder { color: #52525b !important; }
  .stTextInput label { color: #a1a1aa !important; font-size: 0.85rem !important; font-weight: 500 !important; }

  /* ── Buttons ── */
  .stButton > button {
    background: #fafafa !important;
    color: #09090b !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    box-shadow: 0 4px 12px rgba(255,255,255,0.1);
    transition: all 0.2s ease;
    width: 100%;
  }
  .stButton > button:hover {
    background: #e4e4e7 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(255,255,255,0.15);
  }
  .stButton > button:disabled {
    background: rgba(39, 39, 42, 0.6) !important;
    color: #52525b !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    transform: none !important;
  }

  /* ── Sidebar info card ── */
  .info-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 10px;
    transition: background 0.2s;
  }
  .info-card:hover {
    background: rgba(255, 255, 255, 0.035);
  }
  .info-card .field-label {
    font-size: 0.72rem;
    color: #71717a;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
    font-weight: 600;
  }
  .info-card .field-value {
    font-size: 0.92rem;
    color: #e4e4e7;
    font-weight: 400;
  }

  /* ── Progress bar ── */
  .stProgress > div > div > div {
    background-color: #3b82f6 !important;
    border-radius: 6px !important;
    box-shadow: 0 0 10px rgba(59,130,246,0.4);
  }
  .stProgress > div > div {
    background-color: rgba(255, 255, 255, 0.06) !important;
    border-radius: 6px !important;
  }

  /* ── Section headers ── */
  .sidebar-section-title {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #71717a;
    font-weight: 600;
    margin: 28px 0 14px;
  }

  /* ── Status badge ── */
  .status-pill {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  .status-active { background: rgba(16, 185, 129, 0.1); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.2); }
  .status-ended  { background: rgba(239, 68, 68, 0.1);  color: #f87171; border: 1px solid rgba(239, 68, 68, 0.2); }

  /* ── Divider ── */
  hr { border-color: rgba(255, 255, 255, 0.08) !important; }

  /* ── Markdown overrides for dark mode ── */
  .stMarkdown p, .stMarkdown li { color: #a1a1aa !important; }
  .stMarkdown strong { color: #fafafa !important; font-weight: 600 !important; }
  .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { color: #fafafa !important; }
  .bubble.bot .stMarkdown p, .bubble.bot .stMarkdown li { color: #e4e4e7 !important; }

  /* ── Ended overlay ── */
  .ended-banner {
    background: rgba(239, 68, 68, 0.05);
    border: 1px solid rgba(239, 68, 68, 0.2);
    border-radius: 10px;
    padding: 16px;
    text-align: center;
    color: #fca5a5;
    font-size: 0.95rem;
    font-weight: 500;
    margin-top: 16px;
  }

  /* ── Hint text ── */
  .hint-text {
    font-size: 0.8rem;
    color: #52525b;
    margin-top: 6px;
    text-align: center;
  }
  /* ── Tech stack tag pills ── */
  .stack-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }
  .stack-tag {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.3);
    color: #93c5fd;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }

  /* ── GDPR consent banner ── */
  .consent-banner {
    background: rgba(16,185,129,0.06);
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 28px;
    backdrop-filter: blur(8px);
  }
  .consent-banner h3 {
    color: #34d399 !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    margin-bottom: 12px !important;
  }
  .consent-banner p, .consent-banner li {
    color: #a1a1aa !important;
    font-size: 0.88rem !important;
    line-height: 1.6 !important;
  }
  .consent-banner strong { color: #d4d4d8 !important; }

  /* ── Consent badge in sidebar ── */
  .consent-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 18px;
  }
  .consent-badge.granted  { background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.3); color:#34d399; }
  .consent-badge.pending  { background:rgba(251,191,36,0.10); border:1px solid rgba(251,191,36,0.3);  color:#fbbf24; }

  /* ── Sidebar Layout Redesign ── */
  .sidebar-brand {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 16px 0 24px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 24px;
  }
  .brand-icon {
    font-size: 1.7rem;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 12px rgba(59,130,246,0.3));
  }
  .brand-name { font-size: 1.15rem; font-weight: 700; color: #fafafa; letter-spacing: -0.02em; }
  .brand-sub { font-size: 0.70rem; color: #71717a; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; margin-top: 2px; }
  
  .compact-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    color: #a1a1aa;
    margin-bottom: 28px;
  }
  .status-dot {
    width: 6px; height: 6px; border-radius: 50%;
  }
  .status-dot.active { background: #10b981; box-shadow: 0 0 8px rgba(16,185,129,0.8); }
  .status-dot.ended { background: #ef4444; box-shadow: 0 0 8px rgba(239,68,68,0.8); }

  .info-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .info-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding-bottom: 8px;
    border-bottom: 1px dashed rgba(255,255,255,0.06);
  }
  .info-label { font-size: 0.72rem; color: #71717a; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; flex: 0 0 40%; padding-top: 2px;}
  .info-val { font-size: 0.88rem; color: #e4e4e7; text-align: right; flex: 1; word-wrap: break-word; font-weight: 500;}
  .info-val.missing { color: #52525b; font-style: italic; font-weight: 400; }
  
  .sentiment-panel {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 16px;
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 12px;
  }
  .sentiment-icon { font-size: 1.8rem; }
  .sentiment-label { font-size: 0.9rem; font-weight: 600; letter-spacing: 0.02em; }
  .sentiment-score { font-size: 0.72rem; color: #71717a; margin-top: 2px; }
  /* ── Typing indicator ── */
  .typing-indicator {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 14px 20px;
    background: rgba(39, 39, 42, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    border-bottom-left-radius: 4px;
    width: fit-content;
    backdrop-filter: blur(8px);
    margin-bottom: 8px;
  }
  .typing-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #71717a;
    animation: typingPulse 1.2s infinite ease-in-out;
  }
  .typing-dot:nth-child(2) { animation-delay: 0.2s; }
  .typing-dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes typingPulse {
    0%, 60%, 100% { transform: scale(1); opacity: 0.4; }
    30% { transform: scale(1.3); opacity: 1; background: #3b82f6; }
  }

  /* ── Sentiment meter bar ── */
  .sentiment-bar-wrap {
    background: rgba(255,255,255,0.04);
    border-radius: 999px;
    height: 6px;
    margin-top: 8px;
    overflow: hidden;
  }
  .sentiment-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1);
    box-shadow: 0 0 8px currentColor;
  }

</style>
"""


# ---------------------------------------------------------------------------
# Helpers — render HTML message bubbles
# ---------------------------------------------------------------------------

def render_message(role: str, content: str, sentiment_label: str = "neutral", sentiment_score: float = 0.0):
    """Render a styled chat message bubble with optional sentiment badge."""
    is_user = role == "user"
    row_class = "user" if is_user else "bot"
    bubble_class = "user" if is_user else "bot"
    avatar_class = "user" if is_user else "bot"
    avatar_icon = "👤" if is_user else "✨"

    # Escape HTML in content but preserve markdown-like bold/newlines
    import html as html_module
    safe_content = html_module.escape(content).replace("\n", "<br>").replace("**", "")

    sentiment_html = ""
    if is_user:
        emoji = get_sentiment_emoji(sentiment_label)
        color = get_sentiment_color(sentiment_label)
        sentiment_html = (
            f'<div class="sentiment-badge" style="background:rgba(255,255,255,0.05);color:{color};'
            f'border:1px solid {color}40;">'
            f'{emoji} {sentiment_label.capitalize()}'
            f'</div>'
        )

    html = f"""
    <div class="message-row {row_class}">
      <div class="avatar {avatar_class}">{avatar_icon}</div>
      <div class="message-content">
        <div class="bubble {bubble_class}">{safe_content}</div>
        {sentiment_html}
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_sidebar(assistant: HiringAssistant):
    """Render the candidate profile sidebar with live progress."""
    session = assistant.get_session()
    state = assistant.get_state()

    with st.sidebar:
        # Brand Header
        st.markdown("""
        <div class="sidebar-brand">
          <div class="brand-icon">✨</div>
          <div class="brand-text">
            <div class="brand-name">TalentScout</div>
            <div class="brand-sub">Hiring Assistant</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Compact Status
        is_ended = state == InterviewState.ENDED
        dot_class = "ended" if is_ended else "active"
        status_text = "Session Ended" if is_ended else "Interview Active"
        st.markdown(
            f'<div class="compact-status"><div class="status-dot {dot_class}"></div>{status_text}</div>',
            unsafe_allow_html=True
        )

        # Progress
        progress = session.get_progress_percentage()
        st.markdown('<div class="sidebar-section-title" style="margin-top:0;">Profile Completion</div>', unsafe_allow_html=True)
        st.progress(progress / 100)
        st.markdown(
            f'<div class="hint-text" style="text-align:left; margin-bottom:28px;">{progress}% complete</div>',
            unsafe_allow_html=True
        )

        # Tabular Info List
        st.markdown('<div class="sidebar-section-title">Candidate Profile</div>', unsafe_allow_html=True)
        display = session.to_display_dict()
        
        info_html = '<div class="info-list">'
        for label, value in display.items():
            if value:
                val_span = f'<span class="info-val">{value}</span>'
            else:
                val_span = '<span class="info-val missing">Pending</span>'
            info_html += f'<div class="info-row"><span class="info-label">{label}</span>{val_span}</div>'
        info_html += '</div>'
        
        st.markdown(info_html, unsafe_allow_html=True)

        # Tech Stack Tag Pills
        tags = session.get_tech_stack_tags()
        if tags:
            st.markdown('<div class="sidebar-section-title" style="margin-top:28px;">Tech Stack</div>', unsafe_allow_html=True)
            tags_html = '<div class="stack-tags">' + "".join(
                f'<span class="stack-tag">{tag}</span>' for tag in tags[:15]
            ) + '</div>'
            st.markdown(tags_html, unsafe_allow_html=True)

        # Overall Sentiment
        if st.session_state.get("messages"):
            st.markdown('<div class="sidebar-section-title" style="margin-top:28px;">Session Sentiment</div>', unsafe_allow_html=True)
            overall_label, overall_score = get_overall_sentiment(st.session_state.messages)
            emoji = get_sentiment_emoji(overall_label)
            color = get_sentiment_color(overall_label)

            # Convert polarity (-1 to +1) to a 0–100% bar width
            bar_pct = int((overall_score + 1) / 2 * 100)

            st.markdown(
                f'<div class="sentiment-panel">'
                f'<div class="sentiment-icon">{emoji}</div>'
                f'<div style="flex:1;">'
                f'<div class="sentiment-label" style="color:{color};">{overall_label.capitalize()}</div>'
                f'<div class="sentiment-score">Polarity: {overall_score:+.2f}</div>'
                f'<div class="sentiment-bar-wrap">'
                f'<div class="sentiment-bar-fill" style="width:{bar_pct}%;background:{color};color:{color};"></div>'
                f'</div>'
                f'</div></div>',
                unsafe_allow_html=True
            )

        # Consent badge
        consent_given = st.session_state.get("consent_given", False)
        badge_class = "granted" if consent_given else "pending"
        badge_icon  = "🔒" if consent_given else "⏳"
        badge_text  = "Data Consent Granted" if consent_given else "Awaiting Consent"
        st.markdown(
            f'<div class="consent-badge {badge_class}">{badge_icon} {badge_text}</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div style="margin-top:24px;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hint-text" style="color:#52525b;">Type <b>exit</b> to end the session</div>',
            unsafe_allow_html=True
        )


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def init_session_state():
    """Initialize Streamlit session state with defaults."""
    if "assistant" not in st.session_state:
        st.session_state.assistant = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    if "session_ended" not in st.session_state:
        st.session_state.session_ended = False
    if "input_key" not in st.session_state:
        st.session_state.input_key = 0
    if "consent_given" not in st.session_state:
        st.session_state.consent_given = False


def render_consent_banner():
    """Render the GDPR consent banner and return True once the candidate agrees."""
    st.markdown(
        '<div class="consent-banner">',
        unsafe_allow_html=True,
    )
    st.markdown("### 🔒 Data Privacy Notice", unsafe_allow_html=False)
    st.markdown(GDPR_CONSENT_TEXT)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("✅ I Agree & Continue", key="consent_btn", use_container_width=True):
            st.session_state.consent_given = True
            # Record consent on the session object
            if st.session_state.assistant:
                st.session_state.assistant.get_session().record_consent()
            st.rerun()


def initialize_assistant():
    """Create and initialize the HiringAssistant, show greeting."""
    try:
        assistant = HiringAssistant()
        greeting = assistant.get_greeting()
        st.session_state.assistant = assistant
        st.session_state.messages.append({"role": "assistant", "content": greeting})
        st.session_state.initialized = True
    except Exception as e:
        st.error(
            "Failed to initialize TalentScout. "
            "This usually means your Groq API key is missing, invalid, or expired."
        )
        st.error(str(e))
        st.info("""
        **Quick Fix:**
        1. Open the `.env` file in your project folder  
        2. Update: `GROQ_API_KEY=your_new_key_here`  
        3. Get a free key at: https://console.groq.com/keys  
        4. Restart Streamlit (`Ctrl+C` then `streamlit run app.py`)
        """)
        st.stop()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main():
    """Main Streamlit application entry point."""
    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize session state
    init_session_state()

    # Initialize assistant on first load
    if not st.session_state.initialized:
        initialize_assistant()

    assistant: HiringAssistant = st.session_state.assistant

    # Render sidebar
    render_sidebar(assistant)

    # ── Header banner ──
    st.markdown("""
    <div class="header-banner">
      <div style="font-size: 3.5rem; margin-bottom: 0px; text-shadow: 0 0px 24px rgba(59, 130, 246, 0.6);">✨</div>
      <h1>🤝 TalentScout Hiring Assistant</h1>
      <p>AI-powered candidate screening · Secure · Confidential · Fast</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Chat history ──
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg["content"]
        sentiment_label = msg.get("sentiment_label", "neutral")
        sentiment_score = msg.get("sentiment_score", 0.0)
        render_message(role, content, sentiment_label, sentiment_score)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── GDPR Consent gate ──
    if not st.session_state.consent_given:
        render_consent_banner()
        return

    # ── Input area ──
    if st.session_state.session_ended:
        st.markdown(
            '<div class="ended-banner">🏁 This screening session has ended. '
            'Click below to start a new session.</div>',
            unsafe_allow_html=True
        )
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        if st.button("✨ Start New Session", key="new_session_btn", use_container_width=True):
            # Clear all session state keys to fully reset
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        return

    with st.form(key=f"chat_form_{st.session_state.input_key}", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])
        with col1:
            user_input = st.text_input(
                "Your response",
                placeholder="Type your answer here…",
                label_visibility="collapsed",
                key=f"user_input_{st.session_state.input_key}",
            )
        with col2:
            submit = st.form_submit_button("Send ➤", use_container_width=True)

    st.markdown(
        '<div class="hint-text">Press Enter or click Send to submit your response.</div>',
        unsafe_allow_html=True
    )

    # ── Process submission ──
    if submit and user_input and user_input.strip():
        # Analyze sentiment before adding to history
        sentiment_label, sentiment_score = analyze_sentiment(user_input)

        # Add user message to display
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "sentiment_label": sentiment_label,
            "sentiment_score": sentiment_score,
        })

        # Get chatbot response — show animated typing indicator while waiting
        typing_ph = st.empty()
        typing_ph.markdown(
            '<div class="message-row bot">'
            '<div class="avatar bot">✨</div>'
            '<div class="typing-indicator">'
            '<div class="typing-dot"></div>'
            '<div class="typing-dot"></div>'
            '<div class="typing-dot"></div>'
            '</div></div>',
            unsafe_allow_html=True
        )
        response, is_ended = assistant.get_response(user_input)
        typing_ph.empty()

        # Add assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
        })

        if is_ended:
            st.session_state.session_ended = True

        # Increment input key to clear form and force re-render
        st.session_state.input_key += 1
        st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
