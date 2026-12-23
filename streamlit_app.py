import streamlit as st

from app.generation.rag import RAGPipeline


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UET AI Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ============================================================
# UI STYLING
# ============================================================
#
# NOTE: This is a full restyle only. No RAGPipeline calls, session
# state keys, chat logic, or mode-switching behavior were changed.
#
# The old CSS only colored `p` tags inside chat bubbles. Anything
# else your answers render — lists, tables, bold text, links, code
# blocks, blockquotes — fell back to Streamlit's theme defaults and
# could come out invisible (light-on-light or dark-on-dark)
# depending on the viewer's system theme. Everything below uses
# CSS variables and covers every element markdown can produce, so
# nothing in an answer can disappear again.

st.markdown(
    """
    <style>

    /* ========================================================
       DESIGN TOKENS
       ======================================================== */

    :root {
        --bg: #f5f8f6;
        --surface: #ffffff;
        --surface-alt: #fafcfb;
        --border: #e0e8e3;
        --border-strong: #c9d6cd;

        --text-primary: #16241c;
        --text-secondary: #57675e;
        --text-muted: #8a978f;

        --accent: #1f7a52;
        --accent-dark: #14563a;
        --accent-soft: #e8f5ee;
        --accent-soft-border: #cfe6d9;

        --user-bubble: #eaf7f0;
        --user-border: #cfe6d9;
        --assistant-bubble: #ffffff;
        --assistant-border: #e2e9e4;

        --code-bg: #101d16;
        --code-text: #eafff3;

        --radius-sm: 8px;
        --radius-md: 12px;
        --radius-lg: 18px;

        --shadow-sm: 0 1px 3px rgba(20, 40, 30, 0.06);
        --shadow-md: 0 6px 20px rgba(20, 40, 30, 0.08);
    }

    /* ========================================================
       STREAMLIT PAGE CHROME
       ======================================================== */

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0rem !important;
    }

    [data-testid="stDecoration"] {
        display: none !important;
    }

    [data-testid="stToolbar"] {
        display: none !important;
    }


    /* ========================================================
       MAIN APPLICATION
       ======================================================== */

    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: var(--bg) !important;
        color: var(--text-primary) !important;
    }

    /* Apply the font to text only. NEVER use `*` here: Streamlit draws
       its icons (expander arrows, status checks) with an icon font, and
       overriding it turns icons into raw words like "arrow_right". */
    html, body, .stApp,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatInput"] textarea,
    .stButton > button,
    [data-testid="stCaptionContainer"],
    .uet-title, .uet-subtitle, .footer-text,
    .uet-source-title, .uet-source-meta {
        font-family: "Inter", "Segoe UI", -apple-system,
            BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    }

    /* Keep Streamlit's icon font intact */
    [data-testid="stIconMaterial"],
    span[class*="material-symbols"],
    span[class*="material-icons"] {
        font-family: "Material Symbols Rounded", "Material Symbols Outlined",
            "Material Icons" !important;
    }

    .block-container {
        max-width: 880px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 6rem !important;
    }


    /* ========================================================
       UNIVERSAL TEXT VISIBILITY FIX
       Covers every element markdown/answers can render, anywhere
       in the app — not just inside chat bubbles. This is the fix
       for content "not being visible".
       ======================================================== */

    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] em,
    [data-testid="stMarkdownContainer"] table,
    [data-testid="stMarkdownContainer"] th,
    [data-testid="stMarkdownContainer"] td {
        color: var(--text-primary) !important;
    }

    [data-testid="stMarkdownContainer"] a {
        color: var(--accent-dark) !important;
        text-decoration: underline;
        text-underline-offset: 2px;
    }

    [data-testid="stMarkdownContainer"] a:hover {
        color: var(--accent) !important;
    }

    [data-testid="stMarkdownContainer"] blockquote {
        border-left: 3px solid var(--accent-soft-border);
        background: var(--accent-soft);
        color: var(--text-primary) !important;
        margin: 0.6rem 0;
        padding: 0.5rem 0.9rem;
        border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    }

    [data-testid="stMarkdownContainer"] code {
        background: var(--accent-soft) !important;
        color: var(--accent-dark) !important;
        padding: 0.1rem 0.35rem;
        border-radius: 5px;
        font-size: 0.88em;
    }

    [data-testid="stMarkdownContainer"] pre {
        background: var(--code-bg) !important;
        border-radius: var(--radius-sm);
        padding: 0.9rem 1rem;
    }

    [data-testid="stMarkdownContainer"] pre code {
        background: transparent !important;
        color: var(--code-text) !important;
    }

    [data-testid="stMarkdownContainer"] table {
        border-collapse: collapse;
        width: 100%;
        margin: 0.4rem 0;
    }

    [data-testid="stMarkdownContainer"] th {
        background: var(--accent-soft) !important;
        border: 1px solid var(--border) !important;
        padding: 0.4rem 0.6rem;
    }

    [data-testid="stMarkdownContainer"] td {
        border: 1px solid var(--border) !important;
        padding: 0.4rem 0.6rem;
    }

    hr {
        border-color: var(--border) !important;
    }


    /* ========================================================
       SIDEBAR
       ======================================================== */

    [data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }

    [data-testid="stSidebarContent"] {
        background: var(--surface) !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: var(--text-secondary) !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text-primary) !important;
        font-weight: 700 !important;
    }


    /* ========================================================
       MAIN TEXT / HEADINGS
       ======================================================== */

    h1, h2, h3 {
        color: var(--text-primary) !important;
        letter-spacing: -0.01em;
    }

    p {
        color: var(--text-secondary);
    }


    /* ========================================================
       HEADER
       ======================================================== */

    .uet-header-card {
        background: linear-gradient(135deg, var(--accent-soft) 0%, var(--surface) 70%);
        border: 1px solid var(--accent-soft-border);
        border-radius: var(--radius-lg);
        padding: 1.1rem 1.4rem;
        box-shadow: var(--shadow-sm);
        margin-bottom: 0.6rem;
    }

    .uet-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--text-primary);
        line-height: 1.2;
        margin: 0;
    }

    .uet-subtitle {
        font-size: 0.87rem;
        color: var(--text-secondary);
        margin-top: 3px;
    }


    /* ========================================================
       CHAT MESSAGES
       ======================================================== */

    [data-testid="stChatMessage"] {
        border-radius: var(--radius-lg) !important;
        border: 1px solid var(--border) !important;
        margin-bottom: 14px !important;
        padding: 12px 16px !important;
        box-shadow: var(--shadow-sm) !important;
    }

    /* Base = assistant bubble (white). Always applied, so a bubble can
       never fall back to Streamlit's grey default. */
    [data-testid="stChatMessage"] {
        background: var(--assistant-bubble) !important;
        border-color: var(--assistant-border) !important;
    }

    /* User bubble (matches default and newer Streamlit test ids) */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]),
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
    [data-testid="stChatMessage"][class*="user"] {
        background: var(--user-bubble) !important;
        border-color: var(--user-border) !important;
    }

    /* ========================================================
       CHAT INPUT
       ======================================================== */

    [data-testid="stChatInput"] {
        background: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 16px !important;
        box-shadow: var(--shadow-md) !important;
    }

    [data-testid="stChatInput"] > div {
        background: var(--surface) !important;
        border-radius: 16px !important;
    }

    [data-testid="stChatInput"] textarea {
        background: var(--surface) !important;
        color: var(--text-primary) !important;
        caret-color: var(--accent-dark) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-muted) !important;
        opacity: 1 !important;
        -webkit-text-fill-color: var(--text-muted) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        background: var(--surface) !important;
        border-color: var(--accent) !important;
        box-shadow:
            0 0 0 3px var(--accent-soft),
            var(--shadow-md) !important;
    }

    [data-testid="stChatInput"] button {
        background: transparent !important;
        color: var(--accent-dark) !important;
    }

    [data-testid="stChatInput"] button:hover {
        background: var(--accent-soft) !important;
        color: var(--accent-dark) !important;
    }


    /* ========================================================
       SIDEBAR RADIO
       ======================================================== */

    [data-testid="stRadio"] label {
        color: var(--text-secondary) !important;
    }

    [data-testid="stRadio"] > div {
        gap: 0.35rem;
    }


    /* ========================================================
       BUTTONS
       ======================================================== */

    .stButton > button {
        background: var(--surface) !important;
        color: var(--accent-dark) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease;
    }

    .stButton > button:hover {
        background: var(--accent-soft) !important;
        border-color: var(--accent) !important;
        color: var(--accent-dark) !important;
        transform: translateY(-1px);
    }


    /* ========================================================
       INFO / STATUS BANNER
       ======================================================== */

    [data-testid="stAlert"] {
        background: var(--accent-soft) !important;
        border: 1px solid var(--accent-soft-border) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stAlert"] p {
        color: var(--text-primary) !important;
        font-weight: 500;
    }


    /* ========================================================
       STATUS WIDGET (search progress)
       ======================================================== */

    [data-testid="stStatusWidget"] {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
    }

    [data-testid="stStatusWidget"] p {
        color: var(--text-secondary) !important;
    }


    /* ========================================================
       SOURCE EXPANDER
       ======================================================== */

    [data-testid="stExpander"] {
        background: var(--surface-alt) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        margin-top: 6px;
    }

    [data-testid="stExpander"] summary {
        color: var(--accent-dark) !important;
        font-weight: 600 !important;
    }

    .uet-source-card {
        border: 1px solid var(--border);
        background: var(--surface);
        border-radius: var(--radius-sm);
        padding: 8px 12px;
        margin-bottom: 6px;
    }

    .uet-source-title {
        color: var(--text-primary);
        font-weight: 600;
        font-size: 0.92rem;
        margin: 0;
    }

    .uet-source-meta {
        color: var(--text-muted);
        font-size: 0.8rem;
        margin-top: 2px;
    }


    /* ========================================================
       FOOTER
       ======================================================== */

    .footer-text {
        text-align: center;
        color: var(--text-muted);
        font-size: 0.75rem;
        padding: 10px 0 5px 0;
    }


    /* ========================================================
       MOBILE / SMALL SCREEN
       ======================================================== */

    @media (max-width: 700px) {

        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        .uet-title {
            font-size: 1.3rem;
        }

        .uet-subtitle {
            font-size: 0.75rem;
        }

        .uet-header-card {
            padding: 0.9rem 1rem;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "mode" not in st.session_state:
    st.session_state.mode = "Documents"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.image(
        "app/static/uet_logo.png",
        width=72,
    )

    st.markdown("## UET AI Assistant")

    st.caption(
        "University of Engineering & Technology, Peshawar"
    )

    st.divider()

    st.markdown("### Search source")

    selected_mode = st.radio(
        "Choose where the assistant should search:",
        [
            "Documents",
            "Website Crawler",
            "Combined Search",
        ],
        index={
            "Documents": 0,
            "Website Crawler": 1,
            "Combined Search": 2,
        }.get(st.session_state.mode, 0),
        label_visibility="collapsed",
    )

    st.session_state.mode = selected_mode

    st.divider()

    if st.session_state.mode == "Documents":
        st.markdown("**UET Documents**")
        st.caption("Ask questions about indexed university documents and meeting minutes.")

    elif st.session_state.mode == "Website Crawler":
        st.markdown("**UET Website**")
        st.caption("Ask questions about indexed UET website pages.")

    else:
        st.markdown("**Combined Search**")
        st.caption("Search indexed university documents and UET website pages together.")

    st.divider()

    st.markdown("### System")

    st.caption("Retrieval limit: 20 chunks")
    st.caption("Knowledge base: UET")

    if st.session_state.messages:

        st.divider()

        if st.button(
            "Clear conversation",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.rerun()


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown('<div class="uet-header-card">', unsafe_allow_html=True)

header_col1, header_col2 = st.columns(
    [1, 8],
    vertical_alignment="center",
)

with header_col1:

    st.image(
        "app/static/uet_logo.png",
        width=58,
    )

with header_col2:

    st.markdown(
        '<div class="uet-title">UET AI Assistant</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="uet-subtitle">'
        'University of Engineering & Technology, Peshawar'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# CURRENT SOURCE
# ============================================================

if st.session_state.mode == "Documents":
    st.info("Documents: Searching indexed UET documents.")

elif st.session_state.mode == "Website Crawler":
    st.info("Website: Searching indexed UET website content.")

else:
    st.info("Combined Search: Searching indexed documents and website content.")


# RAG PIPELINE
# ============================================================

@st.cache_resource
def load_rag_pipeline():

    return RAGPipeline(
        retrieval_limit=20
    )


rag = load_rag_pipeline()


# ============================================================
# WELCOME
# ============================================================

if not st.session_state.messages:

    st.markdown("### 👋 Welcome to the UET AI Assistant")

    if st.session_state.mode == "Documents":

        st.write(
            "Ask questions about the indexed UET documents."
        )

        st.caption(
            "Example: What decisions were made in the "
            "129th meeting of the Syndicate?"
        )

    else:

        st.write(
            "Ask questions about information collected "
            "from the UET website."
        )

        st.caption(
            "Example: What information is available "
            "on the UET website about admissions?"
        )


# ============================================================
# SOURCE DISPLAY
# ============================================================

def display_sources(sources):

    if not sources:
        return

    with st.expander(
        f"📚 Sources ({len(sources)})",
        expanded=False,
    ):

        for source in sources:

            source_type = source.get(
                "source_type",
                "document",
            )

            if source_type == "website":

                title = source.get(
                    "title",
                    "",
                )

                url = source.get(
                    "source",
                    "",
                )

                st.markdown(
                    '<div class="uet-source-card">'
                    f'<p class="uet-source-title">🌐 {title}</p>'
                    + (
                        f'<div class="uet-source-meta">{url}</div>'
                        if url else ""
                    )
                    + '</div>',
                    unsafe_allow_html=True,
                )

            else:

                filename = source.get(
                    "source",
                    "Unknown document",
                )

                page = source.get(
                    "page_number",
                    None,
                )

                st.markdown(
                    '<div class="uet-source-card">'
                    f'<p class="uet-source-title">📄 {filename}</p>'
                    + (
                        f'<div class="uet-source-meta">Page {page}</div>'
                        if page is not None else ""
                    )
                    + '</div>',
                    unsafe_allow_html=True,
                )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            display_sources(
                message["sources"]
            )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about UET..."
)


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # USER
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.write(question)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )


    # --------------------------------------------------------
    # ASSISTANT
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        if st.session_state.mode == "Website Crawler":
            status_text = "Searching UET website..."
        elif st.session_state.mode == "Combined Search":
            status_text = "Searching UET documents and website..."
        else:
            status_text = "Searching UET documents..."

        with st.status(
            status_text,
            expanded=False,
        ):

            if st.session_state.mode == "Website Crawler":
                rag_mode = "website"
            elif st.session_state.mode == "Combined Search":
                rag_mode = "combined"
            else:
                rag_mode = "documents"

            result = rag.answer(
                question,
                mode=rag_mode,
            )


        st.write(
            result["answer"]
        )

        display_sources(
            result["sources"]
        )


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    '<div class="footer-text">'
    'UET AI Assistant · Document & Website Intelligence System'
    '</div>',
    unsafe_allow_html=True,
)