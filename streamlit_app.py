import time

import streamlit as st

from app.generation.rag import RAGPipeline


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="UET AI Assistant",
    page_icon="🎓",
    layout="centered",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* Main application */
    .stApp {
        background-color: #111827;
        color: #f9fafb;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Headings */
    h1, h2, h3 {
        color: #ffffff !important;
    }

    /* Normal text */
    p, label {
        color: #e5e7eb !important;
    }

    /* Caption */
    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: #cbd5e1 !important;
    }

    /* Divider */
    hr {
        border-color: #374151 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #1f2937 !important;
        border: 1px solid #374151;
        border-radius: 10px;
        margin-bottom: 12px;
    }

    [data-testid="stChatMessage"] p {
        color: #f9fafb !important;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background-color: #1f2937 !important;
        border: 1px solid #4b5563 !important;
        border-radius: 10px !important;
    }

    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
        background-color: #1f2937 !important;
        caret-color: #ffffff !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #d1d5db !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] button {
        color: #ffffff !important;
    }

    /* Spinner */
    [data-testid="stSpinner"] {
        color: #ffffff !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1f2937 !important;
        color: #ffffff !important;
        border: 1px solid #4b5563 !important;
        border-radius: 8px !important;
    }

    .stButton > button:hover {
        border-color: #9ca3af !important;
        color: #ffffff !important;
    }

    /* Popover */
    [data-testid="stPopover"] {
        background-color: #1f2937 !important;
    }

    /* Radio buttons */
    [data-testid="stRadio"] label {
        color: #ffffff !important;
    }

    /* Status box */
    [data-testid="stStatusWidget"] {
        background-color: #1f2937 !important;
        border: 1px solid #374151 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

col1, col2 = st.columns([1, 6])

with col1:
    st.image(
        "app/static/uet_logo.png",
        width=70,
    )

with col2:
    st.title("UET AI Assistant")
    st.caption(
        "University of Engineering & Technology, Peshawar"
    )

st.divider()


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "mode" not in st.session_state:
    st.session_state.mode = "Documents"


# ============================================================
# MODE SELECTOR
# ============================================================

mode_col1, mode_col2 = st.columns([1, 8])

with mode_col1:

    with st.popover("＋"):

        st.markdown("### Choose a source")

        selected_mode = st.radio(
            "Search mode",
            [
                "📄 Documents",
                "🌐 Website Crawler",
            ],
            index=(
                0
                if st.session_state.mode == "Documents"
                else 1
            ),
            label_visibility="collapsed",
        )

        if selected_mode == "📄 Documents":
            st.session_state.mode = "Documents"
        else:
            st.session_state.mode = "Website Crawler"


with mode_col2:

    if st.session_state.mode == "Documents":

        st.markdown(
            """
            **📄 Documents**

            Ask questions about your uploaded documents.
            """
        )

    else:

        st.markdown(
            """
            **🌐 Website Crawler**

            Search information collected from the UET website.
            """
        )


# ============================================================
# RAG PIPELINE
# ============================================================

@st.cache_resource
def load_rag_pipeline():

    return RAGPipeline(
        retrieval_limit=3
    )


rag = load_rag_pipeline()


# ============================================================
# DISPLAY PREVIOUS CHAT
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            st.caption("Sources:")

            for source in message["sources"]:

                source_type = source.get(
                    "source_type",
                    "document"
                )

                if source_type == "website":

                    title = source.get(
                        "title",
                        ""
                    )

                    url = source.get(
                        "source",
                        ""
                    )

                    if title:
                        st.caption(
                            f"🌐 {title}"
                        )

                    st.caption(
                        url
                    )

                else:

                    st.caption(
                        f"📄 {source['source']} "
                        f"— Page {source['page_number']}"
                    )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a question..."
)


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # USER MESSAGE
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
    # ASSISTANT RESPONSE
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        if st.session_state.mode == "Website Crawler":

            status = st.status(
                "🌐 Searching UET website...",
                expanded=True,
            )

            status.write(
                "🔎 Finding relevant website information..."
            )

            time.sleep(0.4)

            status.write(
                "📚 Searching indexed UET website content..."
            )

            result = rag.answer(question)

            status.write(
                "✨ Generating answer..."
            )

            time.sleep(0.3)

            status.update(
                label="🌐 UET website search complete",
                state="complete",
                expanded=False,
            )

        else:

            status = st.status(
                "📄 Searching documents...",
                expanded=True,
            )

            status.write(
                "🔎 Finding relevant document information..."
            )

            result = rag.answer(question)

            status.write(
                "✨ Generating answer..."
            )

            status.update(
                label="📄 Document search complete",
                state="complete",
                expanded=False,
            )


        # ----------------------------------------------------
        # ANSWER
        # ----------------------------------------------------

        st.write(
            result["answer"]
        )


        # ----------------------------------------------------
        # SOURCES
        # ----------------------------------------------------

        if result["sources"]:

            st.caption("Sources:")

            for source in result["sources"]:

                source_type = source.get(
                    "source_type",
                    "document"
                )

                if source_type == "website":

                    title = source.get(
                        "title",
                        ""
                    )

                    url = source.get(
                        "source",
                        ""
                    )

                    if title:

                        st.caption(
                            f"🌐 {title}"
                        )

                    st.caption(
                        url
                    )

                else:

                    st.caption(
                        f"📄 {source['source']} "
                        f"— Page {source['page_number']}"
                    )


    # --------------------------------------------------------
    # SAVE ASSISTANT MESSAGE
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

st.caption(
    "UET AI Assistant · Document & Website Intelligence System"
)