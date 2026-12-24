"""Streamlit interface for the website RAG agent."""

import logging
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from urllib.parse import urlparse

import streamlit as st

from app import run_llm
from ingestion import load_and_store_documents


st.set_page_config(page_title="Gather — Website intelligence", page_icon="✳", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f7f8f6; color: #202b24; }
    [data-testid="stHeader"] { background: #f7f8f6; }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e8ece8; }
    [data-testid="stSidebar"] .block-container { padding: 2rem 1.2rem; }
    .block-container { max-width: 1400px; padding: 2.5rem 4rem 3rem; }
    h1, h2, h3 { color: #202b24; letter-spacing: -0.035em; }
    h1 { font-size: 2.6rem !important; }
    h2 { font-size: 1.25rem !important; }
    p, [data-testid="stCaptionContainer"] { color: #829287; }
    [data-testid="stVerticalBlockBorderWrapper"] > div,
    [data-testid="stForm"] {
        background: #fff; border: 1px solid #e6ebe6; border-radius: 12px;
        box-shadow: 0 5px 20px rgba(32,55,36,.025);
    }
    [data-testid="stForm"] { padding: 1.25rem; }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
        background: #fafbfa; border: 1px solid #e3e9e3; border-radius: 7px;
        color: #354b3a;
    }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
        border-color: #94b992; box-shadow: 0 0 0 3px #eaf3e8;
    }
    button[kind="primaryFormSubmit"], button[kind="primary"] {
        background: #315a40; border-color: #315a40; color: white; border-radius: 7px;
    }
    button[kind="primaryFormSubmit"]:hover, button[kind="primary"]:hover {
        background: #244a32; border-color: #244a32; color: white;
    }
    button[kind="primaryFormSubmit"] p, button[kind="primary"] p { color: white; }
    .eyebrow { color: #76977a; font-size: .68rem; font-weight: 700;
        letter-spacing: .14em; margin: 1.5rem 0 .4rem; }
    .section-kicker { color: #8b9b8e; font-size: .64rem; font-weight: 700;
        letter-spacing: .13em; margin-top: 1.5rem; }
    .brand { color: #24342a; font-size: 1.65rem; font-weight: 800; letter-spacing: -.08em; }
    .brand span { background: #284f3a; color: #d9f4b7; border-radius: 10px;
        padding: .15rem .45rem; margin-right: .4rem; }
    .sidebar-nav { background: #edf4ed; color: #335f41; padding: .8rem;
        border-radius: 8px; font-size: .82rem; font-weight: 700; }
    .sidebar-note { background: #f3f6ed; border: 1px solid #e8eee1;
        padding: 1rem; border-radius: 12px; color: #648165; font-size: .8rem;
        line-height: 1.6; margin-top: 4rem; }
    .sidebar-note strong { color: #344b3b; }
    @media (max-width: 768px) {
        .block-container { padding: 2rem 1.25rem; }
        h1 { font-size: 2rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in {
    "source": None,
    "answer": None,
    "activity": [],
    "activity_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown('<div class="brand"><span>✳</span>gather.</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">YOUR WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-nav">◈ &nbsp; Website intelligence &nbsp; ↗</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-note">✳<br><strong>A little more clarity.</strong><br>'
        "Turn any webpage into knowledge you can actually use.</div>",
        unsafe_allow_html=True,
    )
    st.caption("Gather workspace · Personal space")

st.caption("Workspace  /  Website intelligence")
st.markdown('<div class="eyebrow">✳ &nbsp; YOUR AI RESEARCH COMPANION</div>', unsafe_allow_html=True)
st.title("Curiosity, meet clarity.")
st.caption("Bring a website. Ask anything. Get answers grounded in what matters.")
left, right = st.columns([1.5, 1], gap="large")
activity_slot = right.empty()


def render_activity(working=False):
    activity_slot.empty()
    with activity_slot.container(border=True):
        st.markdown('<div class="section-kicker">BEHIND THE SCENES</div>', unsafe_allow_html=True)
        st.subheader("Agent activity")
        st.caption("A little transparency goes a long way.  ·  " + ("WORKING" if working else "READY"))
        if not st.session_state.activity and not st.session_state.activity_error:
            st.markdown("#### ✳  All quiet for now")
            st.caption("When your agent gets to work, you can follow along here.")
        for index, (title, detail) in enumerate(st.session_state.activity):
            marker = "◌" if working and index == len(st.session_state.activity) - 1 else "✓"
            st.write(f"{marker}  **{title}**")
            st.caption(detail)
        if st.session_state.activity_error:
            st.error(st.session_state.activity_error)
        st.divider()
        st.caption("✧  Thoughtful answers take a moment. Good things are happening here.")


def run_with_activity(function, *args):
    """Run external work off-thread while rendering progress on Streamlit's thread."""
    events = Queue()
    st.session_state.activity = []
    st.session_state.activity_error = None
    render_activity(working=True)

    def report(title, detail):
        events.put((title, detail))

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(function, *args, report)
        while not future.done() or not events.empty():
            try:
                event = events.get(timeout=0.1)
            except Empty:
                continue
            st.session_state.activity.append(event)
            render_activity(working=True)
        try:
            return future.result()
        except Exception as exc:
            logging.exception("RAG workspace operation failed")
            st.session_state.activity_error = str(exc) or type(exc).__name__
            return None


render_activity()

with left:
    st.markdown('<div class="section-kicker">01 / YOUR SOURCE</div>', unsafe_allow_html=True)
    st.subheader("Start with a website")
    st.caption("Add a link and we'll make its content ready to explore.")
    with st.form("website_form"):
        url = st.text_input("Website URL", placeholder="https://example.com")
        st.caption("ⓘ Public webpages work best. We'll read and index the page for you.")
        add_website = st.form_submit_button("Add website ↗", type="primary")

    if add_website:
        url = url.strip()
        try:
            parsed = urlparse(url)
            valid_url = parsed.scheme in ("http", "https") and bool(parsed.hostname)
        except ValueError:
            valid_url = False
        if not valid_url:
            st.session_state.activity = []
            st.session_state.activity_error = "Enter a valid URL starting with http:// or https://."
            render_activity()
        else:
            with st.spinner("Reading and indexing your website..."):
                result = run_with_activity(load_and_store_documents, url)
            if result is not None:
                st.session_state.source = result
                st.session_state.answer = None
            st.rerun()

    st.markdown('<div class="section-kicker">02 / YOUR QUESTION</div>', unsafe_allow_html=True)
    st.subheader("What would you like to know?")
    st.caption("Ask a question about your source and let the agent do the digging.")
    source = st.session_state.source
    if source:
        st.caption(f"●  {source['url']} · {source['chunks']} passages indexed")
    else:
        st.caption("○  No website added yet")
    with st.form("question_form"):
        question = st.text_area(
            "Your question",
            placeholder="e.g. What are the key ideas on this page?",
            disabled=source is None,
        )
        st.caption("✧  Answers grounded in your source")
        ask = st.form_submit_button("Ask question ↗", type="primary", disabled=source is None)

    if ask and source:
        question = question.strip()
        if not question:
            st.session_state.activity = []
            st.session_state.activity_error = "Enter a question."
            render_activity()
        else:
            st.session_state.answer = None
            with st.spinner("Thinking through your question..."):
                result = run_with_activity(run_llm, question, source["source_id"])
            if result is not None:
                st.session_state.answer = result
            st.rerun()

    if st.session_state.answer:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">✳ &nbsp; THE ANSWER</div>', unsafe_allow_html=True)
            st.subheader("Here's what I found")
            st.markdown(st.session_state.answer["answer"])
            docs = st.session_state.answer["context_docs"]
            if docs:
                st.caption(f"RETRIEVED PASSAGES · {len(docs)}")
                for index, doc in enumerate(docs, 1):
                    with st.expander(f"Passage {index} · {doc['source']}"):
                        st.text(doc["content"])

st.caption("MADE FOR CURIOUS MINDS ✳  ·  Less searching, more discovering.")
