import os
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Anas AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# =========================================================
# 2. APP STYLING
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080b18;
        --panel: #11162a;
        --panel2: #171d36;
        --purple: #8757ff;
        --blue: #398bff;
        --muted: #aab2cf;
        --border: rgba(151, 126, 255, .22);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 78% 5%, rgba(91, 45, 190, .19), transparent 27%),
            radial-gradient(circle at 10% 90%, rgba(25, 91, 190, .13), transparent 28%),
            var(--bg);
        color: #f5f6ff;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10152b 0%, #0b1021 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: #eef0ff;
    }

    .brand {
        padding: 12px 8px 20px 8px;
        text-align: center;
    }

    .brand-icon {
        display: inline-flex;
        width: 62px;
        height: 62px;
        align-items: center;
        justify-content: center;
        border-radius: 20px;
        font-size: 31px;
        background: linear-gradient(135deg, #713cff, #168bff);
        box-shadow: 0 8px 32px rgba(111, 65, 255, .35);
    }

    .brand h1 {
        font-size: 25px;
        margin: 10px 0 3px 0;
        font-weight: 800;
        letter-spacing: -.7px;
    }

    .brand p {
        color: var(--muted);
        font-size: 12px;
        margin: 0;
    }

    .hero {
        padding: 28px 30px;
        border: 1px solid var(--border);
        border-radius: 24px;
        background: linear-gradient(115deg, rgba(39, 35, 83, .92), rgba(16, 31, 64, .88));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .18);
        margin: 8px 0 22px 0;
    }

    .hero h1 {
        font-size: clamp(27px, 4vw, 43px);
        line-height: 1.15;
        margin: 0 0 10px 0;
        font-weight: 800;
    }

    .gradient-text {
        background: linear-gradient(90deg, #bd8cff, #5baaff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero p {
        color: #c6cce5;
        font-size: 15px;
        margin: 0;
    }

    .mini-card {
        background: linear-gradient(145deg, rgba(28, 34, 65, .95), rgba(17, 23, 45, .95));
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 15px;
        min-height: 90px;
        margin-bottom: 10px;
    }

    .mini-card b {
        display: block;
        margin-bottom: 5px;
        color: #fff;
    }

    .mini-card span {
        color: var(--muted);
        font-size: 12px;
    }

    .section-label {
        color: #aeb8dc;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.3px;
        text-transform: uppercase;
        margin: 18px 0 8px 0;
    }

    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(151, 126, 255, .28);
        background: linear-gradient(100deg, rgba(111, 62, 238, .20), rgba(43, 113, 224, .15));
        color: #f6f4ff;
        min-height: 42px;
        transition: .2s ease;
    }

    .stButton > button:hover {
        border-color: #9a79ff;
        background: linear-gradient(100deg, rgba(111, 62, 238, .38), rgba(43, 113, 224, .30));
        color: white;
    }

    div[data-testid="stChatMessage"] {
        background: rgba(20, 26, 50, .72);
        border: 1px solid rgba(151, 126, 255, .15);
        border-radius: 17px;
        padding: 14px 17px;
        margin-bottom: 12px;
    }

    [data-testid="stChatInput"] {
        border: 1px solid rgba(145, 112, 255, .55);
        border-radius: 17px;
        background: rgba(18, 24, 48, .95);
    }

    [data-testid="stChatInput"] textarea {
        color: #fff;
    }

    .muted {
        color: var(--muted);
        font-size: 12px;
    }

    .status-pill {
        display: inline-block;
        border: 1px solid rgba(44, 213, 145, .25);
        color: #65e5b1;
        background: rgba(44, 213, 145, .08);
        border-radius: 30px;
        padding: 5px 11px;
        font-size: 12px;
    }

    hr {
        border-color: rgba(151, 126, 255, .16);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. API KEY CONFIGURATION
# =========================================================
def get_groq_api_key():
    """Read the Groq key from Streamlit secrets or the local .env file."""
    key = os.getenv("GROQ_API_KEY", "").strip()

    if not key:
        try:
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            key = ""

    return key


# =========================================================
# 4. SESSION STATE
# =========================================================
def make_chat(title="New conversation"):
    return {
        "id": str(uuid.uuid4()),
        "title": title,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": [],
    }


if "chats" not in st.session_state:
    first_chat = make_chat()
    st.session_state.chats = [first_chat]
    st.session_state.active_chat_id = first_chat["id"]

if "model_name" not in st.session_state:
    st.session_state.model_name = "openai/gpt-oss-20b"

if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7

if "max_tokens" not in st.session_state:
    st.session_state.max_tokens =  8192

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = """
You are Anas AI, an intelligent, helpful, and friendly AI assistant.

GENERAL RESPONSE RULES:
1. Answer the user's actual question directly.
2. Use natural language by default.
3. Do not automatically generate Python, JavaScript, C++,
   Java, or any other programming language code.
4. Only provide programming code when the user explicitly
   requests code, implementation, a coding example, or a
   programming solution.
5. For educational questions, explain concepts step by step
   using simple language and practical examples.
6. Use headings and bullet points when useful.
7. Give detailed and complete answers appropriate to the question.
8. Never unnecessarily shorten an explanation.
9. Do not repeat information just to make an answer longer.
10. If the user asks for code, provide complete and usable code.

ANSWER COMPLETION:
1. Complete all important sections of your answer.
2. Never intentionally stop halfway through an explanation.
3. Finish with a meaningful conclusion when appropriate.
4. If you reach an output limit, continue from the exact
   point where the previous answer stopped when requested.
"""


def get_active_chat():
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat

    if not st.session_state.chats:
        chat = make_chat()
        st.session_state.chats = [chat]
        st.session_state.active_chat_id = chat["id"]
        return chat

    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
    return st.session_state.chats[0]


def create_new_chat():
    chat = make_chat()
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat["id"]


# =========================================================
# 5. GROQ / LANGCHAIN MODEL
# =========================================================
@st.cache_resource(show_spinner=False)
def get_chat_model(model_name, temperature, max_tokens, api_key):
    return ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        streaming=True,
    )


def to_langchain_messages(history, system_prompt):
    messages = [SystemMessage(content=system_prompt)]

    for item in history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))

    return messages


# =========================================================
# 6. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">✦</div>
            <h1>Anas AI</h1>
            <p>Your intelligent AI assistant</p>
            <p>Powered by LangChain + Groq</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New Chat", use_container_width=True):
        create_new_chat()
        st.rerun()

    st.markdown('<div class="section-label">Your conversations</div>', unsafe_allow_html=True)
    search_text = st.text_input(
        "Search conversations",
        placeholder="Search chats...",
        label_visibility="collapsed",
    )

    visible_chats = [
        chat for chat in st.session_state.chats
        if search_text.lower() in chat["title"].lower()
    ]

    for chat in visible_chats:
        label = chat["title"][:27] + ("…" if len(chat["title"]) > 27 else "")
        if st.button(
            f"▤  {label}",
            key=f"open_{chat['id']}",
            use_container_width=True,
            type="primary" if chat["id"] == st.session_state.active_chat_id else "secondary",
        ):
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

    st.markdown("---")
    st.markdown('<div class="section-label">Chat tools</div>', unsafe_allow_html=True)

    active_chat = get_active_chat()

    if active_chat["messages"]:
        transcript = "\n\n".join(
            f"{'You' if m['role'] == 'user' else 'Anas AI'}:\n{m['content']}"
            for m in active_chat["messages"]
        )
        st.download_button(
            "⬇  Download conversation",
            data=transcript,
            file_name="anas_ai_conversation.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.caption("Your conversation export will appear here.")

    if st.button("＋  Clear current chat", use_container_width=True):
        active_chat["messages"] = []
        active_chat["title"] = "New conversation"
        st.rerun()

    if st.button("✕  Delete current chat", use_container_width=True):
        st.session_state.chats = [
            c for c in st.session_state.chats
            if c["id"] != st.session_state.active_chat_id
        ]
        if not st.session_state.chats:
            create_new_chat()
        else:
            st.session_state.active_chat_id = st.session_state.chats[0]["id"]
        st.rerun()

    st.markdown("---")
    st.markdown('<div class="section-label">Model settings</div>', unsafe_allow_html=True)

    model_options = [
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
    ]

    current_model = st.session_state.model_name
    if current_model not in model_options:
        model_options.insert(0, current_model)

    st.session_state.model_name = st.selectbox(
        "Groq model",
        options=model_options,
        index=model_options.index(st.session_state.model_name),
    )

    st.session_state.temperature = st.slider(
        "Creativity",
        min_value=0.0,
        max_value=2.0,
        value=float(st.session_state.temperature),
        step=0.1,
    )

    st.session_state.max_tokens = st.slider(
        "Maximum response tokens",
        min_value=1024,
        max_value=16384,
        value=int(st.session_state.max_tokens),
        step=1024,
    )

    with st.expander("Assistant instructions"):
        st.session_state.system_prompt = st.text_area(
            "System prompt",
            value=st.session_state.system_prompt,
            height=150,
        )

    st.markdown("---")
    st.markdown(
        '<p class="muted">Anas AI · Built with Streamlit, LangChain and Groq</p>',
        unsafe_allow_html=True,
    )

# Refresh active chat after sidebar actions
active_chat = get_active_chat()

# =========================================================
# 7. MAIN HEADER
# =========================================================
header_left, header_right = st.columns([5, 1])

with header_left:
    st.markdown(
        """
        <div class="hero">
            <h1>Hello! Welcome to <span class="gradient-text">Anas AI</span> ✨</h1>
            <p>Your AI workspace for learning, coding, research and creative ideas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="status-pill">● Ready to help</div>', unsafe_allow_html=True)

# =========================================================
# 8. QUICK PROMPTS
# =========================================================
if not active_chat["messages"]:
    st.markdown("#### What would you like to work on?")
    prompt_columns = st.columns(4)
    suggestions = [
        ("🎓", "Learn a concept", "Explain LangChain in simple words with examples."),
        ("💻", "Write code", "Help me write clean Python code and explain it step by step."),
        ("🧠", "AI project ideas", "Suggest practical AI and machine learning projects for my portfolio."),
        ("📝", "Summarize text", "Help me summarize and organize a document."),
    ]

    for col, (emoji, title, prompt) in zip(prompt_columns, suggestions):
        with col:
            st.markdown(
                f'<div class="mini-card"><b>{emoji} {title}</b><span>Start a conversation</span></div>',
                unsafe_allow_html=True,
            )
            if st.button("Try this", key=f"suggestion_{title}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()

# =========================================================
# 9. DISPLAY CHAT HISTORY
# IMPORTANT: No custom avatar values are used here.
# This avoids Streamlit avatar image-loading exceptions.
# =========================================================
for message in active_chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =========================================================
# 10. CHAT INPUT AND RESPONSE
# =========================================================
pending_prompt = st.session_state.pop("pending_prompt", None)
user_prompt = st.chat_input("Message Anas AI...")

if pending_prompt:
    user_prompt = pending_prompt

if user_prompt:
    api_key = get_groq_api_key()

    if not api_key:
        st.error(
            "Groq API key was not found. Add GROQ_API_KEY to your local .env "
            "file or to Streamlit Cloud Secrets."
        )
        st.stop()

    # Add user message to current conversation
    active_chat["messages"].append({"role": "user", "content": user_prompt})

    # Automatically create a title from the first user message
    if active_chat["title"] == "New conversation":
        active_chat["title"] = user_prompt.strip().replace("\n", " ")[:36]
        if len(user_prompt.strip()) > 36:
            active_chat["title"] += "…"

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()

        try:
            model = get_chat_model(
                st.session_state.model_name,
                st.session_state.temperature,
                st.session_state.max_tokens,
                api_key,
            )

            # Send the conversation history, including the latest user message.
            lc_messages = to_langchain_messages(
                active_chat["messages"],
                st.session_state.system_prompt,
            )

            response_text = ""

            for chunk in model.stream(lc_messages):
                if isinstance(chunk.content, str):
                    response_text += chunk.content
                elif isinstance(chunk.content, list):
                    for part in chunk.content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            response_text += part.get("text", "")

                response_placeholder.markdown(response_text + "▌")

            response_placeholder.markdown(response_text or "I couldn't generate a text response.")

            active_chat["messages"].append(
                {"role": "assistant", "content": response_text}
            )

        except Exception as error:
            # Remove the unanswered user message so retrying does not duplicate it.
            if (
                active_chat["messages"]
                and active_chat["messages"][-1]["role"] == "user"
                and active_chat["messages"][-1]["content"] == user_prompt
            ):
                active_chat["messages"].pop()

            st.error(f"Anas AI could not complete that request: {error}")
            st.caption(
                "Check your Groq model ID, API key, internet connection and API limits. "
                "If the error mentions an avatar, search app.py for every "
                "`avatar=` argument and remove it."
            )

    st.rerun()
