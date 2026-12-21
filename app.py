
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langchain_core.output_parsers import StrOutputParser


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Anas AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. LOAD ENVIRONMENT VARIABLES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Support both local .env and deployed Streamlit secrets.
try:
    GROQ_API_KEY = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY", "")
    )
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

try:
    GROQ_MODEL = st.secrets.get(
        "GROQ_MODEL",
        os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    )
except Exception:
    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

if not GROQ_API_KEY:
    st.error("Groq API key not found!")
    st.info(
        "Add GROQ_API_KEY to your D:\\LangChain\\.env "
        "file or Streamlit secrets."
    )
    st.stop()


# ============================================================
# 3. INITIALIZE SESSION STATE
# ============================================================

# Store multiple conversations in the current Streamlit session.
# Migrate the old single-chat messages if this app is updated while a
# previous Streamlit session is still active.
if "conversations" not in st.session_state:
    old_messages = st.session_state.get("messages", [])
    first_chat_id = str(uuid.uuid4())

    st.session_state.conversations = [
        {
            "id": first_chat_id,
            "title": "New Conversation",
            "messages": old_messages,
        }
    ]
    st.session_state.active_conversation_id = first_chat_id

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = (
        st.session_state.conversations[0]["id"]
    )

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Make the existing app code use the messages from the selected chat.
active_conversation = next(
    (
        chat for chat in st.session_state.conversations
        if chat["id"] == st.session_state.active_conversation_id
    ),
    None,
)

if active_conversation is None:
    active_conversation = {
        "id": str(uuid.uuid4()),
        "title": "New Conversation",
        "messages": [],
    }
    st.session_state.conversations.append(active_conversation)
    st.session_state.active_conversation_id = active_conversation["id"]

st.session_state.messages = active_conversation["messages"]


# ============================================================
# 4. LANGCHAIN FUNCTIONS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_chat_model(model_name, temperature, max_tokens, _api_key):

    return ChatGroq(

        model=model_name,

        api_key=_api_key,

        temperature=temperature,

        max_tokens=max_tokens,

        reasoning_effort="low",

        reasoning_format="hidden",

        timeout=120,

        max_retries=2

    )


def to_langchain_history(messages):

    history = []

    for message in messages:

        if message["role"] == "user":

            history.append(
                HumanMessage(content=message["content"])
            )

        elif message["role"] == "assistant":

            history.append(
                AIMessage(content=message["content"])
            )

    return history


# ============================================================
# 5. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0b1020;
    }

    [data-testid="stSidebar"] {
        background-color: #101a30;
        border-right: 1px solid #263653;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -1px;
        color: #ffffff;
        margin-bottom: 0;
    }

    .main-subtitle {
        color: #9aaac7;
        font-size: 0.95rem;
        margin-top: 5px;
    }

    .welcome-card {
        background: linear-gradient(
            135deg,
            #17294d,
            #18213b
        );
        border: 1px solid #354a72;
        border-radius: 18px;
        padding: 28px;
        margin: 25px 0;
    }

    .welcome-card h3 {
        color: white;
        font-size: 1.5rem;
    }

    .welcome-card p {
        color: #c1cee4;
        font-size: 0.95rem;
    }

    .status-card {
        background: #192641;
        border: 1px solid #304668;
        padding: 12px;
        border-radius: 12px;
        color: #dce8ff;
    }

    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #354c75;
        background-color: #182742;
        color: white;
        min-height: 48px;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        background-color: #273d67;
        border-color: #7395d4;
        color: white;
    }

    .footer {
        text-align: center;
        color: #8392b2;
        font-size: 0.75rem;
        padding: 28px 0 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🤖 Anas AI")

    st.caption("Your personal AI assistant")

    st.divider()

    if st.button(
        "➕ New Conversation",
        use_container_width=True,
        key="create_new_conversation",
    ):
        new_chat = {
            "id": str(uuid.uuid4()),
            "title": "New Conversation",
            "messages": [],
        }

        st.session_state.conversations.append(new_chat)
        st.session_state.active_conversation_id = new_chat["id"]
        st.session_state.messages = new_chat["messages"]
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("### 💬 Chat History")

    # Show newest conversations first.
    for chat in reversed(st.session_state.conversations):
        is_active = (
            chat["id"] == st.session_state.active_conversation_id
        )
        button_label = (
            f"● {chat['title']}" if is_active else chat["title"]
        )

        if st.button(
            button_label,
            key=f"open_chat_{chat['id']}",
            use_container_width=True,
            help="Open this conversation",
        ):
            st.session_state.active_conversation_id = chat["id"]
            st.session_state.messages = chat["messages"]
            st.session_state.pending_prompt = None
            st.rerun()

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    st.caption("Model: GPT-OSS-20B")

    st.caption("Provider: Groq Cloud")

    temperature = st.slider(
        "Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1
    )

    max_tokens = st.slider(
        "Response Length",
        min_value=256,
        max_value=4096,
        value=1024,
        step=256
    )

    context_turns = st.slider(
        "Conversation Memory",
        min_value=1,
        max_value=12,
        value=6
    )

    st.markdown("### 🎨 Answer Style")

    answer_style = st.selectbox(
        "Choose your preferred style",
        [
            "Balanced",
            "Concise",
            "Detailed",
            "Teaching mode"
        ]
    )

    st.divider()

    st.markdown("### 📊 Chat Information")

    st.write(
        "Messages:",
        len(st.session_state.messages)
    )

    st.write("Model:", "GPT-OSS-20B")

    st.write("Framework:", "LangChain")

    st.write("Provider:", "Groq")


# ============================================================
# 7. MAIN HEADER
# ============================================================

col1, col2 = st.columns([5, 1])

with col1:

    st.markdown(
        '<div class="main-title">Anas AI ✨</div>'
        '<div class="main-subtitle">'
        'Your intelligent personal AI assistant'
        '</div>',
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        """
        <div class="status-card">
            🟢 Connected
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ============================================================
# 8. ANSWER STYLE INSTRUCTIONS
# ============================================================

style_instructions = {

    "Balanced":
        "Give clear, helpful answers with enough detail.",

    "Concise":
        "Keep answers short and focused unless detail is requested.",

    "Detailed":
        "Give comprehensive explanations, examples and practical details.",

    "Teaching mode":
        "Teach step by step. Define important terms, "
        "use simple examples and explain difficult concepts."

}


# ============================================================
# 9. WELCOME SCREEN AND SUGGESTIONS
# ============================================================

if not st.session_state.messages:

    st.markdown(
        """
        <div class="welcome-card">
            <h3>Welcome to Anas AI 👋</h3>
            <p>
                What would you like to work on today?
                Choose a suggestion below or ask your own question.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    suggestions = [

        (
            "🧠 Explain a concept",
            "Explain how self-attention works in Transformers "
            "with a simple example."
        ),

        (
            "💻 Help with Python",
            "Teach me Python functions with a practical example."
        ),

        (
            "🚀 Build an AI project",
            "Suggest a step-by-step LangChain project "
            "for my portfolio."
        )

    ]

    cols = st.columns(3)

    for index, (label, value) in enumerate(suggestions):

        with cols[index]:

            if st.button(
                label,
                use_container_width=True,
                key=f"suggestion_{index}"
            ):

                st.session_state.pending_prompt = value


# ============================================================
# 10. DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    avatar = (
        "🧑‍💻"
        if message["role"] == "user"
        else "🤖"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])


# ============================================================
# 11. CHAT INPUT
# ============================================================

user_prompt = st.chat_input("Message Anas AI...")

if st.session_state.pending_prompt:

    user_prompt = st.session_state.pending_prompt

    st.session_state.pending_prompt = None


# ============================================================
# 12. GENERATE AI RESPONSE
# ============================================================

if user_prompt:

    previous_messages = (
        st.session_state.messages.copy()
    )

    # Save current user message
    st.session_state.messages.append({

        "role": "user",

        "content": user_prompt

    })

    # Give a new conversation a title based on its first user message.
    active_conversation = next(
        chat for chat in st.session_state.conversations
        if chat["id"] == st.session_state.active_conversation_id
    )

    if active_conversation["title"] == "New Conversation":
        clean_title = " ".join(user_prompt.split())
        active_conversation["title"] = (
            clean_title[:35] + ("..." if len(clean_title) > 35 else "")
        )

    with st.chat_message("user", avatar="🧑‍💻"):

        st.markdown(user_prompt)

    # Prepare conversation history
    history_messages = to_langchain_history(
        previous_messages[-(context_turns * 2):]
    )

    # GPT-OSS prompting instructions
    # are included in the user message.
    instructions = (
        "You are Anas AI, a helpful, friendly "
        "and accurate AI assistant. "

        "Explain technical subjects clearly. "
        "Use Markdown when helpful. "
        "Provide working Python code when requested. "
        "Never claim to perform actions you have not performed. "

        + style_instructions[answer_style]
    )

    # Create prompt
    prompt_template = ChatPromptTemplate.from_messages([

        MessagesPlaceholder(
            variable_name="chat_history"
        ),

        (
            "human",
            "{instructions}\n\nUser question:\n{input}"
        )

    ])

    try:

        # Connect to Groq
        chat_model = get_chat_model(
            GROQ_MODEL,
            temperature,
            max_tokens,
            GROQ_API_KEY
        )

        # Build LangChain pipeline
        chain = (
            prompt_template
            | chat_model
            | StrOutputParser()
        )

        # Generate streaming response
        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("Anas AI is thinking..."):

                answer = st.write_stream(

                    chain.stream({

                        "instructions": instructions,

                        "input": user_prompt,

                        "chat_history": history_messages

                    })

                )

        # Save assistant response
        st.session_state.messages.append({

            "role": "assistant",

            "content": answer

        })

        # Refresh the sidebar so the new conversation title appears immediately.
        st.rerun()

    except Exception as error:

        # Remove unanswered user message
        if (
            st.session_state.messages
            and st.session_state.messages[-1]["role"] == "user"
        ):

            st.session_state.messages.pop()

        st.error(
            "Anas AI couldn't complete your request."
        )

        st.caption(
            f"{type(error).__name__}: {str(error)[:700]}"
        )

        st.info(
            "Check your Groq API key, model access, "
            "internet connection, rate limits and billing."
        )


# ============================================================
# 13. DOWNLOAD CONVERSATION
# ============================================================

if st.session_state.messages:

    conversation_text = "# Anas AI Conversation\n\n"

    for message in st.session_state.messages:

        role = (
            "You"
            if message["role"] == "user"
            else "Anas AI"
        )

        conversation_text += (
            f"## {role}\n\n"
            f"{message['content']}\n\n"
        )

    st.divider()

    st.download_button(

        label="📥 Download Conversation",

        data=conversation_text,

        file_name="anas_ai_conversation.md",

        mime="text/markdown"

    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown(

    """
    <div class="footer">
        Anas AI · Your personal AI assistant
        <br>
        Powered by LangChain + Groq + GPT-OSS-20B
    </div>
    """,

    unsafe_allow_html=True

)
