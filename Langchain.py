
import os
from pathlib import Path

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


# ==========================================
# STEP 1: LOAD GROQ API KEY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

ENV_PATH = BASE_DIR / ".env"

load_dotenv(
    dotenv_path=ENV_PATH,
    override=True
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL_ID = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found in D:\\LangChain\\.env"
    )

print("Groq API key loaded successfully!")
print("Selected Model:", MODEL_ID)


# ==========================================
# STEP 2: CONNECT TO GROQ MODEL
# ==========================================

chat_model = ChatGroq(

    model=MODEL_ID,

    api_key=GROQ_API_KEY,

    temperature=0.6,

    max_tokens=1024,

    max_retries=2,

    timeout=120

)


# ==========================================
# STEP 3: CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a helpful AI assistant.

        Your responsibilities:

        1. Answer questions clearly.
        2. Explain technical concepts step by step.
        3. Use simple language.
        4. Provide Python examples when required.
        5. Maintain conversation context.
        6. Be friendly and accurate.
        """
    ),

    MessagesPlaceholder(
        variable_name="chat_history"
    ),

    (
        "human",
        "{input}"
    )

])


# ==========================================
# STEP 4: CREATE LANGCHAIN CHAIN
# ==========================================

chain = (
    prompt
    | chat_model
    | StrOutputParser()
)


# ==========================================
# STEP 5: CONVERSATION HISTORY
# ==========================================

chat_history = []


# ==========================================
# STEP 6: START CHATBOT
# ==========================================

print("\n====================================")
print("       GPT-OSS-20B CHATBOT")
print("====================================")

print("Provider: Groq")
print("Model:", MODEL_ID)

print("\nCommands:")
print("exit  - Stop chatbot")
print("reset - Clear conversation history")

print("\nChatbot is ready!\n")


# ==========================================
# STEP 7: CHAT LOOP
# ==========================================

while True:

    try:

        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit"]:

            print("\nChatbot closed. Goodbye!")
            break

        if user_input.lower() == "reset":

            chat_history.clear()

            print("\nConversation history cleared!\n")
            continue

        if not user_input:
            continue

        # Generate response
        response = chain.invoke({

            "input": user_input,

            "chat_history": chat_history

        })

        # Display AI response
        print("\nAI:", response, "\n")

        # Store conversation
        chat_history.extend([

            HumanMessage(content=user_input),

            AIMessage(content=response)

        ])

        # Keep latest 12 messages
        chat_history = chat_history[-12:]

    except KeyboardInterrupt:

        print("\nChatbot stopped.")
        break

    except Exception as error:

        print("\nAPI REQUEST FAILED!")

        print(type(error).__name__, ":", error)

        print(
            "\nCheck your Groq API key, model availability, "
            "internet connection and account limits.\n"
        )
