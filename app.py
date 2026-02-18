import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="Interactive AI Chatbot", page_icon="🤖")
st.title("🤖 Interactive AI Chatbot")

ACTIVE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
MEMORY_WINDOW = 8  # last N messages to send to model


# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
with st.sidebar:
    st.header("🔐 Configuration")
    hf_token = st.text_input("Hugging Face Access Token", type="password")

    if st.button("🧹 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_model" not in st.session_state:
    st.session_state.chat_model = None


# ---------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------------------------------------------
# INITIALIZE MODEL (ONLY ONCE)
# ---------------------------------------------------
if hf_token and st.session_state.chat_model is None:
    try:
        llm = HuggingFaceEndpoint(
            repo_id=ACTIVE_MODEL,
            huggingfacehub_api_token=hf_token,
            temperature=0.5,
            max_new_tokens=512,
        )

        st.session_state.chat_model = ChatHuggingFace(llm=llm)

    except Exception as e:
        st.error(f"Model Initialization Error: {e}")


# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------
if hf_token and st.session_state.chat_model:

    if prompt_text := st.chat_input("What's on your mind?"):

        # Display user message
        st.chat_message("user").markdown(prompt_text)
        st.session_state.messages.append(
            {"role": "user", "content": prompt_text}
        )

        try:
            chat_model = st.session_state.chat_model

            # -----------------------------
            # FORMAT MEMORY PROPERLY
            # -----------------------------
            formatted_history = []

            # Take only last MEMORY_WINDOW messages
            for msg in st.session_state.messages[-MEMORY_WINDOW:-1]:
                if msg["role"] == "user":
                    formatted_history.append(
                        HumanMessage(content=msg["content"])
                    )
                elif msg["role"] == "assistant":
                    formatted_history.append(
                        AIMessage(content=msg["content"])
                    )

            # -----------------------------
            # PROMPT TEMPLATE
            # -----------------------------
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", """
You are an intelligent AI assistant.

Guidelines:
- Provide clear and structured responses.
- Be concise but informative.
- If unsure about something, say you are unsure.
- Use bullet points when helpful.
"""),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}")
            ])

            chain = prompt_template | chat_model

            # -----------------------------
            # GENERATE RESPONSE
            # -----------------------------
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = chain.invoke({
                        "question": prompt_text,
                        "chat_history": formatted_history
                    })

                    st.markdown(response.content)

            # Store assistant response
            st.session_state.messages.append(
                {"role": "assistant", "content": response.content}
            )

        except Exception as e:
            st.error(f"Error generating response: {e}")

else:
    st.info("Please enter your Hugging Face token in the sidebar to start chatting.")
