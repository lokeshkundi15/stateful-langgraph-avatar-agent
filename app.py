import streamlit as st
import os
import time
import base64
import requests
import warnings
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain_community.utilities import SerpAPIWrapper
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# Page configuration
st.set_page_config(page_title="Stateful LangGraph Avatar Bot", page_icon="🤖", layout="wide")
warnings.filterwarnings("ignore", category=UserWarning, module="langgraph")

# Load environment variables
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
DID_API_KEY = os.getenv("DID_API_KEY")

st.title("🤖 Stateful LangGraph ReAct Bot & AI Avatar")
st.caption("Orchestrated via LangGraph State Machines, OpenRouter, SerpAPI, and D-ID Video Generation Layer")
st.markdown("---")

# Session State Initialization
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "latest_video_url" not in st.session_state:
    st.session_state.latest_video_url = None

# Base Components Setup
@st.cache_resource
def setup_agent_infrastructure():
    # Initialize ChatOpenAI pointing to OpenRouter
    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/auto",
        api_key=OPENROUTER_API_KEY,
        temperature=0
    )
    # Setup SerpAPI Google Search Tool
    search = SerpAPIWrapper(serpapi_api_key=SERPAPI_API_KEY)
    search_tool = Tool(
        name="google_search",
        func=search.run,
        description="Searches Google for real-time information."
    )
    memory = MemorySaver()
    # Create Graph Engine
    agent_engine = create_react_agent(model=llm, tools=[search_tool], checkpointer=memory)
    return agent_engine

if not OPENROUTER_API_KEY or not SERPAPI_API_KEY or not DID_API_KEY:
    st.error("❌ Missing required API keys (OPENROUTER_API_KEY, SERPAPI_API_KEY, DID_API_KEY) in your .env file!")
else:
    agent_executor = setup_agent_infrastructure()
    config = {"configurable": {"thread_id": "streamlit_session_101"}}

    # Layout Split: Chat on Left, Avatar Video on Right
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("💬 Persistent Agent Chat Context")
        # Display history
        for msg in st.session_state.agent_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_query := st.chat_input("Ask the agent anything (e.g., 'Compare current stock price of Apple vs Tesla')"):
            with st.chat_message("user"):
                st.markdown(user_query)
            st.session_state.agent_messages.append({"role": "user", "content": user_query})

            with st.chat_message("assistant"):
                status_box = st.empty()
                status_box.info("🔄 LangGraph Agent Entering Execution Chain...")
                
                # Dynamic Stream Tracking
                response_text = ""
                for chunk in agent_executor.stream({"messages": [{"role": "user", "content": user_query}]}, config=config):
                    if "agent" in chunk:
                        msg_obj = chunk["agent"]["messages"][0]
                        if msg_obj.tool_calls:
                            for tc in msg_obj.tool_calls:
                                status_box.warning(f"⚙️ Tool Call Dispatched: `{tc['name']}` | Args: {tc['args']}")
                    elif "tools" in chunk:
                        t_msg = chunk["tools"]["messages"][0]
                        status_box.success(f"📥 Tool Observation Received: {str(t_msg.content)[:100]}...")
                
                # Fetch final state answer
                final_state = agent_executor.get_state(config)
                response_text = final_state.values["messages"][-1].content
                status_box.empty()
                st.markdown(response_text)
                st.session_state.agent_messages.append({"role": "assistant", "content": response_text})
                
                # Trigger Video Generation via D-ID
                st.session_state.latest_video_url = None # Reset previous
                with col2:
                    with st.spinner("🎬 Generating AI Avatar Video Speak Layer..."):
                        try:
                            encoded_key = base64.b64encode(f"{DID_API_KEY}:".encode()).decode()
                            DID_API_URL = "https://api.d-id.com/talks"
                            payload = {
                                "script": {
                                    "type": "text",
                                    "subtitles": False,
                                    "provider": {"type": "microsoft", "voice_id": "en-US-JennyNeural"},
                                    "input": response_text[:200] # Kept short for quick polling limits
                                },
                                "source_url": "https://d-id-public-bucket.s3.us-west-2.amazonaws.com/alice.jpg"
                            }
                            headers = {"Authorization": f"Basic {encoded_key}", "Content-Type": "application/json"}
                            res = requests.post(DID_API_URL, headers=headers, json=payload)
                            res.raise_for_status()
                            talk_id = res.json().get("id")
                            
                            while True:
                                poll = requests.get(f"{DID_API_URL}/{talk_id}", headers=headers).json()
                                if poll.get("status") == "done":
                                    st.session_state.latest_video_url = poll["result_url"]
                                    break
                                elif poll.get("status") == "error":
                                    st.error("D-ID Rendering Failed.")
                                    break
                                time.sleep(2)
                        except Exception as ex:
                            st.error(f"Avatar Video Generation Failed: {ex}")
                st.rerun()

    with col2:
        st.subheader("🎬 AI Digital Avatar View")
        if st.session_state.latest_video_url:
            st.video(st.session_state.latest_video_url)
        else:
            st.info("Waiting for agent final response tokens to generate video layer.")