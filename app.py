import logging
import os
import streamlit as st
from agent import build_graph
from uuid import uuid4
from langgraph.checkpoint.memory import InMemorySaver

st.set_page_config(
    page_title="Python Debugging Agent",
    page_icon="🐱‍👤",
)

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"
os.environ["LANGSMITH_API_KEY"] = st.secrets["LANGSMITH_API_KEY"]
os.environ["LANGSMITH_AGENT_ID"] = "python-debugging-agent"
os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = "local"

logger = logging.getLogger(__name__)

st.title("Python Code Debugging Agent")
st.caption(
    "AI suggestions may be incorrect. Submitted code is not executed."
)

code = st.text_area(
    "Python code",
    height=200,
    max_chars=15000,
)

traceback_text = st.text_area(
    "Traceback (optional)",
    height=200,
    max_chars=10000,
)

if "checkpointer" not in st.session_state:
    st.session_state["checkpointer"] = InMemorySaver()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid4())

if st.button("Clear debugging memory"):
    st.session_state["checkpointer"] = InMemorySaver()
    st.session_state["thread_id"] = str(uuid4())
    st.session_state.pop("last_result", None)
    st.success("Debugging memory cleared.")

if st.button("Analyse code"):
    if not code.strip():
        st.warning("Please paste some Python code.")
        st.stop()

    # Starting information for the LangGraph workflow.
    initial_state = {
        
        "original_code": code,
        "traceback_text": traceback_text,
        "error_message": "",
        "corrected_code": "",
        "explanation": "",
        "attempts": 0,
        "verification_error": "",
        "syntax_valid": False,
        "package_info": {},
    }

    try:
          graph = build_graph(
            api_key=st.secrets["OPENROUTER_API_KEY"],
            checkpointer=st.session_state["checkpointer"],
        )

          config = {
            "configurable": {
                "thread_id": st.session_state["thread_id"]
            }
        }

          with st.spinner("Checking syntax and analysing code..."):
            result = graph.invoke(initial_state, config=config)
          st.session_state["last_result"] = result

    except Exception:
        logger.exception("Debugging request failed.")
        st.error(
            "Could not analyse the code. "
            "Check the terminal for error details."
        )
        st.stop()

if "last_result" in st.session_state:
    result = st.session_state["last_result"]

    st.subheader("Submitted traceback")
    submitted_traceback = result.get("traceback_text", "")

    if submitted_traceback.strip():
        st.code(submitted_traceback, language="text")
    else:
        st.info("No traceback was provided.")

    st.subheader("Original syntax check")

    if result["error_message"]:
        st.error(result["error_message"])
    else:
        st.info("No syntax error detected in the original code.")

    st.subheader("Explanation")
    st.write(result["explanation"])

    st.subheader("Suggested code")
    st.code(result["corrected_code"], language="python")

    st.subheader("Suggested code verification")

    if result["syntax_valid"]:
        st.success("Suggested code passed the syntax check.")
    else:
        st.error("Syntax verification failed.")
        st.code(result["verification_error"], language="text")

    st.caption(f"AI attempts: {result['attempts']}")
    st.info("Code was not executed. Runtime behavior has not been tested.")

    with st.expander("Debugging memory"):
        history = result.get("history", [])
        if history:
            st.json(history)
        else:
            st.info("No debugging history was returned by the graph.")
    
    with st.expander("PyPI package lookup"):
        package_info = result.get("package_info", {})
        if package_info:
            st.json(package_info)
        else:
            st.info("No package lookup was requested.")

   