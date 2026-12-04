"""
Streamlit UI for the multi-agent research pipeline.

Place this file next to pipeline.py and agents.py, then run:
    streamlit run app.py
"""

import time
import traceback
from datetime import datetime

import streamlit as st  # type: ignore[reportMissingImports]

from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain
from pipeline import get_text

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem;}
        div[data-testid="stMetricValue"] {font-size: 1.4rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"topic", "time", "result"}


# --------------------------------------------------------------------------
# Pipeline (same logic as pipeline.run_pipeline, but reports progress to UI)
# --------------------------------------------------------------------------
def run_pipeline_ui(topic: str, status_box) -> dict:
    state = {"topic": topic, "timings": {}}

    # Step 1 - Search agent
    with status_box.status("Step 1 — Search agent is working…", expanded=True) as s1:
        t0 = time.time()
        st.write("Searching the web for reliable, recent information…")
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {
                "messages": [
                    ("user", f"Find reliable, recent, and detailed information about: {topic}")
                ]
            }
        )
        tool_outputs = "\n\n".join(
            get_text(m) for m in search_result["messages"] if m.type == "tool"
        )
        state["search_results"] = (
            get_text(search_result["messages"][-1])
            + "\n\nRAW SOURCES WITH URLS:\n"
            + tool_outputs
        )
        state["timings"]["Search"] = time.time() - t0
        s1.update(
            label=f"Step 1 — Search complete ({state['timings']['Search']:.1f}s)",
            state="complete",
            expanded=False,
        )

    # Step 2 - Reader agent
    with status_box.status("Step 2 — Reader agent is scraping top resources…", expanded=True) as s2:
        t0 = time.time()
        st.write("Picking the most relevant URL and scraping it…")
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about '{topic}',"
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search results: \n {state['search_results'][:800]}",
                    )
                ]
            }
        )
        state["scraped_content"] = get_text(reader_result["messages"][-1])
        state["timings"]["Read"] = time.time() - t0
        s2.update(
            label=f"Step 2 — Scraping complete ({state['timings']['Read']:.1f}s)",
            state="complete",
            expanded=False,
        )

    # Step 3 - Writer chain
    with status_box.status("Step 3 — Writer is generating the report…", expanded=True) as s3:
        t0 = time.time()
        st.write("Drafting the final report from the research…")
        research_combined = (
            f"Search Results: \n{state['search_results']} \n\n"
            f"Detailed scrape content: \n {state['scraped_content']} "
        )
        state["report"] = writer_chain.invoke(
            {"topic": topic, "research": research_combined}
        )
        state["timings"]["Write"] = time.time() - t0
        s3.update(
            label=f"Step 3 — Report generated ({state['timings']['Write']:.1f}s)",
            state="complete",
            expanded=False,
        )

    # Step 4 - Critic chain
    with status_box.status("Step 4 — Critic is evaluating the report…", expanded=True) as s4:
        t0 = time.time()
        st.write("Reviewing the report for quality and gaps…")
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        state["timings"]["Critique"] = time.time() - t0
        s4.update(
            label=f"Step 4 — Critique complete ({state['timings']['Critique']:.1f}s)",
            state="complete",
            expanded=False,
        )

    return state


def as_text(value) -> str:
    """Chains may return a plain str or a message object; normalise to str."""
    if isinstance(value, str):
        return value
    if hasattr(value, "content"):
        return get_text(value)
    return str(value)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🔎 Research Assistant")
    st.caption("Multi-agent pipeline: Search → Read → Write → Critique")

    st.markdown(
        """
        **How it works**
        1. **Search agent** finds sources on the web
        2. **Reader agent** scrapes the best URL
        3. **Writer chain** drafts the report
        4. **Critic chain** reviews it
        """
    )

    st.divider()
    st.subheader("Past runs")
    if st.session_state.history:
        for i, item in enumerate(reversed(st.session_state.history)):
            if st.button(
                f"{item['topic'][:40]}  ·  {item['time']}",
                key=f"hist_{i}",
                use_container_width=True,
            ):
                st.session_state.result = item["result"]
                st.rerun()
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.session_state.result = None
            st.rerun()
    else:
        st.caption("No runs yet.")

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("Multi-Agent Research Assistant")
st.write("Enter a topic and let the agents search, read, write, and critique for you.")

with st.form("topic_form", clear_on_submit=False):
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Latest advances in solid-state batteries",
    )
    submitted = st.form_submit_button("🚀 Run research", type="primary")

if submitted:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        progress_area = st.container()
        try:
            result = run_pipeline_ui(topic.strip(), progress_area)
            st.session_state.result = result
            st.session_state.history.append(
                {
                    "topic": topic.strip(),
                    "time": datetime.now().strftime("%H:%M"),
                    "result": result,
                }
            )
            st.success("Research complete!")
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            with st.expander("Error details"):
                st.code(traceback.format_exc())

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
result = st.session_state.result
if result:
    st.divider()
    st.subheader(f"Results: {result['topic']}")

    # Timing metrics
    cols = st.columns(len(result["timings"]) + 1)
    for col, (name, secs) in zip(cols, result["timings"].items()):
        col.metric(name, f"{secs:.1f}s")
    cols[-1].metric("Total", f"{sum(result['timings'].values()):.1f}s")

    report_text = as_text(result["report"])
    feedback_text = as_text(result["feedback"])

    tab_report, tab_feedback, tab_search, tab_scrape = st.tabs(
        ["📄 Report", "🧐 Critic feedback", "🔎 Search results", "🌐 Scraped content"]
    )

    with tab_report:
        st.markdown(report_text)
        st.download_button(
            "⬇️ Download report (.md)",
            data=report_text,
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(feedback_text)
        st.download_button(
            "⬇️ Download feedback (.md)",
            data=feedback_text,
            file_name="critic_feedback.md",
            mime="text/markdown",
        )

    with tab_search:
        st.markdown(result["search_results"])

    with tab_scrape:
        st.markdown(result["scraped_content"])

    full_export = (
        f"# {result['topic']}\n\n"
        f"## Report\n\n{report_text}\n\n"
        f"## Critic Feedback\n\n{feedback_text}\n"
    )
    st.download_button(
        "⬇️ Download report + feedback",
        data=full_export,
        file_name="research_full.md",
        mime="text/markdown",
    )