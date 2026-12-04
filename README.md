website url: https://research-assistant1agent.streamlit.app/
# Multi-Agent Research Assistant

A multi-agent research system built with LangChain, with a Streamlit web UI.
Give it a topic and it searches the web, reads the best source, writes a
report, and then critiques that report.

## How it works

1. **Search agent** finds reliable, recent sources on the topic
2. **Reader agent** picks the most relevant URL and scrapes it for detail
3. **Writer chain** drafts a report from the research
4. **Critic chain** reviews the report and gives feedback

## Project structure

| File | Purpose |
|------|---------|
| `agents.py` | Search agent, reader agent, writer chain, critic chain |
| `tools.py` | Tools used by the agents |
| `pipeline.py` | Runs the four steps from the terminal |
| `app.py` | Streamlit web UI |

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project folder and add your API keys
(for example, your LLM provider key and search API key).

## Run

Web UI:

```bash
python -m streamlit run app.py
```

Terminal:

```bash
python pipeline.py
```

## Features

- Live progress for each pipeline step
- Tabs for the report, critic feedback, search results, and scraped content
- Download reports as Markdown
- History of past runs in the sidebar
