# YouTube Transcript Chatbot

A small retrieval-augmented generation (RAG) chatbot that fetches an English transcript from a YouTube video, splits it into chunks, embeds the chunks with Google Gemini, and answers questions using the transcript as context.

## Requirements

- Python 3.10 or newer
- A Google AI API key
- A YouTube video with an available English transcript

## Setup

Create and activate a virtual environment, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirment.txt
```

Create a `.env` file in the project directory and add your Google API key:

```text
GOOGLE_API_KEY=your_google_api_key
```

Keep `.env` private; do not commit it to GitHub.

## Run

```bash
python youtubechatbot.py
```

Enter questions about the video in the terminal. Type `exit` to quit. To use a different video, change the `video_id` value in `youtubechatbot.py`.

The transcript is fetched when the script starts, and the vector store is held in memory. It is rebuilt the next time you run the script.
