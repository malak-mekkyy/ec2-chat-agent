# EC2 Chat Agent

A chat-based AI agent that creates and terminates Amazon EC2 instances from plain-language requests, built with Groq (tool calling), boto3 and Streamlit.

## Guardrails (enforced in code)
- micro/small instance types only
- one instance per request
- confirmation before any create or terminate
- tags on every instance
- no keys in the code (credentials come from the environment)

## Setup
1. `git clone` this repo and `cd` into it
2. `python -m venv .venv` and activate it
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your Groq API key
5. Add your AWS Academy credentials (access key, secret key and session token) to `~/.aws/credentials` or as environment variables

## Run
`streamlit run app.py`
