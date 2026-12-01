import html
import os
import re
from datetime import datetime

import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()  # loads GROQ_API_KEY / GROQ_MODEL / AWS_REGION from a local .env

from agent import Agent  # noqa: E402  (import after load_dotenv)
import ec2_tools as t  # noqa: E402

st.set_page_config(page_title="EC2 agent", layout="centered")

# Palette: midnight navy / cloud white / electric lime
NAVY, PANEL, CLOUD, LIME, MUTED = "#0A1230", "#121C42", "#F2F5FA", "#CCFF00", "#8FA0C4"

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.stApp {background: NAVY;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 720px; padding-top: 1.5rem; padding-bottom: 7rem;}
[data-testid="stSidebar"] {background: #0F1A3D; border-right: 1px solid rgba(242,245,250,.08);}

/* chat header */
.chat-header {display: flex; align-items: center; gap: .8rem; padding: .4rem 0 1rem 0;
  border-bottom: 1px solid rgba(242,245,250,.10); margin-bottom: 1rem;}
.avatar {width: 44px; height: 44px; border-radius: 50%; background: LIME; color: NAVY;
  display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .95rem;}
.chat-header .name {color: CLOUD; font-weight: 700; font-size: 1.05rem; line-height: 1.2;}
.chat-header .status {color: MUTED; font-size: .8rem;}
.dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: LIME; margin-right: 6px;}

/* bubbles */
.row {display: flex; margin: .3rem 0;}
.row.user {justify-content: flex-end;}
.bubble {max-width: 78%; padding: .5rem .8rem .35rem .8rem; font-size: .95rem; line-height: 1.4;
  color: NAVY; word-wrap: break-word; overflow-wrap: anywhere;}
.row.bot .bubble {background: CLOUD; border-radius: 18px 18px 18px 4px;}
.row.user .bubble {background: LIME; border-radius: 18px 18px 4px 18px;}
.bubble code {background: rgba(10,18,48,.12); padding: 1px 5px; border-radius: 4px; font-size: .85em;}
.bubble .time {display: block; text-align: right; font-size: .68rem; opacity: .55; margin-top: .15rem;}
.bubble .label {font-size: .68rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  opacity: .6; margin-bottom: .15rem;}

/* typing indicator */
.typing span {display: inline-block; width: 7px; height: 7px; margin: 5px 2px; border-radius: 50%;
  background: NAVY; opacity: .25; animation: blink 1.2s infinite;}
.typing span:nth-child(2) {animation-delay: .2s;}
.typing span:nth-child(3) {animation-delay: .4s;}
@keyframes blink {0%, 80%, 100% {opacity: .2;} 40% {opacity: 1;}}

/* buttons */
.stButton > button {border-radius: 999px; background: transparent; color: CLOUD;
  border: 1px solid rgba(242,245,250,.35);}
.stButton > button:hover {border-color: LIME; color: LIME; background: transparent;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: LIME; color: NAVY; border: 1px solid LIME; font-weight: 700;}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: #B8E600; color: NAVY; border-color: #B8E600;}

/* message box */
[data-testid="stBottom"], [data-testid="stBottom"] > div {background: NAVY;}
[data-testid="stChatInput"] {background: PANEL; border-radius: 999px; border: 1px solid rgba(242,245,250,.15);}
[data-testid="stChatInput"] textarea {color: CLOUD;}
[data-testid="stChatInputSubmitButton"] {background: LIME; color: NAVY; border-radius: 50%;}
</style>
"""
for k, v in {"NAVY": NAVY, "CLOUD": CLOUD, "LIME": LIME, "MUTED": MUTED, "PANEL": PANEL}.items():
    CSS = CSS.replace(k, v)
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = [
    ("Launch a small server", "Launch a small server called web-demo"),
    ("List my instances", "List my instances"),
    ("Terminate my instance", "Terminate my instance"),
]
WELCOME = "What do you need? I can launch or terminate EC2 instances."


# ---- message formatting ------------------------------------------------------
def now():
    return datetime.now().strftime("%H:%M")


def fmt(text):
    """Escape, then allow just `code`, **bold** and '- ' bullets. Safe for HTML."""
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    lines = ["&bull; " + ln[2:] if ln.startswith("- ") else ln for ln in s.split("\n")]
    return "<br>".join(lines)


def bubble(role, text, time=None, label=None):
    cls = "user" if role == "user" else "bot"
    lab = f'<div class="label">{label}</div>' if label else ""
    tm = f'<span class="time">{time}</span>' if time else ""
    return f'<div class="row {cls}"><div class="bubble">{lab}{fmt(text)}{tm}</div></div>'


TYPING = '<div class="row bot"><div class="bubble typing"><span></span><span></span><span></span></div></div>'


# ---- state helpers -----------------------------------------------------------
def add(role, text):
    st.session_state.history.append((role, text, now()))


def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = Agent()
        st.session_state.history = [("assistant", WELCOME, now())]
        st.session_state.instances = None
        st.session_state.inst_error = None
        refresh_instances()  # load the instance list once at startup


def reset_chat():
    for k in ("agent", "history"):
        st.session_state.pop(k, None)
    init_state()


def queue_prompt(text):
    st.session_state.queued = text


def refresh_instances():
    try:
        st.session_state.instances = t.list_managed()
        st.session_state.inst_error = None
    except (ClientError, BotoCoreError) as e:
        st.session_state.inst_error = str(e)


# ---- startup checks ----------------------------------------------------------
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Put it in a .env file (see .env.example).")
    st.stop()

init_state()
agent: Agent = st.session_state.agent

# ---- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.subheader("Examples")
    for label, text in EXAMPLES:
        st.button(label, on_click=queue_prompt, args=(text,), use_container_width=True)

    st.subheader("Instances")
    st.button("Refresh", on_click=refresh_instances, use_container_width=True)
    if st.session_state.inst_error:
        st.error(st.session_state.inst_error)
    elif not st.session_state.instances:
        st.caption("None running.")
    else:
        st.dataframe(
            [
                {
                    "id": i["instance_id"],
                    "name": i["name"],
                    "type": i["type"],
                    "state": i["state"],
                    "public ip": i["public_ip"] or "-",
                }
                for i in st.session_state.instances
            ],
            hide_index=True,
            use_container_width=True,
        )

    st.write("")
    st.button("Clear chat", on_click=reset_chat, use_container_width=True)

# ---- chat header -------------------------------------------------------------
st.markdown(
    f'<div class="chat-header"><div class="avatar">EC2</div><div>'
    f'<div class="name">EC2 agent</div>'
    f'<div class="status"><span class="dot"></span>online &middot; {t.REGION} &middot; micro and small only</div>'
    f"</div></div>",
    unsafe_allow_html=True,
)

# ---- conversation ------------------------------------------------------------
st.markdown(
    "".join(bubble(r, txt, tm) for r, txt, tm in st.session_state.history),
    unsafe_allow_html=True,
)

# Confirmation gate (ONLY these buttons can create/terminate)
if agent.pending:
    st.markdown(
        bubble("assistant", agent.describe_pending(), label="Waiting for your confirmation"),
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Confirm", type="primary", use_container_width=True):
        with st.spinner("Working, this can take about 30 seconds..."):
            add("assistant", agent.confirm())
            refresh_instances()
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        add("assistant", agent.cancel())
        st.rerun()

# ---- input -------------------------------------------------------------------
typed = st.chat_input("Message")
prompt = st.session_state.pop("queued", None) or typed
if prompt:
    add("user", prompt)
    st.markdown(bubble("user", prompt, now()), unsafe_allow_html=True)
    slot = st.empty()
    slot.markdown(TYPING, unsafe_allow_html=True)
    add("assistant", agent.chat(prompt))
    st.rerun()
