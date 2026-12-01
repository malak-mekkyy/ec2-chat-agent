"""LLM agent (Groq, free tier) with tool calling.

KEY DESIGN: the LLM can only *propose* create/terminate. The action is stored in
`self.pending` and executed only when the UI calls `confirm()` (a button click).
The model never gets a tool that mutates AWS directly.
"""
import json
import os

from botocore.exceptions import BotoCoreError, ClientError
from groq import Groq  # reads GROQ_API_KEY from the environment - no key in code

import ec2_tools as t

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = f"""You manage Amazon EC2 instances in an AWS Academy sandbox.

Tools: list_instances, propose_create_instance, propose_terminate_instance.

Rules:
- You can only PROPOSE actions. Nothing is created or terminated until the user
  presses the Confirm button in the UI. Never say an instance was created or
  terminated; say it is "waiting for your confirmation".
- Creating: call propose_create_instance. Default to t2.micro if no size is given
  (map "tiny/small server" to micro/small). Allowed types: {', '.join(sorted(t.ALLOWED_TYPES))}.
- One instance per request. If the user asks for several, explain the limit and
  propose just one.
- Terminating: if the user gives no instance ID, call list_instances first, then
  propose_terminate_instance for the right one (ask if ambiguous).
- If a tool returns an error, explain it plainly and suggest an allowed alternative.
- After proposing, ask the user to review and press Confirm or Cancel.
- Be brief."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_instances",
            "description": "List EC2 instances created by this agent that are not terminated.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_create_instance",
            "description": "Propose launching ONE EC2 instance. Needs user confirmation before it happens.",
            "parameters": {
                "type": "object",
                "properties": {
                    "instance_type": {
                        "type": "string",
                        "description": "EC2 instance type, e.g. t2.micro or t3.small",
                    },
                    "name": {"type": "string", "description": "Optional Name tag for the instance"},
                },
                "required": ["instance_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_terminate_instance",
            "description": "Propose terminating ONE instance by ID. Needs user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {"instance_id": {"type": "string", "description": "e.g. i-0abc123def4567890"}},
                "required": ["instance_id"],
            },
        },
    },
]


class Agent:
    def __init__(self):
        self.client = Groq()
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.pending = None  # {"action": "create"|"terminate", ...}

    # ---- tool dispatch -------------------------------------------------------
    def _run_tool(self, name, args):
        try:
            if name == "list_instances":
                return json.dumps(t.list_managed())
            if name == "propose_create_instance":
                itype, nm = t.validate_create(args.get("instance_type"), args.get("name"))
                self.pending = {"action": "create", "instance_type": itype, "name": nm}
                return "Staged. Waiting for the user to press Confirm in the UI. Nothing has been created yet."
            if name == "propose_terminate_instance":
                iid = t.validate_terminate(args.get("instance_id"))
                self.pending = {"action": "terminate", "instance_id": iid}
                return "Staged. Waiting for the user to press Confirm in the UI. Nothing has been terminated yet."
            return json.dumps({"error": f"unknown tool {name}"})
        except t.GuardrailError as e:
            return json.dumps({"error": f"Guardrail: {e}"})
        except (ClientError, BotoCoreError) as e:
            return json.dumps({"error": f"AWS error: {e}"})

    # ---- chat loop -----------------------------------------------------------
    def chat(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(MAX_TOOL_ROUNDS):
            try:
                resp = self.client.chat.completions.create(
                    model=MODEL,
                    messages=self.messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    temperature=0.2,
                )
            except Exception as e:  # network / rate limit / malformed tool call
                return f"LLM error: {e}\n\nPlease try rephrasing."
            msg = resp.choices[0].message
            entry = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            self.messages.append(entry)
            if not msg.tool_calls:
                return msg.content or ""
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": self._run_tool(tc.function.name, args)}
                )
        return "I got stuck deciding what to do. Could you rephrase?"

    # ---- confirmation (called by UI buttons, never by the LLM) ---------------
    def describe_pending(self):
        p = self.pending
        if not p:
            return ""
        if p["action"] == "create":
            return f"Create **1 × {p['instance_type']}** instance named **{p['name']}** in `{t.REGION}`?"
        return f"Terminate instance **{p['instance_id']}**? This cannot be undone."

    def confirm(self):
        p, self.pending = self.pending, None
        if not p:
            return "Nothing is waiting for confirmation."
        try:
            if p["action"] == "create":
                r = t.create_instance(p["instance_type"], p["name"])
                text = (
                    f"✅ Instance created.\n\n- **ID:** `{r['instance_id']}`\n- **Type:** {r['type']}\n"
                    f"- **State:** {r['state']}\n- **Public IP:** {r['public_ip'] or 'none'}\n"
                    f"- **Private IP:** {r['private_ip']}"
                )
            else:
                r = t.terminate_instance(p["instance_id"])
                text = f"✅ Termination requested for `{r['instance_id']}` (state: {r['state']})."
        except t.GuardrailError as e:
            text = f"⛔ Blocked by guardrail: {e}"
        except (ClientError, BotoCoreError) as e:
            text = f"❌ AWS error: {e}"
        # Keep the LLM's memory accurate (IDs/IPs) for follow-up questions
        self.messages.append({"role": "assistant", "content": text})
        return text

    def cancel(self):
        self.pending = None
        text = "Cancelled. Nothing was changed."
        self.messages.append({"role": "assistant", "content": text})
        return text
