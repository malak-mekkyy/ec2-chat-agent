"""EC2 operations + guardrails.

Every guardrail lives HERE, in plain Python, so the LLM cannot talk its way around it.
Credentials are never in the code: boto3 finds them via its standard chain
(~/.aws/credentials, env vars, ...).
"""
import os
import re
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

REGION = os.getenv("AWS_REGION", "us-east-1")

# ---- Guardrail configuration -------------------------------------------------
ALLOWED_TYPES = {"t2.micro", "t2.small", "t3.micro", "t3.small"}   # micro/small only
MANAGED_KEY, MANAGED_VALUE = "ManagedBy", "ec2-chat-agent"          # tag proving "ours"
MAX_MANAGED_ACTIVE = 3                                              # blast-radius cap
# -----------------------------------------------------------------------------

AMI_SSM_PARAM = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
ACTIVE_STATES = ["pending", "running", "stopping", "stopped"]
_ID_RE = re.compile(r"^i-[0-9a-f]{8,17}$")


class GuardrailError(Exception):
    """Raised when a request violates a rule. The message is safe to show the user."""


def _ec2():
    return boto3.client("ec2", region_name=REGION)


def _tags_to_dict(instance):
    return {t["Key"]: t["Value"] for t in instance.get("Tags", [])}


def _clean_name(name):
    name = re.sub(r"[^A-Za-z0-9 _.-]", "", (name or "").strip())[:40]
    return name or "chat-agent-instance"


def _latest_ami():
    """Latest Amazon Linux 2023 AMI (SSM first, describe_images as fallback)."""
    try:
        ssm = boto3.client("ssm", region_name=REGION)
        return ssm.get_parameter(Name=AMI_SSM_PARAM)["Parameter"]["Value"]
    except ClientError:
        images = _ec2().describe_images(
            Owners=["amazon"],
            Filters=[
                {"Name": "name", "Values": ["al2023-ami-2023*-x86_64"]},
                {"Name": "state", "Values": ["available"]},
            ],
        )["Images"]
        if not images:
            raise GuardrailError("Could not find an Amazon Linux AMI in this region.")
        return max(images, key=lambda i: i["CreationDate"])["ImageId"]


# ---- Read-only ---------------------------------------------------------------
def list_managed():
    resp = _ec2().describe_instances(
        Filters=[
            {"Name": f"tag:{MANAGED_KEY}", "Values": [MANAGED_VALUE]},
            {"Name": "instance-state-name", "Values": ACTIVE_STATES},
        ]
    )
    out = []
    for r in resp["Reservations"]:
        for i in r["Instances"]:
            out.append(
                {
                    "instance_id": i["InstanceId"],
                    "name": _tags_to_dict(i).get("Name", ""),
                    "type": i["InstanceType"],
                    "state": i["State"]["Name"],
                    "public_ip": i.get("PublicIpAddress"),
                    "private_ip": i.get("PrivateIpAddress"),
                }
            )
    return out


# ---- Validation (called at proposal time AND again at execution time) --------
def validate_create(instance_type, name):
    itype = (instance_type or "").strip().lower()
    if itype not in ALLOWED_TYPES:
        raise GuardrailError(
            f"'{instance_type}' is not allowed. Only {', '.join(sorted(ALLOWED_TYPES))} are permitted."
        )
    if len(list_managed()) >= MAX_MANAGED_ACTIVE:
        raise GuardrailError(
            f"Limit reached: {MAX_MANAGED_ACTIVE} agent-managed instances already exist. Terminate one first."
        )
    return itype, _clean_name(name)


def validate_terminate(instance_id):
    iid = (instance_id or "").strip().lower()
    if not _ID_RE.match(iid):
        raise GuardrailError(f"'{instance_id}' is not a valid instance ID (expected i-xxxxxxxx).")
    try:
        inst = _ec2().describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
    except (ClientError, IndexError):
        raise GuardrailError(f"Instance {iid} was not found in {REGION}.")
    if _tags_to_dict(inst).get(MANAGED_KEY) != MANAGED_VALUE:
        raise GuardrailError(f"{iid} was not created by this agent, so I won't touch it.")
    if inst["State"]["Name"] in ("shutting-down", "terminated"):
        raise GuardrailError(f"{iid} is already {inst['State']['Name']}.")
    return iid


# ---- Mutating (only ever called after the user clicks Confirm) ---------------
def create_instance(instance_type, name):
    itype, name = validate_create(instance_type, name)
    ec2 = _ec2()
    tags = [
        {"Key": "Name", "Value": name},
        {"Key": MANAGED_KEY, "Value": MANAGED_VALUE},
        {"Key": "CreatedBy", "Value": "chat-agent"},
        {"Key": "CreatedAt", "Value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    ]
    resp = ec2.run_instances(
        ImageId=_latest_ami(),
        InstanceType=itype,
        MinCount=1,          # one instance per request - hard-coded, not an LLM parameter
        MaxCount=1,
        MetadataOptions={"HttpTokens": "required"},  # IMDSv2 only
        TagSpecifications=[
            {"ResourceType": "instance", "Tags": tags},
            {"ResourceType": "volume", "Tags": tags},
        ],
    )
    iid = resp["Instances"][0]["InstanceId"]
    ec2.get_waiter("instance_running").wait(
        InstanceIds=[iid], WaiterConfig={"Delay": 5, "MaxAttempts": 30}
    )
    d = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
    return {
        "instance_id": iid,
        "name": name,
        "type": itype,
        "state": d["State"]["Name"],
        "public_ip": d.get("PublicIpAddress"),
        "private_ip": d.get("PrivateIpAddress"),
    }


def terminate_instance(instance_id):
    iid = validate_terminate(instance_id)
    resp = _ec2().terminate_instances(InstanceIds=[iid])
    return {"instance_id": iid, "state": resp["TerminatingInstances"][0]["CurrentState"]["Name"]}
