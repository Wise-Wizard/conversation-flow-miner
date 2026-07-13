"""Generate a synthetic broadband/ISP tech-support dataset with known ground truth.

The dataset is deterministic (seeded) so tests can assert the miner recovers the
planted main flow and edge cases and *nothing else* (success criterion #4).

Design:
- 7-step canonical MAIN flow, present in (almost) every call, with heavy phrasing
  variation so clustering is a real task rather than string-matching.
- 5 planted EDGE-CASE types, each inserted mid-call in a handful of conversations.
- Output: data/conversations/*.txt (+ two .json to exercise multi-format ingest),
  and data/ground_truth.json for verification.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "conversations"
GT_PATH = ROOT / "data" / "ground_truth.json"

# --- MAIN FLOW ---------------------------------------------------------------
# Each step lists agent-side and customer-side phrasings. One of each is sampled
# per conversation. Steps are emitted in order, alternating speakers.
MAIN_FLOW = [
    {
        "id": "greeting",
        "name": "Greeting & opening",
        "agent": [
            "Thank you for calling SwiftNet broadband support, my name is Ravi. How can I help you today?",
            "Good morning, you've reached SwiftNet technical support, this is Priya speaking. What can I do for you?",
            "Hello and thanks for calling SwiftNet, my name is Adam. How may I assist you today?",
            "SwiftNet support, this is Meera. How can I help?",
            "Thanks for holding, you're through to SwiftNet support, Sam here. What seems to be the trouble?",
        ],
        "customer": [
            "Hi there, my internet has completely stopped working.",
            "Hello, I'm having trouble with my broadband connection.",
            "Hi, my WiFi keeps dropping out and I can't get online.",
            "Yeah hi, my internet's been down since this morning.",
            "Hi, my connection is really slow and keeps cutting off.",
        ],
    },
    {
        "id": "verify",
        "name": "Verify identity / account",
        "agent": [
            "Sure, I can help with that. Could you confirm your account number or the postcode on the account please?",
            "I'm sorry to hear that. Can I take your full name and the first line of your address to verify the account?",
            "No problem. For security, may I have your account number and date of birth please?",
            "Let me pull up your account. Could you give me your postcode and the name on the account?",
            "Happy to look into it. Can you confirm the account holder's name and your phone number please?",
        ],
        "customer": [
            "Yes, my account number is 4471902 and the postcode is BR3 4QT.",
            "Sure, it's under John Miller, 14 Ashwood Road.",
            "My account number is 5582013 and my date of birth is the third of May.",
            "The postcode is EC1 7AB and it's under Sarah Thompson.",
            "It's account 6690455, phone number ends in 8842.",
        ],
    },
    {
        "id": "describe_fault",
        "name": "Describe the fault",
        "agent": [
            "Thanks, I've verified the account. Can you tell me a bit more about what's happening?",
            "Great, you're verified. When did you first notice the problem?",
            "Perfect, thank you. Can you describe exactly what you're seeing?",
            "That's all confirmed. Walk me through what's going wrong.",
            "Lovely, verified. So tell me what the issue is exactly.",
        ],
        "customer": [
            "The router lights are on but none of my devices can connect to the internet.",
            "It was fine last night but this morning there's no connection at all.",
            "The broadband light is flashing red and nothing will load.",
            "Web pages just time out and video calls keep freezing.",
            "I get a connection for a minute then it drops again, over and over.",
        ],
    },
    {
        "id": "line_check",
        "name": "Run line diagnostics",
        "agent": [
            "Let me run a quick line test on your connection, this will take about thirty seconds.",
            "I'm going to check the line from our end now, please bear with me.",
            "Okay, I'm running diagnostics on your broadband line right now.",
            "Let me check the status of your line and the exchange, one moment.",
            "I'll do a remote test on the line to see what's going on.",
        ],
        "customer": [
            "Okay, no problem, I'll wait.",
            "Sure, take your time.",
            "Alright, thanks.",
            "Okay, go ahead.",
            "No worries, I'll hold.",
        ],
    },
    {
        "id": "reboot",
        "name": "Guided router reboot",
        "agent": [
            "The line looks stable, so let's power-cycle the router. Please unplug it, wait ten seconds, and plug it back in.",
            "I'd like you to restart the router — switch it off at the wall, count to twenty, then switch it back on.",
            "Let's reboot the hub. Pull the power cable out, wait thirty seconds, then reconnect it.",
            "Can you turn the router off and on again for me? Leave it off for about fifteen seconds.",
            "Please restart your router by unplugging it, waiting a moment, and plugging it back in.",
        ],
        "customer": [
            "Okay, I've unplugged it... and now I've plugged it back in.",
            "Done, it's restarting now, the lights are coming back on.",
            "Right, I've switched it off and on again.",
            "Okay it's rebooting, I can see the lights flashing.",
            "I've done that, it's powering back up now.",
        ],
    },
    {
        "id": "resolution",
        "name": "Confirm resolution",
        "agent": [
            "The lights should go solid green in a minute. Can you try loading a website now?",
            "Give it a moment to reconnect, then let me know if you're back online.",
            "It should reconnect shortly — can you check if your devices can reach the internet now?",
            "Once the WiFi light is steady, try browsing and tell me if it works.",
            "That should do it. Are you able to get online now?",
        ],
        "customer": [
            "Yes! It's working now, the page loaded straight away. Thank you so much.",
            "Brilliant, I'm back online. That did the trick.",
            "Yes, everything's connecting again now, great.",
            "It's working, the light is green and pages are loading. Thanks!",
            "Perfect, connection's back. Really appreciate it.",
        ],
    },
    {
        "id": "close",
        "name": "Wrap up & close",
        "agent": [
            "Wonderful. Is there anything else I can help you with today?",
            "Glad that's sorted. Anything else before I let you go?",
            "Great to hear. Is there anything else you need?",
            "Perfect. Was there anything else I could do for you?",
            "Happy to help. Anything further today?",
        ],
        "customer": [
            "No, that's everything. Thanks for your help, goodbye.",
            "No that's all, thank you very much. Bye.",
            "That's all I needed, cheers. Bye bye.",
            "Nope, all good now. Thanks again, goodbye.",
            "No thanks, you've been great. Take care, bye.",
        ],
    },
]

# --- EDGE CASES --------------------------------------------------------------
# Each edge is a customer question + agent answer pair inserted into a call
# (after the fault description). These are deliberately OFF the main flow.
EDGE_CASES = [
    {
        "id": "billing_dispute",
        "name": "Billing dispute",
        "pairs": [
            ("While I've got you — why has my bill gone up by fifteen pounds this month?",
             "I can see a promotional discount expired last month, which is why the price increased. I can look at current offers for you."),
            ("Also, I was charged twice on my last statement, can you sort that out?",
             "I do see a duplicate charge there. I'll raise a refund for the extra payment, it'll be back within five working days."),
            ("Can you explain why my direct debit was higher than usual?",
             "It looks like there was a one-off installation fee added. Let me confirm whether that was correct and adjust it if not."),
        ],
    },
    {
        "id": "cancellation",
        "name": "Cancellation request",
        "pairs": [
            ("Honestly I've had enough of this, I want to cancel my broadband.",
             "I'm sorry to hear that. I can start a cancellation, but there's a thirty-day notice period. Would you like me to note the request?"),
            ("If this keeps happening I'd like to cancel my contract please.",
             "I understand. You're outside your minimum term, so there's no early exit fee. Shall I process the cancellation?"),
            ("I want to end my service and switch to another provider.",
             "No problem, I can arrange that. You'll need a switching code, which I can generate for you now."),
        ],
    },
    {
        "id": "house_move",
        "name": "House move / relocation",
        "pairs": [
            ("By the way, I'm moving house next month, can I take my broadband with me?",
             "Absolutely, we offer a home move service. I can check availability at your new postcode and schedule the transfer."),
            ("I'm relocating in three weeks, how do I move my service to the new address?",
             "I can set up a house move for you. There may be a small activation fee at the new property, and we'll keep your package the same."),
        ],
    },
    {
        "id": "complaint_escalation",
        "name": "Complaint escalation",
        "pairs": [
            ("This is the third time this week, I want to make a formal complaint and speak to a manager.",
             "I completely understand your frustration. I'm logging a formal complaint now and a team leader will call you back within twenty-four hours."),
            ("I'm really not happy with the service, can you escalate this to a supervisor?",
             "Of course. I'm escalating this to my supervisor and raising a complaint reference so it's tracked properly."),
        ],
    },
    {
        "id": "engineer_visit",
        "name": "Engineer visit scheduling",
        "pairs": [
            ("The reboot didn't help at all — can you send an engineer out to check it?",
             "Yes, since the remote fixes haven't worked I'll book an engineer visit. The next available slot is Thursday between 8am and 1pm."),
            ("I think there's a fault with the line outside, can someone come and look?",
             "That's possible. I'll arrange for an engineer to inspect the external line. Would a morning or afternoon appointment suit you better?"),
        ],
    },
]

SPEAKER_ALIASES_AGENT = ["Agent", "Rep", "Support"]
SPEAKER_ALIASES_CUSTOMER = ["Customer", "Caller"]


def build_conversation(rng: random.Random, edge_idx: int | None):
    """Return (turns, edge_id_or_None). turns = list of (speaker, text)."""
    turns: list[tuple[str, str]] = []
    edge_id = None
    for step in MAIN_FLOW:
        turns.append(("agent", rng.choice(step["agent"])))
        turns.append(("customer", rng.choice(step["customer"])))
        # Insert the edge case right after the fault description.
        if edge_idx is not None and step["id"] == "describe_fault":
            edge = EDGE_CASES[edge_idx]
            q, a = rng.choice(edge["pairs"])
            turns.append(("customer", q))
            turns.append(("agent", a))
            edge_id = edge["id"]
    return turns, edge_id


def render_txt(turns, agent_alias, customer_alias) -> str:
    lines = []
    for speaker, text in turns:
        label = agent_alias if speaker == "agent" else customer_alias
        lines.append(f"{label}: {text}")
    return "\n".join(lines) + "\n"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # clear old
    for p in OUT_DIR.glob("*.txt"):
        p.unlink()
    for p in OUT_DIR.glob("*.json"):
        p.unlink()

    rng = random.Random(20260713)
    n_total = 28
    # ~8 calls carry an edge case; distribute across the 5 types.
    edge_plan = [None] * n_total
    edge_positions = [3, 6, 9, 12, 15, 18, 21, 24]
    for i, pos in enumerate(edge_positions):
        edge_plan[pos] = i % len(EDGE_CASES)

    manifest = []
    for i in range(n_total):
        turns, edge_id = build_conversation(rng, edge_plan[i])
        cid = f"call_{i+1:02d}"
        agent_alias = rng.choice(SPEAKER_ALIASES_AGENT)
        customer_alias = rng.choice(SPEAKER_ALIASES_CUSTOMER)
        # Emit two of the calls as JSON to prove multi-format ingest.
        if i in (4, 11):
            fname = f"{cid}.json"
            payload = [{"speaker": s, "text": t} for s, t in turns]
            (OUT_DIR / fname).write_text(json.dumps(payload, indent=2))
        else:
            fname = f"{cid}.txt"
            (OUT_DIR / fname).write_text(render_txt(turns, agent_alias, customer_alias))
        manifest.append({"id": cid, "file": fname, "edge": edge_id})

    ground_truth = {
        "domain": "Broadband / ISP technical support",
        "main_flow": [{"id": s["id"], "name": s["name"]} for s in MAIN_FLOW],
        "edge_cases": [{"id": e["id"], "name": e["name"]} for e in EDGE_CASES],
        "conversations": manifest,
        "n_conversations": n_total,
        "n_edge_conversations": sum(1 for e in edge_plan if e is not None),
    }
    GT_PATH.write_text(json.dumps(ground_truth, indent=2))
    print(f"Wrote {n_total} conversations to {OUT_DIR}")
    print(f"  edge-bearing calls: {ground_truth['n_edge_conversations']}")
    print(f"Ground truth -> {GT_PATH}")


if __name__ == "__main__":
    main()
