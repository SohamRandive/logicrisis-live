"""
LogiCrisis inference script — OpenEnv hackathon baseline.

Runs all 9 tasks using an LLM (via OpenAI-compatible API) as the agent policy.
Falls back to a deterministic heuristic if the LLM is unavailable or parsing fails.

Environment variables:
  API_BASE_URL  — OpenAI-compatible endpoint (default: https://router.huggingface.co/v1)
  MODEL_NAME    — model to query (default: meta-llama/Llama-3.1-8B-Instruct)
  HF_TOKEN      — HuggingFace token with "Make calls to Inference Providers" permission
  OPENAI_API_KEY — API key (also accepted as fallback for HF_TOKEN)

Output format (stdout):
  [START] {...json...}
  [STEP]  {...json...}   (one per agent-turn)
  [END]   {...json...}
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

# Allow running from root without install
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI

from environment import LogiCrisisEnv, AgentAction, ActionType
from environment.tasks import ALL_TASK_IDS, get_task
from environment.world import WorldState, can_deliver


# ── Config ────────────────────────────────────────────────────────────────────

API_BASE_URL     = os.environ.get("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME       = os.environ.get("MODEL_NAME") or "meta-llama/Llama-3.1-8B-Instruct"
HF_TOKEN         = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY", "")
if "huggingface.co" not in API_BASE_URL and os.environ.get("OPENAI_API_KEY"):
    HF_TOKEN     = os.environ["OPENAI_API_KEY"]   # never send the HF token to another provider
LOCAL_IMAGE_NAME = os.environ.get("LOCAL_IMAGE_NAME", "")

MAX_RETRIES  = 2    # LLM call retries before falling back to heuristic
SEED         = 42


# ── OpenAI client ─────────────────────────────────────────────────────────────

_client: Optional[OpenAI] = None
last_llm_error: str = ""        # why the most recent failed call failed


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=API_BASE_URL,
            api_key=HF_TOKEN or "sk-no-key",
            timeout=30.0,
            max_retries=0,        # _llm_action does its own retrying
        )
    return _client


# ── Structured log helpers ────────────────────────────────────────────────────

def _log(tag: str, payload: dict) -> None:
    """Emit one structured log line to stdout."""
    print(f"[{tag}] {json.dumps(payload)}", flush=True)


# ── Heuristic fallback policy ─────────────────────────────────────────────────

def _heuristic_action(agent_id: str, obs, world: WorldState) -> dict:
    """
    Deterministic greedy policy:
    - For each cargo owned, find a non-blocked direct route to its destination.
    - If found, reroute; else wait.
    - For medium/hard tasks, propose a coalition on turn 1 if no coalition exists.
    """
    state = world.agent_states.get(agent_id)
    if state is None:
        return {"action_type": "wait", "reasoning": "no agent state"}

    # Coalition formation on first turn (helps Task 2 & 3 graders)
    if world.turn == 0 and not state.coalition_id:
        other_agents = [aid for aid in world.agent_states if aid != agent_id]
        if len(other_agents) >= 1:
            members = other_agents[:2]
            split = {agent_id: 0.5}
            for m in members:
                split[m] = 0.5 / len(members)
            return {
                "action_type": "propose_coalition",
                "coalition_id": f"coal_{agent_id}",
                "coalition_members": members,
                "reward_split": split,
                "reasoning": "early coalition for collaborative delivery",
            }

    # Cold storage rescue — highest priority
    for cargo in world.cargo_queue.values():
        if (cargo.temp_sensitive and not cargo.spoiled and not cargo.delivered
                and cargo.owner_agent == agent_id and state.cold_storage_units > 0
                and state.budget >= 200):
            return {
                "action_type": "deploy_cold_storage",
                "cargo_id": cargo.cargo_id,
                "reasoning": "deploy cold storage to protect temp-sensitive cargo",
            }

    # Reroute cargo to destination
    for cargo in world.cargo_queue.values():
        if cargo.delivered or cargo.spoiled or cargo.owner_agent != agent_id:
            continue
        # Port-to-port cargo goes by ship when a lane is open (there are none by default)
        for route in sorted(world.routes.values(), key=lambda r: r.mode != "sea"):
            if route.blocked:
                continue
            if can_deliver(route, cargo):
                if state.capacity_tons >= cargo.weight_tons:
                    how = "ship" if route.mode == "sea" else "direct route"
                    return {
                        "action_type": "reroute",
                        "cargo_id": cargo.cargo_id,
                        "route_id": route.route_id,
                        "reasoning": f"{how} {route.route_id} → {cargo.destination}",
                    }

    return {"action_type": "wait", "reasoning": "no actionable cargo or routes"}


# ── LLM policy ────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a logistics agent in a multi-agent supply chain crisis simulation.
You must respond with a single valid JSON action object.

Available action_types:
  reroute, request_transfer, prioritize_cargo, deploy_cold_storage,
  make_bid, accept_bid, reject_bid, counter_propose,
  propose_coalition, join_coalition, leave_coalition, assign_coalition_role, wait

Required fields: action_type (string), reasoning (string, max 100 chars)
Optional fields depend on action_type:
  reroute              → cargo_id, route_id
  make_bid             → cargo_id, bid_price, bid_capacity, target_agent
  accept_bid/reject_bid → bid_id
  counter_propose      → bid_id, bid_price
  propose_coalition    → coalition_id, coalition_members (list), reward_split (dict)
  join_coalition       → coalition_id
  deploy_cold_storage  → cargo_id
  prioritize_cargo     → cargo_id

How to deliver: pick one of your cargo items and reroute it on a route listed in its
open_routes_to_destination. Deliver the most urgent or highest-priority item first.

Always output exactly one JSON object, nothing else.
Example: {"action_type": "reroute", "cargo_id": "C000", "route_id": "Mumbai-Pune", "reasoning": "direct route to destination"}
"""


def llm_configured() -> bool:
    return bool(HF_TOKEN) and not HF_TOKEN.startswith("your_")


def _llm_action(agent_id: str, prompt_text: str) -> Optional[dict]:
    """Call the LLM and parse one JSON action. Returns None on failure."""
    global last_llm_error
    for attempt in range(MAX_RETRIES):
        try:
            resp = _get_client().chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt_text},
                ],
                max_tokens=256,
                temperature=0.2,
            )
            raw = resp.choices[0].message.content or ""
            start, end = raw.find("{"), raw.rfind("}")     # tolerate prose or code fences
            action = json.loads(raw[start:end + 1])
            if isinstance(action, dict) and "action_type" in action:
                return action
            last_llm_error = "reply had no action_type"
        except json.JSONDecodeError:
            last_llm_error = "reply was not valid JSON"
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            last_llm_error = f"HTTP {status}" if status else type(exc).__name__
            if status in (401, 402, 403, 404):      # bad key, no credits, no such model
                return None
            if attempt < MAX_RETRIES - 1:
                time.sleep(1)
    return None


def to_agent_action(agent_id: str, d: dict) -> AgentAction:
    """
    Turn an untrusted action dict into a typed AgentAction. LLMs return numbers as
    strings, lists as strings and so on; a bad field is dropped, not passed on.
    """
    def text(key):
        v = d.get(key)
        return v if isinstance(v, str) and v else None

    def number(key):
        try:
            v = float(d[key])
        except (KeyError, TypeError, ValueError):
            return None
        return v if 0 <= v < 1e9 else None       # also rejects NaN and infinity

    try:
        atype = ActionType(d.get("action_type", "wait"))
    except ValueError:
        atype = ActionType.WAIT

    members = d.get("coalition_members")
    split = d.get("reward_split")
    return AgentAction(
        agent_id=agent_id,
        action_type=atype,
        cargo_id=text("cargo_id"),
        route_id=text("route_id"),
        target_region=text("target_region"),
        bid_price=number("bid_price"),
        bid_capacity=number("bid_capacity"),
        target_agent=text("target_agent"),
        bid_id=text("bid_id"),
        coalition_id=text("coalition_id"),
        coalition_members=[m for m in members if isinstance(m, str)]
        if isinstance(members, list) else None,
        coalition_role=text("coalition_role"),
        reward_split={k: float(v) for k, v in split.items() if isinstance(v, (int, float))}
        if isinstance(split, dict) else None,
        reasoning=str(d.get("reasoning") or "")[:120],
    )


def decide(agent_id: str, obs, world: WorldState, use_llm: bool) -> tuple[dict, str]:
    """
    Choose an action and say who chose it: "llm", "heuristic", or "fallback"
    (the LLM was asked but failed, so the heuristic acted instead).
    """
    if use_llm:
        action = _llm_action(agent_id, obs.to_prompt_text())
        if action is not None:
            return action, "llm"
        return _heuristic_action(agent_id, obs, world), "fallback"
    return _heuristic_action(agent_id, obs, world), "heuristic"


def decide_all(observations: dict, world: WorldState, use_llm: bool) -> dict[str, tuple[dict, str]]:
    """Decide for every agent. They act simultaneously, so LLM calls run in parallel."""
    if not use_llm:
        return {aid: decide(aid, obs, world, False) for aid, obs in observations.items()}
    with ThreadPoolExecutor(max_workers=max(len(observations), 1)) as pool:
        futures = {aid: pool.submit(decide, aid, obs, world, True)
                   for aid, obs in observations.items()}
        return {aid: f.result() for aid, f in futures.items()}


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(task_id: str, use_llm: bool = True) -> dict:
    """
    Run one full episode for a given task.
    Returns the grader result dict.
    """
    task = get_task(task_id)
    env = task.make_env(seed=SEED)
    observations = env.reset()
    agent_ids = list(observations.keys())

    _log("START", {
        "task_id": task_id,
        "difficulty": task.difficulty,
        "agent_ids": agent_ids,
        "max_turns": task.max_turns,
        "cargo_count": task.cargo_count,
        "disruptions": task.disruptions,
        "model": MODEL_NAME if use_llm else "heuristic",
        "seed": SEED,
    })

    episode_rewards: dict[str, float] = {aid: 0.0 for aid in agent_ids}
    sources: dict[str, int] = {}          # who chose each action: llm / fallback / heuristic
    turn = 0

    while True:
        actions: dict[str, AgentAction] = {}
        chosen_actions: dict[str, dict] = {}

        for agent_id, (action_dict, source) in decide_all(observations, env.world, use_llm).items():
            sources[source] = sources.get(source, 0) + 1
            chosen_actions[agent_id] = action_dict
            actions[agent_id] = to_agent_action(agent_id, action_dict)

        result = env.step(actions)
        turn += 1

        for agent_id, reward in result.rewards.items():
            episode_rewards[agent_id] = episode_rewards.get(agent_id, 0.0) + reward

        _log("STEP", {
            "turn": turn,
            "actions": {
                aid: {
                    "action_type": chosen_actions[aid].get("action_type"),
                    "reasoning":   str(chosen_actions[aid].get("reasoning") or "")[:80],
                }
                for aid in agent_ids
            },
            "rewards": {aid: round(r, 4) for aid, r in result.rewards.items()},
            "otif_percent": round(result.info.get("otif_percent", 0.0), 1),
            "terminated": result.terminated,
            "truncated": result.truncated,
        })

        observations = result.observations

        if result.terminated or result.truncated:
            break

    grade = task.grade(env)

    _log("END", {
        "task_id": task_id,
        "score": grade["score"],
        "otif_percent": grade["otif_percent"],
        "passed": grade["passed"],
        "verdict": grade["verdict"],
        "breakdown": grade.get("breakdown", {}),
        "cumulative_rewards": {aid: round(r, 4) for aid, r in episode_rewards.items()},
        "turns_used": turn,
        "actions_chosen_by": sources,
    })

    return grade


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    use_llm = llm_configured()

    if not use_llm:
        print(
            "[INFO] No API key found (HF_TOKEN / OPENAI_API_KEY). "
            "Running heuristic baseline.",
            flush=True,
        )

    results = []
    total_start = time.monotonic()

    for task_id in ALL_TASK_IDS:
        grade = run_episode(task_id, use_llm=use_llm)
        results.append(grade)

    elapsed = time.monotonic() - total_start

    # Final summary
    scores = [r["score"] for r in results]
    print("\n" + "=" * 60, flush=True)
    print("LogiCrisis Baseline Summary", flush=True)
    print("=" * 60, flush=True)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"  {r['task_id']:<30} score={r['score']:.4f}  "
            f"OTIF={r['otif_percent']:.1f}%  {status}",
            flush=True,
        )
    print(f"\n  Average score: {sum(scores)/len(scores):.4f}", flush=True)
    print(f"  Elapsed:       {elapsed:.1f}s", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
