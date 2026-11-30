"""
Runs a real episode and yields one JSON-ready event per turn for demo/ui.html.

Every number the UI shows in live mode comes from here, i.e. from the environment
and the task grader. Each run builds its own environment, so visitors to a shared
deployment cannot disturb each other.
"""
from __future__ import annotations

import os
import threading
from datetime import date
from typing import Iterator

import inference
from environment.tasks import get_task

# A public Space spends the owner's credits on every LLM call, so cap them per day.
LLM_DAILY_CALL_CAP = int(os.environ.get("LLM_DAILY_CALL_CAP") or 300)

_budget_lock = threading.Lock()
_budget = {"day": None, "used": 0}


def llm_calls_left() -> int:
    with _budget_lock:
        if _budget["day"] != date.today():
            _budget.update(day=date.today(), used=0)
        return max(0, LLM_DAILY_CALL_CAP - _budget["used"])


def _reserve_llm_calls(n: int) -> bool:
    llm_calls_left()                       # rolls the counter over at midnight
    with _budget_lock:
        if _budget["used"] + n > LLM_DAILY_CALL_CAP:
            return False
        _budget["used"] += n
        return True


_REWARD_KEYS = {"R1": "R1_delivery", "R2": "R2_coalition", "R3": "R3_negotiation",
                "R4": "R4_cold_chain", "R5": "R5_efficiency", "R6": "R6_anti_cheat",
                "R7": "R7_carbon"}


def _on_time(cargo) -> bool:
    return cargo.delivered and not cargo.spoiled and 0 <= cargo.delivered_turn <= cargo.deadline


def _line(route) -> str:
    """The map draws each road and sea lane once; A-B and B-A are the same line."""
    return "|".join(sorted((route.from_node, route.to_node)))


def _blocked(world, mode: str) -> list[str]:
    return sorted({_line(r) for r in world.routes.values() if r.blocked and r.mode == mode})


def _cargo_status(cargo, turn: int) -> str:
    if cargo.delivered:
        return "DELIVERED" if _on_time(cargo) else "LATE"
    if cargo.spoiled or turn > cargo.deadline:
        return "BLOCKED"
    return "pending"


def _snapshot(world) -> dict:
    cargo = list(world.cargo_queue.values())
    coalitions = [c for c in world.coalitions.values() if not c.dissolved]
    return {
        "turn": world.turn,
        "otif": round(100 * sum(map(_on_time, cargo)) / max(len(cargo), 1), 1),
        "deliveries": sum(c.delivered for c in cargo),
        "total": len(cargo),
        "blocked": _blocked(world, "road"),
        "sea_blocked": _blocked(world, "sea"),
        "disruptions": world.get_disrupted_nodes(),
        "cargo": [{"id": c.cargo_id, "status": _cargo_status(c, world.turn), "spoiled": c.spoiled}
                  for c in cargo],
        "cold": [sum(c.temp_sensitive and not c.spoiled for c in cargo),
                 sum(c.temp_sensitive for c in cargo)],
        "cheats": sum(ev["type"] == "cheat_detected" for ev in world.audit_log),
        "coalitions": len(coalitions),
        "coalition_agents": [a for a, s in world.agent_states.items() if s.coalition_id],
    }


def _turn_logs(world, events: list[dict], sources: dict, shipped: set[str]) -> list[dict]:
    logs = []
    for ev in events:
        agent, kind = ev.get("agent_id", ""), ev["type"]
        if kind == "delivered":
            c = world.cargo_queue[ev["cargo_id"]]
            when = "on time" if _on_time(c) else "LATE"
            by_sea = c.cargo_id in shipped
            logs.append({"icon": "🚢" if by_sea else "✅",
                         "text": f"{agent} {'shipped' if by_sea else 'delivered'} {c.cargo_id} to "
                                 f"{c.destination}{' by sea' if by_sea else ''} "
                                 f"({c.weight_tons:.0f} t, {when})"})
        elif kind == "coalition_proposed":
            logs.append({"icon": "🤝", "text": f"{agent} proposed coalition {ev['coalition_id']}"})
        elif kind == "cold_storage_deployed":
            logs.append({"icon": "❄️", "text": f"{agent} deployed cold storage for {ev['cargo_id']}"})
        elif kind == "route_recovered":
            r = world.routes[ev["route_id"]]
            name = f"Sea lane {r.from_node}-{r.to_node}" if r.mode == "sea" else r.route_id
            logs.append({"icon": "⚓" if r.mode == "sea" else "🔄", "text": f"{name} reopened"
                                               + (" early" if ev.get("early") else "")})
        elif kind == "bid":
            logs.append({"icon": "💰", "text": f"{agent} posted bid {ev['bid_id']}"})
        elif kind == "bid_accepted":
            logs.append({"icon": "💰", "text": f"{agent} accepted bid {ev['bid_id']}"})
        elif kind == "invalid_route":
            logs.append({"icon": "🔴", "text": f"{agent} tried blocked route {ev['route_id']}"})
        elif kind == "cheat_detected":
            logs.append({"icon": "🚨", "text": f"Anti-cheat: {agent} — {ev['reason']}"})
    failed = [a for a, s in sources.items() if s == "fallback"]
    if failed:
        logs.append({"icon": "⚠️", "text": f"LLM call failed for {', '.join(failed)} "
                                           f"({inference.last_llm_error}) — heuristic acted instead"})
    return logs


def run_episode_stream(task_id: str, policy: str = "heuristic", seed: int = 42,
                       live: bool = False, sea: bool = False) -> Iterator[dict]:
    """Yield a start event, one frame per turn, then the grader's verdict."""
    task = get_task(task_id)
    env = task.make_env(seed=seed)
    env.live_data = live
    env.world.sea_routes = sea
    observations = env.reset()
    world = env.world
    use_llm = policy == "llm"
    totals: dict[str, int] = {}

    start_logs = [{"icon": "🟢", "text": f"{task.name}: {len(observations)} agents, "
                                         f"{len(world.cargo_queue)} cargo items, seed {seed}"}]
    start_logs += [{"icon": "⚠️", "text": f"{d.disruption_type.value.replace('_', ' ')} "
                                          f"(severity {d.severity}): {', '.join(d.affected_nodes)}"}
                   for d in world.disruptions]
    if sea:
        shut = _blocked(world, "sea")
        start_logs.append({"icon": "⚓", "text": "Sea lanes closed by a port strike: " +
                           ", ".join(s.replace("|", "-") for s in shut) if shut else "All sea lanes open"})
    yield {
        "type": "start", "sea": sea, "task_id": task_id, "task_name": task.name, "seed": seed,
        "difficulty": task.difficulty, "max_turns": world.max_turns, "policy": policy,
        "model": inference.MODEL_NAME if use_llm else None, "live": live,
        "agents": list(observations), **_snapshot(world),
        "score": 0.0, "memory": {},
        "agent_info": {a: {"region": s.region, "capacity": round(s.capacity_tons)}
                       for a, s in world.agent_states.items()},
        "cargo_info": [{"id": c.cargo_id, "type": c.cargo_type.value, "from": c.origin,
                        "to": c.destination, "tons": round(c.weight_tons, 1),
                        "deadline": c.deadline, "owner": c.owner_agent}
                       for c in world.cargo_queue.values()],
        "disruption_info": [{"type": d.disruption_type.value, "severity": d.severity,
                             "nodes": list(d.affected_nodes)} for d in world.disruptions],
        "logs": start_logs, "actions": {}, "rewards": {}, "journeys": [],
        "title": f"{task.name} — {len(world.disruptions)} disruption(s)",
    }

    while True:
        if use_llm and not _reserve_llm_calls(len(observations)):
            use_llm = False
            yield {"type": "notice", "text": "Daily LLM call cap reached — "
                                             "heuristic finishes this episode."}

        decisions = inference.decide_all(observations, world, use_llm)
        sources = {a: s for a, (_, s) in decisions.items()}
        for s in sources.values():
            totals[s] = totals.get(s, 0) + 1
        actions = {a: inference.to_agent_action(a, d) for a, (d, _) in decisions.items()}

        seen = len(world.audit_log)
        result = env.step(actions)
        observations = result.observations
        events = world.audit_log[seen:]
        delivered = {ev["cargo_id"] for ev in events if ev["type"] == "delivered"}

        journeys = []
        for a, act in actions.items():
            if act.cargo_id in delivered and act.route_id in world.routes:
                r, c = world.routes[act.route_id], world.cargo_queue[act.cargo_id]
                if c.owner_agent == a:
                    journeys.append({"agent": a, "from": r.from_node, "to": r.to_node,
                                     "line": _line(r), "mode": r.mode, "km": r.distance_km,
                                     "tons": round(c.weight_tons, 1),
                                     "turns_left": c.deadline - c.delivered_turn,
                                     "cargo": c.cargo_id, "label": f"{c.cargo_id} ({a})"})

        n = max(len(result.reward_breakdown), 1)
        snap = _snapshot(world)
        yield {
            "type": "frame", **snap,
            "score": task.grade(env)["score"],      # what the grader would give if it ended now
            "memory": {a: list(m[-4:]) for a, m in env.agent_memory.items()},
            "title": f"Turn {world.turn}/{world.max_turns} — "
                     f"{snap['deliveries']}/{snap['total']} delivered",
            "actions": {a: {"action": act.action_type.value.upper(),
                            "r": result.rewards.get(a, 0.0),
                            "reasoning": act.reasoning or "—", "source": sources[a]}
                        for a, act in actions.items()},
            # mean over agents, this turn only
            "rewards": {k: round(sum(rb[v] for rb in result.reward_breakdown.values()) / n, 2)
                        for k, v in _REWARD_KEYS.items()},
            "logs": _turn_logs(world, events, sources,
                               {j["cargo"] for j in journeys if j["mode"] == "sea"}),
            "journeys": journeys,
        }
        if result.terminated or result.truncated:
            break

    grade = task.grade(env)
    yield {"type": "end", "score": grade["score"], "passed": grade["passed"],
           "otif": grade["otif_percent"], "breakdown": grade.get("breakdown", {}),
           "turns": world.turn, "actions_chosen_by": totals}
