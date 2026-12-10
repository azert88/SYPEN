"""The customer's space: `GET /v1/me`, and /v1/customer/* for a key bound to ONE house (EM_CLIENT_KEYS).

The house comes from the key, never from the request: a `house` query naming any other house is a 403, and a message
that is not about the caller's house does not exist for them. Every figure is computed from the caller's own readings
(the measurement store, the same series the platform draws); every threshold and every sentence is in
configs/platform.yaml. Nothing here decides anything about the grid: a reply and a request are only recorded, in the
store and in the hash-chained audit (their lengths, never their text or any reading).
"""
from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

import energymind_contracts as c

from .cases import incident_rows
from .scorecard import decisions_of
from .series import house_series

FINISHED = ("closed", "failed", "superseded", "rejected_input")


class ReplyIn(BaseModel):
    agree: bool
    comment: str = Field(default="", max_length=5000)


class ConsentIn(BaseModel):
    granted: bool


class EquipmentIn(BaseModel):
    kind: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=80)
    power_w: float = Field(gt=0, le=50000)
    hours_per_day: float = Field(ge=0, le=24)


# cases written before 2026-12-10 carry this note after the detector's verdict; it is no longer said
_OLD_NOTE = re.compile(r" \((copied, never recomputed|copiée, jamais recalculée|منسوخة، ولا يُعاد حسابها أبدًا)\)")

def plain_words(row: dict, plain: dict) -> dict:
    """The plain words of a case: by the cause the agent supports; a finished case with none is said to be finished
    (never 'still checking')."""
    kinds = (row.get("causes") or {}).get("supported", [])
    kind = kinds[0] if kinds else None
    found = plain["by_kind"].get(kind) or plain["by_family"].get(c.HYPOTHESIS_FAMILY.get(kind or ""))
    if found:
        return found
    return plain["closed_unresolved"] if row.get("state") in FINISHED else plain["undecided"]


_HOME = re.compile(r"\bhouse[_ ]?\d+\b", re.IGNORECASE)


def mask_homes(text: str, own: str, nodes: list[str]) -> str:
    """A customer never reads another home's name: every other node of the case, and anything shaped like a house
    id, becomes 'a neighbouring home'."""
    other = "a neighbouring home"
    for n in sorted({x for x in nodes if x and x != own}, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(n)}\b", other, text)
    return _HOME.sub(lambda m: m.group(0) if m.group(0).lower() == own.lower() else other, text)


def weekly_report(ser: dict, items: list[dict], ccfg: dict) -> dict:
    """Two weeks of one house's own readings: this week by day and by hour of day, last week's total, and the share
    of the week each declared device would explain (an estimate from what the customer declared, said so)."""
    t, p = ser["t"], ser["main_kw"] or []
    cad = ser["cadence_s"]
    if cad is None and len(t) > 1:
        cad = (datetime.fromisoformat(t[1]) - datetime.fromisoformat(t[0])).total_seconds()
    dt_h = cad / ccfg["seconds_per_hour"] if cad else None
    pts = [(datetime.fromisoformat(ts), max(x, 0.0)) for ts, x in zip(t, p) if x is not None]
    if not pts or not dt_h:
        return {"days": [], "this_week_kwh": None, "last_week_kwh": None, "by_hour_kw": [], "devices": [],
                "other_kwh": None, "missing": ser["missing"].get("main") or "no power reading"}
    end = pts[-1][0] + timedelta(seconds=cad)
    start = end - timedelta(days=7)
    week = [(ts, x) for ts, x in pts if ts >= start]
    before = [x for ts, x in pts if start - timedelta(days=7) <= ts < start]
    days = []
    for i in range(7):
        d0 = start + timedelta(days=i)
        xs = [x for ts, x in week if d0 <= ts < d0 + timedelta(days=1)]
        days.append({"date": d0.date().isoformat(), "kwh": round(sum(xs) * dt_h, 2) if xs else None})
    total = round(sum(x for _, x in week) * dt_h, 2)
    by_hour = []
    for h in range(24):
        xs = [x for ts, x in week if ts.hour == h]
        by_hour.append(round(sum(xs) / len(xs), 3) if xs else None)
    devices = [{"item_id": e["item_id"], "name": e["name"], "kind": e["kind"], "estimated": True,
                "kwh": round(e["power_w"] * e["hours_per_day"] * 7 / 1000, 2)} for e in items]
    for d in devices:
        d["share"] = round(d["kwh"] / total, 3) if total else None
    declared = sum(d["kwh"] for d in devices)
    return {"days": days, "this_week_kwh": total,
            "last_week_kwh": round(sum(before) * dt_h, 2) if before else None,
            "by_hour_kw": by_hour, "devices": devices, "other_kwh": round(max(0.0, total - declared), 2),
            "declared_exceeds_measured": declared > total, "missing": None}


class ReplyText(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class RequestIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    subject: str = Field(default="", max_length=5000)


def solar_value(ser: dict, out: dict, dt_h: float | None, ccfg: dict) -> dict | None:
    """What the panels (and the battery) gave the home over the window, from its own meter: main_kw is the net import
    (below zero the home exports), pv_kw what the panels made. Solar used at home = made - exported. The saving prices
    that energy at the tariff assumption (configs/platform.yaml), never the official tranche price."""
    pv = [x for x in (ser["pv_kw"] or []) if x is not None]
    if not pv or not dt_h or out["kwh_24h"] is None:
        return None
    made, exp, grid = sum(pv) * dt_h, out["export_kwh_24h"] or 0.0, out["kwh_24h"]
    used = max(0.0, made - exp)
    home = grid + used
    soc = [x for x in (ser["battery_soc"] or []) if x is not None]
    return {"pv_kwh": round(made, 2), "export_kwh": round(exp, 2), "self_used_kwh": round(used, 2), "grid_kwh": round(grid, 2),
            "home_use_kwh": round(home, 2), "self_sufficiency": round(used / home, 3) if home else None,
            "saved_tnd": round(used * ccfg["tariff_tnd_per_kwh"], 2), "tariff_tnd_per_kwh": ccfg["tariff_tnd_per_kwh"],
            "battery": {"soc_now": soc[-1], "soc_min": min(soc), "soc_max": max(soc)} if soc else None}


def home_metrics(ser: dict, ccfg: dict) -> dict:
    """The home page's figures from one house's own series (a dict as house_series returns it)."""
    t, p, v = ser["t"], ser["main_kw"], ser["voltage_v"]
    pct = ccfg["percent"]
    cad = ser["cadence_s"]
    if cad is None and len(t) > 1:
        cad = (datetime.fromisoformat(t[1]) - datetime.fromisoformat(t[0])).total_seconds()
    dt_h = cad / ccfg["seconds_per_hour"] if cad else None
    pts = [(ts, x) for ts, x in zip(t, p or []) if x is not None]
    use = [(ts, max(x, 0.0)) for ts, x in pts]                      # net import; below zero the home exports
    total = sum(x for _, x in use) * dt_h if dt_h and use else None
    h0, h1 = ccfg["evening_hours"]
    evening = sum(x for ts, x in use if h0 <= datetime.fromisoformat(ts).hour < h1) * dt_h if dt_h and use else None
    peak = max(pts, key=lambda a: a[1]) if pts else None
    now = pts[-1] if pts else None
    out = {"now": {"kw": now[1], "at": now[0]} if now else None,
           "kwh_24h": None if total is None else round(total, 2),
           "export_kwh_24h": round(sum(max(-x, 0.0) for _, x in pts) * dt_h, 2) if dt_h and pts else None,
           "highest_draw": {"kw": peak[1], "at": peak[0]} if peak else None,
           "evening_peak": {"share": round(evening / total, 3) if total else None, "from_h": h0, "to_h": h1}}
    vs = [(ts, x) for ts, x in zip(t, v or []) if x is not None]
    lo, hi = ser["band"]
    out["supply_voltage"] = ({"now_v": vs[-1][1], "min_v": min(x for _, x in vs), "max_v": max(x for _, x in vs),
                              "band": ser["band"], "within_band": lo <= vs[-1][1] <= hi,
                              "outside_share": round(sum(1 for _, x in vs if not lo <= x <= hi) / len(vs), 3)}
                             if vs else None)
    out["equipment"] = {"has_pv": ser["pv_kw"] is not None, "has_battery": ser["battery_soc"] is not None}
    out["solar"] = solar_value(ser, out, dt_h, ccfg)
    advice, acfg, hours = [], ccfg["advice"], ccfg["home_hours"]
    share = out["evening_peak"]["share"]
    if share is not None and share > acfg["evening_share_high"]:
        advice.append({"kind": "load_shift", "numbers": {"evening_share": share, "from_h": h0, "to_h": h1},
                       "text": acfg["text"]["load_shift"].format(share_pct=round(share * pct), hours=hours, from_h=h0,
                                                                  to_h=h1)})
    pv = [x for x in (ser["pv_kw"] or []) if x is not None]
    if pv and dt_h and sum(pv) > 0:
        pv_kwh, exp = sum(pv) * dt_h, out["export_kwh_24h"] or 0.0
        used = max(0.0, 1 - exp / pv_kwh)
        if used < acfg["pv_self_use_low"]:
            advice.append({"kind": "pv_self_use", "numbers": {"pv_kwh": round(pv_kwh, 2), "export_kwh": exp,
                                                               "used_share": round(used, 3)},
                           "text": acfg["text"]["pv_self_use"].format(pv_kwh=round(pv_kwh, 1), hours=hours,
                                                                       export_kwh=round(exp, 1),
                                                                       used_pct=round(used * pct))})
    soc = [x for x in (ser["battery_soc"] or []) if x is not None]
    if soc and max(soc) - min(soc) < acfg["battery_swing_low"]:
        swing = max(soc) - min(soc)
        advice.append({"kind": "battery", "numbers": {"swing": round(swing, 3)},
                       "text": acfg["text"]["battery"].format(swing_pct=round(swing * pct), hours=hours)})
    out["advice"] = advice
    return out


def build_router(engine, store, audit, settings, ports, scope, clock, identity, pcfg: dict) -> APIRouter:
    r = APIRouter()
    ccfg, roles = pcfg["customer"], pcfg["roles"]
    plain = ccfg["plain"]

    def mine(x_api_key: str | None = Header(default=None), house: str | None = Query(default=None)) -> str:
        role, bound = identity(x_api_key)
        if role != "customer":
            raise HTTPException(403, f"role '{role}' is not a customer key: it is not bound to a house")
        if house is not None and house != bound:
            raise HTTPException(403, "a customer key reads its own house only")
        return bound

    @r.get("/v1/me")
    def me(x_api_key: str | None = Header(default=None)):
        role, house = identity(x_api_key)
        return {"role": "client" if role == "customer" else role, "house": house,
                "display": roles["customer_display"].format(house=house) if house else roles["display"].get(role, role)}

    # ---------------- my home ----------------
    @r.get("/v1/customer/series")
    def my_series(hours: int | None = None, house: str = Depends(mine)):
        return house_series(ports, scope, settings, clock, pcfg, house, hours)

    @r.get("/v1/customer/home")
    def home(house: str = Depends(mine)):
        ser = house_series(ports, scope, settings, clock, pcfg, house, ccfg["home_hours"])
        return {"house": house, **home_metrics(ser, ccfg), "window": ser["window"], "missing": ser["missing"]}

    # ---------------- messages: the cases about my house, in plain words ----------------
    def words(row: dict) -> dict:
        return plain_words(row, plain)

    def message(row: dict, reply: dict | None) -> dict:
        w = words(row)
        return {"id": row["investigation_id"], "incident_id": row["incident_id"], "at": row["start"] or row["updated_at"],
                "audience": row["audience"], "status": "closed" if row["state"] in FINISHED else "open",
                "title": w["title"], "what_happened": w["what_happened"],
                "kind": row["result"], "reply": reply}

    def my_rows(house: str) -> list[dict]:
        return [x for x in incident_rows(engine, store, pcfg) if house == x["node"] or house in (x["nodes"] or [])]

    def alerts(house: str) -> list[dict]:
        """One alert per incident: its newest version (a re-examination supersedes the earlier ones)."""
        rows, best = my_rows(house), {}
        for x in rows:
            b = best.get(x["incident_id"])
            if b is None or ((b["state"] == "superseded", str(b["updated_at"])) > (x["state"] == "superseded", str(x["updated_at"]))):
                best[x["incident_id"]] = x
        return [x for x in rows if best[x["incident_id"]] is x]

    def reply_of(incident_id: str, house: str) -> dict | None:
        got = store.customer_replies(incident_id, house)
        return got[-1] if got else None

    @r.get("/v1/customer/messages")
    def messages(house: str = Depends(mine)):
        rows = alerts(house)[:ccfg["messages_max"]]
        return {"house": house, "messages": [message(x, reply_of(x["incident_id"], house)) for x in rows]}

    def mine_by_id(message_id: str, house: str) -> dict:
        row = next((x for x in my_rows(house) if x["investigation_id"] == message_id), None)
        if row is None:
            raise HTTPException(404, f"no message {message_id}")
        return row

    @r.get("/v1/customer/messages/{message_id}")
    def message_detail(message_id: str, house: str = Depends(mine)):
        row = mine_by_id(message_id, house)
        st = engine.snapshot(message_id) or {}
        res = engine.resource(message_id)
        executed = set((st.get("executed") or {}).keys())
        who = "person" if row["pending"] else "ai" if executed else "none"
        approved = decisions_of(audit.read())["approved"]           # what a person approved is never told as the AI's own
        done = [(a.action_hash in approved, str(getattr(a.action, "value", a.action)).replace("_", " ")) for a in
                (res.proposal.proposed_actions if res.proposal else []) if a.action_hash in executed]
        p = res.proposal
        hyps = list(p.hypotheses) if p else []
        kinds = lambda status: list(dict.fromkeys(str(getattr(h.kind, "value", h.kind)) for h in hyps if h.status == status))  # noqa: E731
        return {**message(row, reply_of(row["incident_id"], house)), "what_to_do": words(row)["what_to_do"],
                "confidence": row["confidence"], "who_decides": ccfg["who_decides"][who], "decided_by": who,
                "ai_did": [x for person, x in done if not person], "person_did": [x for person, x in done if person], "state": row["state"],
                "diagnosis": {"supported": kinds("supported"), "open": kinds("open"), "ruled_out": kinds("eliminated")},
                "explanation": mask_homes(_OLD_NOTE.sub("", p.explanation.text), house, row["nodes"] or []) if p else None,
                "detected": {"label": row["label"], "suspect": (row.get("model_check") or {}).get("suspect")},
                "checks_used": row["checks_used"], "with_neighbours": len(set(row["nodes"] or []) - {house})}

    @r.post("/v1/customer/messages/{message_id}/reply")
    def reply(message_id: str, body: ReplyIn, house: str = Depends(mine)):
        row = mine_by_id(message_id, house)
        if len(body.comment) > ccfg["comment_max"]:
            raise HTTPException(422, f"the comment is at most {ccfg['comment_max']} characters")
        store.customer_reply_set(row["incident_id"], house, body.agree, body.comment.strip(), clock.now().isoformat())
        audit.append({"type": "customer_reply", "incident_id": row["incident_id"], "house": house,
                      "agree": body.agree, "comment_chars": len(body.comment)})
        return reply_of(row["incident_id"], house)

    # ---------------- consent: may STEG look at my consumption? ----------------
    @r.get("/v1/customer/consent")
    def my_consent(house: str = Depends(mine)):
        return store.consent(house)

    @r.post("/v1/customer/consent")
    def set_consent(body: ConsentIn, house: str = Depends(mine)):
        store.consent_set(house, body.granted, clock.now().isoformat())
        audit.append({"type": "customer_consent", "house": house, "granted": body.granted})
        return store.consent(house)

    # ---------------- my equipment: what I declare, for my own estimates ----------------
    @r.get("/v1/customer/equipment")
    def my_equipment(house: str = Depends(mine)):
        return {"house": house, "items": store.equipment(house), "kinds": ccfg["equipment_kinds"]}

    @r.post("/v1/customer/equipment", status_code=201)
    def add_equipment(body: EquipmentIn, house: str = Depends(mine)):
        if body.kind not in ccfg["equipment_kinds"]:
            raise HTTPException(422, f"unknown kind '{body.kind}': one of {', '.join(ccfg['equipment_kinds'])}")
        if len(store.equipment(house)) >= ccfg["equipment_max"]:
            raise HTTPException(422, f"at most {ccfg['equipment_max']} devices per home")
        item = {"item_id": f"EQ-{secrets.token_hex(4)}", "house": house, "kind": body.kind, "name": body.name.strip(),
                "power_w": body.power_w, "hours_per_day": body.hours_per_day, "created_at": clock.now().isoformat()}
        store.equipment_add(item)
        audit.append({"type": "equipment_added", "house": house, "item_id": item["item_id"], "kind": body.kind})
        return item

    @r.delete("/v1/customer/equipment/{item_id}", status_code=204)
    def remove_equipment(item_id: str, house: str = Depends(mine)):
        if not store.equipment_remove(house, item_id):
            raise HTTPException(404, f"no device {item_id} in your home")
        audit.append({"type": "equipment_removed", "house": house, "item_id": item_id})

    # ---------------- my weekly report ----------------
    @r.get("/v1/customer/report")
    def report(house: str = Depends(mine)):
        ser = house_series(ports, scope, settings, clock, pcfg, house, 14 * 24)
        week_ago = clock.now() - timedelta(days=7)
        cases = [{"id": x["investigation_id"], "title": words(x)["title"], "at": x["start"] or x["updated_at"]}
                 for x in alerts(house)
                 if datetime.fromisoformat(str(x["start"] or x["updated_at"]).replace("Z", "+00:00")) >= week_ago]
        return {"house": house, **weekly_report(ser, store.equipment(house), ccfg), "cases": cases,
                "window": ser["window"]}

    # ---------------- requests to STEG ----------------
    @r.get("/v1/customer/requests")
    def my_requests(house: str = Depends(mine)):
        return {"house": house, "requests": store.threads(house, for_client=True)}

    @r.post("/v1/customer/requests", status_code=201)
    def new_request(body: RequestIn, house: str = Depends(mine)):
        if len(body.text) > ccfg["request_text_max"] or len(body.subject) > ccfg["request_subject_max"]:
            raise HTTPException(422, f"a request is at most {ccfg['request_text_max']} characters and its subject "
                                     f"{ccfg['request_subject_max']}")
        if not body.text.strip():
            raise HTTPException(422, "the request is empty")
        rid = store.request_open(house, body.subject.strip(), body.text.strip(), "client", clock.now().isoformat())
        audit.append({"type": "customer_request", "request_id": rid, "house": house, "text_chars": len(body.text.strip())})
        return store.request_thread(rid)

    @r.post("/v1/customer/requests/{request_id}/messages")
    def follow_up(request_id: str, body: ReplyText, house: str = Depends(mine)):
        t = store.request_thread(request_id)
        if t is None or t["house"] != house or t["origin"] == "agent":
            raise HTTPException(404, f"no request {request_id}")
        if t["status"] == "closed":
            raise HTTPException(409, "STEG closed this request: write a new one")
        if not body.text.strip() or len(body.text) > ccfg["request_text_max"]:
            raise HTTPException(422, f"a message is 1 to {ccfg['request_text_max']} characters")
        store.request_message_add(request_id, "client", body.text.strip(), clock.now().isoformat())
        audit.append({"type": "customer_message", "request_id": request_id, "house": house, "text_chars": len(body.text)})
        return store.request_thread(request_id)

    return r
