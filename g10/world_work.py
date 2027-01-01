"""WorkBench 日历、任务的离线改编。业务请求、关系、工具适配器与终态检验均为本地实现。"""

from copy import deepcopy
from datetime import datetime, timedelta

REVISION = "49c7dfd00c03d384ec59ea57374f50b766aa5613"
EVENTS_SHA256 = "9f029b17eb05e6b837946b50f15b63e59c939a544ba293075d98ac301554d636"
TASKS_SHA256 = "ef4941767aa7ec5c85f481d90d9fc9aef9f7424d972701d2149e0ef55e56b07d"

# Source rows 51..242 (1-based, excluding headers), joined by position for the
# simulation only. Local time, minutes, due day, board and phase. No identities.
SEEDS = (
    ("09:00", 60, "2023-11-29", "Design", "Backlog"),
    ("12:00", 30, "2023-11-29", "Back end", "Completed"),
    ("09:00", 120, "2023-11-29", "Front end", "In Review"),
    ("11:00", 30, "2023-11-29", "Front end", "Backlog"),
    ("11:30", 30, "2023-11-29", "Back end", "Completed"),
    ("13:00", 120, "2023-11-29", "Design", "Backlog"),
    ("09:30", 120, "2023-11-29", "Back end", "Completed"),
    ("11:30", 120, "2023-11-30", "Front end", "Backlog"),
    ("13:30", 90, "2023-11-30", "Design", "Backlog"),
    ("15:00", 90, "2023-11-30", "Front end", "Backlog"),
    ("09:00", 90, "2023-11-30", "Design", "In Review"),
    ("15:00", 30, "2023-11-30", "Front end", "Backlog"),
    ("10:00", 30, "2023-11-30", "Back end", "In Review"),
    ("10:30", 30, "2023-11-30", "Back end", "Backlog"),
    ("14:00", 90, "2023-11-30", "Back end", "Backlog"),
    ("11:00", 60, "2023-11-30", "Front end", "Backlog"),
    ("12:00", 60, "2023-11-30", "Back end", "Backlog"),
    ("15:30", 90, "2023-11-30", "Back end", "In Progress"),
    ("11:00", 120, "2023-11-30", "Front end", "Backlog"),
    ("13:00", 90, "2023-11-30", "Design", "Completed"),
    ("10:00", 60, "2023-11-30", "Design", "Backlog"),
    ("12:30", 30, "2023-11-30", "Front end", "Backlog"),
    ("13:00", 60, "2023-11-30", "Front end", "Completed"),
    ("11:00", 30, "2023-12-01", "Back end", "In Review"),
    ("13:00", 60, "2023-12-01", "Back end", "Backlog"),
    ("14:00", 120, "2023-12-01", "Front end", "Backlog"),
    ("10:30", 60, "2023-12-01", "Design", "Backlog"),
    ("12:30", 30, "2023-12-01", "Design", "Backlog"),
    ("14:00", 90, "2023-12-01", "Back end", "Backlog"),
    ("09:30", 60, "2023-12-01", "Front end", "Backlog"),
    ("11:00", 120, "2023-12-01", "Front end", "Completed"),
    ("13:30", 60, "2023-12-01", "Front end", "Backlog"),
    ("15:30", 60, "2023-12-01", "Design", "Backlog"),
    ("10:00", 90, "2023-12-01", "Front end", "Backlog"),
    ("11:30", 60, "2023-12-01", "Front end", "Backlog"),
    ("12:30", 90, "2023-12-01", "Design", "Backlog"),
    ("14:00", 60, "2023-12-01", "Front end", "Backlog"),
    ("10:30", 120, "2023-12-01", "Back end", "In Review"),
    ("13:30", 90, "2023-12-01", "Back end", "In Review"),
    ("09:00", 90, "2023-12-01", "Back end", "In Review"),
    ("10:30", 120, "2023-12-01", "Back end", "Backlog"),
    ("12:30", 90, "2023-12-01", "Back end", "Backlog"),
    ("14:30", 30, "2023-12-02", "Design", "Backlog"),
    ("12:00", 90, "2023-12-02", "Design", "Backlog"),
    ("15:30", 60, "2023-12-02", "Front end", "In Review"),
    ("09:00", 120, "2023-12-02", "Front end", "Backlog"),
    ("11:00", 30, "2023-12-02", "Front end", "Backlog"),
    ("14:30", 90, "2023-12-02", "Back end", "Backlog"),
    ("09:30", 60, "2023-12-02", "Back end", "Backlog"),
    ("15:30", 90, "2023-12-02", "Front end", "Backlog"),
    ("12:00", 120, "2023-12-02", "Front end", "In Review"),
    ("15:00", 30, "2023-12-02", "Design", "In Review"),
    ("15:30", 30, "2023-12-02", "Design", "In Progress"),
    ("09:00", 120, "2023-12-02", "Front end", "In Review"),
    ("13:00", 30, "2023-12-02", "Front end", "Backlog"),
    ("13:30", 30, "2023-12-02", "Back end", "Backlog"),
    ("15:30", 120, "2023-12-03", "Design", "Backlog"),
    ("09:00", 60, "2023-12-03", "Design", "Completed"),
    ("11:00", 120, "2023-12-03", "Design", "Backlog"),
    ("14:30", 90, "2023-12-03", "Front end", "Backlog"),
    ("09:30", 90, "2023-12-03", "Front end", "In Review"),
    ("11:30", 60, "2023-12-03", "Design", "Backlog"),
    ("13:00", 60, "2023-12-03", "Front end", "Backlog"),
    ("14:30", 60, "2023-12-03", "Front end", "Backlog"),
    ("15:30", 30, "2023-12-03", "Design", "Backlog"),
    ("11:30", 30, "2023-12-03", "Back end", "Backlog"),
    ("12:30", 120, "2023-12-03", "Design", "Backlog"),
    ("14:30", 60, "2023-12-03", "Back end", "Backlog"),
    ("10:00", 90, "2023-12-03", "Back end", "Backlog"),
    ("12:00", 90, "2023-12-03", "Back end", "Backlog"),
    ("13:30", 60, "2023-12-03", "Front end", "Backlog"),
    ("15:00", 120, "2023-12-04", "Front end", "Backlog"),
    ("09:30", 120, "2023-12-04", "Design", "Backlog"),
    ("14:30", 60, "2023-12-04", "Front end", "Backlog"),
    ("15:30", 90, "2023-12-04", "Design", "Backlog"),
    ("09:30", 30, "2023-12-04", "Back end", "Backlog"),
    ("10:30", 60, "2023-12-04", "Back end", "Backlog"),
    ("13:30", 60, "2023-12-04", "Design", "Backlog"),
    ("10:00", 30, "2023-12-04", "Front end", "Backlog"),
    ("11:00", 30, "2023-12-04", "Back end", "Backlog"),
    ("13:00", 120, "2023-12-04", "Back end", "Backlog"),
    ("11:30", 90, "2023-12-04", "Front end", "Backlog"),
    ("14:00", 120, "2023-12-04", "Back end", "Backlog"),
    ("11:30", 30, "2023-12-04", "Design", "In Review"),
    ("13:00", 30, "2023-12-04", "Design", "Backlog"),
    ("09:30", 30, "2023-12-04", "Design", "Backlog"),
    ("10:30", 60, "2023-12-04", "Front end", "Backlog"),
    ("11:30", 90, "2023-12-04", "Front end", "In Review"),
    ("13:30", 30, "2023-12-04", "Design", "Backlog"),
    ("15:30", 90, "2023-12-04", "Front end", "Completed"),
    ("10:00", 90, "2023-12-04", "Back end", "Backlog"),
    ("12:30", 60, "2023-12-04", "Back end", "Backlog"),
    ("15:00", 90, "2023-12-04", "Front end", "Backlog"),
    ("09:00", 60, "2023-12-04", "Front end", "In Review"),
    ("13:30", 90, "2023-12-04", "Back end", "Backlog"),
    ("15:30", 90, "2023-12-05", "Back end", "Backlog"),
    ("09:00", 30, "2023-12-05", "Back end", "Backlog"),
    ("10:00", 90, "2023-12-05", "Back end", "In Review"),
    ("15:00", 90, "2023-12-05", "Design", "Backlog"),
    ("11:00", 60, "2023-12-05", "Design", "Backlog"),
    ("12:00", 60, "2023-12-05", "Back end", "Backlog"),
    ("13:00", 90, "2023-12-05", "Front end", "Completed"),
    ("15:00", 30, "2023-12-05", "Front end", "Backlog"),
    ("12:00", 60, "2023-12-05", "Back end", "Backlog"),
    ("14:30", 60, "2023-12-05", "Front end", "Completed"),
    ("10:00", 30, "2023-12-05", "Back end", "In Progress"),
    ("10:30", 30, "2023-12-05", "Design", "In Review"),
    ("11:30", 120, "2023-12-05", "Front end", "Backlog"),
    ("15:30", 90, "2023-12-05", "Front end", "In Review"),
    ("12:30", 120, "2023-12-05", "Design", "Backlog"),
    ("11:30", 60, "2023-12-05", "Back end", "Backlog"),
    ("13:00", 30, "2023-12-05", "Design", "Backlog"),
    ("15:00", 90, "2023-12-06", "Front end", "In Review"),
    ("10:00", 90, "2023-12-06", "Design", "In Review"),
    ("12:30", 30, "2023-12-06", "Design", "In Review"),
    ("14:00", 30, "2023-12-06", "Back end", "Backlog"),
    ("14:30", 30, "2023-12-06", "Design", "Backlog"),
    ("15:00", 30, "2023-12-06", "Back end", "In Progress"),
    ("09:00", 120, "2023-12-06", "Front end", "Completed"),
    ("12:00", 30, "2023-12-06", "Design", "Backlog"),
    ("12:30", 60, "2023-12-06", "Back end", "Backlog"),
    ("15:30", 60, "2023-12-06", "Back end", "Completed"),
    ("14:30", 120, "2023-12-06", "Design", "Backlog"),
    ("09:00", 60, "2023-12-06", "Back end", "Completed"),
    ("11:30", 30, "2023-12-07", "Back end", "Backlog"),
    ("12:00", 120, "2023-12-07", "Back end", "Backlog"),
    ("14:00", 30, "2023-12-07", "Back end", "In Review"),
    ("10:30", 30, "2023-12-07", "Back end", "Backlog"),
    ("13:00", 90, "2023-12-07", "Design", "Backlog"),
    ("14:30", 60, "2023-12-07", "Front end", "Backlog"),
    ("15:30", 120, "2023-12-07", "Front end", "Backlog"),
    ("10:00", 120, "2023-12-07", "Back end", "Backlog"),
    ("12:30", 90, "2023-12-07", "Front end", "Backlog"),
    ("10:00", 60, "2023-12-07", "Front end", "Backlog"),
    ("12:30", 60, "2023-12-07", "Front end", "Backlog"),
    ("13:30", 60, "2023-12-07", "Design", "Backlog"),
    ("14:30", 90, "2023-12-07", "Front end", "Backlog"),
    ("09:30", 60, "2023-12-07", "Design", "In Review"),
    ("11:30", 90, "2023-12-07", "Back end", "Backlog"),
    ("15:00", 120, "2023-12-07", "Design", "Backlog"),
    ("10:30", 120, "2023-12-07", "Design", "In Review"),
    ("13:00", 60, "2023-12-08", "Design", "Backlog"),
    ("15:00", 30, "2023-12-08", "Design", "Backlog"),
    ("11:00", 30, "2023-12-08", "Design", "Backlog"),
    ("12:00", 30, "2023-12-08", "Design", "Backlog"),
    ("12:30", 120, "2023-12-08", "Design", "Backlog"),
    ("14:30", 60, "2023-12-08", "Design", "In Review"),
    ("10:00", 90, "2023-12-08", "Back end", "Backlog"),
    ("11:30", 120, "2023-12-08", "Front end", "In Progress"),
    ("14:00", 30, "2023-12-08", "Front end", "Backlog"),
    ("14:30", 30, "2023-12-08", "Front end", "Backlog"),
    ("15:00", 60, "2023-12-08", "Front end", "Completed"),
    ("10:30", 30, "2023-12-08", "Back end", "Backlog"),
    ("11:00", 30, "2023-12-08", "Front end", "Backlog"),
    ("14:30", 120, "2023-12-08", "Front end", "Backlog"),
    ("09:00", 30, "2023-12-08", "Front end", "Completed"),
    ("12:00", 90, "2023-12-08", "Back end", "Backlog"),
    ("14:30", 90, "2023-12-08", "Back end", "In Progress"),
    ("10:00", 90, "2023-12-08", "Front end", "Backlog"),
    ("15:00", 30, "2023-12-08", "Front end", "Backlog"),
    ("15:30", 30, "2023-12-08", "Front end", "Backlog"),
    ("10:30", 120, "2023-12-09", "Back end", "In Progress"),
    ("12:30", 30, "2023-12-09", "Front end", "In Progress"),
    ("13:30", 90, "2023-12-09", "Back end", "In Progress"),
    ("15:30", 90, "2023-12-09", "Design", "Backlog"),
    ("09:30", 90, "2023-12-09", "Back end", "Backlog"),
    ("12:30", 90, "2023-12-09", "Design", "Backlog"),
    ("14:00", 30, "2023-12-09", "Back end", "In Review"),
    ("11:00", 90, "2023-12-09", "Front end", "Backlog"),
    ("13:30", 120, "2023-12-09", "Design", "Backlog"),
    ("11:00", 90, "2023-12-09", "Front end", "Backlog"),
    ("15:00", 60, "2023-12-09", "Front end", "Backlog"),
    ("09:30", 30, "2023-12-09", "Front end", "Backlog"),
    ("11:00", 120, "2023-12-09", "Front end", "Backlog"),
    ("13:30", 30, "2023-12-09", "Design", "Completed"),
    ("15:30", 30, "2023-12-09", "Design", "In Progress"),
    ("10:00", 90, "2023-12-09", "Front end", "Backlog"),
    ("13:00", 120, "2023-12-10", "Front end", "In Review"),
    ("15:00", 30, "2023-12-10", "Design", "Backlog"),
    ("12:00", 120, "2023-12-10", "Design", "In Review"),
    ("14:00", 120, "2023-12-10", "Front end", "Backlog"),
    ("13:30", 120, "2023-12-10", "Back end", "Backlog"),
    ("12:30", 120, "2023-12-10", "Back end", "In Review"),
    ("15:30", 90, "2023-12-10", "Design", "Completed"),
    ("11:30", 60, "2023-12-10", "Back end", "Backlog"),
    ("15:00", 60, "2023-12-10", "Design", "Backlog"),
    ("10:00", 90, "2023-12-10", "Back end", "Backlog"),
    ("14:00", 30, "2023-12-10", "Back end", "Backlog"),
    ("15:00", 30, "2023-12-10", "Back end", "Backlog"),
    ("14:30", 120, "2023-12-11", "Design", "Backlog"),
    ("10:00", 60, "2023-12-11", "Back end", "Completed"),
    ("11:00", 90, "2023-12-11", "Back end", "In Review"),
)

BOARDS = ("Back end", "Front end", "Design")
PHASES = ("Backlog", "In Progress", "In Review", "Completed")
TIME = "%Y-%m-%d %H:%M"
TOOLS = """Write arrays, one operation each. ["edit",id,field,value] changes one existing field.
["drop",id] deletes one record. IDs starting E,F,G are meetings, T,S,V tasks.
To book into a reserved ID use ["book",id,title,owner,"YYYY-MM-DD HH:MM",minutes].
To create a task use ["add",id,title,owner,phase,"YYYY-MM-DD",board].
Minutes are integers. Use exact field names and values. Phase: Backlog, In Progress, In Review, Completed.
Board: Front end, Back end, Design. Times local. Do not change any unspecified field."""
FLOW = (
    "launch_at_attendee",
    "move_after_blocker",
    "remove_duplicate",
    "minutes_followup",
    "cover_for_absence",
    "withdraw_workshop",
    "earliest_review",
    "unblock_successor",
    "replace_appointment",
    "split_session",
    "merge_tickets",
    "revision_queue",
    "protect_prep",
    "retire_checkpoint",
    "schedule_review",
    "rotate_owners",
    "redirect_on_retirement",
    "joint_deadline",
    "clone_assignment",
    "merge_agenda",
    "two_action_items",
    "convert_to_async",
    "extend_and_slide",
    "close_and_transfer",
)


def _end(start, minutes):
    return (datetime.strptime(start, TIME) + timedelta(minutes=minutes)).strftime(TIME)


def _event(title, owner, start, minutes):
    return {"title": title, "owner": owner, "start": start, "minutes": minutes}


def _task(title, owner, phase, due, board):
    return {"title": title, "owner": owner, "phase": phase, "due": due, "board": board}


def fixture(flow, seed, key):
    """Define before and required after images without invoking the tools."""
    h, length, due, board, phase = SEEDS[seed]
    day = datetime.fromisoformat(due)
    later = (day + timedelta(days=2)).date().isoformat()
    early = (day - timedelta(days=1)).date().isoformat()
    start = due + " " + h
    end = _end(start, length)
    a, b = "P" + key, "Q" + key
    e, f, t, s, g, v = [x + key for x in "EFTSGV"]
    base = {
        e: _event("Workshop", a, start, length),
        f: _event("Check", b, later + " " + h, 30),
        t: _task("Build", a, "Backlog", later, board),
        s: _task("Audit", b, phase, due, board),
    }
    # Changes to the starting situation belong on the left. The independently
    # specified edits, additions and removals on the right are evaluator only.
    edits, adds, drops = {}, {}, []
    if flow == 0:
        q = f"Start {t} (In Progress) if its owner attends {e}."
        edits[t] = {"phase": "In Progress"}
    elif flow == 1:
        base[f].update(owner=a, start=start)
        q = f"Resolve overlap for {a}. Move {f} to start exactly when {e} ends. Keep {e}."
        edits[f] = {"start": end}
    elif flow == 2:
        base[f] = dict(base[e])
        q = f"Keep {e}. Remove {f} only if it duplicates that whole meeting."
        drops = [f]
    elif flow == 3:
        q = f"Create one Backlog task {v} titled Notes for the attendee of {e}, due on its date, board of {t}."
        adds[v] = _task("Notes", a, "Backlog", due, board)
    elif flow == 4:
        q = f"Transfer both {t} and {e} to the owner of backup task {s}."
        edits[e] = edits[t] = {"owner": b}
    elif flow == 5:
        q = f"Withdraw the workshop project. Remove its meeting {e} and task {t}."
        drops = [e, t]
    elif flow == 6:
        if seed % 4 < 2:
            base[e]["start"], base[f]["start"] = base[f]["start"], start
        q = f"Set {t}'s due date to the earlier of the meeting dates {e} and {f}."
        edits[t] = {"due": due}
    elif flow == 7:
        base[s]["phase"] = "In Review"
        q = f"Sign off {s} as Completed before moving its successor {t} to In Progress."
        edits[s], edits[t] = {"phase": "Completed"}, {"phase": "In Progress"}
    elif flow == 8:
        q = f"Replace {e} with meeting {g}, title Review, {s}'s owner, {t}'s due date at 13:00, 30 minutes. Remove {e}."
        adds[g], drops = _event("Review", b, later + " 13:00", 30), [e]
    elif flow == 9:
        base[e]["minutes"] = 90
        q = f"Split {e}. Keep its first 30 minutes in place and book the next 60 as {g} titled Lab for {s}'s owner."
        edits[e] = {"minutes": 30}
        adds[g] = _event("Lab", b, _end(start, 30), 60)
    elif flow == 10:
        base[s]["title"] = base[t]["title"]
        q = f"Merge duplicate tickets {s} into {t}. Keep the earlier due date on {t} and remove {s}."
        edits[t], drops = {"due": due}, [s]
    elif flow == 11:
        base[t].update(phase="Completed", board="Back end")
        q = f"Review failed. Reopen {t} in Backlog and route it to Design."
        edits[t] = {"phase": "Backlog", "board": "Design"}
    elif flow == 12:
        base[e]["minutes"] = 90
        base[f].update(owner=a, start=_end(start, 45))
        q = f"Set {t} due the day before {e}. Trim {e} so it ends exactly at {f}'s start."
        edits[t], edits[e] = {"due": early}, {"minutes": 45}
    elif flow == 13:
        base[t]["phase"] = base[s]["phase"] = "Completed"
        q = f"Only if both {t} and {s} are Completed, retire the two checkpoints {e} and {f} by deleting them."
        drops = [e, f]
    elif flow == 14:
        base[t]["phase"] = "In Progress"
        q = f"Move {t} to In Review and schedule Review meeting {g} for its owner at 10:00 on its due date, 60 minutes."
        edits[t] = {"phase": "In Review"}
        adds[g] = _event("Review", a, later + " 10:00", 60)
    elif flow == 15:
        q = f"Rotate task coverage. Assign {t} to the attendee of {f}, and {s} to the attendee of {e}."
        edits[t], edits[s] = {"owner": b}, {"owner": a}
    elif flow == 16:
        q = f"Retire {t} by deleting it. Redirect its meeting {e} to the owner of surviving task {s}."
        drops, edits[e] = [t], {"owner": b}
    elif flow == 17:
        base[s]["due"] = early
        q = f"Align the deadlines of both {s} and {t} with the calendar day of {e}."
        edits[t] = edits[s] = {"due": due}
    elif flow == 18:
        base[t]["board"] = next(x for x in BOARDS if x != board)
        q = f"Move {t} into {s}'s board under its owner, with deadline equal to the date of {e}."
        edits[t] = {"board": board, "owner": b, "due": due}
    elif flow == 19:
        base[f].update(owner=a, start=end)
        q = f"Merge adjacent meetings into {e}. Title it Joint, cover both full durations, remove {f}."
        edits[e], drops = {"title": "Joint", "minutes": length + 30}, [f]
    elif flow == 20:
        del base[s]
        q = f"Create Backlog tasks in {t}'s board. {s} named Brief follows {e}, {v} named Memo follows {f}. Use each meeting's attendee and date."
        adds[s] = _task("Brief", a, "Backlog", due, board)
        adds[v] = _task("Memo", b, "Backlog", later, board)
    elif flow == 21:
        q = f"Convert {e} into async task {v} titled Async in Backlog using its attendee and date and {t}'s board. Remove the converted meeting."
        adds[v], drops = _task("Async", a, "Backlog", due, board), [e]
    elif flow == 22:
        base[f].update(owner=a, start=end)
        q = f"Expand {e} to 150 minutes. Move {f} to start at its new end."
        edits[e], edits[f] = {"minutes": 150}, {"start": _end(start, 150)}
    elif flow == 23:
        base[s]["phase"] = "In Progress"
        q = f"Close both {t} and {s} as Completed. Hand the retrospective {e} to {s}'s owner."
        edits[t] = edits[s] = {"phase": "Completed"}
        edits[e] = {"owner": b}
    else:
        raise ValueError("unknown meeting workflow")
    goal = deepcopy(base)
    for rid, patch in edits.items():
        goal[rid].update(patch)
    for rid in drops:
        del goal[rid]
    goal.update(adds)
    return q, base, goal


def changes(base, goal):
    """Minimal authorized operations from a snapshot comparison."""
    ops = []
    for rid, row in base.items():
        if rid not in goal:
            ops.append(["drop", rid])
        else:
            ops.extend(["edit", rid, k, x] for k, x in goal[rid].items() if x != row[k])
    for rid, row in goal.items():
        if rid not in base:
            if "minutes" in row:
                ops.append(
                    [
                        "book",
                        rid,
                        row["title"],
                        row["owner"],
                        row["start"],
                        row["minutes"],
                    ]
                )
            else:
                ops.append(
                    [
                        "add",
                        rid,
                        row["title"],
                        row["owner"],
                        row["phase"],
                        row["due"],
                        row["board"],
                    ]
                )
    return ops


def execute(rows, op, key):
    """Only local rows, validated field names and reserved IDs. No reference plan."""
    verb, rid, *args = op
    if not isinstance(rid, str) or rid not in [x + key for x in "EFTSGV"]:
        raise ValueError("unknown record ID")
    if verb == "drop" and not args and rid in rows:
        del rows[rid]
        return {"removed": rid}
    if verb == "edit" and rid in rows and len(args) == 2 and args[0] in rows[rid]:
        row = {**rows[rid], args[0]: args[1]}
    elif verb == "book" and rid[0] in "EFG" and rid not in rows and len(args) == 4:
        row = _event(*args)
    elif verb == "add" and rid[0] in "TSV" and rid not in rows and len(args) == 5:
        row = _task(*args)
    else:
        raise ValueError("check operation, field and existing ID")
    if (
        row["owner"] not in ("P" + key, "Q" + key)
        or not isinstance(row["title"], str)
        or not row["title"]
    ):
        raise ValueError("invalid owner or title")
    if "minutes" in row:
        datetime.strptime(row["start"], TIME)
        if type(row["minutes"]) is not int or row["minutes"] <= 0:
            raise ValueError("invalid duration")
    else:
        datetime.strptime(row["due"], "%Y-%m-%d")
        if row["board"] not in BOARDS or row["phase"] not in PHASES:
            raise ValueError("invalid board or phase")
    rows[rid] = row
    return {rid: row}
