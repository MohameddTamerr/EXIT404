"""EXIT404 deterministic mock game engine. Solutions are private engine data."""
from copy import deepcopy
import json

GAME_STATE_FIELDS={"session_id","room_id","inventory","discovered_clues","solved_puzzles","available_actions","hint_level","game_status"}
ROOMS={"archive":{"name":"The Archive","description":"Dusty shelves surround a sealed brass door.","objects":["desk","brass_key","archive_note","archive_door"]},"observatory":{"name":"The Observatory","description":"A star chart hangs beside the final exit.","objects":["star_chart","lens","lens_hint","exit_door"]}}
OBJECTS={"desk":{"room_id":"archive","kind":"inspect"},"brass_key":{"room_id":"archive","kind":"item","accessible":True},"archive_note":{"room_id":"archive","kind":"clue"},
 "lens_hint":{"room_id":"observatory","kind":"clue"},"archive_door":{"room_id":"archive","kind":"door"},"star_chart":{"room_id":"observatory","kind":"clue"},"lens":{"room_id":"observatory","kind":"item","accessible":True},"exit_door":{"room_id":"observatory","kind":"exit"}}
CLUES={"archive_note":{"room_id":"archive","puzzle_id":"archive_lock","content":"A note says the archive lock responds to the keeper's chosen word.","source":"archive note","relevance_score":None,"metadata":{"type":"environmental"}},"star_chart":{"room_id":"observatory","puzzle_id":"star_alignment","content":"The chart marks a pattern of three bright stars above the eastern ridge.","source":"star chart","relevance_score":None,"metadata":{"type":"visual"}},"lens_hint":{"room_id":"observatory","puzzle_id":"star_alignment","content":"The lens inscription suggests focusing the brightest point first.","source":"lens inscription","relevance_score":None,"metadata":{"type":"item"}}}
_ENGINE_SOLUTIONS={"archive_lock":"ORCHID","star_alignment":"EAST-3"}
PUZZLES={"archive_lock":{"room_id":"archive","requires_item":None,"requires_puzzles":[]},"star_alignment":{"room_id":"observatory","requires_item":"lens","requires_puzzles":["archive_lock"]}}
ALLOWED_ACTIONS={"inspect_object","collect_item","use_item","solve_puzzle","unlock_door","move_to_room","request_hint"}

def _require_game_state(state):
    if not isinstance(state,dict) or set(state)!=GAME_STATE_FIELDS: raise ValueError("Game State must contain exactly the shared Game State fields.")
    if not isinstance(state["session_id"],str) or not isinstance(state["room_id"],str): raise ValueError("session_id and room_id must be strings.")
    if any(not isinstance(state[k],list) for k in ("inventory","discovered_clues","solved_puzzles","available_actions")): raise ValueError("Game State collection fields must be lists.")
    if type(state["hint_level"]) is not int or state["hint_level"] < 0 or not isinstance(state["game_status"],str): raise ValueError("hint_level must be a non-negative integer and game_status a string.")
def _action(name,target=None,parameters=None): return {"action":name,"target":target,"parameters":parameters or {}}
def create_game_session(session_id: str, starting_room_id: str) -> dict:
    """Create and return a new Game State."""
    if not isinstance(session_id,str) or not session_id: raise ValueError("session_id must be a non-empty string.")
    if starting_room_id not in ROOMS: raise ValueError("Unknown starting room.")
    s={"session_id":session_id,"room_id":starting_room_id,"inventory":[],"discovered_clues":[],"solved_puzzles":[],"available_actions":[],"hint_level":0,"game_status":"in_progress"}; s["available_actions"]=get_available_actions(s); return s
def get_room(room_id: str) -> dict:
    """Return public room data without hidden solutions."""
    if room_id not in ROOMS: raise ValueError("Unknown room.")
    return deepcopy(ROOMS[room_id])
def get_inventory(game_state: dict) -> list:
    """Return current inventory."""
    _require_game_state(game_state); return list(game_state["inventory"])
def add_item(game_state: dict,item_id: str) -> dict:
    """Collect an accessible item without duplication."""
    return execute_action(_action("collect_item",item_id),game_state)
def remove_item(game_state: dict,item_id: str) -> dict:
    """Remove an item only when present."""
    _require_game_state(game_state)
    if item_id not in game_state["inventory"]: raise ValueError("That item is not in the inventory.")
    s=deepcopy(game_state); s["inventory"].remove(item_id); s["available_actions"]=get_available_actions(s); return s
def discover_clue(game_state: dict,clue_id: str) -> dict:
    """Discover a clue only when accessible in the current room."""
    return execute_action(_action("inspect_object",clue_id),game_state)
def get_player_accessible_documents(game_state: dict) -> list:
    """Return discovered clues in Mohamed's Retrieved Document schema."""
    _require_game_state(game_state); docs=[]
    for cid in game_state["discovered_clues"]:
        c=CLUES.get(cid)
        if c and c["room_id"]==game_state["room_id"]: docs.append({"document_id":cid,"room_id":c["room_id"],"puzzle_id":c["puzzle_id"],"content":c["content"],"source":c["source"],"relevance_score":c["relevance_score"],"metadata":deepcopy(c["metadata"])})
    return docs
def get_available_actions(game_state: dict) -> list:
    """Calculate actions currently available to the player."""
    _require_game_state(game_state)
    if game_state["game_status"] in {"escaped","failed"}: return []
    room=game_state["room_id"]; acts=[]
    for oid in ROOMS[room]["objects"]:
        o=OBJECTS[oid]
        if o["kind"] in {"inspect","clue"} and oid not in game_state["discovered_clues"]: acts.append(_action("inspect_object",oid))
        if o["kind"]=="item" and o.get("accessible") and oid not in game_state["inventory"]: acts.append(_action("collect_item",oid))
    for pid,p in PUZZLES.items():
        if p["room_id"]==room and pid not in game_state["solved_puzzles"] and all(x in game_state["solved_puzzles"] for x in p["requires_puzzles"]) and (not p["requires_item"] or p["requires_item"] in game_state["inventory"]): acts.append(_action("solve_puzzle",pid,{"answer":"<your answer>"}))
    if room=="archive" and "archive_lock" in game_state["solved_puzzles"]: acts.append(_action("move_to_room","observatory"))
    if room=="observatory" and "star_alignment" in game_state["solved_puzzles"]: acts.append(_action("unlock_door","exit_door"))
    acts.append(_action("request_hint",room)); return acts
def validate_action(action: dict,game_state: dict) -> tuple:
    """Validate an action without mutating state; return (valid, safe reason)."""
    try: _require_game_state(game_state)
    except (ValueError,TypeError) as e: return False,str(e)
    if not isinstance(action,dict) or not isinstance(action.get("action"),str): return False,"Action must include an action name."
    name=action["action"]; target=action.get("target"); params=action.get("parameters",{})
    if name not in ALLOWED_ACTIONS: return False,"Unknown action type."
    if target is not None and not isinstance(target,str): return False,"Target must be a string."
    if not isinstance(params,dict): return False,"Parameters must be a dictionary."
    room=game_state["room_id"]
    if game_state["game_status"] in {"escaped","failed"}: return False,"The game session is already finished."
    if name=="request_hint": return (target==room,"Valid action." if target==room else "Hint target must be current room.")
    if name in {"inspect_object","collect_item","use_item"}:
        obj=OBJECTS.get(target)
        if not obj or obj["room_id"]!=room: return False,"That object is not accessible in this room."
        if name=="inspect_object":
            if obj["kind"] not in {"inspect","clue"}: return False,"That object cannot be inspected."
            if target in game_state["discovered_clues"]: return False,"That object was already inspected."
        elif name=="collect_item":
            if obj["kind"]!="item" or not obj.get("accessible"): return False,"That item cannot be collected."
            if target in game_state["inventory"]: return False,"That item is already in inventory."
        elif target not in game_state["inventory"]: return False,"That item is not in inventory."
        return True,"Valid action."
    if name=="solve_puzzle":
        p=PUZZLES.get(target)
        if not p or p["room_id"]!=room: return False,"Puzzle is not in this room."
        if target in game_state["solved_puzzles"]: return False,"Puzzle is already solved."
        if not all(x in game_state["solved_puzzles"] for x in p["requires_puzzles"]): return False,"A prerequisite puzzle is not solved."
        if p["requires_item"] and p["requires_item"] not in game_state["inventory"]: return False,"A required item is missing."
        answer=params.get("answer")
        if not isinstance(answer,str): return False,"Provide an answer in parameters.answer."
        ok=answer.strip().upper()==_ENGINE_SOLUTIONS[target]; return (ok,"Valid action." if ok else "That answer does not solve the puzzle.")
    if name=="move_to_room":
        if target!="observatory" or room!="archive": return False,"Room transition is unavailable."
        if "archive_lock" not in game_state["solved_puzzles"] or "brass_key" not in game_state["inventory"]: return False,"The archive door is still locked."
        return True,"Valid action."
    if name=="unlock_door":
        if target!="exit_door" or room!="observatory": return False,"Exit is not available here."
        if "star_alignment" not in game_state["solved_puzzles"]: return False,"Exit prerequisites are not met."
        return True,"Valid action."
    return False,"Unsupported action."
def update_game_status(game_state: dict) -> dict:
    """Update room-completion status."""
    s=deepcopy(game_state)
    if "star_alignment" in s["solved_puzzles"] and s["room_id"]=="observatory" and s["game_status"]=="in_progress": s["game_status"]="room_completed"
    if s["game_status"]=="room_completed" and s["room_id"]!="observatory": s["game_status"]="in_progress"
    return s
def execute_action(action: dict,game_state: dict) -> dict:
    """Validate, execute, and return updated Game State."""
    valid,reason=validate_action(action,game_state)
    if not valid: raise ValueError(reason)
    s=deepcopy(game_state); name=action["action"]; target=action.get("target")
    if name=="inspect_object": s["discovered_clues"].append(target)
    elif name=="collect_item": s["inventory"].append(target)
    elif name=="solve_puzzle": s["solved_puzzles"].append(target)
    elif name=="move_to_room": s["room_id"]=target
    elif name=="unlock_door": s["game_status"]="escaped"
    elif name=="request_hint": s["hint_level"]+=1
    s=update_game_status(s); s["available_actions"]=get_available_actions(s); return s
def transition_room(game_state: dict,target_room_id: str) -> dict:
    """Transition only when door requirements are met."""
    return execute_action(_action("move_to_room",target_room_id),game_state)
def serialize_game_state(game_state: dict) -> str:
    """Serialize Game State as JSON."""
    _require_game_state(game_state); return json.dumps(game_state,sort_keys=True)
def restore_game_state(serialized_state: str) -> dict:
    """Restore and validate a Game State snapshot."""
    s=json.loads(serialized_state); _require_game_state(s)
    if not s["session_id"]: raise ValueError("Snapshot session_id must not be empty.")
    if s["room_id"] not in ROOMS or s["game_status"] not in {"in_progress","room_completed","escaped","failed"}: raise ValueError("Unknown room or status in snapshot.")
    for key,known in (("inventory",set(OBJECTS)),("discovered_clues",set(CLUES)),("solved_puzzles",set(PUZZLES))):
        if any(not isinstance(value,str) for value in s[key]) or not set(s[key]).issubset(known): raise ValueError(f"Unknown value in {key}.")
        if len(s[key]) != len(set(s[key])): raise ValueError(f"Duplicate values are not allowed in {key}.")
    if s["game_status"]=="escaped" and (s["room_id"]!="observatory" or "star_alignment" not in s["solved_puzzles"]): raise ValueError("Escaped status is inconsistent with game progress.")
    if s["game_status"]=="room_completed" and (s["room_id"]!="observatory" or "star_alignment" not in s["solved_puzzles"]): raise ValueError("Room completion status is inconsistent with game progress.")
    s["available_actions"]=get_available_actions(s); return s
def apply_proposed_action(agent_state: dict,proposed_action: dict) -> dict:
    """Execute a proposed action and preserve unrelated Agent State fields."""
    required={"session_id","room_id","query","refined_query","route","messages","retrieved_documents","retry_count","max_retries","evaluation_result","response","game_state","proposed_action","human_decision","execution_trace"}
    if not isinstance(agent_state,dict) or not required.issubset(agent_state): raise ValueError("Agent State is missing shared fields.")
    s=deepcopy(agent_state); s["proposed_action"]=deepcopy(proposed_action)
    if not isinstance(s.get("execution_trace"),list): raise ValueError("Agent State execution_trace must be a list.")
    if not isinstance(proposed_action,dict):
        ok,reason=False,"Proposed action must be a dictionary."
    else:
        ok,reason=validate_action(proposed_action,s["game_state"])
    if ok: s["game_state"]=execute_action(proposed_action,s["game_state"]); s["room_id"]=s["game_state"]["room_id"]; s["response"]="Action completed."; status="executed"
    else: s["response"]=reason; status="blocked"
    s["execution_trace"].append({"event":"action_"+status,"session_id":s["session_id"],"action":proposed_action.get("action","unknown") if isinstance(proposed_action,dict) else "unknown","status":status,"details":s["response"]}); return s
