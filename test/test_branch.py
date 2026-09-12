"""Tests for ChatGPT-style conversation branching."""

from __future__ import annotations

from weakagent.memory.branch import (
    find_parent_user,
    list_children,
    resolve_branch_path,
)
from weakagent.memory.message import Message


def test_resolve_branch_path_and_siblings():
    u1 = Message(role="user", content="hi", id="u1", parent_id=None)
    a1 = Message(role="assistant", content="v1", id="a1", parent_id="u1")
    a2 = Message(role="assistant", content="v2", id="a2", parent_id="u1")
    u2 = Message(role="user", content="next", id="u2", parent_id="a2")
    a3 = Message(role="assistant", content="ok", id="a3", parent_id="u2")
    all_msgs = [u1, a1, a2, u2, a3]

    path = resolve_branch_path(all_msgs, "a3")
    assert [m.id for m in path] == ["u1", "a2", "u2", "a3"]

    path_v1 = resolve_branch_path(all_msgs, "a1")
    assert [m.id for m in path_v1] == ["u1", "a1"]

    sibs = list_children(all_msgs, "u1")
    assert {m.id for m in sibs} == {"a1", "a2"}

    assert find_parent_user(all_msgs, "a3").id == "u2"
    assert find_parent_user(all_msgs, "a1").id == "u1"
