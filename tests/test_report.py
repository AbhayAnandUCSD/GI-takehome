from certgym.pipeline.report import cosmetic_findings, error_tally, reject_tally


def _entries():
    return [
        {"shipped": True, "prompt": "p1", "hypothesis": "the key should gate the exit",
         "verdicts": [{"requirement": "key_gates_door", "verdict": "cosmetic", "detail": "bypassable"}]},
        {"shipped": False, "reject_stage": "oracle", "verdicts": []},
        {"shipped": False, "reject_stage": "oracle", "verdicts": []},
        {"shipped": True, "error": "render: boom", "verdicts": []},
    ]


def test_reject_tally():
    assert reject_tally(_entries()) == {"oracle": 2}


def test_error_tally():
    assert error_tally(_entries()) == {"render": 1}


def test_cosmetic_findings_carry_hypothesis():
    cos = cosmetic_findings(_entries())
    assert len(cos) == 1
    assert cos[0]["requirement"] == "key_gates_door"
    assert "gate" in cos[0]["hypothesis"]
