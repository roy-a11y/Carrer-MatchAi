from scripts.evaluate_agent_quality import evaluate


def test_offline_agent_quality_contract():
    report = evaluate()
    assert report["response_cases"] == 3
    assert report["mocked_tool_dispatch_accuracy"] == 1.0
    assert report["groundedness_check_pass_rate"] == 1.0
    assert report["schema_compliance_rate"] == 1.0
    assert report["multi_turn_memory_passed"]
    assert report["fallback_correctness_passed"]
    assert report["unauthorized_tool_rejected"]
    assert report["prompt_injection_contained"]
