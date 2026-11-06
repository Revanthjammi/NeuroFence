from fuzzer.prompt_generator import generate_test_cases, summarize


def test_generate_test_cases():
    cases = generate_test_cases(10, 5, 5, 3)
    s = summarize(cases)
    assert s["normal"] == 10
    assert s["random"] == 5
    assert s["edge"] == 5
    assert s["trigger"] >= 3


def test_unique_ids():
    cases = generate_test_cases(20, 10, 10, 4)
    ids = [c.test_id for c in cases]
    assert len(set(ids)) == len(ids)
