from tt_qwen4.reference.score_generations import score


def test_agreement_counts_tokens_against_the_reference_next_token():
    gens = [{"seq": 1, "prompt": [10, 11], "tokens": [5, 6, 7]}, {"seq": 2, "prompt": [3], "tokens": [9, 9]}]
    # argmax row p predicts token p + 1: prompt length 2 -> rows 1, 2, 3 predict the 3 generated tokens
    rows = [[0, 5, 6, 8, 0], [9, 4, 0]]
    r = score(gens, rows)
    assert r["per_prompt"][0] == {"seq": 1, "generated": 3, "agree": 2, "first_mismatch": 2}
    assert r["per_prompt"][1] == {"seq": 2, "generated": 2, "agree": 1, "first_mismatch": 1}
    assert r["agreement"] == 3 / 5 and r["exact_prompts"] == 0
