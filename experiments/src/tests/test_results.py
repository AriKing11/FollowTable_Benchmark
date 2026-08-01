from followtable_eval.results import candidate_paths, ranking_item


def test_candidate_pool_is_plain_top_n_without_ground_truth_injection():
    ranked = [ranking_item(f"{index}.txt", 10 - index) for index in range(5)]
    assert candidate_paths(ranked, 2) == ["0.txt", "1.txt"]
