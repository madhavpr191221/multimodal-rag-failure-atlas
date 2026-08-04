from multimodal_rag_failure_atlas.benchmarks import HardQuery, load_hard_queries


def test_load_hard_queries_reads_package_asset() -> None:
    queries = load_hard_queries()

    assert queries
    assert isinstance(queries[0], HardQuery)
    assert queries[0].category == 'control'
    assert queries[0].difficulty == 'easy'
    assert queries[0].expected_failure == 'none'
