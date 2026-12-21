"""Swap explanations: the tags shown to the shopper are the ones that gated the match."""


def test_swap_explains_itself_with_shared_specific_tags(bs):
    """Every swap carries the product-type tags that made the pair eligible."""
    from app.recommender import NON_SUBSTITUTE_ANCESTORS

    checked = 0
    for code in bs.df.iloc[:bs.local_catalog_count]["code"]:
        swap = bs.best_swap(code)
        if swap is None:
            continue
        tags = swap["why"]["shared_tags"]
        assert 1 <= len(tags) <= 3
        source = bs._category_tag_sets[bs.code_to_idx[swap["from"]["code"]]]
        target = bs._category_tag_sets[bs.code_to_idx[swap["to"]["code"]]]
        assert all(t in source and t in target and t not in NON_SUBSTITUTE_ANCESTORS for t in tags)
        assert swap["why"]["tier"] in {"same_category", "same_coarse"}
        checked += 1
    assert checked > 50
