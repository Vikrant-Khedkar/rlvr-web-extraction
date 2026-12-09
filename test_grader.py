import json
import pytest
from grader import score, clusters, field_score, field_exact, reward_fn

SCHEMA = ["title", "genre", "director"]
GOLD = {"title": ["Blue Chips", "Blue Chips (1994)"], "genre": ["Drama", "Sports"], "director": ["William Friedkin"]}


def s(obj_or_text, gold=GOLD, schema=SCHEMA):
    text = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text)
    return score(text, gold, schema)


PERFECT = {"title": ["Blue Chips"], "genre": ["Drama", "Sports"], "director": ["William Friedkin"]}


def test_perfect():
    r = s(PERFECT)
    assert r["reward"] == 1.0 and r["exact"] == 1.0


def test_alternate_spelling_full_credit():
    assert s({**PERFECT, "title": ["Blue Chips (1994)"]})["reward"] == 1.0


def test_string_instead_of_list_ok():
    assert s({**PERFECT, "title": "Blue Chips", "director": "William Friedkin"})["reward"] == 1.0


def test_think_block_and_fence_stripped():
    assert s("<think>maybe {x}</think>\n```json\n" + json.dumps(PERFECT) + "\n```")["reward"] == 1.0


def test_unclosed_think_zero():
    r = s("<think>still thinking " + json.dumps(PERFECT))
    assert r["reward"] == 0.0 and r["status"] == "unclosed_think"


@pytest.mark.parametrize("text", ["", "{}", "not json", "[1,2]", "{title: x}"])
def test_garbage_zero_or_low(text):
    assert s(text)["reward"] == 0.0


def test_all_empty_when_gold_present_zero():
    assert s({"title": [], "genre": [], "director": []})["reward"] == 0.0


def test_absent_field_rewards_empty():
    gold = {**GOLD, "director": []}
    assert s({**PERFECT, "director": []}, gold)["reward"] == 1.0
    assert s({**PERFECT, "director": ["Steven Spielberg"]}, gold)["reward"] < 0.7


def test_hallucinated_value_costs_precision():
    r = s({**PERFECT, "genre": ["Drama", "Sports", "Comedy", "Romance"]})["fields"]["genre"]
    assert 0.5 < r < 0.8


def test_missing_one_of_multi_costs_recall():
    r = s({**PERFECT, "genre": ["Drama"]})["fields"]["genre"]
    assert abs(r - 2 / 3) < 1e-9


def test_page_dump_value_scores_low():
    dump = "Blue Chips 1994 Drama Sports William Friedkin Nick Nolte Shaquille O'Neal basketball coach recruiting scandal college " * 3
    assert s({"title": [dump], "genre": [dump], "director": [dump]})["reward"] < 0.4


def test_candidate_spray_capped():
    spray = [f"candidate {i}" for i in range(21)] + ["Drama", "Sports"]
    assert s({**PERFECT, "genre": spray})["fields"]["genre"] == 0.0


def test_extra_keys_penalized():
    r = s({**PERFECT, "rating": "PG-13", "year": "1994"})
    assert abs(r["reward"] - 0.8) < 1e-9 and r["status"] == "extra_keys"


def test_missing_key_counts_as_empty():
    r = s({"title": ["Blue Chips"], "genre": ["Drama", "Sports"]})
    assert abs(r["reward"] - 2 / 3) < 1e-9


def test_address_parts_vs_full_string():
    gold = {"address": ["1750 E Fort Lowell Rd", "Tucson", "AZ", "85719"]}
    assert score(json.dumps({"address": ["1750 E Fort Lowell Rd, Tucson, AZ 85719"]}), gold, ["address"])["reward"] == 1.0
    assert score(json.dumps({"address": ["1750 E Fort Lowell Rd", "Tucson", "AZ", "85719"]}), gold, ["address"])["reward"] == 1.0
    assert score(json.dumps({"address": ["Tucson"]}), gold, ["address"])["reward"] < 0.5


def test_partial_value_partial_credit():
    gold = {"model": ["2011 Ford F-150"]}
    r = score(json.dumps({"model": ["Ford F-150"]}), gold, ["model"])["reward"]
    assert 0.7 < r < 1.0


def test_clusters_merge_variants_not_distinct():
    assert len(clusters(["Casio", "Casio Inc."])) == 1
    assert len(clusters(["Horror", "Thriller"])) == 2
    assert len(clusters(["13/17", "13 MPG City / 17 MPG Hwy"])) == 1


def test_null_and_numbers_tolerated():
    gold = {"price": ["$30,310"]}
    assert score(json.dumps({"price": 30310}), gold, ["price"])["reward"] == 1.0
    assert score(json.dumps({"price": 30311}), gold, ["price"])["reward"] == 0.0
    assert score(json.dumps({"price": "$30,310"}), gold, ["price"])["reward"] == 1.0
    assert score(json.dumps({"price": None}), {"price": []}, ["price"])["reward"] == 1.0


def test_joined_and_split_set_values_score_the_same():
    gold = {"author": ["Dick Strawbridge", "James Strawbridge"]}
    blob = score(json.dumps({"author": ["Dick Strawbridge, James Strawbridge"]}), gold, ["author"])
    split = score(json.dumps({"author": ["Dick Strawbridge", "James Strawbridge"]}), gold, ["author"])
    assert blob["reward"] == split["reward"] == 1.0
    one = score(json.dumps({"author": ["Dick Strawbridge"]}), gold, ["author"])
    assert abs(one["reward"] - 2 / 3) < 1e-9


def test_set_alternate_spelling_not_double_counted():
    gold = {"genre": ["Children's/Family", "Family", "Fantasy"]}
    assert score(json.dumps(gold), gold, ["genre"])["reward"] == 1.0
    assert score(json.dumps({"genre": ["Children's/Family", "Fantasy"]}), gold, ["genre"])["reward"] == 1.0


def test_single_entity_any_mention_full_credit():
    gold = {"model": ["2011 TOYOTA CAMRY TECH SPECS", "2011 Toyota Camry LE V6 (A6)"]}
    assert score(json.dumps({"model": ["2011 Toyota Camry LE V6 (A6)"]}), gold, ["model"])["reward"] == 1.0
    assert score(json.dumps({"model": ["2011 TOYOTA CAMRY TECH SPECS"]}), gold, ["model"])["reward"] == 1.0


def test_composite_address_any_split():
    gold = {"address": ["53W 19th St", "New York City, NY 10011", "New York City", "NY", "10011"]}
    assert score(json.dumps({"address": ["53W 19th St, New York City, NY 10011"]}), gold, ["address"])["reward"] == 1.0
    assert score(json.dumps({"address": ["53W 19th St", "New York City", "NY 10011"]}), gold, ["address"])["reward"] == 1.0


@pytest.mark.parametrize("text", ["[" * 100000, '{"a": ' + "9" * 5000 + "}", '{"a": ["' + "x" * 200000 + '"]}'])
def test_degenerate_output_scores_zero_without_crash(text):
    assert score(text, {"a": ["x"]}, ["a"])["reward"] == 0.0


def test_reward_fn_survives_none_and_empty_schema():
    assert reward_fn([[{"content": None}]], ['{"a": ["x"]}'], ['["a"]']) == [0.0]
    assert score("{}", {}, [])["reward"] == 0.0


@pytest.mark.parametrize("field,pred,gold", [
    ("price", "$99.54", "$54.99"),
    ("date_posted", "02/01/2010", "01/02/2010"),
    ("phone", "1234-555-520", "520-555-1234"),
    ("height", "6", "6-6"),
    ("height", "6-0", "6-6"),
    ("price", "$7.99", "$33.99"),
    ("publication_date", "2009-11-24", "11/24/2009"),
])
def test_wrong_numbers_score_zero(field, pred, gold):
    assert field_score([pred], [gold], field) == 0.0


def test_price_hedge_capped():
    assert field_score(["$135.99", "$187.99"], ["$135.99"], "price") <= 0.5


def test_number_formatting_tolerated():
    assert field_score(["$42,000.00"], ["$42,000"], "price") == 1.0


def test_boilerplate_constants_score_low():
    assert field_score(["www.edu"], ["www.csun.edu"], "website") < 0.3
    assert field_score(["MPG City / MPG Hwy"], ["18 MPG City / 25 MPG Hwy"], "fuel_economy") == 0.0
    assert field_score(["lbs."], ["205 lbs."], "weight") == 0.0
    assert field_score(["csun"], ["www.csun.edu"], "website") > 0.8


def test_split_pred_full_credit_when_gold_joined():
    assert field_score(["Seafood", "Steakhouse"], ["Seafood, Steakhouse"], "cuisine") == 1.0
    assert field_score(["Drama", "Thriller"], ["Drama / Thriller"], "genre") == 1.0
    assert field_score(["Action & Adventure"], ["Action & Adventure"], "genre") == 1.0


def test_accents_and_unicode():
    assert field_score(["Cafe Rouge"], ["Café Rouge"], "name") == 1.0
    assert field_score(["Caf Rouge"], ["Café Rouge"], "name") < 0.9
    assert field_score(["千と千尋"], ["東京物語"], "title") == 0.0
    assert field_score(["東京物語"], ["東京物語"], "title") == 1.0


def test_tokenless_placeholder_is_a_wrong_answer():
    assert field_score(["—"], [], "date_posted") == 0.0
    assert field_score(["???"], [], "date_posted") == 0.0
    assert field_score([], ["-"], "fuel_economy") == 1.0


def test_stitched_single_entity_below_full():
    gold = ["Pentax Optio H90 12.1 Megapixel Compact Camera - 5.10 mm-25.50 mm - Matte Black", "Optio H90 Compact Camera"]
    assert field_score(["Pentax Optio H90 12.1 Megapixel Compact Camera"], gold, "model") < 0.95
    assert field_score(["Optio H90 Compact Camera"], gold, "model") == 1.0


def test_reward_and_exact_share_cap_semantics():
    r = score(json.dumps({"title": ["Blue Chips"] * 21}), {"title": ["Blue Chips"]}, ["title"])
    assert r["reward"] == r["exact"] == 1.0


def test_non_string_values_not_credited():
    assert field_score([str({"a": "John"})], ["John"], "name") < 0.7
    assert score(json.dumps({"name": [{"a": "John"}]}), {"name": ["John"]}, ["name"])["reward"] == 0.0


def test_strict_schema_v4():
    gold = {"author": ["Jack Kerouac"], "fuel": ["18", "25"]}
    schema = ["author", "fuel"]
    scalar = '{"author": "Jack Kerouac", "fuel": ["18", "25"]}'
    listed = '{"author": ["Jack Kerouac"], "fuel": ["18", "25"]}'
    nested = '{"author": ["Jack Kerouac"], "fuel": [{"city": "18"}]}'
    assert score(scalar, gold, schema, strict=False)["reward"] == 1.0
    assert score(scalar, gold, schema, strict=True)["reward"] == 0.5
    assert score(listed, gold, schema, strict=True)["reward"] == 1.0
    assert score(nested, gold, schema, strict=True)["fields"]["fuel"] == 0.0
    assert score(scalar, gold, schema)["format_ok"] == 0.5
    assert score('{"author": ["Jack Kerouac"]}', gold, schema, strict=True)["fields"]["fuel"] == 0.0
