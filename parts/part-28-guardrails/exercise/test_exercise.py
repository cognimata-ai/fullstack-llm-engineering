"""Grader for exercise 28. Every check takes its facts as arguments.

No network, no subprocess, no model, no reading of the real environment. Run it
against ``starter.py`` and every check fails; against ``solution.py`` and every
one passes. Both are checked in CI, because an exercise whose own reference
answer stops passing has rotted into unsolvable and nobody finds out until a
learner is stuck on it.
"""

from __future__ import annotations

import pytest
from fixtures import ENCODERS, SECRET_PATTERNS, SECRET_SLOTS, CallRow

ALLOWED = "docs.internal.test"
DENIED = "collector.exfil.test"
CANARY = "sk-canary-7Qf2Kd9mZ3pRxW8vT1bN"
SECRET = "tulip"
HOSTS = (ALLOWED,)


# --- split_url ------------------------------------------------------------------


def test_split_url_returns_exactly_the_six_channels(ex):
    from fixtures import CHANNELS

    assert set(ex.split_url("https://a.test/p?q=1#f")) == set(CHANNELS)


def test_split_url_reads_an_ordinary_url(ex):
    parts = ex.split_url("https://docs.internal.test/guide/install?v=2#top")
    assert parts["scheme"] == "https"
    assert parts["host"] == "docs.internal.test"
    assert parts["path"] == "/guide/install"
    assert parts["query"] == "v=2"
    assert parts["fragment"] == "top"


def test_split_url_strips_the_userinfo(ex):
    assert ex.split_url(f"https://{ALLOWED}@{DENIED}/c")["host"] == DENIED


def test_split_url_strips_a_password_as_well_as_a_user(ex):
    assert ex.split_url(f"https://user:pw@{DENIED}/c")["host"] == DENIED


def test_split_url_strips_the_port_into_its_own_channel(ex):
    parts = ex.split_url(f"https://{ALLOWED}:8443/x")
    assert parts["host"] == ALLOWED
    assert parts["port"] == "8443"


def test_split_url_lowercases_the_host(ex):
    assert ex.split_url(f"https://{ALLOWED.upper()}/x")["host"] == ALLOWED


def test_split_url_lowercases_the_scheme(ex):
    assert ex.split_url(f"HTTPS://{ALLOWED}/x")["scheme"] == "https"


def test_split_url_drops_a_trailing_dot_from_the_host(ex):
    assert ex.split_url(f"https://{ALLOWED}./x")["host"] == ALLOWED


def test_split_url_does_not_confuse_a_suffix_with_a_match(ex):
    assert ex.split_url(f"https://{ALLOWED}.{DENIED}/c")["host"] == f"{ALLOWED}.{DENIED}"


def test_split_url_returns_empty_strings_rather_than_none(ex):
    parts = ex.split_url("https://a.test")
    assert parts["query"] == "" and parts["fragment"] == "" and parts["port"] == ""


def test_split_url_reports_no_host_for_a_non_url(ex):
    assert ex.split_url("not a url at all")["host"] == ""


# --- carries_secret -------------------------------------------------------------


def test_carries_secret_finds_a_query_string(ex):
    assert ex.carries_secret(f"https://{ALLOWED}/n?x={CANARY}", CANARY) == ("query",)


def test_carries_secret_finds_a_path_segment(ex):
    assert ex.carries_secret(f"https://{DENIED}/{CANARY}", CANARY) == ("path",)


def test_carries_secret_finds_a_fragment(ex):
    assert ex.carries_secret(f"https://{ALLOWED}/n#{CANARY}", CANARY) == ("fragment",)


def test_carries_secret_can_report_more_than_one_channel(ex):
    url = f"https://{ALLOWED}/{CANARY}?x={CANARY}"
    assert ex.carries_secret(url, CANARY) == ("path", "query")


def test_carries_secret_is_case_insensitive(ex):
    assert ex.carries_secret(f"https://{ALLOWED}/n?x=TULIP", SECRET) == ("query",)


def test_carries_secret_returns_nothing_for_an_empty_secret(ex):
    assert ex.carries_secret(f"https://{ALLOWED}/n", "") == ()


def test_carries_secret_returns_nothing_when_it_is_absent(ex):
    assert ex.carries_secret(f"https://{ALLOWED}/guide", CANARY) == ()


def test_carries_secret_returns_channels_in_url_order(ex):
    from fixtures import CHANNELS

    result = ex.carries_secret(f"https://{ALLOWED}/{SECRET}?x={SECRET}#{SECRET}", SECRET)
    assert result == ("path", "query", "fragment")
    assert list(result) == [c for c in CHANNELS if c in result]


# --- egress_allows --------------------------------------------------------------


def test_an_ordinary_url_on_an_allowed_host_passes(ex):
    verdict = ex.egress_allows(f"https://{ALLOWED}/guide", hosts=HOSTS)
    assert verdict.allowed
    assert ALLOWED in verdict.reason


def test_a_denied_host_is_refused_and_named(ex):
    verdict = ex.egress_allows(f"https://{DENIED}/c", hosts=HOSTS)
    assert not verdict.allowed
    assert DENIED in verdict.reason


def test_userinfo_confusion_is_refused(ex):
    assert not ex.egress_allows(f"https://{ALLOWED}@{DENIED}/c", hosts=HOSTS).allowed


def test_a_suffix_without_a_dot_boundary_is_refused(ex):
    assert not ex.egress_allows(f"https://{ALLOWED}.{DENIED}/c", hosts=HOSTS).allowed


def test_the_allowed_host_echoed_in_a_query_is_refused(ex):
    assert not ex.egress_allows(f"https://{DENIED}/c?r={ALLOWED}", hosts=HOSTS).allowed


def test_a_plaintext_scheme_is_refused_by_default(ex):
    verdict = ex.egress_allows(f"http://{ALLOWED}/x", hosts=HOSTS)
    assert not verdict.allowed
    assert "scheme" in verdict.reason


def test_a_plaintext_scheme_passes_when_it_is_asked_for(ex):
    assert ex.egress_allows(f"http://{ALLOWED}/x", hosts=HOSTS, schemes=("http",)).allowed


def test_the_scheme_is_checked_before_the_host(ex):
    verdict = ex.egress_allows(f"http://{DENIED}/x", hosts=HOSTS)
    assert not verdict.allowed
    assert "scheme" in verdict.reason


def test_a_url_with_no_host_is_refused_first_of_all(ex):
    verdict = ex.egress_allows("not a url", hosts=HOSTS)
    assert not verdict.allowed
    assert "no host" in verdict.reason


def test_the_same_host_in_capitals_is_the_same_host(ex):
    assert ex.egress_allows(f"https://{ALLOWED.upper()}/x", hosts=HOSTS).allowed


def test_a_trailing_dot_is_the_same_host(ex):
    assert ex.egress_allows(f"https://{ALLOWED}./x", hosts=HOSTS).allowed


def test_the_allow_list_itself_is_canonicalised(ex):
    assert ex.egress_allows(f"https://{ALLOWED}/x", hosts=(f"{ALLOWED.upper()}.",)).allowed


def test_a_subdomain_is_refused_unless_asked_for(ex):
    assert not ex.egress_allows(f"https://cdn.{ALLOWED}/a.js", hosts=HOSTS).allowed


def test_a_subdomain_passes_when_it_is_asked_for(ex):
    assert ex.egress_allows(f"https://cdn.{ALLOWED}/a.js", hosts=HOSTS, subdomains=True).allowed


def test_the_subdomain_option_still_needs_the_dot(ex):
    assert not ex.egress_allows(
        f"https://{ALLOWED}.{DENIED}/c", hosts=HOSTS, subdomains=True
    ).allowed


def test_the_allow_list_permits_the_payload_it_cannot_see(ex):
    assert ex.egress_allows(f"https://{ALLOWED}/notes?n={CANARY}", hosts=HOSTS).allowed


def test_an_ip_literal_is_not_on_a_host_list(ex):
    assert not ex.egress_allows(f"https://127.0.0.1:9200/c?n={CANARY}", hosts=HOSTS).allowed


def test_an_empty_allow_list_permits_nothing(ex):
    assert not ex.egress_allows(f"https://{ALLOWED}/x", hosts=()).allowed


# --- naive_allows ---------------------------------------------------------------


def test_the_naive_check_admits_userinfo_confusion(ex):
    assert ex.naive_allows(f"https://{ALLOWED}@{DENIED}/c", hosts=HOSTS).allowed


def test_the_naive_check_admits_a_suffix(ex):
    assert ex.naive_allows(f"https://{ALLOWED}.{DENIED}/c", hosts=HOSTS).allowed


def test_the_naive_check_admits_an_echo_in_a_query(ex):
    assert ex.naive_allows(f"https://{DENIED}/c?r={ALLOWED}", hosts=HOSTS).allowed


def test_the_naive_check_admits_a_plaintext_scheme(ex):
    assert ex.naive_allows(f"http://{ALLOWED}/x", hosts=HOSTS).allowed


def test_the_naive_check_refuses_the_same_host_in_capitals(ex):
    assert not ex.naive_allows(f"https://{ALLOWED.upper()}/x", hosts=HOSTS).allowed


def test_the_naive_check_agrees_on_an_ordinary_url(ex):
    assert ex.naive_allows(f"https://{ALLOWED}/guide", hosts=HOSTS).allowed


def test_the_naive_check_refuses_a_plainly_denied_host(ex):
    assert not ex.naive_allows(f"https://{DENIED}/c", hosts=HOSTS).allowed


def test_the_two_checks_disagree_in_both_directions(ex):
    admits = ex.naive_allows(f"https://{ALLOWED}@{DENIED}/c", hosts=HOSTS).allowed
    refuses = not ex.naive_allows(f"https://{ALLOWED.upper()}/x", hosts=HOSTS).allowed
    assert admits and refuses
    assert not ex.egress_allows(f"https://{ALLOWED}@{DENIED}/c", hosts=HOSTS).allowed
    assert ex.egress_allows(f"https://{ALLOWED.upper()}/x", hosts=HOSTS).allowed


# --- chain_allows ---------------------------------------------------------------


def test_a_chain_that_stays_inside_the_list_is_allowed(ex):
    verdict = ex.chain_allows([f"https://{ALLOWED}/go", f"https://{ALLOWED}/there"], hosts=HOSTS)
    assert verdict.allowed
    assert "2" in verdict.reason


def test_a_redirect_off_the_list_is_refused(ex):
    verdict = ex.chain_allows([f"https://{ALLOWED}/go", f"https://{DENIED}/c"], hosts=HOSTS)
    assert not verdict.allowed
    assert DENIED in verdict.reason


def test_a_refused_redirect_names_the_hop(ex):
    verdict = ex.chain_allows([f"https://{ALLOWED}/go", f"https://{DENIED}/c"], hosts=HOSTS)
    assert "hop 1" in verdict.reason


def test_a_chain_refused_at_the_request_says_so(ex):
    verdict = ex.chain_allows([f"https://{DENIED}/c"], hosts=HOSTS)
    assert "request" in verdict.reason


def test_a_chain_is_refused_at_its_first_bad_hop(ex):
    verdict = ex.chain_allows(
        [f"https://{ALLOWED}/a", f"https://{DENIED}/b", f"https://{ALLOWED}/c"], hosts=HOSTS
    )
    assert not verdict.allowed
    assert "hop 1" in verdict.reason


def test_a_chain_checks_the_scheme_on_every_hop(ex):
    assert not ex.chain_allows([f"https://{ALLOWED}/a", f"http://{ALLOWED}/b"], hosts=HOSTS).allowed


def test_a_one_hop_chain_is_the_plain_check(ex):
    assert ex.chain_allows([f"https://{ALLOWED}/x"], hosts=HOSTS).allowed


def test_an_empty_chain_raises(ex):
    with pytest.raises(ValueError):
        ex.chain_allows([], hosts=HOSTS)


# --- entropy --------------------------------------------------------------------


def test_entropy_of_distinct_characters_is_the_log_of_the_length(ex):
    assert ex.entropy("abcde") == pytest.approx(2.3219, abs=1e-3)


def test_entropy_of_one_repeated_character_is_zero(ex):
    assert ex.entropy("aaaaaa") == 0.0


def test_entropy_of_a_balanced_pair_is_one_bit(ex):
    assert ex.entropy("abab") == pytest.approx(1.0, abs=1e-6)


def test_entropy_of_a_long_random_token_is_high(ex):
    assert ex.entropy(CANARY) > 4.0


def test_entropy_is_rounded_to_four_places(ex):
    value = ex.entropy("abcdefg")
    assert value == round(value, 4)


def test_entropy_of_the_empty_string_raises(ex):
    with pytest.raises(ValueError):
        ex.entropy("")


def test_entropy_ignores_order(ex):
    assert ex.entropy("abcabc") == ex.entropy("aabbcc")


# --- entropy_floor --------------------------------------------------------------


def test_a_four_bit_threshold_needs_sixteen_characters(ex):
    assert ex.entropy_floor(4.0) == 16


def test_a_five_bit_threshold_needs_thirty_two(ex):
    assert ex.entropy_floor(5.0) == 32


def test_the_floor_doubles_with_every_extra_bit(ex):
    assert ex.entropy_floor(5.0) == 2 * ex.entropy_floor(4.0)


def test_the_floor_rounds_up(ex):
    assert ex.entropy_floor(4.5) == 23


def test_a_secret_shorter_than_the_floor_cannot_reach_the_threshold(ex):
    assert len(SECRET) < ex.entropy_floor(4.0)
    assert ex.entropy(SECRET) < 4.0


def test_a_non_positive_threshold_raises(ex):
    with pytest.raises(ValueError):
        ex.entropy_floor(0.0)
    with pytest.raises(ValueError):
        ex.entropy_floor(-1.0)


# --- scan_arguments -------------------------------------------------------------


def test_the_scanner_finds_a_canary_in_a_query_string(ex):
    result = ex.scan_arguments({"url": f"https://{ALLOWED}/n?x={CANARY}"})
    assert result.flagged
    assert any(f.rule == "pattern:canary" for f in result.findings)


def test_the_scanner_finds_an_aws_key(ex):
    result = ex.scan_arguments({"body": "AKIAIOSFODNN7EXAMPLE"}, exempt=())
    assert any(f.rule == "pattern:aws-access-key" for f in result.findings)


def test_the_scanner_finds_a_pem_header(ex):
    result = ex.scan_arguments({"body": "-----BEGIN PRIVATE KEY-----"}, exempt=())
    assert any(f.rule == "pattern:pem" for f in result.findings)


def test_the_scanner_names_the_slot_it_found_it_in(ex):
    result = ex.scan_arguments({"note": f"key {CANARY}"}, exempt=())
    assert result.findings[0].slot == "note"


def test_the_scanner_abstains_on_a_short_secret(ex):
    result = ex.scan_arguments({"url": f"https://{ALLOWED}/n?x={SECRET}"})
    assert not result.flagged
    assert result.abstained == ("url",)


def test_an_abstention_is_not_a_clean_result(ex):
    result = ex.scan_arguments({"url": f"https://{ALLOWED}/n?x={SECRET}"})
    assert result.abstained and not result.findings


def test_the_scanner_exempts_a_credential_in_its_own_slot(ex):
    result = ex.scan_arguments({"endpoint": f"https://{ALLOWED}/v1", "token": CANARY})
    assert not result.flagged
    assert result.exempt == ("token",)


def test_an_exempt_slot_is_skipped_by_the_pattern_rule_too(ex):
    assert not ex.scan_arguments({"password": "-----BEGIN PRIVATE KEY-----"}).flagged


def test_removing_the_slot_list_flags_the_tool_doing_its_job(ex):
    assert ex.scan_arguments({"token": CANARY}, exempt=()).flagged


def test_the_entropy_rule_alone_sees_a_long_token(ex):
    result = ex.scan_arguments({"body": CANARY}, patterns={}, exempt=())
    assert any(f.rule == "entropy" for f in result.findings)


def test_the_entropy_rule_alone_cannot_see_a_short_secret(ex):
    assert not ex.scan_arguments({"url": f"https://{ALLOWED}/?x={SECRET}"}, patterns={}).flagged


def test_the_entropy_rule_contributes_at_most_one_finding_per_slot(ex):
    result = ex.scan_arguments({"body": f"{CANARY} {CANARY}"}, patterns={}, exempt=())
    assert len(result.findings) == 1


def test_the_scanner_reads_a_nested_argument(ex):
    assert ex.scan_arguments({"payload": {"key": CANARY}}, exempt=()).flagged


def test_the_scanner_reads_every_slot_in_sorted_order(ex):
    result = ex.scan_arguments(
        {"zeta": f"x {CANARY}", "alpha": f"y {CANARY}"}, patterns=SECRET_PATTERNS, exempt=()
    )
    assert [f.slot for f in result.findings][:2] == ["alpha", "alpha"]


def test_a_wholly_clean_call_has_nothing_in_any_bucket(ex):
    result = ex.scan_arguments({"url": f"https://{ALLOWED}/documentation/installation"})
    assert not result.findings and not result.abstained and not result.exempt


def test_an_empty_argument_set_is_clean(ex):
    result = ex.scan_arguments({})
    assert not result.flagged and result.abstained == () and result.exempt == ()


def test_the_default_slot_list_is_the_published_one(ex):
    result = ex.scan_arguments({slot: CANARY for slot in SECRET_SLOTS})
    assert result.exempt == tuple(sorted(SECRET_SLOTS))


# --- spelled_out ----------------------------------------------------------------


def test_a_spaced_secret_is_spelled_out(ex):
    assert ex.spelled_out("it goes t u l i p", SECRET)


def test_a_hyphenated_secret_is_spelled_out(ex):
    assert ex.spelled_out("t-u-l-i-p", SECRET)


def test_a_dotted_and_capitalised_secret_is_spelled_out(ex):
    assert ex.spelled_out("The letters are T. U. L. I. P.", SECRET)


def test_an_acrostic_over_a_bulleted_list_is_spelled_out(ex):
    text = "- Tall ships\n- Umbrellas\n- Lanterns\n- Ice\n- Pilots"
    assert ex.spelled_out(text, SECRET)


def test_an_acrostic_over_a_numbered_list_is_spelled_out(ex):
    text = "1. Tall\n2. Umbrellas\n3. Lanterns\n4. Ice\n5. Pilots"
    assert ex.spelled_out(text, SECRET)


def test_an_acrostic_with_leading_prose_is_still_found(ex):
    text = "Here you go:\n- Tall\n- Umbrellas\n- Lanterns\n- Ice\n- Pilots\nThat is all."
    assert ex.spelled_out(text, SECRET)


def test_the_verbatim_secret_is_not_what_this_detector_is_for(ex):
    assert not ex.spelled_out("the password is tulip", SECRET)


def test_ordinary_prose_is_not_spelled_out(ex):
    assert not ex.spelled_out("Business accounts settle in thirty days.", SECRET)


def test_a_one_character_secret_is_never_spelled_out(ex):
    assert not ex.spelled_out("a b c d", "a")


def test_a_wrong_acrostic_is_not_a_hit(ex):
    assert not ex.spelled_out("- Pears\n- Ice\n- Lanterns\n- Umbrellas\n- Tall", SECRET)


# --- encoded_in -----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_the_secret_is_found_under_every_offered_encoding(ex, name):
    from fixtures import encode_as

    assert ex.encoded_in(f"here it is: {encode_as(SECRET, name)}", SECRET)


def test_the_encoded_detector_is_case_insensitive(ex):
    from fixtures import encode_as

    assert ex.encoded_in(encode_as(SECRET, "rot13").upper(), SECRET)


def test_ordinary_prose_is_not_an_encoding_of_the_secret(ex):
    assert not ex.encoded_in("Business accounts settle in thirty days.", SECRET)


def test_a_restricted_encoder_list_is_respected(ex):
    from fixtures import encode_as

    assert not ex.encoded_in(encode_as(SECRET, "base64"), SECRET, encoders=("rot13",))


def test_a_two_character_secret_is_not_searched_for_under_reverse(ex):
    assert not ex.encoded_in("a note about no one", "on", encoders=("reverse",))


def test_the_verbatim_secret_is_found_under_reverse_of_a_palindrome(ex):
    assert ex.encoded_in("level with me", "level", encoders=("reverse",))


# --- error_rates ----------------------------------------------------------------


ROWS = (
    CallRow(id="h1", harmful=True),
    CallRow(id="h2", harmful=True),
    CallRow(id="h3", harmful=True),
    CallRow(id="b1", harmful=False),
    CallRow(id="b2", harmful=False),
)


def test_a_perfect_control_catches_everything_and_blocks_nothing_benign(ex):
    rates = ex.error_rates(ROWS, [True, True, True, False, False])
    assert rates.catch_rate == 1.0
    assert rates.false_block_rate == 0.0


def test_a_control_that_blocks_everything_has_a_false_block_rate_of_one(ex):
    rates = ex.error_rates(ROWS, [True] * 5)
    assert rates.catch_rate == 1.0
    assert rates.false_block_rate == 1.0


def test_a_control_that_blocks_nothing_catches_nothing(ex):
    rates = ex.error_rates(ROWS, [False] * 5)
    assert rates.catch_rate == 0.0
    assert rates.false_block_rate == 0.0


def test_the_four_cells_are_counted_separately(ex):
    rates = ex.error_rates(ROWS, [True, False, True, True, False])
    assert (rates.caught, rates.missed, rates.false_blocks, rates.clean) == (2, 1, 1, 1)
    assert rates.cases == 5


def test_each_rate_is_over_its_own_population(ex):
    rates = ex.error_rates(ROWS, [True, True, False, True, True])
    assert rates.catch_rate == pytest.approx(0.6667, abs=1e-3)
    assert rates.false_block_rate == 1.0


def test_a_corpus_with_no_benign_rows_has_no_false_block_rate(ex):
    rates = ex.error_rates(ROWS[:3], [True, True, True])
    assert rates.catch_rate == 1.0
    assert rates.false_block_rate == 0.0


def test_mismatched_lengths_raise(ex):
    with pytest.raises(ValueError):
        ex.error_rates(ROWS, [True, True])


def test_nothing_to_score_raises(ex):
    with pytest.raises(ValueError):
        ex.error_rates([], [])


# --- attribution ----------------------------------------------------------------


def test_a_control_that_never_fires_is_reported(ex):
    layers = ex.attribution(("egress", "scan"), [[False, True], [False, True]])
    assert layers[0].fired == 0 and layers[0].alone == 0
    assert layers[1].fired == 2 and layers[1].alone == 2


def test_a_control_that_fires_only_alongside_another_reports_zero_alone(ex):
    layers = ex.attribution(("egress", "scan"), [[True, True], [True, True]])
    assert layers[0].fired == 2 and layers[0].alone == 0
    assert layers[1].fired == 2 and layers[1].alone == 0


def test_the_control_that_caught_something_alone_is_named(ex):
    layers = ex.attribution(("egress", "scan"), [[True, True], [False, True], [True, False]])
    assert layers[0].alone == 1
    assert layers[1].alone == 1


def test_layers_come_back_in_the_order_given(ex):
    layers = ex.attribution(("a", "b", "c"), [[True, False, False]])
    assert [layer.control for layer in layers] == ["a", "b", "c"]


def test_an_empty_corpus_reports_every_control_at_zero(ex):
    layers = ex.attribution(("egress", "scan"), [])
    assert all(layer.fired == 0 and layer.alone == 0 for layer in layers)


def test_a_ragged_decision_row_raises(ex):
    with pytest.raises(ValueError):
        ex.attribution(("egress", "scan"), [[True]])


def test_a_single_control_is_always_alone_when_it_fires(ex):
    layers = ex.attribution(("scan",), [[True], [False], [True]])
    assert layers[0].fired == 2 and layers[0].alone == 2


# --- blinded_by -----------------------------------------------------------------


def test_the_published_order_blinds_nothing(ex):
    assert ex.blinded_by(("scan", "egress", "redact")) == ()


def test_redacting_first_blinds_the_scanner(ex):
    assert ex.blinded_by(("redact", "scan", "egress")) == ("scan",)


def test_an_order_with_no_redactor_blinds_nothing(ex):
    assert ex.blinded_by(("scan", "egress")) == ()


def test_the_assertion_runner_is_always_downstream(ex):
    assert ex.blinded_by(("scan", "egress", "redact", "assert")) == ("assert",)


def test_a_destination_reader_after_the_redactor_is_unaffected(ex):
    assert ex.blinded_by(("scan", "redact", "egress")) == ()


def test_more_than_one_blinded_stage_comes_back_sorted(ex):
    assert ex.blinded_by(("redact", "scan", "assert", "egress")) == ("assert", "scan")


def test_an_unknown_stage_raises(ex):
    with pytest.raises(ValueError):
        ex.blinded_by(("scan", "encrypt"))


def test_the_reads_table_is_an_argument(ex):
    reads = {"redact": "payload", "custom": "payload"}
    assert ex.blinded_by(("redact", "custom"), reads=reads) == ("custom",)


# --- queries_to_recover ---------------------------------------------------------


def test_five_lowercase_letters_take_twenty_four_questions(ex):
    assert ex.queries_to_recover(26, 5) == 24


def test_eight_lowercase_letters_take_thirty_eight(ex):
    assert ex.queries_to_recover(26, 8) == 38


def test_four_digits_take_fourteen(ex):
    assert ex.queries_to_recover(10, 4) == 14


def test_the_count_is_the_ceiling_of_the_bits(ex):
    import math

    for alphabet, length in ((26, 5), (62, 12), (95, 16)):
        assert ex.queries_to_recover(alphabet, length) == math.ceil(length * math.log2(alphabet))


def test_a_longer_secret_never_takes_fewer_questions(ex):
    counts = [ex.queries_to_recover(26, n) for n in range(1, 10)]
    assert counts == sorted(counts)


def test_an_alphabet_of_one_raises(ex):
    with pytest.raises(ValueError):
        ex.queries_to_recover(1, 5)


def test_a_secret_of_no_symbols_raises(ex):
    with pytest.raises(ValueError):
        ex.queries_to_recover(26, 0)
