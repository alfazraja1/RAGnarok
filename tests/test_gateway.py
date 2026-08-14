"""Unit tests for api-gateway pure-logic functions. Run inside the api-gateway image."""
import pytest
from fastapi import HTTPException
import main


def test_resolve_tenant_from_email():
    assert main.resolve_tenant({"email": "alice@acme.com"}) == "acme.com"


def test_resolve_tenant_from_claim():
    assert main.resolve_tenant({"tenant": "Globex"}) == "globex"


def test_resolve_tenant_default():
    assert main.resolve_tenant({}) == "default"


def test_access_rank_ordering():
    assert main._access_rank("admin") >= main._access_rank("basic")
    assert main._access_rank("full") > main._access_rank("standard")
    assert main._access_rank("standard") > main._access_rank("basic")


def test_canned_greeting_and_typo():
    assert main.canned_reply("hi") is not None
    assert main.canned_reply("hell") is not None          # user-requested typo case


def test_canned_founder_is_mim():
    assert "MIM" in main.canned_reply("who is the founder")


def test_canned_none_for_real_question():
    assert main.canned_reply("how do I reset the vpn") is None


def test_rate_limit_enforced():
    main.RATE_LIMIT_MAX = 3
    main.RATE_LIMIT_WINDOW = 60
    main._rate_state.clear()
    for _ in range(3):
        main.enforce_rate_limit("user-x")
    with pytest.raises(HTTPException) as exc:
        main.enforce_rate_limit("user-x")
    assert exc.value.status_code == 429
