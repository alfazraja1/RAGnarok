"""Tests for the organisation admin model. Run inside the api-gateway image."""
import pytest
from fastapi import HTTPException
import main

SUPER = {"realm_access": {"roles": ["super_admin", "admin", "user"]}, "email": "admin@ragnarok.local"}
ORG_A = {"realm_access": {"roles": ["org_admin", "admin", "user"]}, "email": "a@acme.com"}
ORG_B = {"realm_access": {"roles": ["org_admin", "admin", "user"]}, "email": "b@globex.com"}
MEMBER = {"realm_access": {"roles": ["user"]}, "email": "jo@acme.com"}


def kc(org, email=None):
    """A Keycloak user representation tagged with an organisation."""
    return {"attributes": {"tenant": [org]}, "email": email or f"x@{org}"}


# ── role extraction ───────────────────────────────────────────
def test_super_admin_is_not_org_admin():
    i = main.extract_user_info(SUPER)
    assert i["is_super_admin"] and not i["is_org_admin"] and i["access_level"] == "admin"


def test_org_admin_flags():
    i = main.extract_user_info(ORG_A)
    assert i["is_org_admin"] and not i["is_super_admin"]
    assert i["access_level"] == "admin" and i["tenant_id"] == "acme.com"


def test_member_is_not_admin():
    i = main.extract_user_info(MEMBER)
    assert not i["is_super_admin"] and not i["is_org_admin"]
    assert i["access_level"] == "user"


def test_tenant_claim_beats_email_domain():
    i = main.extract_user_info({"realm_access": {"roles": ["user"]}, "email": "x@mail.com", "tenant": "Acme"})
    assert i["tenant_id"] == "acme"


# ── organisation resolution for Keycloak users ────────────────
def test_org_from_attribute_and_email():
    assert main._kc_user_org(kc("acme.com")) == "acme.com"
    assert main._kc_user_org({"email": "z@globex.com"}) == "globex.com"
    assert main._kc_user_org({}) == "default"


def test_username_namespaced_per_organisation():
    """The same person-name must be usable in several organisations."""
    assert main.qualified_username("john", "acme.com") == "john@acme.com"
    assert main.qualified_username("john", "alfatech.com") == "john@alfatech.com"
    assert main.qualified_username("John", "acme.com") == "john@acme.com"
    # already-qualified names are left alone
    assert main.qualified_username("john@acme.com", "acme.com") == "john@acme.com"


def test_display_username_strips_organisation():
    assert main.display_username("john@alfatech.com", "alfatech.com") == "john"
    # plain legacy usernames are untouched
    assert main.display_username("admin", "ragnarok.local") == "admin"
    # a suffix that isn't the org stays visible
    assert main.display_username("john@other.com", "acme.com") == "john@other.com"


def test_role_collapsing():
    assert main._role_from_names(["super_admin", "admin"]) == main.SUPER_ADMIN_ROLE
    assert main._role_from_names(["org_admin", "user"]) == main.ORG_ADMIN_ROLE
    assert main._role_from_names(["admin"]) == main.ORG_ADMIN_ROLE  # legacy
    assert main._role_from_names(["user"]) == "user"


# ── who may manage whom ───────────────────────────────────────
def test_super_admin_may_manage_org_admin():
    main.assert_can_manage(main.extract_user_info(SUPER), kc("acme.com"), main.ORG_ADMIN_ROLE)


def test_super_admin_may_not_manage_regular_user():
    with pytest.raises(HTTPException) as e:
        main.assert_can_manage(main.extract_user_info(SUPER), kc("acme.com"), "user")
    assert e.value.status_code == 403


def test_org_admin_may_manage_own_org_member():
    main.assert_can_manage(main.extract_user_info(ORG_A), kc("acme.com"), "user")


def test_org_admin_isolated_from_other_org():
    """The core isolation guarantee: cross-org targets are invisible (404)."""
    with pytest.raises(HTTPException) as e:
        main.assert_can_manage(main.extract_user_info(ORG_A), kc("globex.com"), "user")
    assert e.value.status_code == 404

    with pytest.raises(HTTPException) as e:
        main.assert_can_manage(main.extract_user_info(ORG_B), kc("acme.com"), main.ORG_ADMIN_ROLE)
    assert e.value.status_code == 404


def test_org_admin_cannot_touch_super_admin():
    with pytest.raises(HTTPException) as e:
        main.assert_can_manage(main.extract_user_info(ORG_A), kc("ragnarok.local"), main.SUPER_ADMIN_ROLE)
    assert e.value.status_code == 404
