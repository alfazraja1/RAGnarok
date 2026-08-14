"""RAGnarok API Gateway — routes requests to downstream microservices."""

import asyncio
import base64
import logging
import os
import re
import time
import uuid
from typing import Optional

logger = logging.getLogger("api-gateway")
logging.basicConfig(level=logging.INFO)

import httpx
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request, Response, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from jose import jwt, JWTError

app = FastAPI(title="RAGnarok API Gateway", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Service URLs
DOCUMENT_SERVICE = os.getenv("DOCUMENT_SERVICE_URL", "http://localhost:8001")
CHUNKING_SERVICE = os.getenv("CHUNKING_SERVICE_URL", "http://localhost:8002")
EMBEDDING_SERVICE = os.getenv("EMBEDDING_SERVICE_URL", "http://localhost:8003")
RETRIEVAL_SERVICE = os.getenv("RETRIEVAL_SERVICE_URL", "http://localhost:8004")
LLM_SERVICE = os.getenv("LLM_SERVICE_URL", "http://localhost:8005")
CITATION_SERVICE = os.getenv("CITATION_SERVICE_URL", "http://localhost:8006")
EXPLANATION_SERVICE = os.getenv("EXPLANATION_SERVICE_URL", "http://localhost:8007")
CONFIDENCE_SERVICE = os.getenv("CONFIDENCE_SERVICE_URL", "http://localhost:8008")
FEEDBACK_SERVICE = os.getenv("FEEDBACK_SERVICE_URL", "http://localhost:8009")
AUDIT_SERVICE = os.getenv("AUDIT_SERVICE_URL", "http://localhost:8010")
KEYCLOAK_URL = os.getenv("KEYCLOAK_URL", "http://localhost:8080")
KEYCLOAK_REALM = os.getenv("KEYCLOAK_REALM", "ragnarok")
KEYCLOAK_ADMIN = os.getenv("KEYCLOAK_ADMIN", "admin")
KEYCLOAK_ADMIN_PASSWORD = os.getenv("KEYCLOAK_ADMIN_PASSWORD", "admin123")

# ─── Assistant persona / small-talk (configurable, no model retraining) ──────
# These control the canned replies for greetings and "who are you / founder"
# questions. Override them via environment variables to customize.
# os.getenv(..) or default → treats an unset OR empty env var as "use default"
# (docker-compose passes "" when the .env value is absent).
ASSISTANT_NAME = os.getenv("ASSISTANT_NAME") or "RAGnarok"
GREETING_MESSAGE = os.getenv("GREETING_MESSAGE") or (
    "Hello! 👋 How can I help you today? Ask me anything about your "
    "organization's documents and I'll answer with sources and citations."
)
ASSISTANT_ABOUT = os.getenv("ASSISTANT_ABOUT") or (
    f"I'm {ASSISTANT_NAME}, an enterprise knowledge assistant. I answer your "
    "questions using your organization's documents and provide inline "
    "citations, confidence scores, and explanations so you can trust and "
    "verify every answer."
)
ASSISTANT_FOUNDER = os.getenv("ASSISTANT_FOUNDER") or (
    f"{ASSISTANT_NAME} was founded by MIM."
)
QUERY_TIMEOUT_SECONDS = float(os.getenv("QUERY_TIMEOUT_SECONDS", "300"))

# Jira Integration settings
JIRA_URL = os.getenv("JIRA_URL")
JIRA_AUTH_METHOD = os.getenv("JIRA_AUTH_METHOD", "basic")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")
JIRA_SYNC_JQL = os.getenv("JIRA_SYNC_JQL", "project = 'RAG'")

# Confluence Integration settings
CONFLUENCE_URL = os.getenv("CONFLUENCE_URL")
if not CONFLUENCE_URL and JIRA_URL:
    CONFLUENCE_URL = JIRA_URL.rstrip('/') + '/wiki'
CONFLUENCE_EMAIL = os.getenv("CONFLUENCE_EMAIL") or JIRA_EMAIL
CONFLUENCE_API_TOKEN = os.getenv("CONFLUENCE_API_TOKEN") or JIRA_API_TOKEN
CONFLUENCE_SPACE_KEY = os.getenv("CONFLUENCE_SPACE_KEY")


def get_confluence_headers() -> dict:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json"
    }
    email = CONFLUENCE_EMAIL
    token = CONFLUENCE_API_TOKEN
    if not token:
        return headers
    
    cred = f"{email}:{token}"
    encoded = base64.b64encode(cred.encode("utf-8")).decode("utf-8")
    headers["Authorization"] = f"Basic {encoded}"
    return headers


def clean_confluence_html(html: str) -> str:
    if not html:
        return ""
    # Strip macro elements
    html = re.sub(r'<ac:structured-macro[^>]*>.*?</ac:structured-macro>', '', html, flags=re.DOTALL)
    html = re.sub(r'<ac:[^>]*>.*?</ac:[^>]*>', '', html, flags=re.DOTALL)
    html = re.sub(r'<ac:[^>]*/>', '', html)
    # Strip HTML tags
    html = re.sub(r'<[^>]+>', ' ', html)
    # Clean whitespace
    html = re.sub(r'\s+', ' ', html)
    # Decode common HTML entities
    html = html.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&nbsp;", " ")
    return html.strip()



def get_jira_headers() -> dict:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json"
    }
    if not JIRA_API_TOKEN:
        return headers

    if JIRA_AUTH_METHOD == "basic" and JIRA_EMAIL:
        cred = f"{JIRA_EMAIL}:{JIRA_API_TOKEN}"
        encoded = base64.b64encode(cred.encode("utf-8")).decode("utf-8")
        headers["Authorization"] = f"Basic {encoded}"
    else:
        headers["Authorization"] = f"Bearer {JIRA_API_TOKEN}"

    return headers


def extract_adf_text(node) -> str:
    if not node:
        return ""
    if isinstance(node, dict):
        if node.get("type") == "text" and "text" in node:
            return node["text"]
        text_parts = []
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                text_parts.append(extract_adf_text(v))
        return "".join(text_parts)
    elif isinstance(node, list):
        return "".join(extract_adf_text(item) for item in node)
    return ""

_jwks_cache: dict = {}
_jwks_fetched_at: float = 0.0
JWKS_TTL_SECONDS = float(os.getenv("JWKS_TTL_SECONDS", "3600"))


async def get_keycloak_public_key(force_refresh: bool = False):
    """Fetch (and cache with TTL) the Keycloak JWKS used to verify tokens."""
    global _jwks_cache, _jwks_fetched_at
    now = time.time()
    if not force_refresh and _jwks_cache and (now - _jwks_fetched_at) < JWKS_TTL_SECONDS:
        return _jwks_cache
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(
                f"{KEYCLOAK_URL}/realms/{KEYCLOAK_REALM}/protocol/openid-connect/certs",
                timeout=10.0,
            )
            if resp.status_code == 200:
                _jwks_cache = resp.json()
                _jwks_fetched_at = now
        except Exception as e:
            logger.warning(f"JWKS fetch failed: {e}")
    # Return whatever we have (possibly stale); caller fails closed if empty.
    return _jwks_cache or None


def _find_signing_key(jwks: dict, token: str):
    kid = jwt.get_unverified_header(token).get("kid")
    return next((k for k in (jwks or {}).get("keys", []) if k.get("kid") == kid), None)


async def validate_token(request: Request) -> dict:
    """Validate a JWT from the Authorization header. Fails closed — an
    unverifiable token is NEVER accepted (no insecure dev fallback)."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = auth_header.split(" ", 1)[1]
    jwks = await get_keycloak_public_key()
    if not jwks:
        # Cannot verify → refuse. Do not decode unverified tokens.
        raise HTTPException(status_code=503, detail="Authentication service unavailable; cannot verify token")

    try:
        key = _find_signing_key(jwks, token)
        if not key:
            # Signing keys may have rotated — refresh once and retry.
            jwks = await get_keycloak_public_key(force_refresh=True)
            key = _find_signing_key(jwks, token) if jwks else None
        if not key:
            raise HTTPException(status_code=401, detail="Token signing key not found")

        payload = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience="account",
            options={"verify_aud": False},
        )
        return payload
    except HTTPException:
        raise
    except JWTError as e:
        raise HTTPException(status_code=401, detail=f"Token validation failed: {str(e)}")


def resolve_tenant(token_payload: dict) -> str:
    """Determine a user's tenant for isolation.

    Priority: explicit `tenant` claim → email domain → 'default'. This lets you
    run one deployment for many orgs where each org's users only see their data.
    """
    claim = token_payload.get("tenant") or token_payload.get("tenant_id")
    if claim:
        return str(claim).strip().lower()
    email = token_payload.get("email", "") or ""
    if "@" in email:
        return email.split("@", 1)[1].strip().lower()
    return "default"


# ─── Organisation admin model ────────────────────────────────
# super_admin → platform owner. May ONLY manage organisation admins.
# org_admin   → organisation admin. Hard-isolated to their own organisation:
#               may only see/manage members of that organisation.
# user        → regular member of an organisation.
# The legacy "admin" realm role is treated as an organisation admin so existing
# accounts keep working.
SUPER_ADMIN_ROLE = "super_admin"
ORG_ADMIN_ROLE = "org_admin"
BOOTSTRAP_SUPER_ADMIN = os.getenv("BOOTSTRAP_SUPER_ADMIN", "admin")


def extract_user_info(token_payload: dict) -> dict:
    """Extract user info from token payload."""
    realm_roles = token_payload.get("realm_access", {}).get("roles", [])
    is_super_admin = SUPER_ADMIN_ROLE in realm_roles
    # A super admin is a platform role, not an organisation role.
    is_org_admin = (ORG_ADMIN_ROLE in realm_roles or "admin" in realm_roles) and not is_super_admin
    access_level = "admin" if (is_super_admin or is_org_admin) else "user"
    return {
        "user_id": token_payload.get("sub", "anonymous"),
        "username": token_payload.get("preferred_username", "anonymous"),
        "email": token_payload.get("email", ""),
        "roles": realm_roles,
        "access_level": access_level,
        "is_super_admin": is_super_admin,
        "is_org_admin": is_org_admin,
        "tenant_id": resolve_tenant(token_payload),
    }


# ─── RBAC access hierarchy (must match retrieval-service) ─────
ACCESS_HIERARCHY = {
    "basic": 1, "standard": 2, "elevated": 3, "extended": 4,
    "full": 5, "admin": 5, "user": 2,
}


def _access_rank(level: str) -> int:
    return ACCESS_HIERARCHY.get((level or "basic").lower(), 1)


# ─── Simple per-user rate limiting (fixed window, in-process) ─
RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MAX", "30"))          # requests
RATE_LIMIT_WINDOW = float(os.getenv("RATE_LIMIT_WINDOW", "60"))  # seconds
_rate_state: dict = {}

# Retention automation: how often (seconds) to auto-expire documents past their
# retention. 0 disables the scheduler (manual sweep endpoint still works).
RETENTION_SWEEP_INTERVAL = int(os.getenv("RETENTION_SWEEP_INTERVAL", "0"))


def enforce_rate_limit(user_id: str):
    """Raise 429 if the user exceeded RATE_LIMIT_MAX requests in the window."""
    now = time.time()
    window_start, count = _rate_state.get(user_id, (now, 0))
    if now - window_start >= RATE_LIMIT_WINDOW:
        window_start, count = now, 0
    count += 1
    _rate_state[user_id] = (window_start, count)
    if count > RATE_LIMIT_MAX:
        retry_after = int(RATE_LIMIT_WINDOW - (now - window_start)) + 1
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_MAX}/{int(RATE_LIMIT_WINDOW)}s). Retry in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


# ─── Models ──────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    filters: Optional[dict] = None
    options: Optional[dict] = None


class FeedbackRequest(BaseModel):
    query_id: Optional[str] = None
    query_text: Optional[str] = None
    rating: int = Field(ge=1, le=5)
    comment: Optional[str] = None
    correction: Optional[str] = None


class EscalationRequest(BaseModel):
    query_id: str
    reason: Optional[str] = None


class ResolveEscalationRequest(BaseModel):
    resolution: Optional[str] = None


class URLIngestRequest(BaseModel):
    url: str
    department: str = "general"
    access_level: str = "basic"
    classification: str = "internal"
    retention_days: Optional[int] = None


class OnboardUserRequest(BaseModel):
    username: str
    # Optional — defaults to <username>@<organisation>.
    email: Optional[str] = None
    password: str
    role: str = "user"
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    # Organisation (tenant) the account belongs to. Required when a super admin
    # creates an organisation admin; ignored (forced to the actor's own org)
    # when an organisation admin creates a member.
    organisation: Optional[str] = None


class UpdatePasswordRequest(BaseModel):
    password: str


class JiraSyncRequest(BaseModel):
    jql: Optional[str] = None


class ConfluenceSyncRequest(BaseModel):
    space: Optional[str] = None


class SessionUpsertRequest(BaseModel):
    title: Optional[str] = "New Chat"
    messages: Optional[list] = []



def require_admin(token_payload: dict) -> dict:
    user = extract_user_info(token_payload)
    if user["access_level"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def require_org_admin(token_payload: dict) -> dict:
    """Knowledge-base management belongs to organisation admins.

    A super admin is a platform role — it manages organisation admins, not any
    organisation's documents — so it is deliberately excluded here.
    """
    user = extract_user_info(token_payload)
    if not user["is_org_admin"]:
        raise HTTPException(
            status_code=403,
            detail="Only organisation admins can manage documents",
        )
    return user


# ─── Keycloak admin helpers (organisation-aware user management) ─────────────
async def _kc_admin_token(client: httpx.AsyncClient) -> str:
    """Authenticate against Keycloak's admin API."""
    try:
        resp = await client.post(
            f"{KEYCLOAK_URL}/realms/master/protocol/openid-connect/token",
            data={
                "client_id": "admin-cli",
                "grant_type": "password",
                "username": KEYCLOAK_ADMIN,
                "password": KEYCLOAK_ADMIN_PASSWORD,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Keycloak Admin authentication error: {e}")
    if resp.status_code != 200:
        raise HTTPException(status_code=500, detail="Failed to authenticate with Keycloak admin client")
    return resp.json()["access_token"]


def _kc_user_org(kc_user: dict) -> str:
    """Organisation of a Keycloak user: `tenant` attribute → email domain → default."""
    attrs = kc_user.get("attributes") or {}
    values = attrs.get("tenant") or []
    if values and str(values[0]).strip():
        return str(values[0]).strip().lower()
    email = kc_user.get("email") or ""
    if "@" in email:
        return email.split("@", 1)[1].strip().lower()
    return "default"


def qualified_username(username: str, organisation: str) -> str:
    """Namespace a username by organisation.

    Keycloak usernames are unique per *realm*, but every organisation shares one
    realm here — so without this, creating "john" for alfatech.com would collide
    with an existing "john" in acme.com. Storing "john@alfatech.com" lets the
    same name exist in any number of organisations.
    """
    name = (username or "").strip().lower()
    if not name:
        return name
    if "@" in name:  # already qualified (or an email was supplied)
        return name
    return f"{name}@{organisation}"


def display_username(kc_username: str, organisation: str) -> str:
    """Strip the organisation suffix so the UI shows the short name."""
    if not kc_username:
        return kc_username
    suffix = f"@{organisation}"
    if organisation and kc_username.lower().endswith(suffix):
        return kc_username[: -len(suffix)]
    return kc_username


def _role_from_names(role_names) -> str:
    """Collapse Keycloak realm roles into this app's role model."""
    if SUPER_ADMIN_ROLE in role_names:
        return SUPER_ADMIN_ROLE
    if ORG_ADMIN_ROLE in role_names or "admin" in role_names:
        return ORG_ADMIN_ROLE
    if "user" in role_names:
        return "user"
    return "none"


async def _kc_fetch_user(client: httpx.AsyncClient, admin_token: str, user_id: str) -> tuple[dict, str]:
    """Fetch a Keycloak user plus its collapsed role."""
    headers = {"Authorization": f"Bearer {admin_token}"}
    user_resp = await client.get(
        f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{user_id}", headers=headers
    )
    if user_resp.status_code != 200:
        raise HTTPException(status_code=404, detail="User not found")
    kc_user = user_resp.json()
    roles_resp = await client.get(
        f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{user_id}/role-mappings/realm/composite",
        headers=headers,
    )
    names = [r["name"] for r in roles_resp.json()] if roles_resp.status_code == 200 else []
    return kc_user, _role_from_names(names)


def assert_can_manage(actor: dict, target_user: dict, target_role: str) -> None:
    """Enforce who may administer whom.

    * super admin → organisation admins only (never regular users).
    * organisation admin → only accounts inside their own organisation, and
      never a platform super admin.

    Cross-organisation targets return 404 rather than 403 so an organisation
    admin cannot probe for the existence of accounts in another organisation.
    """
    if actor["is_super_admin"]:
        if target_role != ORG_ADMIN_ROLE:
            raise HTTPException(
                status_code=403,
                detail="Super admin can only manage organisation admins",
            )
        return

    if target_role == SUPER_ADMIN_ROLE:
        raise HTTPException(status_code=404, detail="User not found")
    if _kc_user_org(target_user) != actor["tenant_id"]:
        raise HTTPException(status_code=404, detail="User not found")


@app.on_event("startup")
async def _bootstrap_org_admin_model():
    """Best-effort Keycloak bootstrap for the organisation admin model:

    1. create the `super_admin` / `org_admin` realm roles if missing,
    2. promote the default admin account to `super_admin`,
    3. add a `tenant` protocol mapper so the organisation travels in the JWT
       (letting organisations be arbitrary names, not just email domains).

    Every step is optional — if Keycloak is unreachable the app still runs and
    tenant resolution falls back to the email domain.
    """
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            admin_token = await _kc_admin_token(client)
            headers = {"Authorization": f"Bearer {admin_token}"}

            # 1. Ensure realm roles exist
            roles_resp = await client.get(
                f"{KEYCLOAK_URL}/admin/realms/ragnarok/roles", headers=headers
            )
            existing = {r["name"] for r in roles_resp.json()} if roles_resp.status_code == 200 else set()
            for role_name, desc in (
                (SUPER_ADMIN_ROLE, "Platform admin: manages organisation admins only"),
                (ORG_ADMIN_ROLE, "Organisation admin: manages members of one organisation"),
            ):
                if role_name not in existing:
                    await client.post(
                        f"{KEYCLOAK_URL}/admin/realms/ragnarok/roles",
                        headers=headers,
                        json={"name": role_name, "description": desc},
                    )

            # 2. Promote the bootstrap admin to super_admin
            search = await client.get(
                f"{KEYCLOAK_URL}/admin/realms/ragnarok/users",
                headers=headers,
                params={"username": BOOTSTRAP_SUPER_ADMIN, "exact": "true"},
            )
            if search.status_code == 200 and search.json():
                boot_id = search.json()[0]["id"]
                roles_resp = await client.get(
                    f"{KEYCLOAK_URL}/admin/realms/ragnarok/roles", headers=headers
                )
                super_role = next(
                    (r for r in roles_resp.json() if r["name"] == SUPER_ADMIN_ROLE), None
                ) if roles_resp.status_code == 200 else None
                if super_role:
                    await client.post(
                        f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{boot_id}/role-mappings/realm",
                        headers=headers,
                        json=[super_role],
                    )
                    logger.info(f"Bootstrap: '{BOOTSTRAP_SUPER_ADMIN}' has the {SUPER_ADMIN_ROLE} role")

            # 2b. Keycloak 24+ drops "unmanaged" user attributes by default,
            #     which would silently discard our `tenant` tag. Allow admins
            #     to manage them so the organisation actually persists.
            try:
                profile_resp = await client.get(
                    f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/profile", headers=headers
                )
                if profile_resp.status_code == 200:
                    profile = profile_resp.json()
                    if profile.get("unmanagedAttributePolicy") != "ADMIN_EDIT":
                        profile["unmanagedAttributePolicy"] = "ADMIN_EDIT"
                        await client.put(
                            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/profile",
                            headers=headers,
                            json=profile,
                        )
                        logger.info("Bootstrap: enabled unmanaged user attributes (tenant tagging)")
            except Exception as e:
                logger.warning(f"Could not enable unmanaged attributes: {e}")

            # 3. Ensure the `tenant` claim mapper exists on the app client
            clients_resp = await client.get(
                f"{KEYCLOAK_URL}/admin/realms/ragnarok/clients",
                headers=headers,
                params={"clientId": "ragnarok-app"},
            )
            if clients_resp.status_code == 200 and clients_resp.json():
                cid = clients_resp.json()[0]["id"]
                mappers = await client.get(
                    f"{KEYCLOAK_URL}/admin/realms/ragnarok/clients/{cid}/protocol-mappers/models",
                    headers=headers,
                )
                names = {m["name"] for m in mappers.json()} if mappers.status_code == 200 else set()
                if "tenant" not in names:
                    await client.post(
                        f"{KEYCLOAK_URL}/admin/realms/ragnarok/clients/{cid}/protocol-mappers/models",
                        headers=headers,
                        json={
                            "name": "tenant",
                            "protocol": "openid-connect",
                            "protocolMapper": "oidc-usermodel-attribute-mapper",
                            "config": {
                                "user.attribute": "tenant",
                                "claim.name": "tenant",
                                "jsonType.label": "String",
                                "id.token.claim": "true",
                                "access.token.claim": "true",
                                "userinfo.token.claim": "true",
                            },
                        },
                    )
                    logger.info("Bootstrap: added `tenant` claim mapper to ragnarok-app client")
    except Exception as e:
        logger.warning(f"Organisation admin bootstrap skipped: {e}")


# ─── Endpoints ───────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "api-gateway"}


@app.get("/api/v1/services/health")
async def services_health(token_payload: dict = Depends(validate_token)):
    """Aggregate real-time health of every downstream service."""
    require_admin(token_payload)

    SERVICES = [
        {"name": "api-gateway",         "url": "http://localhost:8000",       "role": "Core"},
        {"name": "document-service",     "url": DOCUMENT_SERVICE,             "role": "Storage"},
        {"name": "chunking-service",     "url": CHUNKING_SERVICE,             "role": "Processing"},
        {"name": "embedding-service",    "url": EMBEDDING_SERVICE,            "role": "ML"},
        {"name": "retrieval-service",    "url": RETRIEVAL_SERVICE,            "role": "ML"},
        {"name": "llm-service",          "url": LLM_SERVICE,                  "role": "ML"},
        {"name": "citation-service",     "url": CITATION_SERVICE,             "role": "Processing"},
        {"name": "explanation-service",  "url": EXPLANATION_SERVICE,          "role": "Processing"},
        {"name": "confidence-service",   "url": CONFIDENCE_SERVICE,           "role": "Processing"},
        {"name": "feedback-service",     "url": FEEDBACK_SERVICE,             "role": "Data"},
        {"name": "audit-service",        "url": AUDIT_SERVICE,                "role": "Data"},
        {"name": "keycloak",             "url": f"{KEYCLOAK_URL}/realms/{KEYCLOAK_REALM}/.well-known/openid-configuration", "role": "Auth"},
    ]

    async def ping(svc: dict) -> dict:
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                # Keycloak: full URL is already in svc["url"]; others get /health appended
                full_url = svc["url"] if svc["name"] == "keycloak" else f"{svc['url']}/health"
                resp = await client.get(full_url)
            latency_ms = round((time.time() - t0) * 1000)
            if resp.status_code == 200:
                body = resp.json()
                return {
                    "name": svc["name"],
                    "role": svc["role"],
                    "status": "UP",
                    "latency_ms": latency_ms,
                    "detail": body.get("status", "ok"),
                }
            return {
                "name": svc["name"],
                "role": svc["role"],
                "status": "DEGRADED",
                "latency_ms": latency_ms,
                "detail": f"HTTP {resp.status_code}",
            }
        except Exception as exc:
            latency_ms = round((time.time() - t0) * 1000)
            return {
                "name": svc["name"],
                "role": svc["role"],
                "status": "DOWN",
                "latency_ms": latency_ms,
                "detail": str(exc)[:120],
            }

    results = await asyncio.gather(*[ping(s) for s in SERVICES])
    results = list(results)

    up    = sum(1 for r in results if r["status"] == "UP")
    down  = sum(1 for r in results if r["status"] == "DOWN")
    degraded = sum(1 for r in results if r["status"] == "DEGRADED")

    return {
        "services": results,
        "summary": {
            "total": len(results),
            "up": up,
            "down": down,
            "degraded": degraded,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }


_GREETING_WORDS = {
    "hi", "hii", "hiii", "hello", "helo", "hlo", "hell", "helloo", "hellow",
    "hallo", "hey", "heyy", "heya", "hola", "yo", "namaste", "namaskar",
    "greetings", "sup", "hiya", "hy", "hlw",
}
_IDENTITY_RE = re.compile(
    r"\b(who\s+are\s+you|what\s+are\s+you|who\s+r\s+u|introduce\s+yourself|"
    r"about\s+yourself|tell\s+me\s+about\s+you\b|tell\s+me\s+about\s+yourself|"
    r"what\s+can\s+you\s+do|what\s+do\s+you\s+do|who\s+is\s+this|"
    r"what\s+is\s+this\s+(bot|assistant|app|tool))\b"
)
_FOUNDER_RE = re.compile(
    r"\b(founder|who\s+made\s+you|who\s+created\s+you|who\s+built\s+you|"
    r"who\s+developed\s+you|who\s+owns\s+you|your\s+creator|your\s+developer|"
    r"who\s+is\s+behind)\b"
)


def canned_reply(query: str) -> Optional[str]:
    """Return a fixed answer for greetings / identity / founder questions.

    Handled here (before retrieval) so small-talk gets a friendly reply instead
    of the 'no relevant context found' RAG fallback. Returns None otherwise so
    the normal RAG pipeline runs.
    """
    q = query.strip().lower()
    words = re.sub(r"[^a-z0-9\s]", " ", q).split()
    # Pure greeting: a short message that starts with a greeting word.
    if words and words[0] in _GREETING_WORDS and len(words) <= 4:
        return GREETING_MESSAGE
    if _FOUNDER_RE.search(q):
        return ASSISTANT_FOUNDER
    if _IDENTITY_RE.search(q):
        return ASSISTANT_ABOUT
    return None


def _canned_response(request_id: str, start: float, answer: str) -> dict:
    """Wrap a canned answer in the standard /query response shape (no panels)."""
    return {
        "status": "success",
        "data": {
            "answer": answer,
            "citations": None,
            "confidence": None,
            "explanation": None,
        },
        "meta": {
            "request_id": request_id,
            "latency_ms": int((time.time() - start) * 1000),
            "model_used": "assistant",
        },
    }


@app.post("/api/v1/query")
async def query(req: QueryRequest, token_payload: dict = Depends(validate_token)):
    """Full RAG pipeline: retrieve → LLM → cite → explain → score → audit."""
    request_id = str(uuid.uuid4())
    start = time.time()
    user = extract_user_info(token_payload)
    enforce_rate_limit(user["user_id"])
    logger.info(f"[{request_id}] Query received from user '{user['username']}': {req.query[:100]}")

    # Answer greetings / identity / founder questions directly, before RAG.
    canned = canned_reply(req.query)
    if canned is not None:
        logger.info(f"[{request_id}] Answered with canned persona reply (no retrieval)")
        return _canned_response(request_id, start, canned)

    async with httpx.AsyncClient(timeout=QUERY_TIMEOUT_SECONDS) as client:
        # 1. Retrieve relevant chunks
        logger.info(f"[{request_id}] Step 1: Retrieving chunks from {RETRIEVAL_SERVICE}")
        retrieval_resp = await client.post(
            f"{RETRIEVAL_SERVICE}/retrieve",
            json={
                "query": req.query,
                "top_k": 3,
                "access_level": user["access_level"],
                "tenant_id": user["tenant_id"],
                "filters": req.filters,
            },
        )
        retrieval_data = retrieval_resp.json()
        chunks = retrieval_data.get("chunks", [])

        # Real-time Jira issue lookup
        jira_chunks = []
        if JIRA_URL:
            # Find matching keys in query e.g. TS0-1, RAG-123, PROJ-456, etc.
            issue_keys = list(set(re.findall(r'\b([A-Z][A-Z0-9]{1,9}-\d+)\b', req.query)))
            if issue_keys:
                clean_jira_url = JIRA_URL.rstrip('/')
                jira_headers = get_jira_headers()
                for key in issue_keys[:3]:  # Limit to 3 real-time lookups to avoid huge overhead
                    try:
                        # Try v3 first
                        issue_url = f"{clean_jira_url}/rest/api/3/issue/{key}"
                        params = {"fields": "summary,description,status,priority,assignee,reporter,comment,created"}
                        resp = await client.get(issue_url, headers=jira_headers, params=params)
                        if resp.status_code == 404:
                            # Try v2
                            issue_url = f"{clean_jira_url}/rest/api/2/issue/{key}"
                            resp = await client.get(issue_url, headers=jira_headers, params=params)

                        if resp.status_code == 200:
                            issue_data = resp.json()
                            fields = issue_data.get("fields", {})
                            summary = fields.get("summary", "No Summary")

                            desc_field = fields.get("description")
                            description = ""
                            if desc_field:
                                if isinstance(desc_field, dict) and "content" in desc_field:
                                    description = extract_adf_text(desc_field)
                                else:
                                    description = str(desc_field)
                            # Truncate description to avoid blowing up the LLM context
                            if len(description) > 500:
                                description = description[:500] + "..."

                            status = fields.get("status", {}).get("name", "Unknown")
                            priority = fields.get("priority", {}).get("name", "None")
                            assignee = fields.get("assignee", {}).get("displayName") if fields.get("assignee") else "Unassigned"
                            reporter = fields.get("reporter", {}).get("displayName") if fields.get("reporter") else "Unknown"
                            created = fields.get("created", "Unknown")

                            comments_data = fields.get("comment", {}).get("comments", [])
                            comments_text = ""
                            for c in comments_data[:3]:
                                author = c.get("author", {}).get("displayName", "User")
                                body = c.get("body")
                                comment_str = ""
                                if body:
                                    if isinstance(body, dict) and "content" in body:
                                        comment_str = extract_adf_text(body)
                                    else:
                                        comment_str = str(body)
                                if len(comment_str) > 200:
                                    comment_str = comment_str[:200] + "..."
                                comments_text += f"\n- *{author}*: {comment_str}"

                            ticket_md = f"""[LIVE JIRA DATA] Issue: {key}
Summary: {summary}
Status: {status}
Priority: {priority}
Assignee: {assignee}
Reporter: {reporter}
Created: {created}

Description:
{description}

Comments:
{comments_text if comments_text else "No comments."}"""

                            # Append as a mock chunk
                            jira_chunks.append({
                                "id": f"jira-{key}",
                                "chunk_text": ticket_md,
                                "document_id": f"jira-{key}",
                                "filename": f"jira-{key}.txt",
                                "chunk_index": 0,
                                "page_number": 1,
                                "section": "Jira Real-Time Status",
                                "relevance_score": 1.0
                            })
                    except Exception as e:
                        # Log error but don't fail the whole query
                        print(f"Jira real-time lookup failed for {key}: {str(e)}")
            else:
                # Check for general Jira keywords
                query_lower = req.query.lower()
                keywords = ["jira", "ticket", "issue", "task", "test-space-01", "ts0"]
                if any(kw in query_lower for kw in keywords):
                    try:
                        clean_jira_url = JIRA_URL.rstrip('/')
                        jira_headers = get_jira_headers()
                        search_url = f"{clean_jira_url}/rest/api/3/search/jql"
                        params = {
                            "jql": "project = 'TS0' ORDER BY updated DESC",
                            "fields": "summary,status,priority,assignee,reporter,created",
                            "maxResults": 10
                        }
                        resp = await client.get(search_url, headers=jira_headers, params=params)

                        # Fallbacks
                        if resp.status_code in (404, 410):
                            search_url = f"{clean_jira_url}/rest/api/3/search"
                            resp = await client.get(search_url, headers=jira_headers, params=params)
                        if resp.status_code in (404, 410):
                            search_url = f"{clean_jira_url}/rest/api/2/search"
                            resp = await client.get(search_url, headers=jira_headers, params=params)

                        if resp.status_code == 200:
                            data = resp.json()
                            issues = data.get("issues", [])
                            if issues:
                                # Format list of issues into a compact directory
                                issues_list = []
                                for issue in issues[:10]:
                                    key = issue.get("key")
                                    fields = issue.get("fields", {})
                                    summary = fields.get("summary", "No Summary")
                                    status = fields.get("status", {}).get("name", "Unknown")
                                    priority = fields.get("priority", {}).get("name", "None")
                                    assignee = fields.get("assignee", {}).get("displayName") if fields.get("assignee") else "Unassigned"
                                    reporter = fields.get("reporter", {}).get("displayName") if fields.get("reporter") else "Unknown"
                                    issues_list.append(
                                        f"- {key}: {summary} (Status: {status}, Assignee: {assignee}, Priority: {priority}, Reporter: {reporter})"
                                    )

                                directory_text = "[LIVE JIRA DATA] Active Issues in Project test-space-01 (TS0):\n" + "\n".join(issues_list)

                                jira_chunks.append({
                                    "id": "jira-project-directory",
                                    "chunk_text": directory_text,
                                    "document_id": "jira-project-directory",
                                    "filename": "jira-project-directory.txt",
                                    "chunk_index": 0,
                                    "page_number": 1,
                                    "section": "Jira Project Ticket Directory",
                                    "relevance_score": 1.0
                                })
                    except Exception as e:
                        print(f"Jira real-time project list lookup failed: {str(e)}")

        # Real-time Confluence page lookup
        confluence_chunks = []
        if CONFLUENCE_URL:
            query_lower = req.query.lower()
            confluence_keywords = ["confluence", "wiki", "page", "article", "documentation", "policy", "policies"]
            if any(kw in query_lower for kw in confluence_keywords):
                try:
                    clean_confluence_url = CONFLUENCE_URL.rstrip('/')
                    confluence_headers = get_confluence_headers()
                    
                    # Clean query for CQL and extract search terms
                    stop_words = {
                        "what", "is", "the", "according", "to", "confluence", "wiki", "page", "article", "documentation", "policy", "policies",
                        "can", "you", "tell", "please", "who", "where", "how", "why", "a", "an", "of", "in",
                        "on", "at", "for", "with", "by", "from", "up", "about", "into", "over", "after", "here",
                        "there", "when", "then", "their", "them", "these", "those", "this", "that", "and", "or",
                        "but", "if", "any", "all", "some", "any", "no", "not"
                    }
                    cleaned = re.sub(r'[^\w\s]', ' ', req.query.lower())
                    words = cleaned.split()
                    terms = [w for w in words if w not in stop_words]
                    
                    if terms:
                        cql = f'text ~ "{" ".join(terms)}"'
                    else:
                        cql = f'text ~ "{req.query.replace('"', '').replace('\\', '')}"'
                    
                    if CONFLUENCE_SPACE_KEY:
                        cql = f'space = "{CONFLUENCE_SPACE_KEY}" and ({cql})'
                    
                    search_url = f"{clean_confluence_url}/rest/api/content/search"
                    params = {
                        "cql": cql,
                        "limit": 3,
                        "expand": "space,body.storage"
                    }
                    resp = await client.get(search_url, headers=confluence_headers, params=params)
                    results = []
                    if resp.status_code == 200:
                        results = resp.json().get("results", [])
                        
                    # Fallback to OR CQL if AND returned 0 results
                    if not results and terms:
                        cql_or = " OR ".join([f'text ~ "{t}"' for t in terms])
                        if CONFLUENCE_SPACE_KEY:
                            cql_or = f'space = "{CONFLUENCE_SPACE_KEY}" and ({cql_or})'
                        params["cql"] = cql_or
                        resp = await client.get(search_url, headers=confluence_headers, params=params)
                        if resp.status_code == 200:
                            results = resp.json().get("results", [])

                    for r in results:
                        page_id = r.get("id")
                        title = r.get("title", "No Title")
                        space_info = r.get("space", {})
                        space_key_val = space_info.get("key", "Unknown")
                        space_name = space_info.get("name", "Unknown")
                        
                        body_storage = r.get("body", {}).get("storage", {}).get("value", "")
                        cleaned_body = clean_confluence_html(body_storage)
                        
                        page_md = f"""[LIVE CONFLUENCE DATA] Page: {title}
Space: {space_name} ({space_key_val})
ID: {page_id}

Content:
{cleaned_body}"""
                        
                        confluence_chunks.append({
                            "id": f"confluence-{page_id}",
                            "chunk_text": page_md,
                            "document_id": f"confluence-{page_id}",
                            "filename": f"confluence-{page_id}.txt",
                            "chunk_index": 0,
                            "page_number": 1,
                            "section": "Confluence Real-Time Status",
                            "relevance_score": 1.0
                        })
                except Exception as e:
                    print(f"Confluence real-time lookup failed: {str(e)}")

        chunks = jira_chunks + confluence_chunks + chunks

        if not chunks:
            latency_ms = int((time.time() - start) * 1000)
            return {
                "status": "success",
                "data": {
                    "answer": "I could not find any relevant document context for that question. Upload or select documents that contain the answer, then try again.",
                    "citations": [],
                    "confidence": {
                        "overall": 0,
                        "level": "LOW",
                        "breakdown": {
                            "retrieval_relevance": 0,
                            "context_coverage": 0,
                            "answer_coherence": 0,
                            "source_agreement": 0,
                        },
                    },
                    "explanation": {
                        "summary": "No matching chunks were retrieved, so no LLM answer was generated.",
                        "reasoning_steps": [
                            "The query was sent to the retrieval service.",
                            "The retrieval service returned no chunks available to this user's access level.",
                        ],
                        "sources_analyzed": 0,
                        "chunks_used": 0,
                        "avg_relevance": 0,
                        "model_used": "none",
                    },
                },
                "meta": {
                    "request_id": request_id,
                    "latency_ms": latency_ms,
                    "model_used": "none",
                },
            }

        # 2. Generate answer via LLM
        llm_resp = await client.post(
            f"{LLM_SERVICE}/generate",
            json={"query": req.query, "chunks": chunks},
        )
        llm_data = llm_resp.json()
        answer = llm_data.get("answer", "I could not generate an answer.")
        model_used = llm_data.get("model_used", "unknown")

        # 3-5. Citations, explanation and confidence only depend on the answer +
        # chunks, so run them concurrently instead of one after another.
        citation_resp, explanation_resp, confidence_resp = await asyncio.gather(
            client.post(
                f"{CITATION_SERVICE}/cite",
                json={"answer": answer, "chunks": chunks},
            ),
            client.post(
                f"{EXPLANATION_SERVICE}/explain",
                json={
                    "query": req.query,
                    "answer": answer,
                    "chunks": chunks,
                    "model_used": model_used,
                },
            ),
            client.post(
                f"{CONFIDENCE_SERVICE}/score",
                json={"query": req.query, "answer": answer, "chunks": chunks},
            ),
        )
        citation_data = citation_resp.json()
        explanation_data = explanation_resp.json()
        confidence_data = confidence_resp.json()

        latency_ms = int((time.time() - start) * 1000)

        # 6. Audit log (fire and forget)
        try:
            await client.post(
                f"{AUDIT_SERVICE}/log",
                json={
                    "user_id": user["user_id"],
                    "username": user["username"],
                    "tenant_id": user["tenant_id"],
                    "request_id": request_id,
                    "query_text": req.query,
                    "response_text": citation_data.get("cited_answer", answer),
                    "chunks_retrieved": chunks,
                    "confidence_score": confidence_data.get("overall", 0),
                    "confidence_level": confidence_data.get("level", "LOW"),
                    "latency_ms": latency_ms,
                    "model_used": model_used,
                },
            )
        except Exception:
            pass  # Non-critical

    return {
        "status": "success",
        "data": {
            "answer": citation_data.get("cited_answer", answer),
            "citations": citation_data.get("citations", []),
            "confidence": confidence_data,
            "explanation": explanation_data,
        },
        "meta": {
            "request_id": request_id,
            "latency_ms": latency_ms,
            "model_used": model_used,
        },
    }


@app.post("/api/v1/upload")
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form("general"),
    access_level: str = Form("basic"),
    classification: str = Form("internal"),
    retention_days: Optional[int] = Form(None),
    token_payload: dict = Depends(validate_token),
):
    """Upload a document → store in MinIO → chunk → embed (organisation admins only)."""
    user = require_org_admin(token_payload)
    enforce_rate_limit(user["user_id"])

    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Upload to document service
        file_content = await file.read()
        files = {"file": (file.filename, file_content, file.content_type)}
        doc_resp = await client.post(
            f"{DOCUMENT_SERVICE}/upload",
            files=files,
            data={
                "uploaded_by": user["username"],
                "department": department,
                "access_level": access_level,
                "tenant_id": user["tenant_id"],
                "classification": classification,
                **({"retention_days": str(retention_days)} if retention_days is not None else {}),
            },
        )
        if doc_resp.status_code != 200:
            raise HTTPException(status_code=doc_resp.status_code, detail="Upload failed")
        doc_data = doc_resp.json()
        document_id = doc_data["document_id"]

        # 2. Chunk the document
        chunk_resp = await client.post(
            f"{CHUNKING_SERVICE}/chunk",
            json={
                "document_id": document_id,
                "minio_path": doc_data["minio_path"],
                "filename": file.filename,
            },
        )
        chunk_data = chunk_resp.json()

        # 3. Embed the chunks
        embed_resp = await client.post(
            f"{EMBEDDING_SERVICE}/embed",
            json={
                "document_id": document_id,
                "filename": file.filename,
                "chunks": chunk_data.get("chunks", []),
                "access_level": access_level,
                "department": department,
                "tenant_id": user["tenant_id"],
                "classification": classification,
            },
        )
        embed_data = embed_resp.json()

    return {
        "status": "success",
        "data": {
            "document_id": document_id,
            "filename": file.filename,
            "chunks_created": chunk_data.get("chunk_count", 0),
            "vectors_stored": embed_data.get("vectors_stored", 0),
        },
    }


@app.post("/api/v1/ingest-url")
async def ingest_url(
    req: URLIngestRequest,
    token_payload: dict = Depends(validate_token),
):
    """Ingest a webpage URL → clean text → store in MinIO → chunk → embed (org admins only)."""
    user = require_org_admin(token_payload)

    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Ingest via document service
        doc_resp = await client.post(
            f"{DOCUMENT_SERVICE}/url",
            json={
                "url": req.url,
                "uploaded_by": user["username"],
                "department": req.department,
                "access_level": req.access_level,
                "tenant_id": user["tenant_id"],
                "classification": req.classification,
                "retention_days": req.retention_days,
            },
        )
        if doc_resp.status_code != 200:
            raise HTTPException(status_code=doc_resp.status_code, detail=f"URL ingestion failed: {doc_resp.text}")
        doc_data = doc_resp.json()
        document_id = doc_data["document_id"]
        filename = doc_data["filename"]

        # 2. Chunk the document
        chunk_resp = await client.post(
            f"{CHUNKING_SERVICE}/chunk",
            json={
                "document_id": document_id,
                "minio_path": doc_data["minio_path"],
                "filename": filename,
            },
        )
        if chunk_resp.status_code != 200:
            raise HTTPException(status_code=chunk_resp.status_code, detail="Chunking failed")
        chunk_data = chunk_resp.json()

        # 3. Embed the chunks
        embed_resp = await client.post(
            f"{EMBEDDING_SERVICE}/embed",
            json={
                "document_id": document_id,
                "filename": filename,
                "chunks": chunk_data.get("chunks", []),
                "access_level": req.access_level,
                "department": req.department,
                "tenant_id": user["tenant_id"],
                "classification": req.classification,
            },
        )
        if embed_resp.status_code != 200:
            raise HTTPException(status_code=embed_resp.status_code, detail="Embedding failed")
        embed_data = embed_resp.json()

    return {
        "status": "success",
        "data": {
            "document_id": document_id,
            "filename": filename,
            "chunks_created": chunk_data.get("chunk_count", 0),
            "vectors_stored": embed_data.get("vectors_stored", 0),
        },
    }


@app.post("/api/v1/feedback")
async def submit_feedback(
    req: FeedbackRequest, token_payload: dict = Depends(validate_token)
):
    """Submit user feedback on a query response."""
    user = extract_user_info(token_payload)

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{FEEDBACK_SERVICE}/feedback",
            json={
                "query_id": req.query_id,
                "user_id": user["user_id"],
                "query_text": req.query_text,
                "rating": req.rating,
                "comment": req.comment,
                "correction": req.correction,
            },
        )
    return resp.json()


@app.post("/api/v1/escalations")
async def create_escalation(
    req: EscalationRequest, token_payload: dict = Depends(validate_token)
):
    """Request human review for a query response."""
    user = extract_user_info(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{AUDIT_SERVICE}/escalations",
            json={
                "query_id": req.query_id,
                "reason": req.reason,
                "requested_by": user["username"],
            },
        )
    return resp.json()


@app.get("/api/v1/escalations")
async def list_escalations(
    status: str = "PENDING",
    token_payload: dict = Depends(validate_token),
):
    """List escalated queries for admins."""
    require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{AUDIT_SERVICE}/escalations", params={"status": status})
    return resp.json()


@app.post("/api/v1/escalations/{query_id}/resolve")
async def resolve_escalation(
    query_id: str,
    req: ResolveEscalationRequest,
    token_payload: dict = Depends(validate_token),
):
    """Resolve an escalated query."""
    require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{AUDIT_SERVICE}/escalations/{query_id}/resolve",
            json={"resolution": req.resolution},
        )
    return resp.json()


@app.get("/api/v1/logs")
async def get_logs(limit: int = 50, token_payload: dict = Depends(validate_token)):
    """Expose audit logs to admins (scoped to their tenant)."""
    user = require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{AUDIT_SERVICE}/logs", params={"limit": limit, "tenant_id": user["tenant_id"]}
        )
    return resp.json()


@app.get("/api/v1/logs/stats")
async def get_log_stats(token_payload: dict = Depends(validate_token)):
    """Expose RAG pipeline metrics to admins (scoped to their tenant)."""
    user = require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{AUDIT_SERVICE}/logs/stats", params={"tenant_id": user["tenant_id"]}
        )
    return resp.json()


@app.get("/api/v1/audit/export")
async def export_audit(token_payload: dict = Depends(validate_token)):
    """Export the tenant's audit trail as CSV (admin only)."""
    user = require_admin(token_payload)
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.get(
            f"{AUDIT_SERVICE}/logs/export", params={"tenant_id": user["tenant_id"]}
        )
    return Response(
        content=resp.content,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=audit_logs.csv"},
    )


@app.delete("/api/v1/users/{user_id}/data")
async def purge_user_data_endpoint(
    user_id: str,
    token_payload: dict = Depends(validate_token),
):
    """Right-to-be-forgotten: purge a user's audit logs, chat sessions and feedback (admin only)."""
    require_admin(token_payload)
    details: dict = {}
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            r1 = await client.delete(f"{AUDIT_SERVICE}/users/{user_id}/data")
            details["audit"] = r1.json()
        except Exception as e:
            details["audit"] = {"error": str(e)}
        try:
            r2 = await client.delete(f"{FEEDBACK_SERVICE}/users/{user_id}/data")
            details["feedback"] = r2.json()
        except Exception as e:
            details["feedback"] = {"error": str(e)}
    return {"status": "purged", "user_id": user_id, "details": details}


@app.get("/api/v1/feedback")
async def list_feedback(token_payload: dict = Depends(validate_token)):
    """Expose raw feedback to admins."""
    require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{FEEDBACK_SERVICE}/feedback")
    return resp.json()


@app.get("/api/v1/feedback/stats")
async def feedback_stats(token_payload: dict = Depends(validate_token)):
    """Expose feedback analytics to admins."""
    require_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{FEEDBACK_SERVICE}/feedback/stats")
    return resp.json()


@app.get("/api/v1/sessions")
async def list_sessions(token_payload: dict = Depends(validate_token)):
    """List the calling user's saved chat sessions."""
    user = extract_user_info(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{AUDIT_SERVICE}/sessions", params={"user_id": user["user_id"]})
    return resp.json()


@app.put("/api/v1/sessions/{session_id}")
async def upsert_session(
    session_id: str, req: SessionUpsertRequest, token_payload: dict = Depends(validate_token)
):
    """Create or overwrite one of the calling user's chat sessions."""
    user = extract_user_info(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.put(
            f"{AUDIT_SERVICE}/sessions/{session_id}",
            json={
                "user_id": user["user_id"],
                "username": user["username"],
                "title": req.title,
                "messages": req.messages,
            },
        )
    if resp.status_code == 403:
        raise HTTPException(status_code=403, detail="Session belongs to another user")
    return resp.json()


@app.delete("/api/v1/sessions/{session_id}")
async def delete_session(session_id: str, token_payload: dict = Depends(validate_token)):
    """Delete one of the calling user's chat sessions."""
    user = extract_user_info(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.delete(f"{AUDIT_SERVICE}/sessions/{session_id}", params={"user_id": user["user_id"]})
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="Session not found")
    return resp.json()


@app.get("/api/v1/documents")
async def list_documents(token_payload: dict = Depends(validate_token)):
    """List uploaded documents for the caller's organisation (org admins only)."""
    user = require_org_admin(token_payload)
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{DOCUMENT_SERVICE}/documents", params={"tenant_id": user["tenant_id"]}
        )
    return resp.json()


@app.delete("/api/v1/documents/{document_id}")
async def delete_document_endpoint(
    document_id: str,
    token_payload: dict = Depends(validate_token),
):
    """Delete a document everywhere: Qdrant vectors, MinIO object, and PG rows (org admin, own organisation)."""
    user = require_org_admin(token_payload)
    async with httpx.AsyncClient(timeout=60.0) as client:
        # 0. Tenant guard — an admin can only delete documents in their own tenant.
        meta_resp = await client.get(f"{DOCUMENT_SERVICE}/documents/{document_id}/meta")
        if meta_resp.status_code == 404:
            raise HTTPException(status_code=404, detail="Document not found")
        if meta_resp.status_code == 200 and meta_resp.json().get("tenant_id", "default") != user["tenant_id"]:
            raise HTTPException(status_code=404, detail="Document not found")
        # 1. Purge vectors first (best effort — don't block delete if this fails)
        try:
            await client.delete(f"{EMBEDDING_SERVICE}/vectors/{document_id}")
        except Exception as e:
            logger.warning(f"Vector delete failed for {document_id}: {e}")
        # 2. Delete the document row (chunks cascade) + MinIO object
        resp = await client.delete(f"{DOCUMENT_SERVICE}/documents/{document_id}")
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="Document not found")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="Failed to delete document")
    return resp.json()


@app.post("/api/v1/documents/{document_id}/reindex")
async def reindex_document_endpoint(
    document_id: str,
    token_payload: dict = Depends(validate_token),
):
    """Re-chunk and re-embed a document from its stored file (org admin, own organisation)."""
    user = require_org_admin(token_payload)
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Fetch document metadata (path, filename, access level, department)
        meta_resp = await client.get(f"{DOCUMENT_SERVICE}/documents/{document_id}/meta")
        if meta_resp.status_code == 404:
            raise HTTPException(status_code=404, detail="Document not found")
        if meta_resp.status_code != 200:
            raise HTTPException(status_code=meta_resp.status_code, detail="Failed to read document metadata")
        meta = meta_resp.json()
        # Tenant guard
        if meta.get("tenant_id", "default") != user["tenant_id"]:
            raise HTTPException(status_code=404, detail="Document not found")

        # 2. Remove existing vectors (chunks are cleared by the chunking step)
        try:
            await client.delete(f"{EMBEDDING_SERVICE}/vectors/{document_id}")
        except Exception as e:
            logger.warning(f"Vector delete during reindex failed for {document_id}: {e}")

        # 3. Re-chunk (this replaces old chunks) then re-embed
        chunk_resp = await client.post(
            f"{CHUNKING_SERVICE}/chunk",
            json={
                "document_id": document_id,
                "minio_path": meta["minio_path"],
                "filename": meta["filename"],
            },
        )
        if chunk_resp.status_code != 200:
            raise HTTPException(status_code=chunk_resp.status_code, detail="Re-chunking failed")
        chunk_data = chunk_resp.json()

        embed_resp = await client.post(
            f"{EMBEDDING_SERVICE}/embed",
            json={
                "document_id": document_id,
                "filename": meta["filename"],
                "chunks": chunk_data.get("chunks", []),
                "access_level": meta.get("access_level", "basic"),
                "department": meta.get("department", "general"),
                "tenant_id": meta.get("tenant_id", "default"),
                "classification": meta.get("classification", "internal"),
            },
        )
        if embed_resp.status_code != 200:
            raise HTTPException(status_code=embed_resp.status_code, detail="Re-embedding failed")
        embed_data = embed_resp.json()

        # Governance: bump the document version on a successful re-index.
        new_version = None
        try:
            bump = await client.post(f"{DOCUMENT_SERVICE}/documents/{document_id}/bump-version")
            if bump.status_code == 200:
                new_version = bump.json().get("version")
        except Exception as e:
            logger.warning(f"Version bump failed for {document_id}: {e}")

    return {
        "status": "success",
        "data": {
            "document_id": document_id,
            "filename": meta["filename"],
            "version": new_version,
            "chunks_created": chunk_data.get("chunk_count", 0),
            "vectors_stored": embed_data.get("vectors_stored", 0),
        },
    }


async def _run_retention_sweep() -> dict:
    """Mark documents past their retention as expired and purge their vectors."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{DOCUMENT_SERVICE}/governance/mark-expired")
        data = resp.json() if resp.status_code == 200 else {"expired_document_ids": []}
        ids = data.get("expired_document_ids", [])
        purged = 0
        for did in ids:
            try:
                await client.delete(f"{EMBEDDING_SERVICE}/vectors/{did}")
                purged += 1
            except Exception as e:
                logger.warning(f"Vector purge failed for expired doc {did}: {e}")
    return {"expired": len(ids), "vectors_purged": purged, "document_ids": ids}


@app.post("/api/v1/governance/retention-sweep")
async def retention_sweep(token_payload: dict = Depends(validate_token)):
    """Expire documents past their retention period and remove their vectors (org admins only)."""
    require_org_admin(token_payload)
    result = await _run_retention_sweep()
    return {"status": "ok", **result}


# ─── RAG evaluation harness ──────────────────────────────────
class EvalItem(BaseModel):
    question: str
    expected_keywords: Optional[list] = None


class EvalRequest(BaseModel):
    test_set: Optional[list[EvalItem]] = None


_EVAL_REFUSAL = ("do not contain this information", "could not find", "no relevant",
                 "not enough information", "cannot provide")


def _cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) if a and b else 0.0


@app.post("/api/v1/eval/run")
async def run_eval(req: Optional[EvalRequest] = None, token_payload: dict = Depends(validate_token)):
    """Run a test set through the RAG pipeline and score faithfulness, answer
    relevance, retrieval relevance, keyword hit-rate and refusals (admin only)."""
    user = require_admin(token_payload)
    items = (req.test_set if (req and req.test_set) else None) or []
    if not items:
        raise HTTPException(status_code=400, detail="Provide a test_set of {question, expected_keywords}")

    results = []
    async with httpx.AsyncClient(timeout=QUERY_TIMEOUT_SECONDS) as client:
        async def _embed(text: str):
            try:
                r = await client.post(f"{EMBEDDING_SERVICE}/embed-query", json={"text": text[:2000]})
                return r.json()["embedding"] if r.status_code == 200 else None
            except Exception:
                return None

        for item in items:
            rr = await client.post(
                f"{RETRIEVAL_SERVICE}/retrieve",
                json={"query": item.question, "top_k": 5,
                      "access_level": user["access_level"], "tenant_id": user["tenant_id"]},
            )
            chunks = rr.json().get("chunks", []) if rr.status_code == 200 else []
            if not chunks:
                results.append({"question": item.question, "answer": "(no context retrieved)",
                                "refused": True, "faithfulness": 0.0, "answer_relevance": 0.0,
                                "retrieval_relevance": 0.0, "keyword_hit": None})
                continue
            lr = await client.post(f"{LLM_SERVICE}/generate", json={"query": item.question, "chunks": chunks})
            answer = lr.json().get("answer", "") if lr.status_code == 200 else ""
            context = " ".join(c.get("chunk_text", "") for c in chunks)[:4000]
            va, vq, vc = await _embed(answer), await _embed(item.question), await _embed(context)
            faith = round(max(0.0, min(1.0, _cosine(va, vc))), 4) if va and vc else None
            arel = round(max(0.0, min(1.0, _cosine(va, vq))), 4) if va and vq else None
            rrel = round(sum(c.get("relevance_score", 0) for c in chunks) / len(chunks), 4)
            kws = item.expected_keywords or []
            khit = round(sum(1 for k in kws if str(k).lower() in answer.lower()) / len(kws), 4) if kws else None
            refused = any(p in answer.lower() for p in _EVAL_REFUSAL)
            results.append({"question": item.question, "answer": answer[:300],
                            "faithfulness": faith, "answer_relevance": arel,
                            "retrieval_relevance": rrel, "keyword_hit": khit, "refused": refused})

    def _avg(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "count": len(results),
        "avg_faithfulness": _avg("faithfulness"),
        "avg_answer_relevance": _avg("answer_relevance"),
        "avg_retrieval_relevance": _avg("retrieval_relevance"),
        "avg_keyword_hit": _avg("keyword_hit"),
        "refusal_rate": round(sum(1 for r in results if r.get("refused")) / len(results), 4) if results else 0,
    }
    return {"summary": summary, "results": results}


@app.on_event("startup")
async def _retention_scheduler():
    """Optionally run the retention sweep on a fixed interval (set RETENTION_SWEEP_INTERVAL)."""
    if RETENTION_SWEEP_INTERVAL <= 0:
        return

    async def _loop():
        while True:
            await asyncio.sleep(RETENTION_SWEEP_INTERVAL)
            try:
                r = await _run_retention_sweep()
                if r["expired"]:
                    logger.info(f"Scheduled retention sweep expired {r['expired']} document(s)")
            except Exception as e:
                logger.warning(f"Scheduled retention sweep failed: {e}")

    asyncio.create_task(_loop())
    logger.info(f"Retention sweep scheduler started ({RETENTION_SWEEP_INTERVAL}s)")


@app.get("/api/v1/documents/{document_id}/download")
async def download_document(document_id: str, token_payload: dict = Depends(validate_token)):
    """Download or view the original source document for a citation."""
    if document_id.startswith("jira-") and JIRA_URL:
        # For real-time lookup citations
        issue_key = document_id.replace("jira-", "")
        clean_jira_url = JIRA_URL.rstrip('/')
        jira_issue_url = f"{clean_jira_url}/browse/{issue_key}"
        return Response(
            content=f"Redirecting to Jira issue: {jira_issue_url}",
            status_code=200,
            headers={"X-Source-URL": jira_issue_url}
        )

    if document_id.startswith("confluence-") and CONFLUENCE_URL:
        # For real-time lookup citations
        page_id = document_id.replace("confluence-", "")
        clean_confluence_url = CONFLUENCE_URL.rstrip('/')
        confluence_page_url = f"{clean_confluence_url}/pages/viewpage.action?pageId={page_id}"
        return Response(
            content=f"Redirecting to Confluence page: {confluence_page_url}",
            status_code=200,
            headers={"X-Source-URL": confluence_page_url}
        )

    # Authorization: a user may only download a document at or below their
    # access level (admins can access everything). This closes the hole where
    # any authenticated user could fetch any document by ID.
    user = extract_user_info(token_payload)
    async with httpx.AsyncClient(timeout=60.0) as client:
        meta_resp = await client.get(f"{DOCUMENT_SERVICE}/documents/{document_id}/meta")
        if meta_resp.status_code == 404:
            raise HTTPException(status_code=404, detail="Document not found")
        if meta_resp.status_code == 200:
            meta = meta_resp.json()
            # Tenant isolation: never reveal another tenant's document (404, not 403).
            if meta.get("tenant_id", "default") != user["tenant_id"]:
                raise HTTPException(status_code=404, detail="Document not found")
            doc_level = meta.get("access_level", "basic")
            if _access_rank(user["access_level"]) < _access_rank(doc_level):
                raise HTTPException(status_code=403, detail="You are not authorized to access this document")

        resp = await client.get(f"{DOCUMENT_SERVICE}/documents/{document_id}/download")

    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail="Document not found")
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail="Document download failed")

    headers = {}
    content_disposition = resp.headers.get("content-disposition", "")
    if content_disposition:
        headers["Content-Disposition"] = content_disposition

    # For synced database citations with jira-*.txt filenames
    if "jira-" in content_disposition and JIRA_URL:
        # Extract issue key from content-disposition (e.g. filename="jira-TS0-1.txt")
        match = re.search(r'jira-([A-Za-z0-9-]+)', content_disposition)
        if match:
            issue_key = match.group(1)
            # Remove trailing .txt if captured
            if issue_key.endswith(".txt"):
                issue_key = issue_key[:-4]
            clean_jira_url = JIRA_URL.rstrip('/')
            jira_issue_url = f"{clean_jira_url}/browse/{issue_key}"
            return Response(
                content=f"Redirecting to Jira issue: {jira_issue_url}",
                status_code=200,
                headers={"X-Source-URL": jira_issue_url}
            )

    # For synced database citations with confluence-*.txt filenames
    if "confluence-" in content_disposition and CONFLUENCE_URL:
        match = re.search(r'confluence-([0-9]+)', content_disposition)
        if match:
            page_id = match.group(1)
            clean_confluence_url = CONFLUENCE_URL.rstrip('/')
            confluence_page_url = f"{clean_confluence_url}/pages/viewpage.action?pageId={page_id}"
            return Response(
                content=f"Redirecting to Confluence page: {confluence_page_url}",
                status_code=200,
                headers={"X-Source-URL": confluence_page_url}
            )

    source_url = resp.headers.get("x-source-url")
    if source_url:
        headers["X-Source-URL"] = source_url

    return Response(
        content=resp.content,
        media_type=resp.headers.get("content-type", "application/octet-stream"),
        headers=headers,
    )


@app.get("/api/v1/services/{service_name}/logs")
async def get_service_logs(
    service_name: str,
    limit: int = 100,
    token_payload: dict = Depends(validate_token),
):
    """Retrieve stdout/stderr logs of a specific backend service container."""
    user = extract_user_info(token_payload)
    if user["access_level"] != "admin":
        raise HTTPException(status_code=403, detail="Only admins can view service logs")

    valid_services = [
        "api-gateway", "document-service", "chunking-service", "embedding-service",
        "retrieval-service", "llm-service", "citation-service", "explanation-service",
        "confidence-service", "feedback-service", "audit-service", "keycloak",
        "postgres", "minio", "qdrant", "ollama", "frontend"
    ]
    if service_name not in valid_services:
        raise HTTPException(status_code=400, detail=f"Invalid service name: {service_name}")

    container_name = f"myrepo-{service_name}-1"

    try:
        transport = httpx.AsyncHTTPTransport(uds="/var/run/docker.sock")
        async with httpx.AsyncClient(transport=transport) as client:
            url = f"http://localhost/containers/{container_name}/logs?stdout=true&stderr=true&tail={limit}"
            resp = await client.get(url, timeout=10.0)
            
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Container {container_name} not found")
            if resp.status_code != 200:
                raise HTTPException(status_code=500, detail=f"Docker API error: {resp.status_code} - {resp.text}")

            raw_bytes = resp.content
            output = []
            idx = 0
            n = len(raw_bytes)
            while idx + 8 <= n:
                stream_type = raw_bytes[idx]
                size = int.from_bytes(raw_bytes[idx+4:idx+8], byteorder="big")
                idx += 8
                if idx + size <= n:
                    payload = raw_bytes[idx:idx+size]
                    line = payload.decode("utf-8", errors="replace")
                    output.append(line)
                    idx += size
                else:
                    break

            if not output and raw_bytes:
                logs_text = raw_bytes.decode("utf-8", errors="replace")
            else:
                logs_text = "".join(output)

            return {"service": service_name, "logs": logs_text}
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query Docker socket: {str(e)}")


@app.post("/api/v1/onboard-user")
async def onboard_user(
    req: OnboardUserRequest,
    token_payload: dict = Depends(validate_token),
):
    """Onboard a new account in Keycloak.

    Authorization model:
      * super admin        → may ONLY create organisation admins, and must say
                             which organisation they belong to.
      * organisation admin → may ONLY create regular members, always inside
                             their own organisation (isolation is enforced
                             server-side; the client cannot choose the org).
    """
    actor = require_admin(token_payload)

    requested_role = (req.role or "user").strip().lower()
    if requested_role == "admin":  # legacy alias
        requested_role = ORG_ADMIN_ROLE

    if actor["is_super_admin"]:
        if requested_role != ORG_ADMIN_ROLE:
            raise HTTPException(
                status_code=403,
                detail="Super admin can only create organisation admins (role must be 'org_admin')",
            )
        organisation = (req.organisation or "").strip().lower()
        if not organisation:
            raise HTTPException(
                status_code=400,
                detail="An 'organisation' is required when creating an organisation admin",
            )
    else:
        if requested_role != "user":
            raise HTTPException(
                status_code=403,
                detail="Organisation admins can only create regular users in their own organisation",
            )
        organisation = actor["tenant_id"]
        if req.organisation and req.organisation.strip().lower() != organisation:
            raise HTTPException(
                status_code=403,
                detail="You can only create users inside your own organisation",
            )

    # The organisation doubles as the account's email domain so tenant
    # resolution is consistent whether it comes from the `tenant` claim or the
    # email fallback — that keeps isolation intact either way.
    short_name = (req.username or "").strip().lower().split("@", 1)[0]
    email = (req.email or "").strip().lower() or f"{short_name}@{organisation}"
    email_domain = email.split("@", 1)[1].strip().lower() if "@" in email else ""
    if email_domain != organisation:
        raise HTTPException(
            status_code=400,
            detail=f"Email domain must match the organisation '{organisation}' (e.g. {short_name}@{organisation})",
        )

    # Usernames are unique per realm, so scope them to the organisation. This is
    # what lets the same person-name be onboarded into several organisations.
    kc_username = qualified_username(short_name, organisation)

    # Connect to Keycloak Admin REST API to create the user
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. Get Keycloak Admin token
        admin_token = await _kc_admin_token(client)

        # 2. Create User (tagged with its organisation for isolation)
        first_name = req.first_name if req.first_name else short_name
        last_name = req.last_name if req.last_name else short_name
        user_payload = {
            "username": kc_username,
            "email": email,
            "enabled": True,
            "emailVerified": True,
            "firstName": first_name,
            "lastName": last_name,
            "attributes": {"tenant": [organisation]},
            "credentials": [{
                "type": "password",
                "value": req.password,
                "temporary": False
            }]
        }

        create_resp = await client.post(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=user_payload
        )
        
        if create_resp.status_code == 409:
            # Usernames/emails are namespaced per organisation, so a clash here
            # really is a duplicate inside *this* organisation.
            raise HTTPException(
                status_code=400,
                detail=f"'{short_name}' already exists in organisation '{organisation}'",
            )
        if create_resp.status_code != 201:
            raise HTTPException(status_code=500, detail=f"Failed to create user in Keycloak: {create_resp.text}")

        # 3. Retrieve User ID from Location header
        location = create_resp.headers.get("Location")
        if not location:
            # Fallback: search for user by username
            search_resp = await client.get(
                f"{KEYCLOAK_URL}/admin/realms/ragnarok/users",
                headers={"Authorization": f"Bearer {admin_token}"},
                params={"username": kc_username, "exact": "true"},
            )
            if search_resp.status_code != 200 or not search_resp.json():
                raise HTTPException(status_code=500, detail="User created but could not retrieve details")
            user_id = search_resp.json()[0]["id"]
        else:
            user_id = location.split("/")[-1]

        # 4. Get Realm Roles from Keycloak to find the target role metadata
        roles_resp = await client.get(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/roles",
            headers={"Authorization": f"Bearer {admin_token}"}
        )
        if roles_resp.status_code != 200:
            raise HTTPException(status_code=500, detail="Failed to retrieve Keycloak realm roles")
        
        roles = roles_resp.json()

        # 5. Map roles. Organisation admins also get the legacy "admin" role so
        #    existing admin-gated features keep working, plus "user".
        wanted = [requested_role, "user"]
        if requested_role == ORG_ADMIN_ROLE:
            wanted.insert(1, "admin")

        to_assign = [r for r in roles if r["name"] in wanted]
        missing = [n for n in wanted if not any(r["name"] == n for r in roles)]
        if requested_role in missing:
            raise HTTPException(
                status_code=400,
                detail=f"Target role '{requested_role}' not found in Keycloak",
            )
        role_map_resp = await client.post(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{user_id}/role-mappings/realm",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=to_assign,
        )
        if role_map_resp.status_code not in (200, 204):
            raise HTTPException(status_code=500, detail="Failed to assign role to user")

    label = "Organisation admin" if requested_role == ORG_ADMIN_ROLE else "User"
    return {
        "status": "success",
        "message": (
            f"{label} '{short_name}' onboarded into organisation '{organisation}'. "
            f"Sign in as: {kc_username}"
        ),
        "organisation": organisation,
        "role": requested_role,
        "username": short_name,
        "login_username": kc_username,
    }


@app.get("/api/v1/users")
async def list_users(
    token_payload: dict = Depends(validate_token),
):
    """List accounts this admin is allowed to see.

      * super admin        → organisation admins only (across all organisations).
      * organisation admin → only members of their own organisation; accounts in
                             other organisations are never returned.
    """
    actor = require_admin(token_payload)

    async with httpx.AsyncClient(timeout=30.0) as client:
        admin_token = await _kc_admin_token(client)

        # briefRepresentation=false so Keycloak returns the `tenant` attribute
        users_resp = await client.get(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            params={"briefRepresentation": "false", "max": 1000},
        )
        if users_resp.status_code != 200:
            raise HTTPException(status_code=500, detail="Failed to retrieve users from Keycloak")

        users = users_resp.json()

        async def fetch_user_roles(u):
            try:
                roles_resp = await client.get(
                    f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{u['id']}/role-mappings/realm/composite",
                    headers={"Authorization": f"Bearer {admin_token}"}
                )
                if roles_resp.status_code == 200:
                    u["role"] = _role_from_names([r["name"] for r in roles_resp.json()])
                else:
                    u["role"] = "unknown"
            except Exception:
                u["role"] = "unknown"

        await asyncio.gather(*(fetch_user_roles(u) for u in users))

        # ─── Visibility filter (organisation isolation) ───
        if actor["is_super_admin"]:
            visible = [u for u in users if u.get("role") == ORG_ADMIN_ROLE]
        else:
            visible = [
                u for u in users
                if u.get("role") != SUPER_ADMIN_ROLE
                and _kc_user_org(u) == actor["tenant_id"]
            ]

        result = []
        for u in visible:
            org = _kc_user_org(u)
            result.append({
                "id": u.get("id"),
                # Short name for display; login_username is the realm-unique one.
                "username": display_username(u.get("username", ""), org),
                "login_username": u.get("username", ""),
                "email": u.get("email", ""),
                "first_name": u.get("firstName", ""),
                "last_name": u.get("lastName", ""),
                "role": u.get("role", "user"),
                "organisation": org,
                "enabled": u.get("enabled", True),
                "created_timestamp": u.get("createdTimestamp"),
            })
        return result


@app.put("/api/v1/users/{user_id}/password")
async def update_user_password(
    user_id: str,
    req: UpdatePasswordRequest,
    token_payload: dict = Depends(validate_token),
):
    """Reset a password for an account this admin is allowed to manage."""
    actor = require_admin(token_payload)

    async with httpx.AsyncClient(timeout=30.0) as client:
        admin_token = await _kc_admin_token(client)

        # Organisation isolation: super admin → org admins only; org admin →
        # only accounts inside their own organisation.
        target_user, target_role = await _kc_fetch_user(client, admin_token, user_id)
        assert_can_manage(actor, target_user, target_role)

        # Reset user password in Keycloak
        reset_payload = {
            "type": "password",
            "value": req.password,
            "temporary": False
        }
        reset_resp = await client.put(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{user_id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=reset_payload
        )
        if reset_resp.status_code != 204:
            raise HTTPException(status_code=500, detail=f"Failed to reset password in Keycloak: {reset_resp.text}")

    return {"status": "success", "message": "User password updated successfully"}


@app.delete("/api/v1/users/{user_id}")
async def delete_user(
    user_id: str,
    token_payload: dict = Depends(validate_token),
):
    """Delete an account this admin is allowed to manage."""
    current_user = require_admin(token_payload)

    # Safety Check: Prevent self-deletion
    if current_user["user_id"] == user_id:
        raise HTTPException(status_code=400, detail="Cannot delete your own admin account")

    async with httpx.AsyncClient(timeout=30.0) as client:
        admin_token = await _kc_admin_token(client)

        # Fetch target + enforce organisation isolation before deleting.
        user_data, target_role = await _kc_fetch_user(client, admin_token, user_id)
        assert_can_manage(current_user, user_data, target_role)

        if user_data.get("username") == BOOTSTRAP_SUPER_ADMIN:
            raise HTTPException(status_code=400, detail="Cannot delete default admin account")

        # Delete user
        delete_resp = await client.delete(
            f"{KEYCLOAK_URL}/admin/realms/ragnarok/users/{user_id}",
            headers={"Authorization": f"Bearer {admin_token}"}
        )
        if delete_resp.status_code != 204:
            raise HTTPException(status_code=500, detail=f"Failed to delete user in Keycloak: {delete_resp.text}")

    return {"status": "success", "message": "User deleted successfully"}


@app.post("/api/v1/jira/sync")
async def sync_jira_tickets(
    req: Optional[JiraSyncRequest] = None,
    token_payload: dict = Depends(validate_token),
):
    """Sync tickets from Jira using JQL and load them semantically (Admin only)."""
    user = extract_user_info(token_payload)
    if user["access_level"] != "admin":
        raise HTTPException(status_code=403, detail="Only admins can sync Jira tickets")

    if not JIRA_URL:
        raise HTTPException(status_code=400, detail="Jira integration is not configured")

    jql_query = req.jql if req and req.jql else JIRA_SYNC_JQL
    jira_headers = get_jira_headers()
    clean_jira_url = JIRA_URL.rstrip('/')

    # 1. Fetch issues from Jira
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            search_url = f"{clean_jira_url}/rest/api/3/search/jql"
            params = {
                "jql": jql_query,
                "fields": "summary,description,status,priority,assignee,reporter,comment,created",
                "maxResults": 50
            }
            resp = await client.get(search_url, headers=jira_headers, params=params)

            # Fallback to older GET /search if /search/jql is 404 or 410
            if resp.status_code in (404, 410):
                search_url = f"{clean_jira_url}/rest/api/3/search"
                resp = await client.get(search_url, headers=jira_headers, params=params)

            # Fallback to api/2 if api/3 fails with 404 or 410
            if resp.status_code in (404, 410):
                search_url = f"{clean_jira_url}/rest/api/2/search"
                resp = await client.get(search_url, headers=jira_headers, params=params)

            if resp.status_code != 200:
                raise HTTPException(status_code=500, detail=f"Jira API search failed: {resp.status_code} - {resp.text}")

            data = resp.json()
            issues = data.get("issues", [])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error connecting to Jira: {str(e)}")

        if not issues:
            return {"status": "success", "message": "No issues found matching JQL.", "count": 0}

        # 2. Formulate and Ingest each issue
        synced_count = 0
        errors = []

        for issue in issues:
            key = issue.get("key")
            fields = issue.get("fields", {})
            summary = fields.get("summary", "No Summary")

            # Extract description
            desc_field = fields.get("description")
            description = ""
            if desc_field:
                if isinstance(desc_field, dict) and "content" in desc_field:
                    description = extract_adf_text(desc_field)
                else:
                    description = str(desc_field)

            status = fields.get("status", {}).get("name", "Unknown")
            priority = fields.get("priority", {}).get("name", "None")
            assignee = fields.get("assignee", {}).get("displayName") if fields.get("assignee") else "Unassigned"
            reporter = fields.get("reporter", {}).get("displayName") if fields.get("reporter") else "Unknown"
            created = fields.get("created", "Unknown")

            # Extract comments
            comments_data = fields.get("comment", {}).get("comments", [])
            comments_text = ""
            for c in comments_data[:5]:
                author = c.get("author", {}).get("displayName", "User")
                body = c.get("body")
                comment_str = ""
                if body:
                    if isinstance(body, dict) and "content" in body:
                        comment_str = extract_adf_text(body)
                    else:
                        comment_str = str(body)
                comments_text += f"\n- *{author}*: {comment_str}"

            # Construct markdown document
            ticket_md = f"""# Jira Ticket: {key}
**Summary:** {summary}
**Status:** {status}
**Priority:** {priority}
**Assignee:** {assignee}
**Reporter:** {reporter}
**Created:** {created}

## Description:
{description}

## Comments:
{comments_text if comments_text else "No comments."}
"""
            filename = f"jira-{key}.txt"
            content_bytes = ticket_md.encode("utf-8")

            try:
                files = {"file": (filename, content_bytes, "text/plain")}
                doc_resp = await client.post(
                    f"{DOCUMENT_SERVICE}/upload",
                    files=files,
                    data={
                        "uploaded_by": user["username"],
                        "department": "engineering",
                        "access_level": "basic",
                        "tenant_id": user["tenant_id"],
                    },
                )
                if doc_resp.status_code != 200:
                    errors.append(f"Upload failed for {key}: {doc_resp.text}")
                    continue
                doc_data = doc_resp.json()
                document_id = doc_data["document_id"]

                # Chunk the document
                chunk_resp = await client.post(
                    f"{CHUNKING_SERVICE}/chunk",
                    json={
                        "document_id": document_id,
                        "minio_path": doc_data["minio_path"],
                        "filename": filename,
                    },
                )
                if chunk_resp.status_code != 200:
                    errors.append(f"Chunking failed for {key}: {chunk_resp.text}")
                    continue
                chunk_data = chunk_resp.json()

                # Embed the chunks
                embed_resp = await client.post(
                    f"{EMBEDDING_SERVICE}/embed",
                    json={
                        "document_id": document_id,
                        "filename": filename,
                        "chunks": chunk_data.get("chunks", []),
                        "access_level": "basic",
                        "department": "engineering",
                        "tenant_id": user["tenant_id"],
                    },
                )
                if embed_resp.status_code != 200:
                    errors.append(f"Embedding failed for {key}: {embed_resp.text}")
                    continue

                synced_count += 1
            except Exception as ex:
                errors.append(f"Error processing {key}: {str(ex)}")

    return {
        "status": "success",
        "message": f"Successfully synced {synced_count} Jira issues.",
        "count": synced_count,
        "errors": errors
    }


@app.get("/api/v1/jira/live-issues")
async def get_jira_live_issues(
    jql: Optional[str] = "project = 'TS0'",
    token_payload: dict = Depends(validate_token),
):
    """Fetch issues from Jira in real-time without syncing to DB (Admin only)."""
    user = extract_user_info(token_payload)
    if user["access_level"] != "admin":
        raise HTTPException(status_code=403, detail="Only admins can view live Jira issues")

    if not JIRA_URL:
        raise HTTPException(status_code=400, detail="Jira integration is not configured")

    jql_query = jql if jql else "project = 'TS0'"
    jira_headers = get_jira_headers()
    clean_jira_url = JIRA_URL.rstrip('/')

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            # 1. Fetch issues using /rest/api/3/search/jql
            search_url = f"{clean_jira_url}/rest/api/3/search/jql"
            params = {
                "jql": jql_query,
                "fields": "summary,status,priority,assignee,reporter,created",
                "maxResults": 50
            }
            resp = await client.get(search_url, headers=jira_headers, params=params)

            # Fallback to GET /search if search/jql is 404 or 410
            if resp.status_code in (404, 410):
                search_url = f"{clean_jira_url}/rest/api/3/search"
                resp = await client.get(search_url, headers=jira_headers, params=params)

            # Fallback to api/2 if v3 fails
            if resp.status_code in (404, 410):
                search_url = f"{clean_jira_url}/rest/api/2/search"
                resp = await client.get(search_url, headers=jira_headers, params=params)

            if resp.status_code != 200:
                raise HTTPException(status_code=500, detail=f"Jira API search failed: {resp.status_code} - {resp.text}")

            data = resp.json()
            issues = data.get("issues", [])
        except Exception as e:
            if isinstance(e, HTTPException):
                raise e
            raise HTTPException(status_code=500, detail=f"Error connecting to Jira: {str(e)}")

        # 2. Format list of issues
        live_issues = []
        for issue in issues:
            key = issue.get("key")
            fields = issue.get("fields", {})
            summary = fields.get("summary", "No Summary")
            status = fields.get("status", {}).get("name", "Unknown")
            priority = fields.get("priority", {}).get("name", "None")
            assignee = fields.get("assignee", {}).get("displayName") if fields.get("assignee") else "Unassigned"
            reporter = fields.get("reporter", {}).get("displayName") if fields.get("reporter") else "Unknown"
            created = fields.get("created", "Unknown")

            live_issues.append({
                "key": key,
                "summary": summary,
                "status": status,
                "priority": priority,
                "assignee": assignee,
                "reporter": reporter,
                "created": created
            })

        return live_issues


@app.get("/api/v1/confluence/live-pages")
async def get_confluence_live_pages(
    space: Optional[str] = None,
    token_payload: dict = Depends(validate_token),
):
    """Fetch pages from Confluence in real-time without syncing (Admin only)."""
    user = extract_user_info(token_payload)
    if user["access_level"] != "admin":
        raise HTTPException(status_code=403, detail="Only admins can view live Confluence pages")

    if not CONFLUENCE_URL:
        raise HTTPException(status_code=400, detail="Confluence integration is not configured")

    clean_confluence_url = CONFLUENCE_URL.rstrip('/')
    headers = get_confluence_headers()

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            url = f"{clean_confluence_url}/rest/api/content"
            params = {
                "type": "page",
                "limit": 50,
                "expand": "space,history"
            }
            space_key = space if space else CONFLUENCE_SPACE_KEY
            if space_key:
                params["spaceKey"] = space_key

            resp = await client.get(url, headers=headers, params=params)
            if resp.status_code != 200:
                raise HTTPException(status_code=500, detail=f"Confluence API search failed: {resp.status_code} - {resp.text}")

            data = resp.json()
            results = data.get("results", [])
        except Exception as e:
            if isinstance(e, HTTPException):
                raise e
            raise HTTPException(status_code=500, detail=f"Error connecting to Confluence: {str(e)}")

        live_pages = []
        for page in results:
            page_id = page.get("id")
            title = page.get("title", "No Title")
            space_info = page.get("space", {})
            space_name = space_info.get("name", "Unknown")
            space_key_val = space_info.get("key", "Unknown")
            
            history = page.get("history", {})
            created_date = history.get("createdDate", "Unknown")
            created_by = history.get("createdBy", {}).get("displayName", "Unknown")

            live_pages.append({
                "id": page_id,
                "title": title,
                "space_key": space_key_val,
                "space_name": space_name,
                "created_by": created_by,
                "created_date": created_date
            })

        return live_pages


@app.post("/api/v1/confluence/sync")
async def sync_confluence_pages(
    req: Optional[ConfluenceSyncRequest] = None,
    token_payload: dict = Depends(validate_token),
):
    """Bulk sync is disabled for Confluence as it is configured strictly for real-time querying."""
    raise HTTPException(
        status_code=400,
        detail="Confluence bulk sync to database/vector store is disabled. Confluence integration is configured to query live data in real-time only."
    )


