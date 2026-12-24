"""Signed links that open one course from another site, such as a Moodle page.

An instructor makes a link for a course (`python webapp.py launch-link 2`, or
the Moodle link button on the page) and pastes it into Moodle as a URL
resource. Following it signs the visitor in as that course's launch account, a
student enrolled in that one course, so they can ask questions and play
videos, and nothing else. Moodle decides who sees the link; the app does not
learn who they are.

A link is course + expiry + embed flag, signed with HMAC-SHA256 under
RAG_LAUNCH_SECRET, and the id of that secret. Links are made with that secret
only, but one moved to RAG_LAUNCH_OLD_SECRETS is still accepted, so it can be
replaced without breaking links in use; dropping it there ends them. Restoring a
backup ends every link made before it. Deleting the
`moodle-course-<id>` account ends the sessions it opened. This is not LTI: see
docs/MOODLE.md for why.
"""
import hashlib
import hmac
import re
import time
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from .access import LAUNCH_PREFIX, SESSION_COOKIE
from .store import SESSION_SECONDS, UserExists

MIN_SECRET_CHARS = 32
MAX_DAYS = 365
LAUNCH_ONLY = "launch-only"      # in place of a password hash: verify_password rejects it, so nobody can sign in
_CONTEXT = b"rag-launch-v1"


def sign(secret, course_id, expires, embed):
    message = b"|".join([_CONTEXT, str(course_id).encode(), str(expires).encode(), b"1" if embed else b"0"])
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def key_id(secret):
    """A short public name for a secret, so a link says which one signed it."""
    return hmac.new(secret.encode("utf-8"), b"rag-launch-key-id", hashlib.sha256).hexdigest()[:8]


def make_query(secret, course_id, days, embed=False, now=None):
    """The query string of a link to `course_id` that works for `days` days."""
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"A link can last 1 to {MAX_DAYS} days.")
    expires = int((time.time() if now is None else now) + days * 86400)
    query = {"course": course_id, "expires": expires, "embed": int(embed), "key": key_id(secret)}
    return urlencode({**query, "sig": sign(secret, course_id, expires, embed)})


_ORIGIN = re.compile(r"(https?)://([A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?)(:[0-9]{1,5})?")
_LOOPBACK = ("localhost", "127.0.0.1")


class LaunchSettings:
    """What the operator turns on to accept launch links; ValueError says what is wrong.

    `public_url` is the address people reach the app at (its origin only), and
    `embed_origins` the sites allowed to show it in a frame. Anything other
    than the loopback address must be https: the session cookie travels in it.
    Links signed with one of `old_secrets` are accepted, but none are made.
    """

    def __init__(self, secret, public_url, embed_origins=(), old_secrets=()):
        if len(secret) < MIN_SECRET_CHARS:
            raise ValueError(f"RAG_LAUNCH_SECRET must be at least {MIN_SECRET_CHARS} characters; "
                             "make one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
        if any(len(old) < MIN_SECRET_CHARS for old in old_secrets):
            raise ValueError(f"Each of RAG_LAUNCH_OLD_SECRETS must be at least {MIN_SECRET_CHARS} characters.")
        public = _ORIGIN.fullmatch(public_url.rstrip("/"))
        if not public:
            raise ValueError("RAG_PUBLIC_URL must be an address such as https://rag.example.edu "
                             "(no path, no spaces).")
        scheme, host = public[1], public[2].lower()
        if scheme != "https" and host not in _LOOPBACK:
            raise ValueError("RAG_PUBLIC_URL must be https unless it is localhost: "
                             "sign-in cookies travel over it.")
        origins = []
        for origin in embed_origins:
            if not _ORIGIN.fullmatch(origin):
                raise ValueError(f"RAG_EMBED_ORIGINS entry {origin!r} must be an origin such as "
                                 "https://moodle.example.edu.")
            origins.append(origin.lower())
        self.secret = secret
        self.old_secrets = tuple(old_secrets)
        self.public_url = public_url.rstrip("/")
        self.host = host
        self.embed_origins = tuple(origins)

    def build(self, access):
        return Launch(self, access)


class Launch:
    """The /api/launch route and the instructor's route that makes links."""

    def __init__(self, settings, access):
        # A restore gives the library a new number (see backup.py). Its courses may not be those that
        # links made before it were for, so the number is part of what signs a link.
        restored = access.store.restored()
        secrets = [f"{secret}|{restored}" if restored else secret
                   for secret in (settings.secret, *settings.old_secrets)]
        self._secret = secrets[0]
        self._keys = {key_id(secret): secret for secret in secrets}
        self._access = access
        self.public_url = settings.public_url
        self.embed_origins = settings.embed_origins

    def url(self, course_id, days, embed=False):
        return f"{self.public_url}/api/launch?{make_query(self._secret, course_id, days, embed)}"

    def router(self):
        router = APIRouter()
        router.add_api_route("/launch", self._launch, methods=["GET"])
        router.add_api_route("/courses/{course_id:int}/launch-link", self._link, methods=["GET"],
                             dependencies=[Depends(self._access.instructor)])
        return router

    def _link(self, course_id: int, days: int = 30, embed: bool = False):
        if self._access.store.course(course_id) is None:
            raise HTTPException(404, "No such course.")
        if embed and not self.embed_origins:
            raise HTTPException(409, "Embedding is off: set RAG_EMBED_ORIGINS to the site that will frame this page.")
        try:
            return {"url": self.url(course_id, days, embed), "days": days, "embed": embed}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    def _launch(self, request: Request, course: int = 0, expires: int = 0, embed: int = 0, key: str = "",
                sig: str = ""):
        # A link made before links named their key is checked against each.
        secrets = [self._keys[key]] if key in self._keys else [] if key else self._keys.values()
        signed = any(hmac.compare_digest(sign(secret, course, expires, bool(embed)).encode("utf-8"),
                                         sig.encode("utf-8")) for secret in secrets)
        if not signed or expires < time.time():
            raise HTTPException(403, "This link is not valid or has expired. Ask your instructor for a new one.")
        if embed and not self.embed_origins:
            raise HTTPException(403, "This link is for embedding, which is switched off.")
        store = self._access.store
        if store.course(course) is None:
            raise HTTPException(404, "That course is not available.")
        token = request.cookies.get(SESSION_COOKIE, "")
        signed_in = store.session(token) if token else None
        if signed_in and not signed_in[0]["username"].lower().startswith(LAUNCH_PREFIX):
            # A link must not quietly swap a real account's session for the shared one.
            raise HTTPException(409, f"You are signed in as {signed_in[0]['username']}. "
                                     "Sign out first, or open the link in a private window.")
        user_id = self._launch_user(course)
        token, _ = store.open_session(user_id)
        response = RedirectResponse(f"/?{urlencode({'course': course})}", status_code=303)
        _set_cookie(response, token, bool(embed), self._access.secure_cookies)
        response.headers["Cache-Control"] = "no-store"
        return response

    def _launch_user(self, course_id):
        """The id of the course's launch account, made on first use, enrolled in that course only."""
        store = self._access.store
        name = f"{LAUNCH_PREFIX}{course_id}"
        found = store.credentials(name)
        if found is None:
            try:
                user_id = store.create_user(name, LAUNCH_ONLY, "student")
                store.enroll(course_id, user_id)
            except UserExists:     # another request made it first
                found = store.credentials(name)
                user_id = found[0]["id"]
        elif found[1] != LAUNCH_ONLY:
            raise HTTPException(409, f"An account named {name} already exists; rename it to use launch links.")
        else:
            user_id = found[0]["id"]
        return user_id


def _set_cookie(response, token, embed, secure):
    """The session cookie. Framed in another site it must be SameSite=None, Secure and Partitioned."""
    if not embed:
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, path="/",
                            httponly=True, samesite="strict", secure=secure)
        return
    response.headers.append(
        "set-cookie",
        f"{SESSION_COOKIE}={token}; Max-Age={SESSION_SECONDS}; Path=/; HttpOnly; Secure; SameSite=None; Partitioned")
