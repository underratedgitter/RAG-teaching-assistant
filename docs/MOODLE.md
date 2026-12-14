# Opening a course from Moodle

A teacher puts a link in a Moodle course; students click it and land in the matching course of this app, signed in, able to ask questions and play videos. Nothing is sent to Moodle and Moodle's own sign-in decides who sees the link.

This is a **signed link**, not LTI 1.3. See [why not LTI](#why-not-lti-13) at the end.

## What you need first

- The app reachable by your students' browsers. By default it answers on `127.0.0.1` only, so for Moodle you put it behind an HTTPS reverse proxy (Caddy, nginx, Traefik) on a name such as `https://rag.example.edu`, forwarding to the app. The app does not do TLS itself. With an `https://` `RAG_PUBLIC_URL` it marks its session cookies `Secure`, so redirect plain HTTP to HTTPS at the proxy. The proxy may rewrite `Host`; browser `Origin` headers are checked against the public address too.
- Accounts on: `RAG_ACCOUNTS=1` with an instructor created (`python webapp.py create-user NAME --role instructor`).
- Nothing leaves your network: Moodle and the app never call each other. The student's browser is the only link.

## Set it up

Set these where the app runs (for Docker, under `environment:` for the `app` service in `docker-compose.yml`, and `RAG_WEB_HOST=0.0.0.0` is already set there):

| Variable | Meaning |
| --- | --- |
| `RAG_LAUNCH_SECRET` | at least 32 random characters; the key links are signed with. Make one: `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep it out of git. |
| `RAG_PUBLIC_URL` | the address students use, e.g. `https://rag.example.edu` (https unless it is localhost). The app then also answers to that host name. |
| `RAG_EMBED_ORIGINS` | optional; only to show the app inside a Moodle page. Space- or comma-separated origins allowed to frame it, e.g. `https://moodle.example.edu`. |

The app refuses to start if the secret is short, `RAG_ACCOUNTS` is not 1, or the URLs are not well formed.

## Make a link

As an instructor, pick the course on the page and press **Moodle link**, or run:

```
python webapp.py launch-link COURSE_ID --days 30
```

The link works for 1 to 365 days (default 30). In Moodle: *Add an activity or resource → URL*, paste the link, and under *Appearance → Display* choose **In pop-up** or **New window** (the safe choice) or **Embed** (see below).

If the visitor is already signed in to a real account (an instructor testing the link), the link is refused with a message rather than replacing that session: sign out or use a private window.

What a link does: it signs the visitor in as the account `moodle-course-<id>`, a student enrolled in that one course. They can ask and watch; they cannot upload, process, change settings or see other courses. Everyone following the same link shares that account, so the app does not know who asked what.

## Embedding in a Moodle page (optional)

Set `RAG_EMBED_ORIGINS`, make the link with `--embed` (or tick it through the API: `GET /api/courses/<id>/launch-link?embed=true`) and use Moodle's *Embed* display. The session cookie is then `SameSite=None; Secure; Partitioned`, which browsers need for a framed page. It works in current Chrome, Edge and Firefox. **Safari and some privacy settings block cookies in frames**; those users see a sign-in page instead, so also give them the plain link, which opens in its own tab and works everywhere. Only the sites in `RAG_EMBED_ORIGINS` may frame the app; with it unset nothing may (`X-Frame-Options: DENY`).

## Revoking

- One link: wait for it to expire; links cannot be revoked one at a time.
- One course: remove `moodle-course-<id>` from that course's students; links no longer re-enrol it (an enrolment is made only when the account is first created).
- All links: change `RAG_LAUNCH_SECRET` and restart.
- Sessions already open: delete the `moodle-course-<id>` account from the Users list (its sessions go with it), or wait 8 hours. A deleted account is made again, and enrolled again, the next time a valid link is followed.

## Checked and not checked

Checked by the test suite (`tests/test_launch.py`): signature, expiry, tampering, course scoping, read-only role, no password sign-in to the launch account, frame headers, host allow-list, cookie attributes, the command and the start-up checks.

Not checked: a real Moodle site, a real HTTPS proxy, and real browsers' handling of framed cookies. Try one course with the plain link first, then embed.

## Why not LTI 1.3

LTI 1.3 would also give you the Moodle user's name and role, but needs more than this app should take on: a public HTTPS address and registered keys on both sides (as above), a JWT/RSA library as a new dependency, the app fetching Moodle's public keys over the network (it is otherwise fully offline), and storing per-site platform settings. It would still need the same host, cookie and frame changes. If you need per-student identity in the app, that is the next step; say so and it can be built on top of this.
