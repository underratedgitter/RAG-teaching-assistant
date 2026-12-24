# Opening a course from Moodle

A teacher puts a link in a Moodle course; students click it and land in the matching course of this app, signed in, able to ask questions and play videos. Nothing is sent to Moodle and Moodle's own sign-in decides who sees the link.

This is a **signed link**, not LTI 1.3. See [why not LTI](#why-not-lti-13) at the end.

## What you need first

- The app reachable by your students' browsers. By default it answers on `127.0.0.1` only, so for Moodle you put it behind an HTTPS reverse proxy (Caddy, nginx, Traefik) on a name such as `https://rag.example.edu`, forwarding to the app. The app does not do TLS itself. With an `https://` `RAG_PUBLIC_URL` it marks its session cookies `Secure`, so redirect plain HTTP to HTTPS at the proxy. The proxy may rewrite `Host`; browser `Origin` headers are checked against the public address too.
- Accounts on: `RAG_ACCOUNTS=1` with an administrator created (`python webapp.py create-user NAME --role administrator`; see [ACCOUNTS.md](ACCOUNTS.md)).
- Nothing leaves your network: Moodle and the app never call each other. The student's browser is the only link.

## Set it up

Set these where the app runs (for Docker, under `environment:` for the `app` service in `docker-compose.yml`, and `RAG_WEB_HOST=0.0.0.0` is already set there):

| Variable | Meaning |
| --- | --- |
| `RAG_LAUNCH_SECRET` | at least 32 random characters; the key links are signed with. Make one: `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep it out of git. |
| `RAG_LAUNCH_OLD_SECRETS` | optional; earlier secrets, separated by spaces or commas, whose links should keep working. See [Replacing the secret](#replacing-the-secret). |
| `RAG_PUBLIC_URL` | the address students use, e.g. `https://rag.example.edu` (https unless it is localhost). The app then also answers to that host name. |
| `RAG_EMBED_ORIGINS` | optional; only to show the app inside a Moodle page. Space- or comma-separated origins allowed to frame it, e.g. `https://moodle.example.edu`. |

The app refuses to start if the secret is short, `RAG_ACCOUNTS` is not 1, or the URLs are not well formed.

## Make a link

As an administrator or a teacher of the course, pick the course on the page and press **Moodle link**, or run:

```
python webapp.py launch-link COURSE_ID --days 30
```

The link works for 1 to 365 days (default 30). In Moodle: *Add an activity or resource → URL*, paste the link, and under *Appearance → Display* choose **In pop-up** or **New window** (the safe choice) or **Embed** (see below).

If the visitor is already signed in to a real account (a teacher testing the link), the link is refused with a message rather than replacing that session: sign out or use a private window.

What a link does: it signs the visitor in as the account `moodle-course-<id>`, a student enrolled in that one course. They can ask and watch; they cannot upload, process, change settings or see other courses. Everyone following the same link shares that account, so the app does not know who asked what.

## Embedding in a Moodle page (optional)

Set `RAG_EMBED_ORIGINS`, make the link with `--embed` (or tick it through the API: `GET /api/courses/<id>/launch-link?embed=true`) and use Moodle's *Embed* display. The session cookie is then `SameSite=None; Secure; Partitioned`, which browsers need for a framed page. It works in current Chrome, Edge and Firefox. **Safari and some privacy settings block cookies in frames**; those users see a sign-in page instead, so also give them the plain link, which opens in its own tab and works everywhere. Only the sites in `RAG_EMBED_ORIGINS` may frame the app; with it unset nothing may (`X-Frame-Options: DENY`).

## Revoking

- One link: wait for it to expire; links cannot be revoked one at a time.
- One course, all links so far: delete the `moodle-course-<id>` account as an administrator, with `DELETE /api/users/<id>`. The links are refused and open visits end at once. Then make a new link for Moodle; the first visit makes the account again. The same happens by itself when a teacher is removed from the course, gets another role or is deleted.
- One course, for good: remove `moodle-course-<id>` from that course's students. Visitors stop reading at once, the links made so far are refused, and new ones open nothing until you add the account to the course again (the old links stay refused).
- All links: change `RAG_LAUNCH_SECRET` and restart, without listing the old one in `RAG_LAUNCH_OLD_SECRETS`.
- [Restoring a backup](BACKUP.md) ends every link made before it, because course numbers can be given out again. Make new links and replace the old ones in Moodle.
- An administrator who leaves: their links are not ended by removing them, because they could make links for every course. Change the secret, or end the links course by course as above.
- Sessions already open: they end as said above, or by themselves after 8 hours; changing the secret does not end them. An answer or a part of a video already being sent is finished.

## Replacing the secret

To change the secret without breaking the links already in Moodle:

1. Put the current secret in `RAG_LAUNCH_OLD_SECRETS`, set `RAG_LAUNCH_SECRET` to a new one, and restart. New links use the new secret; old links still work.
2. When the last old link has expired (30 days by default, a year at most) or been replaced in Moodle, remove the old secret and restart.

If the old secret has leaked, skip step 1: anyone who has it can make links for as long as it is listed.

Each link names the secret that signed it by a short id (`key=`), which does not reveal the secret. Links made before this existed have no id and are checked against every listed secret.

## Checked and not checked

Checked by the test suite (`tests/test_launch.py`): signature, expiry, tampering, course scoping, read-only role, no password sign-in to the launch account, frame headers, host allow-list, cookie attributes, the command and the start-up checks.

Not checked: a real Moodle site, a real HTTPS proxy, and real browsers' handling of framed cookies. Try one course with the plain link first, then embed.

## Why not LTI 1.3

LTI 1.3 would also give you the Moodle user's name and role, but needs more than this app should take on: a public HTTPS address and registered keys on both sides (as above), a JWT/RSA library as a new dependency, the app fetching Moodle's public keys over the network (it is otherwise fully offline), and storing per-site platform settings. It would still need the same host, cookie and frame changes. If you need per-student identity in the app, the plan below is the next step.

## Plan for LTI 1.3

Not built. This is what it would take, in the order to build it. Signed links stay as they are; a site uses either.

**What it adds:** each student gets their own account, made from the identity Moodle vouches for, and teachers arrive as teachers. **Left out:** sending grades back, reading the class list, and picking content from inside Moodle (the Assignment and Grade, Names and Role, and Deep Linking services).

1. **Registration.** The operator adds this app in Moodle as an LTI 1.3 external tool, and gives the app what Moodle shows for it: platform id (issuer), client id, deployment id, and the addresses of its sign-in page and public keys. One registration, read from settings and checked at start-up like the ones above.
2. **Sign-in request.** A route for Moodle's login initiation: check the issuer and client id, make a random `state` and `nonce`, keep them for a few minutes for one use, and redirect to Moodle's sign-in page. The redirect address is fixed by `RAG_PUBLIC_URL`, never taken from the request.
3. **Launch.** A route that receives the signed token by form post. Check `state`, the signature (RS256 only) against Moodle's public keys, then issuer, audience, expiry, nonce, deployment id, message type and version. Any failure is one plain refusal, with the reason in the server's log.
4. **Keys.** Fetch Moodle's public keys over HTTPS, keep them, and fetch again only when a token names an unknown key, with a limit on how often. This is the app's only outgoing call to Moodle.
5. **People and courses.** Match an account on issuer plus the token's subject, never on name or email, and store neither unless needed. An administrator maps each Moodle course to a course here once; an unmapped one is refused with a message saying so. Map Moodle's teacher role to a teacher assigned to that course only, never to an administrator.
6. **Frames.** The post arrives from another site, so the `state` cookie needs the same `SameSite=None; Secure; Partitioned` treatment as embedding has now, and the same advice for Safari: open in a new window.

**Needs a decision first:** a JWT library with RSA support as a new dependency (do not write one); that the app may call Moodle, when it is otherwise offline; and how long student accounts and their questions are kept, since they become personal data.

**How to test it:** a fake platform in the test suite that signs tokens with its own key, with one refused token for every check in step 3. Then a real Moodle test site, before any class uses it.
