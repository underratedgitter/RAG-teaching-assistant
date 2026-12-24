# Sellability Research Report

**Date researched:** 2026-12-23 UTC / 2026-12-24 IST  
**Repository baseline:** commit `c08d9da` (`main`, post-PR #42)  
**Scope:** Research only — no code modified, no accounts created, no paid plans bought, no large models downloaded.  
**Excluded overlap:** Open PR #43 (`WHISPER_CONDITION_ON_PREVIOUS_TEXT=0` default, `WHISPER_INITIAL_PROMPT`, reranker context/safe truncation, 12 unanswerable eval questions + evidence-sent metric in `evals/run.py`) is not repeated here.

> **Legend — Verified vs Estimated**
> - **Verified:** Observed directly in repository files (`file:line`) or returned by web lookups on 2026-12-23/24. Where a price came from a third-party blog/aggregator instead of an official pricing page, that is labeled explicitly.
> - **Estimated / Judgment:** Hosting cost math, buyer prioritization, sales-impact vs effort rankings, and qualitative switching hypotheses.

---

## Executive Summary

This repository is a clean, unusually well-tested, self-hosted lecture Q&A tool (`MIT`, ~6,000 lines of app code, zero pickle, per-course isolation, optional scrypt auth, SQLite vector store, Moodle signed links, per-course Whisper language). Its real differentiators against SaaS competitors are **zero per-sale commission**, **local/private lecture processing** (no third-party LLM training or cloud egress), and **timestamped citations computed from retrieval rather than hallucinated by the model**.

The **two best buyers** right now are:
1. **Small-to-mid Indian coaching institutes (50–1,000 students)** — tired of ₹16k–₹3.6L/yr SaaS fees and 5–10% revenue cuts, already recording lectures, desperate for 24/7 timestamped doubt-solving in English/Hindi/Hinglish.
2. **College / university departments (India & abroad, especially Moodle-using STEM labs)** — priced out of Panopto/Kaltura/Echo360 ($7.5k–$130k+/yr), constrained by FERPA/DPDP/GDPR privacy rules, and already close to the repo's existing Moodle signed-link workflow.

The biggest blockers to closing paid deals are **missing per-course instructor roles**, **mobile-unfriendly UI**, **zero teacher analytics**, **no built-in backup/restore or transcript export**, **no one-command HTTPS production deployment / rate limiting**, **Hinglish accuracy limits on small default models**, and **licensing traps when redistributing the Docker image (`ffmpeg` GPLv2+) or upgrading to `Qwen2.5 3B` (non-commercial research license)**.

---

## 1. Who Would Pay, What They Use Today, and Why They Would Switch

### Buyer Segment Overview *(Judgment + Verified Competitor Pricing)*

| Buyer segment | Typical budget / willingness to pay | What they use today | Why they would switch | Why they might *not* |
|---|---|---|---|---|
| **Indian coaching institutes** (JEE/NEET/UPSC/CAT/coding, 50–1,000 students) | ₹15k–₹1.2L/yr (often sensitive to per-student or % fees) | Classplus, Graphy, Edmingle, Knorish, YouTube unlisted + WhatsApp/Telegram groups | Cut 5–10% revenue cuts and recurring per-student AI add-ons; 24/7 timestamped "doubt assistant" over *their own* recorded lectures; lectures stay on institute hardware (anti-leak posture if DRM is added) | Want branded Android app, DRM/anti-screen-recording, payments, live classes, and quizzes; weak out-of-the-box Hinglish unless using larger Whisper + `bge-m3` |
| **Colleges & university departments** (India & abroad, 50–2,000 students) | $1k–$10k/yr per department (tight IT budgets; free/open-source preferred) | Moodle + local MP4/Panopto/Kaltura/Echo360; Google Workspace for Education (NotebookLM); Open WebUI | Self-hosted data sovereignty (FERPA/DPDP/GDPR); fraction of campus-wide Panopto/Kaltura contracts; timestamped answers from *only* the professor's lectures; already compatible with Moodle links (`docs/MOODLE.md`) | Demand LTI 1.3, SSO, accessibility (WCAG), SLA/vendor security review (VECS/HECVAT), IT-managed HTTPS/backups |
| **Online course creators** (India & abroad) | ₹25k–₹1L/yr (India) or $30–$400/mo (abroad) | Graphy, Knorish, Teachable, Kajabi, CustomGPT.ai, Chatbase | Own their content & avoid 5–10% cuts (Graphy Launch / Teachable Starter) or $99–$499/mo chatbot fees | Most creators want marketing funnels, checkout, email sequences, and hosting — not a standalone Docker server to maintain |
| **Corporate training / L&D** | $100–$500+/mo or $13+/user/mo (300-user mins) | TalentLMS, Sana AI (Workday), Panopto Enterprise, AnythingLLM, Open WebUI | On-prem privacy for proprietary SOPs/recorded town halls; no per-seat cloud tax | Expect SCORM/xAPI, Okta/Entra SAML SSO, SOC 2, audit logs, SLA support, multi-format docs (PDF/PPTX/Confluence) |
| **Individual students (B2C)** | $4–$15/mo | Mindgrasp, Turbolearn (Turbo AI), Khanmigo, NotebookLM | One-time free self-host if technical | Too technical to install Ollama + ffmpeg + Docker; unlikely to pay for a self-hosted tool when consumer SaaS handles PDFs + YouTube + mobile recording |

### Real Competitors, Prices, and Sources *(Verified as seen on 2026-12-23/24)*

#### India Market

| Competitor | Segment | Listed Price | Source type & URL (seen 2026-12-24) |
|---|---|---|---|
| **Classplus** | Coaching institutes (branded app + LMS) | **₹15,999–₹29,999/yr (+GST)** starter/1-yr; **₹39,999 (+GST)** for 2-yr plan (promotional pages vary; quote-based for iOS/enterprise) | Aggregator/comparison: [allcoaching.in](https://allcoaching.in), [synappses.in](https://synappses.in) (official site `classplusapp.com` — custom quotes vary by demo) |
| **Graphy** | Indian course creators & coaching | **Launch:** ₹24,999/yr + **10% per sale** (min ₹10); **Grow:** ₹49,999/yr + **7.5%**; **Rise:** ₹99,999/yr + **5%** (+GST & gateway fees) | Official pricing: [graphy.com/pricing/](https://graphy.com/pricing/); tier breakdown: [synappses.in/blog/graphy-pricing-india](https://synappses.in/blog/graphy-pricing-india) |
| **Edmingle** | Coaching businesses & skilling academies | **Core:** ~₹7,499/mo (billed annually); **Prime:** ~₹14,999/mo; **Power:** ~₹29,999/mo; 0% platform commission | Aggregator: [sikhami.com/edmingle-alternative/](https://sikhami.com/edmingle-alternative/) (official site: `edmingle.com`) |
| **Knorish** | Coaching & knowledge-commerce academies | **Professional:** ~₹9,799–₹11,799/mo; 0% commission, 300 GB video storage, 5 co-admins; higher **Power** tier adds AI search/chatbots | Official site: `knorish.com` (referenced via web search 2026-12-24; verify live promo pricing before quoting) |

#### Abroad / Global Market

| Competitor | Segment | Listed Price | Source type & URL (seen 2026-12-24) |
|---|---|---|---|
| **Panopto** | Universities & enterprise video | Custom quote; aggregators report starting **~$7,500/yr**; AWS Marketplace education tier examples listed around **$20,000/yr** (up to 1,000 active users) | Official: [panopto.com/pricing/](https://www.panopto.com/pricing/); estimate/aggregator: `guidde.com`, AWS Marketplace (`amazon.com`) |
| **Kaltura** | Higher education lecture video | Custom FTE-based quote; UK framework data cited from **~£9,000/yr min** (~£0.75/FTE base) up to **£130,000+/yr** for large universities | Aggregator citing public framework: [vodlix.com/blog/kaltura-pricing](https://vodlix.com/blog/kaltura-pricing) (official UK G-Cloud listing: `service.gov.uk`) |
| **Echo360** | Higher education lecture capture | Custom quote (no public price list); scales by active student seats + hardware capture needs | Official: [echo360.com/education/](https://echo360.com/education/) |
| **Teachable** | Course creators | **Starter:** $29/mo annual ($39 monthly) + **7.5%** fee, 5 products; **Builder:** $69/mo annual ($89 monthly), 0% fee; **Growth:** $139/mo annual ($189 monthly), 0% fee, 5 admins | Third-party pricing breakdown: [zanfia.com/blog/teachable-pricing/](https://zanfia.com/blog/teachable-pricing/) (official: `teachable.com`) |
| **Kajabi** | All-in-one creators | **Basic:** $143/mo annual ($179 monthly); **Growth:** $199/mo annual ($249 monthly); **Pro:** $399/mo annual ($499 monthly); 0% revenue share (extra 0.5–2% fee if not using Kajabi Payments) | Third-party breakdown: [freshlearn.com/blog/kajabi-pricing/](https://freshlearn.com/blog/kajabi-pricing/) (official: `kajabi.com`) |
| **Khanmigo** | K–12 teachers, learners, districts | Teachers: **Free** (supported regions, prep tools only); Learners/Parents: **$4/mo or $44/yr** (US); Schools/Districts: custom quote | Official: `khanmigo.ai` / `khanacademy.org` (via web search 2026-12-24) |
| **Google AI Pro for Education (incl. NotebookLM)** | Schools & universities | Suggested MSRP **$20/user/mo** (annual commitment) add-on on Google Workspace for Education (consumer AI Plus cited around ~$4.99/mo) | Official announcement & guides via web search 2026-12-24 (`google.com`) |
| **CustomGPT.ai** | RAG Q&A chatbots (doc/video) | **Standard:** $89/mo annual ($99 monthly, 1k queries/mo); **Premium:** $449/mo annual ($499 monthly, 5k queries/mo); Enterprise custom | Official: [customgpt.ai/customgpt-pricing-explained/](https://customgpt.ai/customgpt-pricing-explained/) |
| **Chatbase** | RAG Q&A chatbots | **Hobby:** $32/mo annual ($40 monthly, 700 credits); **Basic:** $120/mo annual ($150 monthly, 4k credits); **Business:** $400/mo annual ($500 monthly, 15k credits); branding removal **+$99/mo** | Third-party tracker: [aide.app/compare/chatbase-pricing](https://aide.app/compare/chatbase-pricing) (official: `chatbase.com`) |
| **AnythingLLM** | Self-hosted RAG (direct OSS rival) | Self-hosted Docker/Desktop: **Free (MIT)**; Cloud Basic **~$50/mo**, Pro **~$99/mo** (BYO LLM keys); Enterprise custom | Official: [anythingllm.com/cloud](https://anythingllm.com/cloud) |
| **Open WebUI** | Self-hosted Ollama UI (direct OSS rival) | Community self-host: **Free**; custom Open WebUI License **forbids removing branding for >50 users** without an Enterprise agreement (custom quote) | Comparison/license note: [onyx.app/alternatives/open-webui](https://onyx.app/alternatives/open-webui) (official: `openwebui.com`) |
| **Sana AI / Sana Learn** | Corporate L&D | Custom quote; **300-user minimum**, indicative **~$13/user/mo** (often multi-year) | Aggregator: `educate-me.co` (official: `sanalabs.com`) |
| **TalentLMS** | SMB corporate training | **Free** (5 users); **Core:** $119/mo annual (40 active users); **Grow:** $229/mo annual (70 users); **Pro:** $449/mo annual (100 users) | Aggregator: [vorec.ai/blog/talentlms-pricing](https://vorec.ai/blog/talentlms-pricing) (official: `talentlms.com`) |
| **Mindgrasp** | B2C students | Short trial, then **~$5.99–$14.99/mo** depending on tier/billing | Aggregator/review: `whisprinote.com` (official: `mindgrasp.ai`) |
| **Turbolearn (Turbo AI)** | B2C students | Free (~2 hr/mo cap); Pro **~$5.99–$9.99/mo** annual; Unlimited **~$15–$20/mo** (~$70–$120/yr) | Aggregator: `courseplatformsreview.com`, `ai-compass.in` (official: `turbo.ai`) |

*(Note on pricing volatility: SaaS vendors change plans often; verify live vendor checkout pages directly before publishing marketing comparisons.)*

### Why the Two Best Buyers Beat the Alternatives *(Judgment)*

1. **Indian Coaching Institutes (50–1,000 students)** — *Best revenue-per-feature fit if positioned as a "self-hosted AI doubt assistant add-on" beside their existing WhatsApp/Classplus/YouTube stack.* Unlike Teachable/Kajabi/Graphy, you don't have to rebuild checkout, funnels, or mobile stores first — just beat 5–10% cuts and expensive AI add-ons on timestamped lecture Q&A.
2. **Moodle-using College / University Departments (50–2,000 students)** — *Best product-code fit today.* The codebase already isolates courses, supports read-only signed Moodle links (`docs/MOODLE.md`), avoids cloud egress (huge for FERPA/DPDP/GDPR), and undercuts Panopto/Kaltura ($7.5k–$130k+/yr) by 5–20× if sold as a supported departmental appliance or managed self-host (e.g., $500–$2,500/yr or ₹25k–₹1.2L/yr).

---

## 2. Gap Analysis for the Two Best Buyers

### What Already Exists vs. What Is Missing

| Capability | Exists in Code Today *(Verified)* | Missing for **Indian Coaching Institutes** | Missing for **Colleges / Departments** |
|---|---|---|---|
| **Several teachers & classes** | Separate courses with isolated folders `courses/<id>/` (`rag_assistant/web.py:223-239`, `rag_assistant/store.py:37-41`). Two roles only: global `instructor` and `student` (`rag_assistant/store.py:18,26`). **Global instructor sees ALL courses and ALL users** (`rag_assistant/access.py:189-197,310`). | Per-batch / per-teacher scoping so Faculty A cannot edit/delete Faculty B's batch or see another branch's student list. Course deletion/archiving UI (no DELETE route for courses in `rag_assistant/access.py:210-235`). | Per-course teacher role (explicitly flagged as needed in `docs/MOODLE.md:83`); course TA role (answer/upload without user-admin powers); department/semester grouping. |
| **Student sign-in** | Optional `RAG_ACCOUNTS=1` with salted scrypt (`N=2^15, r=8, p=3`, `rag_assistant/passwords.py:12-14`), HttpOnly SameSite=Strict 8h sessions (`rag_assistant/store.py:20,152-162`, `rag_assistant/access.py:268-270`), CSRF token, 5-try/15-min lockout (`rag_assistant/access.py:42-43`). Instructors add students **one by one** (`rag_assistant/web_static/app.js:388-401`, `rag_assistant/access.py:225-226`). | Phone/OTP or Google sign-in; CSV bulk enrollment (typing 300 student passwords manually is a dealbreaker); self-service password reset / "forgot password" (none exists — only authenticated `POST /api/me/password`, `rag_assistant/access.py:221`); payment/expiry-date access cutoffs. | Campus SSO (SAML 2.0 / OIDC / Google / Microsoft Entra); CSV/roster bulk import & end-of-semester bulk unenroll; password reset flow; per-user lockout hardening (currently any attacker can lock a known username for 15 min, noted in `README.md:302`). |
| **Joining an LMS (LTI)** | Signed HMAC-SHA256 Moodle launch links (`rag_assistant/launch.py`, `docs/MOODLE.md`), optional iframe embedding (`RAG_EMBED_ORIGINS`, `SameSite=None; Secure; Partitioned`), secret rotation via `RAG_LAUNCH_OLD_SECRETS`. **Shared account** `moodle-course-<id>` — no per-student identity (`docs/MOODLE.md:36`). | Not usually needed (most small Indian coaching centers use WhatsApp/Classplus, not Moodle). Useful only for larger institutes running Moodle. | **LTI 1.3** (`docs/MOODLE.md:69-87` outlines the plan, not built) so Moodle passes real user ID + role; Canvas / Blackboard / D2L testing; Safari blocks partitioned iframe cookies (`docs/MOODLE.md:40`). |
| **Hindi & Hinglish lectures** | Per-course `language` column in SQLite (`rag_assistant/store.py:40,185-190`), dropdown includes `hi`, `mr`, `gu`, `bn`, `ta`, `te`, `auto` (`rag_assistant/web_static/app.js:271-275`). BM25 tokenizer explicitly preserves Devanagari vowel signs (`rag_assistant/keywords.py:19-21`). Prompt tells LLM to answer in question's language (`rag_assistant/answer.py:50`). Default `EMBED_MODEL=nomic-embed-text` (`rag_assistant/config.py:13`) is English-centric; `bge-m3` is only suggested in `README.md:280`. | **Major accuracy gap.** Out-of-the-box Whisper WER on Hindi-English code-switched audio ranges ~37–68%+ and forcing `language="hi"` converts English terms into Devanagari ([CoSHE-Eval / GitHub](https://github.com/co-speech/coshe-eval) — *note: link is search-summarized, verify exact benchmark*). Default `base`/`small` Whisper + `nomic-embed-text` + `qwen2.5:1.5b` is weak for Hinglish. UI labels are English-only (`index.html`). `MENTION` regex (`app.js:184`) matches English `"Video N ... M:SS"` only — won't hyperlink Hindi `"वीडियो 1"` replies. No tested real-model Hinglish eval yet (`README.md:280`). | Same gaps for Indian colleges (Hindi/regional lectures) and non-English universities abroad. Also `CHARS_PER_TOKEN = 3` (`rag_assistant/answer.py:85`) over/under-estimates non-Latin scripts differently (Devanagari tokenizes far less efficiently per char in many LLMs — risk of hitting context budget unevenly). |
| **Uploading from YouTube / Drive** | Manual file upload only: `.mp4 .avi .mkv .mov` with magic-byte check, 2 GB default limit (`rag_assistant/web.py:49-79,314-332`, `rag_assistant/media.py:8`). Atomic `.partial` rename. No URL import, no chunked/resumable upload, no multi-file queue in web UI (`app.js:132` reads `files[0]` only!). No PDF/slide ingestion. | Bulk playlist/folder ingestion (teachers already have 100+ videos on Google Drive or YouTube); resumable multi-file upload for flaky Indian broadband; PDF notes/DPP/slide Q&A. **Legal warning:** automating YouTube downloads via `yt-dlp` violates YouTube ToS (see Section 3 & 4) — prefer **Google Drive API / OAuth** or **creator's own YouTube Studio export / captions**. | Same: Panopto/Kaltura/Zoom/Drive/OneDrive import, **PDF lecture slides & syllabus** ingestion alongside video, multi-file upload queue. |
| **Usage reports for the teacher** | **None.** `/ask` (`rag_assistant/web.py:344-366`) returns the answer and stores **zero** logs of questions, low-relevance hits, timestamps clicked, or active students. Uvicorn runs at `log_level="warning"` (`rag_assistant/web.py:546`). | High-value renewal driver: "Top 20 doubts this week", "Questions the lectures couldn't answer" (content gaps!), most-replayed timestamps, active student counts. Must comply with DPDP under-18 rules (no behavioral profiling/ads). | Aggregate topic/confusion heatmaps, unanswered-question queue for TAs, adoption metrics to justify next year's department budget. Shared `moodle-course-<id>` account cannot attribute usage per student until LTI 1.3 ships. |
| **Quizzes** | **None.** Only free-text Q&A (`rag_assistant/web.py:344`). | Practice MCQs / mock-test snippets generated from a lecture with timestamped explanations (huge for JEE/NEET/UPSC prep). Needs a stronger model than `qwen2.5:1.5b` to avoid bogus distractors. | Low-stakes formative flashcards / lecture-check questions exported to Moodle GIFT/QTI format. |
| **Exports** | **None in UI or API.** Raw `jsons/*.json` transcripts sit on disk only. | Export clean transcript / summary notes (Markdown/PDF) for WhatsApp/Telegram revision groups; export Q&A log CSV. | **SRT/VTT captions** (accessibility/WCAG compliance!), Markdown/PDF study guides, Moodle-compatible question export, data-subject export JSON for GDPR/DPDP requests. |
| **Mobile use** | Viewport meta tag exists (`index.html:5`), **but `style.css` is 19 lines** with fixed `#question { width: 70% }` (`rag_assistant/web_static/style.css:11`), no media queries, no PWA manifest, no touch-friendly spacing, no HLS/adaptive bitrate video (streams full raw MP4 via `FileResponse`, `rag_assistant/web.py:369-374`). | **Dealbreaker in India** where most coaching students study on budget Android phones over 4G/5G. Multi-GB raw MP4 seeking stalls on mobile data; no offline/audio-only low-data mode; no Android wrapper/PWA. | Mobile browser usability matters for campus students checking lectures on the bus; **Safari blocks partitioned iframe cookies** (`docs/MOODLE.md:40`). |
| **Hosting cost per student** | Designed to run locally on 1 machine; SQLite vector store keeps search RAM ~12 MB/block (`rag_assistant/vectorstore.py:27`). No multi-node architecture, no cloud CDN, no autoscaling. | See bottom-up estimate table below (**₹5–₹35/student/mo** CPU-only; **₹35–₹120/student/mo** dedicated GPU). | See estimate table below (**$0.05–$0.80/student/mo** depending on scale & whether GPU is burst or 24/7). |

### Estimated Hosting Cost per Student *(Calculated Estimates — Assumptions Stated)*

Verified infrastructure unit prices (seen 2026-12-24):
- **Hetzner Cloud (EU, CPU VPS):** shared vCPU entry **€3.79–€15.99+/mo**, dedicated CCX **€12.49–€80+/mo** with 20 TB egress ([hetzner.com/cloud-singapore/](https://www.hetzner.com/cloud-singapore/), aggregator `kuberns.com`).
- **RunPod (GPU):** NVIDIA L4 (24 GB) **~$0.69–$0.78/hr** Secure Cloud (~$0.44/hr spot); RTX 4090 **~$0.34/hr** Community / **$0.69–$0.89/hr** Secure ([runpod.io/gpu-models/l4](https://www.runpod.io/gpu-models/l4), `deploybase.ai`).
- **E2E Networks (India, INR, excl. GST):** T4 (16 GB) **₹30/hr**, L4 (24 GB) **₹49/hr**, A100 40 GB **₹179/hr**, A100 80 GB **₹189/hr** ([e2enetworks.com/pricing](https://www.e2enetworks.com/pricing)).

*Assumptions (estimates only, not benchmarked):* ~100 hrs of H.264 720p lecture video (~50–100 GB disk), 5–15 questions/student/week, FX ~₹85–90/USD & ~€0.92/USD, **excluding** video CDN egress if students stream heavily (1 GB/student/mo egress would add cost unless cached via Cloudflare/R2 or self-hosted LAN).

| Scenario | Infra setup | Est. monthly infra cost | 50 students | 200 students | 1,000 students |
|---|---|---|---|---|---|
| **Small CPU self-host** (abroad, `qwen2.5:1.5b`, `nomic-embed-text`, low concurrency) | Hetzner dedicated 4–8 vCPU, 16–32 GB RAM + 160 GB disk | **~€40–€80/mo** (~$44–$87) | **~$0.88–$1.74** | **~$0.22–$0.44** | *Too slow at peak* |
| **India burst-GPU ingestion + CPU Q&A** *(recommended low-cost pattern)* | VPS (~₹1,500–₹3,000/mo) + E2E L4 **10 hrs/mo** for Whisper transcription (`₹49 × 10 = ₹490`) | **~₹2,000–₹3,500/mo** (~$22–$40) | **₹40–₹70** ($0.44–$0.80) | **₹10–₹18** ($0.11–$0.20) | *Needs bigger Q&A node* |
| **India always-on L4 GPU** (fast `qwen2.5:7b` + `bge-m3` + Hinglish Whisper) | E2E Networks L4 24/7 (`₹49 × 730 ≈ ₹35,770/mo`) + storage (~₹1,000–₹2,000) + 18% GST | **~₹43k–₹45k/mo** (~$480–$510) | **₹860–₹900** *(overkill)* | **₹215–₹225** ($2.40–$2.55) | **₹43–₹45** ($0.48–$0.51) |
| **Global always-on L4 GPU** (abroad) | RunPod Secure L4 24/7 (`$0.69 × 730 ≈ $504/mo`) + storage | **~$520–$560/mo** | **$10.40–$11.20** | **$2.60–$2.80** | **$0.52–$0.56** |

> **Key takeaway for pricing:** On **CPU-only** or **burst-GPU**, hosting undercuts Chatbase ($120–$400/mo) and CustomGPT ($89–$449/mo) drastically once you have ≥100 students. An always-on GPU only makes unit-economics sense above **~250–500 active students per server** (or multi-tenant SaaS sharing one GPU across institutes).

---

## 3. Weak Points a Careful Buyer Would Find

1. **Wrong or unsupported answers (and unmeasured real-world accuracy)**
   - Default `ANSWER_MODEL` is `qwen2.5:1.5b` (`rag_assistant/config.py:14`), which `README.md:308` candidly admits gives "plainer" answers and can struggle on subtle reasoning or Hindi/Hinglish.
   - `SIMILARITY_THRESHOLD = 0.3` (`rag_assistant/answer.py:34`) is explicitly noted as *not validated for every embedding model* (line 32–33). Switching to `bge-m3` or `embeddinggemma` shifts cosine score distributions, causing silent over-fallback or false confidence.
   - `evals/` contains **3 synthetic lectures** and the README only reports metrics with **stand-in word-overlap vectors** — **zero real Whisper/Ollama/faithfulness scores have been measured** (`README.md:392`, PR #43 body).
   - While `Sources:` is safely built from retrieval (`rag_assistant/answer.py:173-189`), the **clickable timestamps inside the prose** (`MENTION` regex in `rag_assistant/web_static/app.js:184`) parse model-written text; if `qwen2.5:1.5b` writes the wrong minute for a valid video number, the button jumps to the wrong moment.

2. **Privacy of student data**
   - **India DPDP Act 2023 + Rules 2025:** Anyone under **18** is a "child" requiring **verifiable parental consent** (Rule 10, e.g., DigiLocker/verified adult identity), with a **strict ban on behavioral monitoring/tracking and targeted ads** and penalties up to **₹200 crore** ([dpdp.ind.in/guide/dpdp-for-schools](https://dpdp.ind.in/guide/dpdp-for-schools), verified 2026-12-24). Coaching institutes are generally **commercial B2C entities**, not recognized schools benefiting from the narrow core-education exemption.
   - **US FERPA ("school official" exception):** Institutions can use an AI vendor without parental consent *only* under direct institutional control, legitimate educational interest, strict no-re-disclosure, and **zero model training** ([FPF Oct 2024 guide](https://fpf.org/wp-content/uploads/2024/10/Ed_AI_legal_compliance.pdf_FInal_OCT24.pdf)). Self-hosting is a *huge advantage* here — **zero data leaves to external AI trainers** — but buyers still need DPAs, deletion schedules, and access audit logs.
   - **Code gaps:** `webapp.db` is unencrypted SQLite on disk; no automated retention/deletion/data-export workflow for students; `moodle-course-<id>` mixes sessions without per-student accountability; any `instructor` sees **every** student across **every** course (`rag_assistant/access.py:310`); `LOGIN_FAILURES` throttling (`rag_assistant/access.py:42-43`) allows username-lockout DoS for 15 minutes; no TLS built in (operators must configure Caddy/nginx themselves).

3. **Copyright & piracy of lectures**
   - **No DRM, watermarking, or download prevention:** `/api/courses/<id>/videos/{number}` returns the raw MP4 via `FileResponse` (`rag_assistant/web.py:369-374`). Any enrolled student can download the entire course video with right-click or `curl` and share it on Telegram — a **major objection for Indian coaching institutes**.
   - No dynamic watermarking (student username/phone overlay), no signed short-lived playback URLs, no HLS encrypted streaming.
   - If a buyer uploads copyrighted third-party lectures (e.g., downloaded YouTube videos or publisher videos), the platform has no consent attestation or takedown workflow.

4. **Speed and hardware needed**
   - **Serial processing queue:** `JobRunner` runs **one worker thread** across *all* courses (`rag_assistant/jobs.py:43-50`, `store.py:249-256`). If one instructor uploads 20 hours of lecture on CPU, every other course waits behind it.
   - **Non-streaming answers:** `answer.py:588` sends `"stream": False` to Ollama, so students stare at `"Thinking..."` until the full reply completes (seconds on GPU, 15–60s+ on a busy CPU with `qwen2.5:7b` or concurrent students).
   - **No Metal acceleration for Whisper:** CTranslate2 lacks Metal on macOS (`README.md:191`); Hinglish accuracy usually needs `large-v3` / `turbo` + `bge-m3` (~2.1 GB vs 500 MB `nomic-embed-text`), which quickly demands a GPU.
   - **Concurrency blind spot:** No request rate limit or queue cap on `/ask` (`rag_assistant/web.py:344`) — 30 students hitting Ask simultaneously during an exam night will saturate CPU/GPU and trip `OLLAMA_TIMEOUT` (120s).

5. **Installation & operations**
   - `scripts/start.sh` / `start.bat` launches the **single-user Tkinter desktop app**, not the multi-user web app.
   - Deploying the web app for real students requires manually configuring Docker Compose, pulling Ollama models, creating the first instructor via CLI, setting `RAG_ACCOUNTS=1`, `RAG_LAUNCH_SECRET`, `RAG_PUBLIC_URL`, and putting **Caddy/nginx/Traefik with TLS** in front (`docs/MOODLE.md:9`).
   - Non-technical coaching owners cannot self-install this without a turnkey script, VPS image, or managed setup.
   - Note: `Dockerfile` does **not** include `requirements-rerank.txt` (`README.md:155`).

6. **Backups & disaster recovery**
   - No automated backup command, UI button, or schedule. `docs/INSTALL.md:45-47` gives only a manual `docker run ... tar czf` snippet (which is not SQLite-snapshot-safe if run while `webapp.db` / `vectors.db` are being written).
   - Operational landmine documented in `README.md:302`: deleting `webapp.db` without deleting `courses/` causes newly created course IDs to **collide with and expose old course folders**!
   - No off-site S3/Backblaze/Google Drive backup hook, and no restore verification.

---

## 4. Licensing & Legal Check for Selling

> *Disclaimer: I am not a lawyer. Items marked **Needs a lawyer** require qualified IP/privacy counsel before commercial sales or redistribution.*

### Component-by-Component License Audit *(Verified 2026-12-23/24)*

| Component | Source / Role | License | Commercial SaaS (hosted) | Redistribute (Docker / appliance / desktop) | Needs a lawyer? |
|---|---|---|---|---|---|
| **This repository** | `LICENSE:1-21` | **MIT** (Copyright 2026 Suraj Patel) | Allowed | Allowed (keep copyright + notice) | No (assuming you own all contributor commits) |
| **`faster-whisper`**, **`CTranslate2`**, **OpenAI Whisper weights** | `requirements.txt:8`, runtime | **MIT** | Allowed | Allowed (keep notices) | No |
| **`Ollama`** | External service in `docker-compose.yml:13` | **MIT** | Allowed | Allowed (keep notice) | No |
| **`FastAPI`** | `requirements-web.txt:3` | **MIT** | Allowed | Allowed | No |
| **`uvicorn`** | `requirements-web.txt:4` | **BSD-3-Clause** | Allowed | Allowed | No |
| **`numpy`**, **`pandas`** | `requirements.txt:13-14` | **BSD-3-Clause** | Allowed | Allowed | No |
| **`requests`** | `requirements.txt:12` | **Apache-2.0** | Allowed | Allowed (keep NOTICE if any) | No |
| **`fastembed`** | `requirements-rerank.txt:4` (optional) | **Apache-2.0** | Allowed | Allowed | No |
| **`onnxruntime`** | Transitive dep of `faster-whisper`/`fastembed` | **MIT** | Allowed | Allowed | No |
| **`nomic-embed-text`** | Default `EMBED_MODEL` (`config.py:13`) | **Apache-2.0** | Allowed | Allowed | No |
| **`bge-m3`** | Recommended Hindi/multilingual embed (`README.md:280`) | **MIT** | Allowed | Allowed | No |
| **`qwen2.5:1.5b`** (also `0.5B`, `7B`, `14B`, `32B`) | Default `ANSWER_MODEL` (`config.py:14`) | **Apache-2.0** | Allowed | Allowed | No |
| **`qwen2.5:3b`** *(watch-out if upgraded!)* | Not default, common upgrade target | **Qwen Research License** (non-commercial restriction!) | **Restricted** | **Restricted** | **YES — avoid `3B`; jump straight to `7B` or check newer Apache-2.0 Qwen models** |
| **`EmbeddingGemma 1` vs `2`** | Supported prefix in `config.py:31` | v1: **Gemma Terms of Use**; v2: **Apache-2.0** | v1: Allowed w/ AUP & restrictions; v2: Allowed | v1: Must pass terms/AUP; v2: Allowed | **YES if using v1** (derivative/AUP terms) |
| **`ms-marco-MiniLM-L-6-v2`** | Example `RERANK_MODEL` (`README.md:149`) | Weights: **Apache-2.0**; training data (**MS MARCO**): **non-commercial research only** ([microsoft.github.io/msmarco/Notice.html](https://microsoft.github.io/msmarco/Notice.html)) | Gray area (widely used commercially, debated) | Gray area | **YES** if selling enterprise/regulated deals — consider alternatives trained on permissive datasets |
| **`PyAV` (`av`)** | `requirements.txt:11` | Python bindings: **BSD-3-Clause**; **bundled binary wheels link FFmpeg** | Check wheel codecs | **GPL/LGPL depends on bundled FFmpeg build flags** | **YES** if shipping pre-built binaries/containers |
| **`ffmpeg` (Debian Bookworm apt)** | `Dockerfile:23` (`apt-get install ffmpeg`) | **GPLv2+** (official Debian builds enable `--enable-gpl --enable-libx264`; see [ffmpeg.org/legal.html](https://www.ffmpeg.org/legal.html)) | Running internally / SaaS (no binary distribution) triggers no GPL source-offer duty (GPLv2, unlike AGPL) | **Distributing the Docker image requires GPLv2 compliance** (provide corresponding source code + GPL notice) **and review H.264/AAC patent exposure** | **YES** before pushing/selling pre-built Docker images or desktop installers |
| **`nvidia-cublas-cu12` / `nvidia-cudnn-cu12`** | `Dockerfile:34` (`WITH_CUDA=1`) | **Proprietary NVIDIA CUDA / cuDNN EULA** | Permitted on NVIDIA hardware | Must follow **Attachment A (Redistributable Components)** — object code bundled into larger app only, not standalone runtime redistribution | **YES** before distributing GPU Docker images/appliances |

### Additional Non-Software Legal Items (**All Need a Lawyer**)
1. **Selling closed-source enhancements vs. MIT repo:** Because the repo is MIT, you *can* build a closed-source commercial edition on top of it — provided you confirm all commits are yours or validly MIT-licensed by contributors (`git shortlog` shows `underratedgitter`, `Suraj`, `Suraj Patel`, `Orca`, `dependabot[bot]`).
2. **Data privacy contracts:** DPDP Act 2023 / Rules 2025 parental-consent + zero-tracking posture (India); FERPA Data Privacy Agreement ("school official" clause, US); GDPR Art. 28 DPA & Art. 17 erasure (EU).
3. **Terms of Service & liability cap:** Disclaimers that AI answers come from small models and may contain errors/omissions (critical for medical/legal/competitive-exam coaching).
4. **Uploaded lecture copyright & YouTube ToS:** Customer warranty/indemnity that they own or have rights to upload lectures; **do not** bundle `yt-dlp` scraping against YouTube's Terms of Service in a commercial product.
5. **Trademarks:** Do not market the product using "Whisper", "Ollama", "Moodle", "Qwen", or "Gemma" in the product name in a way that implies endorsement.
6. **Transitive Python packages:** Full transitive pip dependency trees (e.g., inside `faster-whisper`, `fastapi`, `fastembed`) were **not** individually license-scanned here — run `pip-licenses` before a commercial release.

---

## 5. Five Best Next Changes (1 PR Each), Ranked by Sales Impact / Effort

All five are deliberately **small (1 PR each)**, **zero merge conflict with open PR #43** (none edit `answer.py`, `rerank.py`, `transcribe.py`, `keywords.py`, or `evals/`), and directly unblock paid adoption by **Indian coaching institutes** and **Moodle-using college departments**.

### Rank 1 — Per-Course Instructor Role + Bulk CSV Student Enrollment
- **Why it sells (Impact: Very High | Effort: M):** Unlocks multi-teacher coaching institutes and multi-department colleges. Today every instructor can view/delete every other teacher's courses and every student (`rag_assistant/access.py:189-197,310`), and adding 200 students requires 200 manual form submissions. Also directly completes the prerequisite called out in `docs/MOODLE.md:83` for LTI 1.3.
- **Files touched:**
  - `rag_assistant/store.py` (add `course_role` column on `enrollments` or `course_staff` table + `admin` / `instructor` / `student` helpers, keeping existing instructors grandfathered as `admin` so nothing breaks)
  - `rag_assistant/access.py` (scope `_course_library` and `/courses` list; add `POST /api/courses/{id}/students/import` CSV endpoint with random/initial password summary or invite flag)
  - `rag_assistant/web_static/index.html`, `rag_assistant/web_static/app.js` (minimal CSV file input + role picker for staff)
  - `tests/test_accounts.py`
- **Done check:** Automated tests verify (a) Course A instructor gets `403`/`404` reading/writing/enrolling in Course B, (b) global admin sees all courses, (c) CSV upload of 50 rows validates usernames/passwords, skips duplicates with clear per-row report, and enrolls valid students into *only* that course, (d) existing single-instructor setups migrate transparently without losing access.

### Rank 2 — Mobile-Responsive Web UI + Non-English Citation Links
- **Why it sells (Impact: Very High | Effort: S):** Most Indian coaching students study on phones; right now `style.css` is 19 lines with `#question { width: 70% }` and zero breakpoints. Also `MENTION` in `app.js:184` only turns English `"Video N ... M:SS"` into click-to-seek buttons — Hindi/regional answers lose in-text timestamp jumping.
- **Files touched:**
  - `rag_assistant/web_static/style.css` (responsive flex/grid layout, `@media (max-width: 640px)`, 44px+ touch targets, readable contrast, sticky ask box, clean card layout for mobile video player)
  - `rag_assistant/web_static/index.html` (clean mobile layout wrappers, minimal PWA `theme-color` meta, optional `playsinline` on `<video>`)
  - `rag_assistant/web_static/app.js` (make timestamp regex match `"Video N"` plus localized forms like `"वीडियो N"` or standalone `M:SS` when only 1 video is cited; add multi-file selection loop in `upload()` instead of `files[0]` only)
  - `tests/test_web.py` (verify static HTML/JS constraints + regression test for multi-file and UI asset serving)
- **Done check:** Page passes visual check at `375×812` (mobile) and `1280×800` (desktop) with no horizontal scroll, touch targets ≥44px, `<video>` plays inline on mobile Safari/Chrome dimensions, and selecting 3 MP4s uploads them sequentially with per-file progress.

### Rank 3 — Opt-In Teacher Usage & Unanswered-Questions Report (Privacy-Safe)
- **Why it sells (Impact: High | Effort: S–M):** Gives coaching owners and professors **visible ROI**: "What are my students struggling with this week, and which questions did my lectures fail to answer?" Makes renewals easy. Defaults to **anonymous / course-aggregate** (`RAG_ANALYTICS=0|1`, no student IDs stored unless explicitly opted in) to stay clean under India DPDP under-18 rules and FERPA.
- **Files touched:**
  - `rag_assistant/store.py` (add `question_events` table: `course_id`, `created_at`, `low_relevance`, `top_source_video`, `top_source_start`, `question_text` truncated, optional retention prune helper; **no `user_id` stored by default**)
  - `rag_assistant/web.py` (record event in `ask()` behind `RAG_ANALYTICS=1`; add instructor-only `GET /api/courses/{id}/report` and `GET /api/courses/{id}/report.csv`)
  - `rag_assistant/web_static/index.html`, `rag_assistant/web_static/app.js` (compact "Usage & gaps" panel showing total asks, % low-relevance, top cited timestamps, recent unanswered questions, and CSV download button)
  - New `tests/test_reports.py`
- **Done check:** With `RAG_ANALYTICS=0`, zero rows are written. With `RAG_ANALYTICS=1`, asking 3 normal + 2 low-relevance questions writes aggregate records with **no username/IP/session token**, prunes entries older than `RAG_ANALYTICS_DAYS` (default 90), refuses student role with `403`, and exports valid UTF-8 CSV (CSV-formula-injection escaped for `=`, `+`, `-`, `@`).

### Rank 4 — Safe Backup/Restore CLI + Transcript Export (SRT / VTT / Markdown)
- **Why it sells (Impact: High | Effort: S–M):** De-risks the #1 buyer fear ("what happens if our server crashes, or we upgrade?") and removes the `webapp.db` / `courses/` ID-collision trap (`README.md:302`). SRT/VTT export gives colleges instant **accessibility captions** and gives coaching institutes clean revision text to share.
- **Files touched:**
  - New `rag_assistant/backup.py` (uses Python `sqlite3.Connection.backup()` for consistent online snapshots of `webapp.db` and `vectors.db` + tars `courses/`, `videos/`, `jsons/`, `.embed_cache/` with manifest + SHA-256 check; atomic restore guarding against overwriting non-empty dir unless `--force`)
  - `webapp.py` (add `backup OUTPUT.tgz` and `restore INPUT.tgz` CLI subcommands)
  - `rag_assistant/web.py` (add `GET /api/courses/{id}/videos/{number}/transcript?format=vtt|srt|md` for instructor/enrolled reader from `jsons/`)
  - `docs/INSTALL.md` (replace raw `tar` example with `webapp.py backup` / `restore`)
  - New `tests/test_backup.py`
- **Done check:** `backup` → wipe temp library → `restore` reproduces identical courses, users, enrollments, and searchable index without ID collision; corrupted archive fails checksum cleanly before touching live data; `?format=vtt` and `?format=srt` emit valid timestamped captions verified by parser assertions in pytest.

### Rank 5 — One-Command Production HTTPS Compose (Caddy) + `/ask` Rate Limiting
- **Why it sells (Impact: Medium-High | Effort: S):** Currently going live for students takes manual nginx/Caddy setup, and 30 students clicking Ask at once can overwhelm Ollama. Shipping a copy-paste `docker-compose.prod.yml` (with Caddy auto-HTTPS) + lightweight per-session/IP `/ask` rate limit turns installation from "DevOps afternoon" into "3 env vars and `docker compose up`".
- **Files touched:**
  - New `docker-compose.prod.yml` (extends base compose with `caddy:2-alpine`, binds `80`/`443`, keeps `app`/`ollama` unexposed, reads `RAG_DOMAIN`)
  - New `Caddyfile` (reverse proxy to `app:8000`, request body limit matching `MAX_UPLOAD_MB`)
  - `rag_assistant/web.py` (simple in-memory sliding-window rate limit + concurrency cap on `/ask` via `ASK_RATE_LIMIT` / `ASK_MAX_CONCURRENT`, returning `429` with `Retry-After`)
  - `docs/INSTALL.md` (add 10-line "Deploying with HTTPS" section)
  - `tests/test_web.py`, `tests/test_docker_files.py`
- **Done check:** `docker compose -f docker-compose.yml -f docker-compose.prod.yml config` validates (syntax test in `test_docker_files.py`); bursting past `ASK_RATE_LIMIT` returns `429` with `Retry-After` and does not starve `/api/status`; concurrency limit caps simultaneous Ollama calls.

---

### Deferred (Multi-PR Next Phase — Do Not Force Into 1 PR)
- **LTI 1.3 integration** (follows PR #1 per-course teacher role; plan already in `docs/MOODLE.md:69-87`).
- **Google Drive / Zoom / OneDrive import** (safe alternative to ToS-violating YouTube `yt-dlp` scraping).
- **PDF lecture slides & notes ingestion** alongside video transcripts.
- **Anti-piracy playback** (signed short-lived HLS segments + canvas username watermark for Indian coaching institutes).
- **Streaming `/ask` responses** (`stream: true` over SSE) for lower perceived latency.
- **Real-model Hindi/Hinglish benchmark suite** (once PR #43 merges, run `evals/` against `whisper-large-v3-turbo`, `bge-m3`, and `qwen2.5:7b` vs `1.5b`).
- **Quiz / MCQ generator** (wait until default/recommended answer model is stronger than `qwen2.5:1.5b`).
