# Backing up and restoring a library

One command writes everything needed to rebuild a library into one file, and one command puts it back. Both work the same on macOS, Linux and Windows (`.venv\Scripts\python` there); for Docker see [With Docker](#with-docker).

```bash
.venv/bin/python webapp.py backup  library-2026-01-31.tar    # the app may be running
.venv/bin/python webapp.py restore library-2026-01-31.tar    # stop the app first
```

Both use the library the app uses: the folder of the code, or the one `RAG_LIBRARY` names.

> [!WARNING]
> A backup holds the names of your students and teachers, the hashes of their passwords, and every lecture. It is **not encrypted**. The file is created so that only you can read it; keep it that way when you copy it. On Windows, and on a USB stick or a network folder, that depends on the folder: choose one that only you can open.

## What is in a backup

| In it | Not in it, keep separately |
|---|---|
| accounts, courses, enrolments (`webapp.db`) | your settings: `RAG_ACCOUNTS`, `RAG_PUBLIC_URL`, `RAG_EMBED_ORIGINS`, `EMBED_MODEL`, `ANSWER_MODEL`, `VECTOR_STORE`, `WHISPER_*` and any other you changed, with your `.env` and `docker-compose.yml` |
| the videos, audio and transcripts of every course | the secrets `RAG_LAUNCH_SECRET` and `RAG_LAUNCH_OLD_SECRETS`, in a password manager |
| the search index and the embedding cache | the Ollama models and Whisper weights, which are downloaded again |
| a manifest: format and data version, and the size and SHA-256 of each file | the app itself, `audios/.orphaned`, and folders in `courses/` that belong to no course (the command names them) |

Start the restored library with the same `EMBED_MODEL`, or search has to be rebuilt.

### Without the videos

```bash
.venv/bin/python webapp.py backup --without-videos small-2026-01-31.tar
```

Videos are most of the size and rarely change, so a small backup every day and a full one after adding lectures is a good habit. After restoring a small backup, search and answers work but the videos do not play, and the command lists the ones that are missing. **Put them back before you press Process videos**: a lecture without its video is taken out of the search. With the app stopped, take them from a full backup (one `tar` command for the first course and one for each other course):

```bash
tar -xf full.tar -C LIBRARY_FOLDER --strip-components=1 library/videos
tar -xf full.tar -C LIBRARY_FOLDER --strip-components=1 library/courses/2/videos
```

This keeps each video's exact time. A video copied back in another way works too, but is transcribed again.

## Uploads and processing during a backup

You do not have to stop anything.

- **Database:** copied with SQLite's own online backup, so it holds only finished changes.
- **An upload that is not finished** is not in the backup. Upload it again after a restore.
- **Processing:** finished files are in the backup and half-written ones are not. If files change while they are copied, the command copies them again until they belong together, and gives up with an error, and no backup, if they do not settle. After a restore, a run that was waiting or working shows as failed; press Process videos and it goes on from the finished files.
- **A video that is replaced while it is being copied** stops the backup with an error. Run it again.

The archive gets its name only when it is complete. If a backup is killed, a folder `.rag-backup-...` can stay behind next to it; delete it. An existing file is never overwritten.

## What a restore does

1. It reads the whole archive and checks every size and checksum. Damaged or incomplete archives, versions this app does not know, and anything that is not a plain, listed library file are refused, and nothing is touched.
2. It checks the free disk space and writes the library to a new folder inside the library folder.
3. It switches over. If it is cut off before this step, nothing has changed. If it is cut off during it, the next start of the app, or the next command, finishes it first.

A library that already has content is refused. To replace it, add `--replace`: the old library is moved to `library-before-restore-...` in the same folder and kept. Delete that folder yourself when you no longer need it.

After a restore:

- **Everyone has to sign in again.** Sessions in the backup are removed, so a sign-in you had ended cannot come back.
- **Accounts are as they were on the day of the backup.** Old passwords work again, and people you removed since then are back. Check the list of users.
- Set `RAG_ACCOUNTS=1` again if you use accounts. Without it there is no sign-in and every course is open.

Restore only archives you made yourself. The checksums find damage; they do not prove who made the file.

## With Docker

```bash
# back up, while the app runs
docker compose exec app python webapp.py backup /tmp/library.tar
docker compose cp app:/tmp/library.tar ./library.tar
docker compose exec app rm /tmp/library.tar

# restore, into a new and empty library volume (or add --replace after restore)
docker compose stop app
docker compose run --rm -T --no-deps app \
  sh -c 'umask 077; cat > /tmp/library.tar && python webapp.py restore /tmp/library.tar' < library.tar
docker compose start app
```

On a new computer run `docker compose up -d --build` first. Docker needs free space for one more copy of the library while either command runs. In PowerShell, which has no `<`, run the restore in a WSL terminal.
