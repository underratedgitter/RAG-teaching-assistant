# Backing up and restoring a library

One command writes everything needed to rebuild a library into one file, and one command puts it back. **Stop the app first, for both**, and let any processing end: they refuse to run while the library is in use. Both work the same on macOS, Linux and Windows (`.venv\Scripts\python` there); for Docker see [With Docker](#with-docker).

```bash
.venv/bin/python webapp.py backup  library-2026-01-31.tar
.venv/bin/python webapp.py restore library-2026-01-31.tar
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

## What a backup promises

- **It is one state of the library that really existed**, accounts, courses and files together. The app has to be stopped for that. If a file changes all the same while the backup is made, for example because somebody copies a video into the folder, the command stops with an error and makes no backup.
- **It can be restored.** The command reads the finished file back with the same checks a restore makes. Only then does the file get its name, and an existing file is never overwritten.
- A search index whose files do not belong together, left by processing that was cut off, stops the backup. Start the app, press Process videos, and back up when that is done.
- A folder of the library that is a link to somewhere else stops the backup: put the real folder in its place. A single video that is a link is left out and named.
- An upload that was not finished is not in the backup. A run of processing that was waiting or cut off shows as failed after a restore; press Process videos and it goes on from the finished files.

If a backup is killed, a folder `.rag-backup-...` can stay behind next to it; delete it.

The library must be on a disk that can lock files, and a backup is written to one that can make hard links. The usual disks of macOS, Linux and Windows can do both. USB sticks (exFAT, FAT32) and some network folders cannot, and then the command says so and does nothing. The app does not start on a disk without file locks either. Save the backup on the computer's own disk, then copy it. You need free space for the whole backup, plus the size of the databases twice more.

## What a restore does

1. It reads the whole archive and checks every size and checksum. Damaged or incomplete archives, versions this app does not know, and anything that is not a plain, listed library file are refused, and nothing is touched.
2. It checks the free disk space and writes the library to a new folder inside the library folder.
3. It switches over. If it is cut off before this step, nothing has changed. If it is cut off during it, the next start of the app, or the next command, finishes it first.

A library that already has content is refused. To replace it, add `--replace`: the old library is moved to `library-before-restore-...` in the same folder and kept. Delete that folder yourself when you no longer need it.

The restored files, and that folder, can be read only by the user who ran the command. Run it as the user who runs the app, or the app cannot open them.

After a restore:

- **Everyone has to sign in again.** Sessions in the backup are removed, so a sign-in you had ended cannot come back.
- **Accounts are as they were on the day of the backup.** Old passwords work again, and people you removed since then are back. Check the list of users.
- **Links made before the restore no longer work**, such as those in Moodle. A course made after the backup is gone and its number can be given to another course, so an old link could open the wrong one. [Make new links](MOODLE.md) and replace the old ones in Moodle.
- Set `RAG_ACCOUNTS=1` again if you use accounts. Without it there is no sign-in and every course is open.

Restore only archives you made yourself. The checksums find damage; they do not prove who made the file.

### When a restore cannot be finished

A restore that was cut short is finished only if every file is exactly where the restore left it. Otherwise the app does not start, says what is missing or unexpected, and changes nothing. That happens if somebody moved, added or deleted files in the meantime.

1. Copy the whole library folder somewhere safe.
2. Undo the change that the message names, if you know what it was, and start the app again.
3. If you cannot, put things right by hand. The files that belong to the library are `webapp.db` and `vectors.db` (with any `-journal`, `-wal` or `-shm`), `chunks.json`, the two `embedding_matrix` files, and the folders `videos`, `audios`, `jsons`, `.embed_cache` and `courses`.
   - To have the **old** library back: move those that are now in the library folder away, move everything from `library-before-restore-...` into the library folder, and move `.rag-restore.json` away. If some old files had not been moved yet, they are still in the library folder: the lists `old` and `new` in `.rag-restore.json` say which names each library has.
   - To have the **restored** one: move `.rag-restore.json` and all of those files away, so that the library folder is empty, and restore the backup again.

A restore that was killed before it moved anything leaves a folder `.rag-restore-...`. The next restore names it and does not use it; delete it if you do not need it.

## With Docker

```bash
# back up; choose a new name in the third line, because docker cp overwrites
docker compose stop app
docker compose run -T --no-deps --name rag-backup app python webapp.py backup /tmp/library.tar
docker cp rag-backup:/tmp/library.tar ./library-2026-01-31.tar
docker rm rag-backup
docker compose start app

# restore, into a new and empty library volume (or add --replace after restore)
docker compose stop app
docker compose run --rm -T --no-deps app \
  sh -c 'umask 077; cat > /tmp/library.tar && python webapp.py restore /tmp/library.tar' < library-2026-01-31.tar
docker compose start app
```

On a new computer run `docker compose up -d --build` first. If the backup fails, there is no file to copy: read the error, run `docker rm rag-backup` and start the app. Docker needs free space for one more copy of the library while either command runs, besides the space for the backup or the restored library itself. In PowerShell, which has no `<`, run the restore in a WSL terminal.
