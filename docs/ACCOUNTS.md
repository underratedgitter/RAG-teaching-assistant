# Accounts, roles and teachers

Accounts are off by default: one person, no sign-in, and nothing on this page applies. To turn them on:

```bash
python webapp.py create-user NAME --role administrator      # asks for the password
RAG_ACCOUNTS=1 python webapp.py
```

`--role` is `administrator`, `teacher` or `student` (the default). The app does not start with accounts on and no administrator.

## Who can do what

| | Administrator | Teacher | Student |
|---|---|---|---|
| Courses they can open | all | the ones they are assigned to | the ones they are enrolled in |
| Read, ask, play videos there | yes | yes | yes |
| Upload, process, set the language, make a Moodle link there | yes | yes | no |
| Add and remove students there | yes | yes | no |
| See people | everyone | the students of their own courses | no |
| Create courses, assign teachers | yes | no | no |
| Create and delete accounts, change roles | yes | no | no |

A course can have several teachers and a teacher several courses. A new teacher has none: on the page, an administrator picks the course and assigns them under *Teachers of this course*.

- **A course that is not yours looks like one that does not exist.** To a teacher, every route of a course gives the same 404, "That course is not available.", for both, after the same work; to a student, so does every route a student may use. Who you are is checked first: without a session the answer is 401, "Sign in first.", and a student gets 403, "Only a teacher can do that.", from the routes that manage a course, whether or not it exists.
- **Changes apply at once.** Rights are read from the database on every request, so removing a teacher from a course, or changing a role, applies to sessions that are already open. A change that is waiting to be written at that moment is checked again and refused, and an upload under way is dropped. An answer or a part of a video already being sent is finished, and processing that was already queued still runs.
- **When a teacher leaves a course, its Moodle links end.** Removing a teacher, giving them another role or deleting their account refuses every link made so far for the courses they taught, whoever made it, and ends the visits opened by them at once. The app cannot tell who still has a link, so make a new one for Moodle. An administrator's links are not ended this way: see [Revoking](MOODLE.md#revoking).
- **Only administrators create accounts.** Whoever sets a student's password could sign in as them, and so read the courses other teachers enrolled them in.
- **A teacher enrolls an existing student by exact username**, or picks one from their other courses. The app never lists other students to them. A username that is not a student's gives "There is no such student.", so a teacher who guesses a username does learn that the student exists. Guesses are therefore limited, over all of a teacher's courses together: after 20 usernames that are no student's, or 200 in all, within an hour, the answer is 429 until the oldest is an hour old. The server's log then has one line that names the teacher, not the usernames. Restarting the app clears the count; administrators, who see everyone anyway, have no limit.
- **Nobody changes their own role or deletes their own account**, and the last administrator can be neither deleted nor given another role. A second one is worth having: a forgotten password cannot be reset from the page.
- **A new role starts with no courses.** Changing someone's role takes them out of the courses they taught or were enrolled in.
- The `moodle-course-<id>` account of a Moodle link is shared by everyone who follows it, so it always stays a student and can be in the course it is named after only.
- **The number of a deleted account is never used again**, so nothing meant for one person can reach the next.
- While a course waits for processing, its page says how many runs are ahead of it. That number counts all courses.

## Import a class

Sign in as an administrator. Under **Import a class**, download the [example CSV](../rag_assistant/web_static/class-example.csv).
Replace its sample rows with one username and one existing course title per row.

```csv
username,course
student.one,Algebra
student.one,"Biology, group A"
student.two,Algebra
```

Save as CSV UTF-8 with commas or semicolons. The limit is 1 MiB and 1,000 lines after the header, including blank lines and line breaks inside quotes. Extra named columns are ignored. Leave passwords and personal details out of the file.

1. Choose the file and select **Check the file**. Review the counts and row numbers. The header is row 1. Nothing changes during this check.
2. Correct all problems and check again. Usernames are case-insensitive, start with a letter or digit and contain 3–64 ASCII letters, digits, dots, underscores or dashes. Staff and shared Moodle accounts cannot be imported. Course titles ignore case and extra spaces. If several courses match, enroll those students individually on the page. A student may appear in several courses, once per course.
3. Select **Import** and keep the page open. The app checks again and applies the whole class together. It leaves existing names, passwords, roles and enrollments alone. Repeating the import adds nothing.
4. Save **first-passwords.csv** if there are new accounts. Give each student only their own password privately, then delete the file and close the page. Students must choose a different password at first sign-in before opening a course. The app stores only hashes. If the connection breaks, check the class again. A completed import cannot reissue passwords.

### From the command line

Run these against the same library as the server. Each prompts for the administrator password. The first previews the file. The second imports it and writes first passwords to a new file in a private folder of your choice. It refuses to overwrite files and creates no file if no accounts are new.

```bash
python webapp.py import-class class.csv --admin boss
python webapp.py import-class class.csv --admin boss --passwords first-passwords.csv
```

## Through the API

All under `/api`, with the session cookie and, except for GET, the `X-CSRF-Token` header:

| Request | For | Body |
|---|---|---|
| `GET /users` | administrators; teachers get their own students | |
| `POST /users/import/preview` | administrators | raw CSV bytes |
| `POST /users/import` | administrators | raw CSV bytes, returns the summary and sensitive `passwords_csv` once |
| `POST /users` | administrators | `{"username", "password", "role"}` |
| `PUT /users/<id>/role` | administrators | `{"role"}` |
| `DELETE /users/<id>` | administrators | |
| `GET /courses/<id>/teachers`, `PUT` or `DELETE /courses/<id>/teachers/<user id>` | administrators | |
| `GET /courses/<id>/students`, `PUT` or `DELETE /courses/<id>/students/<user id>` | who manages the course | |
| `POST /courses/<id>/students` | who manages the course | `{"username"}` |

## Upgrading from the version with instructors

There used to be one role, instructor, that managed everything. The first time this version opens a library it turns **every instructor into an administrator**, so nobody loses access; accounts, passwords, open sessions, courses and enrollments stay as they are. It happens once, in one transaction: if it is interrupted the old database is untouched, and if two processes start together one waits for the other. To limit someone to their own courses afterwards, change their role to teacher and assign them.

Stop the app and copy `webapp.db` before you upgrade. In the library folder:

```bash
cp webapp.db webapp-before-upgrade.db
```

If there is a `webapp.db-journal` file, the app was cut off while writing: start and stop it once before you copy.

An earlier version let the shared account of one course's Moodle links be enrolled in another course. If there are such enrollments, the first start prints a line for each, with the account and the course. They are kept, but no longer open that course. To clear one, an administrator sends `DELETE /api/courses/<course id>/students/<account id>`.

This version refuses to open a `webapp.db` made by a newer one, and changes nothing in it: start the newer version, or go back as below.

### Going back to the older version

The older version does not know the new roles, and the upgraded database does not allow its role, so the way back is the copy you made. Stop the app, then in the library folder:

```bash
cp webapp.db webapp-upgraded.db
cp webapp-before-upgrade.db webapp.db
```

Then start the older version. Everything is as it was before the upgrade; accounts, passwords, courses and enrollments changed since are only in `webapp-upgraded.db`. Videos and transcripts are not in the database and stay, but a course created since has no entry in the old one, so its folder in `courses/` is out of use. A course made in the older version may get the same number and find those files: move the folder away first. Opening the library with this version again upgrades it again.

Removals are undone as well: people and Moodle links that were shut out since the copy was made are let in again, so remove them again, and change `RAG_LAUNCH_SECRET` to end the links.

Without a copy there is no supported way back. Do not edit the roles by hand: that leaves a database that fails SQLite's own integrity check.
