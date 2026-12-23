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

- **A course that is not yours looks like one that does not exist.** Every route gives the same "That course is not available." for both.
- **Changes apply at once.** Rights are read from the database on every request, so removing a teacher from a course, or changing a role, applies to sessions that are already open. An upload under way at that moment is dropped. Processing that was already queued still runs, and Moodle links the teacher made go on working for students until they expire (see [Revoking](MOODLE.md#revoking)).
- **Only administrators create accounts.** Whoever sets a student's password could sign in as them, and so read the courses other teachers enrolled them in.
- **A teacher enrolls an existing student by exact username**, or picks one from their other courses. The app never lists other students to them. A username that is not a student's gives "There is no such student.", so a teacher who guesses a username does learn that the student exists.
- **Nobody changes their own role or deletes their own account**, and the last administrator can be neither deleted nor given another role. A second one is worth having: a forgotten password cannot be reset from the page.
- **A new role starts with no courses.** Changing someone's role takes them out of the courses they taught or were enrolled in.
- The `moodle-course-<id>` account of a Moodle link is shared by everyone who follows it, so it always stays a student.
- While a course waits for processing, its page says how many runs are ahead of it. That number counts all courses.

## Through the API

All under `/api`, with the session cookie and, except for GET, the `X-CSRF-Token` header:

| Request | For | Body |
|---|---|---|
| `GET /users` | administrators; teachers get their own students | |
| `POST /users` | administrators | `{"username", "password", "role"}` |
| `PUT /users/<id>/role` | administrators | `{"role"}` |
| `DELETE /users/<id>` | administrators | |
| `GET /courses/<id>/teachers`, `PUT` or `DELETE /courses/<id>/teachers/<user id>` | administrators | |
| `GET /courses/<id>/students`, `PUT` or `DELETE /courses/<id>/students/<user id>` | who manages the course | |
| `POST /courses/<id>/students` | who manages the course | `{"username"}` |

## Upgrading from the version with instructors

There used to be one role, instructor, that managed everything. The first time this version opens a library it turns **every instructor into an administrator**, so nobody loses access; accounts, passwords, open sessions, courses and enrollments stay as they are. It happens once, in one transaction: if it is interrupted the old database is untouched, and if two processes start together one waits for the other. To limit someone to their own courses afterwards, change their role to teacher and assign them.

Stop the app and copy `webapp.db` before you upgrade.

### Going back to the older version

The older version does not know the new roles. On an upgraded `webapp.db` it still runs with accounts off, but with `RAG_ACCOUNTS=1` it refuses to start ("there is no instructor to sign in as"), and `create-user` cannot add an instructor (it wrongly says the username is taken). It never gives a teacher more than they had. To go back, stop the app and either put back the copy you made, or turn the administrators into instructors again:

```bash
python -c "
import sqlite3
db = sqlite3.connect('webapp.db')
db.execute('PRAGMA ignore_check_constraints = ON')
db.execute('UPDATE users SET role = \'instructor\' WHERE role = \'administrator\'')
db.execute('PRAGMA user_version = 0')
db.commit()
"
```

The older version then works as before, except that it treats teachers as students with no courses and still cannot create instructors. Opening the library with this version again makes the instructors administrators and finds the teachers and their courses as you left them.
