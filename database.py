
import sqlite3
import hashlib
import secrets
import hmac


# ============================================================
# 1. DATABASE CONNECTION
# ============================================================

def connect_db():
    conn = sqlite3.connect("careerai.db")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ============================================================
# 2. CREATE TABLES AND DATABASE MIGRATION
# ============================================================

def create_tables():

    conn = connect_db()
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Students table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            skills TEXT,
            career_interest TEXT,
            user_id INTEGER,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

    # Reports table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            career_report TEXT,
            resume_report TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    # Migration for databases created before authentication
    columns = [
        row[1]
        for row in cursor.execute(
            "PRAGMA table_info(students)"
        ).fetchall()
    ]

    if "user_id" not in columns:
        cursor.execute("""
            ALTER TABLE students
            ADD COLUMN user_id INTEGER REFERENCES users(user_id)
        """)

    conn.commit()
    conn.close()

    print("Database tables created successfully!")


# ============================================================
# 3. SAVE STUDENT DETAILS
# ============================================================

def save_student(name, skills, career_interest, user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO students (
            name,
            skills,
            career_interest,
            user_id
        )
        VALUES (?, ?, ?, ?)
    """, (name, skills, career_interest, user_id))

    student_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return student_id


# ============================================================
# 4. SAVE AI REPORT
# ============================================================

def save_report(
    student_id,
    career_report="",
    resume_report="",
    user_id=None
):

    conn = connect_db()
    cursor = conn.cursor()

    # Verify that the student belongs to this account
    cursor.execute("""
        SELECT student_id
        FROM students
        WHERE student_id = ?
        AND user_id = ?
    """, (student_id, user_id))

    student = cursor.fetchone()

    if student is None:
        conn.close()
        raise ValueError("Student record does not belong to this account.")

    cursor.execute("""
        INSERT INTO reports (
            student_id,
            career_report,
            resume_report
        )
        VALUES (?, ?, ?)
    """, (student_id, career_report, resume_report))

    conn.commit()
    conn.close()

    print("AI report saved successfully!")


# ============================================================
# 5. GET SAVED REPORTS FOR ONE USER
# ============================================================

def get_saved_reports(user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            reports.report_id,
            students.name,
            students.career_interest,
            reports.career_report,
            reports.resume_report,
            reports.created_at
        FROM reports
        JOIN students
        ON reports.student_id = students.student_id
        WHERE students.user_id = ?
        ORDER BY reports.report_id DESC
    """, (user_id,))

    reports = cursor.fetchall()
    conn.close()

    return reports


# ============================================================
# 6. SEARCH REPORTS FOR ONE USER
# ============================================================

def search_student_reports(student_name, user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            reports.report_id,
            students.name,
            students.career_interest,
            reports.career_report,
            reports.resume_report,
            reports.created_at
        FROM reports
        JOIN students
        ON reports.student_id = students.student_id
        WHERE students.name LIKE ?
        AND students.user_id = ?
        ORDER BY reports.report_id DESC
    """, (f"%{student_name}%", user_id))

    reports = cursor.fetchall()
    conn.close()

    return reports


# ============================================================
# 7. DELETE REPORT FOR ONE USER
# ============================================================

def delete_saved_report(report_id, user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM reports
        WHERE report_id = ?
        AND student_id IN (
            SELECT student_id
            FROM students
            WHERE user_id = ?
        )
    """, (report_id, user_id))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted


# ============================================================
# 8. USER-SPECIFIC DASHBOARD STATISTICS
# ============================================================

def get_dashboard_statistics(user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM students
        WHERE user_id = ?
    """, (user_id,))

    total_students = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM reports
        JOIN students
        ON reports.student_id = students.student_id
        WHERE students.user_id = ?
    """, (user_id,))

    total_reports = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM reports
        JOIN students
        ON reports.student_id = students.student_id
        WHERE students.user_id = ?
        AND reports.career_report IS NOT NULL
        AND reports.career_report != ''
    """, (user_id,))

    career_reports = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*)
        FROM reports
        JOIN students
        ON reports.student_id = students.student_id
        WHERE students.user_id = ?
        AND reports.resume_report IS NOT NULL
        AND reports.resume_report != ''
    """, (user_id,))

    resume_reports = cursor.fetchone()[0]

    conn.close()

    return (
        total_students,
        total_reports,
        career_reports,
        resume_reports
    )


# ============================================================
# 9. USER-SPECIFIC CAREER INTEREST DATA
# ============================================================

def get_career_interest_data(user_id):

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT career_interest, COUNT(*)
        FROM students
        WHERE user_id = ?
        AND career_interest IS NOT NULL
        AND career_interest != ''
        GROUP BY career_interest
        ORDER BY COUNT(*) DESC
    """, (user_id,))

    data = cursor.fetchall()
    conn.close()

    return data


# ============================================================
# 10. PASSWORD HASHING
# ============================================================

def hash_password(password, salt):

    password_bytes = password.encode("utf-8")
    salt_bytes = bytes.fromhex(salt)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password_bytes,
        salt_bytes,
        310000
    )

    return password_hash.hex()


# ============================================================
# 11. REGISTER USER
# ============================================================

def register_user(name, email, password):

    name = name.strip()
    email = email.strip().lower()

    if not name or not email or not password:
        return False, "All fields are required."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    conn = connect_db()
    cursor = conn.cursor()

    salt = secrets.token_bytes(16).hex()
    password_hash = hash_password(password, salt)

    try:
        cursor.execute("""
            INSERT INTO users (
                name,
                email,
                password_hash,
                salt
            )
            VALUES (?, ?, ?, ?)
        """, (name, email, password_hash, salt))

        conn.commit()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "This email is already registered."

    finally:
        conn.close()


# ============================================================
# 12. LOGIN USER
# ============================================================

def login_user(email, password):

    email = email.strip().lower()

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT user_id, name, email, password_hash, salt
        FROM users
        WHERE email = ?
    """, (email,))

    user = cursor.fetchone()
    conn.close()

    if user is None:
        return None

    stored_hash = user[3]
    salt = user[4]

    entered_hash = hash_password(password, salt)

    if hmac.compare_digest(stored_hash, entered_hash):

        return {
            "user_id": user[0],
            "name": user[1],
            "email": user[2]
        }

    return None


# ============================================================
# 13. RUN DATABASE INITIALIZATION
# ============================================================

if __name__ == "__main__":
    create_tables()
