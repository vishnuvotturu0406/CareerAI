
import os
import sqlite3
import tempfile

import database

temp_db_path = os.path.join(tempfile.gettempdir(), "careerai_test.db")
if os.path.exists(temp_db_path):
    os.remove(temp_db_path)

original_connect = database.connect_db


def connect_test_db():
    conn = sqlite3.connect(temp_db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


database.connect_db = connect_test_db

try:
    database.create_tables()

    success, message = database.register_user(
        "Vishnu Test",
        "vishnu.test@example.com",
        "TestPass123",
    )
    assert success, f"User registration failed: {message}"

    user = database.login_user("vishnu.test@example.com", "TestPass123")
    assert user is not None, "User login failed"
    user_id = user["user_id"]

    student_id = database.save_student(
        "Vishnu",
        "Python, Java, SQL",
        "Cybersecurity",
        user_id,
    )

    database.save_report(
        student_id,
        career_report="Recommended career: Cybersecurity Analyst",
        resume_report="Resume score: 85/100",
        user_id=user_id,
    )

    reports = database.get_saved_reports(user_id)
    assert len(reports) == 1, f"Expected 1 report, got {len(reports)}"

    print("Database testing completed!")
finally:
    database.connect_db = original_connect
    if os.path.exists(temp_db_path):
        os.remove(temp_db_path)
