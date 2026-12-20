
from database import create_tables, save_student, save_report

create_tables()

student_id = save_student(
    "Vishnu",
    "Python, Java, SQL",
    "Cybersecurity"
)

save_report(
    student_id,
    career_report="Recommended career: Cybersecurity Analyst",
    resume_report="Resume score: 85/100"
)

print("Database testing completed!")
