from datetime import datetime

from sqlmodel import Session, select

from ..models import Attendance


def already_checked_in_today(session: Session, user_id: int) -> bool:
    today_start = datetime.utcnow().date()
    stmt = select(Attendance).where(
        Attendance.user_id == user_id,
        Attendance.type == "check_in",
        Attendance.timestamp >= datetime.combine(today_start, datetime.min.time()),
    )
    return session.exec(stmt).first() is not None


def mark_attendance(session: Session, user_id: int, type: str = "check_in", note: str | None = None) -> Attendance:
    """Create an attendance record. For check_in, it enforces the daily uniqueness rule."""
    if type == "check_in" and already_checked_in_today(session, user_id):
        raise ValueError("Already checked in today")

    record = Attendance(user_id=user_id, type=type, note=note)
    session.add(record)
    session.commit()
    session.refresh(record)
    return record
