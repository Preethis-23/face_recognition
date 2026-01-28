import csv
import io
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, File, UploadFile
from fastapi.responses import StreamingResponse
from sqlmodel import Session, select

from .. import schemas
from ..deps import get_current_user, get_session
from ..models import Attendance, User, FaceEmbedding
from ..services import attendance as attendance_service
from ..services import face as face_service

router = APIRouter(prefix="/attendance", tags=["attendance"])


@router.post("/check-in", response_model=schemas.AttendanceRead)
def check_in(
    payload: schemas.AttendanceCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "admin" and payload.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not allowed")

    if attendance_service.already_checked_in_today(session, payload.user_id):
        raise HTTPException(status_code=400, detail="Already checked in today")

    record = Attendance(user_id=payload.user_id, type="check_in", note=payload.note)
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


@router.post("/check-out", response_model=schemas.AttendanceRead)
def check_out(
    payload: schemas.AttendanceCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "admin" and payload.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not allowed")

    record = Attendance(user_id=payload.user_id, type="check_out", note=payload.note)
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


@router.post("/recognize-check-in", response_model=schemas.RecognitionResult)
def recognize_check_in(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    content = file.file.read()
    try:
        embedding = face_service.encode_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rows = session.exec(select(FaceEmbedding)).all()
    known_embeddings = [(row.user_id, row.embedding) for row in rows]
    matched_user_id, distance = face_service.match_embedding(embedding, known_embeddings)

    if matched_user_id is None:
        return schemas.RecognitionResult(user_id=None, name=None, confidence=distance, matched=False)

    matched_user = session.get(User, matched_user_id)

    if attendance_service.already_checked_in_today(session, matched_user_id):
        raise HTTPException(status_code=400, detail="Already checked in today for this user")

    record = Attendance(user_id=matched_user_id, type="check_in")
    session.add(record)
    session.commit()
    session.refresh(record)

    return schemas.RecognitionResult(
        user_id=matched_user.id,
        name=matched_user.name,
        confidence=distance,
        matched=True,
        attendance_id=record.id,
    )


@router.post("/recognize-check-out", response_model=schemas.RecognitionResult)
def recognize_check_out(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    content = file.file.read()
    try:
        embedding = face_service.encode_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rows = session.exec(select(FaceEmbedding)).all()
    known_embeddings = [(row.user_id, row.embedding) for row in rows]
    matched_user_id, distance = face_service.match_embedding(embedding, known_embeddings)

    if matched_user_id is None:
        return schemas.RecognitionResult(user_id=None, name=None, confidence=distance, matched=False)

    matched_user = session.get(User, matched_user_id)

    record = Attendance(user_id=matched_user_id, type="check_out")
    session.add(record)
    session.commit()
    session.refresh(record)

    return schemas.RecognitionResult(
        user_id=matched_user.id,
        name=matched_user.name,
        confidence=distance,
        matched=True,
        attendance_id=record.id,
    )


@router.get("/", response_model=list[schemas.AttendanceRead])
def list_attendance(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    stmt = select(Attendance)
    if current_user.role != "admin":
        stmt = stmt.where(Attendance.user_id == current_user.id)
    records = session.exec(stmt.order_by(Attendance.timestamp.desc())).all()

    # Attach names and details for convenience
    users = session.exec(select(User)).all()
    user_map = {u.id: u.name for u in users}
    details_map = {u.id: (u.employee_id, u.department) for u in users}

    return [
        schemas.AttendanceRead(
            id=r.id,
            user_id=r.user_id,
            timestamp=r.timestamp,
            type=r.type,
            note=r.note,
            name=user_map.get(r.user_id),
            employee_id=details_map.get(r.user_id, (None, None))[0],
            department=details_map.get(r.user_id, (None, None))[1],
        )
        for r in records
    ]


@router.get("/export")
def export_attendance(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admins only")

    records = session.exec(select(Attendance).order_by(Attendance.timestamp.desc())).all()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "user_id", "timestamp", "type", "note"])
    for r in records:
        writer.writerow([r.id, r.user_id, r.timestamp.isoformat(), r.type, r.note or ""])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=attendance-{datetime.utcnow().date()}.csv"},
    )
