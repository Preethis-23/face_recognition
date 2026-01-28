from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from sqlmodel import Session, select

from .. import schemas
from ..deps import get_current_user, get_session
from ..models import User, FaceEmbedding, Attendance
from ..services import auth
from ..services import face as face_service

router = APIRouter(prefix="/users", tags=["users"])


def _ensure_admin(user: User) -> None:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admins only")


@router.get("/", response_model=list[schemas.UserRead])
def list_users(
    session: Session = Depends(get_session), current_user: User = Depends(get_current_user)
):
    _ensure_admin(current_user)
    users = session.exec(select(User)).all()
    return users


@router.post("/", response_model=schemas.UserRead)
def create_user(
    payload: schemas.UserCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    _ensure_admin(current_user)
    if session.exec(select(User).where(User.username == payload.username)).first():
        raise HTTPException(status_code=400, detail="Username already exists")

    hashed = auth.get_password_hash(payload.password)
    user = User(
        name=payload.name,
        role=payload.role,
        username=payload.username,
        password_hash=hashed,
        employee_id=payload.employee_id,
        department=payload.department,
        email=payload.email,
        phone=payload.phone,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.post("/with-photos", response_model=schemas.UserRead)
def create_user_with_photos(
    name: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    role: str = Form("user"),
    employee_id: str = Form(None),
    department: str = Form(None),
    email: str = Form(None),
    phone: str = Form(None),
    files: list[UploadFile] = File(...),
    min_photos: int = Form(5),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    _ensure_admin(current_user)

    if session.exec(select(User).where(User.username == username)).first():
        raise HTTPException(status_code=400, detail="Username already exists")
    if employee_id and session.exec(select(User).where(User.employee_id == employee_id)).first():
        raise HTTPException(status_code=400, detail="Employee ID already exists")

    hashed = auth.get_password_hash(password)
    user = User(
        name=name,
        role=role,
        username=username,
        password_hash=hashed,
        employee_id=employee_id,
        department=department,
        email=email,
        phone=phone,
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    # Enroll photos
    enrolled = 0
    for f in files:
        content = f.file.read()
        try:
            embedding = face_service.encode_image(content)
        except ValueError:
            continue
        record = FaceEmbedding(user_id=user.id, embedding=embedding)
        session.add(record)
        enrolled += 1

    if enrolled < min_photos:
        # rollback: delete created user and any embeddings
        session.delete(user)
        session.commit()
        raise HTTPException(status_code=400, detail=f"Need at least {min_photos} valid photos with detectable faces")

    session.commit()
    return user


@router.delete("/{user_id}")
def delete_user(
    user_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    _ensure_admin(current_user)
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # remove embeddings and attendance records
    for emb in session.exec(select(FaceEmbedding).where(FaceEmbedding.user_id == user_id)).all():
        session.delete(emb)
    for rec in session.exec(select(Attendance).where(Attendance.user_id == user_id)).all():
        session.delete(rec)

    session.delete(user)
    session.commit()
    return {"status": "deleted"}
