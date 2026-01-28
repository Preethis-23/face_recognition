from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlmodel import Session, select

from .. import schemas
from ..config import get_settings
from ..deps import get_session, get_current_user
from ..models import User
from ..services import auth

router = APIRouter(prefix="/auth", tags=["auth"])
settings = get_settings()


@router.post("/token", response_model=schemas.Token)
def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    session: Session = Depends(get_session),
):
    user = auth.authenticate_user(session, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=settings.access_token_expire_minutes)
    access_token = auth.create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/bootstrap", response_model=schemas.UserRead)
def create_first_admin(
    payload: schemas.UserCreate, session: Session = Depends(get_session)
):
    existing = session.exec(select(User)).first()
    if existing:
        raise HTTPException(status_code=400, detail="Users already exist")
    hashed = auth.get_password_hash(payload.password)
    user = User(
        name=payload.name,
        role="admin",
        username=payload.username,
        password_hash=hashed,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@router.get("/me", response_model=schemas.UserRead)
def read_current_user(current_user: User = Depends(get_current_user)):
    return current_user
