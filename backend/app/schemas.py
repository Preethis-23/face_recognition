from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Annotated

from pydantic import BaseModel, constr


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    username: Optional[str] = None


class UserBase(BaseModel):
    name: str
    role: str = "user"
    username: Annotated[str, constr(min_length=3)]
    employee_id: Optional[str] = None
    department: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None


class UserCreate(UserBase):
    password: Annotated[str, constr(min_length=6)]


class UserRead(UserBase):
    id: int
    created_at: datetime

    class Config:
        orm_mode = True


class FaceEmbeddingCreate(BaseModel):
    user_id: int
    embedding: List[float]


class FaceEmbeddingRead(BaseModel):
    id: int
    user_id: int
    created_at: datetime

    class Config:
        orm_mode = True


class RecognitionResult(BaseModel):
    user_id: Optional[int]
    name: Optional[str]
    confidence: float
    matched: bool
    attendance_id: Optional[int] = None


class AttendanceCreate(BaseModel):
    user_id: int
    type: str
    note: Optional[str] = None


class AttendanceRead(BaseModel):
    id: int
    user_id: int
    timestamp: datetime
    type: str
    note: Optional[str] = None
    name: Optional[str] = None
    employee_id: Optional[str] = None
    department: Optional[str] = None

    class Config:
        orm_mode = True
