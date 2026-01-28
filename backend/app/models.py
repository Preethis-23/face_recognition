from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    role: str = Field(default="user")
    username: str = Field(index=True, unique=True)
    employee_id: Optional[str] = Field(default=None, index=True, unique=True)
    department: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    password_hash: str
    created_at: datetime = Field(default_factory=datetime.utcnow, nullable=False)


class FaceEmbedding(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    embedding: list[float] = Field(sa_column=Column(JSON, nullable=False))
    created_at: datetime = Field(default_factory=datetime.utcnow, nullable=False)


class Attendance(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id", index=True)
    timestamp: datetime = Field(default_factory=datetime.utcnow, nullable=False)
    type: str = Field(default="check_in")
    note: Optional[str] = None
