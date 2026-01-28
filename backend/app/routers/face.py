from typing import List
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlmodel import Session, select

from .. import schemas
from ..deps import get_current_user, get_session
from ..models import FaceEmbedding, User
from ..services import face

router = APIRouter(prefix="/face", tags=["face"])


@router.post("/enroll", response_model=schemas.FaceEmbeddingRead)
def enroll_face(
    user_id: int,
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    # Admin can enroll anyone; user can enroll self
    if current_user.role != "admin" and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not allowed to enroll this user")

    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    content = file.file.read()
    try:
        embedding = face.encode_image(content)
    except ValueError as exc:  # no face
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record = FaceEmbedding(user_id=user_id, embedding=embedding)
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


@router.post("/enroll-many")
def enroll_many(
    user_id: int,
    files: List[UploadFile] = File(...),
    min_photos: int = 5,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    # Admin can enroll anyone; user can enroll self
    if current_user.role != "admin" and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not allowed to enroll this user")

    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if len(files) < min_photos:
        raise HTTPException(status_code=400, detail=f"Need at least {min_photos} photos")

    enrolled = 0
    for f in files:
        content = f.file.read()
        try:
            embedding = face.encode_image(content)
        except ValueError:
            continue
        record = FaceEmbedding(user_id=user_id, embedding=embedding)
        session.add(record)
        enrolled += 1

    if enrolled == 0:
        raise HTTPException(status_code=400, detail="No valid faces detected in provided photos")

    session.commit()
    return {"enrolled": enrolled}


@router.delete("/{user_id}/embeddings")
def delete_embeddings(
    user_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    # Only admins can remove embeddings
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admins only")

    rows = session.exec(select(FaceEmbedding).where(FaceEmbedding.user_id == user_id)).all()
    for r in rows:
        session.delete(r)
    session.commit()

    return {"deleted": len(rows)}


@router.post("/recognize", response_model=schemas.RecognitionResult)
def recognize_face(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    content = file.file.read()
    try:
        embedding = face.encode_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rows = session.exec(select(FaceEmbedding)).all()
    known_embeddings = [(row.user_id, row.embedding) for row in rows]
    matched_user_id, distance = face.match_embedding(embedding, known_embeddings)

    if matched_user_id is None:
        return schemas.RecognitionResult(
            user_id=None, name=None, confidence=distance, matched=False
        )

    matched_user = session.get(User, matched_user_id)
    return schemas.RecognitionResult(
        user_id=matched_user.id,
        name=matched_user.name,
        confidence=distance,
        matched=True,
    )


@router.delete("/enroll/{user_id}")
def remove_embeddings(
    user_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    # Admin can remove anyone; user can remove self
    if current_user.role != "admin" and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not allowed to remove embeddings")

    embeddings = session.exec(select(FaceEmbedding).where(FaceEmbedding.user_id == user_id)).all()
    if not embeddings:
        raise HTTPException(status_code=404, detail="No embeddings found for this user")

    for row in embeddings:
        session.delete(row)
    session.commit()
    return {"status": "deleted", "count": len(embeddings)}
