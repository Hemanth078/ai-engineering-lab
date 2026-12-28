"""Authentication API router."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token, get_current_user, hash_password, verify_password
from app.database.session import get_db
from app.models.user import User
from app.schemas.auth import TokenResponse, UserLoginRequest, UserOut, UserRegisterRequest
from app.services.activity import record_activity

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = (
        db.query(User)
        .filter(or_(User.email == payload.email.lower(), User.username == payload.username))
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A user with that email or username already exists.",
        )

    # First registered user can be admin if requested; otherwise prevent arbitrary admin escalation
    # unless explicitly allowed in demo/dev or no admin exists yet.
    has_admin = db.query(User).filter(User.role == "admin").first() is not None
    assigned_role = payload.role
    if assigned_role == "admin" and has_admin:
        assigned_role = "engineer"

    user = User(
        email=payload.email.lower(),
        username=payload.username,
        hashed_password=hash_password(payload.password),
        role=assigned_role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    record_activity(
        db,
        module="auth",
        action="register",
        detail=f"Registered user '{user.username}' with role '{user.role}'.",
        user_id=user.id,
    )

    settings = get_settings()
    token = create_access_token(subject=user.id, role=user.role, settings=settings)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=UserOut.model_validate(user),
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: UserLoginRequest, db: Session = Depends(get_db)):
    identifier = payload.username_or_email.strip()
    user = (
        db.query(User)
        .filter(or_(User.username == identifier, User.email == identifier.lower()))
        .first()
    )
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive.",
        )

    record_activity(
        db,
        module="auth",
        action="login",
        detail=f"User '{user.username}' signed in.",
        user_id=user.id,
    )

    settings = get_settings()
    token = create_access_token(subject=user.id, role=user.role, settings=settings)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=UserOut.model_validate(user),
    )


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return UserOut.model_validate(current_user)
