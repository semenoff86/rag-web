from __future__ import annotations

import os
import hmac
from typing import Optional, Tuple

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

basic_scheme = HTTPBasic(auto_error=False)


def _get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.getenv(name)
    return val if val else default


def _get_expected_credentials() -> Tuple[str, str]:
    """
    Пока достаем логин/пароль из .env.
    В будущем этот метод можно заменить на чтение из SQLite/Postgres.
    """
    expected_user = _get_env("RAG_LOGIN", "admin1604") or "admin1604"
    expected_pass = _get_env("RAG_PASSWORD", "admin1604") or "admin1604"
    return expected_user, expected_pass


def verify_login_password(credentials: HTTPBasicCredentials = Depends(basic_scheme)) -> None:
    """
    Basic Auth (Authorization: Basic base64(user:pass)).
    """
    if credentials is None or not credentials.username or credentials.password is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing credentials",
            headers={"WWW-Authenticate": 'Basic realm="RAG Web Service"'},
        )

    exp_user, exp_pass = _get_expected_credentials()

    if not hmac.compare_digest(credentials.username, exp_user) or not hmac.compare_digest(credentials.password, exp_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": 'Basic realm="RAG Web Service"'},
        )

