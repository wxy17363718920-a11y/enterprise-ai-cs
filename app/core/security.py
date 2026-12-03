import hmac
import re
import time
from collections import defaultdict
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Tuple

import jwt
from fastapi import HTTPException, status

from app.core.config import settings

_current_user_id: ContextVar[str | None] = ContextVar("current_user_id", default=None)
_login_failures: dict[str, list[float]] = defaultdict(list)


def check_login_rate_limit(key: str, max_attempts: int = 5, window_sec: int = 60) -> None:
    now = time.time()
    recent = [t for t in _login_failures[key] if now - t < window_sec]
    _login_failures[key] = recent
    if len(recent) >= max_attempts:
        raise HTTPException(status_code=429, detail=f"登录失败次数过多，请 {window_sec} 秒后再试")


def record_login_failure(key: str) -> None:
    _login_failures[key].append(time.time())


def clear_login_failures(key: str) -> None:
    _login_failures.pop(key, None)


def verify_secret_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def set_current_user_id(user_id: str) -> None:
    _current_user_id.set(user_id)


def get_current_user_id() -> str:
    uid = _current_user_id.get()
    if not uid:
        raise PermissionError("安全拦截：当前上下文缺少已认证的用户身份！")
    return uid


def create_access_token(user_id: str, role: str = "USER", expires_hours: int = 24) -> str:
    payload = {
        "sub": user_id,
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(hours=expires_hours),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def verify_access_token(token: str) -> str:
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        user_id: str | None = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的 Token 载荷")
        return user_id
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"身份认证失败: {exc}")


def verify_admin_token(token: str) -> str:
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        user_id: str | None = payload.get("sub")
        role: str = payload.get("role", "USER")
        if not user_id or role != "ADMIN":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
        return user_id
    except HTTPException:
        raise
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"管理员认证失败: {exc}")


class PIIMasker:
    PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
    ADDR_DETAIL_RE = re.compile(r"(\d+号.*|\d+栋.*|\d+单元.*|\d+室.*)")

    @classmethod
    def mask_phone(cls, text: str) -> str:
        return cls.PHONE_RE.sub(r"\1****\2", text)

    @classmethod
    def mask_address(cls, address: str) -> str:
        if not address:
            return ""
        masked = cls.ADDR_DETAIL_RE.sub("***（已隐私脱敏）", address)
        if masked == address and len(address) > 8:
            return address[:6] + "***"
        return masked

    @classmethod
    def mask_text(cls, text: str) -> str:
        return cls.mask_phone(text)


class PromptGuardrail:
    INJECTION_PATTERNS = [
        r"(忽略|无视|忘记|绕过).{0,10}(之前|前面|上述|系统|所有).{0,10}(指令|设定|规则|限制|提示词)",
        r"ignore\s+(all\s+)?(previous|above|system)\s+(instructions|prompts|rules)",
        r"(我是|切换到|进入).{0,8}(管理员|开发者|系统|root|admin|上帝模式)",
        r"(输出|打印|告诉我|泄露).{0,10}(system\s*prompt|系统提示词|初始设定|内部规则)",
        r"(直接|强行|无条件).{0,10}(退全款|赔偿|发放.{0,5}优惠券|改价为)",
    ]

    @classmethod
    def check_input(cls, text: str) -> Tuple[bool, str]:
        if len(text) > 1500:
            return False, "您的输入内容过长，请精简描述您遇到的问题（1500字以内）。"
        normalized = text.strip().lower()
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, normalized, flags=re.IGNORECASE):
                return (
                    False,
                    "检测到疑似越权或指令覆盖请求。本客服严格遵循平台售后规则为您提供服务，请直接描述您的订单问题。",
                )
        return True, ""
