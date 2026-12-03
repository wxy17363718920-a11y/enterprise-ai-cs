import redis

from app.core.config import settings


class RedisRateLimiter:
    """基于 Redis 的用户级限流器，防止恶意刷接口耗尽大模型 Token 预算"""

    def __init__(self) -> None:
        self.client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)

    def check_allowed(self, user_id: str) -> tuple[bool, int]:
        key = f"cs:ratelimit:{user_id}"
        max_req = settings.RATE_LIMIT_MAX_REQUESTS
        window = settings.RATE_LIMIT_WINDOW_SECONDS
        try:
            current = self.client.incr(key)
            if current == 1:
                self.client.expire(key, window)
            ttl = max(self.client.ttl(key), 1)
            if current > max_req:
                return False, ttl
            return True, ttl
        except redis.RedisError:
            return True, 0
