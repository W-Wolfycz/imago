"""跨版本 persona 解析：吸收 AstrBot 4.29 与 4.30+ 的签名与返回值差异。

4.29: ``resolve_selected_persona(*, umo, conversation_persona_id, platform_name, provider_settings=None)``
      -> ``(persona_id, persona, force_applied_persona_id, use_webchat_special_default)``
4.30: ``resolve_selected_persona(*, umo, platform_name)``
      -> ``(persona_id, persona, use_webchat_special_default)``

4.30 把会话级强制人格折进 ``config_overrides``（键 ``agent.config.persona.persona_id``），
resolve 只返回配置侧结果，**对话级 persona 需要调用方自己补**。

两处细节决定这个封装不能省：

- 传 ``conversation_persona_id=`` 在 4.30 会 TypeError；按 4 元组解包会 ValueError。
- 补对话级时若不加判断，会把「会话级强制」顶掉——4.29 里 session 优先于 conversation。
"""

from __future__ import annotations

try:
    from astrbot.api import logger
except ImportError:  # 纯逻辑测试环境
    import logging

    logger = logging.getLogger(__name__)

import inspect
from typing import Any

#: 4.29+ 会话级强制人格在 config_overrides 里的键名（两者都可能出现）。
PERSONA_OVERRIDE_KEYS = (
    "agent.config.persona.persona_id",
    "agent.config.persona_id",
)
#: 兼容旧引用；等价于 PERSONA_OVERRIDE_KEYS[0]。
SESSION_OVERRIDE_KEY = PERSONA_OVERRIDE_KEYS[0]


def _lookup_persona(manager: Any, persona_id: str | None) -> Any | None:
    """在宿主的 personas_v3 里按名字查人格对象。"""
    if not persona_id:
        return None
    personas = getattr(manager, "personas_v3", None) or []
    return next((item for item in personas if item.get("name") == persona_id), None)


def _accepts_conversation_persona_id(manager: Any) -> bool:
    """宿主签名里是否还有 `conversation_persona_id`（4.29 及更早）。

    取不到签名时按旧版处理：旧版多传一个关键字只会 TypeError 暴露问题，
    新版少传则不会崩。
    """
    try:
        params = inspect.signature(manager.resolve_selected_persona).parameters
    except (TypeError, ValueError) as exc:  # 内置实现/装饰器拿不到签名
        logger.debug(
            "[Imago] 取 resolve_selected_persona 签名失败，按旧版处理 type=%s",
            type(exc).__name__,
        )
        return True
    return "conversation_persona_id" in params


def _override_reader(manager: Any) -> Any | None:
    """选一个能读会话覆盖的调用入口；读不到返回 None。

    优先用宿主内部同源实现 `astrbot.core.session_overrides.get_overrides`——它与
    `resolve_selected_persona` 读的是同一份数据；宿主没有该模块时退回
    `manager.acm.get_overrides` 这种兼容实现。
    """
    try:
        from astrbot.core.session_overrides import get_overrides  # type: ignore[import-not-found]
    except Exception as exc:  # 更早的版本没有这个模块
        logger.debug("[Imago] session_overrides 不可用 type=%s", type(exc).__name__)
    else:
        return get_overrides

    getter = getattr(getattr(manager, "acm", None), "get_overrides", None)
    return getter if callable(getter) else None


async def _session_override_persona_id(manager: Any, umo: str) -> str | None:
    """读 4.29+ 的会话级强制人格；读不到（旧版/结构变化/异常）一律当没有。"""
    reader = _override_reader(manager)
    if reader is None:
        return None
    try:
        raw = await reader(str(umo))
    except Exception as exc:
        # 读不到会话覆盖时按「没有强制人格」继续，不能因此崩掉整条出图链路
        logger.debug("[Imago] 读取会话 config_overrides 失败 type=%s", type(exc).__name__)
        return None
    if not isinstance(raw, dict):
        return None
    # 有的版本返回 {"overrides": {...}}，有的直接返回 overrides 本体
    overrides = raw.get("overrides") if isinstance(raw.get("overrides"), dict) else raw
    for key in PERSONA_OVERRIDE_KEYS:
        value = overrides.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None



async def resolve_persona(
    manager: Any,
    *,
    umo: str,
    platform_name: str,
    conversation_persona_id: str | None = None,
) -> tuple[str | None, Any | None]:
    """跨版本解析生效 persona，返回 ``(persona_id, persona_object)``。

    按**签名**判断走哪条路径，不用「调用失败就重试」：`except TypeError` 无法区分
    「签名不匹配」和「函数体内自己抛的 TypeError」，后者会被误当成旧版、再调一次、
    又抛同样的错，最终只剩一句语焉不详的失败原因。
    """
    if _accepts_conversation_persona_id(manager):
        # AstrBot <= 4.29：宿主内部自己处理 session 与对话级 persona
        legacy = await manager.resolve_selected_persona(
            umo=umo,
            conversation_persona_id=conversation_persona_id,
            platform_name=platform_name,
        )
        return legacy[0], legacy[1]

    result = await manager.resolve_selected_persona(
        umo=umo,
        platform_name=platform_name,
    )
    persona_id, persona = result[0], result[1]
    if not conversation_persona_id or persona_id == conversation_persona_id:
        return persona_id, persona
    if await _session_override_persona_id(manager, umo):
        # 会话级强制优先于对话级：不能被对话里的旧 persona 顶掉
        return persona_id, persona
    matched = _lookup_persona(manager, conversation_persona_id)
    if matched is None:
        # 对话里记的 persona 已被删除：保持配置侧结果，不静默换成空人格
        return persona_id, persona
    return conversation_persona_id, matched
