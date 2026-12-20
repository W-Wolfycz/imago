"""
日志入口：``log`` 直发、``logn`` 按调用点 log N 节流。

两个函数签名一致（级别 + `logging` 那套 msg/args/kwargs），区别只有一个：

- ``log``：每次都打。用于"本来就不该重复发生"的事件（启动、卸载、配置校验）和必须一条不漏的诊断；
- ``logn``：同一调用点连续触发时，只在第 1、2、4、8、16… 次打印，中间次数降 DEBUG。
  日志量随次数按 O(log N) 增长：既不刷屏，也不会报过一次就永久静默。

为什么 ``logn`` 按**调用点**分键：同一条 ``logn`` 语句通常只有一个失败语义（"读档失败"、
"订阅失败"），不同语句的失败互不相关，共用一个计数器会让"某处坏了很久"把"另一处刚开始坏"吃掉。
键取文件名与行号，不需要每个调用点自己传 id；需要按业务对象分组或事后清理时传 ``_key``。

用法：

    from .log_throttle import log, logn, reset_throttle

    log("warning", "插件已卸载")
    logn("warning", "合并存储读取失败: %s", type(exc).__name__)
    logn("warning", "订阅失败", _key=f"echo:subscribe_failed:{platform}")

第一个参数是级别（``debug`` / ``info`` / ``warning`` / ``error`` / ``exception``），
其余参数与 ``logging.Logger.<level>`` 完全一致。
"""

from __future__ import annotations

import logging
import sys
import threading
import time

# 级别名 -> logging 的整数级别；只允许这几个，避免把拼错的字符串静默成一个不叫"日志"的东西
LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "exception": logging.ERROR,
}

# 调用点 -> (已发生次数, 下一次应当打印的阈值)。阈值按 1/2/4/8… 递增。
_STATE: dict[str, list[float]] = {}
_LOCK = threading.Lock()
# 同一 key 静默超过该秒数后重新从第 1 次报点，避免故障恢复后再次失败的首条被旧阈值压掉。
_RESET_AFTER_SECONDS = 300.0
_route_warned = False


def _should_emit(key: str) -> tuple[bool, int]:
    """记一次命中；返回 (是否应当按原级别打印, 累计次数)。"""
    now = time.monotonic()
    with _LOCK:
        state = _STATE.get(key)
        if state is None or now - state[2] > _RESET_AFTER_SECONDS:
            state = [0, 1, now]
            _STATE[key] = state
        state[0] += 1
        state[2] = now
        count = int(state[0])
        if count >= state[1]:
            state[1] = max(state[1] * 2, count + 1)
            return True, count
        return False, count


def log(level: str, msg: str, *args, **kwargs) -> None:
    """直发一条日志，不节流。参数与 ``logging.Logger.<level>`` 一致。"""
    if level not in LEVELS:
        raise ValueError("未知日志级别: %r" % (level,))
    frame = sys._getframe(1)
    module_name = frame.f_globals.get("__name__", "")
    getattr(_logger_for(module_name), level)(msg, *args, **kwargs)


def logn(level: str, msg: str, *args, **kwargs) -> bool:
    """
    按调用点 log N 节流的日志。返回本次是否按原级别打印（False 表示只落了 DEBUG）。

    默认按**调用点**（文件:行号）分键，调用方不用操心。两个可选关键字：

    - ``_key``：显式指定键，覆盖默认的调用点。适合"同一个告警在多处调用、
      但应当共用计数"或"需要事后按稳定名字清计数"的场景。
    - ``_every=N``：改为固定间隔（每 N 次必打一次），不走 log N。用于按轮巡检。

    同一键静默超过 300 秒后计数自动从头开始；``level="debug"`` 没有更低级别可降，不做节流。
    """
    if level not in LEVELS:
        raise ValueError("未知日志级别: %r" % (level,))
    frame = sys._getframe(1)
    module_name = frame.f_globals.get("__name__", "")
    if level == "debug":
        # debug 没有更低一级可降，节流会直接丢日志；保持每次直发。
        _logger_for(module_name).debug(msg, *args, **kwargs)
        return True
    try:
        every = int(kwargs.pop("_every", 0) or 0)
    except (TypeError, ValueError):
        every = 0
    explicit = kwargs.pop("_key", "")
    key = str(explicit) if explicit else key_at(frame)
    if every > 0:
        now = time.monotonic()
        with _LOCK:
            state = _STATE.get(key + "#every")
            if state is None or now - state[2] > _RESET_AFTER_SECONDS:
                state = [0, 1, now]
                _STATE[key + "#every"] = state
            state[0] += 1
            state[2] = now
            count = int(state[0])
            emit = count % every == 0
    else:
        emit, count = _should_emit(key)
    if emit:
        target = _logger_for(module_name)
        getattr(target, level)(msg, *args, **kwargs)
        return True
    target = _logger_for(module_name)
    # 先按调用方原占位符格式化，再附累计次数；格式串异常时降级成 repr，绝不让日志打断业务。
    try:
        text = msg % args if args else msg
    except Exception as exc:  # noqa: BLE001 - 日志入口不能抛异常覆盖原错误
        text = f"{msg} | args={args!r} | format_error={type(exc).__name__}"
    target.debug("%s（累计 %d 次，本次不再重复）", text, count, **kwargs)
    return False


def _logger_for(module_name: str):
    """
    取该模块应使用的 logger。

    ``astrbot.api.logger`` 是代理对象，
    它用 ``sys._getframe(1)`` 判断调用者模块来路由到插件专属logger；经过本模块中转后帧已经变了，
    所以这里必须自己按模块名解析。

    只用公开接口：``astrbot.api`` 里那个 ``_resolve_caller_logger`` 是私有名，插件不该依赖。
    解析失败时退回 ``astrbot`` 全局 logger，日志不会丢。
    """
    try:
        from astrbot.core.log import LogManager

        try:
            from astrbot.core.star.star import star_map
        except ImportError:  # 宿主内部布局变化：退回包级别的导出
            from astrbot.core.star import star_map

        for module_path, metadata in star_map.items():
            if not module_path or not getattr(metadata, "name", ""):
                continue
            if module_name == module_path:
                return LogManager.get_plugin_logger(metadata.name)
            package = module_path.rpartition(".")[0] or module_path
            if module_name.startswith(package + "."):
                return LogManager.get_plugin_logger(metadata.name)
    except Exception as exc:  # noqa: BLE001 - 解析不到就用全局 logger，日志不能因路由失败而丢
        global _route_warned
        if not _route_warned:
            _route_warned = True
            logging.getLogger("astrbot").warning(
                "[Imago] 日志路由解析失败，回退全局 logger type=%s", type(exc).__name__,
            )
    return logging.getLogger("astrbot")


def reset_throttle(key: str | None = None) -> None:
    """
    清空节流状态（测试用，或调用方确认"故障已恢复"后让计数从头开始）。

    传 ``key`` 只清该调用点；不传则清空全部。
    """
    with _LOCK:
        if key is None:
            _STATE.clear()
        else:
            _STATE.pop(key, None)


def key_at(frame) -> str:
    """
    取某一帧当前执行行的节流键（与 ``logn`` 用的键同一格式：``文件:行号``）。

    调用方在"故障已恢复"时用它清掉对应告警的计数：``reset_throttle(key_at(f))``，
    其中 ``f`` 是包住那句 ``logn`` 的帧——传函数对象时 GetFrame 不可用，所以这里直接吃帧。
    """
    return "%s:%d" % (frame.f_code.co_filename, frame.f_lineno)
