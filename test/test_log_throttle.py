"""
按「一个函数一个测试」验证 log_throttle：节流计数、格式化与 logger 路由。

它是插件全部日志的入口；计数/格式/路由任一写错都会静默丢日志。
"""

import logging
import sys
import types
import unittest
from unittest.mock import patch

from imago import log_throttle


class _RecLogger:
    def __init__(self):
        self.records = []

    def _add(self, level, msg, *args, **kwargs):
        self.records.append((level, msg % args if args else msg))

    def debug(self, msg, *args, **kwargs):
        self._add("debug", msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self._add("info", msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self._add("warning", msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self._add("error", msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        self._add("exception", msg, *args, **kwargs)


class LogThrottleTests(unittest.TestCase):
    def setUp(self):
        log_throttle.reset_throttle()
        self.rec = _RecLogger()
        self._real_logger_for = log_throttle._logger_for
        self.patcher = patch.object(log_throttle, "_logger_for", lambda name: self.rec)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        log_throttle.reset_throttle()

    def test_logn(self):
        """
        测 logn：按调用点/显式键/固定间隔节流，并安全降级调试日志。

        改错会怎样：带 %s 的告警在非报点次数上因占位符数量不匹配抛 TypeError 被丢弃；
        不同调用点/节点共用计数会让另一处故障被旧计数压成 DEBUG 而看不见。
        """
        for _ in range(16):
            log_throttle.logn("warning", "节点失败 node=%s type=%s", "A", "ConnectTimeout")
        warnings = [m for lvl, m in self.rec.records if lvl == "warning"]
        debugs = [m for lvl, m in self.rec.records if lvl == "debug"]
        self.assertEqual(len(warnings), 5)
        self.assertTrue(all(m == "节点失败 node=A type=ConnectTimeout" for m in warnings))
        self.assertEqual(len(debugs), 11)
        self.assertEqual(debugs[0], "节点失败 node=A type=ConnectTimeout（累计 3 次，本次不再重复）")

        self.rec.records.clear()
        log_throttle.reset_throttle("shared")
        for _ in range(8):
            log_throttle.logn("warning", "共用键失败", _key="shared")
        self.assertEqual(sum(1 for lvl, _ in self.rec.records if lvl == "warning"), 4)
        log_throttle.reset_throttle("shared")
        self.assertTrue(log_throttle.logn("warning", "共用键失败", _key="shared"))

        self.rec.records.clear()
        log_throttle.reset_throttle()
        for _ in range(9):
            log_throttle.logn("warning", "按轮巡检", _every=3)
        self.assertEqual(sum(1 for lvl, _ in self.rec.records if lvl == "warning"), 3)

        self.rec.records.clear()
        log_throttle.reset_throttle()
        for _ in range(4):
            log_throttle.logn("debug", "debug 级不节流")
        self.assertEqual([lvl for lvl, _ in self.rec.records], ["debug"] * 4)

        self.rec.records.clear()
        log_throttle.reset_throttle()
        for _ in range(2):
            log_throttle.logn("warning", "进度 %d%%", 50, _key="badfmt")
        log_throttle.logn("warning", "进度 100%", "x", _key="badfmt")
        self.assertEqual(sum(1 for lvl, _ in self.rec.records if lvl == "warning"), 2)
        self.assertTrue(any("format_error=ValueError" in m for lvl, m in self.rec.records if lvl == "debug"))

        with self.assertRaises(ValueError):
            log_throttle.logn("bogus", "未知级别")

    def test_log(self):
        """
        测 log：不节流直发，并拒绝未知级别。

        改错会怎样：级别写错时抛出 AttributeError 打断业务；或每次调用都走节流导致
        启动/终态这类只该出现一次的日志也看不到。
        """
        log_throttle.log("info", "启动完成")
        log_throttle.log("warning", "值=%d", 7)
        self.assertEqual(
            self.rec.records,
            [("info", "启动完成"), ("warning", "值=7")],
        )
        with self.assertRaises(ValueError):
            log_throttle.log("bogus", "未知级别")

    def test_logger_for(self):
        """
        测 _logger_for：按模块名路由到插件专属 logger，取不到时回退全局 logger。

        改错会怎样：子模块日志落到别的 logger 或直接丢；无点 key 的包名匹配失效。
        """
        class _Meta:
            def __init__(self, name):
                self.name = name

        class _LogManager:
            @staticmethod
            def get_plugin_logger(name):
                return ("plugin-logger", name)

        astrbot = types.ModuleType("astrbot")
        core = types.ModuleType("astrbot.core")
        log_mod = types.ModuleType("astrbot.core.log")
        log_mod.LogManager = _LogManager
        star_pkg = types.ModuleType("astrbot.core.star")
        star_mod = types.ModuleType("astrbot.core.star.star")
        star_mod.star_map = {
            "": _Meta("empty"),
            "data.plugins.imago.main": _Meta("imago"),
            "imago": _Meta("imago-top"),
        }
        astrbot.core = core
        core.log = log_mod
        core.star = star_pkg
        star_pkg.star = star_mod
        fakes = {
            "astrbot": astrbot,
            "astrbot.core": core,
            "astrbot.core.log": log_mod,
            "astrbot.core.star": star_pkg,
            "astrbot.core.star.star": star_mod,
        }
        with patch.dict(sys.modules, fakes):
            self.assertEqual(
                self._real_logger_for("data.plugins.imago.services.scheduler"),
                ("plugin-logger", "imago"),
            )
            self.assertEqual(
                self._real_logger_for("imago.core.images"),
                ("plugin-logger", "imago-top"),
            )
            self.assertIs(
                self._real_logger_for("data.plugins.other.main"),
                logging.getLogger("astrbot"),
            )


if __name__ == "__main__":
    unittest.main()
