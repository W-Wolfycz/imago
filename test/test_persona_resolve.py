"""跨版本 persona 解析的兼容层。

本文件守 `resolve_persona` 的**两条路径**：AstrBot 4.29 的旧签名（传
`conversation_persona_id`、返回 4 元组）与 4.30 的新签名（只传 `umo`/`platform_name`、
返回 3 元组且不再处理对话级人格）。

「走了哪条路径」不是靠结果猜的：每组输入都断言 fake 实际收到的关键字——
带 `conversation_persona_id` 说明走的是 TypeError 回退，不带说明走的是新签名分支。
"""

import asyncio
import sys
import types
import unittest
from unittest.mock import patch

from imago.core import persona_resolve
from imago.core.persona_resolve import (
    PERSONA_OVERRIDE_KEYS, SESSION_OVERRIDE_KEY, resolve_persona,
)


class _Overrides:
    """模拟 4.30 的 config_overrides 读取入口。"""

    def __init__(self, values=None, *, fail=False, payload=None):
        self.values = dict(values or {})
        self.fail = fail
        self.payload = payload
        self.calls = 0

    async def get_overrides(self, umo):
        self.calls += 1
        if self.fail:
            raise RuntimeError("overrides 读取失败")
        if self.payload is not None:
            return self.payload
        return dict(self.values)


class LegacyManager:
    """AstrBot 4.29 行为：session 强制 > 对话级 > 配置默认，返回 4 元组。

    `conversation_persona_id` / `platform_name` 必须没有默认值——兼容层正是靠
    「少传一个就 TypeError」识别旧版的。
    """

    def __init__(self, *, default_id, personas, session_id=None):
        self.personas_v3 = personas
        self.default_id = default_id
        self.session_id = session_id
        self.received = []

    async def resolve_selected_persona(
        self, *, umo, conversation_persona_id, platform_name, provider_settings=None,
    ):
        self.received.append({
            "umo": umo,
            "conversation_persona_id": conversation_persona_id,
            "platform_name": platform_name,
        })
        picked = self.session_id or conversation_persona_id or self.default_id
        return picked, self._find(picked), self.session_id, False

    def _find(self, persona_id):
        return next((item for item in self.personas_v3 if item.get("name") == persona_id), None)


class ModernManager:
    """AstrBot 4.30 行为：只返回配置侧结果（含 overrides），对话级由调用方补。"""

    def __init__(self, *, default_id, personas, session_id=None, acm="default"):
        self.personas_v3 = personas
        self.default_id = default_id
        self.acm = (
            _Overrides({SESSION_OVERRIDE_KEY: session_id} if session_id else {})
            if acm == "default"
            else acm
        )
        self.received = []

    async def resolve_selected_persona(self, *, umo, platform_name=""):
        self.received.append({"umo": umo, "platform_name": platform_name})
        overrides = getattr(self.acm, "values", {}) if self.acm else {}
        picked = (overrides or {}).get(SESSION_OVERRIDE_KEY) or self.default_id
        return picked, self._find(picked), False

    def _find(self, persona_id):
        return next((item for item in self.personas_v3 if item.get("name") == persona_id), None)


PERSONAS = [
    {"name": "persona_default", "prompt": "默认"},
    {"name": "persona_alt", "prompt": "备用"},
]


class PersonaResolveTests(unittest.TestCase):
    def test_resolve_persona(self):
        """测 `resolve_persona`：吸收 4.29/4.30 的签名与返回值差异。

        改错会怎样：4.30 上直接 TypeError/ValueError 崩掉出图；或者补对话级补错，
        把用户在当前会话强制的人设顶掉、把已删除的人格换成空——两种都只在出图结果里
        才看得见，页面和日志都正常。

        覆盖分支：4.29 回退（对话级 / 会话强制 / 无对话级）、4.30 新签名（补对话级 /
        会话强制优先 / 对话级已删除 / 与配置结果相同 / overrides 读不到的三形态）。
        """
        def run(manager, conversation_persona_id):
            return asyncio.run(
                resolve_persona(
                    manager,
                    umo="umo",
                    platform_name="qq",
                    conversation_persona_id=conversation_persona_id,
                )
            )

        # (标签, manager, 对话级人格, 期望 (id, prompt), 期望收到 conversation_persona_id)
        cases = [
            # ---- 4.29 路径：必须带 conversation_persona_id ----
            (
                "4.29 对话级",
                LegacyManager(default_id="persona_default", personas=PERSONAS),
                "persona_alt", ("persona_alt", "备用"), True,
            ),
            (
                "4.29 无对话级",
                LegacyManager(default_id="persona_default", personas=PERSONAS),
                None, ("persona_default", "默认"), True,
            ),
            (
                "4.29 会话强制优先",
                LegacyManager(
                    default_id="persona_default", personas=PERSONAS, session_id="persona_alt",
                ),
                "persona_default", ("persona_alt", "备用"), True,
            ),
            # ---- 4.30 路径：只传 umo / platform_name ----
            (
                "4.30 补对话级",
                ModernManager(default_id="persona_default", personas=PERSONAS),
                "persona_alt", ("persona_alt", "备用"), False,
            ),
            (
                "4.30 无对话级",
                ModernManager(default_id="persona_default", personas=PERSONAS),
                None, ("persona_default", "默认"), False,
            ),
            (
                "4.30 会话强制优先",
                ModernManager(
                    default_id="persona_default", personas=PERSONAS, session_id="persona_alt",
                ),
                "persona_default", ("persona_alt", "备用"), False,
            ),
            (
                "对话级已删除",
                ModernManager(default_id="persona_default", personas=PERSONAS),
                "persona_removed", ("persona_default", "默认"), False,
            ),
            (
                "对话级等于配置结果",
                ModernManager(default_id="persona_default", personas=PERSONAS),
                "persona_default", ("persona_default", "默认"), False,
            ),
            (
                "overrides 抛异常",
                ModernManager(
                    default_id="persona_default", personas=PERSONAS, acm=_Overrides(fail=True),
                ),
                "persona_alt", ("persona_alt", "备用"), False,
            ),
            (
                "宿主无 acm",
                ModernManager(default_id="persona_default", personas=PERSONAS, acm=None),
                "persona_alt", ("persona_alt", "备用"), False,
            ),
            (
                "overrides 非 dict",
                ModernManager(
                    default_id="persona_default", personas=PERSONAS,
                    acm=_Overrides(payload=["x"]),
                ),
                "persona_alt", ("persona_alt", "备用"), False,
            ),
        ]

        for label, manager, conversation_persona_id, expected, expects_legacy_kwarg in cases:
            with self.subTest(label):
                persona_id, persona = run(manager, conversation_persona_id)
                self.assertEqual(persona_id, expected[0])
                self.assertIsNotNone(persona, f"{label}: 人格对象不能为空")
                self.assertEqual(persona.get("prompt"), expected[1])

                # 双路径证据：4.29 的 fake 必须收到 conversation_persona_id（走回退），
                # 4.30 的 fake 不该收到它（走新签名）。
                self.assertEqual(len(manager.received), 1, f"{label}: 应只成功解析一次")
                got_legacy_kwarg = "conversation_persona_id" in manager.received[0]
                self.assertEqual(got_legacy_kwarg, expects_legacy_kwarg, label)



def _fake_module_tree(get_overrides):
    """注入 astrbot / astrbot.core / astrbot.core.session_overrides 三层假模块。"""
    astrbot = types.ModuleType("astrbot")
    core = types.ModuleType("astrbot.core")
    session_overrides = types.ModuleType("astrbot.core.session_overrides")
    session_overrides.get_overrides = get_overrides
    astrbot.core = core
    core.session_overrides = session_overrides
    return {
        "astrbot": astrbot,
        "astrbot.core": core,
        "astrbot.core.session_overrides": session_overrides,
    }


class OverrideReaderTests(unittest.TestCase):
    def test_override_reader(self):
        """测 `_override_reader`：挑会话覆盖的读取入口。

        改错会怎样：模块路径写错（少一层包名、函数名写错）会一路 ImportError，
        永远退回 acm 兜底；而 4.30 的 acm 上没有 get_overrides，于是「会话强制
        人格」这条保护静默失效——线上完全看不出来。

        覆盖分支：宿主有 session_overrides（模块函数优先）、只有 acm 方法、
        两者都没有。
        """
        async def fake_get_overrides(umo):
            return {}

        class WithAcm:
            class acm:
                @staticmethod
                async def get_overrides(umo):
                    return {}

        with patch.dict(sys.modules, _fake_module_tree(fake_get_overrides)):
            self.assertIs(persona_resolve._override_reader(None), fake_get_overrides)

        # 没有 session_overrides 模块时退到 acm.get_overrides
        with patch.dict(sys.modules, {"astrbot.core.session_overrides": None}):
            reader = persona_resolve._override_reader(WithAcm())
        self.assertTrue(callable(reader))
        self.assertIsNot(reader, fake_get_overrides)

        # 两样都没有 → None
        with patch.dict(sys.modules, {"astrbot.core.session_overrides": None}):
            self.assertIsNone(persona_resolve._override_reader(object()))


class SessionOverrideTests(unittest.TestCase):
    def test_session_override_persona_id(self):
        """测 `_session_override_persona_id`：从宿主读出会话级强制人格。

        改错会怎样：读不到就返回 None，上层于是认为「没有会话强制」，对话里的旧
        persona 就能顶掉用户在会话里强制的人设，而且不报错。

        覆盖分支：两个键名、容器形态 `{"overrides": {...}}`、值非字符串/空白、
        返回非 dict、读取抛异常、reader 不存在。
        """
        primary, secondary = PERSONA_OVERRIDE_KEYS

        def run(raw_or_exc, *, reader=True):
            async def fake_read(umo):
                if isinstance(raw_or_exc, Exception):
                    raise raw_or_exc
                return raw_or_exc

            reader_fn = fake_read if reader else None
            with patch.object(persona_resolve, "_override_reader", lambda manager: reader_fn):
                return asyncio.run(persona_resolve._session_override_persona_id(None, "umo"))

        cases = [
            ({primary: "persona_alt"}, "persona_alt"),
            ({secondary: "persona_alt"}, "persona_alt"),
            ({secondary: " persona_alt  "}, "persona_alt"),
            ({"overrides": {primary: "persona_alt"}}, "persona_alt"),
            ({"overrides": {secondary: "persona_alt"}}, "persona_alt"),
            ({primary: ""}, None),
            ({primary: "   "}, None),
            ({primary: 123}, None),
            ({}, None),
            (["not", "a", "dict"], None),
            (RuntimeError("boom"), None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(run(raw), expected)

        # reader 拿不到（旧版宿主）→ None
        self.assertIsNone(run({primary: "persona_alt"}, reader=False))


if __name__ == "__main__":
    unittest.main()
