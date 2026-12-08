"""prompt 组装与输出判据的单元测试。

组织方式：**一个被测函数一个测试**，测试内用 `subTest` 跑多组输入。
"""

import unittest

from imago.core.prompting import (
    BASIS_LABELS,
    caption_speaker_note,
    compose_persona_prompt,
    provider_supports_image,
    resolve_style,
    summary_user_prompt,
    usable_summary,
    vision_user_prompt,
)


class SummaryUsabilityTests(unittest.TestCase):
    def test_usable_summary(self):
        """测 `usable_summary`：判断模型输出能不能当外观摘要存下来。

        改错会怎样：拒答/反问被当成摘要存进缓存，这个角色此后一直用那句话出图，
        页面还标成「自动摘要」——比生成失败难查得多。

        覆盖分支：正常摘要（正向判据命中）、长度下限、`EMPTY` 前缀、问号（反问两种
        措辞）、`None` 与非字符串。
        """
        cases = [
            ("正常摘要", "白发少女，长直发扎成双马尾，深红瞳孔，白色露肩连衣裙。", True),
            ("长度下限", "白发", False),
            ("刚好过下限", "白发红瞳，白色长裙与白袜，黑色长靴。", True),
            ("EMPTY 前缀", "EMPTY —— 该参考图没有可用的外观信息。", False),
            ("您希望反问", "我已经收到这张角色参考图的外观证据，但您还没有给出具体任务。您希望我接下来做什么？", False),
            ("你希望反问", "已收到参考图的外观与氛围信息。请告诉我你希望我基于这些信息产出什么，例如 1. 图像生成提示词", False),
            ("None", None, False),
            ("数字", 123, False),
        ]
        for label, text, expected in cases:
            with self.subTest(label):
                self.assertEqual(usable_summary(text), expected)

    def test_provider_supports_image(self):
        """测 `provider_supports_image`：按 modalities 判断 Provider 能不能看图。

        改错会怎样：纯文本模型被放行，识图请求白跑一次，模型回一句「暂无视觉资料」，
        用户以为图有问题；反过来能看图的模型被拦，识图功能直接不可用。

        覆盖分支：只有 text、含 image、大小写/空白、空模态列表、非 dict、None。
        """
        cases = [
            ("只有 text", {"modalities": ["text"]}, False),
            ("含 image", {"modalities": ["text", "image"]}, True),
            ("大写", {"modalities": ["IMAGE"]}, True),
            ("带空白", {"modalities": [" image "]}, True),
            ("空列表", {"modalities": []}, None),
            ("None 值", {"modalities": None}, None),
            ("空 dict", {}, None),
            ("非 dict", None, None),
            ("字符串", "image", None),
        ]
        for label, config, expected in cases:
            with self.subTest(label):
                self.assertIs(provider_supports_image(config), expected)


class PromptAssemblyTests(unittest.TestCase):
    def test_summary_user_prompt(self):
        """测 `summary_user_prompt`：拼摘要阶段的 user 内容。

        改错会怎样：给空资料块留空标签，模型会当成「给了素材没给任务」而反问；
        把空内容当成有效资料喂进去，摘要会凭空编造。

        覆盖分支：只有证据、两者都空、只有人设、纯空白按缺失、两者都有（人设在前）。
        """
        evidence_only = summary_user_prompt("", "白发少女，深红瞳孔")
        self.assertIn("<visual_evidence>", evidence_only)
        self.assertNotIn("<persona_prompt>", evidence_only)

        empty = summary_user_prompt("", "")
        self.assertNotIn("<visual_evidence>", empty)
        self.assertNotIn("<persona_prompt>", empty)

        persona_only = summary_user_prompt("人设文本", "")
        self.assertIn("<persona_prompt>", persona_only)
        self.assertNotIn("<visual_evidence>", persona_only)

        blank = summary_user_prompt("  \n ", "   ")
        self.assertNotIn("<persona_prompt>", blank)
        self.assertNotIn("<visual_evidence>", blank)

        both = summary_user_prompt("人设文本", "证据")
        self.assertLess(both.index("<persona_prompt>"), both.index("<visual_evidence>"))

    def test_vision_user_prompt(self):
        """测 `vision_user_prompt`：拼识图阶段的 user 内容。

        改错会怎样：把 3 张说成 1 张、或把 1 张说成「比较这 N 张」，模型要么误判
        参考图数量、要么做无意义的「比较」。

        覆盖分支：单图措辞、多图带真实数量、数量不写死、0 与负数钳位到 1。
        """
        single = vision_user_prompt(1)
        self.assertNotIn("张角色参考图里的人物外观证据，先写", single)
        self.assertIn("这张", single)

        for count in (3, 7):
            with self.subTest(count=count):
                self.assertIn(f"这 {count} 张", vision_user_prompt(count))

        self.assertEqual(vision_user_prompt(0), single)
        self.assertEqual(vision_user_prompt(-2), single)

    def test_compose_persona_prompt(self):
        """测 `compose_persona_prompt`：组合最终的 Persona 图片 prompt。

        改错会怎样：少列一个角色＝该角色只靠参考图出现，容易变成路人或消失；
        降级时漏注入后缀＝副脑关闭后构图完全失控；正常路径误注入后缀＝重复约束。

        覆盖分支：单人、多人逐角色列出、`primary_label` 为空时的占位、
        `fallback_suffix` 关闭/开启、风格为 default 时只注入视角后缀。
        """
        single = compose_persona_prompt("白发红瞳", "两人并肩看海")
        self.assertIn("Character identity (stable): 白发红瞳", single)
        self.assertIn("Current scene: 两人并肩看海", single)
        self.assertNotIn("Characters (stable identity", single)

        multi = compose_persona_prompt(
            "主角色摘要", "两人并肩看海",
            primary_label="演示角色甲", others=(("演示角色乙", "白发红瞳"),),
        )
        self.assertIn("- 演示角色甲: 主角色摘要", multi)
        self.assertIn("- 演示角色乙: 白发红瞳", multi)
        self.assertIn("Characters (stable identity", multi)

        unnamed = compose_persona_prompt("主角色摘要", "场景", others=(("演示角色乙", "白发"),))
        self.assertIn("- main character: 主角色摘要", unnamed)

        plain = compose_persona_prompt("摘要", "场景", style="realistic")
        self.assertNotIn("Low-priority", plain)

        with_suffix = compose_persona_prompt("摘要", "场景", style="realistic", fallback_suffix=True)
        self.assertIn("Low-priority", with_suffix)

        default_style = compose_persona_prompt("摘要", "场景", style="default", fallback_suffix=True)
        self.assertNotIn("Low-priority", default_style)


class StyleResolutionTests(unittest.TestCase):
    def test_resolve_style(self):
        """测 `resolve_style`：决定本轮生效的成像基准。

        改错会怎样：配置非 auto 时放过主 LLM 传的基准，等于配置被悄悄绕开；配置 auto
        时把非法值当真，基准落到未收录项、实际走通用口径——两种都只在出图风格上体现。

        覆盖分支：配置非 auto（丢弃请求值）、auto + 合法基准、auto + 非法/空/default。
        """
        cases = [
            ("配置优先", "realistic", "cg3d", "realistic"),
            ("auto 采纳合法值", "auto", "pixel", "pixel"),
            ("auto 无请求值", "auto", "", "auto"),
            ("auto 传 auto", "auto", "auto", "auto"),
            ("auto 传 default", "auto", "default", "auto"),
            ("auto 传 none", "auto", "none", "auto"),
            ("auto 传非法值", "auto", "not-a-basis", "auto"),
            ("空配置落默认", "", "pixel", "default"),
        ]
        for label, configured, requested, expected in cases:
            with self.subTest(label):
                self.assertEqual(resolve_style(configured, requested), expected)
        self.assertTrue(BASIS_LABELS)

    def test_caption_speaker_note(self):
        """测 `caption_speaker_note`：指定角色出镜时的配文补充说明。

        改错会怎样：出镜角色和说话人不同时不加这句，配文会写成出镜角色的口吻，
        群里看起来像两个人在说话（用户已明确反馈过一次）。

        覆盖分支：同一人（空串）、出镜角色与会话人设不同、任一为空、首尾空白。
        """
        self.assertEqual(caption_speaker_note("角色甲", "角色甲"), "")
        self.assertEqual(caption_speaker_note("", "角色甲"), "")
        self.assertEqual(caption_speaker_note("角色甲", ""), "")
        self.assertEqual(caption_speaker_note("  ", "  "), "")

        note = caption_speaker_note("角色甲", "会话角色")
        self.assertIn("角色甲", note)
        self.assertIn("不是你本人", note)
        self.assertIn("不要以对方的口吻", note)


if __name__ == "__main__":
    unittest.main()
