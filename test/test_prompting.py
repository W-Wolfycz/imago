"""
prompt 组装与输出判据的单元测试。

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
        """`usable_summary` 放行拒答或反问会被当摘要存进缓存，角色此后一直用那句话出图。"""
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
        """`provider_supports_image` 判错会让纯文本模型白跑识图，或把能看图的模型拦掉。"""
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
        """`summary_user_prompt` 留空资料块会让模型反问，把空内容当资料会让摘要凭空编造。"""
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
        """`vision_user_prompt` 数量写错会让模型误判参考图张数或做无意义的比较。"""
        single = vision_user_prompt(1)
        self.assertNotIn("张角色参考图里的人物外观证据，先写", single)
        self.assertIn("这张", single)

        for count in (3, 7):
            with self.subTest(count=count):
                self.assertIn(f"这 {count} 张", vision_user_prompt(count))

        self.assertEqual(vision_user_prompt(0), single)
        self.assertEqual(vision_user_prompt(-2), single)

    def test_compose_persona_prompt(self):
        """`compose_persona_prompt` 少列一个角色会让他变成路人，降级时漏后缀会让构图失控。"""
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
        """
        `resolve_style` 配置非 auto 时放过 LLM 的基准等于配置被绕开，非法值会被当真走通用口径。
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
        """`caption_speaker_note` 出镜角色与说话人不同时不加说明，配文会串成出镜角色的口吻。"""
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
