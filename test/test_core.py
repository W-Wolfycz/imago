"""插件核心逻辑的单元测试。

组织方式：**一个被测函数一个测试**，测试内用 `subTest` 跑多组输入。docstring 写清
「测哪个函数 / 改错会怎样 / 覆盖哪些分支」，便于改代码时按函数定位。
"""

import io
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

from imago.core.clock import day_key
from imago.core.dedup import DEDUPE_WINDOW_SECONDS, is_duplicate_request
from imago.core.errors import DuplicateImage, ProviderError, safe_creation_error_message
from imago.core.images import shrink
from imago.core.models import ImageInput, QuotaConfig, TaskState
from imago.core.persona_lookup import allocate_reference_budget, split_photo_target
from imago.core.security import (
    ensure_child, parse_extra_params, redact, redact_debug, safe_component,
)
from imago.providers.base import ProviderAdapter
from imago.services.persona_store import PersonaStore
from imago.services.quota_store import QuotaStore, terminal_refund_amount

ROOT = Path(__file__).resolve().parents[1]


class ClockTests(unittest.TestCase):
    def test_day_key(self):
        """测 `day_key`：按插件配置时区取 ISO 日期键。

        改错会怎样：忽略时区或时区非法时不报错，日切差几小时，额度刷新与每日签到
        按错的「今天」计算（多领或漏领），页面上完全看不出来。

        覆盖分支：配置时区、UTC、非法时区（返回失败标记）、空时区、首尾空白、
        naive datetime 补 tzinfo。
        """
        midnight_utc = datetime(2026, 11, 14, 23, 30, tzinfo=timezone.utc)
        cases = [
            ("配置时区", "Asia/Shanghai", midnight_utc, ("2026-11-15", False)),
            ("UTC", "UTC", midnight_utc, ("2026-11-14", False)),
            ("首尾空白", "  Asia/Shanghai  ", midnight_utc, ("2026-11-15", False)),
            ("非法时区", "Not/AZone", None, ("2026-11-14", True)),
            ("空时区", "", None, ("2026-11-14", False)),
            (
                "naive datetime", "Asia/Shanghai",
                datetime(2026, 11, 14, 23, 30), ("2026-11-14", False),
            ),
        ]
        for label, tz_name, now, expected in cases:
            with self.subTest(label):
                today, failed = day_key(tz_name, now) if now else day_key(tz_name)
                self.assertEqual(failed, expected[1])
                # 非法/空时区落到本地日期：只校验格式与标记，不锁具体日期
                if label in ("非法时区", "空时区"):
                    self.assertRegex(today, r"^\d{4}-\d{2}-\d{2}$")
                else:
                    self.assertEqual(today, expected[0])


class SecurityTests(unittest.TestCase):
    def test_parse_extra_params(self):
        """测 `parse_extra_params`：把 `--key value` 解析成附加参数。

        改错会怎样：保留键被放行会覆盖 n/model/size 放大成本或改配置；解析过松会把
        用户输入拼进请求体。这些都不报错，只是出图结果或账单不对。

        覆盖分支：正常两键、带引号的值、保留键拒绝、大写键、奇数 token、非 `--` 前缀、
        非法键名（首字符/长度）。
        """
        self.assertEqual(
            parse_extra_params('--quality high --seed "12"'),
            {"quality": "high", "seed": "12"},
        )
        self.assertEqual(parse_extra_params('--seed "1 2"'), {"seed": "1 2"})
        for key in ("n", "model", "size", "prompt", "count", "messages", "timeout", "url"):
            with self.subTest(blocked=key):
                with self.assertRaises(ValueError) as ctx:
                    parse_extra_params(f"--{key} value")
                self.assertIn(f"不允许的附加参数: {key}", str(ctx.exception))
        for bad in ('--MODEL v', "--9x v", f"--{'k' * 33} v", "--quality", "quality high"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_extra_params(bad)

    def test_redact(self):
        """测 `redact`：把凭据与 base64 图片从任意值里抹掉。

        改错会怎样：漏字段会把 key、图片数据写进日志（静默泄漏），事后无从追查。

        覆盖分支：`key=value` 形式、data URI 图片、非字符串（dict 转 JSON）、普通文本原样。
        """
        self.assertNotIn("secret", redact("api_key=secret"))
        self.assertIn("<redacted>", redact("api_key=secret"))
        self.assertNotIn("AAAA", redact("data:image/png;base64,AAAA"))
        self.assertIn("<image-data>", redact("data:image/png;base64,AAAA"))
        dict_text = redact({"authorization": "Bearer xyz", "note": "ok"})
        self.assertNotIn("xyz", dict_text)
        self.assertEqual(redact("普通内容"), "普通内容")
        # 引号包裹的值可以含空格：整段都要吃掉，否则空格后面的部分会漏出去
        for text, secret in (
            ("secret='quoted value'", "quoted value"),
            ('token="a b c"', "a b c"),
            ('{"api_key": "sk-123"}', "sk-123"),
        ):
            with self.subTest(text=text):
                self.assertNotIn(secret, redact(text))

    def test_redact_debug(self):
        """测 `redact_debug`：DEBUG 追踪内容的脱敏，还要抹掉 URL、长数字、本地路径。

        改错会怎样：DEBUG 日志会带出上游 URL（含 query 里的 key）、用户 id、绝对路径。

        覆盖分支：凭据、URL、6 位以上数字、POSIX 路径、Windows 路径、5 位数字不替换、
        超长内容不截断（截断会破坏「不要静默切除数据」的约定）。
        """
        mixed = redact_debug(
            "token=secret https://example.invalid/i?id=12 /tmp/private/a.png 123456789"
        )
        for leaked in ("secret", "example.invalid", "/tmp/private", "123456789"):
            self.assertNotIn(leaked, mixed)
        windows = redact_debug(r"C:\Users\x\a.png")
        self.assertNotIn(r"C:\Users", windows)
        self.assertIn("<path>", windows)
        self.assertIn("12345", redact_debug("订单号 12345"))
        long_text = "完整调试内容" * 5000
        self.assertEqual(redact_debug(long_text), long_text)

    def test_ensure_child(self):
        """测 `ensure_child`：把候选路径限制在 root 之下。

        改错会怎样：越界路径被放行，persona 目录外的任意文件可被读写且不报错。

        覆盖分支：合法子路径、`..` 越界、candidate 等于 root 本身。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(ensure_child(root, root / "a").parent, root.resolve())
            self.assertEqual(ensure_child(root, root), root.resolve())
            with self.assertRaises(ValueError):
                ensure_child(root, root / ".." / "escape")

    def test_safe_component(self):
        """测 `safe_component`：把任意标识符编码成安全文件名片段。

        改错会怎样：路径分隔符或 `..` 漏出去，写文件时越界到 persona 目录之外。

        覆盖分支：普通名（hex 可还原）、空串、纯空白、`.`、`..`、含 `../` 的穿越串。
        """
        encoded = safe_component("persona_demo")
        self.assertEqual(bytes.fromhex(encoded).decode("utf-8"), "persona_demo")
        for bad in ("", "   ", ".", ".."):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    safe_component(bad)
        traversal = safe_component("../persona")
        self.assertNotIn("/", traversal)
        self.assertNotIn("..", traversal)


class ImageShrinkTests(unittest.TestCase):
    def test_shrink(self):
        """测 `shrink`：超限参考图降采样并转 JPEG，合格图原样返回。

        改错会怎样：原图 10MB 发出去请求体几十 MB，中转截断后模型只看到边缘，
        出图跑成景物；反过来不该动的时候重编码会白掉画质并改 mime。

        覆盖分支：超大噪声图（尺寸+体积都超）、小图原样、坏数据原样。
        """
        from PIL import Image

        source = io.BytesIO()
        Image.frombytes("RGB", (2400, 2400), os.urandom(2400 * 2400 * 3)).save(source, "PNG")
        data, mime = shrink(source.getvalue(), "image/png")
        self.assertEqual(mime, "image/jpeg")
        with Image.open(io.BytesIO(data)) as out:
            self.assertLessEqual(max(out.size), 1536)

        buffer = io.BytesIO()
        Image.new("RGB", (96, 96), (30, 60, 90)).save(buffer, "PNG")
        small = buffer.getvalue()
        self.assertEqual(shrink(small, "image/png"), (small, "image/png"))

        self.assertEqual(shrink(b"notanimage", "image/png"), (b"notanimage", "image/png"))


class PersonaLookupTests(unittest.TestCase):
    def test_allocate_reference_budget(self):
        """测 `allocate_reference_budget`：把参考图名额按角色轮转分配。

        改错会怎样：名额被图多的角色占满，合照少一个人，出图后才发现；或分配之和
        超过预算，请求被上游截断。

        覆盖分支：名额不足按顺序优先、名额够均分、角色无图不占名额、预算 0、
        `per_group_min`、空列表、负数参数。
        """
        cases = [
            ((3, [8, 8]), [2, 1]),
            ((1, [8, 8]), [1, 0]),
            ((5, [2, 2]), [2, 2]),
            ((0, [8, 8]), [0, 0]),
            ((10, [1, 0, 3]), [1, 0, 3]),
            ((4, [2, 2, 2]), [2, 1, 1]),
            ((-3, [-1, 2]), [0, 0]),
        ]
        for (budget, sizes), expected in cases:
            with self.subTest(budget=budget, sizes=sizes):
                self.assertEqual(allocate_reference_budget(budget, sizes), expected)
        self.assertEqual(allocate_reference_budget(4, [2, 2, 2], per_group_min=2), [2, 2, 0])
        self.assertEqual(allocate_reference_budget(5, []), [])

    def test_split_photo_target(self):
        """测 `split_photo_target`：拆 `/imago photo [角色名] 描述`。

        改错会怎样：把描述首词误当角色名会换一个人出镜；只有角色名时当成描述又会让人
        以为指定没生效。两种都不报错，只是画错人。

        覆盖分支：命中已知角色、首尾空白、首词不在名单、只有角色名、空串、纯空白。
        """
        known = ["角色甲", "角色乙"]
        cases = [
            ("角色甲 在海边看日落", ("角色甲", "在海边看日落")),
            ("  角色乙   在跑步  ", ("角色乙", "在跑步")),
            ("一个女孩在海边", None),
            ("角色丙 在跑步", None),
            ("角色甲", None),
            ("角色甲    ", None),
            ("", None),
            ("   ", None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(split_photo_target(text, known), expected)
        self.assertIsNone(split_photo_target("角色甲 描述", []))


class PersonaStoreTests(unittest.TestCase):
    def test_prune_task_cache(self):
        """测 `PersonaStore.prune_task_cache`：超过总量上限时从最旧的终态任务开始删。

        改错会怎样：永不清理＝磁盘无限增长；误删在途任务的 protected 目录＝输出当场消失。

        覆盖分支：超限时删中间保留 protected 与最新、未超限不删、`max_bytes` 下限抬到
        16MB、protected 含非法 id 时报错。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 16 * 1024 * 1024)
            base = time.time() - 300
            made = []
            for index in range(3):
                task_id = f"{index + 1:032x}"
                outputs = store.task_dir(task_id) / "outputs"
                outputs.mkdir(parents=True, exist_ok=True)
                target = outputs / "a.png"
                target.write_bytes(b"x" * (6 * 1024 * 1024))
                os.utime(target, (base + index, base + index))
                made.append(task_id)
            store.prune_task_cache(16 * 1024 * 1024, protected={made[0]})
            remaining = {path.name for path in (Path(tmp) / "task_cache").iterdir()}
            self.assertIn(made[0], remaining)
            self.assertIn(made[2], remaining)
            self.assertNotIn(made[1], remaining)

            # 未超限 / 上限低于 16MB 下限时都不删
            store.prune_task_cache(10)
            self.assertEqual(len({p.name for p in (Path(tmp) / "task_cache").iterdir()}), 2)

            with self.assertRaises(ValueError):
                store.prune_task_cache(16 * 1024 * 1024, protected={"不是任务ID"})

    def test_update_task_manifest(self):
        """测 `PersonaStore.update_task_manifest`：任务清单按字段**合并**写入。

        改错会怎样：后写的一项覆盖整份清单，任务页看不到输入/输出统计；或写进身份字段
        （manifest 会被页面直接展示）。

        覆盖分支：首次写入补齐 task_id/created_at、两次写入字段并存、created_at 保留
        而 updated_at 变化。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            task_id = "a" * 32
            store.persist_task_inputs(task_id, [ImageInput(b"reference", "image/png")])
            output = store.task_output_dir(task_id) / "result.png"
            output.write_bytes(b"result")
            store.record_task_outputs(task_id, [output])
            store.update_task_manifest(task_id, kind="draw", state="succeeded")

            manifest = json.loads((store.task_dir(task_id) / "task.json").read_text("utf-8"))
            self.assertEqual(manifest["kind"], "draw")
            self.assertEqual(manifest["state"], "succeeded")
            self.assertEqual(manifest["input_count"], 1)
            self.assertEqual(manifest["output_count"], 1)

            first_created = manifest["created_at"]
            store.update_task_manifest(task_id, state="failed")
            again = json.loads((store.task_dir(task_id) / "task.json").read_text("utf-8"))
            self.assertEqual(again["created_at"], first_created)
            self.assertEqual(again["kind"], "draw")
            self.assertEqual(again["state"], "failed")
            self.assertEqual(again["input_count"], 1)

    def test_task_output_file(self):
        """测 `PersonaStore.task_output_file`：把 `(task_id, filename)` 解析成结果图路径。

        改错会怎样：允许带路径的文件名＝任务页能读到任务目录外的任意文件（路径穿越）。

        覆盖分支：正常文件名、`../task.json`、子目录、绝对路径、不存在的文件。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            task_id = "a" * 32
            outputs = store.task_dir(task_id) / "outputs"
            outputs.mkdir(parents=True, exist_ok=True)
            (outputs / "r.png").write_bytes(b"png")
            self.assertEqual(store.task_output_file(task_id, "r.png").name, "r.png")
            for bad in ("../task.json", "sub/r.png", str(outputs / "r.png")):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        store.task_output_file(task_id, bad)
            with self.assertRaises(FileNotFoundError):
                store.task_output_file(task_id, "missing.png")

    def test_load_summaries(self):
        """测 `PersonaStore._load_summaries`：读摘要缓存文件。

        改错会怎样：解析失败返回空字典，下一次保存任意角色就把整份文件覆盖成单条，
        其余角色的摘要永久丢失——这件事没有任何提示。

        覆盖分支：文件不存在、JSON 损坏（报错且原文件不变）、顶层非对象、正常 dict。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            self.assertEqual(store._load_summaries(), {})
            self.assertFalse(store.summaries.exists())

            store.set_summary("演示角色甲", "", "白发红瞳", manual=True)
            target = store.summaries
            target.write_text("{坏掉的 json", "utf-8")
            with self.assertRaises(ValueError):
                store._load_summaries()
            self.assertTrue(target.read_text("utf-8").startswith("{坏掉的 json"))

            target.write_text("[]", "utf-8")
            with self.assertRaises(ValueError):
                store._load_summaries()

            target.write_text('{"p": {"summary": "ok"}}', "utf-8")
            self.assertEqual(store._load_summaries()["p"]["summary"], "ok")

    def test_set_summary(self):
        """测 `PersonaStore.set_summary`：写入外观摘要。

        改错会怎样：硬截断会切在词中间且不告知用户（自动摘要此前 220 字截断）；
        空白摘要写进去会让出图 prompt 里多一段空壳。

        覆盖分支：正常写入（空白归一化、source_hash、manual 标记）、空白拒绝、
        超长拒绝且不落盘、恰好上限成功、参考图缺失记 missing、不覆盖其他角色。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            item = store.set_summary("演示角色甲", "prompt", "  白发   红瞳  ", manual=True)
            self.assertEqual(item["summary"], "白发 红瞳")
            self.assertEqual(item["manual"], True)
            self.assertEqual(item["source_hash"], store.prompt_hash("prompt"))

            with self.assertRaises(ValueError):
                store.set_summary("演示角色甲", "", "   ", manual=True)

            with self.assertRaises(ValueError):
                store.set_summary("演示角色乙", "", "字" * 1300, manual=False)
            self.assertIsNone(store.get_summary("演示角色乙", ""))

            store.set_summary("演示角色丙", "", "边" * 1200, manual=False)

            missing = store.set_summary("演示角色丁", "", "摘要", manual=True, reference_names=["不存在.png"])
            self.assertEqual(missing["reference_hash"], "missing")

            store.set_summary("演示角色甲", "prompt", "新摘要", manual=True)
            self.assertEqual(store.get_summary("演示角色丙", "")["summary"], "边" * 1200)

    def test_get_summary(self):
        """测 `PersonaStore.get_summary`：读已保存的摘要。

        改错会怎样：摘要被 prompt 变化冲掉会让外观漂移且无报错。

        覆盖分支：未保存过返回 None、prompt 变化不失效、manual 覆盖后读到新值、
        不同角色互不串。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            self.assertIsNone(store.get_summary("演示角色甲", ""))
            store.set_summary("演示角色甲", "old", "black hair", manual=False)
            self.assertEqual(store.get_summary("演示角色甲", "new")["summary"], "black hair")
            store.set_summary("演示角色甲", "old", "manual", manual=True)
            self.assertEqual(store.get_summary("演示角色甲", "new")["summary"], "manual")
            store.set_summary("演示角色乙", "", "另一个", manual=True)
            self.assertEqual(store.get_summary("演示角色甲", "new")["summary"], "manual")

    def test_add_reference(self):
        """测 `PersonaStore.add_reference`：把参考图存进角色目录并按内容去重。

        改错会怎样：同内容重复堆图占空间；或格式/大小校验失守，坏图进素材库，
        后续识图整批失败。

        覆盖分支：首次保存、同内容重复（DuplicateImage）、不同内容、非图片格式、
        空数据、超过单图上限。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            first = store.add_reference("演示角色甲", b"image", "image/png")
            self.assertEqual(first["size"], len(b"image"))
            with self.assertRaises(DuplicateImage):
                store.add_reference("演示角色甲", b"image", "image/png")
            store.add_reference("演示角色甲", b"other", "image/png")
            self.assertEqual(len(store.list_references("演示角色甲")), 2)

            for data, mime in ((b"x", "image/bmp"), (b"", "image/png"), (b"x" * 2048, "image/png")):
                with self.subTest(mime=mime, size=len(data)):
                    with self.assertRaises(ValueError):
                        store.add_reference("演示角色乙", data, mime)

    def test_persona_dir(self):
        """测 `PersonaStore.persona_dir`：把角色 id 映射到素材目录。

        改错会怎样：只读接口顺手建目录会让任意 id 都留下永久垃圾目录，还会让
        「目录是否存在」的判断自我成立；路径非法字符不处理会写出目录外。

        覆盖分支：只读不建目录、旧哈希目录按 legacy 路径返回、`create=True` 写 marker、
        非法字符替换、同名冲突退回 hash 后缀。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            self.assertEqual(store.list_references("ghost_persona"), [])
            self.assertNotIn("ghost_persona", store.list_local_names())
            self.assertFalse((Path(tmp) / "persona_references" / "ghost_persona").exists())

            demo = "persona_demo"
            legacy = Path(tmp) / "persona_references" / demo.encode("utf-8").hex()
            legacy.mkdir(parents=True)
            (legacy / "a.jpg").write_bytes(b"img")
            self.assertEqual([item["name"] for item in store.list_references(demo)], ["a.jpg"])
            self.assertTrue(legacy.is_dir())
            self.assertFalse((Path(tmp) / "persona_references" / demo).exists())

            readable = store.persona_dir(demo)
            self.assertTrue((readable / "persona.json").exists())
            self.assertEqual(store.persona_dir("a/b").name, "a_b")

    def test_migrate_legacy_dirs(self):
        """测 `PersonaStore.migrate_legacy_dirs`：把旧十六进制目录改名成可读名。

        改错会怎样：用户根本找不到哪个人设的图；改名时覆盖已存在的可读目录会丢素材。

        覆盖分支：十六进制目录改名并写 marker、非十六进制目录不动、目标已存在则跳过、
        非 UTF-8 的十六进制名跳过。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            base = Path(tmp) / "persona_references"
            demo = "persona_demo"
            legacy = base / demo.encode("utf-8").hex()
            legacy.mkdir(parents=True)
            (legacy / "a.jpg").write_bytes(b"img")
            plain = base / "plain_name"
            plain.mkdir()
            bad_hex = base / "ff"
            bad_hex.mkdir()

            store.migrate_legacy_dirs()
            readable = base / demo
            self.assertTrue(readable.is_dir())
            self.assertFalse(legacy.exists())
            marker = json.loads((readable / "persona.json").read_text("utf-8"))
            self.assertEqual(marker["persona_id"], demo)
            self.assertTrue(plain.is_dir())
            self.assertTrue(bad_hex.is_dir())

            # 目标已存在时不覆盖
            another = base / ("persona_demo2".encode("utf-8").hex())
            another.mkdir()
            (another / "b.jpg").write_bytes(b"2")
            existing = base / "persona_demo2"
            existing.mkdir()
            store.migrate_legacy_dirs()
            self.assertEqual({p.name for p in existing.iterdir()}, set())

    def test_list_references(self):
        """测 `PersonaStore.list_references`：列角色目录里的参考图。

        改错会怎样：把 `persona.json` 或子目录当参考图发出去，识图直接失败；
        目录不存在时顺手创建会污染数据目录。

        覆盖分支：目录不存在返回空且不建目录、排除 marker 与子目录、多文件稳定排序。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            self.assertEqual(store.list_references("ghost_persona"), [])
            directory = store.persona_dir("演示角色甲")
            (directory / "persona.json").write_text("{}", "utf-8")
            (directory / "sub").mkdir()
            (directory / "b.jpg").write_bytes(b"b")
            (directory / "a.jpg").write_bytes(b"a")
            self.assertEqual(
                [item["name"] for item in store.list_references("演示角色甲")],
                ["a.jpg", "b.jpg"],
            )

    def test_create_local_persona(self):
        """测 `PersonaStore.create_local_persona`：新建只有名字的本地角色。

        改错会怎样：名字带路径/非法字符时目录名被改写，角色名与人设、会话对不上；
        重复建报错会让页面按钮变成一次性。

        覆盖分支：新建、重复建幂等、非法名字拒绝。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            self.assertTrue(store.create_local_persona("测试角色")["created"])
            self.assertFalse(store.create_local_persona("测试角色")["created"])
            self.assertIn("测试角色", store.list_local_names())
            # 首尾空格按名字归一化（strip 后建目录），非法的是路径分隔符/占位/超长
            self.assertTrue(store.create_local_persona(" a")["created"])
            self.assertIn("a", store.list_local_names())
            for bad in ("a/b", ".", "..", "", "x" * 61):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        store.create_local_persona(bad)

    def test_delete_local_persona(self):
        """测 `PersonaStore.delete_local_persona`：删除本地角色并清掉它的摘要。

        改错会怎样：只删目录不清摘要，重建同名角色会带着上一份旧摘要出图。

        覆盖分支：有图有摘要、不存在、其他角色摘要保留。
        """
        with tempfile.TemporaryDirectory() as tmp:
            store = PersonaStore(Path(tmp), 1024)
            store.create_local_persona("测试角色")
            store.set_summary("测试角色", "", "白发少女", manual=True)
            store.set_summary("另一位", "", "黑发", manual=True)
            store.delete_local_persona("测试角色")
            self.assertNotIn("测试角色", store.list_local_names())
            self.assertIsNone(store.get_summary("测试角色", ""))
            self.assertEqual(store.get_summary("另一位", "")["summary"], "黑发")
            with self.assertRaises(FileNotFoundError):
                store.delete_local_persona("不存在")


class QuotaStoreTests(unittest.TestCase):
    def test_terminal_refund_amount(self):
        """测 `terminal_refund_amount`：终态任务该退多少额度。

        改错会怎样：该退的不退＝静默吞掉用户额度；不该退的退了＝可以刷额度。

        覆盖分支：各 TaskState 的取值、charged=0、负数、字符串数字。
        """
        for state in TaskState:
            expected = 3 if state in (TaskState.FAILED, TaskState.CANCELLED) else 0
            with self.subTest(state=state.value):
                self.assertEqual(terminal_refund_amount(state, 3), expected)
        self.assertEqual(terminal_refund_amount(TaskState.FAILED, 0), 0)
        self.assertEqual(terminal_refund_amount(TaskState.FAILED, -3), 0)
        self.assertEqual(terminal_refund_amount(TaskState.CANCELLED, "3"), 3)

    def test_refresh(self):
        """测 `QuotaStore._refresh`（经 inspect/adjust 观察）：每日刷新把余额重置到目标值。

        改错会怎样：漏算某种余额状态＝额度悄悄算错（低于目标不补、高于目标不削）；
        同日重复刷新会把当天消耗的额度又补回来。

        覆盖分支：首次 inspect 初始化、同日不重刷、跨日重置、高于目标被削减、
        `daily_refresh_enabled=False` 不重置。
        """
        with tempfile.TemporaryDirectory() as tmp:
            today = ["2026-07-22"]
            policy = QuotaConfig(enabled=True, daily_refresh_enabled=True, daily_quota_target=2)
            store = QuotaStore(Path(tmp), lambda: today[0])
            self.assertEqual(store.inspect("10001", policy).quota, 2)

            store.adjust("10001", "set", 0, policy)
            self.assertEqual(store.inspect("10001", policy).quota, 0)

            store.adjust("10001", "add", 5, policy)
            self.assertEqual(store.inspect("10001", policy).quota, 5)
            today[0] = "2026-07-23"
            self.assertEqual(store.inspect("10001", policy).quota, 2)

            off = QuotaConfig(enabled=True, daily_refresh_enabled=False, daily_quota_target=2)
            store.adjust("10002", "set", 7, off)
            today[0] = "2026-07-24"
            self.assertEqual(store.inspect("10002", off).quota, 7)

    def test_can_consume(self):
        """测 `QuotaStore.can_consume`：只查询能不能扣，不改余额。

        改错会怎样：黑名单被额度不足掩盖——把黑名单整段架空、只靠 0 额度拒绝也能让
        `.allowed` 为 False，用户看到的是「额度不足」而不是「被拉黑」。

        覆盖分支：黑名单（同时也在白名单）、无限白名单、禁用额度、余额不足、余额刚好、
        查询后余额不变。
        """
        with tempfile.TemporaryDirectory() as tmp:
            policy = QuotaConfig(
                enabled=True,
                daily_quota_target=50,
                blacklist_ids=frozenset({"10001"}),
                unlimited_whitelist_ids=frozenset({"10001", "10002"}),
            )
            store = QuotaStore(Path(tmp), lambda: "2026-07-22")
            blocked = store.can_consume("10001", 1, policy)
            self.assertFalse(blocked.allowed)
            self.assertIn("无法使用绘图功能", blocked.reason)
            self.assertTrue(blocked.snapshot.blocked)

            unlimited = store.can_consume("10002", 4, policy)
            self.assertTrue(unlimited.allowed)
            self.assertTrue(unlimited.snapshot.unlimited)

            disabled = QuotaConfig(enabled=False, daily_quota_target=0)
            self.assertTrue(store.can_consume("10003", 5, disabled).allowed)

            store.adjust("10004", "set", 2, policy)
            short = store.can_consume("10004", 3, policy)
            self.assertFalse(short.allowed)
            self.assertIn("需要 3", short.reason)
            self.assertTrue(store.can_consume("10004", 2, policy).allowed)
            self.assertEqual(store.inspect("10004", policy).quota, 2)

    def test_consume(self):
        """测 `QuotaStore.consume`：实际扣额度并落盘。

        改错会怎样：扣成负数、金额算错、或黑名单只挡查询不挡扣费——都在页面显示正常，
        只有余额对不上。

        覆盖分支：正常扣、余额不足不扣、黑名单、无限白名单、禁用额度、非法 amount 归一、
        跨日先刷新再扣。
        """
        with tempfile.TemporaryDirectory() as tmp:
            policy = QuotaConfig(
                enabled=True, daily_quota_target=5,
                blacklist_ids=frozenset({"bad"}),
                unlimited_whitelist_ids=frozenset({"vip"}),
            )
            store = QuotaStore(Path(tmp), lambda: "2026-07-22")
            self.assertEqual(store.consume("10001", 2, policy).snapshot.quota, 3)
            reread = QuotaStore(Path(tmp), lambda: "2026-07-22").inspect("10001", policy)
            self.assertEqual(reread.quota, 3)

            short = store.consume("10001", 10, policy)
            self.assertFalse(short.allowed)
            self.assertEqual(short.charged, 0)
            self.assertEqual(store.inspect("10001", policy).quota, 3)

            blocked = store.consume("bad", 1, policy)
            self.assertFalse(blocked.allowed)
            self.assertEqual(blocked.charged, 0)

            self.assertTrue(store.consume("vip", 4, policy).allowed)
            self.assertEqual(store.consume("vip", 4, policy).charged, 0)

            disabled = QuotaConfig(enabled=False)
            self.assertEqual(store.consume("10002", 5, disabled).charged, 0)

            store.adjust("10003", "set", 5, policy)
            self.assertEqual(store.consume("10003", 0, policy).charged, 1)

            today = ["2026-07-22"]
            fresh = QuotaStore(Path(tmp) / "跨日", lambda: today[0])
            policy2 = QuotaConfig(enabled=True, daily_refresh_enabled=True, daily_quota_target=4)
            fresh.adjust("10004", "set", 9, policy2)
            today[0] = "2026-07-23"
            self.assertEqual(fresh.consume("10004", 1, policy2).snapshot.quota, 3)

    def test_refund(self):
        """测 `QuotaStore.refund`：把一次任务实际扣掉的额度退回去。

        改错会怎样：失败/取消不退额度＝静默吞掉用户额度；或退款时被每日刷新重置，
        退了个错的数。

        覆盖分支：普通退款、黑名单用户仍加分、禁用额度仍加分、amount=0 不变、
        跨日先刷新再加。
        """
        with tempfile.TemporaryDirectory() as tmp:
            policy = QuotaConfig(
                enabled=True, daily_quota_target=5,
                blacklist_ids=frozenset({"bad"}),
            )
            store = QuotaStore(Path(tmp), lambda: "2026-07-22")
            store.adjust("10001", "set", 3, policy)
            self.assertEqual(store.refund("10001", 2, policy).quota, 5)

            store.adjust("bad", "set", 0, policy)
            self.assertEqual(store.refund("bad", 2, policy).quota, 2)

            store.adjust("dis", "set", 1, policy)
            self.assertEqual(
                store.refund("dis", 2, QuotaConfig(enabled=False)).quota, 3,
            )

            self.assertEqual(store.refund("10001", 0, policy).quota, 5)

            today = ["2026-07-22"]
            cross = QuotaStore(Path(tmp) / "跨日", lambda: today[0])
            policy2 = QuotaConfig(enabled=True, daily_refresh_enabled=True, daily_quota_target=2)
            cross.adjust("10005", "set", 5, policy2)
            today[0] = "2026-07-23"
            self.assertEqual(cross.refund("10005", 2, policy2).quota, 4)

    def test_checkin(self):
        """测 `QuotaStore.checkin`：每日签到发额度。

        改错会怎样：签到可重复领奖＝静默多发额度；或屏蔽状态判断顺序错，黑名单用户
        靠签到把额度加上去。

        覆盖分支：首次成功（reward 取注入的 randint）、同日第二次被拒、跨日再来、
        未启用签到、黑名单、无限白名单、randint 入参。
        """
        with tempfile.TemporaryDirectory() as tmp:
            today = ["2026-07-22"]
            policy = QuotaConfig(
                enabled=True, daily_refresh_enabled=False,
                checkin_enabled=True, checkin_quota_min=2, checkin_quota_max=4,
                blacklist_ids=frozenset({"bad"}),
                unlimited_whitelist_ids=frozenset({"vip"}),
            )
            seen = []

            def randint(low, high):
                seen.append((low, high))
                return 3

            store = QuotaStore(Path(tmp), lambda: today[0], randint=randint)
            first = store.checkin("10001", policy)
            self.assertTrue(first.success)
            self.assertEqual((first.reward, first.snapshot.quota), (3, 3))
            self.assertEqual(seen, [(2, 4)])
            self.assertFalse(store.checkin("10001", policy).success)

            today[0] = "2026-07-23"
            self.assertTrue(store.checkin("10001", policy).success)

            off = QuotaConfig(enabled=True, checkin_enabled=False)
            self.assertIn("签到额度未启用", store.checkin("10002", off).reason)
            self.assertIn("无法使用绘图功能", store.checkin("bad", policy).reason)
            self.assertIn("无限额度白名单", store.checkin("vip", policy).reason)

    def test_set_many(self):
        """测 `QuotaStore.set_many`：整表保存额度。

        改错会怎样：抹掉签到日期＝当天能二次签到白拿额度；`prune` 失效＝页面上删掉的行
        重新出现。

        覆盖分支：正常写入、保留签到日期、负数/重复/非 dict 拒绝、`prune=True` 删掉
        未提交的 ID、`prune=False` 保留。
        """
        with tempfile.TemporaryDirectory() as tmp:
            policy = QuotaConfig(
                enabled=True, checkin_enabled=True, checkin_quota_min=1, checkin_quota_max=1,
            )
            store = QuotaStore(Path(tmp), lambda: "2026-11-14")
            self.assertTrue(store.checkin("10001", policy).success)

            rows = store.set_many([{"user_id": "10001", "quota": 9}], policy)
            self.assertEqual({row["user_id"]: row["quota"] for row in rows}, {"10001": 9})
            self.assertFalse(store.checkin("10001", policy).success)

            store.set_many(
                [{"user_id": "10001", "quota": 1}, {"user_id": "10002", "quota": 2}], policy,
            )
            ids = {row["user_id"] for row in store.list_rows(policy)}
            self.assertEqual(ids, {"10001", "10002"})

            bad_payloads = [
                [{"user_id": "x", "quota": -1}],
                [{"user_id": "a", "quota": 1}, {"user_id": "a", "quota": 2}],
                ["not a dict"],
            ]
            for bad in bad_payloads:
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        store.set_many(bad, policy)

            pruned = store.set_many([{"user_id": "10002", "quota": 5}], policy, prune=True)
            self.assertEqual([row["user_id"] for row in pruned], ["10002"])


class ProviderTests(unittest.TestCase):
    def test_file_uri_with_key(self):
        """测 `_file_uri_with_key`：只在同域的文件地址上补 API key。

        改错会怎样：把 key 拼到第三方对象存储 URL 上＝把密钥泄漏给外部；或该拼不拼，
        下载 401。

        覆盖分支：同域无 query、同域带 `?alt=`、已含 key、空 key、异域、空 api_host、
        大小写不同的同域、需要 percent-encode 的 key。
        """
        from imago.providers.gemini import _file_uri_with_key

        cases = [
            (("https://api.example.invalid/v1beta/files/abc", "k1", "api.example.invalid"),
             "https://api.example.invalid/v1beta/files/abc?key=k1"),
            (("https://api.example.invalid/f?alt=media", "k1", "api.example.invalid"),
             "https://api.example.invalid/f?alt=media&key=k1"),
            (("https://api.example.invalid/f?key=old", "k1", "api.example.invalid"),
             "https://api.example.invalid/f?key=old"),
            (("https://api.example.invalid/f", "", "api.example.invalid"),
             "https://api.example.invalid/f"),
            (("https://cdn.other.invalid/a.jpg", "k1", "api.example.invalid"),
             "https://cdn.other.invalid/a.jpg"),
            (("https://api.example.invalid/f", "k1", ""), "https://api.example.invalid/f"),
            (("https://API.example.invalid/f", "k1", "api.example.invalid"),
             "https://API.example.invalid/f?key=k1"),
            (("https://api.example.invalid/f", "a/b", "api.example.invalid"),
             "https://api.example.invalid/f?key=a%2Fb"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(_file_uri_with_key(*args), expected)


class SafeCreationErrorTests(unittest.TestCase):
    def test_safe_creation_error_message(self):
        """测 `safe_creation_error_message`：把异常转成可以给用户看的文案。

        改错会怎样：白名单放宽会把内部细节直达用户；收得太紧会把合法错误吞成一句
        通用的「任务参数无效」，用户照着改都没法改。

        覆盖分支：白名单原文、前缀白名单、拼接变体拒绝、HTTP 状态码三位数规则、
        未知异常通用化、含密钥的异常脱敏。
        """
        for text in (
            "参考图过大", "远程响应不是图片", "不允许访问私网或本地地址", "图片格式或大小不符合要求",
        ):
            with self.subTest(whitelist=text):
                self.assertEqual(safe_creation_error_message(ValueError(text)), text)

        for prefixed in ("绘图额度不足：需要 3，当前剩余 1。", "不允许的附加参数: n", "本地没有找到角色：演示角色甲"):
            with self.subTest(prefixed=prefixed):
                self.assertEqual(safe_creation_error_message(ValueError(prefixed)), prefixed)

        self.assertEqual(
            safe_creation_error_message(ValueError("参考图过大 extra junk")), "任务参数无效",
        )
        self.assertEqual(safe_creation_error_message(ValueError("参考图 HTTP 502")), "参考图 HTTP 502")
        for bad_status in ("参考图 HTTP 5020", "参考图 HTTP abc"):
            with self.subTest(bad_status=bad_status):
                self.assertEqual(safe_creation_error_message(ValueError(bad_status)), "任务参数无效")

        self.assertEqual(safe_creation_error_message(RuntimeError("boom")), "插件暂时无法创建任务")
        secret = safe_creation_error_message(RuntimeError("api_key=sk-verysecret"))
        self.assertNotIn("sk-verysecret", secret)


class ProviderErrorDetailTests(unittest.IsolatedAsyncioTestCase):
    class _FakeResponse:
        def __init__(self, status=200, payload=None, text=None):
            self.status = status
            self._payload = payload
            self._text = text

        async def json(self, content_type=None):
            if self._payload is None:
                raise ValueError("响应体不是 JSON")
            return self._payload

        async def text(self):
            return self._text or ""

    async def test_response_json(self):
        """测 `ProviderAdapter.response_json`：解析上游响应，把错误信息带进异常。

        改错会怎样：嵌套 error 不解析＝用户只看到 HTTP 400，排障信息全丢；错误串
        不脱敏＝上游 key 进日志。

        覆盖分支：400 + 嵌套 error（message/type/code）、400 + 非 JSON 文本、
        400 + 空体、200 + 合法 JSON。
        """
        nested = {
            "error": {
                "message": "图片尺寸超限",
                "type": "invalid_request_error",
                "code": "invalid_request",
            }
        }
        with self.assertRaises(ProviderError) as ctx:
            await ProviderAdapter.response_json(self._FakeResponse(status=400, payload=nested))
        message = str(ctx.exception)
        self.assertIn("图片尺寸超限", message)
        self.assertIn("code=invalid_request", message)
        self.assertIn("type=invalid_request_error", message)

        with self.assertRaises(ProviderError) as ctx:
            await ProviderAdapter.response_json(
                self._FakeResponse(status=400, payload=None, text="plain body")
            )
        self.assertIn("400", str(ctx.exception))

        with self.assertRaises(ProviderError) as ctx:
            await ProviderAdapter.response_json(
                self._FakeResponse(status=400, payload=None, text="")
            )
        self.assertIn("400", str(ctx.exception))

        ok = await ProviderAdapter.response_json(self._FakeResponse(payload={"data": [1]}))
        self.assertEqual(ok, {"data": [1]})


class DuplicateRequestTests(unittest.TestCase):
    def test_is_duplicate_request(self):
        """测 `is_duplicate_request`：判断这条消息是否与已有任务重复。

        改错会怎样：判重失效＝同一条消息重复建任务、重复扣额度；判得过重＝用户重复
        发同样的画面被误拦。

        覆盖分支：同一触发消息 ID（措辞不同也重复）、新消息 ID、缺 ID 退化到内容+窗口、
        窗口边界、在途任务超窗仍算重复、双方有 ID 时只比 ID、空记录。
        """
        records = [{"dedupe_key": "A", "trigger_message_id": "m1", "created_at": 100.0}]
        cases = [
            ("同消息不同措辞", records, dict(dedupe_key="B", trigger_message_id="m1", now=101.0), True),
            ("新消息", records, dict(dedupe_key="A", trigger_message_id="m2", now=101.0), False),
            ("缺 ID 同内容", records, dict(dedupe_key="A", trigger_message_id="", now=101.0), True),
            ("缺 ID 不同内容", records, dict(dedupe_key="B", trigger_message_id="", now=101.0), False),
            ("缺 ID 超窗", records,
             dict(
                 dedupe_key="A", trigger_message_id="",
                 now=100.0 + DEDUPE_WINDOW_SECONDS + 1,
             ), False),
        ]
        for label, recs, kwargs, expected in cases:
            with self.subTest(label):
                self.assertEqual(is_duplicate_request(recs, **kwargs), expected)

        in_flight = [{
            "dedupe_key": "A", "trigger_message_id": "", "created_at": 100.0, "pending": True,
        }]
        beyond = 100.0 + DEDUPE_WINDOW_SECONDS + 1
        self.assertTrue(
            is_duplicate_request(in_flight, dedupe_key="A", trigger_message_id="", now=beyond)
        )
        self.assertFalse(
            is_duplicate_request(
                [{**in_flight[0], "pending": False}],
                dedupe_key="A", trigger_message_id="", now=beyond,
            )
        )
        self.assertFalse(
            is_duplicate_request(
                [{**in_flight[0], "trigger_message_id": "m1"}],
                dedupe_key="A", trigger_message_id="m2", now=100.0,
            )
        )
        self.assertFalse(is_duplicate_request(None, dedupe_key="A", trigger_message_id="", now=1.0))
        self.assertFalse(is_duplicate_request([], dedupe_key="A", trigger_message_id="", now=1.0))


if __name__ == "__main__":
    unittest.main()
