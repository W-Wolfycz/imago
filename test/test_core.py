"""
插件核心逻辑的单元测试。

组织方式：**一个被测函数一个测试**，测试内用 `subTest` 跑多组输入；
docstring 一句话说明被测函数与改错后的静默失效，便于按函数定位。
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
        """`day_key` 忽略配置时区会让额度刷新与签到按错的日期计算。"""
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
        """`parse_extra_params` 放行保留键会覆盖 n/model/size，成本或配置被悄悄改掉。"""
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
        """`redact` 漏掉 JSON 形态的凭据会让 token 尾巴进日志。"""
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
        """`redact_debug` 漏脱敏会把上游 URL、用户 id、绝对路径写进 DEBUG 日志。"""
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
        """`ensure_child` 放行越界路径，persona 目录外的文件可被读写且不报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(ensure_child(root, root / "a").parent, root.resolve())
            self.assertEqual(ensure_child(root, root), root.resolve())
            with self.assertRaises(ValueError):
                ensure_child(root, root / ".." / "escape")

    def test_safe_component(self):
        """`safe_component` 漏掉路径分隔符或 `..` 会写出 persona 目录之外。"""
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
        """`shrink` 不压超大图会让请求体被中转截断，出图跑成景物。"""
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
        """`allocate_reference_budget` 分配失衡会让合照少一个人，出图后才发现。"""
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
        """`split_photo_target` 把描述首词误当角色名会换一个人出镜且不报错。"""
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
        """`prune_task_cache` 误删 protected 目录会让在途输出当场消失，永不清理则磁盘无限增长。"""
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
        """`update_task_manifest` 不按字段合并会让后写的项覆盖整份任务清单。"""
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
        """`task_output_file` 放行带路径的文件名，任务页可读到任务目录外的任意文件。"""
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
        """`_load_summaries` 解析失败返回空字典，下一次保存会把整份摘要覆盖成单条。"""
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
        """`set_summary` 硬截断会切在词中间且不告知用户，超长摘要静默变形。"""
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
        """`get_summary` 让 prompt 变化冲掉摘要，外观会悄悄漂移。"""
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
        """`add_reference` 漏掉去重或格式校验，同图重复堆空间或坏图进素材库。"""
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
        """`persona_dir` 只读调用顺手建目录会留下永久垃圾目录，非法字符不处理会写出目录外。"""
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
        """`migrate_legacy_dirs` 改名时覆盖已有可读目录会丢素材，旧哈希目录不动则用户找不到图。"""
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
        """`list_references` 把 marker 或子目录当参考图发出去，识图直接失败。"""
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
        """`create_local_persona` 名字带非法字符时目录名被改写，角色名与人设对不上。"""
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
        """`delete_local_persona` 只删目录不清摘要，重建同名角色会带旧摘要出图。"""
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
        """`terminal_refund_amount` 退错额度：该退的不退是吞额度，不该退的退了可刷额度。"""
        for state in TaskState:
            expected = 3 if state in (TaskState.FAILED, TaskState.CANCELLED) else 0
            with self.subTest(state=state.value):
                self.assertEqual(terminal_refund_amount(state, 3), expected)
        self.assertEqual(terminal_refund_amount(TaskState.FAILED, 0), 0)
        self.assertEqual(terminal_refund_amount(TaskState.FAILED, -3), 0)
        self.assertEqual(terminal_refund_amount(TaskState.CANCELLED, "3"), 3)

    def test_refresh(self):
        """`_refresh` 漏算某种余额状态会让额度悄悄算错，同日重复刷新会补回已消耗的额度。"""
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
        """`can_consume` 让黑名单被额度不足掩盖，用户看到的是额度不足而不是被拉黑。"""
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
        """`consume` 扣成负数、算错金额或黑名单只挡查询不挡扣费，页面都正常只有余额不对。"""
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
        """`refund` 失败不退额度是吞额度，退款被每日刷新重置会退错数。"""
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
        """`checkin` 可重复领奖会静默多发额度，黑名单判断顺序错可让黑名单用户靠签到加额度。"""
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
        """`set_many` 抹掉签到日期会让当天二次签到，整表保存误删未提交账号会让额度记录消失。"""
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

            kept = store.set_many([{"user_id": "10002", "quota": 5}], policy)
            self.assertEqual(
                {row["user_id"]: row["quota"] for row in kept},
                {"10001": 1, "10002": 5},
            )

    def test_list_rows(self):
        """`list_rows` 打开管理页会批量刷新或写入配置 ID，让活跃判断和来源失真。"""
        with tempfile.TemporaryDirectory() as tmp:
            today = ["2026-07-22"]
            policy = QuotaConfig(
                enabled=True, daily_refresh_enabled=True, daily_quota_target=5,
                blacklist_ids=frozenset({"10002"}),
                unlimited_whitelist_ids=frozenset({"10003"}),
            )
            store = QuotaStore(Path(tmp), lambda: today[0])
            store.adjust("10001", "set", 7, policy)
            today[0] = "2026-07-23"
            rows = {row["user_id"]: row for row in store.list_rows(policy)}
            self.assertEqual(set(rows), {"10001", "10002", "10003"})
            self.assertEqual(rows["10001"]["quota"], 7)
            self.assertEqual(rows["10001"]["last_refresh_date"], "2026-07-22")
            self.assertTrue(rows["10001"]["tracked"])
            self.assertTrue(rows["10002"]["blocked"])
            self.assertFalse(rows["10002"]["tracked"])
            self.assertTrue(rows["10003"]["unlimited"])
            self.assertFalse(rows["10003"]["tracked"])
            saved = json.loads((Path(tmp) / "quotas.json").read_text("utf-8"))
            self.assertEqual(set(saved["users"]), {"10001"})
            store.list_rows(policy)
            reread = json.loads((Path(tmp) / "quotas.json").read_text("utf-8"))
            self.assertEqual(reread["users"]["10001"]["quota"], 7)
            self.assertEqual(reread["users"]["10001"]["last_refresh_date"], "2026-07-22")

    def test_prune_inactive(self):
        """`prune_inactive` 阈值写宽会误删活跃账号，删掉配置 ID 或漏删超期记录都会让清理失真。"""
        with tempfile.TemporaryDirectory() as tmp:
            now = 1_000_000.0
            cutoff = int(now - 3 * 86400)
            users = {
                "10001": {"quota": 1, "last_refresh_date": "2026-07-18", "last_checkin_date": "", "updated_at": cutoff - 1},
                "10002": {"quota": 2, "last_refresh_date": "2026-07-19", "last_checkin_date": "", "updated_at": cutoff},
                "10003": {"quota": 3, "last_refresh_date": "2026-07-20", "last_checkin_date": "", "updated_at": cutoff + 1},
                "10004": {"quota": 4, "last_refresh_date": "", "last_checkin_date": "", "updated_at": 0},
            }
            (Path(tmp) / "quotas.json").write_text(json.dumps({"version": 1, "users": users}), encoding="utf-8")
            policy = QuotaConfig(
                enabled=True,
                blacklist_ids=frozenset({"20001"}),
                unlimited_whitelist_ids=frozenset({"20002"}),
            )
            store = QuotaStore(Path(tmp), lambda: "2026-07-22")
            self.assertEqual(store.prune_inactive(now=now), 2)
            saved = json.loads((Path(tmp) / "quotas.json").read_text("utf-8"))
            self.assertEqual(set(saved["users"]), {"10002", "10003"})
            rows = {row["user_id"]: row for row in store.list_rows(policy)}
            self.assertEqual(set(rows), {"10002", "10003", "20001", "20002"})
            self.assertTrue(rows["20001"]["blocked"])
            self.assertFalse(rows["20001"]["tracked"])
            self.assertTrue(rows["20002"]["unlimited"])
            self.assertFalse(rows["20002"]["tracked"])
            self.assertEqual(store.prune_inactive(now=now), 0)


class ProviderTests(unittest.TestCase):
    def test_file_uri_with_key(self):
        """`_file_uri_with_key` 把 key 拼到第三方 URL 会泄漏密钥，该拼不拼则下载 401。"""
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
        """
        `safe_creation_error_message` 白名单放宽会泄漏内部细节，收太紧会把合法错误吞成通用文案。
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
        """`response_json` 不解析嵌套 error 会丢掉排障信息，不脱敏会让上游 key 进日志。"""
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
        """`is_duplicate_request` 判重失效会重复建任务扣额度，判得过重会误拦重复画面。"""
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
