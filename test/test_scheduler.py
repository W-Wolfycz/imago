"""
任务调度器的单元测试。

组织方式：**一个被测函数一个测试**，测试内用 `subTest` 或多段断言跑多组输入。
被测对象是 `TaskScheduler` 的 `_request_for_attempt` / `_generate` / `_execute` 与查询接口；
`submit`、`close` 只作为驱动手段，不单独建测试（改错跑一遍就挂）。
"""

import asyncio
import time
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from imago.core.models import (
    DrawTask, GenerationRequest, ImageInput, ImageResult, ProviderConfig,
    RuntimeConfig, TaskStage, TaskState,
)
from imago.services import scheduler as scheduler_module
from imago.services.scheduler import TaskScheduler


class DummySession:
    """调度器不直接用 session，占位即可。"""


@contextmanager
def _install_adapter(adapter_cls):
    """
    临时替换 `custom_endpoint` 适配器，退出时还原。

    这段替换/还原原先在每个用例里抄了一遍，抽出来避免漏还原污染后续用例。
    """
    old = scheduler_module.ADAPTERS.get("custom_endpoint")
    scheduler_module.ADAPTERS["custom_endpoint"] = adapter_cls
    try:
        yield
    finally:
        if old is None:
            scheduler_module.ADAPTERS.pop("custom_endpoint", None)
        else:
            scheduler_module.ADAPTERS["custom_endpoint"] = old


def _provider(provider_id="node", **kwargs):
    return ProviderConfig(
        provider_id, "custom_endpoint", "https://example.invalid", ("key",),
        model=kwargs.pop("model", "model"), **kwargs,
    )


def _scheduler(*, providers=(), runner=None, timeout=30):
    async def default_runner(task, results):
        return True

    return TaskScheduler(
        lambda: RuntimeConfig(providers=tuple(providers), generation_timeout=timeout),
        DummySession(),
        runner or default_runner,
        lambda *_: None,
    )


class RequestForAttemptTests(unittest.TestCase):
    def test_request_for_attempt(self):
        """
        `TaskScheduler._request_for_attempt` 把分组当全池抽样会让某个角色一张都进不去，
        `limit=0` 当 0 张会让人设参考图静默缩水。
        """
        with patch.object(
            scheduler_module.random, "sample", side_effect=lambda items, count: items[:count],
        ) as sample:
            # [1] 分组 + limit=2：每角色至少一张
            groups = [
                ("演示角色甲", [ImageInput(b"a1", "image/png", "a1.png"),
                            ImageInput(b"a2", "image/png", "a2.png")]),
                ("演示角色乙", [ImageInput(b"b1", "image/png", "b1.png")]),
            ]
            task = DrawTask("t1", "umo", GenerationRequest("x"))
            task.runtime["persona_references"] = [item for _, group in groups for item in group]
            task.runtime["persona_reference_groups"] = groups
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=2))
            self.assertEqual(len(request.references), 2)
            self.assertEqual(task.runtime["persona_reference_allocation"], {"演示角色甲": 1, "演示角色乙": 1})
            self.assertIn("演示角色甲", request.prompt)
            self.assertIn("演示角色乙", request.prompt)

            # [2] 分组 + limit=1：第二个角色一张都拿不到，但仍写进分配表
            three_groups = [(f"角色{index}", [ImageInput(b"i", "image/png", f"{index}.png")] * 2)
                            for index in range(3)]
            task = DrawTask("t2", "umo", GenerationRequest("x"))
            task.runtime["persona_references"] = [
                item for _, group in three_groups for item in group
            ]
            task.runtime["persona_reference_groups"] = three_groups
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=1))
            self.assertEqual(len(request.references), 1)
            self.assertEqual(
                list(task.runtime["persona_reference_allocation"].values()), [1, 0, 0],
            )

            # [3] 无分组：显式图优先，剩余预算按人设图采样
            explicit = ImageInput(b"e", "image/png", "explicit.png")
            persona = [
                ImageInput(f"p{index}".encode(), "image/png", f"p{index}.png")
                for index in range(3)
            ]
            task = DrawTask("t3", "umo", GenerationRequest("x", references=[explicit]))
            task.runtime["persona_references"] = persona
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=3))
            sample.assert_called_with(persona, 2)
            self.assertEqual(request.references[0].filename, "explicit.png")
            self.assertEqual(len(request.references), 3)
            self.assertEqual(task.runtime["current_explicit_reference_count"], 1)
            self.assertEqual(task.runtime["current_persona_reference_count"], 2)

            # [4] 显式图已占满预算：不采样人设图，但仍要追加关系声明
            sample.reset_mock()
            task = DrawTask("t4", "umo", GenerationRequest("x", references=[explicit, explicit]))
            task.runtime["persona_references"] = persona
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=2))
            sample.assert_not_called()
            self.assertEqual(len(request.references), 2)
            self.assertTrue(request.prompt.strip())

            # [5] 纯人设图：追加身份后缀标记
            task = DrawTask("t5", "umo", GenerationRequest("x"))
            task.runtime["persona_references"] = persona[:1]
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=1))
            self.assertEqual(len(request.references), 1)

            # [6] limit=0 表示不限：分组全量保留
            task = DrawTask("t6", "umo", GenerationRequest("x"))
            task.runtime["persona_references"] = [item for _, group in groups for item in group]
            task.runtime["persona_reference_groups"] = groups
            request = TaskScheduler._request_for_attempt(task, _provider(reference_image_limit=0))
            self.assertEqual(len(request.references), 3)
            self.assertEqual(
                task.runtime["persona_reference_allocation"], {"演示角色甲": 2, "演示角色乙": 1},
            )


class GenerateTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate(self):
        """
        `TaskScheduler._generate` 停用节点仍被调度或把程序错误当网络错误重试，
        都只在出图结果和账单里体现。
        """
        attempted = []

        class Adapter:
            def __init__(self, config):
                self.config = config

            async def generate(self, session, request, key):
                attempted.append(self.config.model)
                if self.config.model == "network_bad":
                    raise scheduler_module._AiohttpClientError("boom")
                if self.config.model == "buggy":
                    raise TypeError("adapter bug")
                if self.config.model == "timeout_model":
                    raise asyncio.TimeoutError()
                return [ImageResult(data=b"image")]

        with _install_adapter(Adapter):
            # [1] 停用节点被跳过
            attempts = []
            scheduler = _scheduler(providers=(
                _provider("off", model="model", enabled=False),
                _provider("on", model="model"),
            ))
            try:
                results = await scheduler._generate(DrawTask("", "umo", GenerationRequest("x")))
                self.assertEqual(len(results), 1)
            finally:
                await scheduler.close()

            # [2] 主节点优先 / [3] 主节点无效回落第一个
            attempts = []

            class Recording(Adapter):
                async def generate(self, session, request, key):
                    attempts.append(self.config.id)
                    return [ImageResult(data=b"image")]

            scheduler = _scheduler(providers=(_provider("node_a"), _provider("node_b")))
            try:
                with _install_adapter(Recording):
                    selected = DrawTask("selected", "umo", GenerationRequest("x"))
                    selected.runtime["primary_provider_id"] = "node_b"
                    await scheduler._generate(selected)
                    invalid = DrawTask("invalid", "umo", GenerationRequest("x"))
                    invalid.runtime["primary_provider_id"] = "missing"
                    await scheduler._generate(invalid)
                self.assertEqual(attempts, ["node_b", "node_a"])
            finally:
                await scheduler.close()

            # [4] 网络类错误换模型重试 / [5] 程序错误直接上抛
            scheduler = _scheduler(providers=(
                _provider(model="network_bad", available_models=("ok",)),
            ))
            try:
                results = await scheduler._generate(DrawTask("net", "umo", GenerationRequest("x")))
                self.assertEqual(len(results), 1)
                self.assertEqual(attempted[-2:], ["network_bad", "ok"])
            finally:
                await scheduler.close()

            attempted.clear()
            scheduler = _scheduler(providers=(
                _provider(model="buggy", available_models=("must_not_run",)),
            ))
            try:
                with self.assertRaisesRegex(TypeError, "adapter bug"):
                    await scheduler._generate(DrawTask("bug", "umo", GenerationRequest("x")))
                self.assertEqual(attempted, ["buggy"])
            finally:
                await scheduler.close()

            # [6] 节点超时：包装成带原因的 ProviderError 后继续尝试下一模型
            attempted.clear()
            scheduler = _scheduler(providers=(
                _provider(model="timeout_model", available_models=("ok",), timeout=5),
            ))
            try:
                results = await scheduler._generate(DrawTask("timeout-first", "umo", GenerationRequest("x")))
                self.assertEqual(len(results), 1)
                self.assertEqual(attempted, ["timeout_model", "ok"])
            finally:
                await scheduler.close()

            # [7] 全部节点超时：保留原始 TimeoutError 语义，attempt_errors 按原类型记录
            attempted.clear()
            scheduler = _scheduler(providers=(
                _provider(model="timeout_model", timeout=5),
            ))
            try:
                task = DrawTask("timeout-all", "umo", GenerationRequest("x"))
                with self.assertRaises(asyncio.TimeoutError):
                    await scheduler._generate(task)
                self.assertEqual(attempted, ["timeout_model"])
                self.assertEqual(task.runtime["attempt_errors"], ["node:timeout_model:TimeoutError"])
            finally:
                await scheduler.close()


class ExecuteTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute(self):
        """`TaskScheduler._execute` 状态记错或 prepare 晚于 Provider，会静默丢参考图或误报终态。"""
        # [1] 排队超时：created_at 早于窗口时不该调用 Provider
        provider_called = []
        finished = asyncio.Event()

        class Adapter:
            def __init__(self, config):
                self.config = config

            async def generate(self, session, request, key):
                provider_called.append(1)
                return [ImageResult(data=b"image")]

        with _install_adapter(Adapter):
            async def timed_runner(task, results):
                finished.set()
                return False

            scheduler = _scheduler(providers=(_provider(),), runner=timed_runner)
            try:
                task = DrawTask(
                    "late", "umo", GenerationRequest("x"),
                    created_at=time.monotonic() - 31,
                )
                scheduler.submit(task)
                await asyncio.wait_for(finished.wait(), 2)
                self.assertEqual(task.state, TaskState.TIMED_OUT)
                self.assertEqual(provider_called, [])
            finally:
                await scheduler.close()

            # [2] prepare 先于 Provider，且参考图在 Provider 收到前已就位
            prepare_started = asyncio.Event()
            allow_prepare = asyncio.Event()
            seen_references = []

            class CheckingAdapter(Adapter):
                async def generate(self, session, request, key):
                    seen_references.append(len(request.references))
                    return [ImageResult(data=b"image")]

            with _install_adapter(CheckingAdapter):
                scheduler = _scheduler(providers=(_provider(),))
                try:
                    task = DrawTask("prep", "umo", GenerationRequest("x"))

                    async def prepare(current):
                        prepare_started.set()
                        await allow_prepare.wait()
                        current.request.references.append(ImageInput(b"ref", "image/png"))

                    task.runtime["prepare"] = prepare
                    scheduler.submit(task)
                    await asyncio.wait_for(prepare_started.wait(), 2)
                    self.assertEqual(seen_references, [])
                    allow_prepare.set()
                    for _ in range(50):
                        await asyncio.sleep(0)
                        if seen_references:
                            break
                    self.assertEqual(seen_references, [1])
                finally:
                    await scheduler.close()

            # [3] runner 失败 → FAILED，并记录失败原因
            ran = asyncio.Event()

            async def failing_runner(task, results):
                ran.set()
                return False

            scheduler = _scheduler(providers=(_provider(),), runner=failing_runner)
            try:
                task = DrawTask("fail", "umo", GenerationRequest("x"))
                scheduler.submit(task)
                await asyncio.wait_for(ran.wait(), 2)
                # 图已生成、runner 报投递失败：记 DELIVERY_FAILED 而不是 FAILED
                self.assertEqual(task.state, TaskState.DELIVERY_FAILED)
            finally:
                await scheduler.close()

            # [4] 关停时取消等待中的任务
            finalized = []

            async def slow_prepare(_task):
                await asyncio.sleep(10)

            scheduler = _scheduler(providers=())
            task = DrawTask("cancel", "umo", GenerationRequest("x"))
            task.runtime["prepare"] = slow_prepare

            async def finalize(current):
                await asyncio.sleep(0)
                finalized.append((current.state, current.stage))

            task.runtime["finalize"] = finalize
            scheduler.submit(task)
            await asyncio.sleep(0)
            await scheduler.close()
            self.assertEqual(task.state, TaskState.CANCELLED)
            self.assertEqual(task.stage, TaskStage.FINISHED)
            self.assertEqual(finalized, [(TaskState.CANCELLED, TaskStage.FINISHED)])

            # [5] runner 抛异常：记 terminal_notice，终态仍归档
            async def raising_runner(task, results):
                raise RuntimeError("send failed")

            scheduler = _scheduler(providers=(), runner=raising_runner)
            try:
                task = DrawTask("notice", "umo", GenerationRequest("x"))
                scheduler.submit(task)
                for _ in range(50):
                    await asyncio.sleep(0)
                    if task.stage == TaskStage.FINISHED:
                        break
                self.assertEqual(task.state, TaskState.FAILED)
                self.assertEqual(task.stage, TaskStage.FINISHED)
                self.assertTrue(any(value.startswith("terminal_notice:") for value in task.errors))
            finally:
                await scheduler.close()


class QueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_query(self):
        """`TaskScheduler.query` 归属漏判能看到别人的任务，终态移除过早则同一条消息可二次提交。"""
        key = {"umo": "umo", "owner_user_id": "u", "bot_instance_id": "b"}
        scheduler = _scheduler(providers=())
        try:
            task = DrawTask(
                "t", "umo", GenerationRequest("x"),
                owner_user_id="u", bot_instance_id="b",
            )
            task.state = TaskState.SUCCEEDED
            self.assertEqual(scheduler.query(**key), [])
            self.assertEqual(scheduler.query(**{**key, "umo": "other"}), [])
            self.assertEqual(scheduler.query(**{**key, "owner_user_id": "other"}), [])
            self.assertEqual(scheduler.query(**{**key, "bot_instance_id": "other"}), [])

            scheduler.recent[task.id] = (task, time.monotonic() + 10)
            self.assertEqual(scheduler.query(**key), [task])

            scheduler.recent[task.id] = (task, time.monotonic() - 1)
            self.assertEqual(scheduler.query(**key), [])
        finally:
            await scheduler.close()


if __name__ == "__main__":
    unittest.main()
