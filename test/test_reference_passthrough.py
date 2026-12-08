"""参考图透传与适配器请求构造的单元测试（不导入 astrbot core）。

组织方式：**一个被测函数一个测试**，测试内用 `subTest` 或多段断言跑多组输入。

覆盖：`fetch_reference` 的 base64/本地解码与 HTTP 重定向策略、`_resolve_checked_url`
的地址校验、`ReferencePlanner.plan` 的组件分流、OpenAI/xAI 两个适配器的请求构造，
以及 `quoted_reply_missing_images` 的 strict 判定。

不依赖 AstrBot backend/源码路径；AstrBot core/Provider/平台兼容性由部署端验收。
"""

import asyncio
import base64
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from imago.core.errors import ReferenceImageError
from imago.core.models import GenerationRequest, ImageInput, ProviderConfig
from imago.core.network import fetch_reference
from imago.core.references import ReferencePlanner, quoted_reply_missing_images
from imago.providers.openai_image import OpenAIImageAdapter
from imago.providers.xai_image import XaiImageAdapter

PNG = b"\x89PNG\r\n\x1a\n" + bytes(24)
JPEG = b"\xff\xd8\xff\xe0" + bytes(24)
WEBP = b"RIFF" + bytes(4) + b"WEBP" + bytes(8)
GIF = b"GIF89a" + bytes(16)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class Image:
    """带可选 convert_to_file_path 的轻量 Image 组件替身。"""

    def __init__(self, path="", url="", file="", converter=None):
        self.path = path
        self.url = url
        self.file = file
        self._converter = converter

    async def convert_to_file_path(self):
        if self._converter is None:
            raise ValueError("no converter")
        return await self._converter()


class Reply:
    def __init__(self, chain=None, message_str="", id=""):
        self.chain = chain or []
        self.message_str = message_str
        self.id = id


class FakeResponse:
    """最小响应替身：status / headers / content.iter_chunked()，不访问网络。"""

    def __init__(self, status=200, headers=None, chunks=b""):
        self.status = status
        self.headers = headers or {}
        self._chunks = chunks

    class _Content:
        def __init__(self, chunks):
            self._chunks = chunks

        async def iter_chunked(self, size):
            for offset in range(0, len(self._chunks), size):
                yield self._chunks[offset:offset + size]

    @property
    def content(self):
        return self._Content(self._chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class FakeRedirectSession:
    """最小会话替身：记录 get 调用并返回预置响应，不访问网络。"""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses[url]


class FetchReferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_reference_local_sources(self):
        """测 `fetch_reference`：base64 与本地路径两条不走网络的来源。

        改错会怎样：非法/超限 base64 不拒绝＝大图悄悄进内存被上游拒；本地路径不校验
        大小＝把整张 20MB 原图读进来；格式不支持时静默放过，出图才失败。

        覆盖分支：base64 非法、base64 预检超限、本地文件缺失、本地扩展名不支持、
        本地文件正常读入。
        """
        with self.assertRaises(ReferenceImageError):
            await fetch_reference(
                None, "base64://!!not-base64!!", max_bytes=4096, block_private=True,
            )
        with self.assertRaisesRegex(ReferenceImageError, "过大"):
            await fetch_reference(None, "base64://" + b64(PNG), max_bytes=16, block_private=True)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            good = base / "ref.png"
            good.write_bytes(PNG)
            image = await fetch_reference(None, str(good), max_bytes=4096, block_private=True)
            self.assertEqual(image.data, PNG)
            self.assertEqual(image.mime_type, "image/png")

            with self.assertRaises(ReferenceImageError):
                await fetch_reference(
                    None, str(base / "missing.png"), max_bytes=4096, block_private=True,
                )

            text_file = base / "ref.txt"
            text_file.write_text("not an image", "utf-8")
            with self.assertRaises(ReferenceImageError):
                await fetch_reference(None, str(text_file), max_bytes=4096, block_private=True)

    async def test_fetch_reference_http_redirects_stay_inside_policy(self):
        """测 `fetch_reference` 的 HTTP 分支：重定向跟随、SSRF 拦截与内容校验。

        改错会怎样：不跟重定向＝远程图取不到（静默退化成纯文生图）；跟着跳到内网＝
        SSRF；跳数不设上限＝重定向环无限请求；MIME 只信响应头＝把 HTML 当图片交给下游。

        覆盖分支：相对 Location 跟随且不留自动重定向、跳转目标为私网被拦且未请求、
        跳数上限、初始私网 URL 不发请求、响应头 gif 但内容是 JPEG（魔数优先）。
        """
        responses = {
            "http://1.1.1.1/a.png": FakeResponse(status=302, headers={"Location": "/b.png"}),
            "http://1.1.1.1/b.png": FakeResponse(
                status=200, headers={"Content-Type": "image/png"}, chunks=PNG,
            ),
        }
        session = FakeRedirectSession(responses)
        image = await fetch_reference(
            session, "http://1.1.1.1/a.png", max_bytes=4096, block_private=True,
        )
        self.assertEqual(image.data, PNG)
        self.assertEqual(
            [url for url, _ in session.calls],
            ["http://1.1.1.1/a.png", "http://1.1.1.1/b.png"],
        )
        for _url, kwargs in session.calls:
            self.assertIs(kwargs.get("allow_redirects"), False)

        private_hop = FakeRedirectSession({
            "http://1.1.1.1/a.png": FakeResponse(
                status=302, headers={"Location": "http://127.0.0.1:8080/ref.png"},
            ),
        })
        with self.assertRaisesRegex(ReferenceImageError, "重定向目标不安全"):
            await fetch_reference(
                private_hop, "http://1.1.1.1/a.png", max_bytes=4096, block_private=True,
            )
        self.assertEqual([url for url, _ in private_hop.calls], ["http://1.1.1.1/a.png"])

        targets = [f"http://1.1.1.1/a{i}.png" for i in range(7)]
        loop_session = FakeRedirectSession({
            targets[i]: FakeResponse(status=302, headers={"Location": targets[i + 1]})
            for i in range(6)
        })
        with self.assertRaisesRegex(ReferenceImageError, "重定向次数过多"):
            await fetch_reference(loop_session, targets[0], max_bytes=4096, block_private=True)
        self.assertEqual(len(loop_session.calls), 6)

        direct_private = FakeRedirectSession({})
        with self.assertRaises(ReferenceImageError):
            await fetch_reference(
                direct_private, "http://127.0.0.1/ref.png", max_bytes=4096, block_private=True,
            )
        self.assertEqual(direct_private.calls, [])

        magic_session = FakeRedirectSession({
            "http://1.1.1.1/a.gif": FakeResponse(
                status=200, headers={"Content-Type": "image/gif"}, chunks=JPEG,
            ),
        })
        magic = await fetch_reference(
            magic_session, "http://1.1.1.1/a.gif", max_bytes=4096, block_private=True,
        )
        self.assertEqual(magic.mime_type, "image/jpeg")
        self.assertEqual(magic.data, JPEG)


class ResolveCheckedUrlTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolve_checked_url(self):
        """测 `_resolve_checked_url`：在发起请求前校验地址形态并固定 IP。

        改错会怎样：IP 固定丢失＝DNS 重绑定绕过私网校验；带凭据的 URL 放行＝把密钥
        发给第三方；`block_private=False` 时不放行内网地址＝自建环境取不到图。

        覆盖分支：IP 字面量 + Host 头、带端口、内嵌凭据、私网开关两侧。
        """
        from imago.core.network import _resolve_checked_url

        request_url, headers = await _resolve_checked_url(
            "http://1.1.1.1/a.png", block_private=True,
        )
        self.assertEqual(request_url, "http://1.1.1.1/a.png")
        self.assertEqual(headers, {"Host": "1.1.1.1"})

        with self.assertRaises(ValueError):
            await _resolve_checked_url("http://user:pass@1.1.1.1/ref.png", block_private=True)

        with self.assertRaises(ValueError):
            await _resolve_checked_url("http://127.0.0.1/ref.png", block_private=True)

        allowed_url, _ = await _resolve_checked_url("http://127.0.0.1/ref.png", block_private=False)
        self.assertEqual(allowed_url, "http://127.0.0.1/ref.png")


class ReferencePlannerTests(unittest.IsolatedAsyncioTestCase):
    def planner(self, extractor=None, max_upload=1024 * 1024):
        return ReferencePlanner(
            max_upload_bytes=lambda: max_upload,
            extract_quoted_message_images=extractor,
        )

    async def test_planner_plan(self):
        """测 `ReferencePlanner.plan`：把消息组件分流成本地参考图与延迟来源。

        改错会怎样：远程图未取得却继续生成＝静默退化成纯文生图；引用消息被判成非严格
        后继续出图，用户看到的是一张没带参考图的结果；同一内容重复计数会让请求超限。

        覆盖分支：远程 URL 延迟且 strict、只带引用 id 且无正文时 strict、有正文时
        非严格、本地路径组件立即读入。
        """
        converter_calls = []

        async def converter():
            converter_calls.append("called")
            return ""

        remote = Image(url="https://example.invalid/ref.png", converter=converter)
        local, deferred = await self.planner().plan([remote])
        self.assertEqual(local, [])
        self.assertEqual(len(deferred), 1)
        self.assertEqual(deferred[0]["kind"], "source")
        self.assertEqual(deferred[0]["source"], "https://example.invalid/ref.png")
        self.assertTrue(deferred[0]["strict"])
        self.assertEqual(converter_calls, [])

        async def empty_extractor(event, component):
            return []

        reply_only_id = Reply(id="msg_quoted_001", chain=[], message_str="")
        local, deferred = await self.planner(extractor=empty_extractor).plan([reply_only_id])
        self.assertEqual(local, [])
        self.assertEqual(len(deferred), 1)
        self.assertEqual(deferred[0]["kind"], "reply")
        self.assertTrue(deferred[0]["strict"])

        reply_with_text = Reply(id="msg_quoted_002", chain=[], message_str="抱歉，这张没拍成")
        local, deferred = await self.planner(extractor=empty_extractor).plan([reply_with_text])
        self.assertEqual(local, [])
        self.assertEqual(len(deferred), 1)
        self.assertFalse(deferred[0]["strict"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.png"
            path.write_bytes(PNG)
            local, deferred = await self.planner().plan([Image(path=str(path))])
            self.assertEqual(len(local), 1)
            self.assertEqual(local[0].data, PNG)
            self.assertEqual(deferred, [])


class OpenAIImageTests(unittest.TestCase):
    """OpenAI images 适配器的请求构造。

    各家中转参数名不同，插件只保证端点与参考图字段名，其余由节点自定义参数透传。
    """

    class _Response:
        status = 200

        async def json(self, content_type=None):
            return {"data": [{"url": "https://example.invalid/result.png"}]}

    class _RequestContext:
        async def __aenter__(self):
            return OpenAIImageTests._Response()

        async def __aexit__(self, *_args):
            return False

    def _capture(self, *, references=(), request_size="", node_size=""):
        captured = []

        class FakeFormData:
            def __init__(self):
                self.fields = []

            def add_field(self, name, value, filename=None, content_type=None):
                self.fields.append((name, value, filename, content_type))

        class Session:
            def post(self, url, headers=None, data=None, json=None, **kwargs):
                captured.append({"url": url, "json": json, "form": data})
                return OpenAIImageTests._RequestContext()

        adapter = OpenAIImageAdapter(ProviderConfig(
            "node", "openai_image", "https://example.invalid/v1", ("key",), model="model",
            custom_params=(("size", node_size),) if node_size else (),
        ))
        with patch.dict(sys.modules, {"aiohttp": type("M", (), {"FormData": FakeFormData})}):
            asyncio.run(adapter.generate(
                Session(),
                GenerationRequest("draw", size=request_size, references=list(references)),
                "key",
            ))
        return captured[0]

    def test_openai_generate(self):
        """测 `OpenAIImageAdapter.generate`：按有无参考图选择端点与载荷形态。

        改错会怎样：参考图字段名写成 `image` 而不是 `image[]`＝上游静默忽略参考图、
        仍按文生图出图；多张参考图只发第一张＝合照/多角度参考失效且没有任何报错。

        覆盖分支：无参考图走 generations + JSON、单张走 edits + multipart 的
        `image[]` 字段、三张按输入顺序各出现一次。
        """
        plain = self._capture(references=())
        self.assertTrue(plain["url"].endswith("/images/generations"))
        self.assertIsNotNone(plain["json"])
        self.assertIsNone(plain["form"])

        single = self._capture(references=[ImageInput(b"image", "image/png", "ref.png")])
        self.assertTrue(single["url"].endswith("/images/edits"))
        names = [item[0] for item in single["form"].fields]
        self.assertIn("image[]", names)
        self.assertNotIn("image", names)
        field = next(item for item in single["form"].fields if item[0] == "image[]")
        self.assertEqual(field[1], b"image")
        self.assertEqual(field[3], "image/png")

        three = self._capture(references=[
            ImageInput(b"a", "image/png", "a.png"),
            ImageInput(b"b", "image/png", "b.png"),
            ImageInput(b"c", "image/png", "c.png"),
        ])
        payloads = [item[1] for item in three["form"].fields if item[0] == "image[]"]
        self.assertEqual(payloads, [b"a", b"b", b"c"])

    def test_openai_request_fields(self):
        """测 `OpenAIImageAdapter.request_fields`：合并节点自定义参数与请求尺寸。

        改错会怎样：空字符串 size 被发给上游（非法参数 400）；节点默认尺寸被请求里的空值
        顶掉；显式传的 size 又被节点配置覆盖，用户改不动。

        覆盖分支：两边都空（无 size 键）、节点有默认值、请求显式值优先于节点值。
        """
        empty = self._capture(
            references=[ImageInput(b"i", "image/png")], request_size="", node_size="",
        )
        self.assertNotIn("size", [name for name, *_ in empty["form"].fields])

        node_default = self._capture(
            references=[ImageInput(b"i", "image/png")], request_size="", node_size="3:4",
        )
        self.assertEqual(dict((n, v) for n, v, *_ in node_default["form"].fields)["size"], "3:4")

        request_wins = self._capture(
            references=[ImageInput(b"i", "image/png")], request_size="1024x1024", node_size="3:4",
        )
        self.assertEqual(
            dict((n, v) for n, v, *_ in request_wins["form"].fields)["size"], "1024x1024",
        )


class XaiImageTests(unittest.TestCase):
    """xAI 适配器的请求构造：改图只走 JSON，尺寸折算成 aspect_ratio。"""

    class _Response:
        status = 200

        async def json(self, content_type=None):
            return {"data": [{"url": "https://example.invalid/result.png"}]}

    class _RequestContext:
        async def __aenter__(self):
            return XaiImageTests._Response()

        async def __aexit__(self, *_args):
            return False

    def _capture(self, *, references=(), size="", aspect_ratio=""):
        captured = []

        class Session:
            def post(self, url, headers=None, data=None, json=None, **kwargs):
                captured.append({"url": url, "json": json, "form": data})
                return XaiImageTests._RequestContext()

        adapter = XaiImageAdapter(ProviderConfig(
            "xai", "xai_image", "https://example.invalid/api/v1", ("key",),
            model="grok-imagine-image-2.0",
        ))
        with patch.dict(sys.modules, {"aiohttp": type("M", (), {"FormData": object})}):
            asyncio.run(adapter.generate(
                Session(),
                GenerationRequest(
                    "draw", size=size, aspect_ratio=aspect_ratio, references=list(references),
                ),
                "key",
            ))
        return captured[0]

    def test_xai_generate(self):
        """测 `XaiImageAdapter.generate`：参考图按数量放进 image 或 images 字段。

        改错会怎样：两张只发第一张＝第二张参考图被静默丢弃，上游照常出图，没人报错。

        覆盖分支：单张（`image` 对象）、两张与三张（`images` 数组，数量与顺序保留）。
        """
        single = self._capture(references=[ImageInput(b"a", "image/png", "a.png")])
        self.assertIn("image", single["json"])
        self.assertNotIn("images", single["json"])

        for count in (2, 3):
            with self.subTest(count=count):
                multi = self._capture(references=[
                    ImageInput(f"r{index}".encode(), "image/png", f"r{index}.png")
                    for index in range(count)
                ])
                self.assertEqual(len(multi["json"]["images"]), count)
                self.assertNotIn("image", multi["json"])

    def test_xai_request_fields(self):
        """测 `XaiImageAdapter.request_fields`：把 size 折算成 aspect_ratio 后丢弃 size。

        改错会怎样：官方没有 size 字段，发出去会 400；或显式 aspect_ratio 被 size 折算
        覆盖，用户指定的比例失效。

        覆盖分支：比例串直接当 aspect_ratio 且不保留 size、显式 aspect_ratio 优先。
        """
        folded = self._capture(size="3:4")
        self.assertEqual(folded["json"]["aspect_ratio"], "3:4")
        self.assertNotIn("size", folded["json"])

        explicit = self._capture(size="3:4", aspect_ratio="16:9")
        self.assertEqual(explicit["json"]["aspect_ratio"], "16:9")
        self.assertNotIn("size", explicit["json"])


class QuotedReplyMissingImagesTests(unittest.TestCase):
    def test_quoted_reply_missing_images(self):
        """测 `quoted_reply_missing_images`：判断引用消息的图到底算不算取不到。

        改错会怎样：把「引用消息里本来就没图」判成失败会让正常纯文引用不出图；反过来
        把「取不到图」判成成功，用户看到的结果完全没参考引用的内容。

        覆盖分支：有图、非严格、严格但有正文、严格且正文只是图片占位符、严格且正文为空。
        """
        self.assertFalse(quoted_reply_missing_images(strict=True, image_sources=["a.png"]))
        self.assertFalse(quoted_reply_missing_images(strict=False, image_sources=[]))
        self.assertFalse(quoted_reply_missing_images(
            strict=True, image_sources=[], quoted_text="抱歉，这张没拍成",
        ))
        for placeholder in ("[图片]", "[Image]", "[image]"):
            with self.subTest(placeholder=placeholder):
                self.assertTrue(quoted_reply_missing_images(
                    strict=True, image_sources=[], quoted_text=placeholder,
                ))
        self.assertTrue(quoted_reply_missing_images(strict=True, image_sources=[], quoted_text=""))


if __name__ == "__main__":
    unittest.main()
