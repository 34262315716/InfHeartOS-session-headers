import os
import threading
from collections.abc import Callable

import bpy
from requests.auth import AuthBase

from ..network import get_session


# 定义一个简单的线程类来封装请求任务
class RequestThread(threading.Thread):
    def __init__(self, url, callback_func, *args, **kwargs):
        super().__init__(daemon=True)
        self.url = url
        # callback_func是一个函数，它将在主线程被调用，并接收(结果， 错误)两个参数
        self.callback = callback_func
        self.args = args
        self.kwargs = kwargs

        self.response = None
        self.result = None
        self.error = None
        self.timeout = kwargs.get("timeout", 15)

    def run(self):
        """线程运行的核心方法(在子线程中执行)"""
        try:
            self.request()
            # TODO 多开bug
            # def r(): # 修了这个bug会有另一个bug出现
            # bpy.app.timers.register(r, first_interval=round(random.uniform(1.0, 10.0), 2))  # 需要随机延迟，不然会导致多开的时候闪退
        except Exception as e:
            self.error = e
        finally:
            # 请求完成后，安排回调函数到主线程
            try:
                bpy.app.timers.register(
                    lambda: self.callback(
                        self.result,
                        self.error,
                        *self.args,
                        **self.kwargs,
                    )
                )
            except RuntimeError:
                # Blender may already be shutting down or unregistering timers.
                # In that state there is no valid main-thread callback target.
                pass

    def request(self):
        ...


class GetRequestThread(RequestThread):
    """用法

    VERSION_URL = f"https://api-addon.acggit.com/v1/sys/version"
    def on_request_finished(result, error):
        if error:
            print(f"[线程请求失败] {type(error).__name__}: {error}")
            # 可以在这里更新UI，显示错误信息(因为已在主线程)
            # 例如：bpy.context.scene.request_status = "Failed"
        else:
            print(f"[线程请求成功] 获取到 {len(result)} 字符的数据")
            print(f"数据预览: {result[:200]}")
    RequestThread(VERSION_URL, on_request_finished).start()
    """

    def __init__(self, url, callback_func, *args, **kwargs):
        super().__init__(url, callback_func, *args, **kwargs)
        self.daemon = True

    def request(self):
        with get_session() as session:
            response = session.get(self.url, timeout=self.timeout)
            response.raise_for_status()  # 检查HTTP错误
            self.response = response
            self.result = response.text


class PostRequestThread(RequestThread):
    """用法

    VERSION_URL = f"https://api-addon.acggit.com/v1/sys/version"
    def on_request_finished(result, error):
        if error:
            print(f"[线程请求失败] {type(error).__name__}: {error}")
            # 可以在这里更新UI，显示错误信息(因为已在主线程)
            # 例如：bpy.context.scene.request_status = "Failed"
        else:
            print(f"[线程请求成功] 获取到 {len(result)} 字符的数据")
            print(f"数据预览: {result[:200]}")
    RequestThread(VERSION_URL, on_request_finished).start()
    """

    def __init__(self, url, callback_func, headers, payload, *args, auth: AuthBase | None = None, **kwargs):
        super().__init__(url, callback_func, *args, **kwargs)
        self.daemon = True
        self.headers = headers
        self.payload = payload
        # Send-time signer (``requests`` ``auth=``) of the credential whose headers were passed.
        self.auth = auth

    def request(self):
        with get_session() as session:
            response = session.post(
                self.url,
                headers=self.headers,
                json=self.payload,
                timeout=self.timeout,
                auth=self.auth,
            )
            response.raise_for_status()  # 检查HTTP错误
            self.response = response
            self.result = response.text


class DownloadCancelled(Exception):
    pass


class DownloadZipRequestThread(RequestThread):
    """``on_progress(done, total)`` runs on the worker thread; ``total`` is 0 without Content-Length."""

    def __init__(self, url, download_path, callback_func, *args,
                 on_progress: Callable[[int, int], None] | None = None,
                 cancel_event: threading.Event | None = None, **kwargs):
        super().__init__(url, callback_func, *args, **kwargs)
        self.download_path = download_path
        self.on_progress = on_progress
        self.cancel_event = cancel_event

    def request(self):
        with get_session() as session:
            response = session.get(self.url, stream=True, timeout=30)
            response.raise_for_status()
            try:
                total = max(0, int(response.headers.get("Content-Length") or 0))
            except ValueError:
                total = 0
            os.makedirs(os.path.dirname(self.download_path), exist_ok=True)

            done = 0
            with open(self.download_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=65536):
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        raise DownloadCancelled()
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if self.on_progress is not None:
                            self.on_progress(done, total)
        self.result = self.download_path
