"""Stream four local requests and emit JSON lines. Python 3.9+, no dependencies."""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:52155/v1/"
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    return CLIENT.open(req, timeout=180)


def measure(model, prompt, limit):
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=limit, stream=True,
                stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False}, reasoning_effort="off")
    start = time.perf_counter()
    first = last = None
    usage = {}
    output = []
    with request("chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text or delta.get("reasoning_content") or delta.get("reasoning"):
                    last = time.perf_counter() - start
                    first = first or last
                    output.append(text)
        else:
            raise RuntimeError("Stream ended before [DONE]")
    if not first or not output or not "".join(output).strip():
        raise RuntimeError("Empty completion")
    count = usage["completion_tokens"]
    return dict(ttft=round(first, 4), prompt_tokens=usage["prompt_tokens"],
                completion_tokens=count, input_per_second=round(usage["prompt_tokens"]/first, 1),
                decode=round((count-1)/(last-first), 1) if count > 1 and last > first else None,
                text="".join(output))


def main():
    records = "".join(f"第{i}号：仓库{(i*17)%47}，数量{i*7}件，已核对。\n" for i in range(1, 529))
    cases = [
        ("math", "只输出计算结果的阿拉伯数字：17+26等于多少？", 48),
        ("zh", "请用中文写一篇至少五百字的科普文章，用生动具体的例子解释为什么夏天的城市比郊区热，以及城市设计如何改善这个问题。直接写正文。", 384),
        ("python", "只输出Python代码，实现带容量限制的LRU缓存类，提供get和put，使用双向链表和字典，不能用第三方库，包含类型注解及测试。", 384),
        ("lookup", records + "请查找第17、133、248号记录，依次输出每条记录中“仓库”后面的数字和“数量”后面的数字。不要输出记录序号。每行格式：仓库号,件数。", 128),
    ]
    with request("models") as response:
        model = json.load(response)["data"][0]["id"]
    for name, prompt, limit in cases:
        result = measure(model, prompt, limit)
        print(json.dumps(dict(case=name, model=model, **result), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
