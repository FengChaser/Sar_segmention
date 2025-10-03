import os
import requests

os.environ["http_proxy"] = "http://127.0.0.1:7897"
os.environ["https_proxy"] = "http://127.0.0.1:7897"

r = requests.get("https://www.baidu.com")
print(r.status_code)  # 如果是 200 说明代理成功生效
