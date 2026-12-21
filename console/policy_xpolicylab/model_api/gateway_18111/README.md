# RoboDojo 的 18111 号 Highway 网关

33 上的 `robodojo-gateway-18111.service` 以 skylar 身份运行，只监听 `127.0.0.1:18111`。本机 `POST /v1/chat/completions` 直连 `https://api.highwayapi.ai/openai/v1/chat/completions`。本机 `GET /v1/models` 查询同一账户的模型目录。目录中有模型 ID 仍需实际调用验证通道。

## 在 33 上配置

以 skylar 身份编辑 `/etc/robodojo-gateway-18111/highway.env`。文件仅存一行 `HIGHWAY_API_KEY=`，在等号后填入上游密钥。该文件权限为 0600，每次请求重新读取，无需重启。不要在脚本、命令参数或版本库中写密钥。

本机访问令牌保存在同目录的 `local.token`。本机调用脚本和盲测脚本自动读取。客户端传入的本机令牌只用于本地鉴权，上游只收到独立的 Highway 密钥。原有 18109 与 18110 配置不受影响。

## 在 33 上检查和调用

状态检查不产生推理请求。查询模型目录需要完成密钥配置。

```bash
curl -sS http://127.0.0.1:18111/healthz
python3 /opt/robodojo-gateway-18111/client.py --models
```

以下短请求会产生模型调用费用。默认探测请求发送 `reasoning_effort=high` 和 `max_tokens=8192`，不指定 `temperature`。

```bash
python3 /opt/robodojo-gateway-18111/client.py --probe gpt-6.2-sol
```

也可用 `--stdin` 接收 Chat Completions JSON。网关原样转发请求正文，支持图像和函数工具，不改变模型、推理强度、温度或 token 上限。

## 部署与测试

`install_33.py --install` 用于首次部署，仅创建独立服务。若检测到本次实验先前的 Novita 18111 服务，安装器核对其进程后才切换。已有 Highway 目录或服务时安装器直接退出，不覆盖用户配置。

`python test_gateway.py` 仅在本地使用随机端口和模拟上游。测试覆盖访问令牌、配置热加载、错误状态、流式响应和请求保真。

