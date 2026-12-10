# 信息安全管理制度

所有员工入职时须签署保密协议，并完成信息安全基础培训。

## 第一章 账号与认证

### 密码策略

系统密码长度不得少于 12 位，必须包含大小写字母、数字与特殊字符，每 90 天更换一次。

### 登录示例

密码强度校验的计算示例如下：

```python
def check_password_strength(pwd: str) -> bool:
    if len(pwd) < 12:
        return False
    has_upper = any(c.isupper() for c in pwd)
    has_lower = any(c.islower() for c in pwd)
    has_digit = any(c.isdigit() for c in pwd)
    return has_upper and has_lower and has_digit
```

以上代码仅供参考，实际以统一身份认证平台（IAM）的实现为准。

## 第二章 数据分级

| 级别 | 定义 | 传输要求 |
|---|---|---|
| 公开 | 可对外发布的信息 | 无限制 |
| 内部 | 仅限员工访问 | 内网传输 |
| 机密 | 授权小组访问 | 加密传输 |

### 机密数据的处理

机密数据不得存放于个人设备，外发必须经数据安全小组审批。

## 第三章 事件响应

发现安全事件须在一小时内上报安全运营中心（SOC），重大事件启动应急响应预案。
