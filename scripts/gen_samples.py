"""Generate the data/samples corpus (Task 6 fixtures) — deterministic content.

Idempotent: same bytes on every run, so content_hash-based ingest dedupe sees
the same samples as "already ingested" on re-runs.

Corpus (13 files):
    md   x4  multi-level headings; one carries a pipe table, one a code fence
    html x3  DOM with headings/paragraphs, one carries an HTML table
    txt  x2  plain paragraphs (no headings)
    pdf  x3  real ruled tables (reportlab, STSong-Light CID font, 2 pages)
    bin  x1  unknown extension for the fail-closed rejection test

The PDF writer (write_table_pdf) is importable: tests/test_ingest.py reuses it
to build a fresh unique-content PDF so the docling path is exercised even when
the sample PDFs were already ingested by a previous run.

Usage: python scripts/gen_samples.py [--force]   (writes into data/samples)
"""

from __future__ import annotations

import argparse
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def write_table_pdf(path: Path, marker: str, title: str = "费用报销制度") -> None:
    """A small digital PDF (2 pages) whose centerpiece is a REAL ruled table.

    UnicodeCIDFont('STSong-Light') ships with reportlab — no font file needed —
    and embeds a ToUnicode CMap, so docling extracts real Chinese text.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="STSong-Light")
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="STSong-Light")
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="STSong-Light")

    table = Table(
        [
            ["报销项目", "限额", "审批要求", "发票要求"],
            ["差旅住宿费", "每晚 600 元", "部门总监审批", "增值税发票"],
            ["市内交通费", "每日 150 元", "部门经理审批", "行程单与发票"],
            [f"会议餐费（{marker}）", "每人每餐 100 元", "部门经理审批", "发票与参会名单"],
            ["培训费", "每人每年 8000 元", "人力资源部审批", "发票与培训通知"],
        ],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDDDDD")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]
        )
    )

    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    doc.build(
        [
            Paragraph(title, h1),
            Paragraph(
                "本制度适用于全体正式员工。各项费用须在发生后 30 日内提交报销申请，"
                "跨季度报销不予受理。",
                body,
            ),
            Spacer(1, 12),
            Paragraph("第一章 报销标准", h2),
            Paragraph("各类费用限额与审批要求如下表所示，超出限额部分需提前申请特批。", body),
            table,
            Paragraph(
                "以上标准自 2026 年 1 月 1 日起执行，此前版本同时废止。"
                "如遇政策调整，以财务部最新公告为准。",
                body,
            ),
            PageBreak(),
            Paragraph("第二章 报销流程", h2),
            Paragraph(
                "第一步：员工在 OA 系统填写报销单并上传发票影像；"
                "第二步：直属上级在线审批；第三步：财务部复核并打款。",
                body,
            ),
            Paragraph("第三章 常见问题", h2),
            Paragraph(
                "发票抬头必须为公司全称；电子发票需提交 OFD 或 PDF 原件；"
                "丢失发票的需提供销售方盖章的存根联复印件并由部门总监签字确认。",
                body,
            ),
        ]
    )


def _md_files() -> dict[str, str]:
    leave = """# 员工手册

本手册适用于公司全体正式员工，自 2026 年 1 月 1 日起施行。

## 第三章 休假制度

公司实行标准工时制度，员工享有法定节假日、年假、病假、婚假与产假等假期。

### 年假规定

年假天数按司龄递增：工作满一年不满十年的，年假 5 天；满十年的，年假 10 天。
年假需提前三个工作日在 OA 系统提交申请，经直属上级审批后生效。

### 病假规定

病假需提供二级以上医院出具的诊断证明，连续病假超过三日的需人力资源部备案。

### 各类假期标准

| 假期类型 | 天数 | 证明材料 | 审批人 |
|---|---|---|---|
| 年假 | 5-15 天 | 无 | 直属上级 |
| 病假 | 按医嘱 | 诊断证明 | 直属上级 |
| 婚假 | 10 天 | 结婚证 | 人力资源部 |
| 产假 | 158 天 | 出生证明 | 人力资源部 |

## 第四章 考勤管理

迟到以月度累计计算，单月累计三次以上的按绩效制度处理。

### 补卡规则

因公外出未打卡的，可在两个工作日内提交补卡申请，每月补卡不超过两次。

## 第五章 附则

本手册由人力资源部负责解释，修订后将在内网公告栏公示十个工作日。
"""
    security = """# 信息安全管理制度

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
"""
    runbook = """# 运维值班手册

本手册面向基础设施组值班工程师，覆盖日常巡检与故障响应。

## 第一章 日常巡检

### 巡检项

每班次需完成以下巡检项并在值班群打卡确认：

1. 核心服务健康检查接口全部返回 200；
2. 数据库主从延迟小于 5 秒；
3. 对象存储容量水位低于 80%。

### 巡检时间

早班 09:00、晚班 21:00 各执行一次，节假日由轮值表指定负责人。

## 第二章 故障分级

| 级别 | 定义 | 响应时限 |
|---|---|---|
| P0 | 核心链路不可用 | 5 分钟内响应 |
| P1 | 部分功能受损 | 15 分钟内响应 |
| P2 | 体验类问题 | 1 小时内响应 |

### 升级路径

P0 故障 30 分钟内未恢复的，升级至值班经理并同步技术负责人。

## 第三章 变更管理

生产变更须在变更平台申请，重大变更需两人复核并在低峰期执行。
"""
    faq = """# 产品常见问题（FAQ）

本页汇总客户支持高频问题，按主题分类维护。

## 账号相关

### 如何重置登录密码？

在登录页点击「忘记密码」，系统向注册邮箱发送重置链接，点击后即可设置新密码。

### 如何更换绑定手机号？

进入「账号安全 - 手机绑定」页面，通过原手机号验证码或人工审核完成更换。

## 计费相关

### 支持哪些付款方式？

支持对公转账、支付宝与微信支付；月结客户需签署结算协议后开通对公账户扣款。

### 如何申请发票？

在控制台「费用中心 - 发票管理」提交开票申请，电子发票一个工作日内开具。

## 数据相关

### 数据保留多久？

默认保留 180 天，企业版可配置为 1 至 3 年，到期数据自动归档至对象存储。
"""
    return {
        "employee-handbook-leave.md": leave,
        "it-security-policy.md": security,
        "ops-runbook.md": runbook,
        "product-faq.md": faq,
    }


def _html_files() -> dict[str, str]:
    notice = """<!DOCTYPE html>
<html lang="zh">
<head><meta charset="utf-8"><title>行政通知：办公区搬迁</title></head>
<body>
  <h1>行政通知：办公区搬迁安排</h1>
  <p>为配合新办公楼启用，研发中心将于 2026 年 3 月整体搬迁至科技园 B 座。</p>
  <h2>搬迁时间安排</h2>
  <p>搬迁当日全员居家办公一天，网络与 VPN 保持可用，工位分配见行政系统。</p>
  <h2>注意事项</h2>
  <p>个人物品请于搬迁前一日完成打包并贴好标签，贵重物品自行保管。</p>
</body>
</html>
"""
    remote = """<!DOCTYPE html>
<html lang="zh">
<head><meta charset="utf-8"><title>远程办公政策</title></head>
<body>
  <h1>远程办公政策</h1>
  <p>自 2026 年起，公司试行混合办公制度，员工每周可申请远程办公。</p>
  <h2>岗位与上限</h2>
  <p>各岗位每周远程办公天数上限如下表：</p>
  <table>
    <tr><th>岗位</th><th>每周上限</th><th>审批人</th></tr>
    <tr><td>研发</td><td>3 天</td><td>直属上级</td></tr>
    <tr><td>设计</td><td>2 天</td><td>直属上级</td></tr>
    <tr><td>客户支持</td><td>1 天</td><td>团队负责人</td></tr>
  </table>
  <h2>审批流程</h2>
  <p>需提前一个工作日在 OA 提交远程办公申请，注明工作产出与联系方式。</p>
</body>
</html>
"""
    minutes = """<!DOCTYPE html>
<html lang="zh">
<head><meta charset="utf-8"><title>季度经营会议纪要</title></head>
<body>
  <h1>季度经营会议纪要</h1>
  <p>会议时间：2026 年 3 月 15 日；主持人：首席执行官；记录人：运营部。</p>
  <h2>一、经营回顾</h2>
  <p>本季度营收同比增长 18%，新签客户 42 家，续约率保持在 92% 以上。</p>
  <h2>二、重点项目</h2>
  <table>
    <tr><th>项目</th><th>负责人</th><th>里程碑</th></tr>
    <tr><td>检索中台改造</td><td>基础架构部</td><td>4 月底完成灰度</td></tr>
    <tr><td>移动端 3.0</td><td>客户端组</td><td>5 月中旬上线</td></tr>
  </table>
  <h2>三、决议事项</h2>
  <p>下季度招聘重点为检索与安全方向，各团队于 4 月 5 日前提交编制需求。</p>
</body>
</html>
"""
    return {
        "office-relocation-notice.html": notice,
        "remote-work-policy.html": remote,
        "quarterly-minutes.html": minutes,
    }


def _txt_files() -> dict[str, str]:
    benefits = """员工福利说明（简版）

公司为全体员工提供补充商业医疗保险，覆盖员工本人、配偶与子女，年度保额二十万元。

体检福利每年一次，安排在每年第二季度，具体时间由行政部统一通知，可在体检前一周更换预约医院。

节日福利在春节、中秋、端午三个节日发放，发放形式为购物卡或等值实物，由工会统一采购。

通勤补贴每月 200 元，随工资发放；家住公司三公里以内的员工可自愿放弃，改为申请自行车棚车位。
"""
    guidelines = """办公环境使用指引

会议室可通过门口的平板预约，单次最长四小时，连续预约超过六次的部门需行政部确认。

打印区实行刷卡打印，涉密文件须在打印后立即取走，打印机缓存的文档每日自动清除。

茶水间冰箱每周五下午清理，未标注姓名的食品视为无主物品统一处理。

健身房开放时间为工作日 07:00 至 21:00，高峰时段限流三十人，进场需刷卡登记。
"""
    return {
        "employee-benefits.txt": benefits,
        "office-facilities.txt": guidelines,
    }


PDF_SPECS = [
    ("expense-policy.pdf", "费用报销制度"),
    ("leave-regulations.pdf", "休假管理细则"),
    ("asset-management.pdf", "固定资产领用规定"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()
    SAMPLES.mkdir(parents=True, exist_ok=True)

    for name, content in _md_files().items():
        _write(SAMPLES / name, content.encode("utf-8"), args.force)
    for name, content in _html_files().items():
        _write(SAMPLES / name, content.encode("utf-8"), args.force)
    for name, content in _txt_files().items():
        _write(SAMPLES / name, content.encode("utf-8"), args.force)

    for i, (name, title) in enumerate(PDF_SPECS):
        path = SAMPLES / name
        if path.exists() and not args.force:
            continue
        write_table_pdf(path, marker=f"SAMPLE{i + 1}", title=title)
        print(f"wrote {path}")

    bin_path = SAMPLES / "malformed.bin"
    _write(bin_path, b"\x00\x01\x02not-a-document\x03\x04", args.force)

    generated = sorted(p.name for p in SAMPLES.iterdir())
    print(f"{len(generated)} files in {SAMPLES}: {generated}")


def _write(path: Path, data: bytes, force: bool) -> None:
    if path.exists() and not force:
        return
    path.write_bytes(data)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
