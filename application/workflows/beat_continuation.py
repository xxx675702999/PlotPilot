"""同章多节拍续写：将已生成正文注入后续节拍 prompt，减少重复铺垫与对白。

v2: 新增 consistency_snapshot_for_prompt()，从前文正文中提取
"物体清单/倒计时数字/已用高频形容词"等，强制让 LLM 感知前文状态，
解决 AI 长文本的"记忆断层"问题（打火机瞬移、倒计时跳变、瞳孔收缩复读等）。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Tuple


# 单章内累计正文注入上限，避免撑爆上下文；超长时保留尾部（离当前节拍最近）
_MAX_PRIOR_DRAFT_CHARS = 14_000


def format_prior_draft_for_prompt(chapter_draft_so_far: str) -> str:
    """将本章已写片段格式化为可拼入 user prompt 的正文（可能截断并加说明）。"""
    raw = (chapter_draft_so_far or "").strip()
    if not raw:
        return ""
    if len(raw) <= _MAX_PRIOR_DRAFT_CHARS:
        return raw
    tail = raw[-_MAX_PRIOR_DRAFT_CHARS:]
    omitted = len(raw) - _MAX_PRIOR_DRAFT_CHARS
    return f"…（已省略本章前段约 {omitted} 字，以下从更近情节接续）\n{tail}"


# ─────────────────────────────────────────────────────────────
# v2: 一致性快照（Consistency Snapshot）
# ─────────────────────────────────────────────────────────────

# 高频"物体"关键词模板。AI 长文本最常出物理一致性 bug 的物品。
# 匹配策略：简单正则抓取该词在正文里的上下文片段（前后 15 字）。
_OBJECT_KEYWORDS = [
    "打火机", "酒杯", "香槟", "钢笔", "钥匙",
    "手机", "照片", "文件", "协议", "合同",
    "金属牌", "黑金卡", "纸箱", "箱子", "行李",
    "衬衫", "西装", "外套", "戒指",
    "伤口", "疤痕", "血迹",
    "枪", "匕首", "刀",
]

# AI 特别爱用的高频形容词/动作词——如果本章已用 >= 2 次，就提示不要再用
_MONITORED_CLICHES = [
    "瞳孔收缩", "瞳孔骤缩", "瞳孔微缩",
    "死寂", "令人毛骨悚然", "令人窒息",
    "嘴角勾起", "眼底闪过", "深不可测",
    "空气仿佛凝固", "时间仿佛静止", "心跳漏了一拍",
    "一切才刚刚开始", "许久没有说话",
]

# "主语+否定+动词" 的典型 AI 排比句式
_NO_VERB_STARTER_PATTERN = re.compile(
    r"([一-龥]{1,4})(没|未|不)(抬|动|退|回|敢|说|看|应|理|接|答)",
)


def _extract_object_states(text: str, keyword: str) -> List[str]:
    """抓取某物体在正文里所有出现位置的上下文（前后 20 字），用于人工/LLM 核对状态。"""
    states: List[str] = []
    for m in re.finditer(re.escape(keyword), text):
        start = max(0, m.start() - 20)
        end = min(len(text), m.end() + 20)
        snippet = text[start:end].replace("\n", " ").strip()
        states.append(snippet)
    return states


def _extract_countdown_numbers(text: str) -> List[str]:
    """抓取倒计时数字（形如 23:59:12 / 11:58:10 / 剩余 10 分钟）——AI 最容易跳变的数字。"""
    found = re.findall(r"\d{1,2}:\d{2}:\d{2}", text)
    return list(dict.fromkeys(found))  # 去重保留顺序


def _count_no_verb_starters(text: str) -> int:
    """统计"主语+否定+动词"段首句式的出现次数。用来警告 LLM 别再排比。"""
    count = 0
    for para in text.split("\n"):
        para = para.lstrip()
        if not para:
            continue
        m = _NO_VERB_STARTER_PATTERN.match(para)
        if m:
            count += 1
    return count


def _count_cliches(text: str) -> List[Tuple[str, int]]:
    """扫描监控的 AI 陈词，返回 [(词, 次数)...]，只保留 >=2 次的。"""
    hits: List[Tuple[str, int]] = []
    for word in _MONITORED_CLICHES:
        c = text.count(word)
        if c >= 2:
            hits.append((word, c))
    return hits


def _count_simile_words(text: str) -> int:
    """统计比喻词 像/如同/仿佛/宛如 的出现次数。"""
    count = 0
    for w in ("像", "如同", "仿佛", "宛如"):
        count += text.count(w)
    return count


def build_consistency_snapshot(chapter_draft_so_far: str) -> str:
    """从本章已写正文中提取一致性快照，拼入后续节拍的 user prompt。

    目的：解决 AI 长文本的"记忆断层"——LLM 看不到自己前面写过什么物体/状态，
    会出现打火机瞬移、倒计时跳变、瞳孔收缩复读等经典 AI bug。
    通过显式列出前文出现过的物体及其上下文，让 LLM 生成时必须与之对齐。

    Returns:
        一段纯文本，为空串表示前文太短/无有效信息。
    """
    text = (chapter_draft_so_far or "").strip()
    # 降低阈值：100 字以上就开始扫描，尽可能早注入快照
    # （节拍 1 末尾就可能触发节拍 2 的快照生成）
    if len(text) < 100:
        return ""

    sections: List[str] = []

    # 1. 物体状态清单（最关键——治疗"打火机瞬移"）
    object_lines: List[str] = []
    for kw in _OBJECT_KEYWORDS:
        states = _extract_object_states(text, kw)
        if not states:
            continue
        # 只展示最近一次出现的上下文（距离当前节拍最近的状态）
        last_state = states[-1]
        occur = len(states)
        object_lines.append(f"  - 【{kw}】出现 {occur} 次，最后一次上下文：…{last_state}…")
    if object_lines:
        sections.append(
            "【⚠️ 本章已引入的具体物体 —— 写后续节拍时必须与以下状态保持一致，不得矛盾】\n"
            + "\n".join(object_lines[:15])  # 最多 15 个，防止 prompt 过长
        )

    # 2. 倒计时数字（治疗"时间从 11:58 跳到 10:59"）
    timers = _extract_countdown_numbers(text)
    if timers:
        sections.append(
            "【⚠️ 本章已出现的倒计时数字 —— 如需推进必须在此基础上合理递减，禁止跳变】\n"
            f"  出现顺序：{' → '.join(timers)}\n"
            f"  最近一次：{timers[-1]}"
        )

    # 3. AI 陈词警告（治疗"瞳孔收缩 x3 / 令人毛骨悚然的平静 x2"）
    cliches = _count_cliches(text)
    if cliches:
        sections.append(
            "【⚠️ 本章已高频使用的 AI 陈词 —— 本节拍禁止再用以下任一个】\n"
            + "\n".join(f"  - '{w}' 已用 {c} 次" for w, c in cliches)
        )

    # 4. 排比句式警告
    no_verb_count = _count_no_verb_starters(text)
    if no_verb_count >= 3:
        sections.append(
            f"【⚠️ 本章已有 {no_verb_count} 段以'主语+没/不+动词'起手 —— 本节拍禁止再用此句式开段】"
        )

    # 5. 比喻次数警告
    simile_count = _count_simile_words(text)
    if simile_count >= 3:
        sections.append(
            f"【⚠️ 本章比喻词（像/如/仿佛/宛如）已用 {simile_count} 次 —— 本节拍禁止再用比喻】"
        )

    if not sections:
        return ""

    return (
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "📋 前文一致性快照（来自正文自动扫描，必须严格遵守）\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        + "\n\n".join(sections)
        + "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )


def build_preemptive_ai_guard() -> str:
    """预防性 AI 守护——即使是节拍 1（prior 为空）也注入的高危词黑名单。

    解决 build_consistency_snapshot 因 prior 为空无法生效的盲区：
    节拍 1（通常是 hook/开篇）往往就是 AI 味最重的地方——瞳孔骤缩、
    句式排比、第一人称爆狼都会在这里首次出现。本函数给出硬性禁用清单，
    不依赖前文扫描。
    """
    return """━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🛡️ AI 高危词/句式预防清单（本段必须严格遵守，违反 = 整段废稿）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【视角铁律 · 一票否决】
本段是**第三人称限制视角**小说。
禁止任何情况下出现"我"作为主语或宾语的叙述句。
❌ "陈默抬头，指着我方向" ← 这是 LLM 视角崩溃的典型爆狼发言，发现即废稿
❌ "我看着他""我听见" ← 禁止
✅ 只能用第三人称代词"他/她/陈默/XX"

【高危陈词 · 本段内单词不得超过 1 次】
- "瞳孔骤缩 / 瞳孔收缩 / 瞳孔微缩"（AI 最爱写的滥词，本段任何人物都最多用 1 次）
- "死寂 / 令人毛骨悚然 / 令人窒息"
- "嘴角勾起 / 眼底闪过 / 深不可测"
- "空气仿佛凝固 / 时间仿佛静止 / 心跳漏了一拍"
- "许久没有说话 / 灯火透过落地窗"

【句式铁律 · 本段内同一起手不得超过 2 次】
- "主语+没+动词"起手（如"陈默没动""陈默没抬头""李曼没接话""林振东没追"）
- 连续两段都用"XX 没 XX"起手 = 违反
- 每 3 段必须换句式：动作起 / 对话起 / 环境起 / 代词起 / 时间状语起

【比喻铁律 · 本段"像/如/仿佛/宛如"总共 ≤ 2 次】
能用直白事实就不要用比喻。

【纯中文铁律】
禁止英文单词（Shirt/suddenly/NPC/calibrated）。一票否决。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""
