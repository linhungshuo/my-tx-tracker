"""Push notifications (Discord Webhook Embed + optional Telegram) for daily mobile OOT tracking."""

from __future__ import annotations

import os
import requests


def _build_discord_payload(message_text: str, status: dict | None, pages_url: str) -> dict:
    if not status:
        return {"username": "70%+VT40 實測追蹤機器人", "content": message_text[:1950]}

    h = status["health"]
    color_map = {"GREEN": 0x22C55E, "YELLOW": 0xF59E0B, "RED": 0xEF4444, "WAIT": 0x38BDF8}
    color = color_map.get(h["status"], 0x38BDF8)

    oot = status["oot_total_4m"]
    slv = status["oot_sleeve_4m"]
    bmk = status["oot_0050"]
    last_r = status["recent_rows"][-1]

    lot_lines = []
    for o in status["orders"]:
        dir_txt = "🟢 做多" if o["lots"] > 0 else ("🔴 防禦做空" if o["lots"] < 0 else "⚪ 空手")
        dlt_txt = "維持不變" if o["delta_lots"] == 0 else f"變動 `{o['delta_lots']:+d} 口`"
        lot_lines.append(f"• **{o['label']}**：{dir_txt} **{abs(o['lots'])} 口**（{dlt_txt}）")

    fields = [
        {
            "name": "💰 模擬總淨值 (300萬起)",
            "value": f"**{status['current_total_equity_twd']/10000:.1f} 萬**\n鎖定累積 `{oot['cum_ret_pct']:+.2f}%`",
            "inline": True,
        },
        {
            "name": "⚖️ 同期 0050 含息對照",
            "value": f"`{bmk['cum_ret_pct']:+.2f}%`\n超額 `{oot['cum_ret_pct'] - bmk['cum_ret_pct']:+.2f}%`",
            "inline": True,
        },
        {
            "name": "📈 昨日單日表現",
            "value": f"總身家 `{last_r['tot_4m']:+.2f}%` ｜ 專戶 `{last_r['slv_4m']:+.2f}%` ｜ 0050 `{last_r['r_0050']:+.2f}%`",
            "inline": False,
        },
        {
            "name": "🛡️ 風控與專戶槓桿",
            "value": f"專戶累積 `{slv['cum_ret_pct']:+.2f}%` ｜ 實測最大回撤 `{oot['mdd_pct']:.2f}%`\n保證金使用率 **`{status['close_margin_pct']:.1f}%`** / 硬上限 `75%`",
            "inline": False,
        },
        {
            "name": f"🎯 今日開盤目標口數（專戶 {status['current_sleeve_twd']/10000:.1f} 萬）",
            "value": "\n".join(lot_lines),
            "inline": False,
        },
    ]

    embed = {
        "title": f"📊 70%+VT40 未知實測日報 ({status['latest_date']})",
        "description": f"**健康狀態**：{h['badge']}\n{h['summary']}",
        "color": color,
        "fields": fields,
        "footer": {"text": f"🔒 規則鎖定碼 #{status['rule_hash']} ｜ 已累計 {oot['days']} 個未知交易日"},
    }
    if pages_url:
        embed["url"] = pages_url
        embed["fields"].append({"name": "📱 手機完整走勢圖表", "value": f"[點此開啟儀表板]({pages_url})", "inline": False})

    return {"username": "70%+VT40 實測追蹤", "embeds": [embed]}


def send_notifications(message_text: str, status: dict | None = None, pages_url: str = "") -> dict[str, str]:
    results = {}

    dc_hook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if dc_hook:
        try:
            payload = _build_discord_payload(message_text, status, pages_url)
            r = requests.post(
                dc_hook,
                json=payload,
                headers={"User-Agent": "OOTTrackerBot/1.0 (GitHubActions)"},
                timeout=15,
            )
            results["discord"] = f"HTTP {r.status_code}"
        except Exception as exc:
            results["discord"] = f"ERR: {exc}"
    else:
        results["discord"] = "SKIPPED (not configured)"

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": message_text, "disable_web_page_preview": True},
                timeout=15,
            )
            results["telegram"] = f"HTTP {r.status_code}"
        except Exception as exc:
            results["telegram"] = f"ERR: {exc}"
    else:
        results["telegram"] = "SKIPPED (not configured)"

    return results
