"""Daily orchestrator: updates OOT paper-trading state, renders mobile dashboard, pushes mobile alert."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from frozen_engine import ASSET_SPECS, TAIPEI_TZ, run_live_pipeline
from notify import send_notifications

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "tracker_config.json"
STATE_DIR = ROOT / "state"
DOCS_DIR = ROOT / "docs"


def _calc_window_stats(rets: np.ndarray) -> dict:
    n = len(rets)
    if n == 0:
        return {"days": 0, "cum_ret_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "win_rate_pct": 0.0, "worst_day_pct": 0.0}
    eq = np.cumprod(1.0 + rets)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / pk - 1.0
    std = float(np.std(rets, ddof=1)) if n > 1 else 0.0
    sh = float((np.mean(rets) / std) * np.sqrt(260.0)) if std > 1e-12 else 0.0
    return {
        "days": int(n),
        "cum_ret_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "mdd_pct": round(float(np.min(dd) * 100.0), 2),
        "sharpe": round(sh, 2),
        "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 1),
        "worst_day_pct": round(float(np.min(rets) * 100.0), 2),
    }


def _health_assessment(oot_stats: dict, guardrails: dict) -> dict:
    days = oot_stats["days"]
    mdd = oot_stats["mdd_pct"]
    if days < 15:
        return {
            "status": "WAIT",
            "color": "#38bdf8",
            "badge": "觀察累積中（Day %d）" % days,
            "summary": "剛鎖定策略起跑（樣本 < 15 個交易日），維持紀律追蹤即可，切勿因短期波動修改參數。",
        }
    if mdd <= float(guardrails["critical_mdd_pct"]):
        return {
            "status": "RED",
            "color": "#ef4444",
            "badge": "紅燈警告（回撤觸及極限）",
            "summary": f"未知實測最大回撤 {mdd:.1f}% 已超過預設防線 {guardrails['critical_mdd_pct']:.1f}%，需嚴格檢查是否出現結構性失效或過度擬合。",
        }
    if mdd <= float(guardrails["warning_mdd_pct"]):
        return {
            "status": "YELLOW",
            "color": "#f59e0b",
            "badge": "黃燈警戒（進入中大回撤區）",
            "summary": f"目前回撤 {mdd:.1f}% 進入警戒觀察區，仍屬策略歷史波動範圍內，請觀察風控空手與 75% 保證金上限是否正常觸發。",
        }
    return {
        "status": "GREEN",
        "color": "#22c55e",
        "badge": "綠燈健康（表現符合預期）",
        "summary": f"已累積 {days} 個純未知交易日，最大回撤 {mdd:.1f}% 在歷史合理區間內，策略運作正常。",
    }


def _build_html(status: dict) -> str:
    payload_json = json.dumps(status, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="theme-color" content="#0b1120" />
  <title>70%+VT40 跨市場未知實測儀表板</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --blue: #38bdf8;
      --purple: #a78bfa;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 14px 12px 36px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang TC", "Microsoft JhengHei", sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.45;
    }}
    .wrap {{ max-width: 720px; margin: 0 auto; }}
    .header {{
      display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
      margin-bottom: 12px;
    }}
    .title {{ font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }}
    .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
    .pill {{
      display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
      background: rgba(56,189,248,0.14); color: var(--blue); border: 1px solid rgba(56,189,248,0.3);
      white-space: nowrap;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 14px; margin-bottom: 12px;
    }}
    .card-title {{ font-size: 13px; color: var(--muted); font-weight: 600; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .metric {{ background: rgba(255,255,255,0.025); border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px; }}
    .m-lbl {{ font-size: 11px; color: var(--muted); }}
    .m-val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
    .m-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .pos-green {{ color: var(--green); }}
    .pos-red {{ color: var(--red); }}
    .tabs {{ display: flex; gap: 8px; margin-bottom: 10px; }}
    .tab-btn {{
      flex: 1; padding: 8px 6px; border-radius: 9px; border: 1px solid var(--border);
      background: #0f172a; color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .tab-btn.active {{ background: rgba(56,189,248,0.16); color: var(--blue); border-color: var(--blue); }}
    canvas {{ width: 100%; height: 220px; display: block; }}
    .lot-row {{
      display: flex; justify-content: space-between; align-items: center;
      padding: 10px 0; border-bottom: 1px solid var(--border);
    }}
    .lot-row:last-child {{ border-bottom: none; padding-bottom: 2px; }}
    .lot-name {{ font-size: 14px; font-weight: 600; }}
    .lot-meta {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .lot-right {{ text-align: right; }}
    .lot-num {{ font-size: 18px; font-weight: 700; }}
    .badge {{
      display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600;
    }}
    .b-long {{ background: rgba(34,197,94,0.15); color: var(--green); }}
    .b-short {{ background: rgba(239,68,68,0.15); color: var(--red); }}
    .b-flat {{ background: rgba(156,163,175,0.15); color: var(--muted); }}
    .bar-bg {{ height: 9px; background: #1f2937; border-radius: 99px; overflow: hidden; margin-top: 6px; }}
    .bar-fill {{ height: 100%; border-radius: 99px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ padding: 7px 4px; text-align: right; border-bottom: 1px solid var(--border); }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11px; }}
    .footer {{ font-size: 11px; color: var(--muted); text-align: center; margin-top: 14px; }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">📊 70%+VT40 未知實測追蹤</div>
      <div class="sub" id="hdr-sub">載入中...</div>
    </div>
    <span class="pill" id="rule-pill">鎖定碼</span>
  </div>

  <!-- Health Banner -->
  <div class="card" id="health-card">
    <div class="card-title">
      <span>🛡️ 過擬合風險健康燈號</span>
      <span id="health-badge" class="badge"></span>
    </div>
    <div id="health-desc" style="font-size:13px; color:#d1d5db;"></div>
  </div>

  <!-- Key Metrics -->
  <div class="card">
    <div class="card-title">
      <span>🔒 鎖定後純未知實測（起算：{status['lock_date']}，本金 300 萬）</span>
      <span id="oot-days" style="color:var(--blue)"></span>
    </div>
    <div class="grid-2">
      <div class="metric">
        <div class="m-lbl">總身家模擬淨值 (70%+30%)</div>
        <div class="m-val" id="m-eq">--</div>
        <div class="m-sub" id="m-ret">--</div>
      </div>
      <div class="metric">
        <div class="m-lbl">同期 0050 含息對照</div>
        <div class="m-val" id="m-bmk">--</div>
        <div class="m-sub" id="m-diff">--</div>
      </div>
      <div class="metric">
        <div class="m-lbl">實測最大回撤 / 勝率</div>
        <div class="m-val" id="m-mdd">--</div>
        <div class="m-sub" id="m-wr">--</div>
      </div>
      <div class="metric">
        <div class="m-lbl">專戶預估保證金使用率</div>
        <div class="m-val" id="m-mgn">--</div>
        <div class="m-sub">硬上限 75%（保留 25%+ 現金）</div>
      </div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="mgn-bar"></div></div>
  </div>

  <!-- Interactive Chart -->
  <div class="card">
    <div class="tabs">
      <button class="tab-btn active" id="btn-oot" onclick="switchChart('oot')">🔒 鎖定後未知數據走勢</button>
      <button class="tab-btn" id="btn-ctx" onclick="switchChart('ctx')">📈 近半年銜接走勢（含大跌）</button>
    </div>
    <canvas id="eqCanvas"></canvas>
    <div style="display:flex; gap:14px; justify-content:center; margin-top:8px; font-size:11px; color:var(--muted);">
      <span><span style="color:#22c55e;">●</span> 70% 4微期 + 30% 全天候</span>
      <span><span style="color:#38bdf8;">●</span> 5市場完全體對照</span>
      <span><span style="color:#9ca3af;">●</span> 0050 含息</span>
    </div>
  </div>

  <!-- Target Contract Lots -->
  <div class="card">
    <div class="card-title">
      <span>🎯 明日開盤目標口數（專戶 <span id="sleeve-cap">--</span> 萬）</span>
      <span id="fx-note" style="font-size:11px;"></span>
    </div>
    <div id="lots-list"></div>
    <div style="font-size:11px; color:var(--muted); margin-top:8px;">
      * 30% 全天候核心（約 <span id="core-cap">--</span> 萬）：40% VOO ＋ 20% 0050 ＋ 25% IEF 美債 ＋ 15% GLD 黃金。
    </div>
  </div>

  <!-- Recent Daily Log -->
  <div class="card">
    <div class="card-title"><span>🗓️ 最近 12 個交易日實測紀錄</span></div>
    <table>
      <thead>
        <tr><th>日期</th><th>總身家日%</th><th>專戶日%</th><th>0050日%</th><th>鎖定累積%</th></tr>
      </thead>
      <tbody id="log-body"></tbody>
    </table>
  </div>

  <div class="footer" id="ftr-info"></div>
</div>

<script>
const DATA = {payload_json};
let chartMode = 'oot';

function fmtPct(v) {{
  const s = v >= 0 ? '+' : '';
  return s + v.toFixed(2) + '%';
}}
function fmtWan(twd) {{
  return (twd / 10000).toFixed(1) + ' 萬';
}}

function init() {{
  document.getElementById('hdr-sub').textContent = '最新收盤：' + DATA.latest_date + ' ｜ 更新於 ' + DATA.updated_at_tw;
  document.getElementById('rule-pill').textContent = '規則鎖定 #' + DATA.rule_hash;

  const h = DATA.health;
  const hb = document.getElementById('health-badge');
  hb.textContent = h.badge;
  hb.style.background = h.color + '26';
  hb.style.color = h.color;
  document.getElementById('health-desc').textContent = h.summary;

  const oot = DATA.oot_total_4m;
  const bmk = DATA.oot_0050;
  document.getElementById('oot-days').textContent = '已累計 ' + oot.days + ' 交易日';

  const eqTwd = DATA.current_total_equity_twd;
  document.getElementById('m-eq').textContent = fmtWan(eqTwd);
  const rEl = document.getElementById('m-ret');
  rEl.textContent = '累積 ' + fmtPct(oot.cum_ret_pct) + '（純專戶 ' + fmtPct(DATA.oot_sleeve_4m.cum_ret_pct) + '）';
  rEl.className = 'm-sub ' + (oot.cum_ret_pct >= 0 ? 'pos-green' : 'pos-red');

  document.getElementById('m-bmk').textContent = fmtPct(bmk.cum_ret_pct);
  const diff = oot.cum_ret_pct - bmk.cum_ret_pct;
  const dEl = document.getElementById('m-diff');
  dEl.textContent = '領先 0050：' + fmtPct(diff);
  dEl.className = 'm-sub ' + (diff >= 0 ? 'pos-green' : 'pos-red');

  document.getElementById('m-mdd').textContent = oot.mdd_pct.toFixed(2) + '%';
  document.getElementById('m-wr').textContent = '日勝率 ' + oot.win_rate_pct.toFixed(1) + '% ｜ 最差日 ' + oot.worst_day_pct.toFixed(2) + '%';

  const mgn = DATA.close_margin_pct;
  document.getElementById('m-mgn').textContent = mgn.toFixed(1) + '%';
  const bar = document.getElementById('mgn-bar');
  bar.style.width = Math.min(100, (mgn / 75) * 100) + '%';
  bar.style.background = mgn > 65 ? '#f59e0b' : '#22c55e';

  document.getElementById('sleeve-cap').textContent = (DATA.current_sleeve_twd / 10000).toFixed(1);
  document.getElementById('core-cap').textContent = (DATA.current_core_twd / 10000).toFixed(1);
  document.getElementById('fx-note').textContent = 'USD/TWD=' + DATA.spots['TWD=X'].toFixed(2);

  const list = document.getElementById('lots-list');
  list.innerHTML = '';
  DATA.orders.forEach(o => {{
    const cls = o.lots > 0 ? 'b-long' : (o.lots < 0 ? 'b-short' : 'b-flat');
    const dir = o.lots > 0 ? '做多' : (o.lots < 0 ? '防禦做空' : '空手觀望');
    const dlt = o.delta_lots === 0 ? '維持不變' : ((o.delta_lots > 0 ? '加碼 +' : '減碼 ') + o.delta_lots + ' 口');
    list.innerHTML += `
      <div class="lot-row">
        <div>
          <div class="lot-name">${{o.label}} <span class="badge ${{cls}}">${{dir}}</span></div>
          <div class="lot-meta">目標曝險 ${{o.target_weight.toFixed(2)}}x（約 ${{(Math.abs(o.target_twd)/10000).toFixed(0)}} 萬）｜ 押金 ${{(o.margin_twd/10000).toFixed(1)}} 萬</div>
        </div>
        <div class="lot-right">
          <div class="lot-num">${{Math.abs(o.lots)}} 口</div>
          <div class="lot-meta" style="color:${{o.delta_lots===0?'#9ca3af':'#38bdf8'}}">${{dlt}}</div>
        </div>
      </div>`;
  }});

  const tb = document.getElementById('log-body');
  tb.innerHTML = '';
  DATA.recent_rows.slice().reverse().forEach(r => {{
    const c1 = r.tot_4m >= 0 ? 'pos-green' : 'pos-red';
    tb.innerHTML += `<tr>
      <td>${{r.date}}</td>
      <td class="${{c1}}">${{fmtPct(r.tot_4m)}}</td>
      <td>${{fmtPct(r.slv_4m)}}</td>
      <td>${{fmtPct(r.r_0050)}}</td>
      <td class="${{r.oot_cum >= 0 ? 'pos-green' : 'pos-red'}}">${{r.oot_cum_str}}</td>
    </tr>`;
  }});

  document.getElementById('ftr-info').textContent =
    '本頁由雲端自動更新，完全免開電腦 ｜ 台指近月合約：TX' + DATA.tx_contract + ' (' + DATA.tx_raw_close.toFixed(0) + ')';
  drawChart();
}}

function switchChart(mode) {{
  chartMode = mode;
  document.getElementById('btn-oot').className = 'tab-btn' + (mode === 'oot' ? ' active' : '');
  document.getElementById('btn-ctx').className = 'tab-btn' + (mode === 'ctx' ? ' active' : '');
  drawChart();
}}

function drawChart() {{
  const canvas = document.getElementById('eqCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth;
  const H = 220;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const series = chartMode === 'oot' ? DATA.series_oot : DATA.series_ctx;
  if (!series || series.dates.length < 2) {{
    ctx.fillStyle = '#9ca3af';
    ctx.font = '13px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('鎖定基準日剛完成（Day 0），下個交易日開盤後開始繪製未知實測曲線！', W / 2, H / 2);
    return;
  }}

  const allVals = [].concat(series.tot4m, series.tot5m, series.b0050);
  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  const pad = Math.max(1.0, (maxV - minV) * 0.12);
  minV -= pad; maxV += pad;

  const L = 44, R = 10, T = 14, B = 24;
  const pw = W - L - R, ph = H - T - B;
  const n = series.dates.length;
  const xOf = i => L + (i / (n - 1)) * pw;
  const yOf = v => T + (1 - (v - minV) / (maxV - minV)) * ph;

  // Grid & 0% line
  ctx.strokeStyle = '#1f2937'; ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {{
    const v = minV + (k / 4) * (maxV - minV);
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke();
    ctx.fillStyle = '#9ca3af'; ctx.font = '10px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(1) + '%', L - 5, y + 3);
  }}
  if (minV < 0 && maxV > 0) {{
    ctx.strokeStyle = '#374151'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(L, yOf(0)); ctx.lineTo(W - R, yOf(0)); ctx.stroke();
    ctx.setLineDash([]);
  }}

  // Lock vertical marker in context mode
  if (chartMode === 'ctx' && series.lock_idx >= 0) {{
    const lx = xOf(series.lock_idx);
    ctx.strokeStyle = '#f59e0b'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(lx, T); ctx.lineTo(lx, H - B); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#f59e0b'; ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('鎖定起點', Math.min(lx + 3, W - 52), T + 10);
  }}

  function plotLine(arr, col, lw) {{
    ctx.strokeStyle = col; ctx.lineWidth = lw;
    ctx.beginPath();
    arr.forEach((v, i) => {{
      const x = xOf(i), y = yOf(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}
  plotLine(series.b0050, '#9ca3af', 1.6);
  plotLine(series.tot5m, '#38bdf8', 1.6);
  plotLine(series.tot4m, '#22c55e', 2.4);

  // X labels
  ctx.fillStyle = '#9ca3af'; ctx.font = '10px sans-serif';
  ctx.textAlign = 'left'; ctx.fillText(series.dates[0].slice(5), L, H - 6);
  ctx.textAlign = 'right'; ctx.fillText(series.dates[n - 1].slice(5), W - R, H - 6);
}}

window.addEventListener('resize', drawChart);
init();
</script>
</body>
</html>"""


def main() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    res = run_live_pipeline(config)
    dates = res["dates"]
    p4, p5 = res["p_4m"], res["p_5m"]
    r0050 = res["r_0050"]

    anchor_dt = config["anchor_close_date"]
    lock_dt = config["lock_date"]
    oot_mask = dates > anchor_dt
    oot_dates = dates[oot_mask]

    # Immutable OOT ledger merge/update (preserves every realized post-lock day forever)
    ledger_path = STATE_DIR / "oot_ledger.csv"
    fresh_oot = pd.DataFrame(
        {
            "date": oot_dates,
            "tot_4m_ret": p4["total_ret"][oot_mask],
            "slv_4m_ret": p4["net_ret"][oot_mask],
            "tot_5m_ret": p5["total_ret"][oot_mask],
            "r_0050": r0050[oot_mask],
        }
    )
    if ledger_path.exists():
        old_led = pd.read_csv(ledger_path)
        old_led["date"] = old_led["date"].astype(str)
        existing_dts = set(old_led["date"])
        new_rows = fresh_oot[~fresh_oot["date"].isin(existing_dts)]
        ledger = pd.concat([old_led, new_rows], ignore_index=True).sort_values("date").reset_index(drop=True)
    else:
        ledger = fresh_oot
    ledger.to_csv(ledger_path, index=False)

    # OOT metrics & curves
    oot_tot4 = ledger["tot_4m_ret"].to_numpy(dtype=float)
    oot_slv4 = ledger["slv_4m_ret"].to_numpy(dtype=float)
    oot_tot5 = ledger["tot_5m_ret"].to_numpy(dtype=float)
    oot_0050 = ledger["r_0050"].to_numpy(dtype=float)

    oot_total_4m = _calc_window_stats(oot_tot4)
    oot_sleeve_4m = _calc_window_stats(oot_slv4)
    oot_0050_stats = _calc_window_stats(oot_0050)
    health = _health_assessment(oot_total_4m, config["health_guardrails"])

    base_total = float(config["total_capital_twd"])
    sw = float(config["sleeve_weight"])
    curr_total_twd = base_total * (1.0 + oot_total_4m["cum_ret_pct"] / 100.0)
    curr_sleeve_twd = curr_total_twd * sw
    curr_core_twd = curr_total_twd * (1.0 - sw)

    # Target contracts for tomorrow's open (evaluated at today's close)
    orders = []
    for nm in config["primary_assets"]:
        spec = res["contract_twd"][nm]
        w_t = float(p4["close_weights"][nm])
        w_prev = float(p4["prev_close_weights"][nm])
        target_twd = w_t * curr_sleeve_twd
        prev_twd = w_prev * curr_sleeve_twd
        lots = int(round(target_twd / spec["notional_twd"]))
        prev_lots = int(round(prev_twd / spec["notional_twd"]))
        mgn_twd = abs(lots) * spec["notional_twd"] * spec["mgn_rate"]
        orders.append(
            {
                "asset": nm,
                "label": spec["name"],
                "target_weight": round(w_t, 3),
                "target_twd": round(target_twd, 0),
                "lots": lots,
                "delta_lots": lots - prev_lots,
                "margin_twd": round(mgn_twd, 0),
            }
        )

    # Context series (trailing 130 bars)
    ctx_n = min(130, len(dates))
    idx0 = len(dates) - ctx_n
    ctx_dates = dates[idx0:]
    ctx_4m = (np.cumprod(1.0 + p4["total_ret"][idx0:]) - 1.0) * 100.0
    ctx_5m = (np.cumprod(1.0 + p5["total_ret"][idx0:]) - 1.0) * 100.0
    ctx_b = (np.cumprod(1.0 + r0050[idx0:]) - 1.0) * 100.0
    lock_candidates = [i for i, d in enumerate(ctx_dates) if d >= anchor_dt]
    lock_idx = int(lock_candidates[0]) if lock_candidates else -1

    # OOT series (prepend Day-0 anchor point if >= 1 OOT day exists)
    if len(ledger) >= 1:
        eq4 = np.concatenate([[0.0], (np.cumprod(1.0 + oot_tot4) - 1.0) * 100.0])
        eq5 = np.concatenate([[0.0], (np.cumprod(1.0 + oot_tot5) - 1.0) * 100.0])
        eqb = np.concatenate([[0.0], (np.cumprod(1.0 + oot_0050) - 1.0) * 100.0])
        s_oot = {
            "dates": [anchor_dt] + ledger["date"].tolist(),
            "tot4m": [round(float(x), 2) for x in eq4],
            "tot5m": [round(float(x), 2) for x in eq5],
            "b0050": [round(float(x), 2) for x in eqb],
        }
    else:
        s_oot = {"dates": [], "tot4m": [], "tot5m": [], "b0050": []}

    # Recent 12 trading days log table
    oot_cum_map = {}
    if len(ledger) >= 1:
        cum_arr = (np.cumprod(1.0 + oot_tot4) - 1.0) * 100.0
        oot_cum_map = dict(zip(ledger["date"], cum_arr))
    recent_rows = []
    for k in range(max(0, len(dates) - 12), len(dates)):
        d = str(dates[k])
        oc = oot_cum_map.get(d)
        recent_rows.append(
            {
                "date": d,
                "tot_4m": round(float(p4["total_ret"][k] * 100.0), 2),
                "slv_4m": round(float(p4["net_ret"][k] * 100.0), 2),
                "r_0050": round(float(r0050[k] * 100.0), 2),
                "oot_cum": 0.0 if oc is None else round(float(oc), 2),
                "oot_cum_str": "鎖定前" if oc is None else f"{oc:+.2f}%",
            }
        )

    now_tw_str = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    status = {
        "updated_at_tw": now_tw_str,
        "latest_date": str(dates[-1]),
        "lock_date": lock_dt,
        "anchor_close_date": anchor_dt,
        "rule_hash": res["rule_hash"],
        "tx_contract": res["tx_contract"],
        "tx_raw_close": res["tx_raw_close"],
        "spots": {k: round(float(v), 2) for k, v in res["spots"].items()},
        "current_total_equity_twd": round(curr_total_twd, 0),
        "current_sleeve_twd": round(curr_sleeve_twd, 0),
        "current_core_twd": round(curr_core_twd, 0),
        "close_margin_pct": round(p4["close_margin_pct"], 1),
        "oot_total_4m": oot_total_4m,
        "oot_sleeve_4m": oot_sleeve_4m,
        "oot_0050": oot_0050_stats,
        "health": health,
        "orders": orders,
        "recent_rows": recent_rows,
        "series_oot": s_oot,
        "series_ctx": {
            "dates": [str(x) for x in ctx_dates],
            "tot4m": [round(float(x), 2) for x in ctx_4m],
            "tot5m": [round(float(x), 2) for x in ctx_5m],
            "b0050": [round(float(x), 2) for x in ctx_b],
            "lock_idx": lock_idx,
        },
    }

    with open(STATE_DIR / "latest_status.json", "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    with open(DOCS_DIR / "index.html", "w", encoding="utf-8") as f:
        f.write(_build_html(status))

    # Build clean mobile push summary
    last_r = recent_rows[-1]
    lot_lines = []
    for o in orders:
        dir_txt = "做多" if o["lots"] > 0 else ("空頭防禦" if o["lots"] < 0 else "空手")
        dlt_txt = "不變" if o["delta_lots"] == 0 else f"{o['delta_lots']:+d}口"
        lot_lines.append(f"• {o['label']}: {dir_txt} {abs(o['lots'])} 口 ({dlt_txt})")

    pages_url = os.environ.get("PAGES_URL", "").strip()
    url_line = f"\n📱 手機儀表板：{pages_url}" if pages_url else ""
    msg = (
        f"📊 70%+VT40 每日未知實測 ({status['latest_date']})\n"
        f"🔒 鎖定碼 #{res['rule_hash']} | {health['badge']}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"💰 模擬總淨值：{curr_total_twd/10000:.1f} 萬 (鎖定累積 {oot_total_4m['cum_ret_pct']:+.2f}%)\n"
        f"📈 昨日單日：總資產 {last_r['tot_4m']:+.2f}% | 專戶 {last_r['slv_4m']:+.2f}% | 0050 {last_r['r_0050']:+.2f}%\n"
        f"⚖️ 同期0050：{oot_0050_stats['cum_ret_pct']:+.2f}% (最大回撤 {oot_total_4m['mdd_pct']:.2f}%)\n"
        f"🛡️ 專戶保證金：{status['close_margin_pct']:.1f}% / 硬上限75%\n"
        f"━━━━━━━━━━━━━━━\n"
        f"🎯 今日開盤目標口數 (專戶 {curr_sleeve_twd/10000:.0f}萬)：\n"
        + "\n".join(lot_lines)
        + url_line
    )
    notify_res = send_notifications(msg, status=status, pages_url=pages_url)
    print(msg)
    print("\n[Notify Status]", notify_res)
    print(f"[Saved] {STATE_DIR / 'latest_status.json'} & {DOCS_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
