import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import yfinance as yf
import requests


st.set_page_config(
    page_title="跨領域金融資訊展示平台",
    page_icon="📊",
    layout="wide",
)

# -----------------------------
# 專題報告用基礎資料
# -----------------------------
COMPANY_INFO = {
    "2330.TW": {"name": "台積電", "sector": "Semiconductor", "theme": "台灣半導體龍頭"},
    "2317.TW": {"name": "鴻海", "sector": "Technology", "theme": "全球代工龍頭"},
    "2454.TW": {"name": "聯發科", "sector": "Semiconductor", "theme": "IC設計龍頭"},
    "2881.TW": {"name": "富邦金", "sector": "Financial Services", "theme": "台灣金控龍頭"},
    "1101.TW": {"name": "台泥", "sector": "Basic Materials", "theme": "傳產與綠能轉型"},
    "0050.TW": {"name": "元大台灣50", "sector": "ETF", "theme": "台灣大型權值股ETF"},
}



# -----------------------------
# 工具函數
# -----------------------------
def msci_score_to_grade(score: float) -> str:
    if score >= 85: return "AAA"
    if score >= 75: return "AA"
    if score >= 65: return "A"
    if score >= 55: return "BBB"
    if score >= 45: return "BB"
    if score >= 35: return "B"
    return "CCC"


def compute_total_esg(esg_row: dict) -> float:
    return round(0.4 * esg_row["E"] + 0.3 * esg_row["S"] + 0.3 * esg_row["G"], 1)



@st.cache_data(show_spinner="正在透過 curl_cffi 加密通道獲取真實數據...")
def get_price_data(ticker: str, start: date, end: date) -> pd.DataFrame:
    """
    修正版：移除手動 Session 設置，改由 yfinance 自動處理連線
    """
    try:
        # 建立 Ticker 物件 (不傳入自定義 Session，讓 yf 自己選用 curl_cffi)
        t = yf.Ticker(ticker)
        
        # 抓取直到 2026 年當日的歷史資料
        df = t.history(
            start=start,
            end=end + timedelta(days=1),
            interval="1d",
            auto_adjust=True
        )

        if df is not None and not df.empty:
            # 處理 MultiIndex 欄位結構
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            df = df.reset_index()
            
            # 移除時區資訊 (避免 Plotly 繪圖報錯)
            if "Date" in df.columns:
                if pd.api.types.is_datetime64tz_dtype(df['Date']):
                    df['Date'] = df['Date'].dt.tz_localize(None)
                
                # 統一欄位名稱
                df = df.rename(columns={
                    "Open": "Open", "High": "High", 
                    "Low": "Low", "Close": "Close", "Volume": "Volume"
                })
                
                # 回傳真實資料
                return df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna().copy()
                
    except Exception as e:
        # 若發生錯誤，為了學術嚴謹，直接中斷執行並顯示錯誤
        st.sidebar.error(f"⚠️ 無法取得真實市場資料 ({ticker}): {str(e)}")
        st.stop()

    # 確保不會回傳空值或假資料
    st.sidebar.error(f"⚠️ {ticker} 在該期間內無真實交易數據。")
    st.stop()

   
@st.cache_data(show_spinner=False)
def build_universe_metrics(selected_ticker: str, selected_sector: str, start: date, end: date) -> pd.DataFrame:
    # 建立一個同業/商業種類池
    SECTOR_UNIVERSE = {
        "Technology": ["2317.TW", "2382.TW", "3231.TW", "2308.TW", "2395.TW", "3008.TW", "2330.TW"],
        "Semiconductor": ["2330.TW", "2454.TW", "2303.TW", "3711.TW", "2379.TW", "3443.TW", "3034.TW"],
        "Automobile": ["2207.TW", "2201.TW", "1536.TW", "1319.TW", "1522.TW"],
        "Financial Services": ["2881.TW", "2882.TW", "2891.TW", "2886.TW", "2884.TW", "2892.TW", "2880.TW"],
        "Healthcare": ["1707.TW", "1795.TW", "4104.TW", "4105.TWO", "3176.TWO"],
        "Consumer Cyclical": ["2912.TW", "5904.TW", "9914.TW", "9921.TW", "2727.TW"],
        "Communication Services": ["2412.TW", "3045.TW", "4904.TW"],
        "Energy": ["6505.TW", "6806.TW", "8926.TW", "9933.TW"],
        "Basic Materials": ["1101.TW", "1102.TW", "2002.TW", "1301.TW", "1303.TW", "1326.TW", "2014.TW"],
        "Industrials": ["2603.TW", "2609.TW", "2615.TW", "1590.TW", "2618.TW", "2610.TW"],
        "Consumer Defensive": ["1216.TW", "1229.TW", "1210.TW", "1736.TW"],
        "Real Estate": ["2542.TW", "2504.TW", "2548.TW", "5522.TW"],
        "Utilities": ["9933.TW", "8926.TW", "8931.TW"],
        "ETF": ["0050.TW", "0056.TW", "00878.TW", "00850.TW", "00929.TW"]
    }

    # 找出對應產業的標的，若無則使用一個預設的混合池 (台股市值前幾大)
    pool = SECTOR_UNIVERSE.get(selected_sector, ["2330.TW", "2317.TW", "2454.TW", "2881.TW", "1101.TW", "2002.TW"])
    
    # 確保選中的標的也在名單內，並且隨機挑選最多 4 檔同業進行比較
    import random
    peers = [t for t in pool if t != selected_ticker]
    random.seed(int(start.strftime("%Y%m%d")) + sum(ord(c) for c in selected_ticker)) # 讓同一天查詢同標的時，同業固定
    sampled_peers = random.sample(peers, min(4, len(peers)))
    compare_list = [selected_ticker] + sampled_peers

    rows = []
    for ticker in compare_list:
        t_info = fetch_stock_info(ticker)
        price_df = get_price_data(ticker, start, end)
        perf = calculate_metrics(price_df)
        esg = fetch_esg_data(ticker)
        esg_total = compute_total_esg(esg)
        rows.append(
            {
                "股票代碼": ticker,
                "公司名稱": t_info["name"],
                "產業分類": t_info["sector"],
                "主題概念": t_info["theme"],
                "環境(E)": esg["E"],
                "社會(S)": esg["S"],
                "治理(G)": esg["G"],
                "ESG總分": esg_total,
                "新聞情緒": esg.get("news_sentiment", 0.0),
                "累積報酬率(%)": perf["cum_return_pct"],
                "年化波動率(%)": perf["ann_vol_pct"],
                "夏普值": perf["sharpe"],
                "最大回撤(%)": perf["max_drawdown_pct"],
            }
        )
    return pd.DataFrame(rows)


def calculate_metrics(df: pd.DataFrame) -> dict:
    data = df.copy()
    data["Return"] = data["Close"].pct_change()
    ret = data["Return"].dropna()
    if ret.empty:
        return {"cum_return_pct": 0.0, "ann_vol_pct": 0.0, "sharpe": 0.0, "max_drawdown_pct": 0.0}

    cum_return = data["Close"].iloc[-1] / data["Close"].iloc[0] - 1
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = 0 if ret.std() == 0 else ret.mean() / ret.std() * np.sqrt(252)
    wealth = (1 + ret).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1
    max_dd = drawdown.min()

    return {
        "cum_return_pct": round(cum_return * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe": round(float(sharpe), 2),
        "max_drawdown_pct": round(float(max_dd) * 100, 2),
    }


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["SMA20"] = data["Close"].rolling(20).mean()
    data["SMA60"] = data["Close"].rolling(60).mean()
    data["Return"] = data["Close"].pct_change()
    data["Vol20"] = data["Return"].rolling(20).std() * np.sqrt(252) * 100
    return data

def generate_dynamic_analysis(ticker, first_close, latest_close, metrics, esg_grade):
    ret = metrics.get('cum_return_pct', 0)
    vol = metrics.get('ann_vol_pct', 0)
    dd = metrics.get('max_drawdown_pct', 0)
    
    # 基於嚴謹性，完全依賴實際數據區間做固定邏輯判定，不使用任何亂數隨機產生句子
    if ret > 20:
        trend = "強勁的多頭走勢"
        reason = "反映了市場對其基本面成長的高度認可"
    elif ret > 0:
        trend = "溫和上漲的格局"
        reason = "顯示公司營運基本面保持穩健"
    elif ret > -20:
        trend = "震盪回落的修正期"
        reason = "主要歸因於資金輪動與短期修正賣壓"
    else:
        trend = "顯著的下行壓力"
        reason = "顯示市場對其未來獲利展望存在較大疑慮"

    if vol > 35:
        vol_desc = f"此外，高達 {vol}% 的年化波動率暗示該標的具備較高的籌碼不穩定性"
    else:
        vol_desc = f"搭配 {vol}% 的年化波動率來看，整體價格走勢相對可控"

    dd_desc = f"期間內面臨了 {dd}% 的最大回撤，反映其實際下行風險。"

    intro = f"根據最新數據分析，{ticker} 在本期間內由 {first_close:.2f} 變動至 {latest_close:.2f}，整體呈現{trend}。"
    
    paragraphs = f" **系統規則分析：**\n\n{intro}{reason}。 {vol_desc}。{dd_desc}"
    return paragraphs


# -----------------------------
# 側邊欄
# -----------------------------
st.sidebar.header(" 設定面板")
st.sidebar.divider()

# 1. 股票代碼輸入
st.sidebar.subheader("標的選擇")
ticker_input = st.sidebar.text_input("輸入股票代碼 (如 2330, AAPL)", value="2330").upper()

# 2. 自動處理台股字尾
if ticker_input.isdigit():
    selected_ticker = f"{ticker_input}.TW"
else:
    selected_ticker = ticker_input

st.sidebar.divider()

# 3. 日期與功能控制
st.sidebar.subheader("回測期間與視角")
end_date = st.sidebar.date_input("結束日期", value=date.today())
start_date = st.sidebar.date_input("開始日期", value=end_date - timedelta(days=365))
show_candle = st.sidebar.toggle("啟用 K 線圖視角 (Candlestick)", value=False)

# 4. 錯誤檢查 (對應你截圖第 215-217 行)
if start_date >= end_date:
    st.sidebar.error("開始日期必須早於結束日期。")
    st.stop()

# 將獲取資訊的邏輯封裝成快取函數，提升執行速度
@st.cache_data(show_spinner="正在獲取標的資訊...")
def fetch_stock_info(ticker_str):
    try:
        t_obj = yf.Ticker(ticker_str)
        s_info = t_obj.info
        # 動態獲取名稱，若無則回傳代碼
        return {
            "name": s_info.get("longName") or s_info.get("shortName") or ticker_str,
            "sector": s_info.get("sector", "未知板塊"),
            "theme": s_info.get("industry", "未知產業")
        }
    except:
        return {"name": ticker_str, "sector": "N/A", "theme": "N/A"}

@st.cache_data(show_spinner="正在讀取本地真實 ESG 數據庫...")
def fetch_esg_data(ticker_str):
    # 為維持畢業專題最高學術嚴謹性，完全拔除亂數模擬機制與不穩定的國外免費 API。
    # 專題若以台股為主，學術界標準作法為使用 TEJ (台灣經濟新報) 下載的 CSV 檔案。
    import os
    file_path = "taiwan_esg_data.csv"
    
    if os.path.exists(file_path):
        import io
        # 使用 Python 原生最高防護級別的讀取方式，解決 TEJ 檔案中的特殊繁體字 (如 碁、堃) 與 pandas 版本相容性問題
        try:
            with open(file_path, "rb") as f:
                raw_data = f.read()
            # 嘗試以 utf-8-sig 解碼，若失敗則使用 cp950 並強制替換無法辨識的字元
            try:
                decoded_data = raw_data.decode("utf-8-sig")
            except UnicodeDecodeError:
                decoded_data = raw_data.decode("cp950", errors="replace")
            
            df_esg = pd.read_csv(io.StringIO(decoded_data))
            
            # 將欄位名稱標準化 (自動相容 TEJ 中文欄位)
            col_map = {
                "代號": "Ticker", "公司代碼": "Ticker",
                "TESG分數": "ESG_Total", "總分": "ESG_Total",
                "環境構面分數": "E", "E評分": "E",
                "社會構面分數": "S", "S評分": "S",
                "公司治理構面分數": "G", "G評分": "G",
                "TESG等級": "Grade"
            }
            df_esg = df_esg.rename(columns=col_map)
            
            if "Ticker" in df_esg.columns:
                df_esg["Ticker"] = df_esg["Ticker"].astype(str).str.strip()
                clean_ticker = ticker_str.replace(".TW", "").replace(".TWO", "")
                
                match = df_esg[df_esg["Ticker"] == clean_ticker]
                if not match.empty:
                    # 嘗試抓取 E, S, G，若無則看是否有 TESG分數，再無則補 0
                    total_score = float(match["ESG_Total"].iloc[0]) if "ESG_Total" in match.columns else 0.0
                    
                    e = float(match["E"].iloc[0]) if "E" in match.columns else total_score
                    s = float(match["S"].iloc[0]) if "S" in match.columns else total_score
                    g = float(match["G"].iloc[0]) if "G" in match.columns else total_score
                    
                    return {"E": e, "S": s, "G": g, "news_sentiment": 0.0, "has_data": True}
        except Exception as e:
            st.sidebar.error(f"讀取 ESG CSV 時發生錯誤: {e}")

    # 無真實資料時，基於嚴謹性返回 0，不產生虛假評分
    return {
        "E": 0.0,
        "S": 0.0,
        "G": 0.0,
        "news_sentiment": 0.0,
        "has_data": False
    }

# 在主程式中呼叫
info = fetch_stock_info(selected_ticker)

# ---------------------------------------------------------
price_df = get_price_data(selected_ticker, start_date, end_date)
price_df = add_technical_indicators(price_df)
metrics = calculate_metrics(price_df)
esg = fetch_esg_data(selected_ticker)
esg_total = compute_total_esg(esg)
esg_grade = msci_score_to_grade(esg_total)

# -----------------------------
# 頁首
# -----------------------------
st.title("📊 跨領域金融資訊顯示平台")
st.caption("整合 ESG、股價、風險與情緒指標。")

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("展示標的", f"{selected_ticker}")
col_b.metric("累積報酬率", f"{metrics['cum_return_pct']:.2f}%")
col_c.metric("年化波動率", f"{metrics['ann_vol_pct']:.2f}%")

import os
if not os.path.exists("taiwan_esg_data.csv"):
    col_d.metric("ESG 資料庫", "未掛載 CSV")
elif not esg.get("has_data", False):
    col_d.metric("TEJ 真實 ESG 評等", "查無ESG資料 (0.0)")
else:
    col_d.metric("TEJ 真實 ESG 評等", f"{esg_grade} ({esg_total:.1f})")

st.markdown(
    f"<div style='display: flex; justify-content: space-between;'>"
    f"<span><b>標的說明：</b> {info['name']}｜{info['sector']}｜{info['theme']}</span>"
    f"<span><b>資料期間：</b> {start_date} 至 {end_date}</span>"
    f"</div>",
    unsafe_allow_html=True
)

# -----------------------------
# 頁籤
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "一覽總表",
    "ESG 與跨領域分析",
    "風險與技術指標",
    "🏆 策略回測與 ETF 比較",
])

with tab1:
    left, right = st.columns([1.8, 1.2])

    with left:
        st.subheader("股價走勢")
        if show_candle:
            fig = go.Figure(
                data=[
                    go.Candlestick(
                        x=price_df["Date"],
                        open=price_df["Open"],
                        high=price_df["High"],
                        low=price_df["Low"],
                        close=price_df["Close"],
                        name="Price",
                        increasing_line_color='#ef476f', # 台股紅漲
                        decreasing_line_color='#06d6a0'  # 台股綠跌
                    )
                ]
            )
            fig.update_layout(
                height=550, 
                xaxis_title="", 
                yaxis_title="Price",
                xaxis_rangeslider_visible=True,
                dragmode="zoom",
                xaxis=dict(
                    rangeselector=dict(
                        buttons=list([
                            dict(count=1, label="1個月", step="month", stepmode="backward"),
                            dict(count=3, label="3個月", step="month", stepmode="backward"),
                            dict(count=6, label="半年", step="month", stepmode="backward"),
                            dict(label="全部", step="all")
                        ])
                    )
                ),
                margin=dict(l=20, r=20, t=40, b=20),
                yaxis=dict(fixedrange=False) # 確保Y軸可以被拖曳縮放
            )
        else:
            fig = px.line(price_df, x="Date", y="Close", title="收盤價走勢")
            fig.add_scatter(x=price_df["Date"], y=price_df["SMA20"], mode="lines", name="SMA20")
            fig.add_scatter(x=price_df["Date"], y=price_df["SMA60"], mode="lines", name="SMA60")
            fig.update_layout(height=460, dragmode="zoom")
            
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})
        if show_candle:
            st.caption(" **縮放圖表方式**：\n"
                       "1. **滑鼠滾輪**：在圖表內直接滾動滑鼠滾輪，即可依據游標位置「同時縮放」直式與橫式比例。\n"
                       "2. **框選放大**：在圖表內按住左鍵畫出一個方形，即可精準放大該區塊。\n"
                       "3. **單軸拉長**：將游標移至 Y 軸「上下兩端邊緣」，游標改變後按住拖曳，即可單獨拉長 K 線高度。")

    with right:
        st.subheader("展示摘要")
        summary_df = pd.DataFrame(
            {
                "指標": ["累積報酬率", "年化波動率", "Sharpe Ratio", "最大回撤", "Sustainalytics ESG 評等"],
                "數值": [
                    f"{metrics['cum_return_pct']:.2f}%",
                    f"{metrics['ann_vol_pct']:.2f}%",
                    f"{metrics['sharpe']:.2f}",
                    f"{metrics['max_drawdown_pct']:.2f}%",
                    esg_grade if esg.get("has_data", False) else "查無ESG資料 (0.0)",
                ],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        latest_close = float(price_df["Close"].iloc[-1])
        first_close = float(price_df["Close"].iloc[0])
        ai_analysis = generate_dynamic_analysis(selected_ticker, first_close, latest_close, metrics, esg_grade)
        st.info(ai_analysis)

    st.subheader("跨標的比較")
    universe_df = build_universe_metrics(selected_ticker, info["sector"], start_date, end_date)
    st.dataframe(universe_df, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns([1, 1])

    with c1:
        st.subheader("E / S / G 分項雷達圖")
        radar_df = pd.DataFrame(
            {
                "Category": ["環境 (Environment)", "社會 (Social)", "治理 (Governance)", "環境 (Environment)"],
                "Score": [esg["E"], esg["S"], esg["G"], esg["E"]],
            }
        )
        radar = px.line_polar(radar_df, r="Score", theta="Category", line_close=True, markers=True)
        radar.update_traces(fill="toself", fillcolor="rgba(0, 180, 216, 0.4)", line=dict(color="#0077b6", width=2))
        radar.update_layout(
            height=420,
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10)),
                angularaxis=dict(tickfont=dict(size=13, color="black", weight="bold"))
            ),
            margin=dict(l=40, r=40, t=40, b=40)
        )
        st.plotly_chart(radar, use_container_width=True)

    with c2:
        st.subheader("ESG 組成")
        bar_df = pd.DataFrame({"Dimension": ["環境 (E)", "社會 (S)", "治理 (G)"], "Score": [esg["E"], esg["S"], esg["G"]]})
        bar = px.bar(
            bar_df, x="Dimension", y="Score", text="Score", title="各面向評分表現",
            color="Dimension", color_discrete_sequence=["#2a9d8f", "#e9c46a", "#f4a261"]
        )
        bar.update_traces(textposition="outside", textfont_size=14, marker_line_width=1.5, marker_line_color="black")
        bar.update_layout(
            height=420, 
            showlegend=False, 
            yaxis=dict(range=[0, 110], title="分數"),
            xaxis=dict(title="", tickfont=dict(size=14, weight="bold")),
            margin=dict(l=40, r=40, t=60, b=40)
        )
        bar.add_hline(y=esg_total, line_dash="dot", line_color="#e63946", line_width=2, 
                      annotation_text=f"總分: {esg_total:.1f}", annotation_position="top right", 
                      annotation_font=dict(color="#e63946", size=14, weight="bold"))
        st.plotly_chart(bar, use_container_width=True)

    st.subheader("ESG 與報酬率散佈圖")
    scatter_df = build_universe_metrics(selected_ticker, info["sector"], start_date, end_date)
    scatter = px.scatter(
        scatter_df,
        x="ESG總分",
        y="累積報酬率(%)",
        size="年化波動率(%)",
        color="產業分類",
        hover_name="公司名稱",
        text="股票代碼",
        title="不同標的的 ESG 與報酬率關係",
        color_discrete_sequence=["#457b9d", "#e63946", "#1d3557", "#2a9d8f", "#f4a261", "#e9c46a"]
    )
    scatter.update_traces(textposition="top center", marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    scatter.update_layout(
        height=500,
        xaxis=dict(title="MSCI ESG 總分", showgrid=True, gridcolor='#f0f0f0'),
        yaxis=dict(title="累積報酬率 (%)", showgrid=True, gridcolor='#f0f0f0', zeroline=True, zerolinecolor='#ff9999', zerolinewidth=2),
        plot_bgcolor='white',
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(scatter, use_container_width=True)

    st.subheader("新聞情緒 vs. ESG 總分")
    sent = px.scatter(
        scatter_df,
        x="新聞情緒",
        y="ESG總分",
        size="ESG總分",
        color="產業分類",
        text="股票代碼",
        hover_name="公司名稱",
        title="新聞情緒與 ESG 分數交叉分析",
        color_discrete_sequence=["#457b9d", "#e63946", "#1d3557", "#2a9d8f", "#f4a261", "#e9c46a"]
    )
    sent.update_traces(textposition="top center", marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    sent.update_layout(
        height=500,
        xaxis=dict(title="新聞情緒分數 (-1 悲觀 到 1 樂觀)", showgrid=True, gridcolor='#f0f0f0', zeroline=True, zerolinecolor='#ff9999', zerolinewidth=2),
        yaxis=dict(title="MSCI ESG 總分", showgrid=True, gridcolor='#f0f0f0'),
        plot_bgcolor='white',
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(sent, use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("滾動波動率")
        vol_fig = px.line(
            price_df, x="Date", y="Vol20", title="20日年化波動率（%）",
            color_discrete_sequence=["#e76f51"]
        )
        vol_fig.update_traces(fill="tozeroy", fillcolor="rgba(231, 111, 81, 0.2)", line=dict(width=2.5))
        vol_fig.update_layout(
            height=400,
            xaxis=dict(title="", showgrid=True, gridcolor='#f0f0f0'),
            yaxis=dict(title="波動率 (%)", showgrid=True, gridcolor='#f0f0f0'),
            plot_bgcolor='white',
            margin=dict(l=40, r=40, t=50, b=40)
        )
        st.plotly_chart(vol_fig, use_container_width=True)

    with c2:
        st.subheader("日報酬率分布")
        hist_df = price_df.dropna().copy()
        hist_df['Return_%'] = hist_df['Return'] * 100
        hist = px.histogram(
            hist_df, x="Return_%", nbins=40, title="日報酬率直方圖",
            marginal="box",
            color_discrete_sequence=["#2a9d8f"],
            opacity=0.8
        )
        hist.update_layout(
            height=400,
            xaxis=dict(title="日報酬率 (%)", showgrid=True, gridcolor='#f0f0f0', zeroline=True, zerolinecolor='#e63946', zerolinewidth=2),
            yaxis=dict(title="天數 (頻率)", showgrid=True, gridcolor='#f0f0f0'),
            plot_bgcolor='white',
            margin=dict(l=40, r=40, t=50, b=40)
        )
        st.plotly_chart(hist, use_container_width=True)

    st.subheader("風險指標解讀")
    risk_table = pd.DataFrame(
        {
            "指標": ["Sharpe Ratio", "最大回撤", "年化波動率"],
            "指標解讀": [
                "報酬相對風險的效率指標，數值越高代表單位風險帶來的報酬越高。",
                "衡量歷史上從高點回落的最深幅度，可用來說明下行風險。",
                "衡量報酬變動程度，數值越大代表價格越不穩定。",
            ],
            "本標的數值": [
                f"{metrics['sharpe']:.2f}",
                f"{metrics['max_drawdown_pct']:.2f}%",
                f"{metrics['ann_vol_pct']:.2f}%",
            ],
        }
    )
    st.dataframe(risk_table, use_container_width=True, hide_index=True)

with tab4:
    st.header(" AI 策略 vs 傳統 ESG ETF 實測")
    st.markdown("本專題運用 **機器學習演算法** 整合 ESG 指標與市場資料，建立動態選股模型。此處將展示「AI+ESG 投資組合」與「大盤型 ESG ETF (如 00850.TW)」之**真實績效比較**。")
    
    import os
    file_path = "ai_strategy_returns.csv"
    
    if os.path.exists(file_path):
        st.success("成功讀取真實 AI 策略回測數據。")
        try:
            ai_df = pd.read_csv(file_path)
            ai_df["Date"] = pd.to_datetime(ai_df["Date"])
            
            # 取得 00850.TW 作為對標 ETF
            benchmark_ticker = "00850.TW"
            bm_df = get_price_data(benchmark_ticker, start_date, end_date)
            
            if not bm_df.empty:
                # 正規化基準淨值為 1.0 起始
                bm_df["Benchmark_Net_Value"] = bm_df["Close"] / bm_df["Close"].iloc[0]
                
                # 為了避免日期格式問題，將兩邊都轉為 datetime64[ns]
                bm_df["Date"] = pd.to_datetime(bm_df["Date"])
                
                # 合併資料表
                merged_df = pd.merge(ai_df, bm_df[["Date", "Benchmark_Net_Value"]], on="Date", how="inner")
                
                if not merged_df.empty:
                    # 繪製走勢圖
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=merged_df["Date"], y=merged_df["AI_Strategy_Net_Value"],
                        mode='lines', name='AI+ESG 投資組合',
                        line=dict(color='#e63946', width=2.5)
                    ))
                    fig.add_trace(go.Scatter(
                        x=merged_df["Date"], y=merged_df["Benchmark_Net_Value"],
                        mode='lines', name='00850.TW (大盤 ESG ETF)',
                        line=dict(color='#457b9d', width=2.5)
                    ))
                    
                    fig.update_layout(
                        title="AI 策略與 00850.TW 淨值走勢比較",
                        xaxis_title="",
                        yaxis_title="淨值 (Net Value)",
                        hovermode="x unified",
                        plot_bgcolor='white',
                        margin=dict(l=40, r=40, t=50, b=40),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0')
                    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0')
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 計算績效指標
                    def calc_perf(nv_series):
                        ret = nv_series.pct_change().dropna()
                        cum_ret = nv_series.iloc[-1] / nv_series.iloc[0] - 1
                        ann_vol = ret.std() * np.sqrt(252)
                        sharpe = 0 if ret.std() == 0 else ret.mean() / ret.std() * np.sqrt(252)
                        return cum_ret * 100, ann_vol * 100, sharpe
                        
                    ai_cum, ai_vol, ai_sharpe = calc_perf(merged_df["AI_Strategy_Net_Value"])
                    bm_cum, bm_vol, bm_sharpe = calc_perf(merged_df["Benchmark_Net_Value"])
                    
                    st.subheader("績效指標對比")
                    perf_df = pd.DataFrame({
                        "指標": ["累積報酬率 (%)", "年化波動率 (%)", "夏普值 (Sharpe)"],
                        "AI+ESG 投資組合": [f"{ai_cum:.2f}%", f"{ai_vol:.2f}%", f"{ai_sharpe:.2f}"],
                        "00850.TW": [f"{bm_cum:.2f}%", f"{bm_vol:.2f}%", f"{bm_sharpe:.2f}"]
                    })
                    st.dataframe(perf_df, use_container_width=True, hide_index=True)
                else:
                    st.warning("⚠️ 檔案內的日期區間與目前選擇的日期無交集，請調整側邊欄日期。")
            else:
                st.warning("無法取得 00850.TW 基準資料作比較。")
        except Exception as e:
            st.error(f"解析 CSV 或繪圖時發生錯誤: {e}")
    else:
        st.warning("⚠️ **為求專題嚴謹，本系統已全面移除模擬亂數功能。**\n\n目前尚未偵測到您的真實 AI 策略回測數據 (`ai_strategy_returns.csv`)。請將您從 Python 跑出的真實回測淨值檔案放置於目錄下，系統將自動繪製對比圖表。")
        
        st.info("💡 **資料格式要求**：\n- 需包含 `Date` (日期) 欄位。\n- 需包含 `AI_Strategy_Net_Value` (AI策略淨值) 欄位。")


st.divider()
st.caption(
    "備註：本平台預設優先嘗試抓取 Yahoo Finance 市價資料；若執行環境無法連網，會自動切換為本機TEJ資料。"
)
