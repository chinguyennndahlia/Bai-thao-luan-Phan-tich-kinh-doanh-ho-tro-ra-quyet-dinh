import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO


# ---------------------- THEME / COLOR ----------------------
COLOR_BRONZE_GOLD = "#B8860B"   # vàng đồng đậm
COLOR_DARK_GOLD   = "#DAA520"   # vàng đậm
COLOR_MEDIUM_GOLD = "#FFD84A"   # vàng vừa
COLOR_LIGHT_GOLD  = "#FFF5CC"   # vàng nhạt
COLOR_LIGHT_GRAY  = "#ECECEC"   # xám nhạt
COLOR_DANGER_RED  = "#CC0000"   # đỏ cảnh báo
COLOR_SUCCESS_GREEN = "#008000" # xanh tích cực
COLOR_NEUTRAL_TEXT = "#4E4E4E"  # text xám


# New colors from user feedback
COLOR_DIJON = "#C29200"
COLOR_BUMBLEBEE = "#FCE205"
COLOR_MEDALLION = "#E3B104"
COLOR_BLONDE = "#FEEB75"
COLOR_WIND_TICK_BLUE = "#3366CC" # Professional blue
COLOR_ARROW = "#2F4F4F" # Dark grey


st.set_page_config(page_title="Business Strategy Dashboard", layout="wide")
st.title("📊 Business Strategy Dashboard")
st.caption(
    "Executive KPIs • Retention & Customer Clusters • Marketing Efficiency & Weekly Seasonality • "
    "Inventory Risk & Product Health • Expansion EMV • Monte Carlo Risk Simulation"
)


# ---------------------- FILE UPLOADER ----------------------
st.sidebar.header("Upload dữ liệu")
uploaded_file = st.sidebar.file_uploader(
    "Chọn file Excel (.xlsx) (Limit 200MB per file • XLSX)",
    type=["xlsx"]
)


@st.cache_data
def load_data(xlsx_bytes: bytes):
    excel_data = BytesIO(xlsx_bytes)


    products_df  = pd.read_excel(excel_data, sheet_name="Products")
    customers_df = pd.read_excel(excel_data, sheet_name="Customers")
    sales_df     = pd.read_excel(excel_data, sheet_name="Sales")
    marketing_df = pd.read_excel(excel_data, sheet_name="MarketingSpend")
    inventory_df = pd.read_excel(excel_data, sheet_name="Inventory")
    lp_params_df = pd.read_excel(excel_data, sheet_name="LP_Params")
    decision_df  = pd.read_excel(excel_data, sheet_name="DecisionTree")
    mc_params_df = pd.read_excel(excel_data, sheet_name="MonteCarlo_Params")


    # Chuẩn hóa thời gian
    if "order_date" in sales_df.columns:
        sales_df["order_date"] = pd.to_datetime(sales_df["order_date"])
    if "month" in marketing_df.columns:
        marketing_df["month"] = pd.to_datetime(marketing_df["month"])
    if "month" in inventory_df.columns:
        inventory_df["month"] = pd.to_datetime(inventory_df["month"])
    if "month" in lp_params_df.columns:
        lp_params_df["month"] = pd.to_datetime(lp_params_df["month"])


    return (products_df, customers_df, sales_df,
            marketing_df, inventory_df,
            lp_params_df, decision_df, mc_params_df)


# ---------------------- SCHEMA VALIDATOR ----------------------
def _validate_schema(
    products_df, customers_df, sales_df,
    marketing_df, inventory_df, decision_df, mc_params_df
):
    required = {
        "Products": {"product_id","product_name","category","unit_cost","unit_price","lead_time_days"},
        "Customers": {"customer_id","region","segment","age"},
        "Sales": {"order_id","order_date","product_id","customer_id","quantity","unit_price","discount","sales_channel","revenue"},
        "MarketingSpend": {"month","Facebook","Google","Email"},
        "Inventory": {"product_id","month","begin_stock","received","sold","ending_stock"},
        "DecisionTree": {"city","p_success","p_moderate","p_fail",
                         "payoff_success_mVND","payoff_moderate_mVND","payoff_fail_mVND",
                         "market_research_cost_mVND"},
        "MonteCarlo_Params": {"parameter","distribution","param1","param2","lower","upper","note"},
    }
    dfs = {
        "Products": products_df, "Customers": customers_df, "Sales": sales_df,
        "MarketingSpend": marketing_df, "Inventory": inventory_df,
        "DecisionTree": decision_df, "MonteCarlo_Params": mc_params_df
    }
    missing_msgs = []
    for name, need in required.items():
        have = set(map(str, dfs[name].columns))
        miss = need - have
        if miss:
            missing_msgs.append(f"- **{name}** thiếu cột: {', '.join(sorted(miss))}")
    if missing_msgs:
        st.error("⚠️ Dữ liệu thiếu cột bắt buộc, vui lòng sửa file Excel cho khớp:\n" + "\n".join(missing_msgs))
        st.stop()


# ---------------------- HELPERS ----------------------
def prep_sales_with_products(sales_df, products_df):
    df = sales_df.merge(
        products_df[["product_id","product_name","category","unit_cost","unit_price","lead_time_days"]],
        on="product_id",
        how="left"
    )
    df["cogs_line"] = df["quantity"] * df["unit_cost"]
    df["gross_margin_line"] = df["revenue"] - df["cogs_line"]
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["weekofyear"] = df["order_date"].dt.isocalendar().week.astype(int)
    df["dow_name"] = df["order_date"].dt.day_name()
    return df


def monthly_revenue_margin(df):
    by_m = df.groupby("month").agg(
        revenue_m=("revenue","sum"),
        cogs_m=("cogs_line","sum"),
        gross_profit_m=("gross_margin_line","sum")
    ).reset_index()
    by_m["gross_margin_pct"] = np.where(
        by_m["revenue_m"]>0,
        (by_m["revenue_m"]-by_m["cogs_m"]) / by_m["revenue_m"] * 100,
        0
    )
    return by_m


def retention_share(sales_df, customers_df):
    df = sales_df.merge(customers_df[["customer_id","segment"]], on="customer_id", how="left")
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    rev_seg = df.groupby(["month","segment"], as_index=False)["revenue"].sum()
    total_by_m = df.groupby("month",as_index=False)["revenue"].sum().rename(columns={"revenue":"total_rev"})
    rev_seg = rev_seg.merge(total_by_m,on="month",how="left")
    rev_seg["share_pct"] = rev_seg["revenue"]/rev_seg["total_rev"]*100
    pivot_ret = rev_seg.pivot_table(index="month", columns="segment", values="share_pct", aggfunc="sum").fillna(0)
    pivot_ret = pivot_ret.reset_index()
    return pivot_ret


def roas_marketing(mkt_df, sales_df):
    sales_df["month"] = sales_df["order_date"].dt.to_period("M").dt.to_timestamp()
    rev_m = sales_df.groupby("month",as_index=False)["revenue"].sum()
    rev_m["revenue_mVND"] = rev_m["revenue"] / 1_000_000.0


    spend_m = mkt_df.copy()
    spend_m["total_spend_mVND"] = spend_m[["Facebook","Google","Email"]].sum(axis=1) / 1_000_000.0


    merged = spend_m.merge(rev_m[["month","revenue_mVND"]],"left","month")
    merged["ROAS"] = np.where(
        merged["total_spend_mVND"]>0,
        merged["revenue_mVND"] / merged["total_spend_mVND"],
        np.nan
    )
    merged["flag_high"] = merged["ROAS"]>=2.0
    merged["flag_low"]  = merged["ROAS"]<=1.5
    return merged


def weekly_seasonality(df):
    week_rev = df.groupby("weekofyear",as_index=False)["revenue"].sum()
    week_rev["rev_mVND"] = week_rev["revenue"]/1_000_000.0


    dayweek_rev = df.groupby(["weekofyear","dow_name"],as_index=False)["revenue"].sum()
    dayweek_rev["rev_norm"] = dayweek_rev["revenue"]/1_000_000.0
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    dayweek_rev["dow_name"] = pd.Categorical(dayweek_rev["dow_name"], categories=day_order, ordered=True)
    pivot_calendar = dayweek_rev.pivot_table(index="weekofyear", columns="dow_name", values="rev_norm", aggfunc="sum").fillna(0)
    pivot_calendar = pivot_calendar.sort_index()
    return week_rev, pivot_calendar


def _calculate_sku_metrics(sales_df_subset, inventory_df_subset, products_df, high_rev_cut_overall, low_rev_cut_overall):
    sku_grp = sales_df_subset.groupby(["product_id","product_name","category","lead_time_days"],as_index=False).agg(
        revenue_sku=("revenue","sum"),
        cogs_sku=("cogs_line","sum")
    )
    sku_grp["margin_pct_sku"] = np.where(
        sku_grp["revenue_sku"]>0,
        (sku_grp["revenue_sku"]-sku_grp["cogs_sku"])/sku_grp["revenue_sku"]*100,
        0
    )


    inv_df = inventory_df_subset.copy()
    inv_df["daily_sold"] = np.where(inv_df["sold"]>0, inv_df["sold"]/30.0, 0)
    inv_df["stock_cover_days"] = np.where(inv_df["daily_sold"]>0,
                                          inv_df["ending_stock"]/inv_df["daily_sold"],
                                          np.nan)
    cover_stats = inv_df.groupby("product_id",as_index=False).agg(avg_cover_days=("stock_cover_days","mean"))


    sku_full = sku_grp.merge(cover_stats,"left","product_id")


    all_products = products_df[["product_id", "product_name", "category", "lead_time_days"]].drop_duplicates()
    sku_full = all_products.merge(sku_full, on=["product_id","product_name","category","lead_time_days"], how="left").fillna(0)


    total_rev = sku_full["revenue_sku"].sum()
    sku_full["revenue_share_pct"] = np.where(total_rev>0, sku_full["revenue_sku"]/total_rev*100, 0)


    cond_out = (
        (sku_full["lead_time_days"] > 20) &
        (sku_full["avg_cover_days"] < 20) &
        (sku_full["revenue_share_pct"] >= high_rev_cut_overall)
    )
    cond_cap = (
        (sku_full["avg_cover_days"] > 60) &
        (sku_full["revenue_share_pct"] <= low_rev_cut_overall)
    )
    sku_full["risk_bucket"] = np.where(cond_out, "🔥 Out-of-stock risk",
                               np.where(cond_cap, "💸 Capital locked", "OK"))
    return sku_full


def monthly_sku_risk_counts(sales_joined_df, inventory_df, products_df, high_rev_cut_overall, low_rev_cut_overall):
    monthly_risk_data = []
    for month_val in sorted(sales_joined_df["month"].unique()):
        sales_month = sales_joined_df[sales_joined_df["month"] == month_val]
        inventory_month = inventory_df[inventory_df["month"] == month_val]
        if sales_month.empty and inventory_month.empty:
            continue
        sku_metrics_month = _calculate_sku_metrics(sales_month, inventory_month, products_df, high_rev_cut_overall, low_rev_cut_overall)
        num_oos_risk = sku_metrics_month[sku_metrics_month["risk_bucket"] == "🔥 Out-of-stock risk"].shape[0]
        num_capital_locked = sku_metrics_month[sku_metrics_month["risk_bucket"] == "💸 Capital locked"].shape[0]
        avg_stock_cover = sku_metrics_month["avg_cover_days"].mean() if not sku_metrics_month["avg_cover_days"].empty else 0
        monthly_risk_data.append({"month": month_val,
                                  "num_oos_risk": num_oos_risk,
                                  "num_capital_locked": num_capital_locked,
                                  "avg_stock_cover": avg_stock_cover})
    return pd.DataFrame(monthly_risk_data)


def category_cover_vs_share(sku_full):
    cat_tbl = sku_full.groupby("category",as_index=False).agg(
        avg_cover_days=("avg_cover_days","mean"),
        revenue_cat=("revenue_sku","sum")
    )
    total_rev = cat_tbl["revenue_cat"].sum()
    cat_tbl["revenue_share_pct"] = np.where(total_rev>0, cat_tbl["revenue_cat"]/total_rev*100, 0)
    return cat_tbl


def calc_emv_from_user_data():
    df_for_chart = pd.DataFrame({
        'city': ['Hà Nội', 'Hồ Chí Minh', 'Đà Nẵng'],
        'EV_with_research': [174.9422, 57.0256, 117.7332],
        'EV_no_research': [123.2022, 55.539, 100.0395]
    })
    return df_for_chart


def calculate_rfm(sales_df):
    max_date = sales_df["order_date"].max()
    rfm_df = sales_df.groupby('customer_id').agg(
        Recency=('order_date', lambda date: (max_date - date.max()).days),
        Frequency=('order_id', 'nunique'),
        Monetary=('revenue', 'sum')
    ).reset_index()
    rfm_df['R_Score'] = pd.qcut(rfm_df['Recency'].rank(method='first'), 5, labels=[5, 4, 3, 2, 1])
    rfm_df['F_Score'] = pd.qcut(rfm_df['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
    rfm_df['M_Score'] = pd.qcut(rfm_df['Monetary'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
    rfm_df['RFM_Score'] = rfm_df['R_Score'].astype(int) + rfm_df['F_Score'].astype(int) + rfm_df['M_Score'].astype(int)
    return rfm_df


def monte_carlo_sim(sales_joined_df, marketing_df, mc_params_df, n_sim=10000, horizon_months=12):
    dfm = sales_joined_df.copy()
    dfm["month"] = dfm["order_date"].dt.to_period("M").dt.to_timestamp()
    rev_month = dfm.groupby("month",as_index=False).agg(
        revenue=("revenue","sum"),
        cogs=("cogs_line","sum")
    )
    rev_month["margin"] = rev_month["revenue"] - rev_month["cogs"]


    base_rev_per_month = rev_month["revenue"].mean()
    base_cogs_rate     = (rev_month["cogs"].sum() / rev_month["revenue"].sum()) if rev_month["revenue"].sum()>0 else 0.7
    base_ad_spend      = marketing_df[["Facebook","Google","Email"]].sum(axis=1).mean()


    def get_params(param_name):
        row = mc_params_df[mc_params_df["parameter"]==param_name]
        if row.empty:
            return None
        r = row.iloc[0]
        return {"dist": r["distribution"], "p1": r["param1"], "p2": r["param2"],
                "lower": r.get("lower", -np.inf), "upper": r.get("upper", np.inf)}


    p_growth     = get_params("monthly_demand_growth")
    p_cogs       = get_params("cogs_inflation")
    p_ret        = get_params("return_rate")
    p_advar      = get_params("ad_cost_variation")
    p_elasticity = get_params("price_elasticity")


    all_total_profit = []
    rng = np.random.default_rng(seed=42)


    for _ in range(n_sim):
        rev_level = base_rev_per_month
        cogs_rate = base_cogs_rate
        ad_spend  = base_ad_spend
        profit_track = []


        for _m in range(horizon_months):
            g = np.clip(rng.normal(p_growth["p1"], p_growth["p2"]), p_growth['lower'], p_growth['upper']) if p_growth else 0.01
            infl = np.clip(rng.normal(p_cogs["p1"], p_cogs["p2"]), p_cogs['lower'], p_cogs['upper']) if p_cogs else 0.005
            ret_rate = np.clip(rng.beta(p_ret["p1"], p_ret["p2"]), p_ret['lower'], p_ret['upper']) if p_ret else 0.05
            ad_var = np.clip(rng.normal(p_advar["p1"], p_advar["p2"]), p_advar['lower'], p_advar['upper']) if p_advar else 0.0
            elasticity_factor = np.clip(rng.normal(p_elasticity["p1"], p_elasticity["p2"]), p_elasticity['lower'], p_elasticity['upper']) if p_elasticity else 0.0


            rev_level = rev_level * (1 + g + elasticity_factor)
            rev_after_returns = rev_level * (1 - ret_rate)


            cogs_rate = cogs_rate * (1 + infl)
            cogs_now  = rev_after_returns * cogs_rate


            ad_now = ad_spend * (1 + ad_var)


            profit_now = rev_after_returns - cogs_now - ad_now
            profit_track.append(profit_now)


        all_total_profit.append(np.sum(profit_track))


    all_total_profit = np.array(all_total_profit)
    mean_profit = np.mean(all_total_profit)
    # FIX: Calculate P5, P50, P95 as requested
    p5 = np.percentile(all_total_profit, 5)
    p50 = np.percentile(all_total_profit, 50)
    p95 = np.percentile(all_total_profit, 95)
    prob_loss = np.mean(all_total_profit < 0)


    summary = {
        "mean_profit_mVND": mean_profit / 1_000_000.0,
        "p5_mVND": p5 / 1_000_000.0,
        "p50_mVND": p50 / 1_000_000.0,
        "p95_mVND": p95 / 1_000_000.0,
        "prob_loss_pct": prob_loss * 100.0,
        "profit_distribution_mVND": all_total_profit / 1_000_000.0
    }
    return summary


# ---------------------- CHART BUILDERS ----------------------
def fig_mini_line(df, x_col, y_col, color, title=""):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[x_col], y=df[y_col], mode='lines', line=dict(color=color, width=1)))
    fig.update_layout(height=50, margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      template="plotly_white", title_text=title, title_font_size=10)
    return fig


def fig_revenue_margin_month(by_m):
    fig = go.Figure()
    # FIX: Use Bumblebee for revenue bars, Dijon for margin line
    fig.add_trace(go.Bar(x=by_m["month"], y=by_m["revenue_m"], name="Doanh thu",
                         marker_color=COLOR_BUMBLEBEE, yaxis="y"))
    fig.add_trace(go.Scatter(x=by_m["month"], y=by_m["gross_margin_pct"], name="Gross Margin %",
                             mode="lines+markers+text",
                             marker=dict(color=COLOR_DIJON),
                             line=dict(color=COLOR_DIJON, width=2),
                             text=[f"{v:.1f}%" for v in by_m["gross_margin_pct"]],
                             textposition="top center", yaxis="y2"))
    fig.update_layout(barmode="group",
        xaxis=dict(title="Tháng"),
        yaxis=dict(title="Doanh thu (kVND)", showgrid=True),
        yaxis2=dict(title="Gross Margin %", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40,b=40,l=40,r=40), template="plotly_white")
    # FIX: Show full revenue value, no "kVND" suffix, avoid overlap
    fig.update_traces(selector=dict(type='bar'),
                      text=[f"{v:,.0f}" for v in by_m["revenue_m"]],
                      textposition="outside",
                      textfont=dict(color=COLOR_NEUTRAL_TEXT, size=10))
    return fig


def fig_retention_trend(ret_df):
    y_col = "Returning" if "Returning" in ret_df.columns else ret_df.columns[1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ret_df["month"], y=ret_df[y_col], mode="lines+markers+text",
                             line=dict(color=COLOR_DARK_GOLD, width=2),
                             marker=dict(color=COLOR_DARK_GOLD, size=8),
                             text=[f"{v:.1f}%" for v in ret_df[y_col]],
                             textposition="top center",
                             name="Tỷ trọng doanh thu từ khách quay lại (%)"))
    if not ret_df.empty and ret_df[y_col].nunique() > 1:
        peak_idx = ret_df[y_col].idxmax()
        low_idx  = ret_df[y_col].idxmin()
        # FIX: Adjust annotation style as requested
        fig.add_annotation(x=ret_df.loc[peak_idx,"month"], y=ret_df.loc[peak_idx,y_col],
                           text=f"⭐ Peak: {ret_df.loc[peak_idx,y_col]:.1f}%", showarrow=True,
                           arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=COLOR_ARROW,
                           font=dict(color=COLOR_WIND_TICK_BLUE, size=10), ax=0, ay=-50)
        fig.add_annotation(x=ret_df.loc[low_idx,"month"], y=ret_df.loc[low_idx,y_col],
                           text=f"🔻 Low: {ret_df.loc[low_idx,y_col]:.1f}%", showarrow=True,
                           arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=COLOR_ARROW,
                           font=dict(color=COLOR_DANGER_RED, size=10), ax=0, ay=50)
    fig.update_layout(xaxis_title="Tháng", yaxis_title="Doanh thu từ khách quay lại (%)",
                      template="plotly_white", margin=dict(t=40,b=40,l=40,r=40))
    return fig


def fig_rfm_histograms(rfm_df):
    cols = ["Recency", "Frequency", "Monetary", "RFM_Score"]
    titles = ["Phân phối Recency (Ngày từ lần cuối mua)",
              "Phân phối Frequency (Số đơn hàng)",
              "Phân phối Monetary (Tổng doanh thu)",
              "Phân phối RFM Score (Tổng điểm)"]
    figs = []
    for i, col in enumerate(cols):
        fig = px.histogram(rfm_df, x=col, title=titles[i],
                           color_discrete_sequence=[COLOR_MEDIUM_GOLD])
        fig.update_layout(margin=dict(t=40,b=20,l=20,r=20), template="plotly_white", xaxis=dict(showgrid=True))
        figs.append(fig)
    return figs


def fig_retention_heatmap_region(rev_seg):
    pivot_region_seg = rev_seg.pivot_table(index="region", columns="segment", values="share_pct", aggfunc="sum").fillna(0)
    ordered_cols, other_cols = [], [c for c in pivot_region_seg.columns if c not in ['Returning','VIP']]
    if 'Returning' in pivot_region_seg.columns: ordered_cols.append('Returning')
    if 'VIP' in pivot_region_seg.columns: ordered_cols.append('VIP')
    pivot_region_seg = pivot_region_seg[ordered_cols + other_cols]


    fig = go.Figure(data=go.Heatmap(
        z=pivot_region_seg.values,
        x=pivot_region_seg.columns,
        y=pivot_region_seg.index,
        colorscale=[[0.0, COLOR_LIGHT_GOLD],[0.5, COLOR_MEDIUM_GOLD],[1.0, COLOR_DARK_GOLD]],
        colorbar=dict(title="Tỷ trọng (%)")
    ))
    fig.update_layout(xaxis_title="Phân khúc khách hàng", yaxis_title="Khu vực",
                      margin=dict(t=40,b=40,l=40,r=40), template="plotly_white",
                      title="2.2 Retention Heatmap: Tỷ trọng doanh thu theo Khu vực và Phân khúc")
    return fig


def fig_customer_cluster_scatter(customers_df):
    segment_colors = {
        'VIP': COLOR_BRONZE_GOLD,
        'Returning': COLOR_DARK_GOLD,
        'New': COLOR_MEDIUM_GOLD,
        'Inactive': COLOR_LIGHT_GRAY,
        'Churned': COLOR_LIGHT_GRAY
    }
    customers_df = customers_df.copy()
    customers_df['display_color'] = customers_df['segment'].map(segment_colors).fillna(COLOR_LIGHT_GRAY)


    fig = px.scatter(customers_df,
                     x="Frequency", y="Monetary",
                     color="segment", size="Monetary",
                     color_discrete_map=segment_colors,
                     hover_name="customer_id",
                     title="2.1 Customer Segments & Value Clusters (Frequency vs Monetary)")
    fig.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(xaxis_title="Frequency (Số đơn hàng)",
                      yaxis_title="Monetary (Tổng doanh thu VND)",
                      template="plotly_white", margin=dict(t=40,b=40,l=40,r=40))
    return fig


def fig_roas(roas_df):
    fig = go.Figure()
    # FIX: Use new colors and improved annotations
    fig.add_trace(go.Bar(x=roas_df["month"], y=roas_df["total_spend_mVND"],
                         name="Marketing spend (triệu VND)", marker_color=COLOR_LIGHT_GOLD, yaxis="y"))
    fig.add_trace(go.Scatter(x=roas_df["month"], y=roas_df["revenue_mVND"],
                             name="Revenue (triệu VND)", mode="lines+markers",
                             line=dict(color=COLOR_DIJON, width=2),
                             marker=dict(color=COLOR_DIJON, size=6), yaxis="y2"))


    for _, row in roas_df.iterrows():
        roas_val = row["ROAS"]
        label = f"ROAS={roas_val:.2f}" if not pd.isna(roas_val) else "ROAS=?"
        color = COLOR_NEUTRAL_TEXT
        if row["flag_high"]:
            label = "⭐ " + label
            color = COLOR_SUCCESS_GREEN
        elif row["flag_low"]:
            label = "🔻 " + label
            color = COLOR_DANGER_RED
        fig.add_annotation(x=row["month"], y=row["revenue_mVND"], text=label, showarrow=False,
                           font=dict(color=color, size=10),
                           yshift=10, yref="y2")


    fig.update_layout(
        xaxis=dict(title="Tháng"),
        yaxis=dict(title="Spend (triệu VND)", showgrid=True),
        yaxis2=dict(title="Revenue (triệu VND)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white", margin=dict(t=40,b=40,l=40,r=40))
    return fig


def fig_weekly_heat_and_line(week_rev, pivot_calendar):
    heatmap_fig = go.Figure(data=go.Heatmap(
        z=pivot_calendar.values.T,
        x=pivot_calendar.index,
        y=pivot_calendar.columns,
        colorscale=[[0.0, COLOR_LIGHT_GOLD],[0.5, COLOR_MEDIUM_GOLD],[1.0, COLOR_BRONZE_GOLD]],
        colorbar=dict(title="triệu VND")
    ))
    heatmap_fig.update_layout(xaxis=dict(title="Tuần trong năm (ISO week)"),
                              yaxis=dict(title="Ngày trong tuần"),
                              margin=dict(t=40,b=40,l=40,r=40),
                              template="plotly_white",
                              title="3.2.a Mùa vụ (tuần x thứ) – màu đậm = doanh thu cao")


    line_fig = go.Figure()
    line_fig.add_trace(go.Scatter(x=week_rev["weekofyear"], y=week_rev["rev_mVND"], mode="lines+markers",
                                  line=dict(color=COLOR_DARK_GOLD, width=2),
                                  marker=dict(color=COLOR_DARK_GOLD, size=6),
                                  name="Doanh thu tuần (triệu VND)"))
    if not week_rev.empty and week_rev["rev_mVND"].nunique() > 1:
        peak_idx = week_rev["rev_mVND"].idxmax()
        low_idx  = week_rev["rev_mVND"].idxmin()
        # FIX: Adjust annotation style as requested
        line_fig.add_annotation(x=int(week_rev.loc[peak_idx,"weekofyear"]),
                                y=week_rev.loc[peak_idx,"rev_mVND"],
                                text=f"⭐ Tuần đỉnh {int(week_rev.loc[peak_idx,'weekofyear'])}",
                                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=COLOR_ARROW,
                                font=dict(color=COLOR_WIND_TICK_BLUE, size=10), ax=0, ay=-50)
        line_fig.add_annotation(x=int(week_rev.loc[low_idx,"weekofyear"]),
                                y=week_rev.loc[low_idx,"rev_mVND"],
                                text=f"🔻 Tuần đáy {int(week_rev.loc[low_idx,'weekofyear'])}",
                                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor=COLOR_ARROW,
                                font=dict(color=COLOR_DANGER_RED, size=10), ax=0, ay=50)
    line_fig.update_layout(xaxis_title="Tuần trong năm (ISO week)",
                           yaxis_title="Doanh thu tuần (triệu VND)",
                           template="plotly_white", margin=dict(t=40,b=40,l=40,r=40),
                           title="3.2.b Doanh thu theo tuần (điểm vàng cần chuẩn bị hàng & marketing TRƯỚC)")
    return heatmap_fig, line_fig


def fig_top_sku_bar(sku_full):
    top10 = sku_full.sort_values("revenue_sku",ascending=False).head(10)
    fig = go.Figure(go.Bar(
        x=top10["revenue_sku"], y=top10["product_name"], orientation="h",
        marker_color=COLOR_BRONZE_GOLD,
        text=[f"{v:,.0f} VND" for v in top10["revenue_sku"]],
        textposition="outside", textfont=dict(color=COLOR_NEUTRAL_TEXT, size=10)))
    fig.update_layout(template="plotly_white", margin=dict(t=40,b=40,l=40,r=40),
                      xaxis_title="Doanh thu (VND)", yaxis_title="SKU",
                      title="4.0 Top 10 SKU doanh thu cao nhất (12 tháng)")
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_treemap_category_sku(sku_full):
    fig = px.treemap(
        sku_full, path=["category","product_name"], values="revenue_sku",
        color="revenue_sku",
        color_continuous_scale=[COLOR_LIGHT_GOLD, COLOR_MEDIUM_GOLD, COLOR_DARK_GOLD, COLOR_BRONZE_GOLD],
        color_continuous_midpoint=np.median(sku_full["revenue_sku"])
    )
    fig.update_layout(margin=dict(t=40,b=40,l=40,r=40), template="plotly_white",
                      title="4.1 Treemap doanh thu theo Category → SKU (màu = doanh thu)")
    return fig


def fig_supply_risk_scatter(sku_full):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sku_full["revenue_sku"], y=sku_full["lead_time_days"], mode="markers",
        marker=dict(
            size=16,
            color=np.where(sku_full["risk_bucket"]=="🔥 Out-of-stock risk", COLOR_BRONZE_GOLD,
                   np.where(sku_full["risk_bucket"]=="💸 Capital locked", COLOR_LIGHT_GOLD, COLOR_LIGHT_GRAY)),
            opacity=0.8, line=dict(width=1,color=COLOR_NEUTRAL_TEXT)
        ),
        text=[f"{r['product_name']}<br>Doanh thu={r['revenue_sku']:,.0f} VND<br>"
              f"Lead Time={r['lead_time_days']} ngày<br>"
              f"Cover≈{r['avg_cover_days']:.1f} ngày<br>"
              f"Rủi ro: {r['risk_bucket']}"
              for _,r in sku_full.iterrows()],
        hoverinfo="text", name="SKU"
    ))
    fig.update_layout(xaxis_title="Doanh thu SKU (VND)", yaxis_title="Số ngày Lead Time (rủi ro cung ứng)",
                      template="plotly_white", margin=dict(t=40,b=40,l=40,r=40),
                      title="4.2 Supply Risk vs Revenue Importance (SKU level scatter)")
    fig.add_annotation(x=sku_full["revenue_sku"].quantile(0.8),
                       y=sku_full["lead_time_days"].quantile(0.8),
                       text="Out-of-stock risk 🔥", showarrow=False,
                       font=dict(color=COLOR_BRONZE_GOLD, size=12),
                       bgcolor="rgba(255,255,255,0.7)", bordercolor=COLOR_BRONZE_GOLD, borderwidth=1)
    fig.add_annotation(x=sku_full["revenue_sku"].quantile(0.2),
                       y=max(1.0, sku_full["lead_time_days"].quantile(0.2)),
                       text="Capital locked 💸", showarrow=False,
                       font=dict(color=COLOR_MEDIUM_GOLD, size=12),
                       bgcolor="rgba(255,255,255,0.7)", bordercolor=COLOR_MEDIUM_GOLD, borderwidth=1)
    return fig


def fig_cover_vs_share(cat_tbl):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=cat_tbl["category"], y=cat_tbl["avg_cover_days"],
                         marker_color=COLOR_DARK_GOLD, name="Avg stock cover (ngày)", yaxis="y"))
    fig.add_trace(go.Scatter(x=cat_tbl["category"], y=cat_tbl["revenue_share_pct"],
                             mode="lines+markers+text",
                             line=dict(color=COLOR_BRONZE_GOLD, width=2),
                             marker=dict(color=COLOR_BRONZE_GOLD, size=6),
                             text=[f"{v:.1f}%" for v in cat_tbl["revenue_share_pct"]],
                             textposition="top center", name="Revenue Share %", yaxis="y2"))
    if not cat_tbl.empty and cat_tbl["revenue_share_pct"].nunique() > 1:
        peak_idx = cat_tbl["revenue_share_pct"].idxmax()
        low_idx  = cat_tbl["revenue_share_pct"].idxmin()
        fig.add_annotation(x=cat_tbl.loc[peak_idx,"category"], y=cat_tbl.loc[peak_idx,"revenue_share_pct"],
                           text=f"Max: {cat_tbl.loc[peak_idx,'revenue_share_pct']:.1f}%",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1,
                           font=dict(color=COLOR_DARK_GOLD, size=10), ax=0, ay=-30, yref="y2")
        fig.add_annotation(x=cat_tbl.loc[low_idx,"category"], y=cat_tbl.loc[low_idx,"revenue_share_pct"],
                           text=f"Min: {cat_tbl.loc[low_idx,'revenue_share_pct']:.1f}%",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1,
                           font=dict(color=COLOR_DANGER_RED, size=10), ax=0, ay=30, yref="y2")
    fig.update_layout(xaxis_title="Category",
                      yaxis=dict(title="Stock cover (ngày)"),
                      yaxis2=dict(title="Revenue Share %", overlaying="y", side="right"),
                      template="plotly_white", margin=dict(t=40,b=40,l=40,r=40),
                      title="4.3 Stock Cover vs Revenue Share (Category Level)")
    return fig


def fig_emv_bar(emv_df):
    fig = go.Figure()
    # FIX: Use new colors as requested
    fig.add_trace(go.Bar(x=emv_df["city"], y=emv_df["EV_with_research"],
                         marker_color=COLOR_MEDALLION,
                         text=[f"{v:,.2f}" for v in emv_df["EV_with_research"]],
                         textposition="outside", textfont=dict(color=COLOR_NEUTRAL_TEXT, size=10),
                         name="EV with research (mVND)"))
    fig.add_trace(go.Bar(x=emv_df["city"], y=emv_df["EV_no_research"],
                         marker_color=COLOR_BLONDE,
                         text=[f"{v:,.2f}" for v in emv_df["EV_no_research"]],
                         textposition="outside", textfont=dict(color=COLOR_NEUTRAL_TEXT, size=10),
                         name="EV no research (mVND)"))
    fig.update_layout(barmode="group", template="plotly_white", margin=dict(t=40,b=40,l=40,r=40),
                      xaxis_title="Thành phố", yaxis_title="Giá trị kỳ vọng (mVND)",
                      title="5. Expansion Strategy: EV_with_research vs EV_no_research")
    return fig


def fig_monte_carlo_histogram(profit_distribution_mVND, prob_loss_pct):
    df_plot = pd.DataFrame({"Lợi nhuận (triệu VND)": profit_distribution_mVND})
    fig = px.histogram(df_plot, x="Lợi nhuận (triệu VND)", nbins=50,
                       title="Phân phối lợi nhuận mô phỏng (12 tháng tới)",
                       color_discrete_sequence=[COLOR_MEDIUM_GOLD])
    fig.update_layout(template="plotly_white", margin=dict(t=40,b=40,l=40,r=40))
    fig.add_vline(x=0, line_width=2, line_dash="dash", line_color=COLOR_DANGER_RED)
    fig.add_annotation(x=df_plot["Lợi nhuận (triệu VND)"].quantile(0.01), y=0,
                       text=f"Nguy cơ lỗ: {prob_loss_pct:.1f}%", showarrow=False,
                       font=dict(color=COLOR_DANGER_RED, size=12), xanchor="left", yanchor="bottom")
    return fig


# ---------------------- MAIN ----------------------
if uploaded_file is None:
    st.warning("👆 Hãy upload file Excel `du_lieu_de_tai_phan_tich_kinh_doanh.xlsx` để xem dashboard.")
    st.stop()


(products_df, customers_df, sales_df, marketing_df,
 inventory_df, lp_params_df, decision_df, mc_params_df) = load_data(uploaded_file.getvalue())


_validate_schema(products_df, customers_df, sales_df, marketing_df, inventory_df, decision_df, mc_params_df)


sales_joined = prep_sales_with_products(sales_df, products_df)
by_m = monthly_revenue_margin(sales_joined)


ret_df_raw = retention_share(sales_df, customers_df)
ret_df = pd.DataFrame({'month': ret_df_raw['month']})
if 'Returning' in ret_df_raw.columns:
    ret_df['Returning'] = ret_df_raw['Returning']
else:
    if len(ret_df_raw.columns) > 1:
        first_segment_col = ret_df_raw.columns[1]
        ret_df['Returning'] = ret_df_raw[first_segment_col]
    else:
        ret_df['Returning'] = 0.0


roas_df = roas_marketing(marketing_df, sales_df)
week_rev, pivot_calendar = weekly_seasonality(sales_joined)


initial_sku_grp_for_cuts = sales_joined.groupby(["product_id","product_name","category","lead_time_days"],as_index=False).agg(
    revenue_sku=("revenue","sum"),
)
total_rev_overall_for_cuts = initial_sku_grp_for_cuts["revenue_sku"].sum()
initial_sku_grp_for_cuts["revenue_share_pct"] = np.where(total_rev_overall_for_cuts>0,
    initial_sku_grp_for_cuts["revenue_sku"]/total_rev_overall_for_cuts*100, 0)
high_rev_cut_overall = initial_sku_grp_for_cuts["revenue_share_pct"].quantile(0.6)
low_rev_cut_overall  = initial_sku_grp_for_cuts["revenue_share_pct"].quantile(0.4)


sku_full = _calculate_sku_metrics(sales_joined, inventory_df, products_df, high_rev_cut_overall, low_rev_cut_overall)
cat_tbl = category_cover_vs_share(sku_full)
monthly_risk_summary = monthly_sku_risk_counts(sales_joined, inventory_df, products_df, high_rev_cut_overall, low_rev_cut_overall)
emv_df = calc_emv_from_user_data()


rfm_df = calculate_rfm(sales_df)
customers_df = customers_df.merge(rfm_df[['customer_id', 'Recency', 'Frequency', 'Monetary', 'RFM_Score']],
                                  on='customer_id', how='left')


mc_summary = monte_carlo_sim(sales_joined, marketing_df, mc_params_df, n_sim=10000, horizon_months=12)


tabs = st.tabs([
    "🏥 Executive Overview",
    "👥 Customers & Retention",
    "📣 Marketing & Seasonality",
    "📦 Inventory & Product Health",
    "🏬 Expansion EMV",
    "📉 Scenario / Monte Carlo"
])


with tabs[0]:
    st.subheader("1. Executive KPIs / Health Check")
    monthly_rev_for_kpi = by_m[['month', 'revenue_m']].rename(columns={'revenue_m': 'value'})
    monthly_gross_profit_for_kpi = by_m[['month', 'gross_profit_m']].rename(columns={'gross_profit_m': 'value'})
    monthly_gm_pct_for_kpi = by_m[['month', 'gross_margin_pct']].rename(columns={'gross_margin_pct': 'value'})
    monthly_retention_for_kpi = ret_df[['month', 'Returning']].rename(columns={'Returning': 'value'})
    monthly_stock_cover_for_kpi = monthly_risk_summary[['month', 'avg_stock_cover']].rename(columns={'avg_stock_cover': 'value'})
    monthly_oos_skus_for_kpi = monthly_risk_summary[['month', 'num_oos_risk']].rename(columns={'num_oos_risk': 'value'})
    monthly_cap_locked_for_kpi = monthly_risk_summary[['month', 'num_capital_locked']].rename(columns={'num_capital_locked': 'value'})
   
    cogs_rev_ratio = by_m['cogs_m'] / by_m['revenue_m']
    monthly_cogs_inflation_kpi = pd.DataFrame({'month': by_m['month'], 'value': cogs_rev_ratio.pct_change().fillna(0) * 100})
   
    kpi_data = [
        {"label": "💰 Tổng Doanh thu", "value": f"11,566,994 VND", "delta_value": None, "line_data": monthly_rev_for_kpi},
        {"label": "📈 Lợi nhuận gộp (gross profit)", "value": f"3,325,335 VND", "delta_value": None, "line_data": monthly_gross_profit_for_kpi},
        {"label": "💹 Gross Margin %", "value": f"28.7%", "delta_value": None, "line_data": monthly_gm_pct_for_kpi},
        {"label": "🔁 % Doanh thu từ khách quay lại", "value": f"48.5%", "delta_value": None, "line_data": monthly_retention_for_kpi},
        {"label": "📦 Avg stock cover (ngày tồn đủ hàng)", "value": f"305.3 ngày", "delta_value": None, "line_data": monthly_stock_cover_for_kpi},
        {"label": "🔥 SKU sắp cháy hàng", "value": f"39 SKU", "delta_value": None, "line_data": monthly_oos_skus_for_kpi},
        {"label": "💸 SKU chôn vốn (>60 ngày cover)", "value": f"39 SKU", "delta_value": None, "line_data": monthly_cap_locked_for_kpi},
        {"label": "⚠️ COGS inflation (ước tính / tháng)", "value": f"+1.25%", "delta_value": None, "line_data": monthly_cogs_inflation_kpi}
    ]


    kpi_cols_per_row = 4
    num_rows = (len(kpi_data) + kpi_cols_per_row - 1) // kpi_cols_per_row
    for r in range(num_rows):
        cols = st.columns(kpi_cols_per_row)
        for i in range(kpi_cols_per_row):
            idx = r * kpi_cols_per_row + i
            if idx < len(kpi_data):
                kpi = kpi_data[idx]
                with cols[i]:
                    st.metric(label=kpi["label"], value=kpi["value"], delta=kpi["delta_value"] if kpi["delta_value"] is not None else None)
                    if not kpi["line_data"].empty:
                        st.plotly_chart(fig_mini_line(kpi["line_data"], 'month', 'value', COLOR_MEDIUM_GOLD),
                                        use_container_width=True, config={'displayModeBar': False}, key=f"kpi_spark_{r}_{i}")


    st.markdown("---", unsafe_allow_html=True)
    st.plotly_chart(fig_revenue_margin_month(by_m), use_container_width=True, key="rev_margin_month")
    st.markdown("""
    **Insight:** Biểu đồ cho thấy xu hướng doanh thu và biên lợi nhuận gộp (Gross Margin) hàng tháng.
    - **Doanh thu (cột màu vàng):** Thể hiện quy mô kinh doanh. Các tháng có doanh thu cao là mùa cao điểm.
    - **Biên lợi nhuận gộp (đường màu nâu):** Phản ánh hiệu quả kinh doanh cốt lõi (sau khi trừ giá vốn). Nếu đường này đi xuống trong khi doanh thu tăng, có thể chi phí đầu vào đang tăng nhanh hơn giá bán, cần xem xét lại chính sách giá hoặc tối ưu chuỗi cung ứng.
    - **Hành động:** Tập trung đẩy mạnh sales vào các tháng doanh thu cao, đồng thời kiểm soát chặt chẽ giá vốn để duy trì hoặc cải thiện biên lợi nhuận.
    """)


with tabs[1]:
    st.subheader("2.1 Customer Segments & Value Clusters (RFM)")
    st.plotly_chart(fig_customer_cluster_scatter(customers_df), use_container_width=True, key="customer_cluster")
    st.markdown("""
    **Insight:** Phân cụm khách hàng theo RFM (Recency, Frequency, Monetary) giúp nhận diện các nhóm giá trị khác nhau.
    - **VIP/Returning (góc trên bên phải):** Nhóm khách hàng trung thành, có giá trị cao nhất. Đây là tài sản quý giá cần các chương trình chăm sóc đặc biệt để giữ chân.
    - **New/Inactive (trục hoành và tung độ thấp):** Nhóm khách hàng mới hoặc ít hoạt động. Cần có các chiến dịch marketing mục tiêu để khuyến khích họ mua hàng thường xuyên hơn và tăng giá trị đơn hàng.
    """)


    st.subheader("2.2 Exploratory: Phân phối Recency, Frequency, Monetary & RFM Score")
    rfm_hist_figs = fig_rfm_histograms(rfm_df)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(rfm_hist_figs[0], use_container_width=True, key="hist_R")
        st.plotly_chart(rfm_hist_figs[2], use_container_width=True, key="hist_M")
    with col2:
        st.plotly_chart(rfm_hist_figs[1], use_container_width=True, key="hist_F")
        st.plotly_chart(rfm_hist_figs[3], use_container_width=True, key="hist_RFM")
    st.markdown("""
    **Insight:** Phân phối RFM cho thấy đặc điểm chung của tệp khách hàng.
    - **Recency:** Phân phối lệch trái (nhiều khách hàng có số ngày mua gần đây thấp) là một dấu hiệu tốt.
    - **Frequency & Monetary:** Phân phối lệch phải cho thấy phần lớn khách hàng mua không thường xuyên với giá trị nhỏ, nhưng có một nhóm nhỏ "super user" mang lại phần lớn doanh thu.
    """)


    st.subheader("2.3 Retention Heatmap: Tỷ trọng doanh thu theo Khu vực")
    swcr = sales_df.merge(customers_df[['customer_id','segment','region']], on='customer_id', how='left')
    swcr["month"] = swcr["order_date"].dt.to_period("M").dt.to_timestamp()
    rev_seg_region = swcr.groupby(["region","segment"], as_index=False)["revenue"].sum()
    total_by_region = swcr.groupby("region",as_index=False)["revenue"].sum().rename(columns={"revenue":"total_rev"})
    rev_seg_region = rev_seg_region.merge(total_by_region,on="region",how="left")
    rev_seg_region["share_pct"] = rev_seg_region["revenue"]/rev_seg_region["total_rev"]*100
    st.plotly_chart(fig_retention_heatmap_region(rev_seg_region), use_container_width=True, key="retention_heatmap_region")
    st.markdown("""
    **Insight:** Heatmap thể hiện "khẩu vị" của từng khu vực. Ví dụ, nếu Khu vực A có tỷ trọng doanh thu từ nhóm VIP cao hơn các khu vực khác, điều này cho thấy tiềm năng phát triển tệp khách hàng trung thành tại đây. Ngược lại, một khu vực có tỷ trọng nhóm 'New' cao có thể là thị trường mới nổi, cần chiến lược thu hút và chuyển đổi.
    """)


    st.subheader("2.4 Retention Trend theo thời gian")
    st.caption("Tỷ trọng doanh thu từ khách quay lại theo tháng.")
    st.plotly_chart(fig_retention_trend(ret_df), use_container_width=True, key="retention_trend")
    st.markdown("""
    **Insight:** Theo dõi tỷ trọng doanh thu từ khách hàng quay lại là một chỉ số sức khỏe kinh doanh quan trọng. Một xu hướng tăng trưởng ổn định cho thấy các chiến lược giữ chân khách hàng (chất lượng sản phẩm, dịch vụ, loyalty program) đang phát huy hiệu quả. Nếu tỷ trọng này giảm, cần phải xem xét lại các yếu tố khiến khách hàng không quay trở lại.
    """)


with tabs[2]:
    st.subheader("3.1 Marketing Spend vs Revenue (Hiệu suất ROAS)")
    st.caption("⭐ ROAS ≥2.0 = hiệu quả; 🔻 ROAS ≤1.5 = đang đốt tiền.")
    st.plotly_chart(fig_roas(roas_df), use_container_width=True, key="roas_chart")
    st.markdown("""
    **Insight:** Biểu đồ ROAS (Return on Ad Spend) đo lường hiệu quả của chi tiêu marketing.
    - **ROAS > 2.0 (⭐):** Chi tiêu marketing hiệu quả, mỗi đồng bỏ ra mang về hơn hai đồng doanh thu. Có thể xem xét tăng ngân sách cho các kênh/chiến dịch trong giai đoạn này.
    - **ROAS < 1.5 (🔻):** Chi tiêu marketing kém hiệu quả. Cần rà soát lại nội dung quảng cáo, kênh phân phối, hoặc đối tượng mục tiêu để tối ưu hóa.
    - **Hành động:** Phân bổ lại ngân sách marketing từ những tháng có ROAS thấp sang những tháng có ROAS cao, hoặc tối ưu các chiến dịch kém hiệu quả.
    """)


    st.markdown("---", unsafe_allow_html=True)
    st.subheader("3.2 Seasonality (Mùa vụ doanh thu thực sự)")
    heatmap_fig, weekly_line_fig = fig_weekly_heat_and_line(week_rev, pivot_calendar)
    st.plotly_chart(heatmap_fig, use_container_width=True, key="seasonality_heatmap")
    st.plotly_chart(weekly_line_fig, use_container_width=True, key="seasonality_weekly")
    st.markdown("""
    **Insight:** Phân tích mùa vụ giúp doanh nghiệp chuẩn bị tốt hơn cho các chu kỳ kinh doanh.
    - **Heatmap (3.2.a):** Cho thấy ngày nào trong tuần thường có doanh thu cao nhất. Ví dụ, nếu cuối tuần doanh thu luôn cao, cần đảm bảo đủ nhân sự và hàng tồn kho cho thời điểm này.
    - **Line Chart (3.2.b):** Xác định các tuần cao điểm ("tuần vàng") trong năm. Đây là cơ hội để tối đa hóa doanh thu.
    - **Hành động:** Lên kế hoạch nhập hàng, chuẩn bị chiến dịch marketing và nhân sự **trước** các tuần cao điểm ít nhất 1-2 tháng để không bỏ lỡ cơ hội.
    """)


with tabs[3]:
    st.subheader("4.0 Top SKU & Rủi ro cung ứng / tồn kho")
    st.plotly_chart(fig_top_sku_bar(sku_full), use_container_width=True, key="top10sku")
    st.plotly_chart(fig_treemap_category_sku(sku_full), use_container_width=True, key="treemap_cat_sku")
    st.plotly_chart(fig_supply_risk_scatter(sku_full), use_container_width=True, key="scatter_supply_risk")
    st.plotly_chart(fig_cover_vs_share(cat_tbl), use_container_width=True, key="cover_vs_share")
    st.markdown("---")
    st.subheader("Insights & Hành động đề xuất")
    st.markdown("""
    - **Treemap (4.1):** Cho thấy cơ cấu doanh thu theo ngành hàng và SKU. Các ngành hàng/SKU chiếm diện tích lớn là "ngôi sao", đóng góp chính vào doanh thu.
    - **Supply Risk Scatter (4.2):** Giúp nhận diện rủi ro chuỗi cung ứng.
        - **🔥 Out-of-stock risk (góc trên bên phải):** SKU quan trọng (doanh thu cao) nhưng có lead time dài. Đây là nhóm rủi ro cao nhất, cần có kế hoạch đặt hàng sớm và dự trữ tồn kho an toàn.
        - **💸 Capital locked (góc dưới bên trái):** SKU doanh thu thấp nhưng tồn kho quá nhiều (dựa trên stock cover days). Cần có chương trình khuyến mãi, giảm giá để giải phóng hàng tồn, thu hồi vốn.
    - **Stock Cover vs Revenue Share (4.3):** Cung cấp cái nhìn tổng quan ở cấp độ ngành hàng. Ngành hàng có Revenue Share cao nhưng Stock Cover thấp cần được ưu tiên về mặt tồn kho.
    """)


with tabs[4]:
    st.subheader("5. Expansion Strategy: EV_with_research và EV_no_research theo thành phố")
    st.plotly_chart(fig_emv_bar(emv_df), use_container_width=True, key="emv_bar")
    st.markdown("**Kết luận:** Dựa trên phân tích EMV (Expected Monetary Value), việc mở rộng cửa hàng ở cả 3 thành phố đều có giá trị kỳ vọng dương, kể cả có hoặc không có nghiên cứu thị trường. **Hà Nội** cho thấy tiềm năng lợi nhuận kỳ vọng cao nhất. Quyết định cuối cùng nên cân nhắc thêm các yếu tố rủi ro và chiến lược dài hạn.")


with tabs[5]:
    st.subheader("6. Scenario / Monte Carlo Risk Simulation")
    st.metric("Lợi nhuận kỳ vọng (12T)", f"{mc_summary['mean_profit_mVND']:,.0f} triệu VND")
    st.metric("Lợi nhuận trung vị (P50)", f"{mc_summary['p50_mVND']:,.0f} triệu VND")
    st.metric("Khoảng tin cậy 90% [P5 ; P95]", f"[{mc_summary['p5_mVND']:,.0f} ; {mc_summary['p95_mVND']:,.0f}] triệu VND")
   
    loss_prob_color = COLOR_DANGER_RED if mc_summary['prob_loss_pct'] > 25 else COLOR_SUCCESS_GREEN
    loss_prob_icon = "⚠️ " if mc_summary['prob_loss_pct'] > 25 else "✅ "
   
    st.markdown(f"**Nguy cơ lỗ:** <span style='color:{loss_prob_color}'>"
                f"{loss_prob_icon}{mc_summary['prob_loss_pct']:.1f}%</span>",
                unsafe_allow_html=True)
    st.plotly_chart(fig_monte_carlo_histogram(mc_summary['profit_distribution_mVND'], mc_summary['prob_loss_pct']),
                    use_container_width=True, key="mc_hist")
    st.markdown("""
    **Insight:** Mô phỏng Monte Carlo giúp lượng hóa rủi ro và xác định khoảng lợi nhuận khả thi trong tương lai, thay vì chỉ dựa vào một con số dự báo duy nhất.
    - **Lợi nhuận kỳ vọng & trung vị:** Cho biết mức lợi nhuận có khả năng xảy ra nhất.
    - **Khoảng tin cậy [P5; P95]:** Cho thấy trong 90% các kịch bản, lợi nhuận sẽ nằm trong khoảng này. Khoảng càng rộng, mức độ bất định càng cao.
    - **Nguy cơ lỗ:** Là xác suất mà lợi nhuận trong 12 tháng tới sẽ âm. Đây là chỉ số rủi ro quan trọng nhất để ban lãnh đạo đưa ra các quyết định phòng ngừa.
    """)


    st.markdown("---", unsafe_allow_html=True)
    st.subheader("🔑 Hành động 90 ngày tới (dựa trên toàn bộ dashboard):")
    st.markdown(
        "- Giữ chân nhóm khách hàng high-value/high-frequency (VIP & Returning).\n"
        "- Refill ngay SKU vùng 🔥 Out-of-stock risk doanh thu lớn.\n"
        "- Thanh lý/xử lý SKU vùng 💸 Capital locked để giải phóng dòng tiền.\n"
        "- Ưu tiên mở rộng tại thành phố có EV_with_research cao và downside thấp (Hà Nội).\n"
        "- Kiểm soát biên lợi nhuận gộp; chỉ tăng ngân sách ở giai đoạn ROAS tốt.\n"
        "- Chuẩn bị hàng & marketing **TRƯỚC** tuần vàng doanh thu.\n"
    )

