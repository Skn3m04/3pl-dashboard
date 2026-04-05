import streamlit as st
import duckdb
import os
import datetime
import pandas as pd
import plotly.express as px
import numpy as np

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="🚀 3PL Performance Dashboard", layout="wide")

DATA_PATH = r"C:\Users\DELL\OneDrive\Desktop\3PL_Dashboard\data"
PARQUET_FILE = "processed_data.parquet"

# ---------------- UTILS & SYNC PIPELINE ---------------- #

@st.cache_resource
def get_duckdb_con():
    """Initializes a persistent DuckDB connection."""
    return duckdb.connect(database=':memory:')

def get_files_window(path, days=14):
    """Filters CSV files within last 14 days."""
    if not os.path.exists(path):
        return []
    all_files = os.listdir(path)
    csv_files = [f for f in all_files if f.endswith('.csv')]
    today = datetime.date.today()
    start_date = today - datetime.timedelta(days=days)
    filtered_files = []
    for f in csv_files:
        try:
            parts = f.split('_')
            for part in parts:
                if len(part) >= 10 and part[4] == '-' and part[7] == '-':
                    date_str = part[:10]
                    file_date = datetime.datetime.strptime(date_str, '%Y-%m-%d').date()
                    if file_date >= start_date:
                        filtered_files.append(os.path.join(path, f))
                    break
        except Exception: 
            continue
    return filtered_files

def sync_data_if_needed():
    """Automated Pipeline: Checks CSV freshness and syncs to compressed Parquet if needed."""
    files = get_files_window(DATA_PATH, days=14)
    if not files:
        st.error(f"No CSV files found in `{DATA_PATH}` from the last 14 days.")
        st.stop()
    
    needs_sync = False
    if not os.path.exists(PARQUET_FILE):
        needs_sync = True
    else:
        parquet_mtime = os.path.getmtime(PARQUET_FILE)
        for f in files:
            if os.path.getmtime(f) > parquet_mtime:
                needs_sync = True
                break
    
    if needs_sync:
        with st.status("⚙️ Auto-Sync Initializing (Aggressive Compression)...", expanded=True) as status:
            con = get_duckdb_con()
            file_list_str = str(files)
            
            # Step 1: Optimized Extraction (Keeping ONLY target columns + Typing)
            status.write("📥 Reducing volume and optimizing data types...")
            sync_query = f"""
                CREATE OR REPLACE TABLE sync_temp AS 
                SELECT 
                    dt,
                    hr,
                    CAST(client_name AS VARCHAR) as client_name,
                    CAST(city AS VARCHAR) as city,
                    CAST(network_type AS VARCHAR) as network_type,
                    CAST(fulfillment_status AS VARCHAR) as fulfillment_status,
                    CAST(rain_flag AS VARCHAR) as rain_flag,
                    CAST(f_can_reason AS VARCHAR) as f_can_reason,
                    CAST(pick_geo_8 AS VARCHAR) as pick_geo_8,
                    CAST(dist_mtr AS FLOAT) as dist_mtr,
                    CAST(bill_amount AS FLOAT) as bill_amount,
                    CAST(can_min AS FLOAT) as can_min,
                    1 as is_ping,
                    CASE WHEN fulfillment_status = 'DELIVERED' THEN 1 ELSE 0 END as is_delivered,
                    CASE WHEN CAST(can_min AS FLOAT) < 2 THEN 1 ELSE 0 END as is_doa,
                    CASE 
                        WHEN CAST(dist_mtr AS FLOAT) < 2000 THEN 'Short (<2km)'
                        WHEN CAST(dist_mtr AS FLOAT) >= 2000 AND CAST(dist_mtr AS FLOAT) < 5000 THEN 'Medium (2-5km)'
                        ELSE 'Long (>5km)'
                    END as distance_bucket,
                    CASE WHEN rain_flag = 'TRUE' OR rain_flag = '1' THEN 1 ELSE 0 END as is_rain,
                    CASE WHEN f_can_reason = 'Allocation timeout exceeded' THEN 1 ELSE 0 END as is_allocation_timeout
                FROM read_csv_auto({file_list_str}, ignore_errors=True, null_padding=True)
            """
            con.execute(sync_query)
            
            # Step 2: Overwrite Parquet with ZSTD Compression
            status.write(f"💾 Saving to compressed parquet (ZSTD)...")
            con.execute(f"COPY sync_temp TO '{PARQUET_FILE}' (FORMAT 'PARQUET', COMPRESSION 'ZSTD')")
            con.execute("DROP TABLE sync_temp")
            
            # Size validation
            file_size_mb = os.path.getsize(PARQUET_FILE) / (1024 * 1024)
            status.write(f"📊 Final Parquet Size: {file_size_mb:.2f} MB")
            status.update(label=f"✅ Data Synced ({file_size_mb:.2f} MB)", state="complete")

# ---------------- INITIALIZATION ---------------- #

con = get_duckdb_con()
sync_data_if_needed()

# Dashboard reads EXCLUSIVELY from Parquet
con.execute(f"CREATE OR REPLACE VIEW processed_orders AS SELECT * FROM read_parquet('{PARQUET_FILE}')")

# ---------------- PIVOT VIEW GENERATOR ---------------- #

def render_pivot_view(grouping_col, label_name, recent_dates, all_clients):
    selected_clients = st.multiselect(f"🎯 Select Client Name(s) for {label_name} Analysis", options=all_clients)
    where_str = "1=1"
    if selected_clients:
        if len(selected_clients) > 1:
            where_str = f"client_name IN {tuple(selected_clients)}"
        else:
            where_str = f"client_name = '{selected_clients[0]}'"
    
    ping_cols = []
    fullfil_cols = []
    for d in recent_dates:
        ping_cols.append(f"SUM(CASE WHEN dt = '{d}' THEN is_ping ELSE 0 END) AS \"P_{d}\"")
        fullfil_cols.append(f"SUM(CASE WHEN dt = '{d}' THEN is_delivered ELSE 0 END) AS \"D_{d}\"")
    
    all_pivot_cols = ping_cols + fullfil_cols
    pivot_sql = f"SELECT {grouping_col}, {', '.join(all_pivot_cols)} FROM processed_orders WHERE {where_str} GROUP BY {grouping_col}"
    
    with st.spinner(f"Crunching {label_name} data..."):
        pivot_df = con.execute(pivot_sql).df()
    
    if pivot_df.empty:
        st.info("No data selected. Please choose one or more clients above.")
        return

    dates_formatted = [pd.to_datetime(d).strftime('%d %b') for d in recent_dates]
    p_data = pivot_df[[f"P_{d}" for d in recent_dates]].values.astype(int)
    d_data = pivot_df[[f"D_{d}" for d in recent_dates]].values.astype(int)
    with np.errstate(divide='ignore', invalid='ignore'):
        f_data = np.nan_to_num((d_data / p_data * 100), 0.0)
    total_pings = p_data.sum(axis=1)
    total_delivered = d_data.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_fill = np.nan_to_num((total_delivered / total_pings * 100), 0.0).reshape(-1, 1)
    
    df_pings = pd.DataFrame(p_data, columns=dates_formatted)
    df_deliv = pd.DataFrame(d_data, columns=dates_formatted)
    df_fillr = pd.DataFrame(f_data, columns=dates_formatted)
    df_avg = pd.DataFrame(avg_fill, columns=['Average'])
    df_pings.columns = pd.MultiIndex.from_product([['Overall Pings'], df_pings.columns])
    df_deliv.columns = pd.MultiIndex.from_product([['Delivered Orders'], df_deliv.columns])
    df_fillr.columns = pd.MultiIndex.from_product([['Fill Rate %'], df_fillr.columns])
    df_avg.columns = pd.MultiIndex.from_product([['Average %'], df_avg.columns])
    
    final_pivot = pd.concat([df_pings, df_deliv, df_fillr, df_avg], axis=1)
    final_pivot.insert(0, (label_name, ''), pivot_df[grouping_col])
    final_pivot = final_pivot.sort_values(by=('Overall Pings', dates_formatted[-1]), ascending=False)
    
    p_cols = final_pivot.columns[final_pivot.columns.get_level_values(0) == 'Overall Pings']
    d_cols = final_pivot.columns[final_pivot.columns.get_level_values(0) == 'Delivered Orders']
    f_cols = final_pivot.columns[final_pivot.columns.get_level_values(0) == 'Fill Rate %']
    a_cols = final_pivot.columns[final_pivot.columns.get_level_values(0) == 'Average %']
    format_dict = {col: "{:,.0f}" for col in list(p_cols) + list(d_cols)}
    format_dict.update({col: "{:.1f}%" for col in list(f_cols) + list(a_cols)})
    styled_df = final_pivot.style.background_gradient(subset=p_cols, cmap='YlOrBr', axis=None).background_gradient(subset=d_cols, cmap='Blues', axis=None).background_gradient(subset=f_cols, cmap='RdYlGn', axis=None, vmin=0, vmax=100).background_gradient(subset=a_cols, cmap='RdYlGn', axis=None, vmin=0, vmax=100).format(format_dict)
    st.dataframe(styled_df, use_container_width=True, height=700, hide_index=True)
    st.info("💡 Insight: Use the heatmap to identify efficiency 'Red Zones'. Sorted by latest Volume.")

# ---------------- SIDEBAR FILTERS & FOCUS ---------------- #

@st.cache_data
def get_filter_options():
    clients = con.execute("SELECT DISTINCT client_name FROM processed_orders WHERE client_name IS NOT NULL ORDER BY client_name").df()['client_name'].tolist()
    cities = con.execute("SELECT DISTINCT city FROM processed_orders WHERE city IS NOT NULL ORDER BY city").df()['city'].tolist()
    return clients, cities

all_clients, all_cities = get_filter_options()
st.sidebar.title("🎛️ Diagnostic Controls")
focus_client = st.sidebar.selectbox("🌟 Focus Client (Global Deep-Dive)", options=["None"] + all_clients)
selected_cities = st.sidebar.multiselect("🏙️ Select City/Cities", options=all_cities)

comparison_mode = st.sidebar.toggle("⏲️ Week-over-Week Comparison", value=False)
current_7_days = [str(d).split(' ')[0] for d in con.execute("SELECT DISTINCT dt FROM processed_orders ORDER BY dt DESC LIMIT 7").df()['dt'].tolist()]
prev_7_days = [str(d).split(' ')[0] for d in con.execute("SELECT DISTINCT dt FROM processed_orders ORDER BY dt DESC LIMIT 7 OFFSET 7").df()['dt'].tolist()]

if comparison_mode and prev_7_days:
    period_label = "Previous 7 Days"; active_dates = prev_7_days
else:
    period_label = "Current 7 Days"; active_dates = current_7_days

def get_sql_in_clause(column, items):
    if not items: return "1=1"
    if len(items) == 1: return f"{column} = '{items[0]}'"
    return f"{column} IN {tuple(items)}"

where_clauses = [get_sql_in_clause("dt", active_dates)]
if focus_client != "None": where_clauses.append(f"client_name = '{focus_client}'")
if selected_cities: where_clauses.append(get_sql_in_clause("city", selected_cities))
where_str = " AND ".join(where_clauses)
recent_dates = sorted(active_dates)

# ---------------- TABS ---------------- #
st.title("🚀 3PL Performance Dashboard")
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Performance Overview", "🏷️ Client Pivot", "🏙️ City Pivot", "🤝 Partner Pivot", "🌦️ Rain & Geohash", "📈 Failure Analysis", "⚡ Client Peaks"
])

# =========================================================
# 🔥 TAB 1: OVERVIEW
# =========================================================
with tab1:
    kpi_query = f"SELECT SUM(is_ping), SUM(is_delivered) FROM processed_orders WHERE {where_str}"
    kpi_data = con.execute(kpi_query).fetchone()
    if kpi_data:
        col1, col2, col3 = st.columns(3)
        pings = int(kpi_data[0] or 0); delivered = int(kpi_data[1] or 0)
        col1.metric("Total Pings", f"{pings:,}", help="Total orders generated."); col2.metric("Delivered", f"{delivered:,}"); col3.metric("Avg Fill Rate", f"{(delivered / pings * 100 if pings else 0):.2f}%")
        st.divider()
        left_col, right_col = st.columns(2)
        with left_col:
            trend_query = f"SELECT dt, SUM(is_ping) as pings, SUM(is_delivered) as fullfill_orders FROM processed_orders WHERE {where_str} GROUP BY dt ORDER BY dt"
            trend_df = con.execute(trend_query).df()
            metric_opt = st.selectbox("Select Trend Metric", ["Total Pings", "Fullfill Orders"], index=0)
            plot_col = "pings" if metric_opt == "Total Pings" else "fullfill_orders"
            st.plotly_chart(px.line(trend_df, x="dt", y=plot_col, markers=True, title=f"{metric_opt} ({period_label})", template="plotly_dark"), use_container_width=True)
            st.info("💡 Insight: Use this trend line to spot day-wise volatility. Sudden dips may indicate system downtime or fleet shortages.")
        with right_col:
            cat_query = f"SELECT client_name, SUM(is_ping) as orders FROM processed_orders WHERE {where_str} GROUP BY client_name ORDER BY orders DESC LIMIT 10"
            st.plotly_chart(px.bar(con.execute(cat_query).df(), x="orders", y="client_name", orientation='h', color="orders", title="Top 10 Client Distribution"), use_container_width=True)
            st.caption("Insight: Shows market share concentration. If the top 3 clients represent >70%, consider diversifying your client base.")

# =========================================================
# 🔥 TAB 2, 3, 4: PIVOT SHEETS
# =========================================================
with tab2: render_pivot_view('client_name', 'Client Name', recent_dates, all_clients)
with tab3: render_pivot_view('city', 'City Name', recent_dates, all_clients)
with tab4: render_pivot_view('network_type', 'Network Type', recent_dates, all_clients)

# =========================================================
# 🔥 TAB 5: RAIN & GEOHASH
# =========================================================
with tab5:
    st.subheader("🌦️ Rain Impact & Geohash Supply Gaps")
    rain_col1, rain_col2 = st.columns(2)
    with rain_col1:
        rain_metrics = con.execute(f"SELECT is_rain, SUM(is_ping) as pings, COUNTIF(fulfillment_status = 'DELIVERED') as delivered, COUNTIF(is_doa = 1) as doa FROM processed_orders WHERE {where_str} GROUP BY is_rain").df()
        if not rain_metrics.empty:
            rain_metrics['Fill Rate %'] = (rain_metrics['delivered'] / rain_metrics['pings'] * 100).round(1)
            rain_metrics['Weather'] = rain_metrics['is_rain'].map({1: "☔ Rain", 0: "☀️ Shine"})
            st.dataframe(rain_metrics[['Weather', 'Fill Rate %', 'pings']], hide_index=True)
            st.info("💡 Insight: Significant Fill Rate drops during rain indicate a need for dynamic rain-surcharges to attract more riders.")
        else: st.info("No rain data.")
    with rain_col2:
        geo_df = con.execute(f"SELECT pick_geo_8, COUNT(*) as total_orders, SUM(is_allocation_timeout) as timeout_orders FROM processed_orders WHERE {where_str} GROUP BY pick_geo_8 HAVING total_orders > 10 ORDER BY timeout_orders DESC LIMIT 15").df()
        if not geo_df.empty:
            geo_df['Timeout %'] = (geo_df['timeout_orders'] / geo_df['total_orders'] * 100).round(1)
            st.dataframe(geo_df[['pick_geo_8', 'total_orders', 'Timeout %']], hide_index=True)
            st.caption("Supply gap: High Timeout % in these geohashes identifies 'Black Holes' where riders are missing.")

# =========================================================
# 🔥 TAB 6: FAILURE & DISTANCE ANALYSIS
# =========================================================
with tab6:
    st.subheader("🚨 Failure Analysis & Distance Diagnostic")
    sla_data = con.execute(f"SELECT SUM(is_doa), COUNT(*) FROM processed_orders WHERE {where_str}").fetchone()
    total_doa = int(sla_data[0] or 0); total_ord = sla_data[1]
    st.metric("Dead-on-Arrival %", f"{(total_doa / total_ord * 100 if total_ord else 0):.2f}%", help="Cancelled within 2 mins.")
    st.divider()
    col_v, col_s = st.columns(2)
    with col_v:
        dist_df = con.execute(f"SELECT distance_bucket, SUM(is_ping) as pings, SUM(is_delivered) as delivered FROM processed_orders WHERE {where_str} GROUP BY distance_bucket").df()
        dist_df['Fill Rate %'] = (dist_df['delivered'] / dist_df['pings'] * 100)
        st.plotly_chart(px.bar(dist_df, x="distance_bucket", y="Fill Rate %", color="Fill Rate %", title="Fulfillment % by Trip Length", category_orders={"distance_bucket": ["Short (<2km)", "Medium (2-5km)", "Long (>5km)"]}), use_container_width=True)
        st.info("💡 Insight: If 'Long' distances underperform, it suggests riders are avoiding far-off orders due to inadequate base-fares.")
    with col_s:
        scatter_df = con.execute(f"SELECT AVG(dist_mtr) as dist_mtr, AVG(is_delivered)*100 as fill_rate FROM processed_orders WHERE {where_str} AND dist_mtr < 10000 GROUP BY (CAST(dist_mtr AS INTEGER) / 500)").df()
        if not scatter_df.empty: 
            st.plotly_chart(px.scatter(scatter_df, x="dist_mtr", y="fill_rate", trendline="ols", title="Distance Density vs Fill Rate Trend"), use_container_width=True)
            st.caption("Insight: A steep downward slope indicates that distance is the primary driver of failure. Check rider availability in city outskirts.")

# =========================================================
# 🔥 TAB 7: CLIENT PEAKS OVERHAUL
# =========================================================
with tab7:
    st.subheader("⚡ Normalized Hourly Peaks")
    heat_query = f"WITH client_hr AS (SELECT client_name, hr, SUM(is_ping) as pings FROM processed_orders WHERE {where_str} GROUP BY client_name, hr), client_totals AS (SELECT client_name, SUM(pings) as total_daily FROM client_hr GROUP BY client_name) SELECT a.client_name, a.hr, (a.pings / b.total_daily * 100) as peak_percentage FROM client_hr a JOIN client_totals b ON a.client_name = b.client_name WHERE b.total_daily > 50 ORDER BY peak_percentage DESC"
    heat_df = con.execute(heat_query).df()
    if not heat_df.empty:
        st.plotly_chart(px.imshow(heat_df.pivot(index='client_name', columns='hr', values='peak_percentage').fillna(0), labels=dict(x="Hour of Day", y="Client Name", color="% of Daily"), title="Peak Demand Distribution (%)", color_continuous_scale="RdBu_r", aspect="auto"), use_container_width=True)
        st.caption("Insight: Normalized heat ensures small partners' peaks are just as visible as giants. Use this to shift supply before surge events.")
    st.divider()
    DEFAULT_COMP_LIST = ["1MG", "Devyani International", "EATCLUB", "IGP", "Kisan Konnect", "Rebel Foods", "Sapphire Foods", "Wowmomo", "Licious", "Plazza", "Dotpe", "Elastic Run Corporate", "Lenskart Express", "Swish Corporate"]
    safety_defaults = [c for c in DEFAULT_COMP_LIST if c in all_clients]
    selected_comp = st.multiselect("Pick Clients to Compare", options=all_clients, default=safety_defaults)
    if selected_comp:
        comp_df = con.execute(f"SELECT client_name, hr, SUM(is_ping) as pings FROM processed_orders WHERE {get_sql_in_clause('dt', active_dates)} AND {get_sql_in_clause('client_name', selected_comp)} GROUP BY client_name, hr ORDER BY hr").df()
        st.plotly_chart(px.line(comp_df, x="hr", y="pings", color="client_name", markers=True, title="Hourly Volume Comparison"), use_container_width=True)
        st.info("💡 Insight: Overlapping lines identify high-pressure windows (e.g., 7 PM surge). Check if your fleet can handle simultaneous peaks.")