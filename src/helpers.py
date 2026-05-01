# src/helpers.py
# Reusable helper functions for the User Lifecycle Intelligence Platform

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


# ── Styling ──────────────────────────────────────────────────────────────────

def set_style():
    """Apply consistent and clean plot styling across all charts."""
    
    sns.set_theme(style="whitegrid")
    
    plt.rcParams.update({
        # ── Figure ─────────────────────────────
        "figure.dpi": 120,
        "figure.figsize": (8, 5),

        # ── Typography ─────────────────────────
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,

        # ── Grid ───────────────────────────────
        "axes.grid": True,
        "grid.alpha": 0.3,

        # ── Clean look ─────────────────────────
        "axes.spines.top": False,
        "axes.spines.right": False,

        # ── Legend ─────────────────────────────
        "legend.frameon": False
    })


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_all_data(base_path="../datasets/"):
    """Load all tables and return as a dictionary of DataFrames."""
    tables = [
        "customers", "sessions", "events",
        "orders", "order_items", "products", "reviews"
    ]

    data = {}
    for table in tables:
        path = f"{base_path}{table}.csv"
        df = pd.read_csv(path)
        data[table] = df
        print(f"{table}: {df.shape}")

    return data


# ── Data Quality ──────────────────────────────────────────────────────────────

def audit_table(df):
    """Return basic data quality metrics."""
    return pd.DataFrame({
        "dtype": df.dtypes,
        "nulls": df.isnull().sum(),
        "null_%": (df.isnull().mean() * 100).round(2),
        "unique": df.nunique()
    })


# ── Funnel Analysis ───────────────────────────────────────────────────────────

def compute_funnel(events_df):
    """
    Compute session-level funnel metrics.
    Returns stage-wise sessions, conversion rate, and drop-off rate.
    """
    stages = ["page_view", "add_to_cart", "checkout", "purchase"]

    funnel_data = []
    base_sessions = events_df.loc[
        events_df["event_type"] == "page_view", "session_id"
    ].nunique()

    prev_sessions = None

    for stage in stages:
        sessions = events_df.loc[
            events_df["event_type"] == stage, "session_id"
        ].nunique()

        conversion_rate = (sessions / base_sessions * 100) if base_sessions else 0
        drop_off_rate = (
            ((prev_sessions - sessions) / prev_sessions * 100)
            if prev_sessions else 0
        )

        funnel_data.append({
            "stage": stage,
            "sessions": sessions,
            "conversion_rate": round(conversion_rate, 2),
            "drop_off_rate": round(drop_off_rate, 2)
        })

        prev_sessions = sessions

    return pd.DataFrame(funnel_data)


def plot_funnel(funnel_df, title="Conversion Funnel", save_path=None):
    """Plot funnel as horizontal bar chart."""
    set_style()

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        funnel_df["stage"][::-1],
        funnel_df["sessions"][::-1],
        height=0.5
    )

    for bar, (_, row) in zip(bars, funnel_df[::-1].iterrows()):
        ax.text(
            bar.get_width() + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{row['sessions']:,} ({row['conversion_rate']}%)",
            va="center"
        )

    ax.set_title(title)
    ax.set_xlabel("Number of Sessions")

    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}")
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    plt.show()


# ── Retention Analysis ────────────────────────────────────────────────────────

def build_cohort_table(orders_df):
    """
    Build monthly cohort retention table.
    Rows = cohort month, Columns = months since first order
    Values = % of users retained
    """
    df = orders_df.copy()

    df["order_time"] = pd.to_datetime(df["order_time"])
    df["order_month"] = df["order_time"].dt.to_period("M")

    # First purchase month per user
    first_order = df.groupby("customer_id")["order_month"].min()
    df = df.join(first_order.rename("cohort_month"), on="customer_id")

    # Months since first purchase
    df["months_since"] = (df["order_month"] - df["cohort_month"]).apply(lambda x: x.n)

    # Cohort aggregation
    cohort = (
        df.groupby(["cohort_month", "months_since"])["customer_id"]
        .nunique()
        .reset_index()
    )

    cohort_pivot = cohort.pivot(
        index="cohort_month",
        columns="months_since",
        values="customer_id"
    )

    cohort_size = cohort_pivot[0]

    retention = cohort_pivot.divide(cohort_size, axis=0) * 100

    return retention.round(2)


# ── Formatting ────────────────────────────────────────────────────────────────

def fmt_usd(value):
    return f"${value:,.2f}"


def fmt_pct(value):
    return f"{value:.1f}%" 