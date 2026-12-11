
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("task1_marketplace_delivery_sla_raw.csv")

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nExact Duplicate Rows:", df.duplicated().sum())
print("Duplicate Order IDs:", df["order_id"].duplicated().sum())

os.makedirs("output", exist_ok=True)

date_columns = [
    "order_date",
    "shipped_at",
    "delivered_at",
    "updated_at"
]

for col in date_columns:
    df[col] = pd.to_datetime(
        df[col],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

df["courier"] = (
    df["courier"]
    .str.strip()
    .str.lower()
    .replace({
        "shipquick": "ShipQuick",
        "fastbee": "FastBee",
        "blue dart": "BlueDart",
        "bluedart": "BlueDart"
    })
)

df["order_status"] = (
    df["order_status"]
    .str.strip()
    .str.title()
)

df["payment_status"] = (
    df["payment_status"]
    .str.strip()
    .str.title()
)

df["is_test_order"] = (
    df["is_test_order"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": True, "no": False})
)

df["promised_days"] = pd.to_numeric(
    df["promised_days"],
    errors="coerce"
)

df["order_value"] = pd.to_numeric(
    df["order_value"],
    errors="coerce"
)

df = df.sort_values(
    "updated_at",
    na_position="first"
)

df = df.drop_duplicates(
    subset="order_id",
    keep="last"
).copy()

print("Remaining Rows:", len(df))
print("Unique Order IDs:", df["order_id"].nunique())
print("Couriers:", df["courier"].unique())


print("Missing Delivery Dates:")
print(df[df["delivered_at"].isna()][["order_id", "order_status"]])

print("\nInvalid Promised Days:")
print(df[df["promised_days"] < 0][["order_id", "promised_days"]])


eligible_df = df[
    (df["order_status"] == "Delivered") &
    (df["delivered_at"] >= pd.Timestamp("2026-05-01")) &
    (df["delivered_at"] < pd.Timestamp("2026-06-01")) &
    (df["is_test_order"] == False) &
    (df["shipped_at"].notna()) &
    (df["promised_days"].notna()) &
    (df["promised_days"] >= 0)
].copy()


print("Total Eligible Orders:", len(eligible_df))

print(eligible_df[
    ["order_id", "courier", "shipped_at",
     "delivered_at", "promised_days"]
].to_string(index=False))


eligible_df["actual_transit_days"] = (
    eligible_df["delivered_at"] -
    eligible_df["shipped_at"]
).dt.days


print(eligible_df[
    ["order_id", "courier", "promised_days",
     "actual_transit_days"]
].to_string(index=False))


eligible_df["delivery_status"] = np.where(
    eligible_df["actual_transit_days"] <= eligible_df["promised_days"],
    "On Time",
    "Late"
)


print(eligible_df[
    ["order_id", "courier", "actual_transit_days",
     "promised_days", "delivery_status"]
].to_string(index=False))


summary_df = (
    eligible_df
    .groupby("courier")
    .agg(
        eligible_orders=("order_id", "count"),
        on_time_orders=(
            "delivery_status",
            lambda x: (x == "On Time").sum()
        )
    )
    .reset_index()
)

summary_df["on_time_rate"] = (
    summary_df["on_time_orders"] /
    summary_df["eligible_orders"]
)

summary_df["on_time_rate_percentage"] = (
    summary_df["on_time_rate"] * 100
)

print(summary_df.to_string(index=False))

sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=summary_df,
    x="courier",
    y="on_time_rate"
)

plt.title("On-Time Delivery Rate by Courier")
plt.xlabel("Courier")
plt.ylabel("On-Time Delivery Rate")
plt.ylim(0, 1.15)

for i, value in enumerate(summary_df["on_time_rate"]):
    ax.text(
        i,
        value + 0.03,
        f"{value:.0%}",
        ha="center",
        fontweight="bold"
    )

plt.tight_layout()
plt.savefig("output/on_time_rate.png")
plt.show()


delivery_counts = (
    eligible_df
    .groupby(["courier", "delivery_status"])
    .size()
    .unstack(fill_value=0)
)

delivery_counts.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5)
)

plt.title("On-Time vs Late Deliveries by Courier")
plt.xlabel("Courier")
plt.ylabel("Number of Orders")
plt.xticks(rotation=0)
plt.legend(title="Delivery Status")

plt.tight_layout()
plt.savefig("output/delivery_status.png")
plt.show()


comparison_df = eligible_df.melt(
    id_vars=["order_id", "courier"],
    value_vars=["actual_transit_days", "promised_days"],
    var_name="delivery_metric",
    value_name="days"
)

plt.figure(figsize=(10, 5))

sns.barplot(
    data=comparison_df,
    x="order_id",
    y="days",
    hue="delivery_metric"
)

plt.title("Actual vs Promised Delivery Days")
plt.xlabel("Order ID")
plt.ylabel("Number of Days")

plt.tight_layout()
plt.savefig("output/actual_vs_promised.png")
plt.show()

summary_df.to_csv(
    "output/courier_delivery_summary.csv",
    index=False
)

eligible_df.to_csv(
    "output/cleaned_delivery_data.csv",
    index=False
)

df.to_csv(
    "output/full_cleaned_dataset.csv",
    index=False
)

