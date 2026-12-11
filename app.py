from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "online_retail_II.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
CHART_DIR = BASE_DIR / "charts"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD AND CLEAN DATA
# ==========================================

def clean_data():

    print("\nLoading original dataset...")

    df = pd.read_csv(
        INPUT_FILE,
        sep="\t",
        dtype={"Invoice": "string", "StockCode": "string"}
    )

    print("Original dataset shape:", df.shape)

    # Clean column names
    df.columns = df.columns.str.strip()

    df.rename(
        columns={"Customer ID": "CustomerID"},
        inplace=True
    )

    # Remove extra spaces
    for col in ["Invoice", "StockCode", "Description", "Country"]:
        df[col] = df[col].astype("string").str.strip()

    # Remove exact duplicates
    duplicate_count = df.duplicated().sum()
    print("Duplicate records:", duplicate_count)
    
    df = df.drop_duplicates().copy()

    # Convert data types
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )

    df["Price"] = pd.to_numeric(
        df["Price"], errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"], errors="coerce"
    ).astype("Int64")

    # Remove invalid essential records
    before = len(df)

    df = df.dropna(
        subset=[
            "Invoice",
            "StockCode",
            "InvoiceDate",
            "Quantity",
            "Price"
        ]
    ).copy()

    print("Invalid essential records removed:", before - len(df))

    # Handle missing descriptions
    df["Description"] = df["Description"].fillna("Unknown")

    # Identify cancellations
    df["IsCancellation"] = (
        df["Invoice"].str.upper().str.startswith("C", na=False)
    )

    # Identify returns
    df["IsReturn"] = (
        (df["Quantity"] < 0) &
        (~df["IsCancellation"])
    )

    # Calculate sales
    df["Sales"] = df["Quantity"] * df["Price"]

    # Create cleaned sales dataset
    sales_df = df[
        (~df["IsCancellation"]) &
        (~df["IsReturn"]) &
        (df["Price"] > 0) &
        (df["Quantity"] > 0)
    ].copy()

    sales_df.to_csv(
        PROCESSED_DIR / "cleaned_retail_sales.csv",
        index=False
    )

    # Save all cleaned transactions too
    df.to_csv(
        PROCESSED_DIR / "cleaned_retail_all.csv",
        index=False
    )

    print("\nData cleaning completed!")
    print("Cleaned sales dataset shape:", sales_df.shape)

    return sales_df


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def prepare_data(df):

    print("\nPerforming feature engineering...")

    # Aggregate transaction sales by calendar date
    daily_sales = (
        df.groupby(df["InvoiceDate"].dt.normalize())["Sales"]
        .sum()
        .reset_index()
    )

    daily_sales.columns = ["Date", "DailySales"]

    daily_sales = (
        daily_sales.sort_values("Date")
        .reset_index(drop=True)
    )

    # Date features
    daily_sales["Day"] = daily_sales["Date"].dt.day
    daily_sales["Month"] = daily_sales["Date"].dt.month
    daily_sales["Weekday"] = daily_sales["Date"].dt.weekday
    daily_sales["Year"] = daily_sales["Date"].dt.year

    # Historical sales features
    daily_sales["PreviousDaySales"] = (
        daily_sales["DailySales"].shift(1)
    )

    daily_sales["PreviousWeekSales"] = (
        daily_sales["DailySales"].shift(7)
    )

    daily_sales["RollingMean7"] = (
        daily_sales["DailySales"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    daily_sales = daily_sales.dropna().reset_index(drop=True)

    print("Feature engineering completed!")
    print("Daily sales records:", daily_sales.shape)

    return daily_sales


# ==========================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

def visualize_sales(daily_sales):

    print("\nGenerating sales visualizations...")

    # GRAPH 1: DAILY SALES TREND

    plt.figure(figsize=(12, 5))

    plt.plot(
        daily_sales["Date"],
        daily_sales["DailySales"],
        label="Daily Sales"
    )

    plt.title("Daily Retail Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "daily_sales_trend.png")
    plt.show()
    plt.close()

    # GRAPH 2: MONTHLY SALES

    monthly_sales = (
        daily_sales.groupby(
            daily_sales["Date"].dt.to_period("M")
        )["DailySales"]
        .sum()
    )

    plt.figure(figsize=(12, 5))

    monthly_sales.plot(kind="bar")

    plt.title("Monthly Retail Sales")
    plt.xlabel("Month")
    plt.ylabel("Total Sales")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "monthly_sales.png")
    plt.show()
    plt.close()

    # GRAPH 3: SALES DISTRIBUTION

    plt.figure(figsize=(10, 5))

    plt.hist(
        daily_sales["DailySales"],
        bins=30,
        edgecolor="black"
    )

    plt.title("Daily Sales Distribution")
    plt.xlabel("Daily Sales")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(CHART_DIR / "sales_distribution.png")
    plt.show()
    plt.close()

    print("EDA completed! Charts saved in charts folder.")

def customer_segmentation(df):

    print("\n========== CUSTOMER SEGMENTATION ==========")

    # 1. Remove records without Customer ID
    customer_df = df.dropna(subset=["CustomerID"]).copy()

    if customer_df["CustomerID"].nunique() < 4:
        print("Not enough unique customers for K-Means.")
        return

    # 2. Calculate RFM values
    reference_date = customer_df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = customer_df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Sales", "sum")
    ).reset_index()

    # 3. Prepare data for clustering
    features = ["Recency", "Frequency", "Monetary"]

    X = rfm[features]

    # Log transformation reduces the effect of extreme spending values
    X = np.log1p(X)

    # 4. Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 5. Apply K-Means
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    # 6. Save customer segmentation results
    output_file = PROCESSED_DIR / "customer_segments.csv"
    rfm.to_csv(output_file, index=False)

    # 7. Display cluster summary
    summary = rfm.groupby("Cluster")[features].mean().round(2)

    print("\nCustomer Cluster Summary:")
    print(summary)

    print("\nTotal Customers:", len(rfm))
    print("Number of Clusters:", rfm["Cluster"].nunique())

    # 8. Visualize customer segments
    plt.figure(figsize=(10, 6))

    plt.scatter(
        rfm["Frequency"],
        rfm["Monetary"],
        c=rfm["Cluster"],
        cmap="viridis",
        alpha=0.7
    )

    plt.title("Customer Segmentation using K-Means")
    plt.xlabel("Purchase Frequency")
    plt.ylabel("Total Spending")
    plt.colorbar(label="Customer Cluster")
    plt.tight_layout()

    plt.savefig(CHART_DIR / "customer_segmentation.png")
    plt.close()

    print("\nCustomer segmentation completed!")
    
    print("Results saved:", output_file)
    print("Chart saved: customer_segmentation.png")

# ==========================================
# ANOMALY DETECTION USING ISOLATION FOREST
# ==========================================

def detect_sales_anomalies(daily_sales):

    print("\n========== SALES ANOMALY DETECTION ==========")

    data = daily_sales[["Date", "DailySales"]].copy()

    model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    data["Anomaly"] = model.fit_predict(data[["DailySales"]])

    data["Anomaly"] = data["Anomaly"].map({
        1: "Normal",
        -1: "Anomaly"
    })

    anomalies = data[data["Anomaly"] == "Anomaly"]

    anomalies.to_csv(
        PROCESSED_DIR / "sales_anomalies.csv",
        index=False
    )

    print("Total unusual sales days:", len(anomalies))
    print(anomalies.head(10))

    plt.figure(figsize=(12, 5))
    plt.plot(data["Date"], data["DailySales"], label="Daily Sales")

    plt.scatter(
        anomalies["Date"],
        anomalies["DailySales"],
        color="red",
        label="Anomalies"
    )

    plt.title("Retail Sales Anomaly Detection")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(CHART_DIR / "sales_anomalies.png")
    plt.close()

    print("Anomaly detection completed!")


# ==========================================
# PRODUCT INTELLIGENCE
# ==========================================

def product_intelligence(df):

    print("\n========== PRODUCT INTELLIGENCE ==========")

    products = df.groupby(
        ["StockCode", "Description"]
    ).agg(
        TotalQuantity=("Quantity", "sum"),
        TotalRevenue=("Sales", "sum"),
        TotalInvoices=("Invoice", "nunique")
    ).reset_index()

    products = products.sort_values(
        "TotalRevenue",
        ascending=False
    )

    products.to_csv(
        PROCESSED_DIR / "product_intelligence.csv",
        index=False
    )

    print("\nTop 10 Revenue Generating Products:")
    print(products.head(10).to_string(index=False))

    top_products = products.head(10)

    plt.figure(figsize=(12, 6))

    plt.barh(
        top_products["Description"].astype(str).iloc[::-1],
        top_products["TotalRevenue"].iloc[::-1]
    )

    plt.title("Top 10 Products by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Product")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "top_products.png")
    plt.close()

    print("Product intelligence completed!")

# ==========================================
# BUSINESS RECOMMENDATIONS
# ==========================================

def business_recommendations(df, daily_sales):

    print("\n========== BUSINESS RECOMMENDATIONS ==========")

    recommendations = []

    recent_sales = daily_sales["DailySales"].tail(7).mean()
    previous_sales = daily_sales["DailySales"].iloc[-14:-7].mean()

    if previous_sales > 0:

        change = (
            (recent_sales - previous_sales) /
            previous_sales
        ) * 100

        if change < 0:
            recommendations.append(
                "Sales have decreased. Review marketing campaigns and customer demand."
            )
        else:
            recommendations.append(
                "Sales have increased. Identify successful products and repeat effective strategies."
            )

    customer_df = df.dropna(subset=["CustomerID"])

    customer_frequency = customer_df.groupby(
        "CustomerID"
    )["Invoice"].nunique()

    repeat_customers = (customer_frequency > 1).sum()

    recommendations.append(
        f"Identified {repeat_customers} repeat customers. "
        "Consider loyalty offers."
    )

    products = df.groupby("Description")["Sales"].sum()

    if not products.empty:
        best_product = products.idxmax()

        recommendations.append(
            f"Highest revenue product: {best_product}."
        )

    for number, recommendation in enumerate(recommendations, 1):
        print(f"{number}. {recommendation}")

    with open(
        PROCESSED_DIR / "business_recommendations.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for recommendation in recommendations:
            file.write(recommendation + "\n")

    print("Business recommendations completed!")

# ==========================================
# AI STRATEGY IMPACT ANALYZER
# ==========================================

def strategy_impact_analyzer(model, features, daily_sales):

    print("\n========== AI STRATEGY IMPACT ANALYZER ==========")

    choice = input(
        "Do you want to evaluate a business strategy? (yes/no): "
    ).strip().lower()

    if choice not in ["yes", "y"]:
        print("Strategy analysis skipped.")
        return

    # 1. Enter strategy details
    strategy = input(
        "Enter strategy name (Discount, Email Marketing, Loyalty Offer): "
    ).strip()

    if not strategy:
        print("Strategy name cannot be empty.")
        return

    # 2. Enter prediction date
    date_input = input(
        "Enter strategy date (YYYY-MM-DD): "
    )

    date = pd.to_datetime(date_input, errors="coerce")

    if pd.isna(date):
        print("Invalid date format!")
        return

    date = date.normalize()

    # 3. Get historical sales before the selected date
    history = daily_sales[
        daily_sales["Date"] < date
    ].sort_values("Date")

    if len(history) < 7:
        print("Not enough historical data for prediction.")
        return

    # 4. Prepare model input
    previous_day_sales = history.iloc[-1]["DailySales"]
    previous_week_sales = history.iloc[-7]["DailySales"]
    rolling_mean_7 = history.tail(7)["DailySales"].mean()

    input_data = pd.DataFrame([{
        "Day": date.day,
        "Month": date.month,
        "Weekday": date.weekday(),
        "Year": date.year,
        "PreviousDaySales": previous_day_sales,
        "PreviousWeekSales": previous_week_sales,
        "RollingMean7": rolling_mean_7
    }])

    input_data = input_data[features]

    # 5. Predict expected revenue
    predicted_revenue = float(model.predict(input_data)[0])

    print("\nExpected Revenue:", round(predicted_revenue, 2))

    # 6. Enter actual revenue after the strategy
    try:
        actual_revenue = float(
            input("Enter actual revenue for this date: ")
        )
    except ValueError:
        print("Please enter a valid revenue amount.")
        return

    if not np.isfinite(actual_revenue) or actual_revenue < 0:
        print("Revenue must be a valid non-negative number.")
        return

    # 7. Compare actual and predicted revenue
    difference = actual_revenue - predicted_revenue

    if predicted_revenue > 0:
        performance = (difference / predicted_revenue) * 100
    else:
        performance = 0

    if difference > 0:
        result = "Above Expected"
    elif difference < 0:
        result = "Below Expected"
    else:
        result = "As Expected"

    # 8. Display result
    print("\n========== STRATEGY RESULT ==========")
    print("Strategy:", strategy)
    print("Date:", date.date())
    print("Predicted Revenue:", round(predicted_revenue, 2))
    print("Actual Revenue:", round(actual_revenue, 2))
    print("Revenue Difference:", round(difference, 2))
    print("Performance:", round(performance, 2), "%")
    print("Result:", result)

    # 9. Save daily results in CSV
    strategy_file = PROCESSED_DIR / "strategy_performance.csv"

    new_record = pd.DataFrame([{
        "Date": date.date(),
        "Strategy": strategy,
        "PredictedRevenue": round(predicted_revenue, 2),
        "ActualRevenue": round(actual_revenue, 2),
        "RevenueDifference": round(difference, 2),
        "PerformancePercent": round(performance, 2),
        "Result": result
    }])

    new_record.to_csv(
        strategy_file,
        mode="a",
        header=not strategy_file.exists(),
        index=False
    )

    print("\nStrategy result saved successfully!")
    print("File:", strategy_file)

    # 10. Show historical strategy performance
    all_results = pd.read_csv(strategy_file)

    print("\n========== STRATEGY HISTORY ==========")

    summary = all_results.groupby("Strategy").agg(
        TotalCampaigns=("Strategy", "count"),
        AveragePerformance=("PerformancePercent", "mean"),
        AverageRevenue=("ActualRevenue", "mean")
    ).round(2)

    print(summary)
    
# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================

def train_model(daily_sales):

    print("\nTraining Random Forest model...")

    features = [
        "Day",
        "Month",
        "Weekday",
        "Year",
        "PreviousDaySales",
        "PreviousWeekSales",
        "RollingMean7"
    ]

    X = daily_sales[features]
    y = daily_sales["DailySales"]

    if len(daily_sales) < 10:
        raise ValueError(
            "Not enough daily records to train the model."
        )

    # Chronological train-test split
    split_index = int(len(daily_sales) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Predictions on test data
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    print("\n========== MODEL EVALUATION ==========")

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    # Save model
    joblib.dump(
        model,
        MODEL_DIR / "sales_prediction_model.pkl"
    )

    joblib.dump(
        features,
        MODEL_DIR / "sales_features.pkl"
    )

    print("\nModel saved successfully!")

    return model, features


# ==========================================
# 6. USER INPUT AND SALES PREDICTION
# ==========================================

def predict_sales(model, features, daily_sales):

    print("\n========== SALES PREDICTION ==========")

    print("Enter prediction date (YYYY-MM-DD):")

    date = pd.to_datetime(
        input("Date: "),
        errors="coerce"
    )

    if pd.isna(date):
        print("Invalid date format!")
        return

    date = date.normalize()

    # Use historical records strictly before the target date
    history = daily_sales[
        daily_sales["Date"] < date
    ].sort_values("Date")

    if len(history) < 7:
        print("Not enough historical data before this date.")
        return

    # Previous recorded daily sales
    previous_day_sales = history.iloc[-1]["DailySales"]

    previous_week_sales = history.iloc[-7]["DailySales"]

    rolling_mean_7 = history.tail(7)["DailySales"].mean()

    input_data = pd.DataFrame([{
        "Day": date.day,
        "Month": date.month,
        "Weekday": date.weekday(),
        "Year": date.year,
        "PreviousDaySales": previous_day_sales,
        "PreviousWeekSales": previous_week_sales,
        "RollingMean7": rolling_mean_7
    }])

    input_data = input_data[features]

    prediction = model.predict(input_data)[0]

    print("\n========== PREDICTION RESULT ==========")

    print("Prediction Date:", date.date())

    print(
        "Predicted Daily Sales:",
        round(prediction, 2)
    )


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

def main():

    try:
        df = clean_data()

        daily_sales = prepare_data(df)

        visualize_sales(daily_sales)

        customer_segmentation(df)

        detect_sales_anomalies(daily_sales)

        product_intelligence(df)

        business_recommendations(df, daily_sales)

        model, features = train_model(daily_sales)

        strategy_impact_analyzer(model, features, daily_sales)

        predict_sales(model, features, daily_sales)

        print("\n================================")
        print("RETAIL INTELLIGENCE AI COMPLETED")
        print("================================")

    except FileNotFoundError:
        print("Dataset not found! Check online_retail_II.csv.")

    except Exception as e:
        print("An error occurred:", e)


if __name__ == "__main__":
    main()
