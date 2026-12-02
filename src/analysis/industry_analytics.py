
import pandas as pd


def generate_industry_analytics(df, industry):
    """
    Generate business KPIs based on the detected industry.
    Only calculates metrics when the required columns exist.
    """

    analytics = {
        "industry": industry,
        "kpis": {},
        "messages": []
    }

    # Normalize industry name
    industry = industry.lower().strip()

    # --------------------------------------------------
    # TELECOM ANALYTICS
    # --------------------------------------------------

    if industry == "telecom":

        # Average monthly bill
        if "monthly_bill" in df.columns:
            analytics["kpis"]["average_monthly_bill"] = round(
                df["monthly_bill"].mean(), 2
            )

        # Average customer tenure
        if "tenure" in df.columns:
            analytics["kpis"]["average_tenure"] = round(
                df["tenure"].mean(), 2
            )

        # Average data usage
        if "data_usage_gb" in df.columns:
            analytics["kpis"]["average_data_usage_gb"] = round(
                df["data_usage_gb"].mean(), 2
            )

        # Total complaints
        if "complaint_count" in df.columns:
            analytics["kpis"]["total_complaints"] = int(
                df["complaint_count"].sum()
            )

        # Recharge frequency
        if "recharge_frequency" in df.columns:
            analytics["kpis"]["average_recharge_frequency"] = round(
                df["recharge_frequency"].mean(), 2
            )

        analytics["messages"].append(
            "Telecom business analytics generated from available columns."
        )

    # --------------------------------------------------
    # AUTOMOTIVE ANALYTICS
    # --------------------------------------------------

    elif industry == "automotive":

        # Vehicle sales
        if "vehicle_id" in df.columns:
            analytics["kpis"]["total_vehicles"] = int(
                df["vehicle_id"].nunique()
            )

        # Average vehicle price
        if "vehicle_price" in df.columns:
            analytics["kpis"]["average_vehicle_price"] = round(
                df["vehicle_price"].mean(), 2
            )

        # Service visits
        if "service_visits" in df.columns:
            analytics["kpis"]["total_service_visits"] = int(
                df["service_visits"].sum()
            )

        analytics["messages"].append(
            "Automotive business analytics generated from available columns."
        )

    # --------------------------------------------------
    # OTHER / UNKNOWN INDUSTRIES
    # --------------------------------------------------

    else:
        analytics["messages"].append(
            "Industry-specific analytics are not available yet. "
            "Generic analytics can still be used."
        )

    if not analytics["kpis"]:
        analytics["messages"].append(
            "No supported KPI could be calculated from the available columns."
        )

    return analytics
