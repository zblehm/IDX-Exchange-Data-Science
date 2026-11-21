import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = "postgresql://housing_user:housing_password@127.0.0.1:5434/ca_housing"

# Exact feature order expected by your trained models
FEATURE_COLUMNS = [
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "bed_bath_ratio",
    "LivingArea",
    "LotSizeSquareFeet",
    "knn_5_similar_median_price",
    "knn_5_median_price",
    "knn_5_similar_median_ppsqft",
    "knn_5_median_ppsqft",
    "zip_median_price",
    "zip_median_ppsqft",
]

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(DB_URL)
    return _engine


def build_feature_vector(
    latitude: float,
    longitude: float,
    bedrooms: int,
    bathrooms: int,
    living_area: float,
    lot_size_sqft: float,
    postal_code: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Queries PostGIS for comps and ZIP aggregates, returning:
      1. Single-row DataFrame with exact FEATURE_COLUMNS order
      2. DataFrame of the 5 general nearest comps (for map display)
      3. DataFrame of the up-to-5 similar nearest comps (for map display)
      4. The resolved 5-digit ZIP code used for lookup
    """
    engine = get_engine()

    # Handle bed_bath_ratio safely if bathrooms == 0
    bed_bath_ratio = float(bedrooms) / float(bathrooms) if bathrooms > 0 else np.nan

    min_area = 0.90 * living_area
    max_area = 1.10 * living_area

    with engine.connect() as conn:
        # 1. Standard 5-NN (uses GiST index via <-> operator)
        general_query = text("""
            SELECT
                close_price,
                price_per_sqft,
                postal_code,
                bedrooms_total,
                bathrooms_total,
                living_area,
                latitude,
                longitude,
                ROUND((ST_Distance(
                    geom::geography,
                    ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
                ) / 1609.344)::numeric, 2) AS distance_miles
            FROM properties
            ORDER BY geom <-> ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)
            LIMIT 5;
        """)
        general_comps = pd.read_sql(
            general_query, conn, params={"lat": latitude, "lon": longitude}
        )

        knn_5_median_price = float(general_comps["close_price"].median())
        knn_5_median_ppsqft = float(general_comps["price_per_sqft"].median())

        # 2. Similar 5-NN (exact beds, exact baths, +/- 10% living area)
        similar_query = text("""
            SELECT
                close_price,
                price_per_sqft,
                postal_code,
                bedrooms_total,
                bathrooms_total,
                living_area,
                latitude,
                longitude,
                ROUND((ST_Distance(
                    geom::geography,
                    ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography
                ) / 1609.344)::numeric, 2) AS distance_miles
            FROM properties
            WHERE bedrooms_total = :beds
              AND bathrooms_total = :baths
              AND living_area BETWEEN :min_area AND :max_area
            ORDER BY geom <-> ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)
            LIMIT 5;
        """)
        similar_comps = pd.read_sql(
            similar_query,
            conn,
            params={
                "lat": latitude,
                "lon": longitude,
                "beds": int(bedrooms),
                "baths": int(bathrooms),
                "min_area": min_area,
                "max_area": max_area,
            },
        )

        # Apply your min_similar=3 fallback rule
        if len(similar_comps) >= 3:
            knn_5_similar_median_price = float(similar_comps["close_price"].median())
            knn_5_similar_median_ppsqft = float(similar_comps["price_per_sqft"].median())
        else:
            knn_5_similar_median_price = knn_5_median_price
            knn_5_similar_median_ppsqft = knn_5_median_ppsqft

        # 3. Resolve ZIP code (use Photon's postcode if available, else nearest neighbor's ZIP)
        resolved_zip = None
        if postal_code:
            digits = "".join(ch for ch in str(postal_code) if ch.isdigit())
            if len(digits) >= 5:
                resolved_zip = digits[:5]

        if not resolved_zip and not general_comps.empty:
            resolved_zip = str(general_comps.iloc[0]["postal_code"])

        # 4. Lookup ZIP aggregates with GLOBAL fallback
        zip_query = text("""
            SELECT zip_median_price, zip_median_ppsqft
            FROM zip_stats
            WHERE postal_code = :zip_code
            LIMIT 1;
        """)
        zip_row = conn.execute(zip_query, {"zip_code": resolved_zip or ""}).fetchone()

        if zip_row is None:
            zip_row = conn.execute(
                zip_query, {"zip_code": "GLOBAL"}
            ).fetchone()

        zip_median_price = float(zip_row[0])
        zip_median_ppsqft = float(zip_row[1])

    # Assemble single-row feature DataFrame in exact model order
    features_df = pd.DataFrame([{
        "BedroomsTotal": int(bedrooms),
        "BathroomsTotalInteger": int(bathrooms),
        "bed_bath_ratio": bed_bath_ratio,
        "LivingArea": float(living_area),
        "LotSizeSquareFeet": float(lot_size_sqft),
        "knn_5_similar_median_price": knn_5_similar_median_price,
        "knn_5_median_price": knn_5_median_price,
        "knn_5_similar_median_ppsqft": knn_5_similar_median_ppsqft,
        "knn_5_median_ppsqft": knn_5_median_ppsqft,
        "zip_median_price": zip_median_price,
        "zip_median_ppsqft": zip_median_ppsqft,
    }])[FEATURE_COLUMNS]

    return features_df, general_comps, similar_comps, (resolved_zip or "N/A")