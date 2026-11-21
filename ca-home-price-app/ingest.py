import io
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = "postgresql://housing_user:housing_password@127.0.0.1:5434/ca_housing"
CSV_PATH = "data/california_sales.csv"


def ingest_data():
    engine = create_engine(DB_URL)

    print("1. Enabling PostGIS extension and creating tables...")
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
        conn.execute(text("DROP TABLE IF EXISTS properties CASCADE;"))
        conn.execute(text("DROP TABLE IF EXISTS zip_stats CASCADE;"))

        conn.execute(text("""
            CREATE TABLE properties (
                id SERIAL PRIMARY KEY,
                close_price DOUBLE PRECISION NOT NULL,
                price_per_sqft DOUBLE PRECISION NOT NULL,
                postal_code VARCHAR(10),
                bedrooms_total INTEGER,
                bathrooms_total INTEGER,
                living_area DOUBLE PRECISION,
                lot_size_sqft DOUBLE PRECISION,
                latitude DOUBLE PRECISION NOT NULL,
                longitude DOUBLE PRECISION NOT NULL,
                geom GEOMETRY(Point, 4326)
            );
        """))

    print(f"2. Reading and cleaning {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)

    # Drop missing or zero/negative values before dividing to prevent inf/NaN
    df = df.dropna(subset=["ClosePrice", "Latitude", "Longitude", "LivingArea"])
    df = df[(df["ClosePrice"] > 0) & (df["LivingArea"] > 0)].copy()

    if "PricePerSqft" not in df.columns:
        df["PricePerSqft"] = df["ClosePrice"] / df["LivingArea"]

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["PricePerSqft"])

    df["PostalCode"] = (
        df["PostalCode"]
        .astype(str)
        .str.extract(r"(\d{5})")[0]
        .fillna("00000")
    )

    upload_df = pd.DataFrame({
        "close_price": df["ClosePrice"].astype(float),
        "price_per_sqft": df["PricePerSqft"].astype(float),
        "postal_code": df["PostalCode"],
        "bedrooms_total": df["BedroomsTotal"].fillna(0).astype(int),
        "bathrooms_total": df["BathroomsTotalInteger"].fillna(0).astype(int),
        "living_area": df["LivingArea"].astype(float),
        "lot_size_sqft": df["LotSizeSquareFeet"].fillna(0).astype(float),
        "latitude": df["Latitude"].astype(float),
        "longitude": df["Longitude"].astype(float),
    })

    print(f"3. Bulk copying {len(upload_df):,} rows into PostgreSQL via COPY...")
    buffer = io.BytesIO()
    upload_df.to_csv(buffer, index=False, header=False, lineterminator="\n")
    buffer.seek(0)

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            copy_sql = """
                COPY properties (
                    close_price, price_per_sqft, postal_code,
                    bedrooms_total, bathrooms_total, living_area,
                    lot_size_sqft, latitude, longitude
                )
                FROM STDIN WITH (FORMAT CSV)
            """
            with cur.copy(copy_sql) as copy:
                while data := buffer.read(65536):
                    copy.write(data)
        raw_conn.commit()
    except Exception as e:
        raw_conn.rollback()
        print("\nCOPY FAILED — Clean Error Message:")
        print(type(e).__name__, ":", str(e)[:600])
        return
    finally:
        raw_conn.close()

    print("4. Populating PostGIS geometry column & building spatial/attribute indexes...")
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE properties
            SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326);
        """))

        conn.execute(text("""
            CREATE INDEX idx_properties_geom ON properties USING GIST (geom);
        """))

        conn.execute(text("""
            CREATE INDEX idx_properties_similar
            ON properties (bedrooms_total, bathrooms_total, living_area);
        """))

        conn.execute(text("""
            CREATE TABLE zip_stats AS
            SELECT
                postal_code,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY close_price) AS zip_median_price,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_sqft) AS zip_median_ppsqft
            FROM properties
            GROUP BY postal_code
            UNION ALL
            SELECT
                'GLOBAL' AS postal_code,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY close_price) AS zip_median_price,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_sqft) AS zip_median_ppsqft
            FROM properties;
        """))

        conn.execute(text("""
            CREATE INDEX idx_zip_stats_code ON zip_stats (postal_code);
        """))

        row_count = conn.execute(text("SELECT COUNT(*) FROM properties;")).scalar()

    print(f"Done! Verified {row_count:,} rows loaded and indexed in PostgreSQL.")


if __name__ == "__main__":
    ingest_data()