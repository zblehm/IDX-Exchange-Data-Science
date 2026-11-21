import requests
import pandas as pd
import streamlit as st
import xgboost as xgb
from streamlit_searchbox import st_searchbox

from features import build_feature_vector

MODEL_PATH = "models/xgb_ca_housing.json"

# California bounding box: minLon, minLat, maxLon, maxLat
CA_BBOX = "-124.48,32.53,-114.13,42.01"

st.set_page_config(
    page_title="California Home Price Predictor",
    layout="wide",
)


@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)
    # Single-thread inference is fastest for 1-row predictions
    model.set_params(n_jobs=1)
    return model


def search_california_addresses(searchterm: str) -> list[tuple[str, dict]]:
    """Queries Komoot Photon API restricted to California and returns (label, metadata) tuples."""
    if not searchterm or len(searchterm.strip()) < 3:
        return []

    url = "https://photon.komoot.io/api"
    params = {
        "q": searchterm,
        "bbox": CA_BBOX,
        "limit": 8,
        "lang": "en",
    }
    headers = {"User-Agent": "CAHomePricePredictorLocalApp/1.0"}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=5)
        resp.raise_for_status()
        features = resp.json().get("features", [])
    except requests.RequestException:
        return []

    results = []
    seen_labels = set()

    for feat in features:
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [])

        # Double-check state filter (bbox is rectangular and clips parts of NV/OR/AZ)
        if props.get("state") != "California" or len(coords) < 2:
            continue

        lon, lat = coords[0], coords[1]

        # Build a clean human-readable address label
        street_parts = [props.get("housenumber"), props.get("street") or props.get("name")]
        street = " ".join(p for p in street_parts if p)
        city = props.get("city") or props.get("town") or props.get("county") or ""
        postcode = props.get("postcode") or ""

        label_parts = [p for p in [street, city, f"CA {postcode}".strip()] if p]
        label = ", ".join(label_parts)

        if label and label not in seen_labels:
            seen_labels.add(label)
            results.append((
                label,
                {
                    "label": label,
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "postcode": postcode,
                },
            ))

    return results


# --- UI Layout ---
st.title("California Home Price Predictor")
st.markdown(
    "Enter a California property address and home details to estimate its sale price "
    "using historical spatial comps and XGBoost."
)

col_input, col_output = st.columns([1, 1.4], gap="large")

with col_input:
    st.subheader("1. Property Location")
    selected_location = st_searchbox(
        search_california_addresses,
        placeholder="Start typing a California street address...",
        label="Address (California only)",
        key="ca_address_search",
        debounce=250,
    )

    if selected_location:
        st.caption(
            f"Coordinates: `{selected_location['latitude']:.5f}, {selected_location['longitude']:.5f}` "
            f"| ZIP: `{selected_location['postcode'] or 'Auto-detect from nearest comp'}`"
        )

    st.subheader("2. Property Characteristics")
    c1, c2 = st.columns(2)
    with c1:
        bedrooms = st.selectbox("Bedrooms", options=list(range(1, 8)), index=2)
    with c2:
        bathrooms = st.selectbox("Bathrooms", options=list(range(1, 8)), index=1)

    c3, c4 = st.columns(2)
    with c3:
        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=250,
            max_value=25000,
            value=1800,
            step=50,
        )
    with c4:
        lot_size = st.number_input(
            "Lot Size (sq ft)",
            min_value=0,
            max_value=500000,
            value=6000,
            step=250,
        )

    predict_clicked = st.button(
        "Predict Sale Price",
        type="primary",
        use_container_width=True,
        disabled=(selected_location is None),
    )

    if selected_location is None:
        st.info("Select an address from the dropdown above to enable prediction.")

with col_output:
    if predict_clicked and selected_location is not None:
        with st.spinner("Querying PostGIS comps & running XGBoost..."):
            model = load_model()
            features_df, general_comps, similar_comps, resolved_zip = build_feature_vector(
                latitude=selected_location["latitude"],
                longitude=selected_location["longitude"],
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                living_area=living_area,
                lot_size_sqft=lot_size,
                postal_code=selected_location["postcode"],
            )
            predicted_price = float(model.predict(features_df)[0])
            predicted_ppsqft = predicted_price / living_area

        # Headline Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Sale Price", f"${predicted_price:,.0f}")
        m2.metric("Est. Price / Sq Ft", f"${predicted_ppsqft:,.0f}")
        m3.metric(f"ZIP ({resolved_zip}) Median", f"${features_df['zip_median_price'].iloc[0]:,.0f}")

        # Map displaying subject home (red) + nearest comps (blue)
        st.subheader("Subject Property & Nearest Comps")
        subject_pin = pd.DataFrame([{
            "latitude": selected_location["latitude"],
            "longitude": selected_location["longitude"],
            "color": "#FF4B4B",
            "size": 90,
        }])
        comp_pins = general_comps[["latitude", "longitude"]].copy()
        comp_pins["color"] = "#1F77B4"
        comp_pins["size"] = 55
        map_df = pd.concat([subject_pin, comp_pins], ignore_index=True)

        st.map(map_df, latitude="latitude", longitude="longitude", color="color", size="size")

        # Tabs for engineered features and comp tables
        tab1, tab2, tab3 = st.tabs([
            f"Similar Comps ({len(similar_comps)} found)",
            "5 Nearest Comps",
            "Model Feature Vector",
        ])

        with tab1:
            if len(similar_comps) < 3:
                st.caption(
                    f"Only {len(similar_comps)} similar comp(s) found (exact beds/baths, ±10% sq ft) — "
                    "fell back to the 5 nearest general comps per training logic."
                )
            if not similar_comps.empty:
                st.dataframe(similar_comps, use_container_width=True, hide_index=True)
            else:
                st.write("No exact similar comps found nearby.")

        with tab2:
            st.dataframe(general_comps, use_container_width=True, hide_index=True)

        with tab3:
            st.dataframe(features_df.T.rename(columns={0: "Value"}), use_container_width=True)