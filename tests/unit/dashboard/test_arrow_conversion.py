import pandas as pd
from streamlit import dataframe_util


def test_dataframe_round_trips_through_arrow():
    """st.dataframe needs a pyarrow that supports the installed NumPy."""
    scenarios_df = pd.DataFrame(
        {"scenario": ["pod-scenarios", "dns-outage"], "fitness_score": [1.5, 0.25]}
    )

    arrow_bytes = dataframe_util.convert_pandas_df_to_arrow_bytes(scenarios_df)

    restored_df = dataframe_util.convert_arrow_bytes_to_pandas_df(arrow_bytes)
    pd.testing.assert_frame_equal(restored_df, scenarios_df)
