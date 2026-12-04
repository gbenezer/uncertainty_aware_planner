import streamlit as st


# Dashboard styling
def apply_styles():
    st.markdown(
        """
        <style>

        /* Theme colors */
        :root {
            --navy: #1D2B42;
            --navy-hover: #2A3F57;
            --navy-selected: #304D60;
            --teal: #52D6BD;
            --teal-dark: #0D9488;
            --background: #F4F7FB;
            --border: #E2E8F0;
            --text: #172B42;
            --muted: #64748B;
        }

        /* Main application */
        .stApp {
            background-color: var(--background);
        }

        .block-container {
            max-width: 1500px;
            padding-top: 1.2rem !important;
            padding-bottom: 3rem;
            margin-top: 0 !important;
        }

        /* Hide Streamlit header */
        [data-testid="stHeader"] {
            display: none !important;
        }

        [data-testid="stToolbar"] {
            display: none !important;
        }

        [data-testid="stDecoration"] {
            display: none !important;
        }

        #MainMenu {
            visibility: hidden;
        }

        /* Remove empty header space */
        [data-testid="stAppViewContainer"] {
            padding-top: 0 !important;
        }

        /* Sidebar background */
        [data-testid="stSidebar"] {
            background-color: var(--navy);
        }

        [data-testid="stSidebar"] > div {
            background-color: var(--navy);
        }

        [data-testid="stSidebarContent"] {
            padding-top: 1.5rem;
        }

        /* Sidebar headings */
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] h5 {
            color: #FFFFFF !important;
        }

        /* Sidebar captions */
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #A9BBD0 !important;
        }

        /* Sidebar dividers */
        [data-testid="stSidebar"] hr {
            border-color: #34465A !important;
        }

        /* Sidebar navigation buttons */
        [data-testid="stSidebar"] .stButton button {
            width: 100%;
            min-height: 49px;
            display: flex;
            align-items: center;
            justify-content: flex-start;
            text-align: left;
            padding: 12px 18px;
            border-radius: 10px;
            font-size: 15px;
            font-weight: 500;
            box-shadow: none;
            transition:
                background-color 0.2s ease,
                border-color 0.2s ease;
        }

        /* Navigation button text */
        [data-testid="stSidebar"] .stButton button p {
            font-size: 15px;
            font-weight: inherit;
            color: inherit !important;
        }

        /* Unselected navigation buttons */
        [data-testid="stSidebar"] .stButton button[kind="secondary"] {
            background-color: transparent !important;
            color: #DCE6F0 !important;
            border: 1px solid transparent !important;
        }

        /* Navigation hover */
        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
            background-color: var(--navy-hover) !important;
            color: #FFFFFF !important;
            border-color: transparent !important;
        }

        /* Selected navigation button */
        [data-testid="stSidebar"] .stButton button[kind="primary"] {
            background-color: var(--navy-selected) !important;
            color: #FFFFFF !important;
            border: 1px solid #3B6470 !important;
            border-left: 4px solid var(--teal) !important;
            font-weight: 600 !important;
        }

        /* Selected navigation hover */
        [data-testid="stSidebar"] .stButton button[kind="primary"]:hover {
            background-color: #395D70 !important;
            color: #FFFFFF !important;
            border-color: var(--teal) !important;
        }

        /* Keyboard focus */
        [data-testid="stSidebar"] .stButton button:focus-visible {
            outline: 2px solid var(--teal) !important;
            outline-offset: 2px;
        }

        /* Navigation spacing */
        [data-testid="stSidebar"] .stButton {
            margin-bottom: 5px;
        }

        /* Main headings */
        h1, h2, h3 {
            color: var(--text);
            letter-spacing: -0.5px;
        }

        /* Dashboard title */
        h1 {
            font-weight: 750;
            font-size: 2.2rem;
        }

        /* KPI cards */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px 24px;
            box-shadow: 0 3px 12px rgba(20, 40, 61, 0.04);
        }

        /* KPI numbers */
        [data-testid="stMetricValue"] {
            font-size: 32px;
            font-weight: 700;
            color: var(--text);
        }

        /* KPI labels */
        [data-testid="stMetricLabel"] {
            font-size: 14px;
            color: var(--muted);
        }

        /* Store and product selectors */
        [data-testid="stSelectbox"] {
            border-radius: 10px;
        }

        /* Input appearance */
        [data-baseweb="select"] > div {
            border-radius: 10px;
            border-color: var(--border);
        }

        /* Content containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px;
        }

        /* Main primary buttons */
        section.main .stButton button[kind="primary"],
        section.main .stFormSubmitButton button[kind="primary"] {
            background-color: var(--teal-dark);
            border-color: var(--teal-dark);
            color: #FFFFFF;
            border-radius: 9px;
        }

        /* Primary button hover */
        section.main .stButton button[kind="primary"]:hover,
        section.main .stFormSubmitButton button[kind="primary"]:hover {
            background-color: #0F766E;
            border-color: #0F766E;
        }

        /* Demand explanation */
        .demand-unit-note {
            padding: 12px 16px;
            background-color: #EAF4F3;
            border: 1px solid #D0E9E5;
            border-radius: 10px;
            color: #28534F;
            font-size: 14px;
            margin: 14px 0 20px;
        }

        /* Dashboard eyebrow */
        .dashboard-eyebrow {
            color: var(--teal-dark);
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 1.3px;
            text-transform: uppercase;
            margin-bottom: 6px;
        }

        /* Dashboard subtitle */
        .dashboard-subtitle {
            color: var(--muted);
            font-size: 15px;
            margin-bottom: 20px;
        }

        /* Plotly charts */
        [data-testid="stPlotlyChart"] {
            background-color: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 10px;
            overflow: hidden;
        }

        /* Data tables */
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
        }

        /* Radio controls outside sidebar */
        section.main [data-testid="stRadio"] {
            margin-top: 8px;
        }

        /* Smaller screens */
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem !important;
            }

            [data-testid="stMetric"] {
                padding: 14px;
            }

            [data-testid="stMetricValue"] {
                font-size: 26px;
            }

            h1 {
                font-size: 1.7rem;
            }
        }

        </style>
        """,
        unsafe_allow_html=True,
    )
