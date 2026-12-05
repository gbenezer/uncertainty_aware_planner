import streamlit as st


# Dashboard styling
def apply_styles():
    st.html(
        """
        <style>
        @import url(
            'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap'
        );

        /* Theme colors */
        :root {
            --navy: #151D31;
            --navy-light: #222D44;
            --mint: #65B994;
            --blue: #5687CF;
            --purple: #8C78CC;
            --red: #B85F69;
            --gold: #D6AD51;
            --text: #273148;
            --muted: #758195;
            --background: #F5F7FA;
            --border: #E1E7EC;
        }

        /* Remove Streamlit header */
        [data-testid="stHeader"] {
            display: none !important;
        }

        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {
            display: none !important;
        }

        #MainMenu {
            visibility: hidden;
        }

        /* Remove top white space */
        html, body {
            margin: 0 !important;
            padding: 0 !important;
            background: var(--background) !important;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: var(--background) !important;
        }

        [data-testid="stAppViewContainer"] {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 1500px !important;
            padding-top: 0.35rem !important;
            padding-bottom: 2rem !important;
            margin-top: 0 !important;
        }

        /* Typography */
        html, body, p, span, label, button, input {
            font-family: 'DM Sans', sans-serif;
        }

        h1, h2, h3, h4 {
            font-family: 'Manrope', sans-serif;
            letter-spacing: -0.035em;
            color: var(--text);
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(
                180deg,
                #1C2439 0%,
                #141B2B 62%,
                #192231 100%
            ) !important;
            border-right: 1px solid #2A3449;
        }

        [data-testid="stSidebar"] > div {
            background: transparent !important;
        }

        [data-testid="stSidebarContent"] {
            padding-top: 1rem;
        }

        /* Sidebar branding */
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 20px 12px 30px;
        }

        .brand-mark {
            width: 46px;
            height: 46px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 13px;
            background: linear-gradient(
                135deg,
                #76C9AC,
                #6999DD 58%,
                #9681DA
            );
            color: #1A2B43;
            font-size: 27px;
            font-weight: 800;
            box-shadow: 0 5px 23px rgba(91, 158, 214, .25);
        }

        .brand-name {
            color: #FFFFFF;
            font-size: 22px;
            font-weight: 800;
            letter-spacing: -0.7px;
        }

        .brand-name span {
            color: #83CDAF;
        }

        .brand-caption {
            color: #A0AEC5;
            font-size: 10px;
            letter-spacing: 1.4px;
            font-weight: 600;
            margin-top: 3px;
        }

        /* Workspace label */
        .nav-heading {
            font-size: 11px;
            color: #95A2B8;
            font-weight: 700;
            letter-spacing: 2px;
            margin: 12px 12px 16px;
        }

        /* Sidebar navigation */
        [data-testid="stSidebar"] .stButton button {
            min-height: 51px;
            width: 100%;
            padding: 12px 17px;
            border-radius: 12px;
            justify-content: flex-start;
            text-align: left;
            font-size: 14px;
            font-weight: 550;
            box-shadow: none;
            transition: all .2s ease;
        }

        /* Unselected pages */
        [data-testid="stSidebar"]
        .stButton button[kind="secondary"] {
            background: transparent !important;
            color: #ADB8CA !important;
            border: 1px solid transparent !important;
        }

        [data-testid="stSidebar"]
        .stButton button[kind="secondary"]:hover {
            background: #29384A !important;
            color: #FFFFFF !important;
            border-color: #34495E !important;
        }

        /* Selected page */
        [data-testid="stSidebar"]
        .stButton button[kind="primary"] {
            background: linear-gradient(
                90deg,
                #29453F 0%,
                #283648 70%,
                #28364A 100%
            ) !important;
            color: #FFFFFF !important;
            border: 1px solid #3A5E58 !important;
            border-left: 4px solid #78C69D !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 17px rgba(0,0,0,.08);
        }

        /* Sidebar footer */
        .side-footer {
            margin: 36px 9px 10px;
            padding: 18px;
            border-radius: 14px;
            background: #202C3D;
            border: 1px solid #354156;
        }

        .side-footer-top {
            font-size: 10px;
            letter-spacing: 1.5px;
            color: #85C8B1;
            font-weight: 800;
            margin-bottom: 9px;
        }

        .side-footer-title {
            font-size: 14px;
            color: #FFFFFF;
            font-weight: 700;
        }

        .side-footer-sub {
            color: #9CAAC0;
            font-size: 12px;
            margin-top: 6px;
        }

        /* Hero banner */
        .hero {
            position: relative;
            overflow: hidden;
            border-radius: 20px;
            min-height: 175px;
            margin: 0 0 24px;
            padding: 28px 33px;
            background: linear-gradient(
                110deg,
                #1A273C 0%,
                #243A51 55%,
                #304562 100%
            );
            box-shadow: 0 10px 30px rgba(30, 48, 76, .10);
        }

        .hero-content {
            position: relative;
            z-index: 2;
            max-width: 700px;
        }

        .hero-eyebrow {
            color: #8DDAB9;
            font-weight: 800;
            font-size: 11px;
            letter-spacing: 2px;
        }

        .hero h1 {
            font-size: clamp(28px, 3vw, 41px);
            font-weight: 800;
            line-height: 1.2;
            margin: 12px 0 10px;
            color: #FFFFFF !important;
        }

        .hero h1 span {
            color: #84D8B4;
        }

        .hero p {
            font-size: 15px;
            color: #CCD8E4;
            line-height: 1.7;
            margin: 0;
        }

        .hero-decor {
            position: absolute;
            right: 8%;
            top: -30px;
            font-size: 185px;
            color: #A9BCE8;
            opacity: .14;
            transform: rotate(-5deg);
        }

        .hero-orb {
            position: absolute;
            border-radius: 50%;
            pointer-events: none;
        }

        .orb-one {
            width: 230px;
            height: 230px;
            top: -100px;
            right: -30px;
            background: #7DCFA9;
            opacity: .12;
            filter: blur(24px);
        }

        .orb-two {
            width: 180px;
            height: 180px;
            right: 16%;
            bottom: -125px;
            background: #9A8FE6;
            opacity: .16;
            filter: blur(30px);
        }

        /* Product selection panel */
        .st-key-filter_panel {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 22px 27px;
            margin-bottom: 25px;
            box-shadow: 0 5px 23px rgba(35,53,75,.04);
        }

        .panel-kicker {
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 1.8px;
            color: #609D89;
            margin-bottom: 9px;
        }

        .st-key-filter_panel h4 {
            margin-bottom: 18px;
            font-weight: 750;
        }

        /* Inputs */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {
            background: #F7F9FC !important;
            border: 1px solid #E4E9F0 !important;
            border-radius: 11px !important;
        }

        [data-baseweb="select"] > div:focus-within,
        [data-baseweb="input"] > div:focus-within {
            border-color: #7CBBA6 !important;
            box-shadow: 0 0 0 2px #75BEA020;
        }

        /* Date picker */
        [data-testid="stDateInput"] input {
            background: #F7F9FC;
            color: #29374C;
            font-weight: 550;
        }

        /* Section headings */
        .section-kicker {
            color: #648F80;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 1.9px;
            margin: 18px 0 12px;
        }

        /* KPI cards */
        [data-testid="stMetric"] {
            position: relative;
            min-height: 145px;
            background: #FFFFFF !important;
            border: 1px solid #E3E8EF !important;
            border-radius: 20px !important;
            padding: 24px 27px !important;
            box-shadow: 0 6px 22px rgba(36,52,75,.045);
            overflow: hidden;
        }

        /* KPI accent bar */
        [data-testid="stMetric"]::before {
            content: "";
            position: absolute;
            top: 18px;
            bottom: 18px;
            left: 0;
            width: 4px;
            border-radius: 0 4px 4px 0;
            background: linear-gradient(
                180deg,
                #77D0AF,
                #6B98DE,
                #9480D4
            );
        }

        /* KPI labels */
        [data-testid="stMetricLabel"] {
            font-size: 13px;
            color: #778397;
            font-weight: 600;
            letter-spacing: .2px;
        }

        /* KPI values */
        [data-testid="stMetricValue"] {
            font-family: 'Manrope', sans-serif;
            font-size: 37px;
            font-weight: 800;
            letter-spacing: -1.5px;
        }

        /* First KPI - blue */
        [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"]:nth-child(1)
        [data-testid="stMetricValue"] {
            color: #5687CF;
        }

        /* Second KPI - green */
        [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"]:nth-child(2)
        [data-testid="stMetricValue"] {
            color: #65A585;
        }

        /* Third KPI - red */
        [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"]:nth-child(3)
        [data-testid="stMetricValue"] {
            color: #B85F69;
        }

        /* Demand information note */
        .unit-note {
            display: flex;
            align-items: center;
            gap: 13px;
            padding: 16px 20px;
            margin: 19px 0 28px;
            border-radius: 13px;
            border: 1px solid #D3E4DC;
            background: linear-gradient(
                100deg,
                #EAF4EF,
                #F6F9F7
            );
            color: #456658;
            font-size: 14px;
            line-height: 1.7;
        }

        .unit-icon {
            color: #629E83;
            font-size: 19px;
            font-weight: 700;
        }

        /* Workspace heading */
        .workspace-header {
            display: flex;
            align-items: center;
            padding: 10px 4px 20px;
        }

        .workspace-title {
            font-family: 'Manrope', sans-serif;
            color: #263149;
            font-weight: 800;
            font-size: 23px;
            letter-spacing: -0.6px;
        }

        .workspace-description {
            color: #8993A4;
            font-size: 13px;
            margin-top: 7px;
        }

        /* Main workspace card */
        .st-key-workspace_panel {
            background: #FFFFFF;
            border: 1px solid #E0E7ED;
            border-radius: 22px;
            padding: 27px 30px;
            box-shadow: 0 8px 28px rgba(31,49,74,.045);
        }

        /* Charts */
        [data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border-radius: 13px;
            overflow: hidden;
        }

        /* Main buttons */
        [data-testid="stMain"] .stButton button[kind="primary"],
        [data-testid="stMain"]
        .stFormSubmitButton button[kind="primary"] {
            background: linear-gradient(
                110deg,
                #67BDA1,
                #5C93CA
            ) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px;
            font-weight: 700;
            box-shadow: 0 4px 14px rgba(75,137,168,.18);
        }

        [data-testid="stMain"] .stButton button[kind="primary"]:hover,
        [data-testid="stMain"]
        .stFormSubmitButton button[kind="primary"]:hover {
            filter: brightness(.95);
        }

        /* Secondary buttons */
        [data-testid="stMain"] .stButton button[kind="secondary"] {
            background: #F5F7FB;
            border: 1px solid #E1E7EF;
            border-radius: 10px;
            color: #334155;
        }

        /* Dividers */
        hr {
            border-color: #E8ECF2 !important;
        }

        /* Tables */
        [data-testid="stDataFrame"] {
            border-radius: 13px;
            overflow: hidden;
        }

        /* Footer */
        .bottom-credit {
            text-align: center;
            color: #A0AABC;
            font-size: 11px;
            padding: 28px 0 9px;
        }

        /* Responsive */
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"],
            .block-container {
                padding: 0.5rem 1rem 2rem !important;
            }

            .hero {
                padding: 23px;
                min-height: 150px;
            }

            .hero h1 {
                font-size: 27px;
            }

            .st-key-filter_panel,
            .st-key-workspace_panel {
                padding: 18px;
            }

            [data-testid="stMetric"] {
                padding: 17px 20px !important;
                min-height: 110px;
            }

            [data-testid="stMetricValue"] {
                font-size: 29px;
            }
        }

        </style>
        """
    )
