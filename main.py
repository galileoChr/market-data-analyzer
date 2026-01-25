"""
Market Pattern Analyzer
=======================
A Streamlit app for analyzing market structure patterns:
- Session-based analysis (Asian, London, NY)
- Retracement detection
- MA touch events
- Statistical significance testing

Upload your OHLCV data (MT5 CSV format) and get quantified results.
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime, time
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# ============================================================================
# DATA PARSING
# ============================================================================

def parse_mt5_csv(file_content: str) -> pd.DataFrame:
    """
    Parse MT5 CSV export format.

    Expected format:
    <DATE>	<TIME>	<OPEN>	<HIGH>	<LOW>	<CLOSE>	<TICKVOL>	<VOL>	<SPREAD>
    2024.09.02	01:00:00	2502.34	2504.58	2501.84	2503.34	1830	0	5
    """
    # Read with tab separator
    df = pd.read_csv(
        io.StringIO(file_content),
        sep='\t',
        parse_dates=False
    )

    # Clean column names (remove < and >)
    df.columns = [col.replace('<', '').replace('>', '').lower() for col in df.columns]

    # Combine date and time into datetime
    df['datetime'] = pd.to_datetime(
        df['date'].astype(str) + ' ' + df['time'].astype(str),
        format='%Y.%m.%d %H:%M:%S'
    )

    # Rename columns to standard format
    df = df.rename(columns={
        'open': 'open',
        'high': 'high',
        'low': 'low',
        'close': 'close',
        'tickvol': 'volume'
    })

    # Select and sort
    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    return df


def parse_ninjatrader_csv(file_content: str) -> pd.DataFrame:
    """
    Parse NinjaTrader CSV export format.

    Expected format:
    Date,Time,Open,High,Low,Close,Volume
    20240902,010000,2502.34,2504.58,2501.84,2503.34,1830

    Or with semicolons:
    Date;Time;Open;High;Low;Close;Volume
    """
    # Try comma first, then semicolon
    for sep in [',', ';']:
        try:
            df = pd.read_csv(io.StringIO(file_content), sep=sep)
            if len(df.columns) >= 6:
                break
        except:
            continue

    # Normalize column names
    df.columns = [col.lower().strip() for col in df.columns]

    # NinjaTrader has date as YYYYMMDD and time as HHMMSS
    if 'date' in df.columns and 'time' in df.columns:
        # Convert to strings and pad time with zeros
        df['date'] = df['date'].astype(str)
        df['time'] = df['time'].astype(str).str.zfill(6)

        # Combine and parse
        df['datetime'] = pd.to_datetime(
            df['date'] + df['time'],
            format='%Y%m%d%H%M%S'
        )

    if 'volume' not in df.columns:
        df['volume'] = 0

    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    return df


def parse_tradingview_csv(file_content: str) -> pd.DataFrame:
    """
    Parse TradingView CSV export format.

    Expected format:
    time,open,high,low,close,Volume
    2024-09-02T01:00:00Z,2502.34,2504.58,2501.84,2503.34,1830
    """
    df = pd.read_csv(io.StringIO(file_content))

    # Normalize column names
    df.columns = [col.lower().strip() for col in df.columns]

    # TradingView uses 'time' column with ISO format
    if 'time' in df.columns:
        df['datetime'] = pd.to_datetime(df['time'])

    if 'volume' not in df.columns:
        df['volume'] = 0

    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    return df


def parse_generic_csv(file_content: str) -> pd.DataFrame:
    """
    Parse generic OHLCV CSV (tries common formats).
    """
    # Try comma first, then tab, then semicolon
    for sep in [',', '\t', ';']:
        try:
            df = pd.read_csv(io.StringIO(file_content), sep=sep)
            if len(df.columns) >= 5:
                break
        except:
            continue

    # Normalize column names
    df.columns = [col.lower().strip() for col in df.columns]

    # Try to find datetime column
    datetime_cols = ['datetime', 'date', 'time', 'timestamp', 'date/time']
    dt_col = None
    for col in datetime_cols:
        if col in df.columns:
            dt_col = col
            break

    # Handle separate date and time columns
    if dt_col is None and 'date' in df.columns and 'time' in df.columns:
        df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str))
    elif dt_col:
        df['datetime'] = pd.to_datetime(df[dt_col])
    else:
        # Try first column as datetime
        df['datetime'] = pd.to_datetime(df.iloc[:, 0])

    # Ensure required columns exist
    required = ['open', 'high', 'low', 'close']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if 'volume' not in df.columns:
        df['volume'] = 0

    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    return df


def detect_and_parse(file_content: str) -> pd.DataFrame:
    """
    Auto-detect format and parse.

    Supported formats:
    - MT5: <DATE> <TIME> <OPEN> ... (tab-separated)
    - NinjaTrader: Date,Time,Open,High,Low,Close,Volume (YYYYMMDD,HHMMSS)
    - TradingView: time,open,high,low,close,Volume (ISO datetime)
    - Generic: datetime/date,open,high,low,close,volume
    """
    # Check for MT5 format markers
    if '<DATE>' in file_content or '<OPEN>' in file_content:
        return parse_mt5_csv(file_content)

    # Check for NinjaTrader format (date as 8 digits like 20240902)
    lines = file_content.strip().split('\n')
    if len(lines) > 1:
        first_data_line = lines[1] if len(lines) > 1 else ''
        # NinjaTrader has YYYYMMDD format (8 digits) as first field
        first_field = first_data_line.split(',')[0].split(';')[0].strip()
        if first_field.isdigit() and len(first_field) == 8:
            return parse_ninjatrader_csv(file_content)

    # Check for TradingView format (ISO datetime with T and Z)
    if 'T' in file_content and 'Z' in file_content and 'time,open' in file_content.lower():
        return parse_tradingview_csv(file_content)

    # Fall back to generic parser
    return parse_generic_csv(file_content)


# ============================================================================
# SESSION LABELING
# ============================================================================

# Session definitions (UTC times)
SESSIONS = {
    'asian': {'start': time(0, 0), 'end': time(8, 0)},
    'london': {'start': time(8, 0), 'end': time(16, 0)},
    'new_york': {'start': time(13, 0), 'end': time(21, 0)},
}


def label_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add session labels to each candle.
    """
    df = df.copy()
    df['hour'] = df['datetime'].dt.hour

    def get_session(hour):
        if 0 <= hour < 8:
            return 'asian'
        elif 8 <= hour < 13:
            return 'london'
        elif 13 <= hour < 21:
            return 'new_york'
        else:
            return 'overnight'

    df['session'] = df['hour'].apply(get_session)
    df['date'] = df['datetime'].dt.date

    return df


def get_session_data(df: pd.DataFrame, session_name: str) -> list:
    """
    Extract session-level data (one entry per session instance).

    Returns list of dicts with:
    - date: session date
    - open: first candle open
    - high: session high
    - low: session low
    - close: last candle close
    - range: high - low
    - direction: 'up' if close > open else 'down'
    - candles: list of candle data
    """
    df = label_sessions(df)
    session_df = df[df['session'] == session_name].copy()

    sessions = []
    for date, group in session_df.groupby('date'):
        if len(group) < 2:
            continue

        group = group.sort_values('datetime')

        session_open = group.iloc[0]['open']
        session_high = group['high'].max()
        session_low = group['low'].min()
        session_close = group.iloc[-1]['close']
        session_range = session_high - session_low

        # Calculate max retracement during session
        direction = 'up' if session_close >= session_open else 'down'

        # Track price progression to find max retracement
        running_high = group.iloc[0]['high']
        running_low = group.iloc[0]['low']
        max_retracement_pct = 0.0

        for i, row in group.iterrows():
            if direction == 'up':
                running_high = max(running_high, row['high'])
                if running_high > session_open:
                    move = running_high - session_open
                    retrace = running_high - row['low']
                    if move > 0:
                        max_retracement_pct = max(max_retracement_pct, retrace / move)
            else:
                running_low = min(running_low, row['low'])
                if running_low < session_open:
                    move = session_open - running_low
                    retrace = row['high'] - running_low
                    if move > 0:
                        max_retracement_pct = max(max_retracement_pct, retrace / move)

        sessions.append({
            'date': date,
            'open': session_open,
            'high': session_high,
            'low': session_low,
            'close': session_close,
            'range': session_range,
            'direction': direction,
            'max_retracement_pct': max_retracement_pct,
            'num_candles': len(group)
        })

    return sessions


# ============================================================================
# PATTERN DETECTION
# ============================================================================

def calculate_ma(df: pd.DataFrame, period: int) -> pd.Series:
    """Calculate simple moving average."""
    return df['close'].rolling(window=period).mean()


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range."""
    high = df['high']
    low = df['low']
    close = df['close'].shift(1)

    tr1 = high - low
    tr2 = abs(high - close)
    tr3 = abs(low - close)

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()

    return atr


def detect_ma_touches(df: pd.DataFrame, ma_period: int = 20,
                      touch_threshold: float = 0.1,
                      lookahead: int = 5) -> list:
    """
    Detect when price touches a moving average and analyze outcome.

    Args:
        df: OHLCV dataframe
        ma_period: MA period
        touch_threshold: How close (in ATR units) price needs to be to MA
        lookahead: Number of candles to check for reversal

    Returns:
        List of touch events with outcomes
    """
    df = df.copy()
    df['ma'] = calculate_ma(df, ma_period)
    df['atr'] = calculate_atr(df)

    events = []

    for i in range(ma_period + 14, len(df) - lookahead):
        row = df.iloc[i]
        ma = row['ma']
        atr = row['atr']

        if pd.isna(ma) or pd.isna(atr) or atr == 0:
            continue

        # Check if price touched MA (low touched from above or high touched from below)
        touch_distance = atr * touch_threshold

        touched_from_above = (row['low'] <= ma + touch_distance) and (row['open'] > ma)
        touched_from_below = (row['high'] >= ma - touch_distance) and (row['open'] < ma)

        if not (touched_from_above or touched_from_below):
            continue

        approach = 'from_above' if touched_from_above else 'from_below'

        # Analyze outcome over lookahead period
        future = df.iloc[i+1:i+1+lookahead]

        if approach == 'from_above':
            # Expecting bounce up
            max_move_up = future['high'].max() - row['close']
            max_move_down = row['close'] - future['low'].min()
            reversed = max_move_up > max_move_down
            reversal_magnitude = max_move_up / atr if reversed else -max_move_down / atr
        else:
            # Expecting bounce down (price came from below, touched MA)
            # Actually, if price is below MA and touches it, we might expect rejection down
            # OR continuation through - let's check for bounce in original direction
            max_move_down = row['close'] - future['low'].min()
            max_move_up = future['high'].max() - row['close']
            reversed = max_move_down > max_move_up  # Rejected at MA, went back down
            reversal_magnitude = max_move_down / atr if reversed else -max_move_up / atr

        events.append({
            'datetime': row['datetime'],
            'ma_value': ma,
            'price': row['close'],
            'approach': approach,
            'reversed': reversed,
            'reversal_magnitude': reversal_magnitude,
            'atr': atr
        })

    return events


def detect_support_resistance_tests(df: pd.DataFrame,
                                    lookback: int = 20,
                                    threshold_atr: float = 0.3,
                                    lookahead: int = 5) -> list:
    """
    Detect tests of recent support/resistance levels.
    """
    df = df.copy()
    df['atr'] = calculate_atr(df)

    events = []

    for i in range(lookback + 14, len(df) - lookahead):
        row = df.iloc[i]
        atr = row['atr']

        if pd.isna(atr) or atr == 0:
            continue

        # Find recent swing high/low
        lookback_data = df.iloc[i-lookback:i]
        recent_high = lookback_data['high'].max()
        recent_low = lookback_data['low'].min()

        threshold = atr * threshold_atr

        # Test of resistance (price approaching recent high)
        testing_resistance = abs(row['high'] - recent_high) <= threshold
        # Test of support (price approaching recent low)
        testing_support = abs(row['low'] - recent_low) <= threshold

        if not (testing_resistance or testing_support):
            continue

        level_type = 'resistance' if testing_resistance else 'support'
        level_price = recent_high if testing_resistance else recent_low

        # Analyze outcome
        future = df.iloc[i+1:i+1+lookahead]

        if level_type == 'resistance':
            # Did it reject (go down) or break through?
            broke_through = future['high'].max() > recent_high + threshold
            rejected = future['low'].min() < row['low'] - atr
            outcome = 'broke' if broke_through else ('rejected' if rejected else 'neutral')
        else:
            # Support test
            broke_through = future['low'].min() < recent_low - threshold
            rejected = future['high'].max() > row['high'] + atr
            outcome = 'broke' if broke_through else ('rejected' if rejected else 'neutral')

        events.append({
            'datetime': row['datetime'],
            'level_type': level_type,
            'level_price': level_price,
            'test_price': row['high'] if level_type == 'resistance' else row['low'],
            'outcome': outcome,
            'atr': atr
        })

    return events


# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

def calculate_statistics(events: list, success_key: str, success_value=True) -> dict:
    """
    Calculate base rates and statistical significance.
    """
    if not events:
        return {
            'total_events': 0,
            'successes': 0,
            'base_rate': 0,
            'p_value': 1.0,
            'ci_low': 0,
            'ci_high': 0,
            'significant': False
        }

    total = len(events)

    if callable(success_value):
        successes = sum(1 for e in events if success_value(e[success_key]))
    else:
        successes = sum(1 for e in events if e[success_key] == success_value)

    base_rate = successes / total if total > 0 else 0

    # Binomial test against 50% (random)
    if total > 0:
        # Two-sided test
        result = stats.binomtest(successes, total, 0.5, alternative='two-sided')
        p_value = result.pvalue
        ci = result.proportion_ci(confidence_level=0.95)
        ci_low, ci_high = ci.low, ci.high
    else:
        p_value = 1.0
        ci_low, ci_high = 0, 0

    return {
        'total_events': total,
        'successes': successes,
        'base_rate': base_rate,
        'p_value': p_value,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'significant': p_value < 0.05
    }


def analyze_session_retracements(sessions: list, threshold: float = 0.5) -> dict:
    """
    Analyze session retracement statistics.
    """
    for s in sessions:
        s['hit_threshold'] = s['max_retracement_pct'] >= threshold

    stats_result = calculate_statistics(sessions, 'hit_threshold', True)

    # Additional metrics
    retracement_pcts = [s['max_retracement_pct'] for s in sessions]
    stats_result['mean_retracement'] = np.mean(retracement_pcts) if retracement_pcts else 0
    stats_result['median_retracement'] = np.median(retracement_pcts) if retracement_pcts else 0
    stats_result['std_retracement'] = np.std(retracement_pcts) if retracement_pcts else 0
    stats_result['retracements'] = retracement_pcts

    return stats_result


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_retracement_distribution(retracements: list, threshold: float) -> go.Figure:
    """
    Plot histogram of retracement percentages.
    """
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=[r * 100 for r in retracements],
        nbinsx=20,
        name='Retracement %',
        marker_color='#6366f1'
    ))

    # Add threshold line
    fig.add_vline(
        x=threshold * 100,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Threshold: {threshold*100:.0f}%"
    )

    fig.update_layout(
        title='Distribution of Session Retracements',
        xaxis_title='Retracement %',
        yaxis_title='Count',
        template='plotly_dark',
        height=400
    )

    return fig


def plot_candlestick_with_sessions(df: pd.DataFrame, num_candles: int = 200) -> go.Figure:
    """
    Plot candlestick chart with session coloring.
    """
    df = label_sessions(df.tail(num_candles).copy())

    fig = go.Figure()

    # Add candlesticks
    fig.add_trace(go.Candlestick(
        x=df['datetime'],
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Price'
    ))

    # Color sessions with rectangles
    session_colors = {
        'asian': 'rgba(99, 102, 241, 0.1)',      # Indigo
        'london': 'rgba(34, 197, 94, 0.1)',       # Green
        'new_york': 'rgba(239, 68, 68, 0.1)',     # Red
        'overnight': 'rgba(156, 163, 175, 0.1)'  # Gray
    }

    fig.update_layout(
        title='Price Chart with Sessions',
        xaxis_title='Time',
        yaxis_title='Price',
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        height=500
    )

    return fig


def plot_ma_touch_outcomes(events: list) -> go.Figure:
    """
    Plot MA touch reversal outcomes.
    """
    if not events:
        fig = go.Figure()
        fig.add_annotation(text="No MA touch events detected",
                          xref="paper", yref="paper", x=0.5, y=0.5)
        return fig

    # Count outcomes
    from_above_reversed = sum(1 for e in events if e['approach'] == 'from_above' and e['reversed'])
    from_above_continued = sum(1 for e in events if e['approach'] == 'from_above' and not e['reversed'])
    from_below_reversed = sum(1 for e in events if e['approach'] == 'from_below' and e['reversed'])
    from_below_continued = sum(1 for e in events if e['approach'] == 'from_below' and not e['reversed'])

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name='Reversed',
        x=['From Above', 'From Below'],
        y=[from_above_reversed, from_below_reversed],
        marker_color='#22c55e'
    ))

    fig.add_trace(go.Bar(
        name='Continued',
        x=['From Above', 'From Below'],
        y=[from_above_continued, from_below_continued],
        marker_color='#ef4444'
    ))

    fig.update_layout(
        title='MA Touch Outcomes',
        barmode='group',
        template='plotly_dark',
        height=400
    )

    return fig


# ============================================================================
# STREAMLIT APP
# ============================================================================

def main():
    st.set_page_config(
        page_title="Market Pattern Analyzer",
        layout="wide"
    )

    st.title("Market Pattern Analyzer")
    st.markdown("""
    Upload your OHLCV data to analyze market structure patterns:
    - **Session Analysis**: Asian, London, NY session behavior
    - **Retracement Detection**: Quantify mean-reversion tendencies
    - **MA Touch Analysis**: Do MA touches produce reversals?
    - **Support/Resistance Tests**: How often do levels hold?
    """)

    # Sidebar for configuration
    st.sidebar.header("Configuration")

    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload OHLCV CSV",
        type=['csv'],
        help="MT5 export, TradingView export, or generic OHLCV CSV"
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to get started")

        # Show expected format
        st.markdown("### Expected CSV Format (MT5)")
        st.code("""
<DATE>	<TIME>	<OPEN>	<HIGH>	<LOW>	<CLOSE>	<TICKVOL>	<VOL>	<SPREAD>
2024.09.02	01:00:00	2502.34	2504.58	2501.84	2503.34	1830	0	5
        """)
        return

    # Parse data
    try:
        file_content = uploaded_file.read().decode('utf-8')
        df = detect_and_parse(file_content)
        st.sidebar.success(f"Loaded {len(df)} candles")
    except Exception as e:
        st.error(f"Error parsing file: {e}")
        return

    # Data summary
    st.sidebar.markdown("### Data Summary")
    st.sidebar.write(f"**Start:** {df['datetime'].min()}")
    st.sidebar.write(f"**End:** {df['datetime'].max()}")
    st.sidebar.write(f"**Candles:** {len(df)}")

    # Analysis parameters
    st.sidebar.markdown("### Analysis Parameters")

    retracement_threshold = st.sidebar.slider(
        "Retracement Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Minimum retracement % to count as 'hit'"
    )

    ma_period = st.sidebar.selectbox(
        "MA Period",
        options=[10, 20, 50, 100, 200],
        index=1
    )

    session_to_analyze = st.sidebar.selectbox(
        "Session to Analyze",
        options=['asian', 'london', 'new_york'],
        index=0
    )

    # Main content - tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Session Analysis",
        "MA Touch Analysis",
        "S/R Analysis",
        "Raw Data"
    ])

    # ========== TAB 1: Session Analysis ==========
    with tab1:
        st.header(f"{session_to_analyze.title()} Session Analysis")

        sessions = get_session_data(df, session_to_analyze)

        if not sessions:
            st.warning("No sessions found in data")
        else:
            stats_result = analyze_session_retracements(sessions, retracement_threshold)

            # Key metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Retracement Rate",
                    f"{stats_result['base_rate']*100:.1f}%",
                    help=f"% of sessions that retraced ≥{retracement_threshold*100:.0f}%"
                )

            with col2:
                st.metric(
                    "Sample Size",
                    stats_result['total_events'],
                    help="Number of sessions analyzed"
                )

            with col3:
                significant = "Yes" if stats_result['significant'] else "No"
                st.metric(
                    "Statistically Significant?",
                    significant,
                    help=f"p-value: {stats_result['p_value']:.4f}"
                )

            with col4:
                st.metric(
                    "95% CI",
                    f"{stats_result['ci_low']*100:.1f}% - {stats_result['ci_high']*100:.1f}%",
                    help="95% confidence interval for true rate"
                )

            # Additional stats
            st.markdown("### Retracement Statistics")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Mean Retracement", f"{stats_result['mean_retracement']*100:.1f}%")
            with col2:
                st.metric("Median Retracement", f"{stats_result['median_retracement']*100:.1f}%")
            with col3:
                st.metric("Std Dev", f"{stats_result['std_retracement']*100:.1f}%")

            # Distribution plot
            st.plotly_chart(
                plot_retracement_distribution(stats_result['retracements'], retracement_threshold),
                use_container_width=True
            )

            # Interpretation
            st.markdown("### Interpretation")

            if stats_result['significant'] and stats_result['base_rate'] > 0.55:
                st.success(f"""
                **Strong Pattern Detected**: {session_to_analyze.title()} sessions show a 
                statistically significant tendency to retrace ≥{retracement_threshold*100:.0f}% 
                of their move ({stats_result['base_rate']*100:.1f}% of the time).
                
                This is significantly better than random (50%) with p={stats_result['p_value']:.4f}.
                """)
            elif stats_result['significant'] and stats_result['base_rate'] < 0.45:
                st.info(f"""
                **Trending Pattern**: {session_to_analyze.title()} sessions tend to NOT retrace 
                ≥{retracement_threshold*100:.0f}% (only {stats_result['base_rate']*100:.1f}% do).
                
                This suggests trend continuation is more common than mean-reversion.
                """)
            else:
                st.warning(f"""
                **No Strong Edge**: The {stats_result['base_rate']*100:.1f}% retracement rate 
                is not statistically different from random (p={stats_result['p_value']:.4f}).
                
                More data or a different threshold may reveal patterns.
                """)

            # Session details table
            with st.expander("View Session Details"):
                session_df = pd.DataFrame(sessions)
                st.dataframe(session_df, use_container_width=True)

    # ========== TAB 2: MA Touch Analysis ==========
    with tab2:
        st.header(f"MA{ma_period} Touch Analysis")

        ma_events = detect_ma_touches(df, ma_period=ma_period)

        if not ma_events:
            st.warning("No MA touch events detected. Try adjusting parameters.")
        else:
            ma_stats = calculate_statistics(ma_events, 'reversed', True)

            # Key metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Reversal Rate",
                    f"{ma_stats['base_rate']*100:.1f}%",
                    help="% of MA touches that resulted in reversal"
                )

            with col2:
                st.metric("Total Touches", ma_stats['total_events'])

            with col3:
                significant = "Yes" if ma_stats['significant'] else "No"
                st.metric("Significant?", significant)

            with col4:
                st.metric(
                    "95% CI",
                    f"{ma_stats['ci_low']*100:.1f}% - {ma_stats['ci_high']*100:.1f}%"
                )

            # Outcome plot
            st.plotly_chart(
                plot_ma_touch_outcomes(ma_events),
                use_container_width=True
            )

            # Breakdown by approach direction
            st.markdown("### Breakdown by Approach Direction")

            from_above = [e for e in ma_events if e['approach'] == 'from_above']
            from_below = [e for e in ma_events if e['approach'] == 'from_below']

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Price Approaching from Above**")
                if from_above:
                    above_stats = calculate_statistics(from_above, 'reversed', True)
                    st.write(f"Reversal Rate: {above_stats['base_rate']*100:.1f}%")
                    st.write(f"Sample Size: {above_stats['total_events']}")
                    st.write(f"p-value: {above_stats['p_value']:.4f}")
                else:
                    st.write("No events")

            with col2:
                st.markdown("**Price Approaching from Below**")
                if from_below:
                    below_stats = calculate_statistics(from_below, 'reversed', True)
                    st.write(f"Reversal Rate: {below_stats['base_rate']*100:.1f}%")
                    st.write(f"Sample Size: {below_stats['total_events']}")
                    st.write(f"p-value: {below_stats['p_value']:.4f}")
                else:
                    st.write("No events")

            # Events table
            with st.expander("View MA Touch Events"):
                events_df = pd.DataFrame(ma_events)
                st.dataframe(events_df, use_container_width=True)

    # ========== TAB 3: S/R Analysis ==========
    with tab3:
        st.header("Support/Resistance Test Analysis")

        sr_events = detect_support_resistance_tests(df)

        if not sr_events:
            st.warning("No S/R test events detected.")
        else:
            # Separate support and resistance
            support_events = [e for e in sr_events if e['level_type'] == 'support']
            resistance_events = [e for e in sr_events if e['level_type'] == 'resistance']

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Support Tests")
                if support_events:
                    rejected = sum(1 for e in support_events if e['outcome'] == 'rejected')
                    broke = sum(1 for e in support_events if e['outcome'] == 'broke')
                    neutral = sum(1 for e in support_events if e['outcome'] == 'neutral')

                    st.metric("Total Tests", len(support_events))
                    st.metric("Hold Rate", f"{rejected/len(support_events)*100:.1f}%")

                    st.write(f"- Held (rejected): {rejected}")
                    st.write(f"- Broke through: {broke}")
                    st.write(f"- Neutral: {neutral}")
                else:
                    st.write("No support tests found")

            with col2:
                st.markdown("### Resistance Tests")
                if resistance_events:
                    rejected = sum(1 for e in resistance_events if e['outcome'] == 'rejected')
                    broke = sum(1 for e in resistance_events if e['outcome'] == 'broke')
                    neutral = sum(1 for e in resistance_events if e['outcome'] == 'neutral')

                    st.metric("Total Tests", len(resistance_events))
                    st.metric("Hold Rate", f"{rejected/len(resistance_events)*100:.1f}%")

                    st.write(f"- Held (rejected): {rejected}")
                    st.write(f"- Broke through: {broke}")
                    st.write(f"- Neutral: {neutral}")
                else:
                    st.write("No resistance tests found")

            # Events table
            with st.expander("View S/R Test Events"):
                events_df = pd.DataFrame(sr_events)
                st.dataframe(events_df, use_container_width=True)

    # ========== TAB 4: Raw Data ==========
    with tab4:
        st.header("Raw Data")

        # Price chart
        st.plotly_chart(
            plot_candlestick_with_sessions(df),
            use_container_width=True
        )

        # Data table
        st.dataframe(df, use_container_width=True)

        # Download processed data
        csv = df.to_csv(index=False)
        st.download_button(
            "Download Processed Data",
            csv,
            "processed_data.csv",
            "text/csv"
        )


if __name__ == "__main__":
    main()