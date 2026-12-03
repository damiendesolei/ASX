# -*- coding: utf-8 -*-
"""
Created on Tue Nov 10 11:55:37 2026

@author: azz
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


DATA_PATH = r"F:\AXS\20261203\\"

prices = pd.read_parquet(DATA_PATH+ "asx_prices.parquet")

#df = prices[prices.ticker=='DRO.AX']
#prices = prices[prices['date'] <= '2026-11-15']

#EXTRA_TICKERS = ['ITS.AX','SEN.AX','AR9.AX','PRO.AX','CYB.AX','FCT.AX']     
EXTRA_TICKERS = ['DRO.AX','NOL.AX']                            # ADDED: tickers to always chart, skipping all filters

def add_macd(df, fast=12, slow=26, signal=9, price_col='close'):
    """
    计算 MACD，返回在原 df 基础上新增 DIF / DEA / MACD 三列的新 DataFrame
    参数默认 (12, 26, 9)，与通达信/同花顺一致
    """
    df = df.copy()

    # 1. 快慢 EMA —— 关键：adjust=False 才是递推式 EMA，与国内软件一致
    ema_fast = df[price_col].ewm(span=fast, adjust=False).mean()
    ema_slow = df[price_col].ewm(span=slow, adjust=False).mean()

    # 2. DIF（快线）
    df['DIF'] = ema_fast - ema_slow

    # 3. DEA（慢线 / 信号线）
    df['DEA'] = df['DIF'].ewm(span=signal, adjust=False).mean()

    # 4. MACD 柱 —— 国内软件习惯 ×2
    df['MACD'] = (df['DIF'] - df['DEA']) #* 2

    return df

# 假设 df 的索引是 DatetimeIndex，列至少包含 close
# df = add_macd(df)


def add_macd_signals(df):
    df = add_macd(df)
    # DIF 上穿 DEA = 金叉（1），下穿 = 死叉（-1）
    cross_up   = (df['DIF'] > df['DEA']) & (df['DIF'].shift(1) <= df['DEA'].shift(1))
    cross_down = (df['DIF'] < df['DEA']) & (df['DIF'].shift(1) >= df['DEA'].shift(1))

    df['signal'] = 0
    df.loc[cross_up,   'signal'] = 1
    df.loc[cross_down, 'signal'] = -1
    return df



last2 = sorted(prices['date'].unique())[-2:]              # last two dates in the data
plotted = []                                              # tickers that get a chart

for ticker, df in prices.groupby('ticker'):
    is_extra = ticker in EXTRA_TICKERS                    # ADDED
    df = add_macd_signals(df)
    cross = df.loc[(df['signal'] == 1) & df['date'].isin(last2), 'date']
    if cross.empty and not is_extra:                      # CHANGED: extras skip the cross-up check
        continue

    df['MA5'] = df['close'].rolling(5, min_periods=1).mean()   # ADDED: 7-day moving average of close (full history)
    lines = []
    for n in (90, 45, 15):                                 # 90-, 60- and 30-day regressions
        reg = df[df['date'] >= df['date'].max() - pd.Timedelta(days=n)]
        x = (reg['date'] - reg['date'].iloc[0]).dt.days
        #slope, intercept = np.polyfit(x, reg['MA5'], 1)   # CHANGED: regress on MA5 (was close)
        slope, intercept = np.polyfit(x, reg['close'], 1)
        lines.append((n, reg['date'], intercept + slope * x, slope))
    if not is_extra:                                       # CHANGED: filters below only apply to non-extra tickers
        # if min(l[3] for l in lines if l[0] != 60) <= 0:       # 90- and 30-day slopes must be positive (60-day is chart only)
        #     continue
        s_3, s_2, s_1 = (l[3] for l in lines)             # slopes, in the order of `for n in (90, 60, 30)`
        if not (0 < s_3 < s_2 < s_1):                     # require 0 < 90-day < 60-day < 30-day slope
            continue
        vol_1w = (df['high'] / df['low'] - 1).tail(5).mean()   # weekly ADR: simple average of daily (high/low - 1), last 5 trading days
        if not vol_1w >= 0.03:                            # most recent week's volatility must be >= 3% (NaN is skipped too)
            continue
        if not df['close'].ewm(span=50, adjust=False).mean().iloc[-1] > 1:   # most recent EMA(50) must be > 1
            continue
    plotted.append(ticker)

    ### Print ###
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})   # CHANGED: taller MACD panel (was [3, 1])
    ax1.set_title(ticker)
    # --- CHANGED: candlesticks instead of close line ---
    cc = np.where(df['close'] >= df['open'], 'red', 'green')          # red = up, green = down (same as MACD bars)
    ax1.vlines(df.date, df['low'], df['high'], color=cc, lw=0.8)      # wicks
    ax1.bar(df.date, df['close'] - df['open'], bottom=df['open'], color=cc, width=0.7)  # bodies
    #ax1.plot(df.date, df['MA5'], color='black', ls=':', lw=1, label='MA(5)')   # a5-day moving average
    # --- ADDED: EMA(9), EMA(21), EMA(51) ---
    for span, c in ((9, 'navy'), (21, 'darkorange'), (50, 'magenta')):
        ax1.plot(df.date, df['close'].ewm(span=span, adjust=False).mean(), color=c, lw=1, label=f'EMA({span})')
    for (n, d, y, _), c in zip(lines, ('purple', 'brown', 'teal')):   
        ax1.plot(d, y, color=c, ls='--', alpha=0.3, label=f'{n}-day regression')   # 1-aplpha: 70% transparent
    ax1.legend()

    ax2.plot(df.date, df['DIF'], label='DIF (MACD)', color='blue')
    ax2.plot(df.date, df['DEA'], label='DEA', color='orange')
    colors = np.where(df['MACD'] >= 0, 'red', 'green')
    ax2.bar(df.date, df['MACD'], color=colors, width=0.7)             # width: bigger -> wider bars
    ax2.axhline(0, color='gray', lw=0.8)
    # vertical lines for ALL cross_up (gold) and cross_down (blue) -.-.-
    for sig, c in ((1, 'gold'), (-1, 'dodgerblue')):
        for d in df.loc[df['signal'] == sig, 'date']:
            ax1.axvline(d, color=c, lw=1, alpha=0.5, ls='-.')          # 1-aplpha: 50% transparent
            ax2.axvline(d, color=c, lw=1, alpha=0.5, ls='-.')         
    ax2.legend()
    plt.tight_layout()
    fig.savefig(DATA_PATH + ticker + ".png", dpi=150)     # save the charts
    plt.show()

missing = set(EXTRA_TICKERS) - set(prices['ticker'].unique())   # ADDED: warn about tickers not in the data
if missing:                                                     # ADDED
    print("Extra tickers not found in data:", sorted(missing))  # ADDED

pd.Series(plotted, name='ticker').to_csv(DATA_PATH + "macd_cross_up_tickers.csv", index=False)
