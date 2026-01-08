import pandas as pd
import numpy as np
import pandas_ta as ta  # 一个比 TA-Lib 更易用的 pandas 集成库


class DataProcessor:
    """
    数据处理类：负责特征提取、清洗与对齐
    """

    def __init__(self):
        pass

    def clean_kline_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        基础清洗：处理空值、重复值，并按时间排序
        """
        if df.empty:
            return df

        # 1. 去重与排序
        df = df.drop_duplicates(subset=['date']).sort_values('date')

        # 2. 处理缺失值 (A 股停牌期间数据可能缺失)
        # 填充方式：开盘/收盘/高/低用前值填充，成交量填0
        df[['open', 'close', 'high', 'low']] = df[['open', 'close', 'high', 'low']].ffill()
        df['volume'] = df['volume'].fillna(0)

        return df

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征工程：添加技术指标
        利用向量化运算，避免使用 for 循环
        """
        # 使用 pandas_ta 快速计算指标
        # MA (移动平均线)
        df['MA5'] = ta.sma(df['close'], length=5)
        df['MA20'] = ta.sma(df['close'], length=20)

        # RSI (强弱指标)
        df['RSI'] = ta.rsi(df['close'], length=14)

        # MACD
        macd = ta.macd(df['close'])
        df = pd.concat([df, macd], axis=1)

        # Volatility (波动率：过去20天的收盘价标准差)
        df['volatility'] = df['close'].rolling(window=20).std()

        return df

    def add_labels(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        """
        标注层：计算未来 horizon 天的收益率，作为 ML 训练的 Target
        """
        # 计算未来 N 日的收益率 (Shift 向上平移)
        df['target_return'] = df['close'].shift(-horizon) / df['close'] - 1
        return df

    def normalize_features(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """
        归一化：类似于 CV 中的 Tensor Scaling
        常用 Z-Score 或 Min-Max
        """
        df_norm = df.copy()
        for col in feature_cols:
            if col in df_norm.columns:
                mean = df_norm[col].mean()
                std = df_norm[col].std()
                df_norm[col] = (df_norm[col] - mean) / (std + 1e-9)
        return df_norm

    def handle_extreme_values(self, df: pd.DataFrame, col: str):
        """
        去极值：金融数据常有长尾分布，利用 3-Sigma 原理或百分位盖帽
        """
        upper = df[col].quantile(0.99)
        lower = df[col].quantile(0.01)
        df[col] = np.clip(df[col], lower, upper)
        return df