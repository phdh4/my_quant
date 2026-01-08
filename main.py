import akshare as ak
import pandas as pd
import numpy as np
import time
from tqdm import tqdm


class QuantStockPicker:
    def __init__(self):
        self.stock_list = []
        self.factor_data = []

    def get_all_stock_codes(self):
        """获取全市场 A 股代码快照"""
        print("正在获取全市场股票列表...")
        # 获取实时行情快照，包含代码、名称、最新价、PE、换手率等基础指标
        df_snapshot = ak.stock_zh_a_spot_em()
        # 简单过滤：剔除ST、剔除退市、剔除北交所(可选)
        df_snapshot = df_snapshot[~df_snapshot['名称'].str.contains("ST|退")]
        df_snapshot = df_snapshot[df_snapshot['代码'].str.startswith(('60', '00', '30'))]
        return df_snapshot

    def fetch_historical_data(self, symbol, days=60):
        """抓取单只股票历史数据"""
        try:
            # 获取最近 60 天的数据足够计算短期均线和 RSI
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                    start_date="20230101", adjust="qfq")
            return df.tail(days)
        except Exception as e:
            # print(f"Error fetching {symbol}: {e}")
            return None

    def calculate_factors(self, df):
        """因子计算引擎（特征工程）"""
        factors = {}
        # 1. 动量因子：近20日涨幅 (Momentum)
        close = df['收盘'].values
        factors['momentum'] = (close[-1] - close[-20]) / close[-20] if len(close) >= 20 else 0

        # 2. 波动因子：近10日波动率 (Volatility)
        factors['volatility'] = df['收盘'].pct_change().tail(10).std()

        # 3. 量价因子：今日成交量/5日均量 (Volume Surge)
        vol = df['成交量'].values
        factors['vol_ratio'] = vol[-1] / np.mean(vol[-5:]) if len(vol) >= 5 else 0

        return factors

    def run_pipeline(self):
        snapshot = self.get_all_stock_codes()
        # 为了演示，我们只取前200只，实际使用时去掉 .head(200)
        subset = snapshot.head(200)

        results = []
        print(f"开始处理 {len(subset)} 只股票的因子计算...")

        for index, row in tqdm(subset.iterrows(), total=len(subset)):
            code = row['代码']
            name = row['名称']

            # 1. 获取历史行情
            df_hist = self.fetch_historical_data(code)
            if df_hist is None or len(df_hist) < 20: continue

            # 2. 计算因子
            f_dict = self.calculate_factors(df_hist)

            # 3. 合并基本面数据（从快照中获取）
            f_dict['code'] = code
            f_dict['name'] = name
            f_dict['pe'] = row['动态市盈率']
            f_dict['turnover'] = row['换手率']

            results.append(f_dict)
            # time.sleep(0.1) # 适当停顿防止被封，akshare通常还好

        return pd.DataFrame(results)

    def rank_stocks(self, df):
        """多因子打分排序 (Scoring)"""
        # 预处理：填充空值
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

        # 因子标准化 (Z-Score)，就像 CV 里的 Normalize
        # 假设我们的策略是：低PE、高动量、高成交量比
        df['score_pe'] = (df['pe'].mean() - df['pe']) / df['pe'].std()  # PE越低分越高
        df['score_mom'] = (df['momentum'] - df['momentum'].mean()) / df['momentum'].std()
        df['score_vol'] = (df['vol_ratio'] - df['vol_ratio'].mean()) / df['vol_ratio'].std()

        # 加权求和
        df['total_score'] = df['score_pe'] * 0.3 + df['score_mom'] * 0.4 + df['score_vol'] * 0.3

        # 排序
        return df.sort_values(by='total_score', ascending=False)


# --- 执行选股 ---
if __name__ == "__main__":
    picker = QuantStockPicker()

    # 1. 抓取与计算
    factor_df = picker.run_pipeline()

    # 2. 打分排序
    final_list = picker.rank_stocks(factor_df)

    # 3. 输出前 10 只潜力股
    print("\n今日选股推荐TOP 10:")
    print(final_list[['code', 'name', 'total_score', 'pe', 'momentum']].head(10))