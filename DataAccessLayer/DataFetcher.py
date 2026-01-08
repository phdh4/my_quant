import akshare as ak
import pandas as pd
import time
from typing import List, Optional

class DataFetcher:
    """
    数据采集类：负责从远程 API 获取原始数据
    """
    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def fetch_stock_list(self) -> pd.DataFrame:
        """
        获取 A 股实时行情快照，包含所有股票代码、名称、所属板块等
        """
        try:
            # 获取实时行情数据作为股票池基准
            df = ak.stock_zh_a_spot_em()
            # 过滤掉不需要的辅助信息，保留核心 ID
            # 代码, 名称, 最新价, 涨跌幅, 成交量, 成交额, 振幅, 最高, 最低, 今开, 昨收
            return df
        except Exception as e:
            print(f"获取股票列表失败: {e}")
            return pd.DataFrame()

    def fetch_bar_data(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        """
        获取历史 K 线数据
        :param adjust: 复权类型, "qfq"(前复权), "hfq"(后复权), ""(不复权)
        """
        try:
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                    start_date=start_date, end_date=end_date, adjust=adjust)
            if not df.empty:
                # 统一列名规范化
                df.columns = ['date', 'code', 'open', 'close', 'high', 'low', 'volume', 'amount', 'amplitude', 'pct_chg', 'change', 'turnover']
                df['date'] = pd.to_datetime(df['date'])
            return df
        except Exception as e:
            print(f"获取 {symbol} K线失败: {e}")
            return pd.DataFrame()

    def fetch_fundamental_data(self, symbol: str) -> pd.DataFrame:
        """
        获取核心估值指标（PE, PB, PS, 总市值等）
        """
        try:
            # 获取个股历史指标
            df = ak.stock_a_indicator_lg(symbol=symbol)
            return df
        except Exception as e:
            print(f"获取 {symbol} 基本面数据失败: {e}")
            return pd.DataFrame()

    def fetch_trade_calendar(self) -> List[str]:
        """
        获取上交所交易日历，用于判断回测周期
        """
        df = ak.tool_trade_date_hist_sina()
        return df['trade_date'].dt.strftime('%Y%m%d').tolist()

    def fetch_index_bars(self, index_code: str = "000300", start_date: str = "20200101") -> pd.DataFrame:
        """
        获取指数数据（如 000300 沪深300）
        """
        df = ak.stock_zh_index_daily(symbol=index_code)
        # 过滤日期
        df = df[df['date'] >= pd.to_datetime(start_date)]
        return df