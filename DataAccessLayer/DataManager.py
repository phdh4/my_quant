import os
import pandas as pd
from datetime import datetime
from pathlib import Path

from DataAccessLayer.DataFetcher import DataFetcher
from DataAccessLayer.DataProcessor import DataProcessor


class DataManager:
    """
    大管家：负责数据持久化、增量更新及快速读取
    """

    def __init__(self, storage_dir="./data/stocks"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # 初始化组件
        self.fetcher = DataFetcher()
        self.processor = DataProcessor()

    def _get_file_path(self, symbol: str) -> Path:
        return self.storage_dir / f"{symbol}.parquet"

    def update_stock_data(self, symbol: str):
        """
        核心逻辑：增量更新单只股票数据
        """
        file_path = self._get_file_path(symbol)
        end_date = datetime.now().strftime("%Y%m%d")

        if file_path.exists():
            # 1. 存在本地文件，读取最后日期
            existing_df = pd.read_parquet(file_path)
            last_date = existing_df['date'].max().strftime("%Y%m%d")

            if last_date >= end_date:
                return  # 已经是最新，跳过

            # 2. 获取增量部分 (从最后一天到今天)
            new_data = self.fetcher.fetch_bar_data(symbol, start_date=last_date, end_date=end_date)

            if not new_data.empty:
                # 3. 合并、去重、清洗
                combined_df = pd.concat([existing_df, new_data]).drop_duplicates(subset=['date'])
                combined_df = combined_df.reset_index(drop=True)

                # 确保只选取存在的列，防止报错
                base_columns = ['date', 'code', 'open', 'close', 'high', 'low', 'volume', 'amount', 'amplitude', 'pct_chg', 'change', 'turnover']
                df_cleaned = combined_df[[c for c in base_columns if c in combined_df.columns]].copy()
                # 去除停牌数据
                df_cleaned = self.processor.clean_kline_data(df_cleaned)
                # 重新计算技术指标（因为某些指标如 MA20 需要历史数据连贯性）
                df_final = self.processor.add_technical_indicators(df_cleaned)
                df_final.to_parquet(file_path)
        else:
            # 1. 本地无文件，下载全量（例如从2015年开始）
            raw_df = self.fetcher.fetch_bar_data(symbol, start_date="20150101", end_date=end_date)
            if not raw_df.empty:
                df_cleaned = self.processor.clean_kline_data(raw_df)
                df_final = self.processor.add_technical_indicators(df_cleaned)
                df_final.to_parquet(file_path)

    def get_data(self, symbol: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        上层调用的统一接口
        """
        file_path = self._get_file_path(symbol)
        if not file_path.exists():
            self.update_stock_data(symbol)

        df = pd.read_parquet(file_path)

        # 按照日期切片
        if start_date:
            df = df[df['date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['date'] <= pd.to_datetime(end_date)]

        return df

    def sync_market(self, limit: int = None):
        """
        同步全市场数据（低频量化建议每天收盘后跑一次）
        """
        stock_list = self.fetcher.fetch_stock_list()
        symbols = stock_list['代码'].tolist()

        if limit: symbols = symbols[:limit]  # 用于测试

        print(f"开始同步全市场 {len(symbols)} 只股票...")
        for i, symbol in enumerate(symbols):
            try:
                self.update_stock_data(symbol)
                if i % 50 == 0: print(f"进度: {i}/{len(symbols)}")
            except Exception as e:
                print(f"同步 {symbol} 失败: {e}")