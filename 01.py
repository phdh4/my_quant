import akshare as ak
import pandas as pd
import duckdb
import os
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta


# 定义单例元类
class SingletonMeta(type):
    _instances = {}
    _lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        with cls._lock:
            if cls not in cls._instances:
                instance = super().__call__(*args, **kwargs)
                cls._instances[cls] = instance
        return cls._instances[cls]


class StockDataCenter(metaclass=SingletonMeta):
    """
    量化交易系统数据层核心类
    功能：元数据管理、历史行情增量更新、数据清洗、持久化存储(DuckDB)
    """

    def __init__(self, db_path='quant_data.db'):
        self.db_path = db_path
        self.conn = duckdb.connect(self.db_path)
        self._init_tables()

        # 线程锁，用于数据库写入（DuckDB虽支持并发读，但写操作建议串行或加锁）
        self.db_write_lock = threading.Lock()

    def _init_tables(self):
        """初始化数据库表结构"""
        # 1. 股票列表元数据表
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS meta_stock_info (
                symbol VARCHAR PRIMARY KEY,
                name VARCHAR,
                industry VARCHAR,
                listing_date DATE,
                delist_date DATE, -- 预留给退市股票
                update_time TIMESTAMP
            )
        """)

        # 2. 日线行情表 (符合 Backtrader 要求的字段)
        # 使用 symbol + date 联合主键防止重复
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS stock_daily (
                symbol VARCHAR,
                date DATE,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume DOUBLE, -- 成交量
                amount DOUBLE, -- 成交额
                turnover DOUBLE, -- 换手率
                adjust_flag VARCHAR, -- qfq, hfq, none
                PRIMARY KEY (symbol, date)
            )
        """)
        print("Database tables initialized.")

    def update_stock_list(self):
        """
        步骤1：更新股票列表（元数据）
        注意：akshare 获取退市股票较难，此处主要获取当前上市的所有 A 股
        """
        print("Updating stock list metadata...")
        try:
            # 获取 A 股实时行情数据作为列表源 (速度较快)
            # 也可以使用 stock_info_a_code_name() 但字段较少
            df_stocks = ak.stock_zh_a_spot_em()
            # 需要清洗列名以匹配数据库
            # df_stocks columns: 序号, 代码, 名称, ...

            data_to_insert = []
            now = datetime.now()

            for _, row in df_stocks.iterrows():
                symbol = str(row['代码'])
                name = str(row['名称'])
                # 这里暂时没有行业和上市日期，实际工程中可调用 ak.stock_individual_info_em(symbol=symbol) 补全
                # 为了演示效率，暂时留空
                data_to_insert.append((symbol, name, None, None, None, now))

            # 批量插入/更新 (Upsert logic)
            with self.db_write_lock:
                self.conn.executemany("""
                    INSERT INTO meta_stock_info (symbol, name, industry, listing_date, delist_date, update_time)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (symbol) DO UPDATE SET 
                        name = EXCLUDED.name,
                        update_time = EXCLUDED.update_time
                """, data_to_insert)

            print(f"Updated metadata for {len(data_to_insert)} stocks.")
            return [x[0] for x in data_to_insert]  # 返回所有股票代码列表

        except Exception as e:
            print(f"Error updating stock list: {e}")
            return []

    def get_last_date(self, symbol):
        """查询某只股票在数据库中的最新日期"""
        res = self.conn.execute(
            "SELECT MAX(date) FROM stock_daily WHERE symbol = ?", (symbol,)
        ).fetchone()
        return res[0] if res else None

    def _fetch_and_clean_single_stock(self, symbol, start_date, end_date, adjust='qfq'):
        """
        核心逻辑：下载并清洗单只股票数据
        """
        try:
            # Akshare 接口：东财历史行情
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust=adjust
            )

            if df is None or df.empty:
                return None

            # 清洗列名，对齐 Backtrader 标准
            # Akshare 返回: 日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, ...
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '最高': 'high',
                '最低': 'low',
                '收盘': 'close',
                '成交量': 'volume',
                '成交额': 'amount',
                '换手率': 'turnover'
            })

            # 类型转换
            df['date'] = pd.to_datetime(df['date']).dt.date
            df['symbol'] = symbol
            df['adjust_flag'] = adjust

            # 数据校验 (Data QA)
            df = self._data_qa(df, symbol)

            return df[['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover', 'adjust_flag']]

        except Exception as e:
            # 捕获异常但不打印堆栈，防止刷屏，记录错误日志即可
            # print(f"Error fetching {symbol}: {e}")
            return None

    def _data_qa(self, df, symbol):
        """
        数据校验机制
        """
        # 1. 去除空值
        df.dropna(subset=['open', 'close', 'high', 'low', 'volume'], inplace=True)

        # 2. 逻辑校验：最高价 >= 最低价
        logic_mask = df['high'] >= df['low']
        if not logic_mask.all():
            print(f"Warning: Price logic error in {symbol}, dropping invalid rows.")
            df = df[logic_mask]

        # 3. 逻辑校验：成交量 >= 0
        df = df[df['volume'] >= 0]

        return df

    def update_daily_history(self, symbols=None, max_workers=5):
        """
        增量更新核心流程
        :param symbols: 指定更新的股票代码列表，None则更新全库
        :param max_workers: 线程池大小，建议不要超过 10，防止被封
        """
        if symbols is None:
            # 从数据库元数据中读取所有代码
            symbols = [row[0] for row in self.conn.execute("SELECT symbol FROM meta_stock_info").fetchall()]

        print(f"Start updating history for {len(symbols)} stocks. Max workers: {max_workers}")

        today_str = datetime.now().strftime("%Y%m%d")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_symbol = {}

            for symbol in symbols:
                # 1. 检查增量日期
                last_date = self.get_last_date(symbol)
                start_date = '20100101'  # 默认起始日

                if last_date:
                    # 如果有数据，从下一天开始
                    start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")
                    # 如果最新日期就是今天（或更晚），跳过
                    if start_date > today_str:
                        continue

                # 提交任务
                future = executor.submit(self._fetch_and_clean_single_stock, symbol, start_date, today_str)
                future_to_symbol[future] = symbol

                # 抗干扰：稍微 sleep 一下，避免瞬间请求数过高
                time.sleep(0.05)

                # 处理结果
            success_count = 0
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    df = future.result()
                    if df is not None and not df.empty:
                        with self.db_write_lock:
                            # DuckDB Pandas 批量插入优化
                            self.conn.execute("INSERT OR IGNORE INTO stock_daily SELECT * FROM df")
                        success_count += 1
                        if success_count % 100 == 0:
                            print(f"Progress: {success_count} stocks updated.")
                except Exception as exc:
                    print(f"{symbol} generated an exception: {exc}")

        print(f"Update completed. Total updated: {success_count}")

    def get_data_for_backtrader(self, symbol, start_date=None, end_date=None):
        """
        供 Backtrader 调用的接口，从 DuckDB 读取数据并返回 DataFrame
        """
        query = "SELECT date, open, high, low, close, volume FROM stock_daily WHERE symbol = ?"
        params = [symbol]

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date ASC"

        df = self.conn.execute(query, params).fetchdf()

        if not df.empty:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)

        return df

    def close(self):
        self.conn.close()


# --- 使用示例 ---
if __name__ == "__main__":
    # 1. 初始化单例
    dc = StockDataCenter()

    # 2. 更新元数据（获取最新股票列表）
    # all_symbols = dc.update_stock_list()

    # 3. 模拟少量测试：只更新前 5 只股票，防止你初次运行等待太久
    test_symbols = ['000001', '600519', '000002']

    # 4. 执行增量更新
    dc.update_daily_history(symbols=test_symbols, max_workers=3)

    # 5. 验证数据读取（模拟 Backtrader 读取）
    df_feed = dc.get_data_for_backtrader('600519', '2023-01-01', '2023-12-31')
    print("\nData for Backtrader (First 5 rows):")
    print(df_feed.head())

    # 6. 关闭连接
    dc.close()