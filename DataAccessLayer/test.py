import pandas as pd
import os
import shutil
from pathlib import Path

from DataAccessLayer.DataManager import DataManager


# 假设之前的类定义在同一个文件或已正确导入
# from your_module import DataFetcher, DataProcessor, DataManager

def test_quantitative_data_layer():
    print("=== 开始量化数据层集成测试 ===")

    # 1. 初始化测试路径（使用临时文件夹避免污染正式数据）
    test_storage = "./test_data_storage"
    # if os.path.exists(test_storage):
    #     shutil.rmtree(test_storage)

    try:
        # 2. 实例化 DataManager (内部会自动初始化 Fetcher 和 Processor)
        dm = DataManager(storage_dir=test_storage)
        print("[OK] DataManager 初始化成功")

        # 3. 测试 DataFetcher: 获取股票列表
        # print("\n--- 测试 DataFetcher ---")
        # stock_list = dm.fetcher.fetch_stock_list()
        # print(f"[OK] 成功获取股票列表，当前全市场股票总数: {len(stock_list)}")
        # assert not stock_list.empty, "股票列表不应为空"

        # 4. 测试增量更新逻辑 (针对单只股票：贵州茅台 600519)
        print("\n--- 测试数据同步与持久化 ---")
        test_symbol = "600519"
        dm.update_stock_data(test_symbol)

        file_path = Path(test_storage) / f"{test_symbol}.parquet"
        assert file_path.exists(), f"错误：{test_symbol} 的数据未成功持久化到本地"
        print(f"[OK] {test_symbol} 数据已存储至: {file_path}")

        # 5. 测试 DataProcessor: 验证指标计算是否正确
        print("\n--- 测试 DataProcessor 特征提取 ---")
        df_local = dm.get_data(test_symbol)
        print(f"读取到的列名: {df_local.columns.tolist()}")

        # 检查是否包含 DataProcessor 中定义的指标
        expected_cols = ['MA5', 'MA20', 'RSI', 'volatility']
        for col in expected_cols:
            assert col in df_local.columns, f"错误：特征 {col} 未在处理后的数据中找到"

        # 检查是否有空值（低频量化中，由于MA需要计算周期，前几行Nan是正常的，但后几行不该有）
        last_row_nan = df_local.iloc[-1].isnull().any()
        assert not last_row_nan, "错误：最新一行数据存在 NaN 值"
        print(f"[OK] 特征工程验证通过，MA5 样例值: {df_local['MA5'].iloc[-1]:.2f}")

        # 6. 测试 DataManager: 日期切片功能
        print("\n--- 测试 DataManager 数据检索 ---")
        start_date = "20240101"
        end_date = "20240301"
        df_sliced = dm.get_data(test_symbol, start_date=start_date, end_date=end_date)

        actual_start = df_sliced['date'].min().strftime('%Y%m%d')
        actual_end = df_sliced['date'].max().strftime('%Y%m%d')
        print(f"请求范围: {start_date} 至 {end_date}")
        print(f"实际结果: {actual_start} 至 {actual_end}")
        assert len(df_sliced) > 0, "日期切片未返回任何结果"
        print("[OK] 日期切片功能正常")

        print("\n" + "=" * 30)
        print("所有测试用例通过！数据层架构已准备就绪。")
        print("=" * 30)

    except Exception as e:
        print(f"\n[FAILED] 测试过程中出现异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 如果你想保留测试数据查看，可以注释掉下面这行
        # shutil.rmtree(test_storage)
        pass


if __name__ == "__main__":
    test_quantitative_data_layer()