#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版测试优化后的数据预处理功能
"""

import os
import re
import time
import glob
from data_preprocessing import DataPreprocessor

def simple_test():
    """简化版测试"""
    print("="*60)
    print("开始测试优化后的数据预处理")
    print("="*60)

    # 创建数据预处理器实例
    preprocessor = DataPreprocessor()

    # 检查数据文件
    print("\n1. 检查数据文件...")
    pm25_pattern = os.path.join(preprocessor.raw_data_dir, 'pm25_*.xlsx')
    pm25_files = glob.glob(pm25_pattern)
    print(f"找到 {len(pm25_files)} 个PM2.5文件")

    meteo_pattern = os.path.join(preprocessor.raw_data_dir, '*.nc')
    meteo_files = glob.glob(meteo_pattern)
    print(f"找到 {len(meteo_files)} 个气象数据文件")

    if not meteo_files:
        print("错误：没有找到气象数据文件")
        return

    # 提取年份
    print("\n2. 检测年份...")
    years = []
    for file in meteo_files:
        match = re.search(r'(\d{4})', file)
        if match:
            years.append(int(match.group(1)))

    if not years:
        print("错误：无法从文件名中提取年份")
        return

    print(f"检测到年份: {sorted(set(years))}")

    # 测试单年处理
    test_year = min(years)
    print(f"\n3. 测试 {test_year} 年的数据处理...")

    start_time = time.time()
    try:
        year_data = preprocessor.preprocess_year(test_year)
        end_time = time.time()

        if year_data is not None:
            print(f"✓ {test_year} 年数据处理成功！")
            print(f"  - 处理记录数: {len(year_data)}")
            print(f"  - 处理时间: {end_time - start_time:.2f} 秒")

            # 显示数据预览
            print("\n数据预览:")
            print(year_data.head())

            # 检查数据完整性
            print("\n数据完整性检查:")
            print(f"总记录数: {len(year_data)}")
            print(f"缺失值数量: {year_data.isnull().sum().sum()}")
            print(f"列数: {len(year_data.columns)}")

            # 显示列名
            print("\n数据列:")
            for i, col in enumerate(year_data.columns, 1):
                print(f"  {i}. {col}")

            # 显示数据统计
            print("\n数据统计:")
            print(year_data.describe())

        else:
            print(f"✗ {test_year} 年数据处理失败")

    except Exception as e:
        print(f"✗ {test_year} 年处理过程中出错: {e}")
        import traceback
        traceback.print_exc()

    print("="*60)
    print("测试完成！")
    print("="*60)

if __name__ == "__main__":
    simple_test()