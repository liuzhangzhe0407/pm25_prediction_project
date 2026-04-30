#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试优化后的数据预处理功能
"""

import os
import sys
import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
import time

def get_memory_usage():
    """获取当前进程的内存使用情况（近似值）"""
    try:
        # Windows系统使用psutil
        if sys.platform == 'win32':
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        else:
            # Unix-like系统
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        # 如果没有psutil，返回0
        return 0
    except Exception:
        # 其他错误情况
        return 0

def test_preprocessing():
    """测试数据预处理功能"""
    print("="*60)
    print("开始测试优化后的数据预处理")
    print("="*60)

    # 创建数据预处理器实例
    preprocessor = DataPreprocessor()

    # 记录初始内存
    initial_memory = get_memory_usage()
    print(f"初始内存使用: {initial_memory:.2f} MB")

    # 测试数据加载
    print("\n1. 测试数据加载...")
    try:
        pm25_pattern = os.path.join(preprocessor.raw_data_dir, 'pm25_*.xlsx')
        pm25_files = glob.glob(pm25_pattern)
        print(f"找到 {len(pm25_files)} 个PM2.5文件")

        meteo_pattern = os.path.join(preprocessor.raw_data_dir, '*.nc')
        meteo_files = glob.glob(meteo_pattern)
        print(f"找到 {len(meteo_files)} 个气象数据文件")

    except Exception as e:
        print(f"数据加载测试失败: {e}")
        return

    # 测试单年处理
    print("\n2. 测试单年处理...")
    if meteo_files:
        # 尝试提取年份
        years = []
        for file in meteo_files:
            match = re.search(r'(\d{4})', file)
            if match:
                years.append(int(match.group(1)))

        if years:
            test_year = min(years)
            print(f"测试 {test_year} 年的数据处理...")

            start_time = time.time()
            start_memory = get_memory_usage()

            try:
                # 使用优化版本处理单年
                year_data = preprocessor.preprocess_year(test_year)

                end_time = time.time()
                end_memory = get_memory_usage()

                if year_data is not None:
                    print(f"✓ {test_year} 年数据处理成功！")
                    print(f"  - 处理记录数: {len(year_data)}")
                    print(f"  - 处理时间: {end_time - start_time:.2f} 秒")
                    print(f"  - 峰值内存使用: {end_memory - start_memory:.2f} MB")

                    # 显示数据预览
                    print("\n数据预览:")
                    print(year_data.head())

                    # 检查数据完整性
                    print("\n数据完整性检查:")
                    print(f"总记录数: {len(year_data)}")
                    print(f"缺失值数量: {year_data.isnull().sum().sum()}")
                    print(f"列数: {len(year_data.columns)}")
                    print("列名:", list(year_data.columns))

                else:
                    print(f"✗ {test_year} 年数据处理失败")

            except Exception as e:
                print(f"✗ {test_year} 年处理过程中出错: {e}")
                import traceback
                traceback.print_exc()

    # 测试多年处理
    print("\n3. 测试多年处理...")
    if len(years) > 1:
        start_year = min(years)
        end_year = max(years)

        print(f"测试 {start_year} 到 {end_year} 年的多年处理...")

        start_time = time.time()
        start_memory = get_memory_usage()

        try:
            multi_year_data = preprocessor.preprocess_years(start_year, end_year)

            end_time = time.time()
            end_memory = get_memory_usage()

            if multi_year_data is not None:
                print(f"✓ 多年数据处理成功！")
                print(f"  - 处理记录数: {len(multi_year_data)}")
                print(f"  - 处理时间: {end_time - start_time:.2f} 秒")
                print(f"  - 峰值内存使用: {end_memory - start_memory:.2f} MB")
            else:
                print(f"✗ 多年数据处理失败")

        except Exception as e:
            print(f"✗ 多年处理过程中出错: {e}")

    print(f"\n最终内存使用: {get_memory_usage():.2f} MB")
    print(f"总内存增长: {get_memory_usage() - initial_memory:.2f} MB")
    print("="*60)

if __name__ == "__main__":
    test_preprocessing()