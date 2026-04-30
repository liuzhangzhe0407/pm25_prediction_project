#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试修复后的数据处理功能
"""

import os
import time
from data_preprocessing import DataPreprocessor

def test_processing():
    """测试数据处理功能"""
    print("=" * 60)
    print("测试修复后的数据处理")
    print("=" * 60)

    # 创建数据预处理器
    preprocessor = DataPreprocessor()

    print("\n1. 测试PM2.5数据加载...")
    pm25_pattern = os.path.join(preprocessor.raw_data_dir, 'pm25_*.xlsx')
    pm25_files = [f for f in os.listdir(preprocessor.raw_data_dir) if f.startswith('pm25_site_') and f.endswith('.xlsx')]
    print(f"找到 {len(pm25_files)} 个PM2.5文件")

    # 加载并检查PM2.5数据
    try:
        pm25_data = preprocessor.load_pm25_files(pm25_pattern)
        if pm25_data is not None:
            print(f"[成功] PM2.5数据加载成功: {len(pm25_data)} 条记录")
            print(f"  经度范围: {pm25_data['经度'].min():.4f} ~ {pm25_data['经度'].max():.4f}")
            print(f"  纬度范围: {pm25_data['纬度'].min():.4f} ~ {pm25_data['纬度'].max():.4f}")
        else:
            print("[失败] PM2.5数据加载失败")
            return
    except Exception as e:
        print(f"[失败] PM2.5数据加载出错: {e}")
        return

    print("\n2. 测试站点位置处理...")
    try:
        stations = preprocessor.process_station_locations(pm25_data)
        if stations is not None:
            print(f"[成功] 站点位置处理成功: {len(stations)} 个站点")
            print(f"  站点ID示例: {list(stations['站点ID'].unique())[:3]}")
        else:
            print("[失败] 站点位置处理失败")
            return
    except Exception as e:
        print(f"[失败] 站点位置处理出错: {e}")
        return

    print("\n3. 测试气象数据加载...")
    meteo_pattern = os.path.join(preprocessor.raw_data_dir, '*.nc')
    meteo_files = [f for f in os.listdir(preprocessor.raw_data_dir) if f.endswith('.nc')]
    print(f"找到 {len(meteo_files)} 个气象文件")

    try:
        meteo_data = preprocessor.load_meteorological_data_optimized(meteo_pattern)
        if meteo_data is not None:
            print(f"[成功] 气象数据加载成功")
            print(f"  变量: {list(meteo_data.data_vars.keys())}")
        else:
            print("[失败] 气象数据加载失败")
            return
    except Exception as e:
        print(f"[失败] 气象数据加载出错: {e}")
        return

    print("\n4. 测试空间数据提取...")
    try:
        # 使用xarray方法
        meteo_stations = preprocessor.extract_spatial_data_xarray(meteo_data, stations)
        if meteo_stations is not None:
            print(f"[成功] 空间数据提取成功: {len(meteo_stations)} 条记录")
            print(f"  列名: {list(meteo_stations.columns)}")
        else:
            print("[失败] 空间数据提取失败")
            return
    except Exception as e:
        print(f"[失败] 空间数据提取出错: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n5. 测试夜间灯光数据...")
    try:
        nightlight_data, nightlight_transform, _ = preprocessor.load_nightlight_data('data/raw_data/nightlight_*.gz')
        if nightlight_data is not None:
            print(f"[成功] 夜间灯光数据加载成功")
            print(f"  形状: {nightlight_data.shape}")
        else:
            print("[失败] 夜间灯光数据加载失败")
    except Exception as e:
        print(f"[失败] 夜间灯光数据加载出错: {e}")

    print("\n6. 测试NDVI数据...")
    try:
        ndvi_data, ndvi_transform, _ = preprocessor.load_ndvi_data('data/raw_data/ndvi_*.nc')
        if ndvi_data is not None:
            print(f"[成功] NDVI数据加载成功")
            print(f"  形状: {ndvi_data.shape}")
        else:
            print("[失败] NDVI数据加载失败")
    except Exception as e:
        print(f"[失败] NDVI数据加载出错: {e}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("如果上述所有测试都通过，你可以尝试运行完整的预处理：")
    print("preprocessor = DataPreprocessor()")
    print("data = preprocessor.preprocess_year(2021)")
    print("=" * 60)

if __name__ == "__main__":
    test_processing()