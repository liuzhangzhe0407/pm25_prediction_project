#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试数据加载功能
"""

import os
import pandas as pd
import xarray as xr
from data_preprocessing import DataPreprocessor

def test_data_loading():
    """测试数据加载"""
    print("=" * 60)
    print("测试数据加载功能")
    print("=" * 60)

    preprocessor = DataPreprocessor()

    # 测试PM2.5数据
    print("\n1. 测试PM2.5数据加载...")
    pm25_pattern = os.path.join(preprocessor.raw_data_dir, 'pm25_*.xlsx')
    pm25_data = preprocessor.load_pm25_files(pm25_pattern)

    if pm25_data is not None:
        print(f"[成功] PM2.5数据: {len(pm25_data)} 条记录")
        stations = preprocessor.process_station_locations(pm25_data)
        print(f"[成功] 有效站点: {len(stations)} 个")
    else:
        print("[失败] PM2.5数据加载失败")

    # 测试气象数据加载（只加载非NDVI文件）
    print("\n2. 测试气象数据加载...")
    meteo_pattern = os.path.join(preprocessor.raw_data_dir, '*.nc')

    # 手动过滤掉NDVI文件
    all_nc_files = [f for f in os.listdir(preprocessor.raw_data_dir) if f.endswith('.nc')]
    meteo_files = [os.path.join(preprocessor.raw_data_dir, f) for f in all_nc_files if 'ndvi' not in f.lower()]

    print(f"找到 {len(meteo_files)} 个气象文件（已排除NDVI文件）")

    if meteo_files:
        # 手动加载气象数据
        try:
            datasets = []
            for file in meteo_files[:1]:  # 只加载第一个文件测试
                print(f"  加载: {os.path.basename(file)}")
                ds = xr.open_dataset(file)
                print(f"    变量: {list(ds.data_vars.keys())}")
                print(f"    坐标: {list(ds.coords.keys())}")
                print(f"    形状: {dict(ds.sizes)}")
                datasets.append(ds)
                break  # 只测试第一个文件

            print("[成功] 气象数据加载成功")
        except Exception as e:
            print(f"[失败] 气象数据加载错误: {e}")
    else:
        print("[失败] 没有找到气象文件")

    # 测试夜间灯光数据
    print("\n3. 测试夜间灯光数据...")
    nightlight_pattern = os.path.join(preprocessor.raw_data_dir, 'nightlight_*.gz')
    nightlight_data, nightlight_transform, _ = preprocessor.load_nightlight_data(nightlight_pattern)

    if nightlight_data is not None:
        print(f"[成功] 夜间灯光数据: {nightlight_data.shape}")
    else:
        print("[失败] 夜间灯光数据加载失败")

    # 测试NDVI数据（单独测试）
    print("\n4. 测试NDVI数据...")
    ndvi_pattern = os.path.join(preprocessor.raw_data_dir, 'ndvi_*.nc')

    # 只测试第一个文件
    ndvi_files = [f for f in os.listdir(preprocessor.raw_data_dir) if f.endswith('.nc') and 'ndvi' in f.lower()]
    if ndvi_files:
        try:
            ndvi_file = os.path.join(preprocessor.raw_data_dir, ndvi_files[0])
            print(f"  加载: {ndvi_files[0]}")
            ds = xr.open_dataset(ndvi_file)
            print(f"    变量: {list(ds.data_vars.keys())}")

            # 不加载全部数据，只检查结构
            var_name = list(ds.data_vars)[0]
            print(f"    主变量: {var_name}")
            print(f"    变量形状: {ds[var_name].shape}")
            print(f"    坐标系统: {list(ds.coords.keys())}")

            print("[成功] NDVI数据结构检查成功")
        except Exception as e:
            print(f"[失败] NDVI数据加载错误: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("[失败] 没有找到NDVI文件")

    print("\n" + "=" * 60)
    print("数据加载测试完成！")
    print("=" * 60)

if __name__ == "__main__":
    test_data_loading()