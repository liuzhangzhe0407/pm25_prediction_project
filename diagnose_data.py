#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断数据预处理问题
"""

import pandas as pd
import numpy as np
import os
import glob
import xarray as xr
import rasterio
from data_preprocessing import DataPreprocessor

def diagnose_pm25_data():
    """诊断PM2.5数据问题"""
    print("="*60)
    print("诊断PM2.5数据")
    print("="*60)

    preprocessor = DataPreprocessor()
    pm25_pattern = os.path.join(preprocessor.raw_data_dir, 'pm25_*.xlsx')
    pm25_files = glob.glob(pm25_pattern)

    print(f"找到 {len(pm25_files)} 个PM2.5文件")

    # 检查每个文件的内容
    for i, file in enumerate(pm25_files[:3], 1):  # 只检查前3个文件
        print(f"\n{i}. 检查文件: {os.path.basename(file)}")

        try:
            df = pd.read_excel(file)
            print(f"   - 形状: {df.shape}")
            print(f"   - 列名: {list(df.columns)}")

            # 检查是否有空格
            if '站点ID' in df.columns:
                unique_ids = df['站点ID'].unique()
                print(f"   - 站点ID数量: {len(unique_ids)}")
                print(f"   - 站点ID样本: {unique_ids[:5]}")

            # 检查坐标范围
            if '经度' in df.columns and '纬度' in df.columns:
                print(f"   - 经度范围: {df['经度'].min():.4f} ~ {df['经度'].max():.4f}")
                print(f"   - 纬度范围: {df['纬度'].min():.4f} ~ {df['纬度'].max():.4f}")

        except Exception as e:
            print(f"   - 错误: {e}")

def diagnose_meteo_data():
    """诊断气象数据问题"""
    print("\n" + "="*60)
    print("诊断气象数据")
    print("="*60)

    preprocessor = DataPreprocessor()
    meteo_pattern = os.path.join(preprocessor.raw_data_dir, '*.nc')
    meteo_files = glob.glob(meteo_pattern)

    print(f"找到 {len(meteo_files)} 个气象文件")

    # 检查第一个文件
    if meteo_files:
        print(f"\n检查气象文件: {os.path.basename(meteo_files[0])}")

        try:
            ds = xr.open_dataset(meteo_files[0])
            print(f"   - 变量: {list(ds.data_vars.keys())}")
            print(f"   - 坐标: {list(ds.coords.keys())}")
            print(f"   - 维度形状: {dict(ds.dims)}")

            if 'lat' in ds.coords and 'lon' in ds.coords:
                print(f"   - 经度范围: {ds.lon.min().values:.4f} ~ {ds.lon.max().values:.4f}")
                print(f"   - 纬度范围: {ds.lat.min().values:.4f} ~ {ds.lat.max().values:.4f}")

        except Exception as e:
            print(f"   - 错误: {e}")

def diagnose_light_data():
    """诊断夜间灯光数据问题"""
    print("\n" + "="*60)
    print("诊断夜间灯光数据")
    print("="*60)

    from rasterio.errors import NotGeoreferencedWarning
    import warnings
    warnings.simplefilter('ignore', NotGeoreferencedWarning)

    preprocessor = DataPreprocessor()
    light_pattern = os.path.join(preprocessor.raw_data_dir, 'nightlight_*.tif')
    light_files = glob.glob(light_pattern)

    print(f"找到 {len(light_files)} 个灯光文件")

    # 检查文件是否存在
    if not light_files:
        print("   - 没有找到夜间灯光文件！")
        print("   - 检查是否有其他扩展名的文件...")

        # 搜索其他可能的光照文件
        other_patterns = [
            'nightlight_*.nc',
            'nightlight_*.tif',
            'light_*.tif',
            'light_*.nc',
            '*_light*.tif',
            '*_light*.nc'
        ]

        for pattern in other_patterns:
            files = glob.glob(os.path.join(preprocessor.raw_data_dir, pattern))
            if files:
                print(f"   - 找到匹配 '{pattern}' 的文件: {len(files)} 个")
                break
    else:
        # 检查第一个文件
        try:
            with rasterio.open(light_files[0]) as src:
                print(f"   - 文件: {os.path.basename(light_files[0])}")
                print(f"   - 形状: {src.shape}")
                print(f"   - CRS: {src.crs}")
                print(f"   - 变换矩阵: {src.transform}")
                print(f"   - 波段数: {src.count}")
                print(f"   - 数据类型: {src.dtypes}")

                # 检查数据范围
                data = src.read(1)
                print(f"   - 数据范围: {np.nanmin(data):.2f} ~ {np.nanmax(data):.2f}")
                print(f"   - NaN数量: {np.sum(np.isnan(data))}")

        except Exception as e:
            print(f"   - 错误: {e}")

def diagnose_ndvi_data():
    """诊断NDVI数据问题"""
    print("\n" + "="*60)
    print("诊断NDVI数据")
    print("="*60)

    preprocessor = DataPreprocessor()
    ndvi_pattern = os.path.join(preprocessor.raw_data_dir, 'ndvi_*.nc')
    ndvi_files = glob.glob(ndvi_pattern)

    print(f"找到 {len(ndvi_files)} 个NDVI文件")

    if ndvi_files:
        # 检查第一个文件
        try:
            ds = xr.open_dataset(ndvi_files[0])
            print(f"   - 变量: {list(ds.data_vars.keys())}")
            print(f"   - 坐标: {list(ds.coords.keys())}")
            print(f"   - 维度形状: {dict(ds.dims)}")

            # 检查变量
            for var in ds.data_vars:
                print(f"   - 变量 '{var}' 形状: {ds[var].shape}")

        except Exception as e:
            print(f"   - 错误: {e}")

            # 尝试rasterio
            try:
                import warnings
                warnings.simplefilter('ignore', NotGeoreferencedWarning)

                with rasterio.open(ndvi_files[0]) as src:
                    print(f"   - 使用rasterio打开成功")
                    print(f"   - 形状: {src.shape}")
                    print(f"   - 波段数: {src.count}")

            except Exception as e2:
                print(f"   - rasterio也失败: {e2}")

def main():
    import os
    import rasterio
    import xarray as xr
    import glob

    # 诊断各种数据
    diagnose_pm25_data()
    diagnose_meteo_data()
    diagnose_light_data()
    diagnose_ndvi_data()

    print("\n" + "="*60)
    print("诊断完成！")
    print("="*60)

if __name__ == "__main__":
    main()