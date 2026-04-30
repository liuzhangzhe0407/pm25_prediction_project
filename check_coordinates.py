#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查坐标异常问题
"""

import pandas as pd
import numpy as np
import os
import glob

def check_pm25_coordinates():
    """检查PM2.5文件中的坐标"""
    print("="*60)
    print("检查PM2.5文件坐标")
    print("="*60)

    pm25_files = glob.glob(os.path.join('data/raw_data', 'pm25_site_*.xlsx'))

    print(f"找到 {len(pm25_files)} 个PM2.5文件")

    problematic_files = []

    for i, file in enumerate(pm25_files, 1):
        filename = os.path.basename(file)
        print(f"\n{i}. 检查文件: {filename}")

        try:
            df = pd.read_excel(file)

            # 检查列名（可能有中文字符问题）
            print(f"   - 列名: {list(df.columns)}")

            # 检查坐标列是否存在
            if '经度' not in df.columns or '纬度' not in df.columns:
                print(f"   - 缺少坐标列！")
                continue

            # 检查坐标范围
            lon_min, lon_max = df['经度'].min(), df['经度'].max()
            lat_min, lat_max = df['纬度'].min(), df['纬度'].max()

            print(f"   - 经度范围: {lon_min:.6f} ~ {lon_max:.6f}")
            print(f"   - 纬度范围: {lat_min:.6f} ~ {lat_max:.6f}")

            # 标记异常值
            if lon_max > 180 or lon_min < -180:
                print(f"   ❌ 经度值异常！")
                problematic_files.append((filename, '经度', (lon_min, lon_max)))

            if lat_max > 90 or lat_min < -90:
                print(f"   ❌ 纬度值异常！")
                problematic_files.append((filename, '纬度', (lat_min, lat_max)))

            # 检查站点ID
            if '站点ID' in df.columns:
                unique_ids = df['站点ID'].unique()
                print(f"   - 站点数量: {len(unique_ids)}")
                print(f"   - 站点ID样本: {list(unique_ids[:3])}")

        except Exception as e:
            print(f"   - 错误: {e}")

    print(f"\n异常文件总结:")
    print(f"发现 {len(problematic_files)} 个文件有坐标异常:")
    for filename, coord_type, (min_val, max_val) in problematic_files:
        print(f"  - {filename}: {coord_type} = {min_val:.2f} ~ {max_val:.2f}")

def check_light_files():
    """检查夜间灯光文件"""
    print("\n" + "="*60)
    print("检查夜间灯光文件")
    print("="*60)

    # 检查各种可能的文件名
    patterns = [
        'nightlight_*.tif.gz',
        'light_*.tif.gz',
        '*_light*.tif.gz',
        'nightlight_*.nc.gz',
        'nightlight_*.tif',
        'light_*.tif',
        '*_light*.tif'
    ]

    for pattern in patterns:
        files = glob.glob(os.path.join('data/raw_data', pattern))
        if files:
            print(f"找到匹配 '{pattern}' 的文件:")
            for file in files[:5]:  # 只显示前5个
                print(f"  - {os.path.basename(file)}")
            if len(files) > 5:
                print(f"  ... (共 {len(files)} 个文件)")
            break
    else:
        print("没有找到夜间灯光文件")
        # 列出所有可能的文件
        print("\ndata/raw_data 目录下的所有文件:")
        all_files = glob.glob(os.path.join('data/raw_data', '*'))
        for file in sorted(all_files):
            filename = os.path.basename(file)
            if '.' in filename:
                ext = filename.split('.')[-1].lower()
                if ext in ['tif', 'tiff', 'nc', 'gz', 'xlsx']:
                    print(f"  - {filename}")

if __name__ == "__main__":
    check_pm25_coordinates()
    check_light_files()